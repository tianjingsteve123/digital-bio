"""
tests.test_sampler —— 采样循环与 recycle 预算的规格 / the spec of the sampling loop
=====================================================================================

覆盖契约 §5 的 ``test_sampler.py`` 条目：
Covers the contract §5 entry for ``test_sampler.py``:

    ★ ``default_recycle_depths()`` 有 60 项，和**精确**等于 180 ★
    ``sample()`` 在未训练的 ``tiny()`` 上返回形状正确的有限坐标，
    且轨迹帧数与 ``record_every`` 对得上。

★ 为什么 60 / 180 这两个数要单独立一条测试 ★
    它们是契约 §1 核实过的**上游事实**（``model_index.json`` 的 60 项 recycle 深度表，
    和为 180），也是上游 ``recycle_strategy`` 三档里 ``thinking_medium`` 的那一档。
    逐项的值是重构，可以改；**项数和总和不能动**。一旦有人把分配器改成逐项四舍五入，
    和就会悄悄漂成 179 或 181 —— 不报错，只是预算不再是上游那个预算。
★ Why 60 / 180 earns a test of its own ★
    They are upstream FACTS verified in contract §1 (the 60-entry recycle-depth table in
    ``model_index.json``, summing to 180) and the ``thinking_medium`` tier of upstream's
    ``recycle_strategy``. The per-entry values are a reconstruction and may change; the
    COUNT and the SUM may not. Swap the allocator for per-entry rounding and the sum
    quietly drifts to 179 or 181 — nothing raises, the budget simply stops being upstream's.

本文件只用 ``config.tiny()``：CPU、无网络、整个模块几秒跑完。
This file uses ``config.tiny()`` only: CPU, offline, the whole module in a few seconds.
"""

from __future__ import annotations

import dataclasses
from itertools import pairwise

import numpy as np
import pytest
import torch

from rfd4lab.model.autoencoder import RFD4ProteinaAutoencoder
from rfd4lab.model.config import RFD4Config, tiny
from rfd4lab.model.sampler import Trajectory, default_recycle_depths, recycle_schedule, sample
from rfd4lab.model.scheduler import RFD4ProteinaScheduler
from rfd4lab.model.transformer import RFD4ProteinaTransformer

# 上游事实（契约 §1）：采样 60 步，每步的 recycle 深度共 60 项、和为 180。
# Upstream facts (contract §1): 60 sampling steps; 60 per-step recycle depths summing to 180.
_OFFICIAL_STEPS: int = 60
_OFFICIAL_RECYCLE_TOTAL: int = 180

# 采样用的小尺寸：n_tokens 只要够 ``assign_secondary_structure`` 凑出窗口即可，
# num_steps 取 4（网格 9 个节点）足以覆盖 ODE/SDE 两种分支而不拖慢测试。
# Sampling stays small: n_tokens need only exceed the secondary-structure window, and
# num_steps=4 (a 9-node grid) already exercises both the ODE and SDE branches.
_N_TOKENS: int = 16
_STEPS: int = 4


@pytest.fixture(scope="module")
def config() -> RFD4Config:
    """契约 §5 规定的 CPU 预设 / the CPU preset contract §5 mandates for every test."""
    return tiny()


@pytest.fixture(scope="module")
def model(config: RFD4Config) -> RFD4ProteinaTransformer:
    """一个**未训练**的 tiny() 速度场，module 作用域复用 / one untrained tiny() velocity field."""
    # 未训练正是契约 §5 要求的被测对象：采样器的职责是"把速度场积分成一条轨迹"，
    # 这件事的正确性不该依赖权重好不好。
    # Untrained is exactly what §5 asks for: the sampler's job is to integrate a velocity
    # field into a trajectory, and that must be correct regardless of weight quality.
    torch.manual_seed(0)
    return RFD4ProteinaTransformer(config.transformer)


def _expected_frames(n_nodes: int, record_every: int) -> int:
    """按采样器的记录规则算期望帧数：整除的节点 + **永远记录**的末节点。"""
    # 末帧必记是采样器的明文承诺：可视化的滑块必须能停在 t=1 的成品上，不能因为
    # record_every 不整除网格就把设计本身漏掉。
    # Always recording the last node is an explicit promise: the viz slider has to land on
    # the finished design at t=1 and must not lose it to an indivisible grid.
    return len([k for k in range(n_nodes) if k % record_every == 0 or k == n_nodes - 1])


# =============================================================================
# recycle 深度分配 / recycle-depth allocation
# =============================================================================


def test_default_recycle_depths_reproduces_the_official_budget() -> None:
    """★ 本文件的头条 ★ 默认参数给出 60 项，和**精确**等于 180（契约 §1 的上游事实）。"""
    depths = default_recycle_depths()

    assert len(depths) == _OFFICIAL_STEPS
    assert sum(depths) == _OFFICIAL_RECYCLE_TOTAL
    # 不是 approx：这是整数预算，差 1 就不是上游那张表的总和。
    # Not an approx: this is an integer budget, and off by one is not upstream's total.
    assert all(isinstance(d, int) for d in depths)


def test_default_recycle_depths_defaults_agree_with_the_config() -> None:
    """函数默认值与 ``RFD4Config`` 的 60 / 180 必须同源，否则两处会各自漂走。"""
    cfg = tiny()

    assert cfg.num_inference_steps == _OFFICIAL_STEPS
    assert cfg.recycle_depth_sum == _OFFICIAL_RECYCLE_TOTAL
    assert default_recycle_depths() == default_recycle_depths(
        cfg.num_inference_steps, cfg.recycle_depth_sum
    )


def test_default_recycle_depths_are_positive_and_late_weighted() -> None:
    """每步至少 1 次 trunk 前向；深度单调不减，预算压在折叠真正定型的末端。"""
    depths = default_recycle_depths()

    # 深度 0 意味着那一步的速度场根本没算 —— 采样器会静默跳过它。
    # A depth of 0 means that step's velocity field is never computed; the sampler would
    # silently skip it.
    assert min(depths) >= 1
    assert all(a <= b for a, b in pairwise(depths))
    assert depths[-1] > depths[0]


@pytest.mark.parametrize(
    ("num_steps", "total"),
    [(1, 1), (5, 7), (60, 60), (60, 180), (70, 210), (3, 180)],
)
def test_default_recycle_depths_sum_is_exact_for_any_budget(num_steps: int, total: int) -> None:
    """最大余数法的意义：任何 (步数, 预算) 组合下和都精确相等，不随项数漂移。"""
    depths = default_recycle_depths(num_steps, total)

    assert len(depths) == num_steps
    assert sum(depths) == total
    assert min(depths) >= 1


@pytest.mark.parametrize(("num_steps", "total"), [(0, 10), (-1, 5), (60, 59)])
def test_default_recycle_depths_rejects_impossible_budgets(num_steps: int, total: int) -> None:
    """步数非正、或预算不够每步各走一次 trunk：抛 ValueError 而不是返回含 0 的列表。"""
    with pytest.raises(ValueError):
        default_recycle_depths(num_steps, total)


# =============================================================================
# 采样 / sampling
# =============================================================================


def test_sample_returns_finite_coordinates_of_the_right_shape(
    model: RFD4ProteinaTransformer, config: RFD4Config
) -> None:
    """★ 契约 §5 的第二条 ★ 未训练的 tiny() 上，轨迹坐标有限、形状为 (S,N,3)、final 为 (N,3)。"""
    traj = sample(model, n_tokens=_N_TOKENS, config=config, num_steps=_STEPS, seed=1)

    assert isinstance(traj, Trajectory)
    assert traj.coords.ndim == 3
    assert traj.coords.shape[1:] == (_N_TOKENS, 3)
    assert traj.final.shape == (_N_TOKENS, 3)
    assert np.isfinite(traj.coords).all()
    assert np.isfinite(traj.final).all()
    # float32 是明文约定：轨迹要整个嵌进可视化的单文件 HTML，float64 只会让文件翻倍。
    # float32 is an explicit choice: the trajectory is embedded whole into the viz's
    # single-file HTML, and float64 would double it for no extra information.
    assert traj.coords.dtype == np.float32
    assert traj.final.dtype == np.float32
    assert traj.n_tokens == _N_TOKENS
    assert traj.seed == 1


def test_sample_curve_fields_are_aligned_with_the_frames(
    model: RFD4ProteinaTransformer, config: RFD4Config
) -> None:
    """四条曲线与帧一一对应、二级结构是逐**残基**的 —— 错位一位会让整张图处处错而不报错。"""
    traj = sample(model, n_tokens=_N_TOKENS, config=config, num_steps=_STEPS, seed=1)
    n_frames = traj.frames()

    assert n_frames == traj.coords.shape[0]
    assert len(traj.times) == n_frames
    assert len(traj.velocity_norm) == n_frames
    assert len(traj.rg_nm) == n_frames
    assert len(traj.clashes) == n_frames
    assert len(traj.secondary_structure) == _N_TOKENS
    assert set(traj.secondary_structure) <= {"H", "E", "L"}
    assert all(np.isfinite(v) for v in traj.velocity_norm)
    assert all(rg >= 0.0 for rg in traj.rg_nm)
    assert all(isinstance(c, int) and c >= 0 for c in traj.clashes)


@pytest.mark.parametrize("record_every", [1, 2, 3, 4])
def test_sample_frame_count_matches_record_every(
    model: RFD4ProteinaTransformer, config: RFD4Config, record_every: int
) -> None:
    """★ 契约 §5 点名的一条 ★ 帧数 = 整除的节点数 + 必记的末节点。"""
    # 期望值按**调度器自己的网格长度**算，而不是按 num_steps：末端加密
    # (tail_steps x tail_step_multiplier) 让 4 步实际变成 9 个节点。
    # The expectation is computed from the SCHEDULER's grid length, not from num_steps: the
    # tail refinement turns 4 steps into 9 nodes.
    n_nodes = RFD4ProteinaScheduler(config.bb_ca_scheduler).num_timesteps(_STEPS)
    traj = sample(
        model,
        n_tokens=_N_TOKENS,
        config=config,
        num_steps=_STEPS,
        seed=0,
        record_every=record_every,
    )

    assert traj.frames() == _expected_frames(n_nodes, record_every)


def test_sample_integrates_from_noise_to_design(
    model: RFD4ProteinaTransformer, config: RFD4Config
) -> None:
    """契约 §1.2 的方向：t=0 是纯噪声、t=1 是设计，时间严格递增且端点精确。"""
    traj = sample(model, n_tokens=_N_TOKENS, config=config, num_steps=_STEPS, seed=3)

    assert traj.times[0] == pytest.approx(0.0)
    assert traj.times[-1] == pytest.approx(1.0)
    assert all(a < b for a, b in pairwise(traj.times))
    # final 就是最后一帧，不是另算的一份 —— 可视化滑块停在末帧时看到的必须是成品本身。
    # final IS the last frame rather than a separately computed copy, so a slider parked at
    # the end shows the actual design.
    assert np.array_equal(traj.final, traj.coords[-1])


def test_sample_frames_are_centred(model: RFD4ProteinaTransformer, config: RFD4Config) -> None:
    """每帧在采样器里居中，不留给前端：没居中的帧播放时会绕着一个偏心点甩出去。"""
    traj = sample(model, n_tokens=_N_TOKENS, config=config, num_steps=_STEPS, seed=2)

    assert np.abs(traj.coords.mean(axis=1)).max() == pytest.approx(0.0, abs=1e-5)


def test_sample_is_reproducible_under_a_seed(
    model: RFD4ProteinaTransformer, config: RFD4Config
) -> None:
    """同一个 seed 还原同一条轨迹；换 seed 必须给出不同的设计。"""
    kwargs = {"n_tokens": _N_TOKENS, "config": config, "num_steps": _STEPS}
    first = sample(model, seed=11, **kwargs)
    again = sample(model, seed=11, **kwargs)
    other = sample(model, seed=12, **kwargs)

    assert np.array_equal(first.final, again.final)
    assert first.times == again.times
    assert not np.allclose(first.final, other.final)


def test_sample_restores_the_callers_training_flag(
    config: RFD4Config,
) -> None:
    """★ 安静的回归源 ★ 采样把模型切 eval，结束时必须切回来，否则后续训练少掉 dropout。"""
    torch.manual_seed(0)
    local_model = RFD4ProteinaTransformer(config.transformer)
    local_model.train()

    sample(local_model, n_tokens=8, config=config, num_steps=2, seed=0)
    assert local_model.training

    local_model.eval()
    sample(local_model, n_tokens=8, config=config, num_steps=2, seed=0)
    assert not local_model.training


def test_sample_accepts_an_autoencoder_as_a_consistency_check(
    model: RFD4ProteinaTransformer, config: RFD4Config
) -> None:
    """传入 VAE 时解码一次做诊断，但**不改变**设计：bb_ca 本身就是坐标模态。"""
    torch.manual_seed(0)
    autoencoder = RFD4ProteinaAutoencoder(config.autoencoder)
    autoencoder.train()

    without = sample(model, n_tokens=_N_TOKENS, config=config, num_steps=2, seed=9)
    with_ae = sample(
        model, n_tokens=_N_TOKENS, config=config, num_steps=2, seed=9, autoencoder=autoencoder
    )

    assert np.array_equal(without.final, with_ae.final)
    # VAE 的 train/eval 标志也要还原成调用方交进来的样子，理由与 transformer 那条相同。
    # The VAE's train/eval flag is restored to whatever the caller handed in, for the same
    # reason as the transformer's.
    assert autoencoder.training


def test_sample_refuses_a_latent_dim_mismatch(
    model: RFD4ProteinaTransformer, config: RFD4Config
) -> None:
    """transformer 与 VAE 共用同一个潜空间；对不上就当场抛错，而不是等 decode 报 matmul。"""
    # 不拦的话错误会表现为一个谁也看不懂的矩阵形状错误，而病根远在配置里。
    # Unguarded, the failure surfaces as an unreadable matmul shape error while the actual
    # cause sits in the config, nowhere near the traceback.
    mismatched = dataclasses.replace(
        config.autoencoder, latent_dim=config.autoencoder.latent_dim + 1
    )
    bad_config = dataclasses.replace(config, autoencoder=mismatched)
    torch.manual_seed(0)
    autoencoder = RFD4ProteinaAutoencoder(mismatched)

    with pytest.raises(ValueError):
        sample(model, n_tokens=8, config=bad_config, autoencoder=autoencoder, num_steps=2)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_tokens": 0}, {"n_tokens": 8, "record_every": 0}, {"n_tokens": 8, "num_steps": 0}],
)
def test_sample_rejects_impossible_arguments(
    model: RFD4ProteinaTransformer, config: RFD4Config, kwargs: dict
) -> None:
    """非正的 n_tokens / record_every / num_steps 全部抛 ValueError。"""
    with pytest.raises(ValueError):
        sample(model, config=config, **kwargs)


# =============================================================================
# 轨迹对象 / the trajectory object
# =============================================================================


def _trajectory_kwargs(n_frames: int = 2, n_res: int = 5) -> dict:
    """造一份合法的 ``Trajectory`` 构造参数 / a valid set of Trajectory kwargs."""
    return {
        "times": [0.0, 1.0][:n_frames],
        "coords": np.zeros((n_frames, n_res, 3), dtype=np.float64),
        "velocity_norm": [0.0] * n_frames,
        "rg_nm": [0.0] * n_frames,
        "clashes": [0] * n_frames,
        "final": np.zeros((n_res, 3), dtype=np.float64),
        "secondary_structure": ["L"] * n_res,
        "n_tokens": n_res,
        "seed": 0,
    }


def test_trajectory_accepts_a_consistent_record() -> None:
    """一致的记录正常构造，并把坐标统一降到 float32。"""
    traj = Trajectory(**_trajectory_kwargs())

    assert traj.frames() == 2
    assert traj.coords.dtype == np.float32
    assert traj.final.dtype == np.float32


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("times", [0.0]),
        ("velocity_norm", [0.0, 1.0, 2.0]),
        ("rg_nm", []),
        ("clashes", [0]),
        ("n_tokens", 4),
        ("secondary_structure", ["L", "L"]),
        ("final", np.zeros((4, 3))),
        ("coords", np.zeros((2, 5))),
    ],
)
def test_trajectory_refuses_misaligned_records(field: str, value) -> None:
    """★ 在数据出生的地方拦住错位 ★ 差一位不会报错，只会让第 k 帧配上第 k-1 帧的 Rg。"""
    # 那种图看起来完全正常却处处错位，在浏览器里查到死 —— 所以构造时就必须炸。
    # Such a figure looks entirely normal and is wrong everywhere; it is murder to debug in
    # a browser, so construction is where it has to fail.
    kwargs = _trajectory_kwargs()
    kwargs[field] = value

    with pytest.raises(ValueError):
        Trajectory(**kwargs)


# ==============================================================================================
# recycle_schedule —— 采样器与调用方共用的那一份预算 / the budget callers share with the sampler
# ==============================================================================================


@pytest.mark.parametrize("num_steps", [4, 60, 240])
def test_recycle_schedule_matches_the_grid_the_sampler_integrates(num_steps: int) -> None:
    """长度必须等于**积分区间数**，不是 num_steps —— 末端加密会把两者拉开。"""
    # 这正是 run_demo 以前算错的地方：它按 num_steps 算预算，而采样器按区间算，
    # 于是打印出来和 run.json 里记下来的数字，跟真正跑的那一份对不上。
    # This is exactly what run_demo used to get wrong: it sized the budget by num_steps
    # while the sampler sized it by intervals, so the printed and recorded numbers
    # disagreed with what actually ran.
    cfg = tiny()
    grid = RFD4ProteinaScheduler(cfg.bb_ca_scheduler).timesteps(num_steps)
    depths = recycle_schedule(cfg, num_steps)
    assert len(depths) == grid.numel() - 1


def test_recycle_schedule_preserves_the_upstream_rate() -> None:
    """上游是 60 步 / 180 次 = 每步 3 次；预设的是**速率**，不是总数。"""
    cfg = tiny()
    rate = cfg.recycle_depth_sum / cfg.num_inference_steps
    depths = recycle_schedule(cfg, cfg.num_inference_steps)
    assert sum(depths) / len(depths) == pytest.approx(rate, rel=0.02)
    # 每个区间至少一次 trunk 前向，否则那一步根本没有速度场可用。
    # Every interval needs at least one trunk pass, or that step has no velocity field.
    assert min(depths) >= 1


def test_recycle_schedule_defaults_to_the_config_step_count() -> None:
    """不给 num_steps 时取 config.num_inference_steps / defaults to the config."""
    cfg = tiny()
    assert recycle_schedule(cfg) == recycle_schedule(cfg, cfg.num_inference_steps)
