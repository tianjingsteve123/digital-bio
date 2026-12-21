"""
test_scheduler —— RFD4ProteinaScheduler 的不变量 / the scheduler invariants
===========================================================================

这是什么 / What this is
------------------------
契约 §4.2 列出的全部不变量，**对两套官方调度器各跑一遍** —— 上游把同一个
``RFD4ProteinaScheduler`` 类实例化了两次（bb_ca 一次、local_latents 一次），
两套旋钮完全不同（"1/t"/"log"/k=16/σ=3 对 "tan"/"power"/k=4/σ=12），所以
「在 bb_ca 上成立」不等于「在 local_latents 上成立」。本文件用 parametrize
把每条不变量都钉在两套配置上。
Every invariant contract §4.2 lists, asserted against BOTH official schedulers.
Upstream instantiates the same class twice with completely different knob sets, so
"holds for bb_ca" does not imply "holds for local_latents"; every test here is
parametrised over both.

复现了哪条上游事实 / Which upstream fact this covers
----------------------------------------------------
* 契约 §1 的两套核实过的旋钮值（noise_mode / schedule_mode / tsr_k / tsr_sigma，
  以及共享的 t_lim_ode=0.95 / t_lim_ode_below=0.02 / tail_steps=10 /
  tail_step_multiplier=2）；
* 契约 §1.2 推导出来的流匹配约定 t=0 是噪声、t=1 是干净数据；
* 契约 §4.2 的不变量清单：timesteps 严格递增、端点精确 0/1、长度公式、
  add_noise 的两个端点、noise_scale(1.0)==0。

⚠️ 公式本身是重构 / the FORMULAS are a reconstruction ⚠️
---------------------------------------------------------
上游只公布了旋钮的名字和数值，没有公布 base_grid / shift / noise_scale 的解析形式
（见 ``scheduler.py`` 里每条 ``⚠️ 重构 / RECONSTRUCTION`` 注释）。所以本文件断言的
**数值**（例如 bb_ca 第一步跳到 0.317）是在给**本复现**的重构公式上锁，不是上游事实；
每条这样的断言都在注释里说明了它来自模块自己的文档，不是来自契约 §1。
Upstream publishes the knob names and values but not the analytic forms, so the
numeric assertions below pin THIS reproduction's reconstructed formulas, not upstream
behaviour. Each one says so where it appears.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import pytest
import torch

from rfd4lab.model.config import (
    OFFICIAL_BB_CA_SCHEDULER,
    OFFICIAL_LOCAL_LATENTS_SCHEDULER,
    SchedulerConfig,
)
from rfd4lab.model.scheduler import DEFAULT_NUM_STEPS, RFD4ProteinaScheduler

# ★ 每条测试都跑两遍 ★ 两套旋钮走的是 scheduler 里**不同的分支**（"1/t" vs "tan"、
# "log" vs "power"），只测一套等于只测一半代码。id 用上游的实例名，失败时一眼看出
# 是哪条模态坏了。
# ★ Every test runs twice ★ the two knob sets take DIFFERENT branches inside the
# scheduler, so testing one covers half the code. The ids are upstream's instance names
# so a failure names the broken modality immediately.
OFFICIAL_CONFIGS = [
    pytest.param(OFFICIAL_BB_CA_SCHEDULER, id="bb_ca"),
    pytest.param(OFFICIAL_LOCAL_LATENTS_SCHEDULER, id="local_latents"),
]


def _scheduler(config: SchedulerConfig) -> RFD4ProteinaScheduler:
    """建一个调度器 / build one scheduler; a helper so every test reads the same way."""
    return RFD4ProteinaScheduler(config)


# =============================================================================
# 官方旋钮 / the verified knob values
# =============================================================================


def test_official_knob_values_are_the_verified_ones() -> None:
    """两套官方旋钮逐字等于契约 §1 / both knob sets match contract §1 verbatim."""
    # 这些数字是本文件所有 parametrize 的前提：如果 config.py 被改动，下面每一条
    # 不变量测的就不再是「官方调度器」了，所以先把前提钉死。
    # These numbers underpin every parametrisation below: if config.py drifts, the other
    # tests stop describing the OFFICIAL schedulers, so the premise is pinned first.
    assert (
        OFFICIAL_BB_CA_SCHEDULER.noise_mode,
        OFFICIAL_BB_CA_SCHEDULER.schedule_mode,
        OFFICIAL_BB_CA_SCHEDULER.tsr_k,
        OFFICIAL_BB_CA_SCHEDULER.tsr_sigma,
    ) == ("1/t", "log", 16.0, 3.0)
    assert (
        OFFICIAL_LOCAL_LATENTS_SCHEDULER.noise_mode,
        OFFICIAL_LOCAL_LATENTS_SCHEDULER.schedule_mode,
        OFFICIAL_LOCAL_LATENTS_SCHEDULER.tsr_k,
        OFFICIAL_LOCAL_LATENTS_SCHEDULER.tsr_sigma,
    ) == ("tan", "power", 4.0, 12.0)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_the_four_shared_knobs_are_shared(config: SchedulerConfig) -> None:
    """t_lim_ode / t_lim_ode_below / tail_steps / tail_step_multiplier 两套相同 / shared by both."""
    # 契约 §1 的 "shared:" 那一行。两套调度器只在前四个旋钮上不同 —— 把这条写成测试，
    # 是因为「顺手给 local_latents 调个 tail_steps」是最容易悄悄溜进来的偏差。
    # The "shared:" line of contract §1. The two schedulers differ in the first four knobs
    # only; "just tweak tail_steps for local_latents" is the easiest drift to slip in.
    assert config.t_lim_ode == 0.95
    assert config.t_lim_ode_below == 0.02
    assert config.tail_steps == 10
    assert config.tail_step_multiplier == 2


# =============================================================================
# 时间网格 / the time grid
# =============================================================================


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_base_grid_shape_and_exact_endpoints(config: SchedulerConfig) -> None:
    """base_grid(n) 是 (n+1,)，端点精确 0/1，严格递增 / shape, exact endpoints, monotone."""
    grid = _scheduler(config).base_grid(60)
    assert grid.shape == (61,)
    # 精确相等，不是 approx：scheduler 用仿射归一化就是为了不靠浮点运气命中端点。
    # Exact equality, not approx: the affine rescale in base_grid exists precisely so the
    # endpoints do not depend on rounding luck.
    assert grid[0].item() == 0.0
    assert grid[-1].item() == 1.0
    assert bool((grid[1:] > grid[:-1]).all())


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_shift_fixes_both_endpoints_and_stays_monotone(config: SchedulerConfig) -> None:
    """tsr_k 时间扭曲固定 0/1 且严格单调 / the warp fixes 0 and 1 and never reorders knots."""
    scheduler = _scheduler(config)
    u = torch.linspace(0.0, 1.0, 101)
    warped = scheduler.shift(u)
    assert warped[0].item() == pytest.approx(0.0, abs=1e-7)
    assert warped[-1].item() == pytest.approx(1.0, abs=1e-7)
    # 单调性是这条重构公式被选中的理由之一（见 scheduler.shift 的注释）：扭曲只能改变
    # 疏密，绝不能把时间轴的次序弄反，否则采样会在同一个 t 上来回走。
    # Monotonicity is one of the reasons this reconstructed form was chosen: a warp may
    # redistribute density but must never reorder time, or sampling would revisit a t.
    assert bool((warped[1:] > warped[:-1]).all())


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_timesteps_endpoints_are_exactly_zero_and_one(config: SchedulerConfig) -> None:
    """t[0] 精确 0、t[-1] 精确 1 / the §4.2 endpoint invariant, exactly."""
    times = _scheduler(config).timesteps()
    assert times.ndim == 1
    # 契约 §4.2 写的是「精确」。采样循环按 t=0 是纯噪声、t=1 是干净数据来解释端点
    # （契约 §1.2），差一个 ulp 就意味着最后一步留了一点噪声没去掉。
    # Contract §4.2 says exact. The sampling loop reads the endpoints as "pure noise" and
    # "clean data" (§1.2); being one ulp off means the last step leaves noise behind.
    assert times[0].item() == 0.0
    assert times[-1].item() == 1.0


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_timesteps_are_strictly_increasing(config: SchedulerConfig) -> None:
    """严格递增，没有重复节点 / strictly increasing, no duplicated knots."""
    times = _scheduler(config).timesteps()
    # 重复节点会让 step() 拿到 dt==0：那一步既不前进也不注噪，是一次白跑的前向 ——
    # 不报错，只是悄悄浪费一次 trunk。
    # A duplicated knot hands step() dt==0: no progress, no noise, one trunk pass wasted
    # silently rather than loudly.
    assert bool((times[1:] > times[:-1]).all())


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
@pytest.mark.parametrize("num_steps", [1, 7, 30, DEFAULT_NUM_STEPS, 120])
def test_timesteps_length_matches_the_contract_formula(
    config: SchedulerConfig, num_steps: int
) -> None:
    """长度 == n + min(tail,n)·(mult-1) + 1，且与 num_timesteps 一致 / the §4.2 length formula."""
    scheduler = _scheduler(config)
    # 契约 §4.2 的公式是 n + tail_steps*(mult-1) + 1。scheduler 额外把 tail 夹到 n
    # （冒烟测试会用 num_steps < tail_steps），在 n >= tail_steps 时两者逐字相同 ——
    # 下面的 min() 覆盖的正是这两种情形。
    # Contract §4.2 writes n + tail_steps*(mult-1) + 1; the scheduler additionally clamps
    # tail to n for smoke runs with num_steps < tail_steps. The min() covers both cases
    # and is verbatim the contract formula whenever n >= tail_steps.
    tail = min(config.tail_steps, num_steps)
    expected = num_steps + tail * (config.tail_step_multiplier - 1) + 1
    assert len(scheduler.timesteps(num_steps)) == expected
    # num_timesteps() 的存在理由就是「不建张量也能知道长度」，所以它必须和真张量一致。
    # num_timesteps() exists to answer the length without allocating, so it must agree.
    assert scheduler.num_timesteps(num_steps) == expected


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_default_num_steps_is_the_official_sixty(config: SchedulerConfig) -> None:
    """不传步数时取官方的 60 步 / timesteps() defaults to the official 60 steps (§1)."""
    scheduler = _scheduler(config)
    assert DEFAULT_NUM_STEPS == 60
    # 60 步 + 10 个末端区间各细分 2 份 => 71 个节点。这是整个采样循环的长度。
    # 60 steps plus 10 tail intervals subdivided 2 ways gives 71 knots: the loop length.
    assert torch.equal(scheduler.timesteps(), scheduler.timesteps(DEFAULT_NUM_STEPS))
    assert len(scheduler.timesteps()) == 71


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_tail_refinement_keeps_the_unrefined_knots(config: SchedulerConfig) -> None:
    """细分后的网格仍精确包含原始节点 / the refined grid still contains the coarse knots exactly."""
    scheduler = _scheduler(config)
    coarse = scheduler.shift(scheduler.base_grid(DEFAULT_NUM_STEPS))
    fine = scheduler.timesteps(DEFAULT_NUM_STEPS)
    mult = config.tail_step_multiplier
    head = DEFAULT_NUM_STEPS - config.tail_steps  # 未细分的那一段 / the unrefined prefix
    # scheduler 刻意把**原始**右端点接回去（而不是 lo+(hi-lo)*1.0 重算），所以粗网格的
    # 每个节点都还在。端点 0/1 被单独钉过，所以比较时跳过首尾。
    # The scheduler re-appends the ORIGINAL right knot instead of recomputing it, so every
    # coarse knot survives. The endpoints are pinned separately, hence the [1:-1] slice.
    assert torch.equal(fine[: head + 1][1:], coarse[: head + 1][1:])
    for i in range(head, DEFAULT_NUM_STEPS):
        position = head + (i - head) * mult
        if position == 0 or position == len(fine) - 1:
            continue
        assert fine[position].item() == pytest.approx(coarse[i].item(), abs=1e-7)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_tail_steps_refine_the_clean_end(config: SchedulerConfig) -> None:
    """末端区间比紧挨它的前一个区间细 / the tail intervals are finer than the one just before."""
    times = _scheduler(config).timesteps()
    gaps = times[1:] - times[:-1]
    n_tail_gaps = config.tail_steps * config.tail_step_multiplier
    # 「折叠是在 t→1 那一段定下来的」是 tail_steps 存在的全部理由（契约 §1 的旋钮，
    # scheduler 的注释给了语义）。所以最后那批区间必须真的更细，否则这个旋钮白给。
    # "The fold is decided as t -> 1" is the whole reason tail_steps exists, so the last
    # batch of intervals must genuinely be finer or the knob buys nothing.
    assert float(gaps[-n_tail_gaps:].max()) < float(gaps[-n_tail_gaps - 1])


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_tail_steps_are_clamped_to_num_steps(config: SchedulerConfig) -> None:
    """num_steps < tail_steps 时 tail 被夹住，不报错 / smoke-sized runs clamp instead of raising."""
    scheduler = _scheduler(config)
    times = scheduler.timesteps(3)
    # 冒烟测试、可视化预览都会用 3 步这种尺寸；夹不住就会越界取 t[i+1]。
    # Smoke runs and viz previews use step counts like 3; without the clamp the tail loop
    # would index past the end of the grid.
    assert len(times) == 3 + 3 * (config.tail_step_multiplier - 1) + 1
    assert times[0].item() == 0.0
    assert times[-1].item() == 1.0
    assert bool((times[1:] > times[:-1]).all())


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_timesteps_rejects_zero_steps(config: SchedulerConfig) -> None:
    """num_steps < 1 直接抛错 / a non-positive step count raises instead of returning a stub grid."""
    scheduler = _scheduler(config)
    with pytest.raises(ValueError):
        scheduler.timesteps(0)
    with pytest.raises(ValueError):
        scheduler.base_grid(0)
    with pytest.raises(ValueError):
        scheduler.num_timesteps(-1)


# =============================================================================
# 噪声 / the noise schedule
# =============================================================================


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_noise_scale_is_exactly_zero_at_t_equals_one(config: SchedulerConfig) -> None:
    """noise_scale(1.0) 精确为 0 / the §4.2 invariant: no noise injected at clean data."""
    value = _scheduler(config).noise_scale(1.0)
    # 两条分支都把 0 做成**精确**的：("1/t" 乘了 (1-t) 这个包络，"tan" 落在 tan(0)。)
    # 精确为零很重要 —— 最后一步哪怕注入 1e-8 的噪声，也是在成品主链上加抖动。
    # Both branches make the zero EXACT: the "1/t" branch carries a (1-t) envelope and the
    # "tan" branch lands on tan(0). Exactness matters: even 1e-8 of noise on the final step
    # is jitter applied to the finished backbone.
    assert float(value) == 0.0


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_noise_scale_equals_sigma_at_the_midpoint(config: SchedulerConfig) -> None:
    """t=0.5 处两条重构曲线都等于 tsr_sigma / both reconstructed curves pass through sigma at 0.5."""
    # ⚠️ 这是**本复现**两条重构公式的性质，不是上游事实（scheduler.py 的注释已声明）：
    #    sigma·(1-t)/t 和 sigma·tan(pi/2·(1-t)) 在 t=0.5 处都退化成 sigma。
    #    它把 tsr_sigma 固定成「半程噪声强度」这个可解释的量，可视化的图例直接用它。
    # ⚠️ A property of THIS reproduction's two reconstructed formulas, not an upstream
    #    fact: both collapse to sigma at t=0.5, which pins tsr_sigma to the readable
    #    meaning "the noise scale at the half-way point" that the viz legend uses.
    assert float(_scheduler(config).noise_scale(0.5)) == pytest.approx(config.tsr_sigma, rel=1e-5)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_noise_scale_is_finite_and_non_negative_on_the_whole_grid(
    config: SchedulerConfig,
) -> None:
    """整条网格上有限且非负，t=0 的极点被守住 / finite and >= 0 everywhere, pole included."""
    scheduler = _scheduler(config)
    values = scheduler.noise_scale(scheduler.timesteps())
    # t=0 是两条重构曲线的极点（"1/t" 除零、"tan" 过极点）。scheduler 用 _T_EPS 挡住它。
    # ★ 负值比 NaN 更危险 ★ float32 的 pi/2 向上舍入，t=0 时 tan 会越过极点变成大负数；
    # 负的噪声强度不报错，只会把采样悄悄带偏（scheduler.noise_scale 的注释讲了这件事）。
    # t=0 is the pole of both reconstructed curves and _T_EPS guards it. ★ A negative value
    # is worse than a NaN ★ pi/2 rounds up in float32, so an unguarded tan at t=0 lands past
    # the pole and returns a large negative — which raises nothing and silently inverts the
    # sampler.
    assert bool(torch.isfinite(values).all())
    assert float(values.min()) >= 0.0


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_noise_scale_decreases_towards_clean_data(config: SchedulerConfig) -> None:
    """噪声强度沿 t 单调不增 / noise decays monotonically as t -> 1 (clean data)."""
    scheduler = _scheduler(config)
    values = scheduler.noise_scale(torch.linspace(0.05, 1.0, 50))
    # 契约 §4.2 只要求「t→1 时趋于 0」，但单调性是这条语义真正的内容：越靠近干净数据
    # 注的噪声越少。非单调的曲线会在某个 t 上重新把结构打散。
    # Contract §4.2 only asks for "-> 0 as t -> 1", but monotonicity is what that means in
    # practice: a non-monotone curve would re-scatter structure at some intermediate t.
    assert bool((values[1:] <= values[:-1] + 1e-6).all())


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_noise_scale_accepts_floats_and_tensors_alike(config: SchedulerConfig) -> None:
    """标量与张量输入一致 / a float and a 0-d tensor give the same answer, shapes preserved."""
    scheduler = _scheduler(config)
    assert float(scheduler.noise_scale(0.3)) == pytest.approx(
        float(scheduler.noise_scale(torch.tensor(0.3))), rel=1e-6
    )
    assert scheduler.noise_scale(torch.rand(4)).shape == (4,)


# =============================================================================
# ODE / SDE 分区 / the deterministic bands
# =============================================================================


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_is_ode_step_covers_both_ends(config: SchedulerConfig) -> None:
    """两端确定性、中间注噪 / deterministic outside both limits, stochastic in between."""
    scheduler = _scheduler(config)
    # 边界取闭区间：契约 §4.2 写的是 t >= t_lim_ode 或 t <= t_lim_ode_below。
    # The bounds are inclusive, exactly as contract §4.2 states them.
    assert scheduler.is_ode_step(0.0)
    assert scheduler.is_ode_step(config.t_lim_ode_below)
    assert not scheduler.is_ode_step(config.t_lim_ode_below + 1e-3)
    assert not scheduler.is_ode_step(0.5)
    assert not scheduler.is_ode_step(config.t_lim_ode - 1e-3)
    assert scheduler.is_ode_step(config.t_lim_ode)
    assert scheduler.is_ode_step(1.0)


def test_the_two_schedulers_spend_their_steps_very_differently() -> None:
    """k=16 与 k=4 把步数花在不同地方 / the measured consequence documented in scheduler.py."""
    # ⚠️ 这些计数是**本复现**重构公式的实测结果，不是上游数字 —— scheduler.shift 的注释
    #    里逐字记着它们（bb_ca 下端 1 / 上端 45、local_latents 5 / 55 / 11，第一步跳到
    #    0.317）。写成测试是因为它们直接决定轨迹动画的样子：bb_ca 的第一帧是一次大跳。
    # ⚠️ These counts are measured properties of THIS reproduction's formulas, recorded
    #    verbatim in scheduler.shift's comment, not upstream claims. They are pinned here
    #    because they decide what the trajectory movie looks like: bb_ca's first frame is
    #    one big jump.
    bb_ca = RFD4ProteinaScheduler(OFFICIAL_BB_CA_SCHEDULER)
    local_latents = RFD4ProteinaScheduler(OFFICIAL_LOCAL_LATENTS_SCHEDULER)

    bb_times = bb_ca.timesteps().tolist()
    ll_times = local_latents.timesteps().tolist()
    assert bb_times[1] == pytest.approx(0.317, abs=5e-3)
    assert sum(1 for t in bb_times if t <= OFFICIAL_BB_CA_SCHEDULER.t_lim_ode_below) == 1
    assert sum(1 for t in bb_times if t >= OFFICIAL_BB_CA_SCHEDULER.t_lim_ode) == 45
    assert sum(1 for t in ll_times if t <= OFFICIAL_LOCAL_LATENTS_SCHEDULER.t_lim_ode_below) == 5
    assert sum(1 for t in ll_times if t >= OFFICIAL_LOCAL_LATENTS_SCHEDULER.t_lim_ode) == 11
    # 直接的后果：bb_ca 的随机步比 local_latents 少得多。
    # The consequence: bb_ca takes far fewer stochastic steps than local_latents.
    assert sum(1 for t in bb_times if not bb_ca.is_ode_step(t)) == 25
    assert sum(1 for t in ll_times if not local_latents.is_ode_step(t)) == 55


# =============================================================================
# 前向加噪与目标速度 / the §1.2 convention
# =============================================================================


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_add_noise_endpoints_are_exact(config: SchedulerConfig) -> None:
    """t=0 给噪声、t=1 给干净数据，都是精确相等 / the §4.2 endpoint invariants, exactly."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    clean, noise = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    # ★ 这两条就是契约 §1.2 的方向 ★ t=0 是纯噪声、t=1 是干净数据。反过来约定的话，
    # 官方那行 estimate = state + (1-t)*velocity 就不再是恒等式了。
    # ★ These two lines ARE the §1.2 direction ★ t=0 is pure noise and t=1 is clean data;
    # under the opposite convention the official estimate line stops being an identity.
    assert torch.equal(scheduler.add_noise(clean, noise, 0.0), noise)
    assert torch.equal(scheduler.add_noise(clean, noise, 1.0), clean)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_add_noise_broadcasts_a_per_sample_time(config: SchedulerConfig) -> None:
    """(B,) 的 t 按样本广播 / a (B,) time broadcasts over tokens and channels, as the loss does."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    clean, noise = torch.randn(3, 4, 8), torch.randn(3, 4, 8)
    times = torch.tensor([0.0, 0.5, 1.0])
    state = scheduler.add_noise(clean, noise, times)
    assert state.shape == clean.shape
    # 官方损失写的是 times[..., None, None]，训练时每个样本一个 t。逐样本检查，确保
    # 广播没有把第 0 个样本的 t 套到全 batch（那种错只会表现为「loss 不降」）。
    # The official loss writes times[..., None, None]: one t per sample at training time.
    # Checking sample-wise catches a broadcast that silently applies t[0] to the batch.
    assert torch.equal(state[0], noise[0])
    assert torch.equal(state[2], clean[2])
    assert torch.allclose(state[1], 0.5 * noise[1] + 0.5 * clean[1], atol=1e-6)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_target_velocity_is_constant_along_the_path(config: SchedulerConfig) -> None:
    """v* = clean - noise，且 x_t + (1-t)·v* 在任何 t 上都还原 clean / the §1.2 identity."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    clean, noise = torch.randn(2, 6, 3), torch.randn(2, 6, 3)
    velocity = scheduler.target_velocity(clean, noise)
    assert torch.equal(velocity, clean - noise)
    # ★ 这就是契约 §1.2 那条推导 ★ 官方损失 estimate = state + (1-t)*velocity 在**任何**
    # t 上都必须还原干净样本。这里不经过 losses.py，直接用调度器自己验一遍，所以这条
    # 恒等式的两端（add_noise 与 target_velocity）都被锁住了。
    # ★ The §1.2 derivation ★ the official estimate line must return the clean sample at
    # EVERY t. Verified here through the scheduler alone, which pins both halves of the
    # identity (add_noise and target_velocity) without going through losses.py.
    for t in (0.0, 0.17, 0.5, 0.83, 1.0):
        state = scheduler.add_noise(clean, noise, t)
        assert torch.allclose(state + (1.0 - t) * velocity, clean, atol=1e-5)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_add_noise_and_target_velocity_reject_mismatched_shapes(
    config: SchedulerConfig,
) -> None:
    """形状不一致要报错，不能让 torch 广播出一个错张量 / refuse silent broadcasting."""
    scheduler = _scheduler(config)
    clean, wrong = torch.randn(2, 5, 3), torch.randn(2, 5, 1)
    # (B,N,3) 对 (B,N,1) 会广播成功，产出一个看着合理的张量 —— 下游只表现为
    # 「loss 不降」，极难回溯。所以这里要的是一条明确的异常。
    # (B,N,3) against (B,N,1) broadcasts happily into a plausible-looking tensor, and
    # downstream that shows up only as "the loss does not go down".
    with pytest.raises(ValueError):
        scheduler.add_noise(clean, wrong, 0.5)
    with pytest.raises(ValueError):
        scheduler.target_velocity(clean, wrong)


# =============================================================================
# 积分一步 / one integration step
# =============================================================================


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_step_is_plain_euler_on_ode_steps(config: SchedulerConfig) -> None:
    """两端的确定性步就是 x + v·dt，不注噪 / the ODE bands are bit-for-bit plain Euler."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    state, velocity = torch.randn(2, 5, 3), torch.randn(2, 5, 3)
    t_cur, t_next = config.t_lim_ode + 0.01, config.t_lim_ode + 0.03
    assert scheduler.is_ode_step(t_cur)
    stepped = scheduler.step(state, velocity, t_cur, t_next)
    assert torch.allclose(stepped, state + velocity * (t_next - t_cur), atol=1e-6)
    # 没有 generator 也完全可复现 —— 确定性步压根没碰随机数发生器。
    # Reproducible without a generator: a deterministic step never touches the RNG.
    assert torch.equal(stepped, scheduler.step(state, velocity, t_cur, t_next))


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_step_injects_sqrt_dt_noise_on_stochastic_steps(config: SchedulerConfig) -> None:
    """中段的 SDE 步叠 sigma·sqrt(dt)·eps / the Euler-Maruyama diffusion term, scaled by sqrt(dt)."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    state, velocity = torch.randn(2, 64, 3), torch.randn(2, 64, 3)
    t_cur, t_next = 0.5, 0.52
    assert not scheduler.is_ode_step(t_cur)

    drift = state + velocity * (t_next - t_cur)
    stepped = scheduler.step(
        state, velocity, t_cur, t_next, generator=torch.Generator().manual_seed(0)
    )
    residual = stepped - drift
    # 残差应当是一个 std = churn · clamp(noise_scale/tsr_sigma, 0, 1) · sqrt(dt) 的高斯。
    #
    # ⚠️ 这里断言的是**归一化之后**的口径，不是 sigma·sqrt(dt)。原因是实测：把
    #    tsr_sigma 当绝对幅度读，在 t=0.317 处每步要注入 2.65 nm 的噪声，而整条 96 残基
    #    主链的回旋半径只有 1.25 nm —— 真实 GPU 采样出来的 CA-CA 键长是 4.99 nm
    #    （理想 0.38）；同一份权重关掉注噪立刻给出 0.350 nm。
    #    见 SchedulerConfig.churn 的注释。
    # ⚠️ Asserts the NORMALISED contract, not sigma*sqrt(dt): reading tsr_sigma as an
    #    absolute amplitude injects 2.65 nm per step into a chain of radius 1.25 nm and
    #    measurably destroys sampling (4.99 nm bonds vs 0.350 nm with noise off).
    #
    # 容差 15%：384 个样本的标准差估计本身就有约 4% 的抖动，这里只要确认量级与缩放对。
    # A 15% tolerance: the sample std of 384 draws wobbles by ~4% on its own.
    shape = min(float(scheduler.noise_scale(t_cur)) / abs(config.tsr_sigma), 1.0)
    expected = config.churn * shape * math.sqrt(t_next - t_cur)
    assert float(residual.std()) == pytest.approx(expected, rel=0.15)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_churn_zero_makes_every_step_deterministic(config: SchedulerConfig) -> None:
    """churn=0 时采样退化成纯概率流 ODE / churn=0 is the pure probability-flow ODE."""
    # 这是上面那条修复的另一半：幅度旋钮必须能被完全关掉，否则"纯 ODE"这个对照组
    # 就不存在 —— 而正是那个对照组把 bug 定位到了注噪口径上。
    # The other half of the fix: the amplitude knob must be fully switchable off, or the
    # pure-ODE control that localised the bug would not exist.
    scheduler = _scheduler(dataclasses.replace(config, churn=0.0))
    state, velocity = torch.randn(2, 32, 3), torch.randn(2, 32, 3)
    t_cur, t_next = 0.5, 0.52
    assert not scheduler.is_ode_step(t_cur)
    stepped = scheduler.step(
        state, velocity, t_cur, t_next, generator=torch.Generator().manual_seed(0)
    )
    assert torch.allclose(stepped, state + velocity * (t_next - t_cur), atol=1e-7)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_the_noise_amplitude_is_capped_on_the_noisy_side(config: SchedulerConfig) -> None:
    """注噪幅度封顶在 churn·sqrt(dt) / the clamp caps the pole — the bug fix, regression-tested."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    state, velocity = torch.randn(2, 64, 3), torch.randn(2, 64, 3)

    def residual_std(t_cur: float, t_next: float) -> float:
        """一步 SDE 之后残差的样本标准差 / the sample std of one stochastic step's residual."""
        stepped = scheduler.step(
            state, velocity, t_cur, t_next, generator=torch.Generator().manual_seed(0)
        )
        return float((stepped - (state + velocity * (t_next - t_cur))).std())

    # ★ 这是那个 bug 的另一半回归测试 ★ 把 tsr_sigma 当绝对幅度读时，t 越小注噪越狂暴
    # （t=0.317 处每步 2.65 nm，而整条 96 残基链的回旋半径只有 1.25 nm），实测把 CA-CA
    # 键长炸到 4.99 nm。归一化之后 clamp 把噪声端封顶在 churn·sqrt(dt)：上面那条测的是
    # 「关掉之后确实是 0」，这条测的是「开着的时候确实有上限」。
    # ★ The other half of that bug's regression test ★ read as an absolute amplitude,
    # tsr_sigma gets wilder as t shrinks (2.65 nm per step into a chain of radius 1.25 nm)
    # and measurably blew the CA-CA bond out to 4.99 nm. After normalisation the clamp caps
    # the noisy end at churn*sqrt(dt): the previous test pins "off means zero", this one
    # pins "on means bounded".
    cap = config.churn * math.sqrt(0.02)
    assert residual_std(0.10, 0.12) == pytest.approx(cap, rel=0.15)
    # 干净端仍按形状衰减，严格低于上限 —— clamp 只封顶，没有把曲线压平。
    # The clean end still decays with the shape factor, strictly below the cap: the clamp
    # caps, it does not flatten the curve.
    assert residual_std(0.80, 0.82) < 0.5 * cap


def test_both_modalities_share_one_amplitude_knob() -> None:
    """两条调度器共用同一个 churn / one amplitude scale for both modalities, by construction."""
    # tsr_sigma 在两条模态上差 4 倍（3.0 对 12.0），但归一化之后它只是**形状**参数：
    # 两条曲线在 t=0.5 处都等于 1，幅度完全由 churn 决定。共用一个 churn 正是「bb_ca 与
    # local_latents 的注噪强度可比」这件事的全部依据。
    # ⚠️ churn 本身是本复现加的旋钮，不是契约 §1 的上游事实 —— 见 SchedulerConfig.churn。
    # tsr_sigma differs 4x between the modalities, but after normalisation it is only a
    # SHAPE parameter: both curves equal 1 at t=0.5 and the amplitude is churn alone.
    # Sharing one churn is the entire basis for the two modalities' noise being comparable.
    # ⚠️ churn is this reproduction's own knob, not an upstream §1 fact.
    assert OFFICIAL_BB_CA_SCHEDULER.churn == OFFICIAL_LOCAL_LATENTS_SCHEDULER.churn
    assert OFFICIAL_BB_CA_SCHEDULER.tsr_sigma != OFFICIAL_LOCAL_LATENTS_SCHEDULER.tsr_sigma


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_step_is_reproducible_through_the_generator(config: SchedulerConfig) -> None:
    """同一个 seed 给同一条轨迹 / the same seed gives the same step; different seeds differ."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    state, velocity = torch.randn(2, 5, 3), torch.randn(2, 5, 3)

    def once(seed: int) -> torch.Tensor:
        """用指定 seed 走一步随机 Euler / one stochastic step under a given seed."""
        return scheduler.step(
            state, velocity, 0.5, 0.52, generator=torch.Generator().manual_seed(seed)
        )

    # ★ 可复现采样的全部要求就是这一条 ★ randn_like 收不了 generator，所以 scheduler 用
    # empty_like().normal_(generator=...)；这条测试锁住的就是那个选择。
    # ★ This is the whole requirement for reproducible sampling ★ randn_like takes no
    # generator, which is why the scheduler uses empty_like().normal_(generator=...).
    assert torch.equal(once(1234), once(1234))
    assert not torch.equal(once(1234), once(4321))


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_step_rejects_backwards_time(config: SchedulerConfig) -> None:
    """t_next < t_cur 立刻报错，不让 sqrt(负数) 变成 NaN / refuse to integrate backwards."""
    scheduler = _scheduler(config)
    state = torch.randn(2, 5, 3)
    # 采样严格沿 t: 0 → 1 积分。吞掉这个错误的话 sqrt(dt) 会产出 NaN，一路传到采样结束
    # 才被发现，那时已经分不清是哪一步坏的。
    # Sampling integrates strictly 0 -> 1. Swallowing this would make sqrt(dt) a NaN that
    # only surfaces at the end of the run, by which point the culprit step is lost.
    with pytest.raises(ValueError):
        scheduler.step(state, state, 0.6, 0.4)


@pytest.mark.parametrize("config", OFFICIAL_CONFIGS)
def test_a_full_sweep_of_the_grid_stays_finite(config: SchedulerConfig) -> None:
    """沿整条官方网格走完 60 步不出 NaN / a full 60-step sweep stays finite end to end."""
    scheduler = _scheduler(config)
    torch.manual_seed(0)
    times = scheduler.timesteps().tolist()
    state = torch.randn(1, 16, 3)
    generator = torch.Generator().manual_seed(7)
    # 这是采样循环的最小复刻：t=0 的纯噪声出发，逐步走到 t=1。它同时覆盖了下端 ODE 区
    # （噪声项的极点就在那里）和末端加密的 20 个小步。
    # The smallest possible replica of the sampling loop: start from pure noise at t=0 and
    # walk to t=1. It covers the bottom ODE band, where the noise term has its pole, and
    # the 20 refined tail steps.
    for t_cur, t_next in itertools.pairwise(times):
        state = scheduler.step(state, torch.zeros_like(state), t_cur, t_next, generator=generator)
    assert bool(torch.isfinite(state).all())


# =============================================================================
# 构造期校验 / construction-time validation
# =============================================================================


@pytest.mark.parametrize(
    "override",
    [
        {"noise_mode": "linear"},
        {"noise_mode": "1/T"},
        {"schedule_mode": "cosine"},
        {"tsr_k": 0.0},
        {"tsr_k": -1.0},
        {"tail_steps": -1},
        {"tail_step_multiplier": 0},
    ],
)
def test_rejects_knob_values_upstream_never_publishes(override: dict[str, object]) -> None:
    """未知或非法旋钮在构造期就抛错 / unknown knobs raise at construction, never silently."""
    # ★ 这是整个仓库对「静默失败」的立场 ★ 放行一个未知 mode 只会悄悄落进另一条分支，
    # 跑出一条看着合理、实则错误的时间轴 —— 和上游 LoRA 目标名写错时 PEFT 匹配到 0 个
    # 模块却不报错是同一类问题（契约 §1）。拒绝，不是容忍。
    # ★ The repository's stance on silent failure ★ an unknown mode would fall through to
    # the other branch and produce a plausible-but-wrong schedule — the same class of bug
    # as upstream's LoRA targets matching zero modules without raising (contract §1).
    bad = dataclasses.replace(OFFICIAL_BB_CA_SCHEDULER, **override)
    with pytest.raises(ValueError):
        RFD4ProteinaScheduler(bad)


def test_repr_names_the_knobs_for_the_viz_panel() -> None:
    """__repr__ 带上四个旋钮，可视化的 facts 面板直接用 / the one-line summary carries the knobs."""
    text = repr(RFD4ProteinaScheduler(OFFICIAL_BB_CA_SCHEDULER))
    for fragment in ("1/t", "log", "16.0", "3.0"):
        assert fragment in text
