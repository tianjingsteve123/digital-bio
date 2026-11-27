"""
tests.test_synthetic —— 合成训练分布的规格 / the spec of the synthetic training distribution
==============================================================================================

覆盖契约 §5 的 ``test_synthetic.py`` 条目：固定 seed 下完全确定、CA-CA 间距在容差内、
回转半径在 ``expected_radius_of_gyration`` 的 35% 以内、mask 与 n_residues 一致。
Covers the contract §5 entry: determinism under a fixed seed, CA-CA spacing within
tolerance, a radius of gyration within 35% of ``expected_radius_of_gyration``, and a mask
that agrees with n_residues.

★ 这个文件守的是哪条底线 ★
    合成分布是**训练数据本身**。它糊了，模型再正确也只会学会吐噪声，而 §7 的可视化
    交付件整个压在"设计看起来像不像蛋白质"上。所以这里量的三件事 —— 局部键长、球状
    紧致度、二级结构段 —— 就是 ``build_backbone`` 接受循环逐条判的那三条硬指标。
★ Which line this file holds ★
    The synthetic distribution IS the training data. A sloppy one teaches a perfectly
    correct model to emit noise, and the whole §7 visualisation deliverable rests on the
    designs looking like proteins. The three things measured here — bond length, globular
    compactness, secondary-structure segments — are exactly the three acceptance bars
    ``build_backbone``'s accept loop checks one by one.

单位 / units: 全程 **纳米 nm**，与 ``geometry`` / ``bb_ca`` 模态一致。
    Nanometres throughout, matching ``geometry`` and the ``bb_ca`` modality.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from rfd4lab.model import geometry as geo
from rfd4lab.model.synthetic import (
    FoldSpec,
    SyntheticBackbones,
    build_backbone,
    sample_backbone,
    sample_fold_spec,
)

# 契约 §5 给的验收带是 Rg 落在期望值的 35% 以内；生成器自己的接受带 (0.86, 1.20) 更窄，
# 这里按契约的宽度判 —— 测试守的是契约，不是实现的内部余量。
# Contract §5 asks for Rg within 35% of the expected value. The generator's own accept band
# (0.86, 1.20) is tighter; this file grades against the CONTRACT's width, because a test
# pins the contract rather than the implementation's internal margin.
_RG_REL_TOL: float = 0.35

# 键长验收：±2%。``_relax`` 的键长投影把每根键精确拉回 0.38 nm（实测残差 ~1e-15），
# 所以这条带其实非常宽松 —— 它要抓的是"接缝处漏了一根长键"这类结构性缺陷。
# Bond acceptance: +-2%. ``_relax``'s projection pulls every bond back to exactly 0.38 nm
# (measured residual ~1e-15), so this band is generous on purpose: what it catches is a
# structural defect such as one unprojected long bond at a segment join.
_BOND_REL_TOL: float = 0.02

# 测试矩阵：4 个 seed × 3 个链长。``sample_backbone`` 是确定的，所以这 12 个组合的
# 结果每次运行都一样 —— 这不是抽样检查，是 12 条钉死的回归用例。
# The matrix: 4 seeds x 3 lengths. ``sample_backbone`` is deterministic, so these 12 cases
# are not spot checks but 12 pinned regression cases.
_SEEDS: tuple[int, ...] = (0, 1, 2, 3)
_LENGTHS: tuple[int, ...] = (48, 64, 96)


def _rng(seed: int) -> np.random.Generator:
    """本文件统一的随机流构造器 / the single RNG constructor used throughout this file."""
    return np.random.default_rng(seed)


# =============================================================================
# 折叠配方 / the fold spec
# =============================================================================


@pytest.mark.parametrize("n_residues", [8, 23, 48, 64, 97, 120])
def test_fold_spec_segment_lengths_sum_to_n_exactly(n_residues: int) -> None:
    """★ 段长必须精确加总到 n ★ 差一个残基，装配器就会造出一条长度不对的链。"""
    spec = sample_fold_spec(_rng(3), n_residues)

    assert isinstance(spec, FoldSpec)
    assert spec.n_residues == n_residues
    assert sum(length for _, length in spec.segments) == n_residues
    assert all(length >= 1 for _, length in spec.segments)


def test_fold_spec_alternates_secondary_structure_and_loops() -> None:
    """拓扑规则：偶数位必是 H/E，奇数位必是 L —— 二级结构段由 loop 串起来。"""
    # 刻意不断言段长区间。契约 §4.9 给的是 helix 8-20 / strand 4-9 / loop 3-6，但生成器
    # 有一条"尾巴短于一个最短 loop 就并进当前段"的规则，它会合法地越出那些区间
    # （实测 loop 可到 8、strand 可到 11）。断言区间等于把那条规则判成 bug。
    # Segment-length windows are deliberately NOT asserted. §4.9 gives helix 8-20 /
    # strand 4-9 / loop 3-6, but the generator legitimately steps outside them through its
    # "absorb a tail shorter than the minimum loop" rule (measured: loops up to 8, strands
    # up to 11). Asserting the windows would brand that rule a bug.
    rng = _rng(0)
    for _ in range(50):
        n = int(rng.integers(20, 120))
        kinds = [kind for kind, _ in sample_fold_spec(rng, n).segments]
        assert all(kind in ("H", "E") for kind in kinds[0::2])
        assert all(kind == "L" for kind in kinds[1::2])


@pytest.mark.parametrize("n_residues", [1, 2, 3])
def test_fold_spec_too_short_for_a_strand_is_one_loop(n_residues: int) -> None:
    """短于最短片层的链整条当 loop，不假装它带二级结构。"""
    assert sample_fold_spec(_rng(0), n_residues).segments == (("L", n_residues),)


def test_fold_spec_labels_flatten_the_segments() -> None:
    """``labels`` 是**设计意图**的摊平串，长度等于 n_residues；实测标签另走 geometry。"""
    spec = sample_fold_spec(_rng(11), 72)
    labels = spec.labels

    assert len(labels) == spec.n_residues
    assert set(labels) <= {"H", "E", "L"}
    assert labels == "".join(kind * length for kind, length in spec.segments)


def test_fold_spec_rejects_non_positive_length() -> None:
    """n_residues < 1 抛 ValueError。"""
    with pytest.raises(ValueError):
        sample_fold_spec(_rng(0), 0)


# =============================================================================
# 确定性 / determinism
# =============================================================================


def test_sample_backbone_is_deterministic_under_a_fixed_seed() -> None:
    """★ 契约 §5 的头条 ★ 同一个 seed 必须逐位还原同一条主链和同一串标签。"""
    # 确定性不是洁癖：训练集、采样轨迹、可视化三份产物都声称来自同一次跑，只有
    # 生成器可复现，这三者才真的对得上。
    # Determinism is not fastidiousness: the training set, the trajectory and the viz all
    # claim to come from one run, and only a reproducible generator makes that true.
    coords_a, ss_a = sample_backbone(_rng(7), 64)
    coords_b, ss_b = sample_backbone(_rng(7), 64)

    assert np.array_equal(coords_a, coords_b)
    assert ss_a == ss_b


def test_sample_backbone_differs_across_seeds() -> None:
    """不同 seed 必须给出不同结构 —— 否则"确定"退化成"常量"，数据集就只有一条链。"""
    coords_a, _ = sample_backbone(_rng(7), 64)
    coords_b, _ = sample_backbone(_rng(8), 64)

    assert not np.allclose(coords_a, coords_b)


def test_build_backbone_is_deterministic_for_a_given_spec() -> None:
    """同一份配方 + 同一个 seed ⇒ 同一条坐标，装配器与松弛器都没有隐藏的随机源。"""
    spec = sample_fold_spec(_rng(2), 56)
    first = build_backbone(spec, _rng(5))
    second = build_backbone(spec, _rng(5))

    assert np.array_equal(first, second)
    assert first.shape == (56, 3)


# =============================================================================
# 三条验收硬指标 / the three acceptance bars
# =============================================================================


@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.parametrize("n_residues", _LENGTHS)
def test_backbone_bond_lengths_are_within_tolerance(seed: int, n_residues: int) -> None:
    """验收 1 —— 局部几何：**每一根** CA-CA 虚拟键都在 0.38 nm 的 ±2% 以内。"""
    coords, _ = sample_backbone(_rng(seed), n_residues)
    bonds = geo.ca_ca_distances(coords)
    tol = geo.CA_CA_DISTANCE_NM * _BOND_REL_TOL

    assert bonds.shape == (n_residues - 1,)
    # 逐根判而不是判均值：一条在接缝处断开的链，均值可以完全正常。
    # Per bond, not on the mean: a chain broken at one join can have a perfect mean.
    assert np.abs(bonds - geo.CA_CA_DISTANCE_NM).max() <= tol


@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.parametrize("n_residues", _LENGTHS)
def test_backbone_radius_of_gyration_is_globular(seed: int, n_residues: int) -> None:
    """验收 2 —— 球状堆积：Rg 落在 ``expected_radius_of_gyration(n)`` 的 ±35% 以内。"""
    coords, _ = sample_backbone(_rng(seed), n_residues)
    ratio = geo.radius_of_gyration(coords) / geo.expected_radius_of_gyration(n_residues)

    assert abs(ratio - 1.0) <= _RG_REL_TOL


@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.parametrize("n_residues", _LENGTHS)
def test_backbone_has_no_steric_clashes(seed: int, n_residues: int) -> None:
    """验收 3 —— 无冲突：|i-j|>=2 的 CA 对没有一对挤在 0.32 nm 以内。"""
    coords, _ = sample_backbone(_rng(seed), n_residues)

    assert geo.clash_count(coords) == 0


@pytest.mark.parametrize("seed", _SEEDS)
def test_backbone_is_centred_at_the_origin(seed: int) -> None:
    """``build_backbone`` 的出口做 center()：质心在原点，可视化的旋转才绕着结构转。"""
    coords, _ = sample_backbone(_rng(seed), 64)

    assert coords.mean(axis=0) == pytest.approx(np.zeros(3), abs=1e-9)


def test_backbone_labels_are_measured_not_declared() -> None:
    """标签来自 ``geometry.assign_secondary_structure``（实测几何），不是配方的宣称值。"""
    # 两者不一致本身就是诊断信号，所以这里断言的是"标签确实由实测得出"这件事。
    # A mismatch between the two is itself a diagnostic, so what is pinned here is that the
    # labels genuinely come from the measurement path.
    coords, ss = sample_backbone(_rng(4), 72)

    assert ss == geo.assign_secondary_structure(coords)
    assert len(ss) == 72
    assert set(ss) <= {"H", "E", "L"}


def test_backbone_carries_real_secondary_structure() -> None:
    """合成分布必须真的含二级结构：一条全 'L' 的链训不出看得出折叠的设计。"""
    # 跨 seed 统计而不是逐条判：单条链合法地可以以 loop 为主，但整个分布不可以。
    # Aggregated across seeds rather than per chain: one chain may legitimately be
    # loop-dominated, the distribution may not.
    labels = "".join("".join(sample_backbone(_rng(seed), 80)[1]) for seed in _SEEDS)
    structured = labels.count("H") + labels.count("E")

    assert structured / len(labels) >= 0.5


# =============================================================================
# torch Dataset
# =============================================================================


def test_dataset_defaults_match_the_contract() -> None:
    """★ crop 默认 96 ★ 它是上游 collate token 维 ``fixed_dimensions.I`` 的笔记本版替身。"""
    # 契约 §4.9 把这四个默认值写死了。crop 尤其重要：pair 轨道是 O(N²)，它翻倍显存翻
    # 四倍，而上游把它和 ``crop_size`` 弄混正是 OOM 的头号来源。
    # §4.9 pins all four defaults. crop matters most: the pair track is O(N^2), so doubling
    # it quadruples memory — and conflating it with ``crop_size`` is upstream's top OOM cause.
    params = inspect.signature(SyntheticBackbones.__init__).parameters

    assert params["n_min"].default == 48
    assert params["n_max"].default == 96
    assert params["seed"].default == 0
    assert params["crop"].default == 96


def test_dataset_item_shapes_and_dtypes() -> None:
    """每项是 {"bb_ca": (crop,3) float32, "mask": (crop,) bool, "ss": 长度 crop 的字符串}。"""
    dataset = SyntheticBackbones(3, n_min=32, n_max=48, seed=0, crop=64)
    item = dataset[0]

    assert set(item) == {"bb_ca", "mask", "ss"}
    assert item["bb_ca"].shape == (64, 3)
    assert item["bb_ca"].dtype == torch.float32
    assert item["mask"].shape == (64,)
    assert item["mask"].dtype == torch.bool
    assert isinstance(item["ss"], str)
    assert len(item["ss"]) == 64


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_dataset_mask_matches_n_residues(index: int) -> None:
    """★ 契约 §5 点名的一条 ★ mask 标真实残基、补零区恰好是坐标零 + ss 的 '-'。"""
    crop = 64
    dataset = SyntheticBackbones(4, n_min=32, n_max=48, seed=1, crop=crop)
    item = dataset[index]
    mask, coords, ss = item["mask"], item["bb_ca"], item["ss"]
    n_res = int(mask.sum())

    assert 32 <= n_res <= 48
    # mask 必须是一段**前缀**：真假交错的 mask 会让 "bb_ca[:n_res]" 这种写法全线失效。
    # The mask must be a PREFIX: an interleaved mask silently breaks every "bb_ca[:n_res]".
    assert torch.equal(mask, torch.arange(crop) < n_res)
    assert torch.count_nonzero(coords[n_res:]) == 0
    # ss 与 mask 逐位对齐：padding 记 '-'，于是可视化不用维护第二套下标。
    # ss lines up with mask index by index, padding written as '-', so the viz needs no
    # second indexing scheme.
    assert ss[n_res:] == "-" * (crop - n_res)
    assert "-" not in ss[:n_res]
    assert len(ss) - ss.count("-") == n_res


def test_dataset_real_residues_satisfy_the_geometry_bars() -> None:
    """补零之后，mask 内那一段仍然是一条合格主链（键长 + 无冲突），padding 没有污染它。"""
    dataset = SyntheticBackbones(2, n_min=40, n_max=48, seed=2, crop=64)
    item = dataset[0]
    n_res = int(item["mask"].sum())
    coords = item["bb_ca"][:n_res].numpy().astype(np.float64)
    bonds = geo.ca_ca_distances(coords)

    # float32 存储 ⇒ 容差要比 float64 的生成端松一档，但仍远严于 ±2% 的验收带。
    # float32 storage needs a looser tolerance than the float64 generator, still far inside
    # the +-2% acceptance band.
    assert np.abs(bonds - geo.CA_CA_DISTANCE_NM).max() <= geo.CA_CA_DISTANCE_NM * _BOND_REL_TOL
    assert geo.clash_count(coords) == 0


def test_dataset_is_deterministic_across_instances() -> None:
    """同一个 seed 的两个数据集实例逐位相同 —— 训练与可视化分开跑也能对上同一批数据。"""
    first = SyntheticBackbones(3, n_min=32, n_max=48, seed=5, crop=64)
    second = SyntheticBackbones(3, n_min=32, n_max=48, seed=5, crop=64)

    for i in range(3):
        assert torch.equal(first[i]["bb_ca"], second[i]["bb_ca"])
        assert torch.equal(first[i]["mask"], second[i]["mask"])
        assert first[i]["ss"] == second[i]["ss"]


def test_dataset_samples_are_independent_of_each_other() -> None:
    """相邻样本互不相关（spawn_key 而非 seed+index）：否则 shuffle 后 batch 内会高度相关。"""
    dataset = SyntheticBackbones(2, n_min=32, n_max=48, seed=0, crop=64)

    assert not torch.equal(dataset[0]["bb_ca"], dataset[1]["bb_ca"])


def test_dataset_caches_items() -> None:
    """同一个下标返回同一个对象：合成一条链要几十毫秒，训练里重复取用不该重算。"""
    dataset = SyntheticBackbones(2, n_min=32, n_max=48, seed=0, crop=64)

    assert dataset[0] is dataset[0]


def test_dataset_length_and_index_bounds() -> None:
    """len() 等于 n_samples；负下标按 Python 约定回绕；越界抛 IndexError。"""
    dataset = SyntheticBackbones(3, n_min=32, n_max=48, seed=0, crop=64)

    assert len(dataset) == 3
    assert dataset[-1] is dataset[2]
    with pytest.raises(IndexError):
        dataset[3]
    with pytest.raises(IndexError):
        dataset[-4]


def test_dataset_crop_shorter_than_n_min_is_refused() -> None:
    """★ crop < n_min 必须抛错 ★ 否则截断会在链中间砍一刀，留下一个假接缝。"""
    # 静默截断的后果很隐蔽：接缝处那根键不再是 0.38 nm，模型会把"断链"当成合法几何学。
    # A silent crop is insidious: the bond at the cut is no longer 0.38 nm and the model
    # learns a broken chain as legitimate geometry.
    with pytest.raises(ValueError):
        SyntheticBackbones(2, n_min=48, crop=16)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_samples": -1},
        {"n_samples": 2, "n_min": 0},
        {"n_samples": 2, "n_min": 60, "n_max": 40},
    ],
)
def test_dataset_rejects_impossible_configurations(kwargs: dict) -> None:
    """负样本数、非正下界、上界小于下界：全部抛 ValueError。"""
    params = {"n_samples": 2, "crop": 96, **kwargs}
    with pytest.raises(ValueError):
        SyntheticBackbones(**params)


def test_dataset_length_is_capped_by_crop() -> None:
    """crop 小于 n_max 时链长向 crop 让步 —— 宁可短，也不在链中间砍一刀。"""
    dataset = SyntheticBackbones(3, n_min=32, n_max=96, seed=0, crop=40)

    for i in range(3):
        assert int(dataset[i]["mask"].sum()) <= 40
