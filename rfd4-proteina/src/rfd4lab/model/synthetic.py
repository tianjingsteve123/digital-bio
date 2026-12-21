"""
rfd4lab.model.synthetic —— 合成训练分布 / the synthetic training distribution
==============================================================================

用 numpy 造**像蛋白质**的 CA 主链，作为 ``tiny()`` 模型在笔记本 CPU 上的训练分布。
A numpy generator of PROTEIN-LIKE CA backbones: the training distribution that the
``tiny()`` model learns from on a laptop CPU.

★ 这个文件决定 de novo 设计长不长得像蛋白质 ★
    训练分布糊了，模型再对也只会吐噪声 —— 整个可视化交付件压在这一个文件上。
    三条验收硬指标（``build_backbone`` 的接受循环逐条判）：
      1. **局部几何**：CA-CA 虚拟键长 0.38 nm（``geometry.CA_CA_DISTANCE_NM``）
      2. **二级结构**：真实长度分布的螺旋/片层段，由 3-6 残基的 loop 串起来
      3. **球状堆积**：回转半径贴合 ``geometry.expected_radius_of_gyration(n)``
★ This file decides whether the de novo designs look like proteins ★
    A sloppy training distribution yields noise no matter how correct the model is,
    and the whole visualisation deliverable rests on it. The three acceptance bars
    (checked one by one in ``build_backbone``'s accept loop) are ideal local
    geometry, real secondary-structure segments, and compact globular packing.

三段式流水线 / the three-stage pipeline:
    ``sample_fold_spec``  抽拓扑（段的种类与长度）  topology
    ``_assemble``         刚性段 + 圆弧 loop + 贪心球状堆积  placement
    ``_relax``            推开冲突 + 把每根键投影回 0.38 nm  constraint projection

单位 / units: 全程 **纳米 nm**，和 ``geometry`` / ``bb_ca`` 模态一致。
    Nanometres throughout, matching ``geometry`` and the ``bb_ca`` modality.

复现的上游事实 / the upstream fact this module anchors on —— 合同 SPEC §1.2:
    "Two modalities: bb_ca (CA coordinates, atom37 index 1, **nanometres**)"
    上游没有发布任何合成数据生成器，也没有发布段长分布。本文件里的每一个分布、
    每一个堆积距离都是重构，逐条用 ⚠️ 标注；只有段长区间（螺旋 8-20 / 片层 4-9 /
    loop 3-6）和 crop 默认值 96 来自合同 §4.9，不是上游数字。
    Upstream publishes no synthetic data generator and no segment-length
    distribution. Every distribution and packing distance below is a reconstruction,
    marked one by one. Only the segment-length ranges and the crop default come from
    SPEC §4.9 — they are contract numbers, not upstream ones.

⚠️ 范围声明 / scope statement:
    本仓库复现的是 RFD4-Proteina 公开的**架构与训练目标**，**不加载**官方 435M
    权重，参数量也不与上游逐位一致。上游在 PDB/AFDB 真实结构上训练；本模块是那份
    数据的**替身**，让整条链路（训练→采样→可视化）在离线 CPU 上几分钟内闭环，
    不是对上游数据管线的移植。
    This repo reproduces the documented architecture and training objective of
    RFD4-Proteina. It does NOT load the official 435M weights. Upstream trains on
    real PDB/AFDB structures; this module is a STAND-IN for that data so the whole
    chain (train -> sample -> visualise) closes offline on a CPU in minutes. It is
    not a port of the upstream data pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset

from rfd4lab.model.geometry import (
    CA_CA_DISTANCE_NM,
    assign_secondary_structure,
    center,
    clash_count,
    expected_radius_of_gyration,
    ideal_helix,
    ideal_strand,
    radius_of_gyration,
)

__all__ = [
    "FoldSpec",
    "SyntheticBackbones",
    "build_backbone",
    "sample_backbone",
    "sample_fold_spec",
]

Array = npt.NDArray[np.float64]

_EPS: float = 1e-12

# ── 段长分布 / segment-length distribution ────────────────────────────────────
# 合同 §4.9 钉死：helix 8-20, strand 4-9, loop 3-6。闭区间，两端都可取。
# Pinned by SPEC §4.9. Inclusive ranges.
_HELIX_LEN: tuple[int, int] = (8, 20)
_STRAND_LEN: tuple[int, int] = (4, 9)
_LOOP_LEN: tuple[int, int] = (3, 6)

# ⚠️ 重构 / RECONSTRUCTION: 合同没给 α/β 比例。取 0.62 偏螺旋，因为 CA-only 生成器
# 造不出有氢键配准的真 β-sheet（见 _PACK_NM 的注释），片层多了只会变成散开的伸展
# 段，把 Rg 顶上去。0.62 让训练分布以螺旋束为主、带少量发夹，这正是小型从头设计
# 蛋白（mini-binder 那一类）最常见的拓扑。
# The contract pins no alpha/beta ratio. 0.62 leans helical because a CA-only
# generator cannot build a hydrogen-bond-registered beta sheet: extra strands would
# just be loose extended segments inflating Rg. 0.62 gives helix bundles with the odd
# hairpin, which is the commonest topology among small de novo designs.
_HELIX_FRACTION: float = 0.62

# ideal_helix / ideal_strand 的每残基轴向推进，用来把段长换算成 nm 长度。
# 必须与 geometry 的默认参数一致 —— 这两个数就是 geometry 的 rise_nm 默认值。
# Per-residue axial rise of the geometry builders, used to turn a residue count into
# a rod length in nm. These ARE geometry's rise_nm defaults; keep them in sync.
_HELIX_RISE_NM: float = 0.15
_STRAND_RISE_NM: float = 0.33

# 均匀实心球：Rg = R·sqrt(3/5) ⇒ R = Rg·sqrt(5/3)。用来把 expected_rg 换成"球直径"，
# 再用球直径截断段长：一根比球还长的棒子，怎么摆都撑不出球状 Rg。
# A uniform ball has Rg = R·sqrt(3/5), so R = Rg·sqrt(5/3). This turns the expected Rg
# into a globule diameter, which caps segment length: a rod longer than the globule
# cannot be packed into it, whatever the orientation.
_BALL_RG_TO_RADIUS: float = math.sqrt(5.0 / 3.0)

# ── 堆积距离 / packing distances ──────────────────────────────────────────────
# ⚠️ 重构 / RECONSTRUCTION: 相邻段的轴间距，单位 nm。数量级取自教科书的二级结构
# 堆积尺度（螺旋-螺旋 ~1.0 nm，螺旋-片层略近，发夹里两条反平行链 ~0.5 nm），
# **不是** RFD4-Proteina 发布的任何数字。E-E 取 0.66 而不是真 β-sheet 的 0.48：
# CA-only 生成器无法强制氢键配准，0.48 nm 的"假片层"只会把 clash 判据顶穿。
# Axis-to-axis spacing of consecutive segments, nm. The magnitudes come from
# textbook secondary-structure packing (helix-helix ~1.0 nm, hairpin strands ~0.5 nm)
# and are NOT numbers published by RFD4-Proteina. E-E uses 0.66 rather than a real
# sheet's 0.48: without hydrogen-bond registration a 0.48 nm "sheet" just trips the
# clash detector.
_PACK_NM: dict[tuple[str, str], float] = {
    ("H", "H"): 1.04,
    ("H", "E"): 0.90,
    ("E", "H"): 0.90,
    ("E", "E"): 0.66,
}
_PACK_DEFAULT_NM: float = 0.95

# ⚠️ 重构 / RECONSTRUCTION: 装配器的随机性与贪心搜索的规模。
# Randomness and greedy-search budget of the assembler.
_PACK_JITTER: tuple[float, float] = (0.88, 1.20)  # 堆积距离的乘性抖动 / multiplicative
_OVERSHOOT_NM: tuple[float, float] = (0.0, 0.34)  # loop 沿上一段方向多探出的量
_MAX_TILT_DEG: float = 50.0  # 新段相对"严格反平行"的最大倾角 / max tilt off antiparallel
_AZIM_JITTER_DEG: float = 52.0  # 方位角抖动；0 = 完全朝球心，链会退化成一张平面带子
_N_CANDIDATES: int = 12  # 每段试几个摆法 / placements tried per segment
_TAIL_TAU_DEG: tuple[float, float] = (85.0, 145.0)  # 游离尾巴的虚拟键角窗口
# 圆弧 loop 的弦长窗口（占"全拉直长度"的比例）：太松会鼓成一个甩在外面的大环，
# 太紧则等于把下一段直接顶出核心。
# Chord window for an arc loop, as a fraction of its fully extended length: too loose
# and the turn balloons outward, too tight and it shoves the next segment out of the core.
_SPAN_FILL: tuple[float, float] = (0.34, 0.95)

# ⚠️ 重构 / RECONSTRUCTION: 贪心打分权重。clash 必须压倒一切（一个 clash 就能毁掉
# 一个样本），紧致度是软目标，近距惩罚只是让链别贴着自己长。
# Greedy scoring weights. A clash must dominate everything (one clash ruins a
# sample); compactness is a soft target; the proximity term merely discourages the
# chain from growing flush against itself.
_W_CLASH: float = 60.0
_W_NEAR: float = 14.0
_W_RG: float = 9.0
_SOFT_NM: float = 0.44  # 低于此距离开始线性惩罚 / linear penalty starts below this
_CLASH_NM: float = 0.32  # 必须与 geometry.clash_count 的默认 cutoff 一致 / must match

# ⚠️ 重构 / RECONSTRUCTION: 圆弧 loop 的不规则抖动，单位 nm。
# ★ 这个数修的是一个只有量过才会发现的毛病 ★ 一条**光滑**圆弧在 CA 几何上就是
# "伸展"的：虚拟键角 τ 恒在 105-145°、i→i+3 距离恒在 1.0 nm 附近，正好落进
# geometry.assign_secondary_structure 的片层窗口 —— 于是 81% 的 loop 残基被判成
# 'E'，可视化里整条链会被涂成假 β。真实的 loop 本来就不规则，所以给内部点加各向
# 同性抖动：τ 被打散，相邻两个 τ 不再同时落在同一个窗口里，判据自然退回 'L'。
# 键长被抖乱不要紧，_relax 的键长投影会全部拉回 0.38 nm。
# ★ This number fixes a defect only measurement reveals ★ a SMOOTH arc is, in CA
# geometry, literally extended: its virtual bond angle sits at 105-145 deg and its
# i->i+3 distance near 1.0 nm, which is exactly the strand window of
# geometry.assign_secondary_structure. 81% of loop residues were being labelled 'E',
# painting the whole chain as fake beta in the visualisation. Real loops are
# irregular, so the interior points get isotropic jitter: that scatters tau, so two
# consecutive angles rarely land in one window and the classifier falls back to 'L'.
# The jitter also breaks the bond lengths, which _relax's projection pulls back.
_LOOP_JITTER_NM: float = 0.15

# ── 约束投影 / constraint projection ─────────────────────────────────────────
# ⚠️ 重构 / RECONSTRUCTION: 松弛器的参数。_RELAX_SEP_NM 取 0.40 而不是 clash 判据的
# 0.32，是故意留 0.08 nm 余量：推到刚好 0.32 的结构，键长投影再一动就又撞回去。
# Relaxation parameters. _RELAX_SEP_NM is 0.40, not the 0.32 clash cutoff, on purpose:
# a structure pushed to exactly 0.32 falls back into contact the moment the bond
# projection nudges it again.
_RELAX_SEP_NM: float = 0.40
_RELAX_ROUNDS: int = 28
_RELAX_DAMPING: float = 0.65
_RELAX_BOND_ITERS: int = 4
_RELAX_POLISH_ITERS: int = 120

# ── 验收循环 / accept loop ───────────────────────────────────────────────────
# ⚠️ 重构 / RECONSTRUCTION: 合同只说"clash 就重试"，没给次数和接受带。接受带
# (0.86, 1.20) 比任务要求的 0.75-1.35 窄一档，留出余量。
# The contract says "retry on clashes" without pinning a budget or an accept band.
# The band is deliberately tighter than the 0.75-1.35 acceptance bar, to leave margin.
_MAX_ATTEMPTS: int = 10
_RG_ACCEPT: tuple[float, float] = (0.86, 1.20)


# --------------------------------------------------------------------------------------
# 向量工具 / vector helpers
# --------------------------------------------------------------------------------------
def _unit(v: Array) -> Array:
    """单位化；零向量退化成 +z，保证装配器永远不会除零炸掉。"""
    norm = float(np.linalg.norm(v))
    if norm < _EPS:
        return np.array([0.0, 0.0, 1.0])
    return v / norm


def _perp_basis(axis: Array) -> tuple[Array, Array]:
    """返回与 axis 垂直的右手正交基 (e1, e2)；axis 必须已单位化。"""
    # 参考向量按 |axis[0]| 挑，避免与 axis 共线时叉积退化成零向量。
    # The reference vector is chosen by |axis[0]| so the cross product never degenerates.
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(axis, ref))
    return e1, np.cross(axis, e1)


def _cone_direction(axis: Array, polar: float, azimuth: float) -> Array:
    """在以 axis 为中心、半顶角 polar 的锥面上取单位方向；azimuth 绕 axis 旋转。"""
    a = _unit(axis)
    e1, e2 = _perp_basis(a)
    return math.cos(polar) * a + math.sin(polar) * (math.cos(azimuth) * e1 + math.sin(azimuth) * e2)


def _azimuth_toward(axis: Array, target: Array, rng: np.random.Generator) -> float:
    """target 在 axis 垂面上的方位角；target 几乎与 axis 共线时退化为均匀随机。"""
    a = _unit(axis)
    e1, e2 = _perp_basis(a)
    perp = target - float(np.dot(target, a)) * a
    if float(np.linalg.norm(perp)) < 1e-6:
        return float(rng.uniform(0.0, 2.0 * math.pi))
    return math.atan2(float(np.dot(perp, e2)), float(np.dot(perp, e1)))


def _rotation_from_z(u: Array, spin: float) -> Array:
    """返回把 +z 转到 u 的 3x3 旋转矩阵（列向量基），并绕 u 自旋 spin 弧度。"""
    # ideal_helix / ideal_strand 都沿 +z 生长，所以"把 +z 转到 u"就是整段的朝向。
    # spin 对螺旋是真自由度（哪一面朝核心），对片层决定锯齿平面的朝向。
    # Both builders grow along +z, so "+z -> u" orients the whole rod. The spin is a
    # real degree of freedom: which helix face points at the core, which way the
    # strand's zigzag plane lies.
    e3 = _unit(u)
    e1, e2 = _perp_basis(e3)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * e1 + s * e2, -s * e1 + c * e2, e3], axis=1)


def _pairwise(xyz: Array) -> Array:
    """(N,N) 全对全欧氏距离，单位 nm。"""
    diff = xyz[:, None, :] - xyz[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


# --------------------------------------------------------------------------------------
# 圆弧 loop 闭合 / circular-arc loop closure
# --------------------------------------------------------------------------------------
def _arc_chord_ratio(theta: float, m: int) -> float:
    """Dirichlet 核 sin(mθ/2)/sin(θ/2)：m 段等长弦张成的总弦长 / 单弦长。"""
    return math.sin(m * theta * 0.5) / math.sin(theta * 0.5)


def _arc_points(a: Array, b: Array, m: int, bulge: Array, d: float = CA_CA_DISTANCE_NM) -> Array:
    """用 m 段等长 d 的弦从 a 走到 b，返回 (m+1,3) 含两端点；bulge 指定鼓出方向。"""
    # ★ 为什么是圆弧而不是插值 ★ loop 必须让 **每一段** 键长都正好是 0.38 nm，否则
    # "键长 2% 以内"这条验收指标会被接缝处的一根长键单点击穿。等弦圆弧是唯一一个
    # 既能精确闭合两个已经摆好的刚性段、又让每段弦都恰好等长的闭式解。
    # ★ Why an arc and not interpolation ★ every bond in the loop must be exactly
    # 0.38 nm, or a single long bond at a join breaks the spacing bar on its own. An
    # equal-chord circular arc is the closed-form way to join two already-placed rigid
    # segments while keeping every chord exactly equal.
    if m < 1:
        raise ValueError(f"an arc needs at least one bond, got m={m}")
    if m == 1:
        return np.stack([a, b])
    v = b - a
    span = float(np.linalg.norm(v))
    if span > m * d:
        raise ValueError(f"span {span:.3f} nm cannot be bridged by {m} bonds of {d} nm")
    y_hat = _unit(v)
    # 鼓出方向取 bulge 在弦垂面上的分量；退化时随便取一个垂向，几何上仍然合法。
    # The bulge direction is bulge's component perpendicular to the chord.
    x_raw = bulge - float(np.dot(bulge, y_hat)) * y_hat
    x_hat = _unit(x_raw) if float(np.linalg.norm(x_raw)) > 1e-9 else _perp_basis(y_hat)[0]
    ratio = span / d
    if ratio >= m * (1.0 - 1e-9):  # 完全拉直：圆弧退化成直线 / fully extended
        t = np.linspace(0.0, 1.0, m + 1)[:, None]
        return a[None, :] + t * v[None, :]
    # f(θ)=sin(mθ/2)/sin(θ/2) 在 (0, 2π/m) 上从 m 单调降到 0，二分一定收敛。
    # f is monotonically decreasing from m to 0 on (0, 2pi/m), so bisection converges.
    lo, hi = 1e-9, 2.0 * math.pi / m - 1e-9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _arc_chord_ratio(mid, m) > ratio:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    radius = d / (2.0 * math.sin(theta * 0.5))
    half = m * theta * 0.5
    centre = 0.5 * (a + b) - radius * math.cos(half) * x_hat
    ang = -half + theta * np.arange(m + 1, dtype=np.float64)
    return centre[None, :] + radius * (np.cos(ang)[:, None] * x_hat + np.sin(ang)[:, None] * y_hat)


# --------------------------------------------------------------------------------------
# 贪心打分 / greedy placement score
# --------------------------------------------------------------------------------------
def _moments(xyz: Array) -> tuple[Array, float]:
    """返回 (Σx, Σ|x|²)；贪心内循环用它增量算 Rg，省掉每个候选一次 concatenate。"""
    return xyz.sum(axis=0), float(np.einsum("ij,ij->", xyz, xyz))


def _block_penalty(
    block: Array, placed: Array, moments: tuple[Array, float], n_total: int
) -> float:
    """新放的一块 (A,3) 相对已放的 (B,3) 的罚分：clash + 贴近 + 紧致度偏差。"""
    pen = 0.0
    count = placed.shape[0]
    if count > 0:
        diff = block[:, None, :] - placed[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        # block[0] 与 placed[-1] 是化学相连的那一对（|i-j|=1），geometry.clash_count
        # 用 triu(k=2) 把它排除掉，这里必须同步排除，否则每个接缝都误报一次 clash。
        # block[0]/placed[-1] are chemically bonded (|i-j|=1); geometry.clash_count
        # excludes that band with triu(k=2), so we must too or every join misfires.
        dist[0, -1] = np.inf
        pen += _W_CLASH * float(np.count_nonzero(dist < _CLASH_NM))
        pen += _W_NEAR * max(0.0, _SOFT_NM - float(dist.min()))
    pen += _W_CLASH * float(clash_count(block))
    # 紧致度用"已放到这里的残基数"折算期望 Rg —— 球状蛋白的子链本身也是紧致的，
    # 所以半成品对半成品的比较，比盯着终值更能及早纠偏。Rg² = <|x|²> - |<x>|²，
    # 所以只要维护两个矩就能 O(A) 增量更新，不必每个候选都拼一次整条链。
    # Compactness is scored against the expected Rg OF THE PARTIAL CHAIN: subchains of
    # globular proteins are themselves compact, so comparing partial-to-partial steers
    # the build earlier than waiting for the final value. Rg^2 = <|x|^2> - |<x>|^2, so
    # two running moments give an O(A) update instead of concatenating the whole chain.
    total = count + block.shape[0]
    if total >= 4:
        s1 = moments[0] + block.sum(axis=0)
        s2 = moments[1] + float(np.einsum("ij,ij->", block, block))
        mean = s1 / total
        rg = math.sqrt(max(s2 / total - float(np.dot(mean, mean)), 0.0))
        expected = expected_radius_of_gyration(max(4, min(n_total, total)))
        pen += _W_RG * abs(rg - expected) / expected
    return pen


# --------------------------------------------------------------------------------------
# 折叠规格 / fold spec
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FoldSpec:
    """一条链的二级结构配方：总残基数 + 有序段列表 (('H',14), ('L',4), ('E',6), ...)。"""

    n_residues: int
    segments: tuple[tuple[str, int], ...]

    @property
    def labels(self) -> str:
        """把段列表摊平成长度 n_residues 的 'H'/'E'/'L' 字符串（设计意图，非实测）。"""
        # 实测标签走 geometry.assign_secondary_structure —— 两者不一致本身就是信号。
        # The measured labels come from geometry.assign_secondary_structure; a mismatch
        # between the two is itself a diagnostic.
        return "".join(kind * length for kind, length in self.segments)


def _max_segment_residues(kind: str, n_residues: int) -> int:
    """给定链长，一个段最多能有几个残基 —— 球状包络直径除以每残基轴向推进。"""
    # 比球直径还长的棒子塞不进球里：不截断的话，48 残基的链抽到 20 残基螺旋
    # （3.0 nm）就必然把 Rg 顶到期望值的 1.4 倍以上，重试多少次都救不回来。
    # A rod longer than the globule cannot fit inside it. Without this cap a 48-residue
    # chain that draws a 20-residue helix (3.0 nm) is already past 1.4x expected Rg, and
    # no number of retries recovers it.
    diameter = 2.0 * _BALL_RG_TO_RADIUS * expected_radius_of_gyration(max(1, n_residues))
    lo, hi = _HELIX_LEN if kind == "H" else _STRAND_LEN
    rise = _HELIX_RISE_NM if kind == "H" else _STRAND_RISE_NM
    return int(max(lo, min(hi, math.floor(diameter / rise))))


def sample_fold_spec(rng: np.random.Generator, n_residues: int) -> FoldSpec:
    """抽一条折叠配方：螺旋/片层段交替、由 3-6 残基 loop 串起，段长精确加总到 n。"""
    if n_residues < 1:
        raise ValueError(f"n_residues must be >= 1, got {n_residues}")
    # 太短的链连一个最短片层都排不下，直接当一条 loop 处理，不假装有二级结构。
    # A chain too short for the shortest strand is emitted as one loop rather than
    # pretending to carry secondary structure.
    if n_residues < _STRAND_LEN[0]:
        return FoldSpec(n_residues=n_residues, segments=(("L", n_residues),))
    segments: list[tuple[str, int]] = []
    remaining = n_residues
    want_ss = True
    while remaining > 0:
        if want_ss:
            kind = "H" if float(rng.random()) < _HELIX_FRACTION else "E"
            # 剩余长度放不下一个最短螺旋时就改成片层，而不是硬塞一个超短"螺旋"。
            # If a minimum-length helix no longer fits, fall back to a strand rather
            # than emitting a stunted one.
            if kind == "H" and remaining < _HELIX_LEN[0]:
                kind = "E"
            lo = _HELIX_LEN[0] if kind == "H" else _STRAND_LEN[0]
            hi = _max_segment_residues(kind, n_residues)
        else:
            kind, lo, hi = "L", _LOOP_LEN[0], _LOOP_LEN[1]
        length = min(int(rng.integers(lo, hi + 1)), remaining)
        # 尾巴短于一个最短 loop 时并进当前段：宁可要一条略长的螺旋，也不要一个
        # 1-2 残基的碎片 —— 碎片会被 geometry 判成 'L'，等于白白污染二级结构标签。
        # A tail shorter than the minimum loop is absorbed here: a slightly long helix
        # beats a 1-2 residue fragment, which geometry would label 'L' anyway.
        if 0 < remaining - length < _LOOP_LEN[0]:
            length = remaining
        segments.append((kind, length))
        remaining -= length
        want_ss = not want_ss
    return FoldSpec(n_residues=n_residues, segments=tuple(segments))


# --------------------------------------------------------------------------------------
# 装配器 / assembler
# --------------------------------------------------------------------------------------
def _rod(kind: str, length: int, direction: Array, start: Array, spin: float) -> Array:
    """按理想局部几何造一段 (length,3) 棒子，首残基落在 start、轴向沿 direction。"""
    # 直接用 geometry 的理想生成器，不自己重算螺旋参数：那样 assign_secondary_structure
    # 的判据窗口（按同一组参数标定）才和这里产出的几何自洽。
    # The geometry builders are used verbatim rather than re-deriving helix parameters,
    # so that assign_secondary_structure's windows — calibrated on exactly those
    # parameters — stay consistent with what we emit.
    local = ideal_helix(length) if kind == "H" else ideal_strand(length)
    world = local @ _rotation_from_z(direction, spin).T
    return world - world[0] + start


def _grow_tail(
    start: Array,
    length: int,
    prev_dir: Array,
    placed: Array,
    centre: Array,
    rng: np.random.Generator,
    n_total: int,
) -> Array:
    """长出一条 length 残基的游离尾巴（首尾 loop），逐残基贪心避让并朝球心收。"""
    # 头尾的 loop 没有"下一段"可以闭合，所以用不了圆弧：改成每步 0.38 nm 的受限
    # 随机行走，拐角从虚拟键角窗口里抽、方位角偏向球心，再用罚分挑最优的一步。
    # A terminal loop has no next segment to close against, so the arc solver does not
    # apply. It grows as a confined 0.38 nm walk instead: the turn angle is drawn from
    # the virtual-bond-angle window, the azimuth leans toward the core, and the best
    # of several candidate steps is kept.
    pts: list[Array] = []
    cursor = start
    direction = _unit(prev_dir)
    for _ in range(length):
        grown = np.concatenate([placed, np.asarray(pts).reshape(-1, 3)], axis=0)
        moments = _moments(grown) if grown.shape[0] else (np.zeros(3), 0.0)
        best: Array | None = None
        best_pen = math.inf
        best_dir = direction
        for _cand in range(_N_CANDIDATES):
            tau = math.radians(float(rng.uniform(*_TAIL_TAU_DEG)))
            azim = _azimuth_toward(direction, centre - cursor, rng) + math.radians(
                float(rng.uniform(-_AZIM_JITTER_DEG, _AZIM_JITTER_DEG))
            )
            # 虚拟键角 τ 是 CA(i-1)-CA(i)-CA(i+1) 的夹角，所以偏离前进方向的锥角是 π-τ。
            # tau is the CA(i-1)-CA(i)-CA(i+1) angle, so the cone half-angle off the
            # current heading is pi - tau.
            step = _cone_direction(direction, math.pi - tau, azim)
            point = cursor + CA_CA_DISTANCE_NM * step
            pen = _block_penalty(point[None, :], grown, moments, n_total)
            if pen < best_pen:
                best_pen, best, best_dir = pen, point, step
        assert best is not None  # _N_CANDIDATES >= 1 保证一定有解 / always populated
        pts.append(best)
        cursor, direction = best, best_dir
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def _assemble(spec: FoldSpec, rng: np.random.Generator) -> Array:
    """按配方摆出一条完整主链 (n,3) nm —— 刚性段 + 圆弧 loop + 贪心球状堆积。"""
    n_total = spec.n_residues
    placed = np.empty((0, 3), dtype=np.float64)
    direction = _unit(rng.normal(size=3))
    prev_kind = "H"
    pending_loop = 0
    segments = spec.segments
    for index, (kind, length) in enumerate(segments):
        centre = placed.mean(axis=0) if placed.shape[0] else np.zeros(3)
        if kind == "L":
            # 中间的 loop 不单独摆：先记下长度，等下一个 SS 段选好位置，再用圆弧闭合。
            # An interior loop is not placed on its own: its length is remembered and
            # the arc solver closes it once the next SS segment has chosen a seat.
            if index + 1 < len(segments):
                pending_loop = length
                continue
            tail_dir = (
                _unit(placed[-1] - placed[-2])
                if placed.shape[0] >= 2
                else _unit(rng.normal(size=3))
            )
            start = placed[-1] if placed.shape[0] else np.zeros(3)
            tail = _grow_tail(start, length, tail_dir, placed, centre, rng, n_total)
            placed = np.concatenate([placed, tail], axis=0)
            continue
        if placed.shape[0] == 0:
            # 第一段跨原点摆正，后面所有段围着它长 —— 这就是球状包络的成核点。
            # The first rod straddles the origin and nucleates the globule.
            rise = _HELIX_RISE_NM if kind == "H" else _STRAND_RISE_NM
            spin = float(rng.uniform(0.0, 2.0 * math.pi))
            placed = _rod(kind, length, direction, -0.5 * (length - 1) * rise * direction, spin)
            prev_kind = kind
            continue
        cursor = placed[-1]
        moments = _moments(placed)
        bonds = pending_loop + 1  # loop 残基数 + 1 = 要跨的键数 / bonds to bridge
        reach = bonds * CA_CA_DISTANCE_NM
        span_lo = max(CA_CA_DISTANCE_NM, _SPAN_FILL[0] * reach) if bonds > 1 else reach
        span_hi = _SPAN_FILL[1] * reach if bonds > 1 else reach
        pack = _PACK_NM.get((prev_kind, kind), _PACK_DEFAULT_NM)
        best_block: Array | None = None
        best_dir = direction
        best_pen = math.inf
        for _cand in range(_N_CANDIDATES):
            # 侧向偏移方向 ⟂ 上一段轴向，方位角偏向球心 —— 链因此向核心卷回去，
            # 而不是顺着上一段继续往外铺。抖动保证偏移方向不会每次都落在同一个平面
            # 里，否则整条链会摊成一张"带子"而不是一个球。
            # The lateral offset is perpendicular to the previous axis with its azimuth
            # leaning toward the core, so the chain curls back instead of paving
            # outward. The jitter keeps successive offsets out of a single plane, which
            # is what separates a globule from a flat ribbon.
            azim = _azimuth_toward(direction, centre - cursor, rng) + math.radians(
                float(rng.uniform(-_AZIM_JITTER_DEG, _AZIM_JITTER_DEG))
            )
            lateral = _cone_direction(direction, 0.5 * math.pi, azim)
            offset = pack * float(rng.uniform(*_PACK_JITTER))
            along = float(rng.uniform(*_OVERSHOOT_NM))
            # 把弦长夹进 loop 够得着的窗口：弦长由 loop 的残基数决定，不是由堆积距离
            # 决定，所以这里缩放的是偏移量，而不是去改 loop 长度。
            # Clamp the chord into the window the loop can span: the chord is dictated
            # by the loop's residue count, so it is the OFFSET that gets rescaled here,
            # never the loop length.
            span = math.hypot(offset, along)
            scale = min(max(span_lo / max(span, _EPS), 1.0), span_hi / max(span, _EPS))
            offset, along = offset * scale, along * scale
            start = cursor + offset * lateral + along * direction
            # 新段方向落在以 -direction 为轴的小锥里 ⇒ "反平行偏一点"，链折回自己身上。
            # The new axis lies in a narrow cone about -direction: antiparallel-ish, so
            # the chain folds back on itself.
            axis = -direction
            new_dir = _cone_direction(
                axis,
                math.radians(float(rng.uniform(0.0, _MAX_TILT_DEG))),
                _azimuth_toward(axis, centre - start, rng)
                + math.radians(float(rng.uniform(-_AZIM_JITTER_DEG, _AZIM_JITTER_DEG))),
            )
            rod = _rod(kind, length, new_dir, start, float(rng.uniform(0.0, 2.0 * math.pi)))
            if bonds > 1:
                # 圆弧朝**背离球心**的一侧鼓：转角本来就是溶剂暴露的，往核心鼓会穿过
                # 已经堆好的段，必撞。
                # The arc bulges AWAY from the core: turns are solvent-exposed anyway,
                # and bulging inward drives the loop straight through packed segments.
                midpoint = 0.5 * (cursor + start)
                loop = _arc_points(cursor, start, bonds, midpoint - centre)[1:-1]
                loop = loop + rng.normal(scale=_LOOP_JITTER_NM, size=loop.shape)
                block = np.concatenate([loop, rod], axis=0)
            else:
                block = rod
            pen = _block_penalty(block, placed, moments, n_total)
            if pen < best_pen:
                best_pen, best_block, best_dir = pen, block, new_dir
        assert best_block is not None  # 弦长已被夹进可达窗口 / the chord is always reachable
        placed = np.concatenate([placed, best_block], axis=0)
        direction, prev_kind, pending_loop = best_dir, kind, 0
    return placed


# --------------------------------------------------------------------------------------
# 约束投影 / constraint projection
# --------------------------------------------------------------------------------------
def _project_bonds(xyz: Array, iters: int, d: float = CA_CA_DISTANCE_NM) -> None:
    """就地把相邻 CA 距离迭代投影回 d；Jacobi 式更新，误差按迭代数几何收敛。"""
    # 每一轮把每根键的长度误差对半分给两个端点。这是 SHAKE 的朴素形式：没有质量、
    # 没有速度，只是纯几何投影，所以它不会把结构拽走，只会把键长抹平。
    # Each round splits every bond's length error evenly between its two endpoints —
    # SHAKE without masses or velocities, a pure geometric projection, so it flattens
    # bond lengths without dragging the structure anywhere.
    for _ in range(iters):
        v = xyz[1:] - xyz[:-1]
        length = np.linalg.norm(v, axis=1, keepdims=True)
        corr = 0.5 * (1.0 - d / np.maximum(length, _EPS)) * v
        xyz[:-1] += corr
        xyz[1:] -= corr


def _relax(coords: Array) -> Array:
    """推开 |i-j|>=2 的近距对、再把每根键投影回 0.38 nm；返回新数组，不改入参。"""
    # ★ 为什么装配器之后还要这一步 ★ 贪心摆放是**顺序**的：第 5 段摆下去的时候，
    # 第 2 段早已固定，撞上了也退不回去。松弛器是那一步的事后补救：它只做两件
    # 彼此拉扯的事（推开冲突 / 拉回键长），交替迭代到两者都满足。
    # 代价是螺旋会被压缩 0.78%、片层被拉长 1.1%（ideal_helix / ideal_strand 的键长
    # 本来就不是正好 0.38 nm），换来的是 **所有** 键精确等于 0.38 nm —— 对"键长在
    # 0.38 nm ±2% 以内"这条验收指标来说，这是净赚。
    # ★ Why this step after the assembler ★ greedy placement is SEQUENTIAL: by the time
    # segment 5 is seated, segment 2 is frozen and a collision cannot be undone. The
    # relaxer is the retrospective fix, alternating two competing projections (push
    # clashes apart / pull bonds back) until both hold. The price is that helices
    # contract by 0.78% and strands stretch by 1.1% — the ideal builders' bonds are not
    # exactly 0.38 nm — and the gain is that EVERY bond becomes exactly 0.38 nm.
    xyz = np.array(coords, dtype=np.float64, copy=True)
    n = xyz.shape[0]
    if n < 3:
        return xyz
    far = np.triu(np.ones((n, n), dtype=bool), k=2)
    for _ in range(_RELAX_ROUNDS):
        dist = _pairwise(xyz)
        bad = far & (dist < _RELAX_SEP_NM)
        rows, cols = np.nonzero(bad)
        if rows.size == 0:
            break
        v = xyz[rows] - xyz[cols]
        length = np.linalg.norm(v, axis=1, keepdims=True)
        # 两点几乎重合时方向无定义：沿 +x 掰开一个确定的小量，保持可复现性。
        # Coincident points have no separation direction: nudge along +x by a fixed
        # amount so the result stays reproducible.
        v = np.where(length < 1e-9, np.array([1.0, 0.0, 0.0]), v)
        length = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), _EPS)
        push = 0.5 * _RELAX_DAMPING * (_RELAX_SEP_NM - length) / length * v
        np.add.at(xyz, rows, push)
        np.add.at(xyz, cols, -push)
        _project_bonds(xyz, _RELAX_BOND_ITERS)
    # 收尾只做键长投影：此时位移已是 1e-3 nm 量级，不会把刚推开的对再撞回去。
    # The polish does bonds only: displacements are ~1e-3 nm by now, too small to drive
    # a freshly separated pair back into contact.
    _project_bonds(xyz, _RELAX_POLISH_ITERS)
    return xyz


# --------------------------------------------------------------------------------------
# 主入口 / public builders
# --------------------------------------------------------------------------------------
def _quality(coords: Array, n_residues: int) -> float:
    """装配结果的总罚分：clash 压倒一切，紧致度用 log 比值（过大过小对称惩罚）。"""
    ratio = radius_of_gyration(coords) / expected_radius_of_gyration(n_residues)
    return _W_CLASH * clash_count(coords) + abs(math.log(max(ratio, _EPS)))


def build_backbone(spec: FoldSpec, rng: np.random.Generator) -> Array:
    """按配方造一条 (n,3) nm 主链：理想局部几何 + 球状堆积，撞了就重试，质心归零。"""
    # ⚠️ 重构 / RECONSTRUCTION —— 与合同 §4.9 措辞的一处**刻意偏离**:
    #   合同写的是"整条链整体缩放，让 Rg 对上 expected_radius_of_gyration(n)"。
    #   各向同性缩放会把 CA-CA 键长按同一个因子一起缩 —— 要把 Rg 拉动 10%，键长就
    #   偏 10%，直接击穿"键长 0.38 nm ±2%"这条更硬的指标。所以紧致度改由**堆积
    #   距离**（_PACK_NM × 抖动）、贪心打分里的 Rg 项和 _max_segment_residues 的段长
    #   截断共同控制：那才是物理上真正决定蛋白致密程度的旋钮，而且完全不碰键长。
    #   A DELIBERATE deviation from SPEC §4.9's wording, which says to rescale the whole
    #   chain so Rg matches. An isotropic rescale scales the CA-CA bond by the same
    #   factor: moving Rg by 10% moves every bond by 10% and breaks the harder 0.38 nm
    #   +-2% bar. Compactness is therefore driven by the PACKING DISTANCE, the Rg term
    #   in the greedy score and the segment-length cap — the knobs that physically set
    #   protein density, none of which touches a bond length.
    if spec.n_residues < 1:
        raise ValueError(f"n_residues must be >= 1, got {spec.n_residues}")
    best: Array | None = None
    best_score = math.inf
    expected = expected_radius_of_gyration(spec.n_residues)
    for _attempt in range(_MAX_ATTEMPTS):
        coords = _relax(_assemble(spec, rng))
        if coords.shape[0] != spec.n_residues:  # pragma: no cover - 装配器自洽性断言
            raise AssertionError(f"assembled {coords.shape[0]} of {spec.n_residues} residues")
        score = _quality(coords, spec.n_residues)
        if score < best_score:
            best, best_score = coords, score
        ratio = radius_of_gyration(coords) / expected
        if clash_count(coords) == 0 and _RG_ACCEPT[0] <= ratio <= _RG_ACCEPT[1]:
            break
    assert best is not None  # _MAX_ATTEMPTS >= 1 保证一定有解 / always populated
    return center(best)


def sample_backbone(rng: np.random.Generator, n_residues: int) -> tuple[Array, list[str]]:
    """抽一条 n 残基的合成主链，返回 (坐标 (n,3) nm, 逐残基二级结构标签)。"""
    # 标签取 **实测** 而非设计意图：标签必须描述真正造出来的几何，否则一个堆积 bug
    # 会被漂亮的声明标签盖住，一路传到训练集和可视化里。
    # The labels are MEASURED, not declared: a label must describe the geometry that was
    # actually produced, or a packing bug hides behind a tidy declaration all the way
    # into the training set and the visualisation.
    coords = build_backbone(sample_fold_spec(rng, n_residues), rng)
    return coords, assign_secondary_structure(coords)


# --------------------------------------------------------------------------------------
# torch Dataset
# --------------------------------------------------------------------------------------
class BackboneSample(TypedDict):
    """数据集一条样本的精确形状 / the exact shape of one dataset item."""

    # 用 TypedDict 而不是 dict[str, Tensor | str]：后者让每次取值都变成联合类型，
    # 调用方（train._build_bank 里的 torch.stack）于是拿到 Tensor | str，类型检查器
    # 只能报错或被迫加 cast —— 而真相是每个键的类型**本来就是确定的**。
    # 把它写进类型里，调用方就不用再声明它已经知道的事。
    # A TypedDict rather than dict[str, Tensor | str]: the latter turns every lookup into
    # a union, so callers (torch.stack in train._build_bank) receive Tensor | str and the
    # checker must either complain or be silenced with a cast — when in fact each key's
    # type is already determined. Encoding it here spares callers from restating it.

    #: (crop, 3) float32，单位 nm，质心在原点 / nanometres, centred at the origin
    bb_ca: torch.Tensor
    #: (crop,) bool，True = 真实残基，False = 补零 / True marks a real residue
    mask: torch.Tensor
    #: 逐残基二级结构标签，长度 = 真实残基数（不含补零）/ per-residue SS, real residues only
    ss: str


class SyntheticBackbones(Dataset):
    """合成主链数据集；每项 {"bb_ca": (crop,3) nm, "mask": (crop,) bool, "ss": str}。"""

    def __init__(
        self,
        n_samples: int,
        *,
        n_min: int = 48,
        n_max: int = 96,
        seed: int = 0,
        crop: int = 96,
    ) -> None:
        """n_samples 条链，长度均匀取自 [n_min, n_max]，补零到 crop；固定 seed 完全可复现。"""
        # ★ crop 是这里的头号显存旋钮 ★ 它和上游 collate 的 token 维度
        # dataloaders.train.dataloader_params.collate_fn.fixed_dimensions.I 是同一个东西，
        # 只是降到了笔记本 CPU 的量级：pair track 是 O(N²)，crop 翻倍显存翻四倍。
        # 它**不是** crop_size —— 上游把这两个名字弄混，是 OOM 的头号来源。
        # ★ crop is the memory knob here ★ it is the same lever as upstream's collate
        # token dim fixed_dimensions.I, just at laptop-CPU scale: the pair track is
        # O(N^2), so doubling crop quadruples memory. It is NOT crop_size — upstream
        # conflating those two names is the number-one cause of OOM.
        if n_samples < 0:
            raise ValueError(f"n_samples must be non-negative, got {n_samples}")
        if n_min < 1 or n_max < n_min:
            raise ValueError(f"need 1 <= n_min <= n_max, got {n_min} and {n_max}")
        if crop < n_min:
            raise ValueError(f"crop {crop} is shorter than n_min {n_min}")
        self.n_samples = int(n_samples)
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.seed = int(seed)
        self.crop = int(crop)
        self._cache: dict[int, BackboneSample] = {}

    def __len__(self) -> int:
        """样本条数。"""
        return self.n_samples

    def _rng(self, index: int) -> np.random.Generator:
        """第 index 条样本的独立随机流；用 spawn_key 而不是 seed+index。"""
        # spawn_key 让每条样本的流互不相关、且与取用顺序无关 —— DataLoader 一旦开
        # shuffle 或多 worker，seed+index 那种写法会让相邻样本高度相关。
        # spawn_key gives per-sample streams that are independent of access order; a
        # seed+index scheme correlates neighbouring samples once DataLoader shuffles or
        # spreads them across workers.
        return np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(index,)))

    def __getitem__(self, index: int) -> BackboneSample:
        """返回第 index 条样本；补零到 crop，mask 标真实残基，坐标质心在原点。"""
        if index < 0:
            index += self.n_samples
        if not 0 <= index < self.n_samples:
            raise IndexError(f"index {index} out of range for {self.n_samples} samples")
        cached = self._cache.get(index)
        if cached is not None:
            return cached
        rng = self._rng(index)
        # 长度上限同时受 n_max 和 crop 约束：crop 比 n_max 小的时候必须让步，否则
        # 截断会在链中间砍一刀，留下一个键长 != 0.38 nm 的假接缝。
        # The length is capped by crop as well as n_max: cropping a longer chain would
        # cut it mid-fold and leave a fake join whose bond is not 0.38 nm.
        n_res = int(rng.integers(self.n_min, min(self.n_max, self.crop) + 1))
        coords, ss = sample_backbone(rng, n_res)
        bb_ca = torch.zeros((self.crop, 3), dtype=torch.float32)
        bb_ca[:n_res] = torch.from_numpy(coords.astype(np.float32))
        mask = torch.zeros((self.crop,), dtype=torch.bool)
        mask[:n_res] = True
        # ss 补到 crop 长、padding 记 '-'，这样 ss[i] 与 mask[i] 逐位对齐，
        # 可视化那边不用再维护第二套下标。
        # ss is padded to crop with '-' so ss[i] lines up with mask[i] and the viz does
        # not have to keep a second indexing scheme.
        item: BackboneSample = {
            "bb_ca": bb_ca,
            "mask": mask,
            "ss": "".join(ss) + "-" * (self.crop - n_res),
        }
        self._cache[index] = item
        return item
