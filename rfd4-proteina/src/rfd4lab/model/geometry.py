"""
rfd4lab.model.geometry —— 蛋白主链几何 / protein backbone geometry
===================================================================

纯 numpy 的 CA 主链几何工具箱：理想二级结构、回转半径、接触图、冲突计数、
仅凭 CA 的二级结构指派、Kabsch RMSD。不依赖 torch，也不 import 本包任何模型模块。
A pure-numpy CA backbone geometry toolbox: ideal secondary structure, radius of
gyration, contact map, clash counting, CA-only secondary-structure assignment and
Kabsch RMSD. No torch, no imports from the model package.

★ 单位是这个文件唯一的隐形 bug 源 ★
    模型侧（bb_ca、latents、训练、采样、可视化）一律 **纳米 nm**；
    PDB / CIF 落盘一律 **埃 Å**。nm→Å 的换算只在 ``io_struct.py`` 里发生一次。
    本模块的每一个输入、每一个返回值、每一个带 ``_nm`` 后缀的参数都是 nm。
★ Units are the one silent bug in this file ★
    Everything model-side is in NANOMETRES; PDB/CIF output is in ANGSTROM, and the
    nm->A conversion happens exactly once, in ``io_struct.py``. Every input, every
    return value and every ``_nm`` parameter here is in nanometres.

复现的上游事实 / the upstream fact this module anchors on —— 合同 SPEC §1.2:
    "Two modalities: bb_ca (CA coordinates, atom37 index 1, **nanometres**)"
    上游只钉死了这一条几何事实（模态是 CA、单位是 nm）。本文件里其余所有阈值
    都是重构，逐条用 ⚠️ 标注，不冒充上游数字。
    That is the ONLY geometric fact upstream pins down (the modality is CA, the unit
    is nm). Every threshold below is a reconstruction, marked one by one, and never
    presented as an upstream number.

⚠️ 范围声明 / scope statement:
    本仓库复现的是 RFD4-Proteina 公开的**架构与训练目标**，**不加载**官方 435M
    权重，参数量也不与上游逐位一致。本模块是诊断层，不是上游代码的移植：上游自己
    的结构评估走全原子指标，而 CA-only 模型根本产不出那些原子。
    This repo reproduces the documented architecture and training objective of
    RFD4-Proteina. It does NOT load the official 435M weights and its parameter count
    is not bit-identical to upstream. This module is a diagnostic layer, not a port of
    upstream code: upstream validation uses full-atom metrics, and a CA-only model
    never produces the atoms those metrics need.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = [
    "CA_CA_DISTANCE_NM",
    "assign_secondary_structure",
    "bond_geometry_report",
    "ca_ca_distances",
    "center",
    "chain_breaks",
    "clash_count",
    "clashscore",
    "contact_map",
    "expected_radius_of_gyration",
    "handedness",
    "ideal_helix",
    "ideal_strand",
    "kabsch_rmsd",
    "min_nonbonded_nm",
    "radius_of_gyration",
    "validation_report",
    "virtual_dihedrals_deg",
]

Array = npt.NDArray[np.float64]
#: 布尔数组别名 —— contact_map 返回的是**掩码**不是坐标，用 Array 标注是错的，
#: mypy 会（正确地）指出 bool 数组不能当 float64 数组返回。
#: A boolean-array alias: contact_map returns a MASK, not coordinates, and typing it
#: as Array is simply wrong — mypy rightly refuses bool where float64 is promised.
BoolArray = npt.NDArray[np.bool_]

# 虚拟键 CA(i)-CA(i+1) 的理想长度，反式肽键下 3.8 Å。合同 §4.8 钉死 0.38 nm。
# The ideal CA(i)-CA(i+1) virtual bond, 3.8 A for a trans peptide. SPEC §4.8 pins 0.38 nm.
CA_CA_DISTANCE_NM: float = 0.38

# 除零保护，不是物理量。/ Division guard, not a physical quantity.
_EPS: float = 1e-12

# ⚠️ 重构 / RECONSTRUCTION: 合同没有给键长容差。取 ±0.02 nm (0.2 Å)，因为理想
# 螺旋/片层用合同钉死的参数生成出来就分别偏离 0.003 / 0.004 nm —— 容差必须宽于
# 生成器自身的偏差，又要窄到能抓住真正崩掉的链。
# The contract pins no bond tolerance. ±0.02 nm (0.2 A): wider than the 0.003 /
# 0.004 nm that the contract's own ideal builders deviate by, tight enough to catch a
# chain that has actually broken.
_CA_CA_TOLERANCE_NM: float = 0.02

# ⚠️ 重构 / RECONSTRUCTION: CA-only 二级结构判据的阈值全部是本仓库自定的，
# 上游没有发布过。取值直接来自本文件 ideal_helix / ideal_strand 用合同钉死的
# 参数算出来的值（见下方注释），再向两侧放宽 —— 所以判据和生成器自洽。
# Every CA-only secondary-structure threshold here is this repo's own; upstream
# publishes none. The windows are centred on what ideal_helix / ideal_strand produce
# with the contract's pinned parameters (values quoted below), then widened, so the
# classifier and the builders are self-consistent by construction.
_HELIX_D3_NM: tuple[float, float] = (0.45, 0.62)  # 理想螺旋 ideal helix  -> 0.505 nm
_HELIX_TAU_DEG: tuple[float, float] = (75.0, 105.0)  # 理想螺旋 ideal helix  -> 90.4 deg
_STRAND_D3_NM: tuple[float, float] = (0.85, 1.15)  # 理想片层 ideal strand -> 1.006 nm
_STRAND_TAU_DEG: tuple[float, float] = (105.0, 145.0)  # 理想片层 ideal strand -> 122.8 deg

# ⚠️ 重构 / RECONSTRUCTION: 一个螺旋至少要一整圈才算螺旋（100°/残基 -> ~4 个残基），
# 短于 3 的 E 段是 β-bridge 级别的噪声。用这两个下限掐掉孤立窗口的误判。
# A helix needs a full turn to be one (100 deg/residue -> ~4 residues); an E run below
# 3 is bridge-level noise. These minima kill isolated false-positive windows.
_MIN_HELIX_RUN: int = 4
_MIN_STRAND_RUN: int = 3


# --------------------------------------------------------------------------------------
# 内部工具 / internal helpers
# --------------------------------------------------------------------------------------
def _as_coords(coords: npt.ArrayLike) -> Array:
    """转成 (N,3) float64 nm 数组；拒绝 (3,N) 与批量输入 —— 转置是经典静默 bug。"""
    # np.asarray 直接吃 list / CPU torch.Tensor（走 __array__），所以本模块不 import torch。
    # np.asarray takes lists and CPU torch tensors via __array__, so no torch import here.
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"coords must be (N, 3) CA coordinates in nm, got shape {arr.shape}")
    return arr


def _pairwise_distances(xyz: Array) -> Array:
    """(N,N) 全对全欧氏距离，单位 nm。"""
    diff = xyz[:, None, :] - xyz[None, :, :]
    # einsum 比 norm(axis=-1) 少一次中间数组；N<=1024 时 (N,N,3) 已经是本文件最大的分配。
    # einsum avoids one temporary; (N,N,3) is the largest allocation in this file.
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


def _virtual_bond_angles_deg(xyz: Array) -> Array:
    """(N-2,) 虚拟键角 τ（度）；τ[k] 是残基 k+1 处 CA(k)-CA(k+1)-CA(k+2) 的夹角。"""
    v1 = xyz[:-2] - xyz[1:-1]
    v2 = xyz[2:] - xyz[1:-1]
    denom = np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), _EPS)
    cos = np.clip(np.einsum("ij,ij->i", v1, v2) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _in_window(value: float, window: tuple[float, float]) -> bool:
    """闭区间判定；NaN 自动落 False，所以发散的采样结果会被判成 'L' 而不是炸掉。"""
    # NaN compares False on both sides, so a diverged sample degrades to 'L', not a crash.
    return bool(window[0] <= value <= window[1])


def _drop_short_runs(labels: list[str]) -> list[str]:
    """把过短的 H / E 连续段降级为 'L'，消掉孤立窗口的误判。"""
    out = list(labels)
    start = 0
    for i in range(1, len(out) + 1):
        if i < len(out) and out[i] == out[start]:
            continue
        tag = out[start]
        length = i - start
        too_short = (tag == "H" and length < _MIN_HELIX_RUN) or (
            tag == "E" and length < _MIN_STRAND_RUN
        )
        if too_short:
            for j in range(start, i):
                out[j] = "L"
        start = i
    return out


# --------------------------------------------------------------------------------------
# 理想二级结构 / ideal secondary structure
# --------------------------------------------------------------------------------------
def ideal_helix(
    n: int, *, rise_nm: float = 0.15, radius_nm: float = 0.23, turn_deg: float = 100.0
) -> Array:
    """返回 (n,3) nm 的理想 α 螺旋 CA 坐标，沿 +z 轴盘旋；参数由合同 §4.8 钉死。"""
    # 合同钉死的 0.15 / 0.23 / 100° 自洽地给出 CA-CA = sqrt(rise² + (2r·sin(turn/2))²)
    #   = sqrt(0.15² + (2·0.23·sin50°)²) = 0.38297 nm，比理想 0.38 高 0.78% —— 不缩放，
    #   因为缩放会让"合同参数"和"实际几何"对不上，而 0.78% 已在 1% 验收线内。
    # The pinned 0.15 / 0.23 / 100 deg give CA-CA = 0.38297 nm, 0.78% above the ideal
    # 0.38 nm. We do NOT rescale: rescaling would decouple the pinned parameters from the
    # geometry they describe, and 0.78% is inside the 1% acceptance bar.
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    i = np.arange(n, dtype=np.float64)
    phi = np.radians(turn_deg) * i
    return np.stack([radius_nm * np.cos(phi), radius_nm * np.sin(phi), rise_nm * i], axis=1)


def ideal_strand(n: int, *, rise_nm: float = 0.33, zigzag_nm: float = 0.09) -> Array:
    """返回 (n,3) nm 的理想 β 伸展链 CA 坐标，沿 +z 推进、在 y 上交替锯齿。"""
    # 交替 ±zigzag ⇒ 相邻残基横向位移 2·zigzag，CA-CA = sqrt(0.33² + 0.18²) = 0.3759 nm，
    #   比理想 0.38 低 1.1%。合同钉死的是 rise 与 zigzag，不是键长，所以同样不缩放。
    #   β 片层真实的右手扭转没有建模 —— 合同没给扭转角，不编。
    # Alternating ±zigzag gives a 2·zigzag lateral step, so CA-CA = 0.3759 nm, 1.1% under
    # the ideal 0.38 nm. The contract pins rise and zigzag, not the bond, so again no
    # rescaling. The real right-handed beta twist is NOT modelled: upstream pins no twist
    # angle and we do not invent one.
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    i = np.arange(n)
    y = np.where(i % 2 == 0, zigzag_nm, -zigzag_nm).astype(np.float64)
    return np.stack([np.zeros(n, dtype=np.float64), y, rise_nm * i.astype(np.float64)], axis=1)


# --------------------------------------------------------------------------------------
# 全局形状 / global shape descriptors
# --------------------------------------------------------------------------------------
def center(coords: npt.ArrayLike) -> Array:
    """把 (N,3) nm 坐标平移到质心在原点；返回新数组，不原地修改。"""
    xyz = _as_coords(coords)
    if xyz.shape[0] == 0:
        return xyz
    return xyz - xyz.mean(axis=0, keepdims=True)


def radius_of_gyration(coords: npt.ArrayLike) -> float:
    """(N,3) nm 坐标的回转半径，单位 nm（等权，CA 不按残基质量加权）。"""
    xyz = _as_coords(coords)
    if xyz.shape[0] == 0:
        raise ValueError("radius_of_gyration needs at least 1 residue")
    centred = center(xyz)
    return float(np.sqrt(np.einsum("ij,ij->i", centred, centred).mean()))


def expected_radius_of_gyration(n: int) -> float:
    """紧致球状蛋白的经验回转半径 0.22·n^0.38 nm（即 2.2·N^0.38 Å 的 nm 写法）。"""
    # ⚠️ 重构 / RECONSTRUCTION: 合同 §4.8 钉死了 0.22 与 0.38 这两个数，但它们是
    # 球状蛋白的经验标度律，不是 RFD4-Proteina 发布的指标 —— 只能当"紧致程度"的
    # 参照线，不能当正确性判据。伸展的单根螺旋本来就远大于它。
    # SPEC §4.8 pins 0.22 and 0.38, but this is the empirical globular scaling law, not an
    # RFD4-Proteina metric: it is a compactness reference line, never a correctness test.
    # A single extended helix legitimately sits far above it.
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return 0.22 * float(n) ** 0.38


# --------------------------------------------------------------------------------------
# 局部几何 / local geometry
# --------------------------------------------------------------------------------------
def ca_ca_distances(coords: npt.ArrayLike) -> Array:
    """(N-1,) 相邻 CA 虚拟键长，单位 nm；N<2 时返回空数组。"""
    xyz = _as_coords(coords)
    if xyz.shape[0] < 2:
        return np.empty((0,), dtype=np.float64)
    return np.linalg.norm(xyz[1:] - xyz[:-1], axis=1)


def contact_map(coords: npt.ArrayLike, cutoff_nm: float = 0.8) -> BoolArray:
    """(N,N) 布尔接触图，out[i,j] = ||x_i - x_j|| < cutoff_nm（含平凡对角带）。"""
    # 对角线与 |i-j|<=2 的带必然为 True —— 这是画图的惯例，调用方想看长程接触自己掩掉。
    # The diagonal and the |i-j|<=2 band are trivially True, as contact-map figures
    # conventionally show; callers wanting long-range contacts mask that band themselves.
    xyz = _as_coords(coords)
    if xyz.shape[0] == 0:
        return np.empty((0, 0), dtype=bool)
    return _pairwise_distances(xyz) < float(cutoff_nm)


def clash_count(coords: npt.ArrayLike, cutoff_nm: float = 0.32) -> int:
    """|i-j| >= 2 且距离 < cutoff_nm 的 CA 对数；0.32 nm 由合同 §4.8 钉死。"""
    # 刻意排除 |i-j|<2：相邻 CA 被虚拟键锁在 0.38 nm，靠太近是**键长**坏了，不是空间
    # 冲突 —— 那条由 bond_geometry_report 的 mean/std/pct 负责，两个诊断保持正交。
    # |i-j|<2 is excluded on purpose: consecutive CAs are held at 0.38 nm by the virtual
    # bond, so a short one is a BOND defect, not a steric clash. That is what
    # bond_geometry_report's mean/std/pct measure; the two diagnostics stay orthogonal.
    xyz = _as_coords(coords)
    n = xyz.shape[0]
    if n < 3:
        return 0
    upper = np.triu(np.ones((n, n), dtype=bool), k=2)
    return int(np.count_nonzero((_pairwise_distances(xyz) < float(cutoff_nm)) & upper))


def assign_secondary_structure(coords: npt.ArrayLike) -> list[str]:
    """逐残基 'H'/'E'/'L'，仅用 CA 几何（i→i+3 距离 + 虚拟键角）；返回长度 N 的列表。

    这**不是 DSSP**：DSSP 判的是主链 N-H···O=C 氢键，而 CA-only 模型永远产不出 N 和 O，
    所以氢键根本无从算起。本函数是形状判据，不是氢键判据，不要拿去和 DSSP 对数字。
    This is NOT DSSP: DSSP scores backbone N-H...O=C hydrogen bonds, and a CA-only model
    never produces N or O, so those bonds cannot be computed at all. This is a shape
    criterion, not a hydrogen-bond one; do not compare its output against DSSP numbers.
    """
    xyz = _as_coords(coords)
    n = xyz.shape[0]
    labels = ["L"] * n
    if n < 4:
        return labels  # 不足 4 个残基连一个 i→i+3 窗口都凑不出 / no i->i+3 window exists
    tau = _virtual_bond_angles_deg(xyz)  # (n-2,), tau[k] 落在残基 k+1
    d3 = np.linalg.norm(xyz[3:] - xyz[:-3], axis=1)  # (n-3,) i→i+3 距离 nm
    votes_h = np.zeros(n, dtype=np.int32)
    votes_e = np.zeros(n, dtype=np.int32)
    for i in range(n - 3):
        # 窗口 i..i+3 的两个内部残基是 i+1 与 i+2，对应 tau[i] 与 tau[i+1]；两个都要合格，
        # 否则一个折角会被平均掉，把转角误判成螺旋。
        # The window's interior residues are i+1 and i+2 -> tau[i], tau[i+1]. BOTH must
        # qualify: averaging would let a single kink pass a turn off as a helix.
        t_a, t_b = float(tau[i]), float(tau[i + 1])
        d = float(d3[i])
        if (
            _in_window(d, _HELIX_D3_NM)
            and _in_window(t_a, _HELIX_TAU_DEG)
            and _in_window(t_b, _HELIX_TAU_DEG)
        ):
            votes_h[i : i + 4] += 1
        elif (
            _in_window(d, _STRAND_D3_NM)
            and _in_window(t_a, _STRAND_TAU_DEG)
            and _in_window(t_b, _STRAND_TAU_DEG)
        ):
            votes_e[i : i + 4] += 1
    for j in range(n):
        if votes_h[j] > votes_e[j]:
            labels[j] = "H"
        elif votes_e[j] > votes_h[j]:
            labels[j] = "E"
    return _drop_short_runs(labels)


# --------------------------------------------------------------------------------------
# 结构比对 / structural superposition
# --------------------------------------------------------------------------------------
def kabsch_rmsd(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Kabsch 最优旋转后 a 与 b 的 CA RMSD，单位 nm；两者形状必须同为 (N,3)。"""
    # d = sign(det(V·Uᵀ)) 这一项不能省：省掉会接受反射解，把镜像结构报成完美重合 ——
    # 对手性敏感的蛋白主链来说这是实打实的错误答案。
    # The d = sign(det(V·U^T)) term is mandatory: without it a reflection is accepted and a
    # mirror-image structure reports a perfect fit, which for a chiral backbone is simply
    # the wrong answer.
    pa, pb = _as_coords(a), _as_coords(b)
    if pa.shape != pb.shape:
        raise ValueError(f"kabsch_rmsd needs matching shapes, got {pa.shape} and {pb.shape}")
    if pa.shape[0] == 0:
        raise ValueError("kabsch_rmsd needs at least 1 residue")
    ca_, cb_ = center(pa), center(pb)
    u, _, vt = np.linalg.svd(ca_.T @ cb_)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag(np.array([1.0, 1.0, d])) @ u.T
    delta = ca_ @ rot.T - cb_
    return float(np.sqrt(np.einsum("ij,ij->i", delta, delta).mean()))


# --------------------------------------------------------------------------------------
# 汇总报告 / summary report
# --------------------------------------------------------------------------------------
def bond_geometry_report(coords: npt.ArrayLike) -> dict[str, float]:
    """(N,3) nm 主链的几何体检表：键长均值/标准差、合格率%、冲突数、Rg 与期望 Rg。"""
    # 合同 §4.8 把返回类型钉成 dict[str, float]，所以 clashes 也转成 float —— 全表同型
    # 才能直接丢进 JSON 给 viz 用，不用在前端分支两种数值类型。
    # SPEC §4.8 pins dict[str, float], so clashes is cast too: a uniform table drops
    # straight into the viz JSON with no numeric-type branching on the front end.
    xyz = _as_coords(coords)
    if xyz.shape[0] < 2:
        raise ValueError(f"bond_geometry_report needs at least 2 residues, got {xyz.shape[0]}")
    d = ca_ca_distances(xyz)
    within = np.abs(d - CA_CA_DISTANCE_NM) <= _CA_CA_TOLERANCE_NM
    return {
        "mean_ca_ca_nm": float(d.mean()),
        "std_ca_ca_nm": float(d.std()),  # 总体标准差 ddof=0 / population std, ddof=0
        "pct_within_tolerance": float(100.0 * within.mean()),
        "clashes": float(clash_count(xyz)),
        "rg_nm": float(radius_of_gyration(xyz)),
        "rg_expected_nm": float(expected_radius_of_gyration(xyz.shape[0])),
    }


# --------------------------------------------------------------------------------------
# 验证判据 / validation criteria
# --------------------------------------------------------------------------------------
# ★ 这一节为什么存在 ★
#   专业结构验证报告（wwPDB / MolProbity / Schrödinger / BIOVIA）共享一条根约定：
#   **每个数字都带着判据和参考分布出现**，而不是一根自定义归一化的进度条。
#   下面是 CA-only 坐标**能够诚实计算**的那一部分判据。需要全原子的 Ramachandran、
#   含氢 clashscore、以及 designability（ProteinMPNN → ESMFold → scRMSD）一律**不在此列**，
#   由 docs 显式声明为范围外，而不是用一个近似值冒充。
# ★ Why this section exists ★
#   Professional validation reports pair every number with a criterion and a reference
#   distribution. These are the criteria CA-only coordinates can carry honestly; the
#   all-atom ones are declared out of scope rather than approximated into something that
#   looks like the real metric.

#: CA 虚拟二面角 α 落在这个**绝对值**窗口内就算「螺旋型」，手性只在这些残基上判。
#: 理由：β 伸展段的 α 在 ±180° 附近，符号在数值噪声下来回翻，把它们算进去只会把
#: 手性比例稀释成 0.5，掩盖真正的镜像缺陷。理想 α 螺旋的 α ≈ +50°，窗口取 30-90°。
#: A dihedral counts as "helical" when |alpha| falls in this window; handedness is judged
#: on those residues only. Extended strands sit near ±180 deg where the sign flips on
#: numerical noise, and including them would dilute the fraction toward 0.5 and hide a
#: genuine mirror-image defect. The ideal alpha-helix sits at +50 deg.
_HELICAL_DIHEDRAL_DEG: tuple[float, float] = (30.0, 90.0)

#: 键长超过这个倍数就判为**断链**（分类失败），而不是「键长偏差大」（精度问题）。
#: A bond longer than this multiple is a CHAIN BREAK — a categorical failure, reported
#: separately from bond-length precision.
_CHAIN_BREAK_FACTOR: float = 1.5


def virtual_dihedrals_deg(coords: npt.ArrayLike) -> Array:
    """(N,3) nm → (N-3,) CA 虚拟二面角 α（度，(-180,180]）；N<4 返回空数组。"""
    # ★ 为什么是这个量 ★ 手性是 CA-only 坐标唯一能查的「立体化学」。反射是非正常变换
    # （det = -1），而二面角由两个叉积构成 —— 叉积是赝矢量，所以 α 在镜像下**整体反号**，
    # 其余所有指标（键长、Rg、冲突数）在镜像下**完全不变**。不查它，一条左手螺旋会
    # 以满分通过验证。
    # Handedness is the only stereochemistry CA-only coordinates can carry. Reflection is
    # improper (det = -1) and the dihedral is built from two cross products, which are
    # pseudovectors — so alpha flips sign under mirroring while bond length, Rg and clash
    # count are all invariant. Without this, a mirrored chain validates perfectly.
    xyz = _as_coords(coords)
    if xyz.shape[0] < 4:
        return np.zeros((0,), dtype=np.float64)
    # ⚠️ 符号约定不是小事，必须是 IUPAC 的那一个 ⚠️
    # 第一版把第一个键向量写成 p(i+1)-p(i) 而不是 p(i)-p(i+1)，角度整体反号：理想右手
    # α 螺旋算出 **-50°**。单测照教科书的 +50° 写，于是当场红掉 —— 这正是它存在的理由。
    # 若当时顺手把测试改成 <0 迁就实现，页面就会把每一条**右手**螺旋判成左手，
    # 而且所有其它指标都正常，没有任何别的信号会提示这件事。
    # The first version used p(i+1)-p(i) as the leading bond instead of p(i)-p(i+1), which
    # negates the whole angle: the ideal RIGHT-handed helix came out at -50 deg. The test
    # is written against the textbook +50 deg and caught it. Had the test been relaxed to
    # match the code, the page would have labelled every right-handed helix left-handed,
    # with every other metric looking perfectly normal.
    # 下面是标准形式（投影到以 b_axis 为法向的平面再取带符号夹角），可逐行对照文献。
    # The standard projection form, line-for-line checkable against the literature.
    b = xyz[1:] - xyz[:-1]
    lead = -b[:-2]  # p(i) - p(i+1)，注意负号 / note the sign
    axis = b[1:-1]
    trail = b[2:]
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), _EPS)
    v = lead - np.einsum("ij,ij->i", lead, axis)[:, None] * axis
    w = trail - np.einsum("ij,ij->i", trail, axis)[:, None] * axis
    x = np.einsum("ij,ij->i", v, w)
    y = np.einsum("ij,ij->i", np.cross(axis, v), w)
    return np.degrees(np.arctan2(y, x))


def handedness(coords: npt.ArrayLike) -> dict[str, float]:
    """螺旋型残基的手性：{right_handed_fraction, mean_dihedral_deg}；无此类残基则为 NaN。"""
    # NaN 不是偷懒：没有螺旋型残基时「右手比例」根本**没有定义**，填 0.0 会被读成
    # 「全是左手」—— 把「测不了」谎报成「测出来很糟」。调用方（build_viz）把非有限值
    # 序列化成 null，页面显示 "—"。
    # NaN is deliberate: with no helical residues the fraction is UNDEFINED, and writing
    # 0.0 would read as "entirely left-handed" — reporting "not measurable" as "measured
    # and terrible". build_viz serialises non-finite values to null and the page shows "—".
    alpha = virtual_dihedrals_deg(coords)
    lo, hi = _HELICAL_DIHEDRAL_DEG
    helical = alpha[(np.abs(alpha) >= lo) & (np.abs(alpha) <= hi)]
    if helical.size == 0:
        return {"right_handed_fraction": float("nan"), "mean_dihedral_deg": float("nan")}
    return {
        "right_handed_fraction": float(np.count_nonzero(helical > 0.0) / helical.size),
        "mean_dihedral_deg": float(helical.mean()),
    }


def chain_breaks(coords: npt.ArrayLike, *, factor: float = _CHAIN_BREAK_FACTOR) -> int:
    """CA-CA 键长 > factor × 0.38 nm 的键数 —— 断链与键长精度是两种缺陷，分开报。"""
    xyz = _as_coords(coords)
    if xyz.shape[0] < 2:
        return 0
    return int(np.count_nonzero(ca_ca_distances(xyz) > factor * CA_CA_DISTANCE_NM))


def clashscore(coords: npt.ArrayLike, cutoff_nm: float = 0.32) -> float:
    """每 1000 个 CA 的冲突数（MolProbity 的归一化约定），不同链长之间可直接比较。"""
    # 原始计数随链长增长：96 残基的 20 处和 400 残基的 20 处是完全不同的严重程度。
    # ⚠️ 这**不是** MolProbity clashscore：那个是每 1000 个**原子**（含氢）、判据是
    # 范德华半径重叠 ≥ 0.4 Å。本函数是它的 CA-only 类比，名字里的 per_1000 指 CA。
    # NOT MolProbity's clashscore, which is per 1000 ATOMS including hydrogens with a
    # >= 0.4 A van der Waals overlap criterion. This is the CA-only analogue.
    xyz = _as_coords(coords)
    if xyz.shape[0] == 0:
        return 0.0
    return float(1000.0 * clash_count(xyz, cutoff_nm) / xyz.shape[0])


def min_nonbonded_nm(coords: npt.ArrayLike) -> float:
    """最近的非键（|i-j|≥2）CA-CA 距离，nm；少于 3 个残基时抛 ValueError。"""
    # 和计数并列报告：一处灾难性重叠（0.05 nm）和二十处轻微接触（0.31 nm）在计数上
    # 可能都是「20 处冲突」，但它们是完全不同的缺陷。验证报告必须让极端值单独可见。
    # Reported alongside the count: one catastrophic overlap and twenty marginal contacts
    # can share a count while being entirely different defects.
    xyz = _as_coords(coords)
    n = xyz.shape[0]
    if n < 3:
        raise ValueError(f"min_nonbonded_nm needs at least 3 residues, got {n}")
    d = _pairwise_distances(xyz)
    return float(d[np.triu(np.ones((n, n), dtype=bool), k=2)].min())


def validation_report(coords: npt.ArrayLike) -> dict[str, float]:
    """(N,3) nm → 验证面板读的**唯一**一张表：体检表全部键 + 五个判据 + Rg 比值。"""
    # ★ 为什么是超集而不是另起一张表 ★ 页面只认一张表就不会出现「两张表算法不同、
    # 数字对不上」的经典故障。bond_geometry_report 的键被合同 §4.8 钉死，原样保留。
    # One table, so the page can never render two disagreeing numbers for one quantity.
    # bond_geometry_report's keys are pinned by SPEC §4.8 and are carried through as-is.
    xyz = _as_coords(coords)
    report = dict(bond_geometry_report(xyz))
    hand = handedness(xyz)
    report["chain_breaks"] = float(chain_breaks(xyz))
    report["clashscore_per_1000"] = clashscore(xyz)
    report["min_nonbonded_nm"] = min_nonbonded_nm(xyz)
    report["right_handed_fraction"] = hand["right_handed_fraction"]
    report["mean_dihedral_deg"] = hand["mean_dihedral_deg"]
    report["rg_ratio"] = float(report["rg_nm"] / max(report["rg_expected_nm"], _EPS))
    return report
