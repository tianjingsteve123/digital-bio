"""
tests.test_geometry —— 主链几何工具箱的规格 / the spec of the backbone geometry toolbox
=========================================================================================

覆盖契约 §5 的 ``test_geometry.py`` 条目：理想螺旋的 CA-CA 间距约 0.38 nm 且零冲突、
已知形状的回转半径、``assign_secondary_structure(ideal_helix)`` 压倒性地判为 'H'。
Covers the contract §5 entry for ``test_geometry.py``: the ideal helix spaces its CAs at
about 0.38 nm with zero clashes, the radius of gyration of a known shape, and
``assign_secondary_structure(ideal_helix)`` coming back overwhelmingly 'H'.

★ 这个文件为什么要存在 ★
    ``geometry`` 是整条链路唯一的**度量衡**：训练分布、采样轨迹、可视化、PDB/CIF 落盘
    全都拿它判好坏。它自己错了，上面每一层都会用一把坏尺子量出"合格"的结果。
★ Why this file exists ★
    ``geometry`` is the single measuring stick of the whole pipeline — the training
    distribution, the sampling trajectory, the viz and the structure writers all grade
    themselves with it. If the ruler is wrong, every layer above reports "fine" while
    being wrong.

单位 / units: 本文件每一个数字都是 **纳米 nm**，和被测模块一致。
    Every number here is in NANOMETRES, as in the module under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from rfd4lab.model import geometry as geo

# 理想螺旋用契约 §4.8 钉死的 0.15 / 0.23 / 100° 算出来的键长是 0.38298 nm，比 0.38 高
# 0.78%；理想片层用 0.33 / 0.09 算出来是 0.37590 nm，低 1.1%。两个模块注释都写明了
# **不缩放**（缩放会让"契约参数"和它描述的几何脱钩），所以验收带必须宽于这两个偏差。
# The pinned helix parameters give 0.38298 nm (+0.78%) and the pinned strand parameters
# 0.37590 nm (-1.1%). Both builders document that they deliberately do NOT rescale, since
# rescaling would decouple the pinned parameters from the geometry they describe — so the
# acceptance band here has to be wider than those two deviations.
_HELIX_BOND_REL_TOL: float = 0.01
_STRAND_BOND_REL_TOL: float = 0.015


# =============================================================================
# 理想二级结构 / ideal secondary structure
# =============================================================================


def test_ideal_helix_bond_length_and_no_clashes() -> None:
    """契约 §5 的头条：理想螺旋 CA-CA ≈ 0.38 nm、键长恒定、零空间冲突。"""
    coords = geo.ideal_helix(40)
    bonds = geo.ca_ca_distances(coords)

    assert coords.shape == (40, 3)
    assert bonds.shape == (39,)
    assert bonds.mean() == pytest.approx(geo.CA_CA_DISTANCE_NM, rel=_HELIX_BOND_REL_TOL)
    # 恒定而不只是均值对：生成器是闭式的，逐根键必须完全一样长。只检均值的话，
    # 一半键 0.2 / 一半 0.56 也能"通过"。
    # Constant, not merely correct on average: the builder is closed-form, so every bond
    # must be identical. A mean-only check would pass a chain of alternating 0.2 / 0.56.
    assert bonds.std() == pytest.approx(0.0, abs=1e-12)
    assert geo.clash_count(coords) == 0


def test_ideal_strand_bond_length_and_no_clashes() -> None:
    """理想伸展链同样满足 CA-CA ≈ 0.38 nm 且无冲突（容差比螺旋宽，见模块头注释）。"""
    coords = geo.ideal_strand(24)
    bonds = geo.ca_ca_distances(coords)

    assert coords.shape == (24, 3)
    assert bonds.mean() == pytest.approx(geo.CA_CA_DISTANCE_NM, rel=_STRAND_BOND_REL_TOL)
    assert bonds.std() == pytest.approx(0.0, abs=1e-12)
    assert geo.clash_count(coords) == 0


def test_ideal_helix_is_a_helix_about_the_z_axis() -> None:
    """螺旋的半径恒定、沿 +z 单调推进 —— 这是"它真是个螺旋"而不只是"键长对"的判据。"""
    coords = geo.ideal_helix(30, rise_nm=0.15, radius_nm=0.23, turn_deg=100.0)
    radii = np.linalg.norm(coords[:, :2], axis=1)

    assert radii == pytest.approx(np.full(30, 0.23))
    assert np.all(np.diff(coords[:, 2]) > 0.0)
    assert coords[:, 2] == pytest.approx(0.15 * np.arange(30))


def test_ideal_strand_zigzags_in_a_plane() -> None:
    """伸展链在 x=0 平面上沿 y 交替锯齿、沿 +z 推进；真实的 β 右手扭转刻意没有建模。"""
    coords = geo.ideal_strand(10, rise_nm=0.33, zigzag_nm=0.09)

    assert coords[:, 0] == pytest.approx(np.zeros(10))
    assert coords[:, 1] == pytest.approx(np.where(np.arange(10) % 2 == 0, 0.09, -0.09))
    assert coords[:, 2] == pytest.approx(0.33 * np.arange(10))


@pytest.mark.parametrize("builder", [geo.ideal_helix, geo.ideal_strand])
def test_ideal_builders_accept_zero_and_reject_negative(builder) -> None:
    """n=0 返回空的 (0,3)（下游拼接时不用特判），n<0 抛 ValueError。"""
    assert builder(0).shape == (0, 3)
    with pytest.raises(ValueError):
        builder(-1)


# =============================================================================
# 全局形状 / global shape descriptors
# =============================================================================


def test_radius_of_gyration_of_a_known_shell() -> None:
    """契约 §5 点名的"已知形状"：六个点各距原点 r 的壳，Rg 必须精确等于 r。"""
    # 解析解：Rg² = <|x - x̄|²>，六个点对称所以 x̄ = 0、每个 |x|² = r² ⇒ Rg = r。
    # 这是本文件唯一一个**闭式**基准，所以用 abs 容差而不是 rel —— 它该精确到浮点。
    # Analytic: Rg^2 = <|x - mean|^2>; the shell is symmetric so the mean is 0 and every
    # |x|^2 is r^2, giving Rg = r exactly. This is the file's only closed-form reference,
    # hence an absolute tolerance: it should be exact to floating point.
    r = 2.5
    shell = np.array(
        [[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]], dtype=np.float64
    )

    assert geo.radius_of_gyration(shell) == pytest.approx(r, abs=1e-12)


def test_radius_of_gyration_is_translation_invariant() -> None:
    """Rg 只描述形状，平移不改变它 —— 采样器每帧居中后 Rg 曲线才读得懂。"""
    coords = geo.ideal_helix(20)
    moved = coords + np.array([13.0, -7.0, 4.0])

    assert geo.radius_of_gyration(moved) == pytest.approx(geo.radius_of_gyration(coords))


def test_expected_radius_of_gyration_follows_the_scaling_law() -> None:
    """紧致球状蛋白的参照线 0.22·n^0.38，随链长单调上升；n<1 抛 ValueError。"""
    for n in (1, 10, 64, 1024):
        assert geo.expected_radius_of_gyration(n) == pytest.approx(0.22 * n**0.38)
    assert geo.expected_radius_of_gyration(48) < geo.expected_radius_of_gyration(96)
    with pytest.raises(ValueError):
        geo.expected_radius_of_gyration(0)


def test_center_moves_the_centroid_to_the_origin_without_mutating_input() -> None:
    """center 返回新数组、质心归零；原地修改会让调用方的轨迹帧被悄悄改掉。"""
    coords = geo.ideal_helix(16) + np.array([5.0, 5.0, 5.0])
    original = coords.copy()
    centred = geo.center(coords)

    assert centred.mean(axis=0) == pytest.approx(np.zeros(3), abs=1e-12)
    assert coords == pytest.approx(original)  # 入参没被动过 / the input is untouched


# =============================================================================
# 局部几何 / local geometry
# =============================================================================


def test_ca_ca_distances_length_and_degenerate_input() -> None:
    """长度恒为 N-1；N<2 返回空数组而不是抛错（单残基链是合法输入）。"""
    assert geo.ca_ca_distances(geo.ideal_helix(7)).shape == (6,)
    assert geo.ca_ca_distances(np.zeros((1, 3))).shape == (0,)
    assert geo.ca_ca_distances(np.zeros((0, 3))).shape == (0,)


def test_contact_map_is_symmetric_with_a_true_diagonal() -> None:
    """接触图对称、对角恒 True，且严格按 cutoff 判定。"""
    coords = geo.ideal_helix(12)
    cmap = geo.contact_map(coords, cutoff_nm=0.6)

    assert cmap.dtype == np.bool_
    assert cmap.shape == (12, 12)
    assert np.array_equal(cmap, cmap.T)
    assert np.all(np.diag(cmap))
    # 相邻残基被虚拟键锁在 0.38 nm，所以 0.6 nm 的 cutoff 下必然接触；
    # 换一个比它还小的 cutoff 则必然不接触 —— 两头都卡住才证明用的是 cutoff 而不是常量。
    # Consecutive CAs sit at 0.38 nm, so a 0.6 nm cutoff must see them and a 0.3 nm cutoff
    # must not. Pinning both ends is what proves the cutoff is actually used.
    assert cmap[0, 1]
    assert not geo.contact_map(coords, cutoff_nm=0.3)[0, 1]


def test_contact_map_of_an_empty_structure() -> None:
    """空结构返回 (0,0)，让可视化的"还没有设计"状态不必特判。"""
    assert geo.contact_map(np.zeros((0, 3))).shape == (0, 0)


def test_clash_count_ignores_bonded_neighbours_but_counts_real_overlaps() -> None:
    """|i-j|<2 的近距属于键长缺陷不计入；|i-j|>=2 的近距逐对计数。"""
    # 理想螺旋每根键 0.38 nm < 0.32 nm 的 cutoff 吗？不 —— 但把 cutoff 抬到 0.5 nm，
    # 所有相邻对都会落进去；仍然必须是 0，这才证明 |i-j|<2 真的被排除了。
    # Raising the cutoff to 0.5 nm brings every bonded pair inside it; the count must still
    # be 0, which is what proves the |i-j|<2 band is genuinely excluded.
    helix = geo.ideal_helix(10)
    assert geo.clash_count(helix, cutoff_nm=0.5) == 0

    # 构造两对真冲突：(0,4) 相距 0.112 nm、(1,4) 相距 0.284 nm，都在 0.32 nm 以内。
    # Two genuine clashes: (0,4) at 0.112 nm and (1,4) at 0.284 nm, both inside 0.32 nm.
    coords = np.array(
        [[0.0, 0.0, 0.0], [0.38, 0.0, 0.0], [0.76, 0.0, 0.0], [0.76, 0.2, 0.0], [0.1, 0.05, 0.0]]
    )
    assert geo.clash_count(coords) == 2
    assert geo.clash_count(coords[:2]) == 0  # N<3 连一个 |i-j|>=2 的对都没有 / no such pair


# =============================================================================
# 二级结构指派 / secondary-structure assignment
# =============================================================================


def test_assign_secondary_structure_on_the_ideal_helix_is_overwhelmingly_h() -> None:
    """契约 §5 的头条：理想螺旋压倒性判 'H'（本实现下实测 100%）。"""
    labels = geo.assign_secondary_structure(geo.ideal_helix(36))

    assert len(labels) == 36
    assert set(labels) <= {"H", "E", "L"}
    assert labels.count("H") / len(labels) >= 0.9


def test_assign_secondary_structure_on_the_ideal_strand_is_overwhelmingly_e() -> None:
    """对偶的一半：理想伸展链判 'E'。两条都卡住，才说明判据不是"永远回答同一个字母"。"""
    labels = geo.assign_secondary_structure(geo.ideal_strand(24))

    assert labels.count("E") / len(labels) >= 0.9


def test_assign_secondary_structure_needs_a_full_window() -> None:
    """残基数 < 4 时连一个 i→i+3 窗口都凑不出，全部回退 'L'，而不是抛错。"""
    for n in (0, 1, 2, 3):
        assert geo.assign_secondary_structure(np.zeros((n, 3))) == ["L"] * n


def test_assign_secondary_structure_degrades_to_loop_on_non_finite_input() -> None:
    """发散的采样结果（NaN）被判成 'L' 而不是炸掉 —— 中途可视化不能被一帧坏数据打断。"""
    # NaN 在两侧比较上都返回 False，所以窗口判定自然落空。这是模块注释明说的行为，
    # 不是巧合：采样发散时可视化要能继续画完，由 io_struct 在落盘处拦截非有限值。
    # NaN compares False on both sides, so the window test simply fails. The module states
    # this on purpose: a diverged frame must not break mid-run plotting, and io_struct is
    # the layer that refuses non-finite values at write time.
    coords = geo.ideal_helix(8)
    coords[3] = np.nan

    labels = geo.assign_secondary_structure(coords)
    assert len(labels) == 8
    assert set(labels) <= {"H", "E", "L"}


# =============================================================================
# 结构比对 / structural superposition
# =============================================================================


def test_kabsch_rmsd_is_invariant_under_rotation_and_translation() -> None:
    """刚体变换后的同一条链，RMSD 必须是 0 —— 这是 Kabsch 存在的理由。"""
    coords = geo.ideal_helix(20)
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    moved = coords @ rot.T + np.array([3.0, 1.0, -2.0])

    assert geo.kabsch_rmsd(coords, moved) == pytest.approx(0.0, abs=1e-9)
    assert geo.kabsch_rmsd(coords, coords) == pytest.approx(0.0, abs=1e-9)


def test_kabsch_rmsd_refuses_to_accept_a_mirror_image() -> None:
    """★ 手性 ★ 镜像结构不是完美重合：少了 det 符号修正的 Kabsch 会报 0，那是错答案。"""
    # 蛋白主链是手性的，左手螺旋和右手螺旋是两个不同的分子。反射解一旦被接受，
    # "重现了参考结构"这句话就彻底失去意义。
    # A backbone is chiral: a left-handed helix is a different molecule from a right-handed
    # one. Accept the reflection and "we reproduced the reference" stops meaning anything.
    coords = geo.ideal_helix(20)
    mirrored = coords * np.array([1.0, 1.0, -1.0])

    assert geo.kabsch_rmsd(coords, mirrored) > 0.1


def test_kabsch_rmsd_rejects_mismatched_shapes() -> None:
    """形状不同就没有逐残基对应关系，必须抛错而不是广播出一个数。"""
    with pytest.raises(ValueError):
        geo.kabsch_rmsd(geo.ideal_helix(5), geo.ideal_helix(6))


# =============================================================================
# 汇总报告 / summary report
# =============================================================================


def test_bond_geometry_report_keys_and_values() -> None:
    """契约 §4.8 钉死的六个键，值全部是 float（整表同型才能直接进可视化 JSON）。"""
    report = geo.bond_geometry_report(geo.ideal_helix(30))

    assert set(report) == {
        "mean_ca_ca_nm",
        "std_ca_ca_nm",
        "pct_within_tolerance",
        "clashes",
        "rg_nm",
        "rg_expected_nm",
    }
    assert all(isinstance(v, float) for v in report.values())
    # clashes 也是 float，不是 int —— 这是契约写死的返回类型，可视化前端因此不用分支。
    # clashes is a float too, by the contract's return type, so the viz needs no branching.
    assert isinstance(report["clashes"], float)

    assert report["mean_ca_ca_nm"] == pytest.approx(geo.CA_CA_DISTANCE_NM, rel=_HELIX_BOND_REL_TOL)
    assert report["pct_within_tolerance"] == pytest.approx(100.0)
    assert report["clashes"] == 0.0
    assert report["rg_expected_nm"] == pytest.approx(geo.expected_radius_of_gyration(30))


def test_bond_geometry_report_needs_at_least_two_residues() -> None:
    """单残基没有键，报告无从谈起，抛 ValueError 而不是返回一张 NaN 表。"""
    with pytest.raises(ValueError):
        geo.bond_geometry_report(np.zeros((1, 3)))


# =============================================================================
# 输入校验 / input validation
# =============================================================================


@pytest.mark.parametrize(
    "fn",
    [
        geo.center,
        geo.radius_of_gyration,
        geo.ca_ca_distances,
        geo.contact_map,
        geo.clash_count,
        geo.assign_secondary_structure,
        geo.bond_geometry_report,
    ],
)
def test_every_entry_point_rejects_transposed_coordinates(fn) -> None:
    """★ (3,N) 必须抛错 ★ 转置是本模块的经典静默 bug：广播会给出一个看着正常的错数。"""
    with pytest.raises(ValueError):
        fn(np.zeros((3, 10)))


# =============================================================================
# 验证面板的指标 / the validation-panel metrics
# =============================================================================
# ★ 这一组为什么存在 ★
#   专业结构验证报告（wwPDB / MolProbity / Schrodinger）的共同约定是：每个数字都带着
#   **判据**和**参考分布**出现，而不是一根自定义公式的进度条。下面六个函数就是本项目
#   CA-only 坐标**能够诚实计算**的那一部分判据 —— 需要全原子的 Ramachandran、
#   clashscore（含氢）、designability 一律不在此列，由文档显式声明为范围外。
# ★ Why this block exists ★
#   Professional validation reports pair every number with a criterion and a reference
#   distribution. These are the criteria a CA-only model can compute honestly; the
#   all-atom ones are declared out of scope rather than faked.


def test_virtual_dihedrals_of_the_ideal_helix_are_right_handed() -> None:
    """L-氨基酸的 α 螺旋恒为**右手**，CA 虚拟二面角 α ≈ +50°，且逐残基恒定。"""
    # 这是整组里最有信息量的一条：生成模型的损失函数里没有任何手性项，所以它完全
    # 可能吐出镜像结构 —— 而镜像结构的键长、Rg、冲突数**全部合格**。不查手性，
    # 一条左手螺旋会以满分通过验证面板。
    # The loss has no chiral term, so a mirror image is possible — and a mirrored chain
    # passes bond length, Rg and clash checks with full marks. Without this test a
    # left-handed helix would score perfectly.
    alpha = geo.virtual_dihedrals_deg(geo.ideal_helix(30))

    assert alpha.shape == (27,)
    assert np.all(alpha > 0.0), "理想 α 螺旋必须是右手 / the ideal helix must be right-handed"
    assert float(alpha.mean()) == pytest.approx(50.0, abs=5.0)
    assert float(alpha.std()) == pytest.approx(0.0, abs=1e-6), "规则螺旋的 α 必须恒定"


def test_virtual_dihedrals_flip_sign_under_reflection() -> None:
    """镜像一条链，每个虚拟二面角都必须反号 —— 这正是手性判据的全部依据。"""
    coords = geo.ideal_helix(24)
    mirrored = coords * np.array([1.0, 1.0, -1.0])  # 关于 xy 平面反射 / reflect through xy

    assert geo.virtual_dihedrals_deg(mirrored) == pytest.approx(
        -geo.virtual_dihedrals_deg(coords), abs=1e-9
    )


def test_virtual_dihedrals_need_four_residues() -> None:
    """少于 4 个残基没有二面角可言：返回空数组，而不是抛异常或补零。"""
    for n in (0, 1, 2, 3):
        assert geo.virtual_dihedrals_deg(geo.ideal_helix(n)).shape == (0,)


def test_handedness_separates_a_helix_from_its_mirror() -> None:
    """右手螺旋 right_fraction=1、镜像=0；平均 α 大小相同、符号相反。"""
    coords = geo.ideal_helix(30)
    right = geo.handedness(coords)
    left = geo.handedness(coords * np.array([1.0, 1.0, -1.0]))

    assert right["right_handed_fraction"] == pytest.approx(1.0)
    assert left["right_handed_fraction"] == pytest.approx(0.0)
    assert right["mean_dihedral_deg"] == pytest.approx(-left["mean_dihedral_deg"], abs=1e-9)


def test_chain_breaks_counts_only_stretched_bonds() -> None:
    """断链 = 键长超过 1.5×0.38 nm 的那几根；正常链为 0，与键长精度分开报。"""
    # 断链是**分类失败**（链根本不连通），和"键长偏差 6%"是两种完全不同的缺陷，
    # 所以必须分开计数 —— 把它们混进一个均值里，一条断成两截的链看起来只是"偏差大"。
    # A broken chain is a categorical failure, not a precision problem.
    assert geo.chain_breaks(geo.ideal_helix(20)) == 0

    snapped = geo.ideal_helix(20)
    snapped[10:] += np.array([0.0, 0.0, 2.0])  # 在第 10 根键上撕开 2 nm
    assert geo.chain_breaks(snapped) == 1


def test_clashscore_is_a_rate_not_a_count() -> None:
    """冲突按每 1000 个 CA 归一（MolProbity 约定），所以不同链长可以横向比较。"""
    # 原始计数随链长增长，96 残基的 20 处和 400 残基的 20 处是完全不同的严重程度。
    # A raw count grows with chain length; a rate is what makes two chains comparable.
    clean = geo.ideal_helix(50)
    assert geo.clashscore(clean) == pytest.approx(0.0)

    squashed = np.zeros((10, 3), dtype=np.float64)
    squashed[:, 2] = np.arange(10) * 0.38
    squashed[5] = squashed[0]  # 把第 5 个残基叠到第 0 个上 / superpose two residues
    assert geo.clashscore(squashed) == pytest.approx(1000.0 * geo.clash_count(squashed) / 10.0)


def test_min_nonbonded_distance_reports_the_single_worst_contact() -> None:
    """最近的非键接触距离：一处灾难性重叠和多处轻微接触是两种缺陷，必须分别可见。"""
    coords = geo.ideal_helix(30)
    assert geo.min_nonbonded_nm(coords) > geo.CA_CA_DISTANCE_NM * 0.8

    coords[20] = coords[2] + np.array([0.05, 0.0, 0.0])
    assert geo.min_nonbonded_nm(coords) == pytest.approx(0.05, abs=1e-9)


def test_validation_report_is_a_superset_of_the_bond_report() -> None:
    """验证表必须包含体检表的全部键，再加五个判据 —— 页面只读这一张表。"""
    coords = geo.ideal_helix(40)
    bond = geo.bond_geometry_report(coords)
    report = geo.validation_report(coords)

    assert set(bond).issubset(report), "验证表不能丢掉体检表的任何一个键"
    for extra in (
        "chain_breaks",
        "clashscore_per_1000",
        "min_nonbonded_nm",
        "right_handed_fraction",
        "mean_dihedral_deg",
    ):
        assert extra in report, extra
    assert all(isinstance(v, float) for v in report.values()), "全表同型才能直接进 JSON"
