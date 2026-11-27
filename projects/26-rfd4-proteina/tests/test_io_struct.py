"""
tests.test_io_struct —— 结构落盘的规格 / the spec of the structure writers
===========================================================================

覆盖契约 §5 的 ``test_io_struct.py`` 条目：PDB 行恰好 80 列、解析回来与输入坐标一致
（单位 Å）、CIF 的 ``atom_site`` loop 形式正确、轨迹 JSON 往返无损。
Covers the contract §5 entry: PDB lines are exactly 80 columns and parse back to the same
coordinates in ångström, the CIF carries a well-formed ``atom_site`` loop, and the
trajectory JSON round-trips.

★ 本文件真正守的是单位 ★
    模型侧一律 **nm**，PDB / mmCIF 的坐标列一律 **Å**，换算（×10）在整条链路上只发生
    在这一个模块里。弄错 10 倍的结构在 PyMOL 里看起来仍然"像个蛋白"，只是大 10 倍 ——
    这是本领域最经典的静默 bug，所以每一条往返测试都显式乘 ``NM_TO_ANGSTROM``。
★ What this file really guards is the unit ★
    Model space is NANOMETRES, PDB/mmCIF coordinate columns are ÅNGSTRÖM, and the x10
    conversion happens in this one module only. A 10x unit error still looks like a protein
    in PyMOL, just a huge one — the classic silent bug of the field — so every round-trip
    assertion below multiplies by ``NM_TO_ANGSTROM`` explicitly.

⚠️ CA-only：写出的文件每个残基只有一个 CA，N/C/O **不伪造**。测试也因此检查那几条
    REMARK 真的在文件里 —— 警告被截断或漏掉，比没有警告更糟。
⚠️ CA-only: one CA per residue and no fabricated N/C/O, which is why the tests check the
    REMARK lines are actually present — a truncated or missing warning is worse than none.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rfd4lab.model import geometry as geo
from rfd4lab.model import io_struct as io
from rfd4lab.model.sampler import Trajectory

# PDB 的 8.3f 坐标列最多保留 3 位小数 ⇒ 往返误差上限是半个最低位，0.0005 Å。
# 判定用 1e-3 Å（= 1e-4 nm）：比舍入宽一点，远窄于任何真实的坐标错误。
# A PDB 8.3f column keeps three decimals, so the round-trip error is at most half an ulp of
# the last digit: 0.0005 A. The bar is 1e-3 A (1e-4 nm) — above the rounding, far below any
# genuine coordinate defect.
_COORD_TOL_A: float = 1e-3

_PDB_LINE_WIDTH: int = 80


@pytest.fixture
def backbone() -> np.ndarray:
    """一条 (12,3) nm 的理想螺旋，作为所有落盘测试的输入 / the (12,3) nm input for every writer."""
    return geo.ideal_helix(12)


def _atom_lines(text: str) -> list[str]:
    """取出 ATOM 记录 / the ATOM records of a PDB text."""
    return [line for line in text.splitlines() if line.startswith("ATOM")]


def _parse_pdb_xyz(text: str) -> np.ndarray:
    """按 wwPDB 的定宽列（31-38 / 39-46 / 47-54）解析坐标，单位 Å。"""
    # 刻意按**列切**而不是 split()：定宽格式的意义就在列位置，split 会让一个列宽算错的
    # 文件照样"解析成功"，于是测试再也抓不到错位。
    # Columns on purpose, never split(): the whole point of a fixed-width format is the
    # column positions, and split() would happily parse a file whose columns have drifted.
    return np.array(
        [[float(line[30:38]), float(line[38:46]), float(line[46:54])] for line in _atom_lines(text)]
    )


# =============================================================================
# 常量 / constants
# =============================================================================


def test_nm_to_angstrom_is_the_only_conversion_constant() -> None:
    """nm → Å 是 ×10，且整个仓库只在这里写一次。"""
    assert io.NM_TO_ANGSTROM == 10.0


def test_default_sequence_is_poly_glycine() -> None:
    """CA-only 模型不设计序列，占位用 GLY（唯一无侧链的残基），不是 ALA。"""
    # 写 ALA 会让下游以为模型产出了一个 CB —— 它没有。
    # Poly-ALA would imply a CB the model never produced.
    assert io.default_sequence(5) == "GGGGG"
    assert io.default_sequence(0) == ""
    with pytest.raises(ValueError):
        io.default_sequence(-1)


# =============================================================================
# PDB
# =============================================================================


def test_pdb_lines_are_exactly_80_columns(backbone: np.ndarray, tmp_path: Path) -> None:
    """★ 契约 §5 的头条 ★ 每一行恰好 80 列，且恰好 80 **字节**。"""
    path = tmp_path / "design.pdb"
    io.write_pdb(backbone, path)
    text = path.read_text(encoding="ascii")
    lines = text.splitlines()

    assert lines
    assert {len(line) for line in lines} == {_PDB_LINE_WIDTH}
    # 字节数也要对：一个多字节字符或一个 \r 都会让按字节切列的老解析器整行错位。
    # newline="\n" 的写法让每行正好 81 字节（80 + 换行）。
    # Bytes matter too: a multi-byte character or a stray \r derails byte-oriented parsers.
    # Writing with newline="\n" makes every line exactly 81 bytes (80 + the newline).
    assert len(path.read_bytes()) == (_PDB_LINE_WIDTH + 1) * len(lines)


def test_pdb_round_trips_coordinates_in_angstrom(backbone: np.ndarray, tmp_path: Path) -> None:
    """★ 单位 ★ 解析回来的坐标等于输入 nm × 10，误差只来自 8.3f 的舍入。"""
    path = tmp_path / "design.pdb"
    io.write_pdb(backbone, path)

    parsed = _parse_pdb_xyz(path.read_text(encoding="ascii"))

    assert parsed.shape == backbone.shape
    assert np.abs(parsed - backbone * io.NM_TO_ANGSTROM).max() <= _COORD_TOL_A
    # 反向声明一次："如果有人把换算去掉"这条测试必须红。
    # Stated in reverse: this test must go red the day somebody drops the conversion.
    assert not np.allclose(parsed, backbone)


def test_pdb_record_structure_and_serials(backbone: np.ndarray, tmp_path: Path) -> None:
    """记录顺序 HEADER/TITLE → REMARK → ATOM → TER → END；serial 与 resSeq 从 1 连续。"""
    path = tmp_path / "design.pdb"
    io.write_pdb(backbone, path)
    lines = path.read_text(encoding="ascii").splitlines()
    atoms = _atom_lines(path.read_text(encoding="ascii"))

    assert lines[0].startswith("HEADER")
    assert lines[1].startswith("TITLE")
    assert len(atoms) == backbone.shape[0]
    assert [int(line[6:11]) for line in atoms] == list(range(1, 13))
    assert [int(line[22:26]) for line in atoms] == list(range(1, 13))
    assert lines[-2].startswith("TER")
    assert int(lines[-2][6:11]) == 13  # TER 的 serial 接在最后一个原子之后 / follows the last atom
    assert lines[-1].strip() == "END"


def test_pdb_atom_columns_are_ca_only(backbone: np.ndarray, tmp_path: Path) -> None:
    """原子名恒为 CA、元素列为 C、占据度 1.00、默认 B 因子 0.00、默认残基名 GLY。"""
    path = tmp_path / "design.pdb"
    io.write_pdb(backbone, path)
    first = _atom_lines(path.read_text(encoding="ascii"))[0]

    assert first[12:16].strip() == "CA"
    assert first[17:20] == "GLY"
    assert first[21] == "A"
    assert float(first[54:60]) == pytest.approx(1.0)
    assert float(first[60:66]) == pytest.approx(0.0)
    assert first[76:78].strip() == "C"


def test_pdb_states_that_backbone_atoms_are_absent(backbone: np.ndarray, tmp_path: Path) -> None:
    """⚠️ N/C/O 缺失必须写在 REMARK 里，且不能被 68 列的正文宽度截断。"""
    # "NOT FABRICATED" 被腰斩成 "NOT FABRICAT" 比没有警告还糟 —— 所以整词必须在。
    # A warning truncated to "NOT FABRICAT" is worse than no warning, so the whole word
    # has to survive.
    path = tmp_path / "design.pdb"
    io.write_pdb(backbone, path)
    remarks = " ".join(
        line for line in path.read_text(encoding="ascii").splitlines() if line.startswith("REMARK")
    )

    assert "CA-ONLY" in remarks
    assert "NOT FABRICATED" in remarks
    assert "NANOMETRES TO ANGSTROM" in remarks
    assert "NOT THE OFFICIAL 435M WEIGHTS" in remarks


def test_pdb_honours_chain_sequence_and_bfactors(backbone: np.ndarray, tmp_path: Path) -> None:
    """chain / sequence / bfactors 三个可选参数都真的落到对应的列上。"""
    path = tmp_path / "design.pdb"
    bfactors = np.linspace(0.0, 99.0, backbone.shape[0])
    io.write_pdb(backbone, path, chain="B", sequence="A" * 12, bfactors=bfactors)
    atoms = _atom_lines(path.read_text(encoding="ascii"))

    assert all(line[17:20] == "ALA" for line in atoms)
    assert all(line[21] == "B" for line in atoms)
    assert [float(line[60:66]) for line in atoms] == pytest.approx(bfactors, abs=5e-3)


def test_pdb_creates_parent_directories(backbone: np.ndarray, tmp_path: Path) -> None:
    """父目录不存在时自动创建 —— run_demo 那条一键路径不必先 mkdir。"""
    path = tmp_path / "outputs" / "designs" / "design.pdb"
    io.write_pdb(backbone, path)

    assert path.is_file()


@pytest.mark.parametrize(
    ("coords_factory", "kwargs"),
    [
        (lambda: np.zeros((0, 3)), {}),  # 空结构 / empty
        (lambda: np.zeros((4, 2)), {}),  # 形状不是 (N,3) / wrong shape
        (lambda: np.full((4, 3), np.nan), {}),  # 发散的采样 / a diverged sample
        (lambda: geo.ideal_helix(12) * 1000.0, {}),  # 撑破 8.3f 列 / overflows the column
        (lambda: geo.ideal_helix(12), {"sequence": "GGG"}),  # 序列长度不符 / length mismatch
        (lambda: geo.ideal_helix(12), {"sequence": "Z" * 12}),  # 表外字母 / unknown code
        (lambda: geo.ideal_helix(12), {"bfactors": [1.0] * 5}),  # B 因子长度不符 / length
        (lambda: geo.ideal_helix(12), {"bfactors": [1e6] * 12}),  # 撑破 6.2f 列 / overflows
        (lambda: geo.ideal_helix(12), {"chain": "AB"}),  # chainID 只有 1 列 / 1 column
    ],
)
def test_pdb_refuses_input_it_cannot_represent(
    coords_factory, kwargs: dict, tmp_path: Path
) -> None:
    """★ 越界不会报错，只会把定宽列撑开并让后面每一列右移 ★ 所以这里主动拦截。"""
    # 解析器读出来的是垃圾却一声不吭；NaN 格式化出来的 "     nan" 甚至正好 8 列，
    # 文件看起来完全合格。宁可现在抛，也不要产出一个"看着对"的坏文件。
    # Parsers read garbage in silence, and "     nan" is itself exactly 8 columns wide, so
    # the file even looks valid. Raise now rather than ship a plausible-looking wrong file.
    with pytest.raises(ValueError):
        io.write_pdb(coords_factory(), tmp_path / "bad.pdb", **kwargs)


# =============================================================================
# mmCIF
# =============================================================================


def test_cif_atom_site_loop_is_well_formed(backbone: np.ndarray, tmp_path: Path) -> None:
    """★ 契约 §5 的一条 ★ ``loop_`` 后是标签表，每一行的值个数与标签个数严格相等。"""
    path = tmp_path / "design.cif"
    io.write_cif(backbone, path)
    lines = path.read_text(encoding="ascii").splitlines()
    tags = [line for line in lines if line.startswith("_atom_site.")]
    rows = [line for line in lines if line.startswith("ATOM")]

    assert lines[0].startswith("data_")
    assert "loop_" in lines
    assert lines.index("loop_") < lines.index(tags[0])
    assert len(tags) >= 1
    assert len(rows) == backbone.shape[0]
    # 值个数对不上标签个数，整个 category 会在解析时错位 —— 逐行判，不是判第一行。
    # A row whose value count misses the tag count derails the whole category at parse
    # time, so every row is checked, not just the first.
    assert {len(row.split()) for row in rows} == {len(tags)}
    assert tags[0] == "_atom_site.group_PDB"


def test_cif_round_trips_coordinates_in_angstrom(backbone: np.ndarray, tmp_path: Path) -> None:
    """Cartn_x/y/z 同样是 Å，与 PDB 走的是同一个换算常数。"""
    path = tmp_path / "design.cif"
    io.write_cif(backbone, path)
    lines = path.read_text(encoding="ascii").splitlines()
    tags = [line.removeprefix("_atom_site.") for line in lines if line.startswith("_atom_site.")]
    rows = [line.split() for line in lines if line.startswith("ATOM")]
    xi, yi, zi = tags.index("Cartn_x"), tags.index("Cartn_y"), tags.index("Cartn_z")

    parsed = np.array([[float(r[xi]), float(r[yi]), float(r[zi])] for r in rows])
    assert np.abs(parsed - backbone * io.NM_TO_ANGSTROM).max() <= _COORD_TOL_A


def test_cif_states_that_backbone_atoms_are_absent(backbone: np.ndarray, tmp_path: Path) -> None:
    """同一条 CA-only 声明也要出现在 CIF 的注释块里，不能只写在 PDB 里。"""
    path = tmp_path / "design.cif"
    io.write_cif(backbone, path)
    text = path.read_text(encoding="ascii")

    assert "CA-only model" in text
    assert "NOT been fabricated" in text
    assert "NOT the official RFD4-Proteina 435M weights" in text


def test_cif_accepts_a_four_character_chain(backbone: np.ndarray, tmp_path: Path) -> None:
    """mmCIF 没有 PDB 的单字符 chainID 上限 —— 这正是长链/多链体系要走 CIF 的原因。"""
    path = tmp_path / "design.cif"
    io.write_cif(backbone, path, chain="ABCD")

    assert " ABCD " in path.read_text(encoding="ascii")
    with pytest.raises(ValueError):
        io.write_cif(backbone, path, chain="ABCDE")


def test_cif_sanitises_the_entry_name(backbone: np.ndarray, tmp_path: Path) -> None:
    """带空格的名字会在 ``data_`` 行上截断块名，所以非 token 字符一律换成 '_'。"""
    path = tmp_path / "design.cif"
    io.write_cif(backbone, path, name="demo one")

    assert path.read_text(encoding="ascii").splitlines()[0] == "data_demo_one"


@pytest.mark.parametrize(
    "coords_factory",
    [lambda: np.zeros((0, 3)), lambda: np.zeros((4, 2)), lambda: np.full((4, 3), np.inf)],
)
def test_cif_refuses_input_it_cannot_represent(coords_factory, tmp_path: Path) -> None:
    """空结构 / 形状不对 / 非有限值：与 PDB 同样的拦截，CIF 不是宽松出口。"""
    with pytest.raises(ValueError):
        io.write_cif(coords_factory(), tmp_path / "bad.cif")


# =============================================================================
# 轨迹 JSON / the trajectory JSON
# =============================================================================


def _trajectory(n_frames: int = 3, n_res: int = 12) -> Trajectory:
    """造一条真的 ``Trajectory``（而不是鸭子类型替身）用于往返测试。"""
    # 用真对象而不是桩：JSON 的 schema 是喂给 §7 可视化的，它消费的正是这个 dataclass。
    # The real object rather than a stand-in: the JSON schema feeds the §7 viz, and what the
    # viz consumes is exactly this dataclass.
    frames = np.stack([geo.ideal_helix(n_res) + 0.1 * i for i in range(n_frames)])
    return Trajectory(
        times=[i / (n_frames - 1) for i in range(n_frames)],
        coords=frames,
        velocity_norm=[1.0 / (i + 1) for i in range(n_frames)],
        rg_nm=[float(geo.radius_of_gyration(f)) for f in frames],
        clashes=[0] * n_frames,
        final=frames[-1],
        secondary_structure=geo.assign_secondary_structure(frames[-1]),
        n_tokens=n_res,
        seed=42,
    )


def test_trajectory_json_round_trips(tmp_path: Path) -> None:
    """★ 契约 §5 的一条 ★ 写出的 JSON 读回来，每一条曲线和每一帧坐标都逐位还原。"""
    traj = _trajectory()
    path = tmp_path / "traj.json"
    io.trajectory_to_json(traj, path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["n_frames"] == traj.frames()
    assert payload["n_tokens"] == traj.n_tokens
    assert payload["seed"] == traj.seed
    assert payload["times"] == pytest.approx(traj.times)
    assert payload["velocity_norm"] == pytest.approx(traj.velocity_norm)
    assert payload["rg_nm"] == pytest.approx(traj.rg_nm)
    assert payload["clashes"] == traj.clashes
    assert payload["secondary_structure"] == list(traj.secondary_structure)
    assert np.array(payload["coords"]) == pytest.approx(traj.coords)
    assert np.array(payload["final"]) == pytest.approx(traj.final)


def test_trajectory_json_keeps_nanometres_and_says_so(tmp_path: Path) -> None:
    """★ JSON 里的坐标留在 nm ★ 只有 PDB/CIF 才换算；单位写进文件，下游不必凭记忆猜。"""
    traj = _trajectory()
    path = tmp_path / "traj.json"
    io.trajectory_to_json(traj, path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["units"]["coords"] == "nm"
    assert payload["units"]["rg"] == "nm"
    assert "0 = noise, 1 = design" in payload["units"]["times"]
    # 真的是 nm 而不是只在字符串里声称：数值必须等于轨迹本身，不是它的 10 倍。
    # Actually nm, not merely claimed to be: the values equal the trajectory, not 10x it.
    assert np.array(payload["coords"]) == pytest.approx(traj.coords)


def test_trajectory_json_schema_is_versioned(tmp_path: Path) -> None:
    """schema 串是 viz 的契约锚点：键名一改就要升版本号。"""
    path = tmp_path / "traj.json"
    io.trajectory_to_json(_trajectory(), path)

    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == "rfd4lab.trajectory/1"


def test_trajectory_json_extra_cannot_clobber_the_real_data(tmp_path: Path) -> None:
    """extra 住在自己的键下，不往顶层合并 —— 否则一个 "coords" 键就能无声覆盖轨迹。"""
    traj = _trajectory()
    path = tmp_path / "traj.json"
    io.trajectory_to_json(traj, path, extra={"coords": "hijacked", "note": "run 7"})
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["extra"] == {"coords": "hijacked", "note": "run 7"}
    assert np.array(payload["coords"]) == pytest.approx(traj.coords)


def test_trajectory_json_is_parseable_by_a_browser(tmp_path: Path) -> None:
    """不能出现裸 NaN / Infinity：那不是合法 JSON，而这个文件正是在浏览器里被解析的。"""
    path = tmp_path / "traj.json"
    io.trajectory_to_json(_trajectory(), path)
    text = path.read_text(encoding="utf-8")

    assert "NaN" not in text
    assert "Infinity" not in text
    # ensure_ascii=True ⇒ 文件里没有非 ASCII 字节，嵌进单文件 HTML 时不挑编码。
    # ensure_ascii=True means no non-ASCII bytes, so embedding it in the single-file HTML
    # never depends on the page's encoding.
    assert text.encode("utf-8").decode("ascii")


def test_trajectory_json_refuses_a_diverged_run(tmp_path: Path) -> None:
    """非有限坐标当场抛错 —— 让可视化打不开的文件，不如根本不写出来。"""
    # 用 SimpleNamespace 而不是真 ``Trajectory``：后者在 __post_init__ 里就把这份记录
    # 拦下来了，而这里要验的是**写出层自己**也拦得住（它按鸭子类型收任意对象）。
    # A SimpleNamespace rather than a real ``Trajectory``: the dataclass would reject this
    # record in __post_init__, and what is under test here is that the WRITER refuses it
    # too, since it accepts any structurally-typed object.
    diverged = SimpleNamespace(
        coords=np.full((2, 4, 3), np.nan),
        final=np.zeros((4, 3)),
        times=[0.0, 1.0],
        velocity_norm=[0.0, 0.0],
        rg_nm=[0.0, 0.0],
        clashes=[0, 0],
        secondary_structure=["L"] * 4,
        n_tokens=4,
        seed=0,
    )

    with pytest.raises(ValueError):
        io.trajectory_to_json(diverged, tmp_path / "bad.json")


def test_trajectory_json_creates_parent_directories(tmp_path: Path) -> None:
    """父目录自动创建，和两个结构写出函数一致。"""
    path = tmp_path / "outputs" / "run" / "traj.json"
    io.trajectory_to_json(_trajectory(), path)

    assert path.is_file()
