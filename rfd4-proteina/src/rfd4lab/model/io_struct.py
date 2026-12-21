"""
rfd4lab.model.io_struct —— 结构文件写出 / structure-file writers
================================================================================

把采样出来的 CA 轨迹写成 **PDB / mmCIF / 轨迹 JSON**。只依赖 numpy + 标准库：
不 import torch，也**不在模块层 import** ``rfd4lab.model.sampler``——轨迹对象按
鸭子类型接收（见 ``trajectory_to_json``），这样 IO 层不被模型层拖进依赖环。

Writes sampled CA traces out as **PDB / mmCIF / trajectory JSON**. numpy + stdlib
only: no torch, and no module-level import of ``rfd4lab.model.sampler`` — the
trajectory object is taken structurally (see ``trajectory_to_json``), so the IO
layer never pulls the model layer into an import cycle.

单位 / Units —— nm 进，Å 出
----------------------------
模型内部一律 **纳米 (nm)**：这是上游 ``bb_ca`` 模态的单位（atom37 的第 1 号位，
单位 nm；见附件 ``rfd4_diffusers_demo.py`` 第 54 行，以及第 643 行输出字段
``.coords_nm (atom37, nm)``）。而 PDB / mmCIF 的坐标列一律是 **埃 (Å)**。
所以**本模块每一个写出函数都做 nm → Å 换算（×10）**，并且这是全流程唯一的换算点。
单位错 10 倍的结构看起来仍然"像个蛋白"，只是大 10 倍——这是本领域最经典的静默 bug。

The model works in **nanometres**: the unit of the upstream ``bb_ca`` modality
(atom37 index 1, nm — attachment ``rfd4_diffusers_demo.py`` line 54, and the
output field ``.coords_nm (atom37, nm)`` at line 643). PDB and mmCIF coordinate
columns are **ångström**. Every writer here therefore converts nm → Å (×10), and
this module is the *only* place that conversion happens. A 10× unit error still
looks like a protein, just a huge one — the classic silent bug in this field.

⚠️ CA-only —— 本模型只产生 CA，不伪造主链 / no fabricated backbone
-------------------------------------------------------------------
写出的文件**每个残基只有一个 CA 原子**。我们**不伪造** N / C / O：
编出来的主链会让 DSSP、二面角统计、refinement 这些工具给出看起来合理、实则
纯属虚构的结果——没有数字比"貌似可信的假数字"更糟。因此：

  * 二级结构请用 ``geometry.assign_secondary_structure``（纯 CA 几何），不是 DSSP；
  * 需要全主链的下游工具（Rosetta relax、MD、Ramachandran）必须先跑一个
    CA → 全主链重建工具，本模块不替你做这件事。

Every residue carries a **single CA atom**. N/C/O are **not fabricated**:
invented backbone atoms make DSSP, torsion statistics and refinement emit
plausible-looking fiction, which is worse than no number at all. Use
``geometry.assign_secondary_structure`` (CA-only geometry) rather than DSSP, and
run a CA → full-backbone rebuild before any tool that needs N/C/O. This module
does not do that rebuild for you.

复现范围 / Scope
-----------------
本仓库复现的是 RFD4-Proteina **已公开记录的架构与训练目标**，**不加载官方
435 M 权重**，参数量也不与上游逐位相同——只有合同 §1.1 的两条恒等式是精确的。
This repo reproduces the *documented architecture and training objective* of
RFD4-Proteina. It does **not** load the official 435 M weights and its parameter
count is **not** bit-identical to upstream; only the two identities in §1.1 are
exact.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "NM_TO_ANGSTROM",
    "default_sequence",
    "trajectory_to_json",
    "write_cif",
    "write_pdb",
]

# 模型内部 nm，结构文件 Å。整个仓库只有这一个换算常数，别在别处再写 10.0。
# Model space is nm, structure files are Å. This is the repo's only conversion
# constant — do not open-code 10.0 anywhere else.
NM_TO_ANGSTROM: float = 10.0

# PDB 定宽字段的真实容量。越界不会报错，只会把 8.3f/6.2f 字段撑破，
# 把后面每一列整体右移——解析器读出来的是垃圾却一声不吭。所以我们主动拦截。
# Real capacity of the fixed-width PDB fields. Overflowing them raises nothing:
# it widens the 8.3f / 6.2f column and shifts every later column, so parsers read
# garbage in silence. We refuse up front instead.
_PDB_COORD_MIN_A: float = -999.999
_PDB_COORD_MAX_A: float = 9999.999
_PDB_BFACTOR_MIN: float = -99.99
_PDB_BFACTOR_MAX: float = 999.99
_PDB_MAX_RESIDUES: int = 9999  # resSeq 是 4 位 / resSeq is 4 columns wide

_PDB_LINE_WIDTH: int = 80
_CA_ATOM_NAME: str = " CA"  # 元素符号右对齐在 13-14 列 / element right-aligned in cols 13-14
_CA_ELEMENT: str = "C"
_OCCUPANCY: float = 1.00
_DEFAULT_BFACTOR: float = 0.00

# REMARK 999 是 PDB 格式里"其他未归类说明"的惯用槽位；没有任何下游逻辑依赖这个
# 编号，选它只是为了不冒充某个有既定语义的 REMARK 类别。
# REMARK 999 is the conventional free-form "other remarks" slot. Nothing
# downstream keys off the number; it is chosen so we do not impersonate a REMARK
# category that already has defined semantics.
_REMARK_NUM: int = 999

# REMARK 的正文字段只有第 12-79 列，共 68 格。写超了只能截断，而截断会把
# "NOT FABRICATED" 砍成 "NOT FABRICAT"——一条警告被腰斩之后比没有还糟。
# 所以正文定在这里、长度在写出时校验，而不是在循环里偷偷 [:68]。
# A REMARK's text field is columns 12-79 — 68 characters. Overflowing can only
# truncate, and a truncated warning ("NOT FABRICAT") is worse than no warning at
# all. The texts live here and their width is checked at write time, instead of a
# silent [:68] inside the loop.
_REMARK_TEXT_WIDTH: int = 68
_PDB_REMARKS: tuple[str, ...] = (
    "CA-ONLY MODEL: ONE CA ATOM PER RESIDUE.",
    "N, C AND O BACKBONE ATOMS ARE ABSENT, NOT FABRICATED.",
    "DSSP DOES NOT APPLY; USE CA-ONLY GEOMETRY FOR SECONDARY STRUCTURE.",
    "COORDINATES CONVERTED FROM NANOMETRES TO ANGSTROM (X10).",
    "SCALED-DOWN REPRODUCTION - NOT THE OFFICIAL 435M WEIGHTS.",
)

# 单字母 → 三字母。'X' → UNK 是显式的；表外字符直接报错，不静默替换，
# 否则一个打错的序列会变成一堆 UNK 而没人发现。
# One-letter → three-letter. 'X' → UNK is explicit; anything off-table raises
# rather than being silently coerced, so a typo'd sequence cannot turn into a
# wall of UNK unnoticed.
_ONE_TO_THREE: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
}

# mmCIF atom_site 的标签顺序。loop_ 里每一行的值个数必须与标签个数严格相等，
# 所以标签表和建行代码必须共用同一个元组——拆成两处写就是迟早错位。
# Tag order for the mmCIF atom_site loop. Every row must carry exactly as many
# values as there are tags, so the tag list and the row builder share this one
# tuple; keeping two copies is how loops drift out of alignment.
_ATOM_SITE_TAGS: tuple[str, ...] = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "pdbx_formal_charge",
    "auth_seq_id",
    "auth_asym_id",
    "pdbx_PDB_model_num",
)

# ⚠️ 重构 / RECONSTRUCTION: 轨迹 JSON 的 schema 是本仓库自定的，合同只钉死了
# ``trajectory_to_json`` 的签名，没有规定键名。viz 层（合同 §7）直接消费这个
# schema，所以键名改动等于破坏 viz —— 改了就升版本号。
# The trajectory JSON schema is this repo's own: the contract pins the signature
# of ``trajectory_to_json`` but not the key names. The viz layer (contract §7)
# consumes this schema directly, so renaming a key breaks the viz — bump the
# version string if you ever do.
_TRAJECTORY_SCHEMA: str = "rfd4lab.trajectory/1"


# --------------------------------------------------------------------------- #
# 内部helpers / internal helpers
# --------------------------------------------------------------------------- #
def _ascii(text: str) -> str:
    """Drop non-ASCII characters so an 80-column record is also 80 *bytes*."""
    # PDB 是按字节定宽的。一个多字节 UTF-8 字符会让这一行的字节数超过 80，
    # 按字节切列的老解析器（Fortran、C）会整行错位。注释里可以写中文，文件里不行。
    # PDB is byte-oriented fixed-width. One multi-byte UTF-8 char makes the line
    # longer than 80 bytes and column-slicing parsers (Fortran, C) misread it.
    # Chinese belongs in the comments, never in the emitted record.
    return text.encode("ascii", errors="ignore").decode("ascii")


def _fmt80(line: str) -> str:
    """Return `line` as exactly 80 ASCII columns (truncating or right-padding)."""
    return _ascii(line)[:_PDB_LINE_WIDTH].ljust(_PDB_LINE_WIDTH)


def _validate_coords(coords: Any, *, what: str) -> np.ndarray:
    """Return `coords` as a finite (N,3) float64 array; raises ValueError otherwise."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{what}: expected shape (N, 3), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{what}: empty structure (N == 0)")
    if not np.isfinite(arr).all():
        # 采样发散时坐标会变成 NaN/Inf。写进 PDB 会得到 "     nan"，宽度正好 8，
        # 列不会错位，于是文件看起来完全正常——必须在这里炸，不能留到可视化。
        # A diverged sample yields NaN/Inf. "     nan" is exactly 8 wide, so the
        # columns still line up and the file looks fine. Fail here, not in the viz.
        bad = int(np.argwhere(~np.isfinite(arr).all(axis=1))[0][0])
        raise ValueError(f"{what}: non-finite coordinate at residue index {bad}")
    return arr


def _resnames(n: int, sequence: str | None) -> list[str]:
    """Map a one-letter `sequence` (or the poly-GLY default) to `n` three-letter names."""
    seq = default_sequence(n) if sequence is None else _ascii(sequence).strip().upper()
    if len(seq) != n:
        raise ValueError(f"sequence length {len(seq)} does not match {n} residues")
    out: list[str] = []
    for i, letter in enumerate(seq):
        three = _ONE_TO_THREE.get(letter)
        if three is None:
            raise ValueError(f"sequence[{i}] = {letter!r} is not a known one-letter code")
        out.append(three)
    return out


def _bfactor_column(n: int, bfactors: Sequence[float] | np.ndarray | None) -> np.ndarray:
    """Return `n` finite B-factors inside the 6.2f field range; raises ValueError otherwise."""
    if bfactors is None:
        return np.full(n, _DEFAULT_BFACTOR, dtype=np.float64)
    arr = np.asarray(bfactors, dtype=np.float64).reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(f"bfactors length {arr.shape[0]} does not match {n} residues")
    if not np.isfinite(arr).all():
        raise ValueError("bfactors: non-finite value")
    if arr.min() < _PDB_BFACTOR_MIN or arr.max() > _PDB_BFACTOR_MAX:
        # 不 clamp。静默夹断会让 pLDDT 之类的置信度列读起来仍然"合理"，
        # 但已经不是你算出来的那个数了。调用方自己决定怎么缩放。
        # No clamping. A silently clipped confidence column still reads as
        # plausible while no longer being the number you computed. The caller
        # decides how to rescale.
        raise ValueError(
            f"bfactors out of PDB 6.2f range [{_PDB_BFACTOR_MIN}, {_PDB_BFACTOR_MAX}]: "
            f"min={arr.min():.3f} max={arr.max():.3f}"
        )
    return arr


def _check_chain(chain: str, *, max_len: int) -> str:
    """Return `chain` as a printable ASCII token of at most `max_len` chars."""
    token = _ascii(chain)
    if not token or len(token) > max_len or any(c.isspace() for c in token):
        raise ValueError(
            f"chain {chain!r}: expected 1..{max_len} printable ASCII chars with no whitespace"
        )
    return token


def _cif_token(text: str, fallback: str) -> str:
    """Return `text` as a bare CIF token (non-token characters replaced by '_')."""
    cleaned = "".join(c if (c.isalnum() or c in "_-") else "_" for c in _ascii(text))
    return cleaned or fallback


def _cif_quote(text: str) -> str:
    """Return `text` as a single-quoted CIF value (embedded quotes stripped)."""
    # CIF 的单引号字符串里不能再出现 "'" 后跟空白的序列，否则值在那里就结束了，
    # 剩下的字符会被当成下一个数据项，整个 category 跟着错位。直接去掉引号最省事。
    # A "'" followed by whitespace terminates a single-quoted CIF value; the rest
    # of the text then parses as further data items and the category derails.
    # Stripping quotes is the cheapest way to make that impossible.
    return "'" + _ascii(text).replace("'", "").replace('"', "") + "'"


def _floats(values: Any) -> list[float]:
    """Return `values` as a flat list of Python floats."""
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def _mkparent(path: Path) -> Path:
    """Create `path`'s parent directory and return `path` as a Path."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


# --------------------------------------------------------------------------- #
# 公共 API / public API
# --------------------------------------------------------------------------- #
def default_sequence(n: int) -> str:
    """Return a poly-glycine placeholder of length `n`; a CA-only model designs no sequence."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    # 用 GLY 而不是 ALA：GLY 是唯一没有侧链的残基，所以写成 GLY 等于明确声明
    # "我们对侧链没有任何主张"。写 ALA 会让下游以为模型设计了一个 CB。
    # GLY, not ALA: glycine is the only residue with no side chain, so poly-GLY
    # states plainly that we claim nothing about side chains. Poly-ALA would
    # imply the model designed a CB that it never produced.
    return "G" * n


def write_pdb(
    coords_nm: np.ndarray,
    path: Path,
    *,
    chain: str = "A",
    sequence: str | None = None,
    bfactors: Sequence[float] | np.ndarray | None = None,
) -> None:
    """Write CA-only coords (N,3) nm to `path` as 80-column PDB in Å; creates parent dirs."""
    xyz = _validate_coords(coords_nm, what="coords_nm") * NM_TO_ANGSTROM
    n = int(xyz.shape[0])
    if n > _PDB_MAX_RESIDUES:
        raise ValueError(
            f"{n} residues exceeds the PDB 4-column resSeq limit ({_PDB_MAX_RESIDUES}); "
            "write mmCIF instead"
        )
    if xyz.min() < _PDB_COORD_MIN_A or xyz.max() > _PDB_COORD_MAX_A:
        raise ValueError(
            f"coordinates out of PDB 8.3f range [{_PDB_COORD_MIN_A}, {_PDB_COORD_MAX_A}] A: "
            f"min={xyz.min():.3f} max={xyz.max():.3f} (did you pass Angstrom instead of nm?)"
        )
    chain_id = _check_chain(chain, max_len=1)
    resnames = _resnames(n, sequence)
    bfac = _bfactor_column(n, bfactors)

    lines: list[str] = [
        _fmt80(f"HEADER    {'DE NOVO PROTEIN':<40s}"),
        _fmt80("TITLE     RFD4-PROTEINA REPRODUCTION - CA-ONLY DE NOVO BACKBONE"),
    ]
    for text in _PDB_REMARKS:
        if len(text) > _REMARK_TEXT_WIDTH:
            raise AssertionError(f"REMARK text exceeds {_REMARK_TEXT_WIDTH} columns: {text!r}")
        lines.append(_fmt80(f"REMARK {_REMARK_NUM:>3d} {text}"))

    # ATOM 记录的列定义（wwPDB v3.30）：1-6 记录名 / 7-11 serial / 13-16 原子名 /
    # 17 altLoc / 18-20 resName / 22 chainID / 23-26 resSeq / 27 iCode /
    # 31-38,39-46,47-54 x,y,z(8.3f) / 55-60 occupancy / 61-66 bFactor / 77-78 element。
    # 下面这个 f-string 逐段拼出来正好 80 列，改动任何一段都要重新数列。
    # ATOM column layout (wwPDB v3.30): 1-6 record / 7-11 serial / 13-16 name /
    # 17 altLoc / 18-20 resName / 22 chainID / 23-26 resSeq / 27 iCode /
    # 31-54 x,y,z as 8.3f / 55-60 occupancy / 61-66 bFactor / 77-78 element.
    # The f-string below sums to exactly 80 columns; recount if you touch a piece.
    for i in range(n):
        x, y, z = xyz[i]
        lines.append(
            f"ATOM  {i + 1:>5d} {_CA_ATOM_NAME:<4s} {resnames[i]:>3s}"
            f" {chain_id:1s}{i + 1:>4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{_OCCUPANCY:6.2f}{bfac[i]:6.2f}"
            f"{'':10s}{_CA_ELEMENT:>2s}{'':2s}"
        )

    # TER 的 serial 接在最后一个原子之后 / TER serial follows the last atom.
    lines.append(_fmt80(f"TER   {n + 1:>5d}      {resnames[-1]:>3s} {chain_id:1s}{n:>4d}"))
    lines.append(_fmt80("END"))

    # 不把 ATOM 行塞进 _fmt80：那会把一个算错的列宽**截断成** 80 列，于是错位的
    # 文件看起来依然"合格"。这里改成断言——以后谁动了上面的 f-string，错误会立刻
    # 炸在写盘之前，而不是变成 PyMOL 里一团读不出来的坐标。
    # ATOM lines deliberately do not go through _fmt80: padding would *truncate* a
    # miscounted record to 80 columns and the broken file would still look valid.
    # Assert instead, so editing the f-string above fails loudly before the write
    # rather than becoming unreadable coordinates in PyMOL.
    bad = [i for i, line in enumerate(lines) if len(line) != _PDB_LINE_WIDTH]
    if bad:
        raise AssertionError(f"PDB record {bad[0]} is {len(lines[bad[0]])} columns, expected 80")

    # newline="\n" 是硬性要求：Windows 下默认会把 \n 翻译成 \r\n，每行就变成 81
    # 字节，而按字节定宽读取的解析器会在 element 列后面多读到一个 \r。
    # newline="\n" is mandatory: on Windows the default translates \n to \r\n,
    # making every line 81 bytes, and byte-oriented parsers pick up a stray \r.
    _mkparent(path).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def write_cif(
    coords_nm: np.ndarray,
    path: Path,
    *,
    chain: str = "A",
    sequence: str | None = None,
    name: str = "design",
) -> None:
    """Write CA-only coords (N,3) nm to `path` as minimal mmCIF in Å; creates parent dirs."""
    xyz = _validate_coords(coords_nm, what="coords_nm") * NM_TO_ANGSTROM
    n = int(xyz.shape[0])
    # mmCIF 没有 PDB 那种 4 列 resSeq / 1 字符 chain 的硬上限，这正是链长超过
    # 9999 或者多链体系要用 CIF 的原因；上游数据管线也只接受 CIF。
    # mmCIF has none of PDB's 4-column resSeq / 1-char chain ceilings, which is
    # why long chains go here; the upstream data pipeline is CIF-only too.
    chain_id = _check_chain(chain, max_len=4)
    resnames = _resnames(n, sequence)
    entry = _cif_token(name, fallback="design")
    title = _cif_quote("CA-only de novo backbone (RFD4-Proteina reproduction)")
    descriptor = _cif_quote("CA trace; N/C/O deliberately absent, not fabricated")

    out: list[str] = [
        f"data_{entry}",
        "#",
        f"_entry.id   {entry}",
        "#",
        "# -------------------------------------------------------------------------",
        "# CA-only model: one CA atom per residue. N / C / O backbone atoms are",
        "# ABSENT and have NOT been fabricated -- inventing them would make DSSP and",
        "# torsion analyses return plausible-looking fiction.",
        "# Coordinates converted from nanometres (model units) to angstrom (x10).",
        "# Scaled-down reproduction; NOT the official RFD4-Proteina 435M weights.",
        "# -------------------------------------------------------------------------",
        "#",
        f"_struct.entry_id          {entry}",
        f"_struct.title             {title}",
        f"_struct.pdbx_descriptor   {descriptor}",
        "#",
        "loop_",
    ]
    out.extend(f"_atom_site.{tag}" for tag in _ATOM_SITE_TAGS)

    for i in range(n):
        x, y, z = xyz[i]
        # 值的个数必须等于 _ATOM_SITE_TAGS 的长度。对齐只是为了人看得舒服；
        # 没有任何值里带空格，所以按空白切分仍然是无歧义的。
        # The value count must equal len(_ATOM_SITE_TAGS). The padding is purely
        # for human readability; no value contains whitespace, so splitting on
        # whitespace stays unambiguous.
        out.append(
            f"ATOM {i + 1:>6d} {_CA_ELEMENT:<2s} CA   . {resnames[i]:<3s} "
            f"{chain_id:<4s} 1 {i + 1:>5d} ? "
            f"{x:9.3f} {y:9.3f} {z:9.3f} {_OCCUPANCY:5.2f} {_DEFAULT_BFACTOR:6.2f} ? "
            f"{i + 1:>5d} {chain_id:<4s} 1"
        )
    out.append("#")

    _mkparent(path).write_text("\n".join(out) + "\n", encoding="ascii", newline="\n")


def trajectory_to_json(traj: Any, path: Path, *, extra: dict | None = None) -> None:
    """Dump a Trajectory-shaped object (coords in nm) to JSON at `path`; creates parent dirs."""
    # 形参故意宽松成 Any：合同 §4.10 的 Trajectory 住在 sampler.py 里，而 IO 层
    # 不能 import 它（循环依赖，而且 sampler 拖 torch）。按属性鸭子类型接收即可。
    # The parameter is deliberately Any: contract §4.10's Trajectory lives in
    # sampler.py, which this layer must not import (cycle, and it drags torch in).
    # Taking the object structurally by attribute is enough.
    coords = np.asarray(traj.coords, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[2] != 3:
        raise ValueError(f"traj.coords: expected shape (S, N, 3), got {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("traj.coords: non-finite coordinate")
    final = _validate_coords(traj.final, what="traj.final")

    ss = traj.secondary_structure
    payload: dict[str, Any] = {
        "schema": _TRAJECTORY_SCHEMA,
        # 坐标留在 nm（模型单位），不在这里转 Å：JSON 是喂给 viz 和 geometry 的，
        # 两边都按 nm 工作；只有落到 PDB/mmCIF 文件时才换算。单位写进文件里，
        # 免得下游凭记忆猜。
        # Coordinates stay in nm (model units) — this JSON feeds the viz and
        # geometry, both of which work in nm; only the structure files convert.
        # The units ride along in the file so nobody downstream has to guess.
        "units": {
            "coords": "nm",
            "final": "nm",
            "rg": "nm",
            # 合同 §1.2：t=0 是纯噪声，t=1 是干净数据，采样沿 t: 0 -> 1 积分。
            # Contract §1.2: t=0 is pure noise, t=1 is clean data, sampling
            # integrates t: 0 -> 1.
            "times": "flow-matching t in [0,1]; 0 = noise, 1 = design",
        },
        "n_tokens": int(traj.n_tokens),
        "seed": int(traj.seed),
        # 帧数直接取 coords 的第 0 维：按合同它就是帧数，且不要求鸭子类型对象
        # 一定实现 frames() 方法。
        # Frame count comes straight from coords.shape[0]: by the contract that
        # IS the frame count, and it does not demand a frames() method on a
        # structurally-typed stand-in.
        "n_frames": int(coords.shape[0]),
        "times": _floats(traj.times),
        "velocity_norm": _floats(traj.velocity_norm),
        "rg_nm": _floats(traj.rg_nm),
        "clashes": [int(c) for c in np.asarray(traj.clashes).reshape(-1)],
        "secondary_structure": list(ss) if isinstance(ss, str) else [str(s) for s in ss],
        "coords": coords.tolist(),
        "final": final.tolist(),
        # extra 放在自己的键下面，不往顶层合并：否则调用方一个 "coords" 键就能
        # 无声覆盖掉真实轨迹数据。
        # extra lives under its own key rather than being merged at top level:
        # otherwise a caller's "coords" key would silently overwrite the real
        # trajectory data.
        "extra": dict(extra) if extra else {},
    }

    try:
        # allow_nan=False 是关键：Python 默认会写出裸 NaN / Infinity，那不是合法
        # JSON，浏览器里的 JSON.parse 会直接抛错——而 viz(§7) 正是在浏览器里解析
        # 这个文件。宁可现在就炸，也不要产出一个 viz 打不开的文件。
        # allow_nan=False matters: Python otherwise emits bare NaN / Infinity,
        # which is not valid JSON and makes the browser's JSON.parse throw — and
        # the viz (§7) parses this file in a browser. Fail now rather than ship a
        # file the viz cannot load.
        #
        # 紧凑分隔符：轨迹 JSON 会被整个嵌进 viz 的单文件 index.html，
        # indent 会让 (S,N,3) 的浮点数组膨胀好几倍。
        # Compact separators: this JSON is embedded whole into the viz's
        # single-file index.html, and indenting an (S,N,3) float array inflates
        # it several-fold.
        text = json.dumps(payload, allow_nan=False, separators=(",", ":"), ensure_ascii=True)
    except ValueError as exc:  # pragma: no cover - guarded by the finite checks above
        raise ValueError(f"trajectory contains a value JSON cannot represent: {exc}") from exc

    _mkparent(path).write_text(text + "\n", encoding="utf-8", newline="\n")
