#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
collect_results.py -- 把三个 demo 的结果文件合并成页面读的一个 JSON
                      Merge the result files of the three demos into the one JSON the page reads
===================================================================================================

[中文]
读取项目的结果目录（默认是仪表盘目录的 ../../results）和随项目分发的结构文件（../../data），写出
src/data/results.json：
    {"generated", "source": "measured", "results_dir", "simulated", "environment",
     "md_validation": demo1（外加两条时间序列）,
     "frames": demo1_frames.json（现场演示用的帧；本脚本加上每条路径的 "rmsd_ca_A" 和 "rmsf_ca_A"）,
     "md": demo2,
     "fep_legs": {"complex": demo3_fep_complex.json, "solvent": demo3_fep_solvent.json}（每一支一个块；
                 一支都没有时是 null）,
     "fep_binding": demo3_fep_binding.json（结合自由能的汇总）,
     "fep": demo3_fep_on_off.json（旧版 demo3 只有一支时写的文件；见下面"旧文件"）,
     "structures": {"targets": {demo2 的体系名: 蛋白重原子的 PDB 文本 ...}, "tyk2_site": TYK2 结合口袋
                   和杂化配体的 PDB 文本 ...}（3D 视图画的东西；见下面"结构"）,
     "notices": [{"id", "kind", "head", "text", "head_zh", "text_zh", "restates"?}, ...]（本脚本对
                 读到的文件要说的话：被忽略的旧文件、缺的一支、缺的汇总、没跑完的 demo2、模拟运行 ...；
                 页面照登。"restates" 写的是这条提示说的是数据对象里的哪个字段，页面自己已经宣布那个
                 字段时两者只显示一个）}
缺哪个文件，对应的块就是 null，页面上显示"没有数据"。测量出来的数字本脚本只搬运、不改动、不补。

旧文件：现在的 demo3 每一支写一个文件，不再写 demo3_fep_on_off.json。结果目录里还留着这个旧文件时，
只要有任何一支的新文件，或者旧文件比 demo2 的结果旧（按文件里记的日期，没有日期按修改时间），它就
不属于这一次运行：不读进页面，并在 "notices" 里说明。结合自由能的汇总比它引用的某一支旧时同样处理。

结构：3D 视图要的是 PDB 文本。"targets" 里是 demo2 测过的 JACS / FEP+ 基准蛋白（取自
data/jacs_set/<名字>/solvated.pdb.gz）的重原子：去掉水、离子、氢和 ACE / NME 封端，坐标以蛋白的
质心为原点；多条链在盒子里处于不同周期映像时搬回到一起。"tyk2_site" 是
data/tyk2_openfe_benchmarks/protein.pdb 的重原子加上由汇总文件里的两个配体和原子映射拼出的杂化配体
（L 链的 HETATM：LIG 是共有的骨架，LGA 只属于配体 A，LGB 只属于配体 B，带 CONECT）。没有汇总文件时
只放数据集里的配体 A。

它对读到的数据只做下面几处改动：
  1. 把非有限浮点数（NaN / Infinity）换成 null，因为浏览器里的 JSON 不接受它们；
  2. 把记录下来的命令行和路径里的家目录（/home/<用户>、/Users/<用户>、C:\\Users\\<用户>、
     /mnt/c/Users/<用户>、/root）换成 "~"，把在路径里见过的用户名和运行本脚本的账户名在别处出现的
     地方换成 "<user>"：看页面的人不一定是跑 demo 的人，里面不应该带着用户名。数字一个都不动。
  3. 帧数据保持 demo1 写出的 base64 原样（不展开成数字数组）；每条路径超过 --max-frames 帧时
     等间隔抽稀（首尾两帧总是保留），抽稀前的帧数记在 "n_frames_in_file" 里。坐标值不动。
  4. demo1 的文件没有记录恒温器的设定温度、demo2 的文件记录了、并且两个文件给 cupo_common.py 记下的
     指纹相同时（两个 demo 的温度都取自这个模块里的同一个常量），把 demo2 的 settings.temperature_k
     抄进 demo1 的 settings，并在 "temperature_k_source" 里写明出处。这是一个设定值，不是测量值；
     指纹不同或者缺少时不抄，页面就只比较 ON 和 OFF。
它自己算出来的只有几何量，而且都写明了算法：C-alpha 的 RMSD / RMSF（最小二乘叠合之后）和口袋残基
（任一重原子离配体任一重原子不超过 5 埃的残基）。
只用标准库，任何 python3 都能跑（不需要项目的 conda 环境，也不碰 GPU）。

[English]
Reads the project's results directory (default: ../../results relative to the dashboard) and the
structure files vendored with the project (../../data), and writes src/data/results.json:
    {"generated", "source": "measured", "results_dir", "simulated", "environment",
     "md_validation": demo1 (plus the two time series),
     "frames": demo1_frames.json (the frames of the live demo; this script adds "rmsd_ca_A" per
               arm and "rmsf_ca_A"),
     "md": demo2,
     "fep_legs": {"complex": demo3_fep_complex.json, "solvent": demo3_fep_solvent.json} (one
                 block per leg; null without any leg),
     "fep_binding": demo3_fep_binding.json (the binding summary),
     "fep": demo3_fep_on_off.json (what an older, one-leg demo3 wrote; see "the legacy file"),
     "structures": {"targets": {name of a demo2 system: PDB text of the protein's heavy atoms ...},
                   "tyk2_site": PDB text of the TYK2 binding site with the hybrid ligand ...}
                   (what the 3D views draw; see "structures"),
     "notices": [{"id", "kind", "head", "text", "head_zh", "text_zh", "restates"?}, ...] (what
                 this script has to say about the files it read: a stale file it ignored, a
                 missing leg, a missing summary, an interrupted demo2, a simulated run ...; the
                 page prints them. "restates" names the field of this object a notice puts into
                 words, for a page that announces that field itself)}
A missing file gives null for its block and the page shows an empty state. Measured numbers are
carried over: this script changes none of them and adds none.

The legacy file: the current demo3 writes one file per leg and no longer writes
demo3_fep_on_off.json. When that file is still in the results directory it does not belong to
the run on show as soon as a per-leg file exists, or when it is older than demo2's result (by
the date recorded in the files; by modification time where a file records none). It is then left
out of the page, and a notice says so. A binding summary that is older than a leg it refers to
is treated the same way.

Structures: a 3D view takes PDB text. "targets" holds the heavy atoms of every protein of the
JACS / FEP+ benchmark set that demo2 measured (from data/jacs_set/<name>/solvated.pdb.gz): no
water, ions, hydrogens or ACE / NME caps, centred on the protein's centroid; chains that sit in
different periodic images of the box are moved together. "tyk2_site" is the heavy atoms of
data/tyk2_openfe_benchmarks/protein.pdb followed by the hybrid ligand assembled from the two
ligands and the atom mapping of the binding summary (HETATM records of chain L: LIG is the common
core, LGA the atoms only ligand A has, LGB the atoms only ligand B has, with CONECT records).
Without a binding summary it carries ligand A of the dataset alone.

What it changes in the data it reads, and no more:
  1. non-finite floats (NaN / Infinity) become null, because JSON in a browser rejects them;
  2. the home directory in recorded command lines and paths (/home/<user>, /Users/<user>,
     C:\\Users\\<user>, /mnt/c/Users/<user>, /root) becomes "~", and a user name seen in such a
     path, or the name of the account that runs this script, becomes "<user>" wherever else it
     turns up: the page may be seen by people other than the one who ran the demos and must not
     carry a user name. No number is touched.
  3. the frames stay in the base64 form demo1 wrote (never expanded into number arrays); an arm
     with more than --max-frames frames is thinned at regular intervals (the first and the last
     frame are always kept) and the number of frames before thinning is recorded as
     "n_frames_in_file". No coordinate is changed.
  4. when demo1's file records no set point of its thermostat, demo2's file does, and both files
     fingerprint the same cupo_common.py (both demos take their temperature from one constant of
     that module), demo2's settings.temperature_k is copied into demo1's settings, with where it
     comes from in "temperature_k_source". It is a setting, not a measurement; with different or
     missing fingerprints nothing is copied and the page compares ON with OFF only.
What it computes itself is geometry only, with the method stated beside the result: the C-alpha
RMSD / RMSF of the trajectory (after a least-squares superposition) and the pocket residues (a
residue with a heavy atom within 5 angstrom of a heavy atom of the ligand).
Standard library only, so any python3 runs it (no conda env needed, the GPU is never touched).

运行 / run:
    python3 scripts/collect_results.py                 # ../../results -> src/data/results.json
    python3 scripts/collect_results.py /path/to/results --out /tmp/results.json
    python3 scripts/collect_results.py --max-frames 120      # 帧不抽稀 / keep every frame
    python3 scripts/collect_results.py --no-structures       # 不带 3D 结构 / without the 3D structures
退出码 / exit code: 0 写出了文件 / file written; 3 一个结果文件都没有，什么也没写 / no result file, nothing written
"""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import datetime
import getpass
import gzip
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

DASHBOARD = Path(__file__).resolve().parent.parent
PROJECT = DASHBOARD.parent.parent
DEFAULT_RESULTS = PROJECT / "results"
DEFAULT_DATA = PROJECT / "data"
DEFAULT_OUT = DASHBOARD / "src" / "data" / "results.json"

# 契约 B / C / D 规定的文件名 / file names fixed by parts B, C and D of the project contract
DEMO1_JSON = "demo1_simple_md.json"
DEMO1_CSV = {"off": "demo1_off.csv", "on": "demo1_on.csv"}
DEMO1_FRAMES = "demo1_frames.json"
DEMO2_JSON = "demo2_md_on_off.json"
# demo3：每一支一个结果文件（契约 v3），外加结合自由能的汇总；DEMO3_JSON 是旧版只有一支时的文件名。
# demo3: one result file per leg (contract v3) plus the binding summary; DEMO3_JSON is the name an
# older, one-leg demo3 wrote.
DEMO3_LEGS = {"complex": "demo3_fep_complex.json", "solvent": "demo3_fep_solvent.json"}
DEMO3_BINDING = "demo3_fep_binding.json"
DEMO3_JSON = "demo3_fep_on_off.json"
# 两个文件"属于同一次运行"时，记录的时间最多差这么多秒才算谁比谁旧（同一个进程写两个文件要一点时间）。
# How many seconds apart two recorded times may be before one file counts as older than the
# other (one process needs a moment to write two files).
SAME_RUN_SLACK_S = 120.0
# 记录的各次运行的开始时刻相差超过这么多秒，就说明这个数据集不是一口气测完的（页面会说出来）。
# When the recorded runs start further apart than this many seconds, the data set was not
# measured in one go, and the page says so.
MIXED_RUNS_SPAN_S = 3600.0
CSV_COLUMNS = ("time_ps", "temperature_k", "potential_kj_mol", "volume_nm3", "density_g_ml")
EXIT_NO_RESULTS = 3
# 两个 demo 的恒温器温度都取自这个模块里的同一个常量（TEMPERATURE_K）：指纹相同，设定值就相同。
# Both demos take the temperature of their thermostat from one constant of this module
# (TEMPERATURE_K): the same fingerprint means the same set point.
SHARED_MODULE = "cupo_common.py"
SET_POINT_SOURCE = f"demo2 settings; same {SHARED_MODULE}"
# 时间序列超过这个点数时等间隔抽稀（页面上一条线画不下更多的点），抽稀步长记在输出里。
# A series longer than this is thinned at a regular stride (a line on the page cannot show
# more points); the stride is recorded in the output.
MAX_SERIES_POINTS = 4000
# 每条路径最多带进页面的帧数。一个蛋白（TYK2 的 2352 个重原子）每帧 14 KB（base64 后 19 KB），两条路径
# 各 60 帧合计约 2.3 MB。页面在相邻两帧之间插值，所以抽稀只让运动略微粗一些。
# The most frames per arm that go into the page. One frame of a protein (the 2352 heavy atoms of
# TYK2) is 14 KB (19 KB as base64), so 60 frames of both arms come to about 2.3 MB. The page
# interpolates between neighbouring frames, so thinning only coarsens the motion.
MAX_FRAMES = 60
BYTES_PER_ATOM = 6  # 3 个 int16 / three int16

# ---- the structure files vendored under data/ (see data/README.md of the project) ---------------
JACS_FILE = "jacs_set/{name}/solvated.pdb.gz"
TYK2_PROTEIN = "tyk2_openfe_benchmarks/protein.pdb"
TYK2_LIGANDS = "tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf"
SITE_TARGET = "TYK2"  # whose protein TYK2_PROTEIN is; used when no result file names the target
# The module of the project that names demo3's default edge; read as text (never imported: it
# needs OpenMM) and only when no result file names the edge.
TARGETS_MODULE = "cupo_targets.py"
# A residue belongs to the pocket when one of its heavy atoms is within this distance (angstrom)
# of a heavy atom of the ligand: the usual radius of a binding-site selection.
POCKET_CUTOFF_A = 5.0
# Residue names of the hybrid ligand, fixed by src/mol/api.ts: the common core, the atoms only
# end state A has, the atoms only end state B has.
LIGAND_CORE, LIGAND_ONLY_A, LIGAND_ONLY_B = "LIG", "LGA", "LGB"
LIGAND_CHAIN = "L"

AMINO_ACIDS = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE".split()
)
# Force-field names of protonation and disulfide variants. Their heavy atoms are those of the
# parent residue, and a heavy-atom structure cannot show the difference, so they are written
# under the parent's name, which every PDB reader draws as part of the chain.
RESIDUE_ALIASES = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}
CHAIN_LETTERS = "ABCDEFGHIJKMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"  # no L: the ligand

Vec = tuple[float, float, float]

# ---- 家目录 -> "~" / home directory -> "~" -----------------------------------------------------
# 一段路径"从头开始"的标志：前面不是字母、数字、点、斜杠或连字符。这样 /opt/home/x 里的 /home/x
# 不会被当成家目录，而 --out=/home/x、"/home/x"、空格后的 /home/x 都会。
# What marks the start of a path: the character before it is not a letter, digit, dot, slash or
# hyphen. So the /home/x inside /opt/home/x is not taken for a home directory, while the one in
# --out=/home/x, in "/home/x" and after a space is.
_PATH_START = r"(?<![\w./\\-])"
# 用户名这一段：到下一个斜杠、空白或引号为止 / the user-name segment: up to the next slash, blank or quote
_SEGMENT = r"""([^/\\\s"']+)"""
# 三种写法，顺序有讲究：/mnt/c/Users/<用户> 要先于 /Users/<用户> 处理，否则只换掉后半截。
#   1. /mnt/c/Users/<用户>            从 WSL 里看到的 Windows 家目录
#   2. C:\Users\<用户>、C:/Users/<用户>  Windows 家目录
#   3. /home/<用户>、/Users/<用户>      Linux / WSL、macOS
# Three spellings. The order matters: /mnt/c/Users/<user> goes before /Users/<user>, or only its
# tail would be replaced.
#   1. /mnt/c/Users/<user>              the Windows home directory as seen from WSL
#   2. C:\Users\<user>, C:/Users/<user>  the Windows home directory
#   3. /home/<user>, /Users/<user>       Linux / WSL, macOS
_HOME_PATTERNS = (
    re.compile(_PATH_START + r"/mnt/[A-Za-z]/Users/" + _SEGMENT),
    re.compile(_PATH_START + r"[A-Za-z]:[\\/]+Users[\\/]+" + _SEGMENT),
    re.compile(_PATH_START + r"/(?:home|Users)/" + _SEGMENT),
)
_ROOT_HOME = re.compile(_PATH_START + r"""/root(?=[/\\\s"']|$)""")
# 通用账户名不是"某个人的名字"：路径里照样换成 "~"，但不会拿它去屏蔽路径之外的普通单词
# （否则 "square root" 里的 root 也会被改掉）。
# Generic account names are nobody's name: in a path they still become "~", but they are never
# used to mask ordinary words outside a path (the root in "square root" must survive).
_GENERIC_ACCOUNTS = frozenset(
    {
        "root",
        "user",
        "users",
        "ubuntu",
        "admin",
        "administrator",
        "public",
        "default",
        "shared",
        "runner",
    }
)
USER_MASK = "<user>"


def scrub_text(text: str, names: set[str] | None = None) -> str:
    """把一段文字里的家目录换成 "~"；遇到的用户名记进 names（给了的话）。
    Replace every home directory in a text by "~"; the user names met on the way are added to
    `names` when it is given.

    "/home/alice/logs" -> "~/logs"，"C:\\Users\\alice\\x" -> "~\\x"，"/root/x" -> "~/x"。
    不是从路径开头起的同名片段（"/opt/home/alice"）不动。只改这一处，文字的其余部分原样返回。
    A look-alike that does not start a path ("/opt/home/alice") is left alone. Nothing else in
    the text changes."""

    def replace(match: re.Match[str]) -> str:
        if names is not None:
            names.add(match.group(1))
        return "~"

    for pattern in _HOME_PATTERNS:
        text = pattern.sub(replace, text)
    return _ROOT_HOME.sub("~", text)


def _map_strings(obj: Any, change: Callable[[str], str]) -> Any:
    """对 obj 里每一个字符串值调用 change，键名和其他类型的值不动。
    Apply `change` to every string value inside obj; keys and values of other types are kept."""
    if isinstance(obj, str):
        return change(obj)
    if isinstance(obj, dict):
        return {key: _map_strings(value, change) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_map_strings(value, change) for value in obj]
    return obj


def _maskable(names: Iterable[str]) -> set[str]:
    """The names that may be masked as whole words: at least three characters, not a generic account."""
    return {
        name for name in names if name and len(name) >= 3 and name.lower() not in _GENERIC_ACCOUNTS
    }


def _word_pattern(names: set[str]) -> re.Pattern[str]:
    # 长的在前：一个名字是另一个的前缀时先换长的 / longest first, in case one name prefixes another
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return re.compile(r"(?<![A-Za-z0-9_])(?:%s)(?![A-Za-z0-9_])" % alternatives)


def local_user_names() -> set[str]:
    """The account names of whoever runs this script (login name, name of the home directory).

    A result file can mention the user without a home directory in front (a host name, a
    traceback, "conda env of ..."), so these names are masked as words as well. Any failure to
    read one of them gives one name less, never an error."""
    names: set[str] = set()
    for read in (
        getpass.getuser,
        lambda: Path.home().name,
        lambda: os.environ.get("USER", ""),
        lambda: os.environ.get("USERNAME", ""),
        lambda: os.environ.get("LOGNAME", ""),
    ):
        try:
            names.add(str(read()))
        except Exception:  # noqa: BLE001  (getpass raises several types; none of them matters)
            continue
    return _maskable(names)


def scrub(obj: Any, extra_names: Iterable[str] = ()) -> tuple[Any, set[str]]:
    """返回 (去掉用户名的 obj 副本, 屏蔽掉的用户名集合)。只动字符串值，数字、布尔值和键名不动。
    Return (a copy of obj without user names, the set of user names that were masked). Only
    string values change; numbers, booleans and keys are kept.

    两遍：第一遍把家目录换成 "~"，同时记下路径里出现过的用户名；第二遍把这些用户名（和 extra_names
    里给的名字）在路径之外作为完整单词再出现的地方换成 "<user>"（例如回溯信息里的
    "conda env of alice"）。通用账户名（root、ubuntu ...）和不足 3 个字符的名字不参加第二遍，免得
    误伤普通文字。
    Two passes. The first replaces home directories by "~" and remembers the user names seen in
    them. The second masks those names (and the ones given as `extra_names`) where they turn up
    again as whole words outside a path (for example "conda env of alice" in a traceback) by
    "<user>". Generic account names (root, ubuntu, ...) and names shorter than 3 characters stay
    out of the second pass, so that ordinary text is not damaged."""
    seen: set[str] = set()
    out = _map_strings(obj, lambda text: scrub_text(text, seen))
    names = _maskable(seen) | _maskable(extra_names)
    if names:
        word = _word_pattern(names)
        out = _map_strings(out, lambda text: word.sub(USER_MASK, text))
    return out, names


def remaining_user_names(obj: Any, names: Iterable[str]) -> list[str]:
    """Which of `names` still occur as whole words in a string value of obj (the final check)."""
    wanted = _maskable(names)
    if not wanted:
        return []
    word = _word_pattern(wanted)
    found: set[str] = set()

    def look(text: str) -> str:
        found.update(word.findall(text))
        return text

    _map_strings(obj, look)
    return sorted(found)


def sanitize(obj: Any) -> Any:
    """递归地把非有限浮点数换成 None，其余原样返回。 / Return obj with every non-finite float replaced by None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(key): sanitize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(value) for value in obj]
    return obj


def read_json(path: Path) -> dict[str, Any] | None:
    """读一个 JSON 结果文件；文件不存在或不是 JSON 对象时返回 None。 / Read one JSON result file; None when absent or not an object."""
    if not path.is_file():
        return None
    try:
        # 结果文件里可能有 NaN：json.loads 接受它，sanitize 再把它换掉
        # a result file may hold NaN: accepted here, removed by sanitize
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        print(f"collect_results: cannot read {path}: {err}", file=sys.stderr)
        return None
    if not isinstance(data, dict):
        print(f"collect_results: {path} is not a JSON object; ignored", file=sys.stderr)
        return None
    return sanitize(data)


def read_series(path: Path) -> dict[str, Any] | None:
    """读 demo1 的一条时间序列 CSV，返回按列存放的数组；没有文件或没有数据行时返回 None。
    Read one demo1 time-series CSV into column arrays; None when the file or its rows are missing."""
    if not path.is_file():
        return None
    columns: dict[str, list[float | None]] = {name: [] for name in CSV_COLUMNS}
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                for name in CSV_COLUMNS:
                    try:
                        value: float | None = float(row[name])
                    except (KeyError, TypeError, ValueError):
                        value = None  # 缺的格子就是缺，不补 / a missing cell stays missing
                    columns[name].append(value if value is None or math.isfinite(value) else None)
    except OSError as err:
        print(f"collect_results: cannot read {path}: {err}", file=sys.stderr)
        return None
    n_rows = len(columns["time_ps"])
    if n_rows == 0:
        return None
    stride = max(1, math.ceil(n_rows / MAX_SERIES_POINTS))
    out: dict[str, Any] = {name: values[::stride] for name, values in columns.items()}
    out.update(rows_in_file=n_rows, stride=stride, file=path.name)
    return out


# ---- demo1_frames.json：帧 / the frames ----------------------------------------------------------


def thin_indices(n_frames: int, max_frames: int) -> list[int]:
    """从 n_frames 帧里等间隔挑出至多 max_frames 帧的下标；首尾两帧总在其中。
    Indices of at most max_frames of n_frames frames, evenly spaced; the first and the last frame
    are always among them."""
    if n_frames <= max_frames or max_frames < 2:
        return list(range(n_frames))
    return sorted({round(i * (n_frames - 1) / (max_frames - 1)) for i in range(max_frames)})


def thin_arm(arm: Any, max_frames: int) -> dict[str, Any] | None:
    """检查一条路径的帧块（契约 C 的 FR）并按需抽稀；形状不对时返回 None。
    Check one arm's frame block (FR in part C) and thin it when needed; None when its shape is
    not the expected one.

    只按帧整块地取字节，不解码也不改动任何坐标。
    Whole frames are copied as bytes: no coordinate is decoded or changed."""
    if not isinstance(arm, dict) or not isinstance(arm.get("xyz"), str):
        return None
    try:
        raw = base64.b64decode(arm["xyz"], validate=True)
        n_atoms = int(arm["n_atoms"])
    except (KeyError, TypeError, ValueError, binascii.Error):
        return None
    times, boxes = arm.get("time_ps"), arm.get("box_nm")
    frame_bytes = n_atoms * BYTES_PER_ATOM
    if n_atoms <= 0 or not isinstance(times, list) or len(raw) % frame_bytes:
        return None
    n_frames = len(raw) // frame_bytes
    if n_frames == 0 or len(times) != n_frames:
        return None
    keep = thin_indices(n_frames, max_frames)
    out = dict(arm)
    out["n_frames_in_file"] = n_frames
    out["n_frames"] = len(keep)
    if len(keep) < n_frames:
        out["time_ps"] = [times[i] for i in keep]
        if isinstance(boxes, list) and len(boxes) == n_frames:
            out["box_nm"] = [boxes[i] for i in keep]
        picked = b"".join(raw[i * frame_bytes : (i + 1) * frame_bytes] for i in keep)
        out["xyz"] = base64.b64encode(picked).decode("ascii")
    return out


def read_frames(path: Path, max_frames: int = MAX_FRAMES) -> dict[str, Any] | None:
    """读 demo1_frames.json（契约 C），每条路径至多留 max_frames 帧；没有文件或一条可用的路径都没有时返回 None。
    Read demo1_frames.json (part C) keeping at most max_frames frames per arm; None when the
    file is missing or holds no usable arm."""
    data = read_json(path)
    if data is None:
        return None
    arms = data.get("arms")
    kept: dict[str, Any] = {}
    for name, arm in arms.items() if isinstance(arms, dict) else ():
        thinned = thin_arm(arm, max_frames)
        if thinned is None:
            print(
                f"collect_results: {path.name}: the frames of arm {name!r} do not have the "
                "expected shape; left out",
                file=sys.stderr,
            )
        else:
            kept[name] = thinned
    if not kept:
        return None
    return dict(data, arms=kept)


# ---- least-squares superposition, RMSD and RMSF of the trajectory ------------------------------


def centroid(points: Sequence[Vec]) -> Vec:
    """The mean position of a non-empty list of points."""
    n = float(len(points))
    return (
        sum(p[0] for p in points) / n,
        sum(p[1] for p in points) / n,
        sum(p[2] for p in points) / n,
    )


def top_eigenvector(matrix: Sequence[Sequence[float]]) -> list[float]:
    """The eigenvector of the largest eigenvalue of a small symmetric matrix (cyclic Jacobi
    rotations; exact to rounding for the 4 x 4 matrices used here)."""
    n = len(matrix)
    a = [list(map(float, row)) for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = sum(value * value for row in a for value in row) or 1.0
    for _ in range(60):
        off = sum(a[p][q] ** 2 for p in range(n) for q in range(p + 1, n))
        if off <= 1e-26 * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    best = max(range(n), key=lambda i: a[i][i])
    return [v[k][best] for k in range(n)]


def superpose(
    mobile: Sequence[Vec], reference: Sequence[Vec]
) -> tuple[list[list[float]], Vec, Vec]:
    """The rigid motion that fits `mobile` onto `reference` in the least-squares sense (Horn 1987,
    the quaternion form of the Kabsch fit; a proper rotation, never a reflection).

    Returns (rotation, centroid of mobile, centroid of reference); the fitted position of a point
    x of the mobile set is rotation (x - centroid_mobile) + centroid_reference. Both lists must
    have the same length, at least three points."""
    cm, cr = centroid(mobile), centroid(reference)
    sxx = sxy = sxz = syx = syy = syz = szx = szy = szz = 0.0
    for p, q in zip(mobile, reference, strict=True):
        px, py, pz = p[0] - cm[0], p[1] - cm[1], p[2] - cm[2]
        qx, qy, qz = q[0] - cr[0], q[1] - cr[1], q[2] - cr[2]
        sxx += px * qx
        sxy += px * qy
        sxz += px * qz
        syx += py * qx
        syy += py * qy
        syz += py * qz
        szx += pz * qx
        szy += pz * qy
        szz += pz * qz
    q0, q1, q2, q3 = top_eigenvector(
        [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ]
    )
    norm = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) or 1.0
    q0, q1, q2, q3 = q0 / norm, q1 / norm, q2 / norm, q3 / norm
    rotation = [
        [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q2 * q1 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)],
        [2 * (q3 * q1 - q0 * q2), 2 * (q3 * q2 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3],
    ]
    return rotation, cm, cr


def fitted(mobile: Sequence[Vec], reference: Sequence[Vec]) -> list[Vec]:
    """`mobile` after its least-squares superposition on `reference`."""
    r, cm, cr = superpose(mobile, reference)
    out: list[Vec] = []
    for p in mobile:
        x, y, z = p[0] - cm[0], p[1] - cm[1], p[2] - cm[2]
        out.append(
            (
                r[0][0] * x + r[0][1] * y + r[0][2] * z + cr[0],
                r[1][0] * x + r[1][1] * y + r[1][2] * z + cr[1],
                r[2][0] * x + r[2][1] * y + r[2][2] * z + cr[2],
            )
        )
    return out


def rmsd(a: Sequence[Vec], b: Sequence[Vec]) -> float:
    """Root-mean-square distance between two lists of points, as they are (no fit)."""
    total = sum(
        (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
        for p, q in zip(a, b, strict=True)
    )
    return math.sqrt(total / len(a))


def rmsd_series(frames: Sequence[Sequence[Vec]]) -> tuple[list[float], list[list[Vec]]]:
    """(RMSD of every frame to the first after superposition on it, the superposed frames)."""
    reference = frames[0]
    # the first frame is the reference itself: taken as it is, so that its RMSD is exactly 0
    moved = [list(reference), *(fitted(frame, reference) for frame in frames[1:])]
    return [rmsd(frame, reference) for frame in moved], moved


def rmsf(frames: Sequence[Sequence[Vec]]) -> list[float]:
    """Per atom: the root-mean-square deviation from its mean position over the given frames
    (which the caller has superposed)."""
    n_frames = float(len(frames))
    out = []
    for i in range(len(frames[0])):
        mean = centroid([frame[i] for frame in frames])
        total = sum(
            (frame[i][0] - mean[0]) ** 2
            + (frame[i][1] - mean[1]) ** 2
            + (frame[i][2] - mean[2]) ** 2
            for frame in frames
        )
        out.append(math.sqrt(total / n_frames))
    return out


def decode_frames(arm: dict[str, Any], atom_indices: Sequence[int]) -> list[list[Vec]]:
    """The positions (angstrom) of the chosen atoms in every frame of one arm block.

    The file stores value / 32767 x box length in nm per coordinate; angstrom = nm x 10. Raises
    ValueError when the block lacks a box length for every frame."""
    raw = base64.b64decode(arm["xyz"])
    n_atoms = int(arm["n_atoms"])
    n_frames = len(raw) // (n_atoms * BYTES_PER_ATOM)
    boxes = arm.get("box_nm")
    if not isinstance(boxes, list) or len(boxes) != n_frames:
        raise ValueError("no box length for every frame")
    out: list[list[Vec]] = []
    for f in range(n_frames):
        values = struct.unpack_from("<%dh" % (3 * n_atoms), raw, f * n_atoms * BYTES_PER_ATOM)
        sx, sy, sz = (10.0 * float(boxes[f][k]) / 32767.0 for k in range(3))
        out.append(
            [
                (values[3 * i] * sx, values[3 * i + 1] * sy, values[3 * i + 2] * sz)
                for i in atom_indices
            ]
        )
    return out


RMSF_METHOD = (
    "C-alpha atoms of the kept frames; every frame superposed on the first kept frame of its "
    "own arm (least squares); rmsd_ca_A is the distance to that frame, rmsf_ca_A the fluctuation "
    "about the arm's mean position"
)


def analyse_frames(frames: dict[str, Any]) -> bool:
    """Add "rmsd_ca_A" to every arm and "rmsf_ca_A" to a frames block, in place.

    Needs the atom names of schema 2 and at least three C-alpha atoms; returns False (and adds
    nothing) otherwise. Angstrom throughout. The residue keys are `chain:resid`, the residue
    address of src/mol/api.ts."""
    atoms = frames.get("atoms")
    arms = frames.get("arms")
    if not isinstance(atoms, dict) or not isinstance(arms, dict):
        return False
    names, elements = atoms.get("name"), atoms.get("element")
    chains, resids = atoms.get("chain"), atoms.get("resid")
    columns = (names, elements, chains, resids)
    if not all(isinstance(column, list) for column in columns):
        return False
    if len({len(column) for column in columns}) != 1:
        return False
    ca = [
        i
        for i, (name, element) in enumerate(zip(names, elements, strict=True))
        if name == "CA" and str(element).upper() == "C"
    ]
    if len(ca) < 3:
        return False
    out: dict[str, Any] = {
        "residue_keys": ["%s:%s" % (chains[i] or "", resids[i]) for i in ca],
        "method": RMSF_METHOD,
    }
    done = False
    for name, arm in arms.items():
        if int(arm.get("n_atoms", -1)) != len(names):
            continue
        try:
            positions = decode_frames(arm, ca)
        except (ValueError, TypeError, struct.error, binascii.Error):
            continue
        distances, moved = rmsd_series(positions)
        arm["rmsd_ca_A"] = [round(value, 4) for value in distances]
        out[name] = [round(value, 4) for value in rmsf(moved)]
        done = True
    if done:
        frames["rmsf_ca_A"] = out
    return done


# ---- structures: PDB text for the 3D views -----------------------------------------------------


def pdb_line(
    record: str,
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resid: int,
    xyz: Sequence[float],
    element: str,
) -> str:
    """One ATOM / HETATM record in the standard PDB columns (angstrom, occupancy 1, B factor 0).

    An atom name of a one-letter element starts in column 14, that of a two-letter element in
    column 13: readers tell CA (C-alpha) from a calcium ion by it."""
    padded = name if len(name) >= 4 or len(element) == 2 else " " + name
    return "%-6s%5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % (
        record,
        serial % 100000,
        padded[:4],
        resname[:3],
        (chain or " ")[:1],
        resid,
        xyz[0],
        xyz[1],
        xyz[2],
        1.0,
        0.0,
        element.upper()[:2],
    )


def title_records(title: str) -> list[str]:
    """The TITLE record(s) of a PDB text. A PDB line holds 80 columns: a title that does not fit
    goes on in continuation records (the continuation number in columns 9-10, the text from
    column 12), broken between words, as the format prescribes."""
    words = title.split()
    lines: list[str] = []
    current = ""
    for word in words:
        room = 70 if not lines else 69  # columns 11-80, one less after the continuation's blank
        if current and len(current) + 1 + len(word) > room:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    lines.append(current)
    return [
        ("TITLE     %s" % text if index == 0 else "TITLE   %2d %s" % (index + 1, text))[:80]
        for index, text in enumerate(lines)
    ]


def _residue_number(text: str) -> int | None:
    """The residue number of columns 23-26; OpenMM writes numbers above 9999 in hexadecimal."""
    text = text.strip()
    for base in (10, 16):
        try:
            return int(text, base)
        except ValueError:
            continue
    return None


def _element(line: str, name: str) -> str:
    """The element of a protein atom: columns 77-78, or the atom name where a file has none."""
    column = line[76:78].strip()
    if column and column.isalpha():
        return column.upper()
    letters = name.lstrip("0123456789")  # "1HB" is a hydrogen
    if letters[:2].upper() == "SE":
        return "SE"  # selenomethionine; no other atom of an amino acid starts with SE
    return letters[:1].upper() or "X"


def read_protein(lines: Iterable[str]) -> dict[str, Any]:
    """The heavy atoms of the amino-acid residues of a PDB file, with what a 3D view needs settled.

    Returns {"atoms": [{"name", "resname", "chain", "resid", "xyz" (angstrom), "element", "run"}],
    "n_atoms_file": number of ATOM / HETATM records, "box_A": [a, b, c] of an orthorhombic CRYST1
    record or None, "renumbered_chains": [...]}.

    What is left out: water, ions, ligands, the ACE / NME caps (anything that is not an amino
    acid), hydrogens, every alternate location but the first, every model but the first, ANISOU
    records. What is settled:
      chains   the chain id of the file is kept; atoms without one get letters A, B, ... (L is
               left for the ligand), a new letter after every TER record. "run" counts the
               stretches of the file that belong to one chain: a TER record goes after each.
      numbers  the residue numbers of the file are kept and insertion codes dropped whenever that
               leaves `chain:number` unique, as it does in a file OpenMM renumbered but in which
               the insertion codes of the original survive. A chain in which two residues would
               share a number (real insertion codes), or whose numbers do not fit the four PDB
               columns, is numbered 1, 2, ... instead and named in "renumbered_chains".
    """
    atoms: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str, str]] = set()
    n_file = 0
    segment = 0
    box: list[float] | None = None
    for line in lines:
        record = line[:6]
        if record in ("ATOM  ", "HETATM"):
            n_file += 1
            resname = line[17:20].strip().upper()
            resname = RESIDUE_ALIASES.get(resname, resname)
            if resname not in AMINO_ACIDS:
                continue
            name = line[12:16].strip()
            element = _element(line, name)
            if not name or element in ("H", "D"):
                continue
            identity = (segment, line[21:22], line[22:27], name)
            if identity in seen:
                continue  # an alternate location of an atom already taken: the first one stays
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            seen.add(identity)
            atoms.append(
                {
                    "name": name,
                    "resname": resname,
                    "file_chain": line[21:22].strip(),
                    "file_residue": line[22:27],
                    "segment": segment,
                    "xyz": xyz,
                    "element": element,
                }
            )
        elif record.startswith("TER"):
            segment += 1
        elif record == "CRYST1" and box is None:
            try:
                edges = [float(line[6:15]), float(line[15:24]), float(line[24:33])]
                angles = [float(line[33:40]), float(line[40:47]), float(line[47:54])]
            except ValueError:
                continue
            if all(abs(angle - 90.0) < 1e-3 for angle in angles) and min(edges) > 1.5:
                box = edges  # (a CRYST1 of 1 x 1 x 1 is the PDB's "no box")
        elif record.startswith("ENDMDL"):
            break

    # chains: one "run" per stretch of the file with one chain id between two TER records
    used = {atom["file_chain"] for atom in atoms if atom["file_chain"]}
    free = [letter for letter in CHAIN_LETTERS if letter not in used]
    run = -1
    previous: tuple[int, str] | None = None
    letter = ""
    for atom in atoms:
        here = (atom["segment"], atom["file_chain"])
        if here != previous:
            run += 1
            previous = here
            letter = atom["file_chain"] or (free.pop(0) if free else "A")
        atom["run"] = run
        atom["chain"] = letter

    # residues, in file order
    residues: list[dict[str, Any]] = []
    last: tuple[int, str, str] | None = None
    for atom in atoms:
        here3 = (atom["run"], atom["file_residue"], atom["resname"])
        if here3 != last:
            last = here3
            residues.append(
                {"chain": atom["chain"], "number": _residue_number(atom["file_residue"][:4])}
            )
        atom["residue"] = len(residues) - 1
    renumbered: list[str] = []
    for chain in dict.fromkeys(residue["chain"] for residue in residues):
        own = [residue for residue in residues if residue["chain"] == chain]
        numbers = [residue["number"] for residue in own]
        fits = all(number is not None and -999 <= number <= 9999 for number in numbers)
        if not fits or len(set(numbers)) != len(numbers):
            renumbered.append(chain)
            for index, residue in enumerate(own):
                residue["number"] = index + 1
    for atom in atoms:
        atom["resid"] = residues[atom["residue"]]["number"]
        for key in ("file_chain", "file_residue", "segment"):
            del atom[key]
    return {
        "atoms": atoms,
        "n_atoms_file": n_file,
        "box_A": box,
        "renumbered_chains": renumbered,
    }


def join_periodic_images(atoms: list[dict[str, Any]], box: Sequence[float]) -> dict[str, list[int]]:
    """Move every chain to the periodic image nearest to the largest chain, in place.

    A solvated system keeps each molecule whole but may hold the chains of one complex in
    different images of the box (CDK2 and its cyclin 27 angstrom apart, hirudin 52 angstrom from
    thrombin): what is one complex in the simulation would be drawn as separate pieces. A chain
    is shifted by whole box edges so that its centroid is the nearest image to the centroid of
    the largest chain; this is exact as long as the complex is smaller than the box, which a
    solvated box guarantees. Returns {chain: [nx, ny, nz]} for the chains that were moved (in
    box edges); only an orthorhombic box is handled."""
    runs: dict[int, list[dict[str, Any]]] = {}
    for atom in atoms:
        runs.setdefault(atom["run"], []).append(atom)
    if len(runs) < 2:
        return {}
    largest = max(runs.values(), key=len)
    anchor = centroid([atom["xyz"] for atom in largest])
    moved: dict[str, list[int]] = {}
    for members in runs.values():
        if members is largest:
            continue
        centre = centroid([atom["xyz"] for atom in members])
        images = [-round((centre[k] - anchor[k]) / box[k]) for k in range(3)]
        if any(images):
            for atom in members:
                x, y, z = atom["xyz"]
                atom["xyz"] = (
                    x + images[0] * box[0],
                    y + images[1] * box[1],
                    z + images[2] * box[2],
                )
            moved[members[0]["chain"]] = images
    return moved


def chain_table(atoms: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per chain run: {"id", "n_residues", "first_resid", "last_resid"}."""
    table: list[dict[str, Any]] = []
    run = None
    residue = None
    for atom in atoms:
        if atom["run"] != run:
            run, residue = atom["run"], None
            table.append(
                {
                    "id": atom["chain"],
                    "n_residues": 0,
                    "first_resid": atom["resid"],
                    "last_resid": 0,
                }
            )
        if atom["residue"] != residue:
            residue = atom["residue"]
            table[-1]["n_residues"] += 1
        table[-1]["last_resid"] = atom["resid"]
    return table


def chain_sequences(pdb: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """Per chain of a PDB text written by this script (ATOM records, a TER after every chain):
    (chain id, [(residue number, residue name), ...])."""
    chains: list[tuple[str, list[tuple[int, str]]]] = []
    open_chain = False
    for line in pdb.splitlines():
        if line.startswith("ATOM  "):
            residue = (int(line[22:26]), line[17:20].strip())
            if not open_chain:
                chains.append((line[21], []))
                open_chain = True
            if not chains[-1][1] or chains[-1][1][-1] != residue:
                chains[-1][1].append(residue)
        elif line.startswith("TER"):
            open_chain = False
    return chains


def same_chain(site_pdb: str, targets: dict[str, Any], prefer: str = "") -> dict[str, Any] | None:
    """Which chain of which target structure is the protein of the binding site, residue for
    residue: the same residue names in the same order, numbered a constant apart.

    The two come from different files (the site in the numbering of the crystal structure, the
    benchmark system numbered from 1), so the link is established here and never assumed.
    Returns {"target", "chain", "resid_offset"} with site number = target number + resid_offset,
    or None when no chain matches. Where several targets match, one whose name occurs in
    `prefer` (the name of the site's target) is taken first."""
    site_chains = chain_sequences(site_pdb)
    if len(site_chains) != 1:
        return None
    site = site_chains[0][1]
    ordered = sorted(targets, key=lambda name: name.lower() not in prefer.lower())  # stable
    for name in ordered:
        for chain, residues in chain_sequences(str((targets[name] or {}).get("pdb") or "")):
            if len(residues) != len(site) or not site:
                continue
            offset = site[0][0] - residues[0][0]
            if all(
                mine[1] == theirs[1] and mine[0] - theirs[0] == offset
                for mine, theirs in zip(site, residues, strict=True)
            ):
                return {"target": name, "chain": chain, "resid_offset": offset}
    return None


def protein_records(atoms: Sequence[dict[str, Any]]) -> list[str]:
    """The ATOM records of the given atoms (serial numbers 1, 2, ... in order) with a TER record
    after every chain. A TER record takes no serial number, so atom i of the list has serial
    i + 1: trajectory frames and CONECT records can count on it."""
    lines: list[str] = []
    for index, atom in enumerate(atoms):
        if index and atom["run"] != atoms[index - 1]["run"]:
            lines.append("TER")
        lines.append(
            pdb_line(
                "ATOM",
                index + 1,
                atom["name"],
                atom["resname"],
                atom["chain"],
                atom["resid"],
                atom["xyz"],
                atom["element"],
            )
        )
    if atoms:
        lines.append("TER")
    return lines


def _lines_of(path: Path) -> list[str]:
    """The lines of a PDB file, gzip-compressed or not."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _relative(path: Path, data_dir: Path) -> str:
    """A file under the data directory as a path relative to the project ("data/...")."""
    try:
        return (Path(data_dir.name) / path.relative_to(data_dir)).as_posix()
    except ValueError:
        return path.name


TARGET_SELECTION = (
    "heavy atoms of the protein; water, ions, hydrogens and the ACE / NME caps left out; "
    "centred on the centroid"
)


def target_structure(lines: Iterable[str], title: str, source: str) -> dict[str, Any] | None:
    """One entry of structures.targets from the lines of a solvated PDB file; None when they hold
    no protein. `source` is recorded as the place the lines came from."""
    protein = read_protein(lines)
    atoms = protein["atoms"]
    if not atoms:
        return None
    moved = join_periodic_images(atoms, protein["box_A"]) if protein["box_A"] else {}
    centre = centroid([atom["xyz"] for atom in atoms])
    for atom in atoms:
        x, y, z = atom["xyz"]
        atom["xyz"] = (x - centre[0], y - centre[1], z - centre[2])
    chains = chain_table(atoms)
    text = [*title_records(title), *protein_records(atoms), "END"]
    entry: dict[str, Any] = {
        "title": title,
        "source": source,
        "selection": TARGET_SELECTION,
        "n_atoms_system": protein["n_atoms_file"],
        "n_atoms": len(atoms),
        "n_residues": sum(chain["n_residues"] for chain in chains),
        "n_chains": len(chains),
        "chains": chains,
        "box_A": protein["box_A"],
        "pdb": "\n".join(text) + "\n",
    }
    if moved:
        entry["periodic_images_moved"] = moved
    if protein["renumbered_chains"]:
        entry["renumbered_chains"] = protein["renumbered_chains"]
    return entry


def read_sdf(path: Path) -> dict[str, dict[str, Any]]:
    """The molecules of an SDF file (V2000 mol blocks) by name.

    name -> {"name", "atoms": [{"element", "xyz": (x, y, z) in angstrom}], "bonds": [(i, j)],
    "data": {tag: first line of the value}}. The name is the `ofe-name` data item of the dataset,
    else the title line. A record that cannot be parsed is skipped."""
    out: dict[str, dict[str, Any]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for record in text.split("$$$$"):
        lines = record.lstrip("\r\n").splitlines()
        if len(lines) < 4 or "V2000" not in lines[3]:
            continue
        try:
            n_atoms, n_bonds = int(lines[3][0:3]), int(lines[3][3:6])
            atoms = [
                {
                    "element": line[31:34].strip(),
                    "xyz": (float(line[0:10]), float(line[10:20]), float(line[20:30])),
                }
                for line in lines[4 : 4 + n_atoms]
            ]
            bonds = [
                (int(line[0:3]) - 1, int(line[3:6]) - 1)
                for line in lines[4 + n_atoms : 4 + n_atoms + n_bonds]
            ]
        except (ValueError, IndexError):
            continue
        if len(atoms) != n_atoms or len(bonds) != n_bonds:
            continue
        data: dict[str, str] = {}
        for index, line in enumerate(lines):
            match = re.match(r">\s*<([^>]+)>", line)
            if match and index + 1 < len(lines):
                data[match.group(1)] = lines[index + 1].strip()
        name = data.get("ofe-name") or lines[0].strip()
        if name:
            out[name] = {"name": name, "atoms": atoms, "bonds": bonds, "data": data}
    return out


def ligand_from_binding(block: Any) -> dict[str, Any]:
    """A ligand of the binding summary (LIG in contract v3) as {"name", "atoms": [{"element",
    "xyz" (angstrom)}], "bonds": [(i, j)]}. Raises ValueError when the block cannot be used."""
    if not isinstance(block, dict) or not isinstance(block.get("atoms"), list):
        raise ValueError("no atom list")
    atoms = []
    for atom in block["atoms"]:
        try:
            xyz = tuple(10.0 * float(value) for value in atom["xyz_nm"])  # nm -> angstrom
            element = str(atom["element"]).strip()
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError("an atom without element or coordinates") from err
        if len(xyz) != 3 or not element or not all(math.isfinite(value) for value in xyz):
            raise ValueError("an atom without element or coordinates")
        atoms.append({"element": element, "xyz": xyz})
    bonds = []
    for bond in block.get("bonds") or []:
        try:
            i, j = int(bond[0]), int(bond[1])
        except (TypeError, ValueError, IndexError) as err:
            raise ValueError("a bond that is not a pair of atom indices") from err
        if not (0 <= i < len(atoms) and 0 <= j < len(atoms)) or i == j:
            raise ValueError("a bond to an atom that does not exist")
        bonds.append((i, j))
    if not atoms:
        raise ValueError("no atoms")
    return {"name": str(block.get("name") or ""), "atoms": atoms, "bonds": bonds}


def _atom_name(element: str, number: int) -> str:
    """Element + running number in the four characters of a PDB atom name (C1, CL2, ...).

    Where the decimal number no longer fits (the 1000th carbon, the 100th chlorine) the count
    goes on as a letter followed by base-36 digits (CA00, CLA0, ...): a letter first, so that no
    such name can equal a decimal one. Raises ValueError beyond that (a ligand of tens of
    thousands of atoms of one element is not a ligand)."""
    symbol = element.upper()[:2]
    name = "%s%d" % (symbol, number)
    if len(name) <= 4:
        return name
    letters, digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    width = 4 - len(symbol)  # 3 after a one-letter element, 2 after a two-letter one
    rest = number - 10**width  # 0 for the first number that does not fit
    first, rest = divmod(rest, 36 ** (width - 1))
    if first >= len(letters):
        raise ValueError("too many atoms of one element for unique four-character names")
    tail = ""
    for _ in range(width - 1):
        rest, digit = divmod(rest, 36)
        tail = digits[digit] + tail
    return symbol + letters[first] + tail


def hybrid_ligand(
    ligand_a: dict[str, Any],
    ligand_b: dict[str, Any] | None,
    mapping: dict[int, int],
    first_serial: int,
) -> dict[str, Any]:
    """The HETATM and CONECT records of the alchemical ligand, and what was put where.

    Residue LIG (resid 1) holds the atoms of A that the mapping carries over to B (the common
    core, at A's coordinates), LGA (resid 2) the other atoms of A, LGB (resid 3) the atoms of B
    that no atom of A maps to, all in chain L and with hydrogens: the transformation of this
    project is a hydrogen that becomes a methyl group. Bonds: all of A's; of B's, those that
    touch an LGB atom, with B's core atoms translated to the matching atoms of A. Without
    ligand_b the ligand is plain: every atom LIG.

    `mapping` is {index in A: index in B}; `first_serial` the serial number of the first atom.
    Returns {"records", "conect", "atoms": [{"name", "group", "element", "index_a", "index_b",
    "xyz"}], "n_core", "n_only_a", "n_only_b"}. Raises ValueError on a mapping that does not fit
    the two ligands."""
    atoms_a = ligand_a["atoms"]
    atoms_b = ligand_b["atoms"] if ligand_b else []
    if ligand_b is None:
        mapping = {index: -1 for index in range(len(atoms_a))}
    else:
        if not mapping:
            raise ValueError("an empty atom mapping")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("two atoms of A map to one atom of B")
        if not all(0 <= i < len(atoms_a) and 0 <= j < len(atoms_b) for i, j in mapping.items()):
            raise ValueError("the atom mapping points outside the ligands")
    b_to_a = {j: i for i, j in mapping.items()}
    records: list[str] = []
    atoms: list[dict[str, Any]] = []
    serial_of: dict[tuple[str, int], int] = {}
    counts: dict[str, int] = {}
    serial = first_serial - 1

    def add(which: str, index: int, atom: dict[str, Any], group: str, resid: int) -> None:
        nonlocal serial
        serial += 1
        element = atom["element"].upper()
        counts[element] = counts.get(element, 0) + 1
        name = _atom_name(element, counts[element])
        records.append(
            pdb_line("HETATM", serial, name, group, LIGAND_CHAIN, resid, atom["xyz"], element)
        )
        serial_of[(which, index)] = serial
        atoms.append(
            {
                "name": name,
                "group": group,
                "element": element,
                "index_a": index if which == "a" else None,
                "index_b": mapping.get(index) if which == "a" and ligand_b else None,
                "xyz": atom["xyz"],
            }
        )
        if which == "b":
            atoms[-1]["index_b"] = index

    for i, atom in enumerate(atoms_a):
        core = i in mapping
        add("a", i, atom, LIGAND_CORE if core else LIGAND_ONLY_A, 1 if core else 2)
    for j, atom in enumerate(atoms_b):
        if j not in b_to_a:
            add("b", j, atom, LIGAND_ONLY_B, 3)
    bonds: set[tuple[int, int]] = set()
    for i, j in ligand_a["bonds"]:
        bonds.add(tuple(sorted((serial_of[("a", i)], serial_of[("a", j)]))))  # type: ignore[arg-type]
    for i, j in ligand_b["bonds"] if ligand_b else []:
        if i in b_to_a and j in b_to_a:
            continue  # a bond inside the common core: ligand A already gave it
        left = serial_of[("a", b_to_a[i])] if i in b_to_a else serial_of[("b", i)]
        right = serial_of[("a", b_to_a[j])] if j in b_to_a else serial_of[("b", j)]
        bonds.add(tuple(sorted((left, right))))  # type: ignore[arg-type]
    partners: dict[int, list[int]] = {}
    for left, right in sorted(bonds):
        partners.setdefault(left, []).append(right)
        partners.setdefault(right, []).append(left)
    conect: list[str] = []
    for atom_serial in sorted(partners):
        chunk = partners[atom_serial]
        for start in range(0, len(chunk), 4):  # a CONECT record holds four partners
            conect.append(
                "CONECT%5d" % atom_serial + "".join("%5d" % p for p in chunk[start : start + 4])
            )
    n_core = sum(1 for atom in atoms if atom["group"] == LIGAND_CORE)
    return {
        "records": records,
        "conect": conect,
        "atoms": atoms,
        "n_core": n_core,
        "n_only_a": sum(1 for atom in atoms if atom["group"] == LIGAND_ONLY_A),
        "n_only_b": sum(1 for atom in atoms if atom["group"] == LIGAND_ONLY_B),
    }


def pocket_residues(
    protein_atoms: Sequence[dict[str, Any]],
    ligand_xyz: Sequence[Vec],
    cutoff: float = POCKET_CUTOFF_A,
) -> list[str]:
    """The keys `chain:resid` of the residues with an atom within `cutoff` (angstrom) of one of
    the given ligand positions, in the order of the chain. The caller passes heavy atoms only."""
    limit = cutoff * cutoff
    keys: dict[str, None] = {}
    for atom in protein_atoms:
        key = "%s:%d" % (atom["chain"], atom["resid"])
        if key in keys:
            continue
        x, y, z = atom["xyz"]
        for lx, ly, lz in ligand_xyz:
            if (x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2 <= limit:
                keys[key] = None
                break
    return list(keys)


def site_structure(
    protein_lines: Iterable[str],
    source: str,
    target: str,
    ligand_a: dict[str, Any],
    ligand_b: dict[str, Any] | None,
    mapping: dict[int, int],
    ligand_source: str,
) -> dict[str, Any] | None:
    """structures.tyk2_site: the protein of the given PDB lines (heavy atoms, in its own frame,
    where the ligand coordinates live) followed by the hybrid ligand. None when the lines hold no
    protein; raises ValueError when the ligands and the mapping do not fit together."""
    protein = read_protein(protein_lines)
    atoms = protein["atoms"]
    if not atoms:
        return None
    ligand = hybrid_ligand(ligand_a, ligand_b, mapping, len(atoms) + 1)
    heavy = [atom["xyz"] for atom in ligand["atoms"] if atom["element"] not in ("H", "D")]
    chains = chain_table(atoms)
    if ligand_b:
        title = "%s with the hybrid ligand %s -> %s (LIG core, LGA only in %s, LGB only in %s)" % (
            target,
            ligand_a["name"],
            ligand_b["name"],
            ligand_a["name"],
            ligand_b["name"],
        )
    else:
        title = "%s with the ligand %s" % (target, ligand_a["name"])
    lines = [
        *title_records(title),
        *protein_records(atoms),
        *ligand["records"],
        *ligand["conect"],
        "END",
    ]
    return {
        "title": title,
        "target": target,
        "source": source,
        "ligand_source": ligand_source,
        "selection": "heavy atoms of the protein (the ACE / NME caps left out), in the frame of "
        "the ligand coordinates; every atom of the ligand, hydrogens included",
        "pdb": "\n".join(lines) + "\n",
        "ligand_a": ligand_a["name"],
        "ligand_b": ligand_b["name"] if ligand_b else None,
        "pocket_residues": pocket_residues(atoms, heavy),
        "pocket_cutoff_A": POCKET_CUTOFF_A,
        "n_core": ligand["n_core"],
        "n_only_a": ligand["n_only_a"],
        "n_only_b": ligand["n_only_b"],
        "n_atoms_protein": len(atoms),
        "n_residues": sum(chain["n_residues"] for chain in chains),
        "n_chains": len(chains),
        "chains": chains,
        # which atom of the PDB text is which atom of the two ligands of the binding summary
        "ligand_atoms": [
            {key: atom[key] for key in ("name", "group", "element", "index_a", "index_b")}
            for atom in ligand["atoms"]
        ],
    }


def default_edge(project: Path) -> tuple[str, str] | None:
    """The two ligand names of demo3's default edge, read from the project's cupo_targets.py as
    text (TYK2_EDGE = ("a", "b")); None when the file or the line is not there."""
    try:
        text = (project / TARGETS_MODULE).read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(
        r"""^TYK2_EDGE\s*=\s*\(\s*["']([^"']+)["']\s*,\s*["']([^"']+)["']""", text, re.M
    )
    return (match.group(1), match.group(2)) if match else None


def edge_names(legs: dict[str, Any]) -> tuple[str, str] | None:
    """The ligand names "a -> b" at the start of a leg's `edge` text; None when no leg has them."""
    for block in legs.values():
        match = re.match(r"\s*(\S+)\s*->\s*(\S+)", str(block.get("edge") or ""))
        if match:
            return match.group(1), match.group(2)
    return None


def notice(
    ident: str,
    kind: str,
    head: str,
    text: str,
    head_zh: str = "",
    text_zh: str = "",
    restates: str = "",
) -> dict[str, str]:
    """One notice for the page; head and text in English and Chinese.

    `kind`: "info" (something is not there), "warn" (something is there but is not what it
    seems, or was left out), "crit" (numbers on the page are partial or not measurements).
    `restates` names the field of the data object the notice puts into words ("md.incomplete"):
    a page that announces that field itself shows one of the two, not both."""
    out = {
        "id": ident,
        "kind": kind,
        "head": head,
        "text": text,
        "head_zh": head_zh or head,
        "text_zh": text_zh or text,
    }
    if restates:
        out["restates"] = restates
    return out


def build_structures(
    data_dir: Path,
    demo1: dict[str, Any] | None,
    demo2: dict[str, Any] | None,
    legs: dict[str, Any],
    binding: dict[str, Any] | None,
    notices: list[dict[str, str]],
) -> dict[str, Any]:
    """The "structures" block; what cannot be built is left out and announced in `notices`."""
    # -- the benchmark proteins of demo2 (and the system of demo1) that have a vendored file
    wanted: dict[str, dict[str, Any]] = {}
    for system in (demo2 or {}).get("systems") or []:
        if isinstance(system, dict) and isinstance(system.get("name"), str):
            wanted.setdefault(system["name"], system)
    spec = ((demo1 or {}).get("settings") or {}).get("system_spec")
    if isinstance(spec, str):
        wanted.setdefault(spec, {"name": spec, "n_atoms": (demo1 or {}).get("n_atoms")})
    targets: dict[str, Any] = {}
    missing: list[str] = []
    for name, system in wanted.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            continue  # not a folder name ("benzene:3.2" and the like have no structure)
        path = data_dir / JACS_FILE.format(name=name)
        if not path.is_file():
            if "JACS" in str(system.get("group") or ""):
                missing.append(name)
            continue
        description = str(system.get("description") or "")
        title = description.split(" (")[0].strip() if " (" in description else name.upper()
        try:
            entry = target_structure(_lines_of(path), title, _relative(path, data_dir))
        except (OSError, EOFError, ValueError, zlib.error) as err:  # a damaged or cut file
            print(f"collect_results: cannot read {path}: {err}", file=sys.stderr)
            entry = None
        if entry is None:
            missing.append(name)
            continue
        targets[name] = entry
        counted = system.get("n_atoms")
        if isinstance(counted, (int, float)) and int(counted) != entry["n_atoms_system"]:
            notices.append(
                notice(
                    f"structure-atom-count-{name}",
                    "warn",
                    "Structure and measurement differ in size",
                    f"{entry['source']} holds {entry['n_atoms_system']} atoms, the measured system "
                    f"{name} {int(counted)}: the structure on show may not be the system that was "
                    "measured.",
                    "结构文件和测量的体系大小不同",
                    f"{entry['source']} 里有 {entry['n_atoms_system']} 个原子，而测量的体系 {name} 有 "
                    f"{int(counted)} 个：页面上画的结构可能不是被测量的那个体系。",
                )
            )
    if missing:
        names = ", ".join(missing)
        notices.append(
            notice(
                "structure-file-missing",
                "info",
                "No structure for some systems",
                f"No protein structure could be read for {names} (looked for "
                f"{data_dir.name}/{JACS_FILE.format(name='<name>')}): the 3D view of these systems "
                "is empty; their numbers are not affected.",
                "部分体系没有结构",
                f"读不到 {names} 的蛋白结构（找的是 {data_dir.name}/{JACS_FILE.format(name='<名字>')}）："
                "这些体系的 3D 视图是空的，它们的数字不受影响。",
            )
        )

    # -- the binding site with the alchemical ligand
    site: dict[str, Any] | None = None
    protein_path = data_dir / TYK2_PROTEIN
    edge = (binding or {}).get("edge") if isinstance((binding or {}).get("edge"), dict) else None
    reason = ""
    if not protein_path.is_file():
        reason = f"{_relative(protein_path, data_dir)} is not there"
    elif edge is not None:
        try:
            ligand_a = ligand_from_binding(edge.get("ligand_a"))
            ligand_b = ligand_from_binding(edge.get("ligand_b"))
            raw = edge.get("mapping")
            if not isinstance(raw, dict):
                raise ValueError("no atom mapping")
            mapping = {int(i): int(j) for i, j in raw.items()}
            site = site_structure(
                _lines_of(protein_path),
                _relative(protein_path, data_dir),
                str(edge.get("target") or SITE_TARGET),
                ligand_a,
                ligand_b,
                mapping,
                DEMO3_BINDING,
            )
        except (OSError, TypeError, ValueError) as err:
            reason = f"the ligands of {DEMO3_BINDING} cannot be used ({err})"
    if site is None and protein_path.is_file():
        # no (usable) binding summary: ligand A of the dataset alone, when a file names it
        named = [
            ((edge or {}).get(key) or {}).get("name")
            if isinstance((edge or {}).get(key), dict)
            else None
            for key in ("ligand_a", "ligand_b")
        ]
        names = (
            (str(named[0]), str(named[1]))
            if all(isinstance(name, str) and name for name in named)
            else edge_names(legs) or default_edge(data_dir.parent)
        )
        sdf_path = data_dir / TYK2_LIGANDS
        try:
            molecules = read_sdf(sdf_path) if sdf_path.is_file() else {}
        except OSError:
            molecules = {}
        if names and names[0] in molecules:
            molecule = molecules[names[0]]
            try:
                site = site_structure(
                    _lines_of(protein_path),
                    _relative(protein_path, data_dir),
                    SITE_TARGET,
                    molecule,
                    None,
                    {},
                    _relative(sdf_path, data_dir),
                )
            except (OSError, ValueError) as err:
                reason = reason or f"ligand {names[0]} of the dataset cannot be used ({err})"
            if site is not None and (legs or binding is not None):
                why = f" ({reason})" if reason else ""
                notices.append(
                    notice(
                        "site-ligand-a-only",
                        "info",
                        "Binding site without the transformation",
                        f"The 3D binding site shows ligand {names[0]} as the dataset has it, not "
                        f"the transformation into {names[1]}: the atom mapping comes with "
                        f"{DEMO3_BINDING}, which this page does not have{why}.",
                        "结合口袋里没有炼金变换",
                        f"3D 结合口袋里画的是数据集里的配体 {names[0]}，没有它到 {names[1]} 的变换："
                        f"原子映射在 {DEMO3_BINDING} 里，而这个页面没有读到它{why}。",
                    )
                )
        elif not reason:
            reason = (
                f"no ligand of {_relative(sdf_path, data_dir)} could be chosen"
                if names is None or not molecules
                else f"{_relative(sdf_path, data_dir)} has no ligand {names[0]}"
            )
    if site is None and (legs or binding is not None):
        notices.append(
            notice(
                "site-missing",
                "info",
                "No 3D binding site",
                f"The binding site of the FEP edge cannot be drawn: {reason or 'no protein was read'}. "
                "The free-energy numbers are not affected.",
                "没有 3D 结合口袋",
                f"画不出 FEP 这条边的结合口袋：{reason or '没有读到蛋白'}。自由能的数字不受影响。",
            )
        )
    if site is not None:
        site["same_chain_as"] = same_chain(site["pdb"], targets, str(site.get("target") or ""))
    return {"targets": targets, "tyk2_site": site}


# ---- which files belong to the run on show ------------------------------------------------------


def recorded_time(block: dict[str, Any] | None, path: Path) -> tuple[float, str] | None:
    """一个结果文件是什么时候写的：(时间戳, 来历)。优先用文件自己记的 environment.date，没有就用修改时间。
    When a result file was written, as (timestamp, where that comes from): the environment.date
    the file records itself, else its modification time. None when neither can be read.

    两种来历的时间不能互相比较（记录的日期是运行开始时刻，修改时间是写完的时刻，文件还可能被复制过），
    所以调用方只比较来历相同的两个时间。
    Times of different origin are not compared with each other (the recorded date is the start
    of a run, the modification time the end of a write, and a file can have been copied), so the
    caller compares two times of the same origin only."""
    date = (
        (block or {}).get("environment", {}).get("date")
        if isinstance((block or {}).get("environment"), dict)
        else None
    )
    if isinstance(date, str):
        for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.datetime.strptime(date[:19], pattern).timestamp(), "date"
            except ValueError:
                continue
    try:
        return path.stat().st_mtime, "mtime"
    except OSError:
        return None


def older_than(a: tuple[float, str] | None, b: tuple[float, str] | None) -> bool:
    """a 是否明确地比 b 旧：两个时间来历相同，并且差得比 SAME_RUN_SLACK_S 多。
    Whether a is clearly older than b: both times have the same origin and lie further apart
    than SAME_RUN_SLACK_S."""
    return a is not None and b is not None and a[1] == b[1] and a[0] < b[0] - SAME_RUN_SLACK_S


def _recorded_date(block: dict[str, Any]) -> tuple[float, str] | None:
    """(时间戳, 文件里写的日期)；文件没有记录可读的日期时返回 None。
    (timestamp, the date as the file writes it); None when the file records no readable date."""
    environment = block.get("environment")
    date = environment.get("date") if isinstance(environment, dict) else None
    if not isinstance(date, str):
        return None
    for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.datetime.strptime(date[:19], pattern).timestamp(), date[:16]
        except ValueError:
            continue
    return None


def mixed_run_notices(named: Sequence[tuple[str, dict[str, Any]]]) -> list[dict[str, str]]:
    """数据集是不是由几次运行拼成的：共用的测量代码文件在各个结果文件里指纹不同时给一条通知，记录的
    开始时刻相差超过 MIXED_RUNS_SPAN_S 时再给一条。通知里写明是哪几个块、哪两个指纹（或日期）。
    Whether a data set is a mix of runs. One notice when the result files fingerprint a shared
    file of the measuring code (environment.code) differently, one when their recorded dates lie
    more than MIXED_RUNS_SPAN_S apart. Each names the blocks and the fingerprints (or dates), so
    that a reader knows which numbers came from which code and which run.

    `named` is [(name of the block as the page calls it, the block)]."""
    out: list[dict[str, str]] = []
    seen: dict[str, dict[str, list[str]]] = {}
    for name, block in named:
        environment = block.get("environment")
        code = environment.get("code") if isinstance(environment, dict) else None
        if not isinstance(code, dict):
            continue
        for file, sha in code.items():
            if isinstance(sha, str) and sha:
                seen.setdefault(str(file), {}).setdefault(sha, []).append(name)
    mixed = {file: hashes for file, hashes in sorted(seen.items()) if len(hashes) > 1}
    if mixed:

        def listed(joiner: str, between: str, files: str) -> str:
            return files.join(
                f"{file}: "
                + between.join(f"{sha[:8]} ({joiner.join(names)})" for sha, names in hashes.items())
                for file, hashes in mixed.items()
            )

        out.append(
            notice(
                "mixed-code",
                "warn",
                "The runs were measured with different versions of the code",
                f"The result files fingerprint {len(mixed)} shared "
                f"{'file' if len(mixed) == 1 else 'files'} of the measuring code differently: "
                f"{listed(', ', ' against ', '; ')}. Their numbers stand side by side on this "
                "page, but they were not measured with one version of the code.",
                "各次运行用的测量代码版本不同",
                f"各个结果文件给 {len(mixed)} 个共用的测量代码文件记下的指纹不同："
                f"{listed('、', ' 对 ', '；')}。这些数字在页面上并排出现，但不是用同一版代码测的。",
            )
        )
    dated = [(name, stamp) for name, stamp in ((n, _recorded_date(b)) for n, b in named) if stamp]
    if len(dated) >= 2:
        first = min(dated, key=lambda entry: entry[1][0])
        last = max(dated, key=lambda entry: entry[1][0])
        apart = last[1][0] - first[1][0]
        if apart > MIXED_RUNS_SPAN_S:
            hours = apart / 3600.0
            out.append(
                notice(
                    "mixed-dates",
                    "info",
                    "The runs were not measured in one go",
                    f"The recorded runs start {hours:.1f} h apart: {first[0]} at {first[1][1]}, "
                    f"{last[0]} at {last[1][1]}. The state of the machine (temperature, other "
                    "programs) can differ between them.",
                    "各次运行不是一口气测完的",
                    f"记录的各次运行的开始时刻相差 {hours:.1f} 小时：{first[0]} 在 {first[1][1]}，"
                    f"{last[0]} 在 {last[1][1]}。两次之间机器的状态（温度、别的程序）可能不同。",
                )
            )
    return out


def _fingerprint(block: dict[str, Any] | None, file: str) -> str | None:
    """一个结果文件给测量代码的某个文件记下的指纹；没有记录时返回 None。
    The fingerprint a result file records for one file of the measuring code
    (environment.code[file]); None when it records none."""
    environment = (block or {}).get("environment")
    code = environment.get("code") if isinstance(environment, dict) else None
    sha = code.get(file) if isinstance(code, dict) else None
    return sha if isinstance(sha, str) and sha else None


def adopt_set_point(demo1: dict[str, Any] | None, demo2: dict[str, Any] | None) -> bool:
    """demo1 没有记录恒温器的设定温度时，从 demo2 的 settings 抄过来并写明出处；返回是否抄了。
    Supply the set point of demo1's thermostat from demo2's settings, with its source; returns
    whether it did.

    demo1 的结果文件不记录设定温度，页面于是只能拿 ON 和 OFF 互相比，说不出两条路径离设定值多远。
    两个 demo 的温度都取自 cupo_common.TEMPERATURE_K，所以只在下面三条都成立时才抄：demo1 的 settings
    里没有 temperature_k；demo2 的 settings 里有一个有限的数；两个文件给 cupo_common.py 记下的指纹
    相同。指纹不同或者缺少时什么也不做：别的版本的模块可能用别的温度。抄的是设定值，不是测量值。
    A demo1 result file records no set point, so the page could only compare ON with OFF and
    never say how far both arms are from it. Both demos take their temperature from
    cupo_common.TEMPERATURE_K, so the value is copied only when all three hold: demo1's settings
    have no temperature_k; demo2's settings hold a finite number; both files fingerprint the same
    cupo_common.py. With a different or a missing fingerprint nothing is done: another version of
    the module can use another temperature. What is copied is a setting, never a measurement."""
    if demo1 is None or demo2 is None:
        return False
    settings = demo1.get("settings")
    if settings is None:
        settings = {}
    if not isinstance(settings, dict) or settings.get("temperature_k") is not None:
        return False
    source = demo2.get("settings")
    value = source.get("temperature_k") if isinstance(source, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    shared = _fingerprint(demo1, SHARED_MODULE)
    if shared is None or shared != _fingerprint(demo2, SHARED_MODULE):
        return False
    settings["temperature_k"] = value
    settings["temperature_k_source"] = SET_POINT_SOURCE
    demo1["settings"] = settings
    return True


def _is_simulated(block: dict[str, Any]) -> bool:
    environment = block.get("environment")
    return isinstance(environment, dict) and bool(environment.get("simulated"))


def collect(
    results_dir: Path, max_frames: int = MAX_FRAMES, data_dir: Path | None = None
) -> dict[str, Any] | None:
    """把结果目录读成页面的数据对象；一个结果文件都没有时返回 None。
    Read a results directory into the page's data object; None when no result file exists.

    `data_dir` is the project's data directory with the vendored structure files; with None the
    "structures" block is null and nothing is said about it."""
    demo1 = read_json(results_dir / DEMO1_JSON)
    demo2 = read_json(results_dir / DEMO2_JSON)
    legs = {
        name: block
        for name, block in ((n, read_json(results_dir / f)) for n, f in DEMO3_LEGS.items())
        if block is not None
    }
    legacy = read_json(results_dir / DEMO3_JSON)
    binding = read_json(results_dir / DEMO3_BINDING)
    notices: list[dict[str, str]] = []
    # 旧版 demo3 的单支文件：有新文件、或者它比 demo2 的结果旧时，它不属于这一次运行。
    # The one-leg file of an older demo3: with a per-leg file present, or when it is older than
    # demo2's result, it does not belong to the run on show.
    if legacy is not None:
        if legs:
            names = ", ".join(DEMO3_LEGS[n] for n in legs)
            notices.append(
                notice(
                    "legacy-fep-with-legs",
                    "info",
                    "Older FEP file left out",
                    f"{DEMO3_JSON} is still in the results directory. An older demo3 wrote it; the "
                    f"current one writes one file per leg ({names}), which this page shows. The "
                    "older file was not read.",
                    "没有读旧的 FEP 文件",
                    f"结果目录里还留着 {DEMO3_JSON}。它是旧版 demo3 写的；现在的 demo3 每一支写一个文件"
                    f"（{names}），页面显示的是这些。旧文件没有读。",
                )
            )
            legacy = None
        elif older_than(
            recorded_time(legacy, results_dir / DEMO3_JSON),
            recorded_time(demo2, results_dir / DEMO2_JSON),
        ):
            notices.append(
                notice(
                    "legacy-fep-stale",
                    "warn",
                    "Stale FEP file left out",
                    f"{DEMO3_JSON} is older than {DEMO2_JSON} in the same directory, so it comes "
                    "from an earlier run and was not read: this page shows no FEP result. The "
                    f"current demo3 writes {' and '.join(DEMO3_LEGS.values())}.",
                    "没有读过期的 FEP 文件",
                    f"{DEMO3_JSON} 比同一目录里的 {DEMO2_JSON} 旧，说明它来自更早的一次运行，所以没有读："
                    f"页面上没有 FEP 结果。现在的 demo3 写的是 {' 和 '.join(DEMO3_LEGS.values())}。",
                )
            )
            legacy = None
    # 结合自由能的汇总只在它引用的两支都在、并且不比它们旧时才带上。
    # The binding summary is kept only beside the legs it refers to, and only when it is not
    # older than one of them.
    binding_dropped = False
    if binding is not None:
        binding_time = recorded_time(binding, results_dir / DEMO3_BINDING)
        stale = [
            name
            for name, block in legs.items()
            if older_than(binding_time, recorded_time(block, results_dir / DEMO3_LEGS[name]))
        ]
        if not legs:
            notices.append(
                notice(
                    "binding-without-legs",
                    "warn",
                    "Binding summary left out",
                    f"{DEMO3_BINDING} is in the results directory without the result file of a leg, "
                    "so it was not read.",
                    "没有读结合自由能的汇总",
                    f"结果目录里有 {DEMO3_BINDING}，却没有任何一支的结果文件，所以没有读它。",
                )
            )
            binding, binding_dropped = None, True
        elif stale:
            notices.append(
                notice(
                    "binding-stale",
                    "warn",
                    "Stale binding summary left out",
                    f"{DEMO3_BINDING} is older than the result of the {' and the '.join(stale)} leg, "
                    "so it comes from an earlier run and was not read.",
                    "没有读过期的结合自由能汇总",
                    f"{DEMO3_BINDING} 比 {'、'.join(stale)} 这一支的结果旧，说明它来自更早的一次运行，"
                    "所以没有读。",
                )
            )
            binding, binding_dropped = None, True
    if demo1 is None and demo2 is None and legacy is None and not legs:
        return None

    # -- what is missing, unfinished or not a measurement
    for label, block, file in (("demo1", demo1, DEMO1_JSON), ("demo2", demo2, DEMO2_JSON)):
        if block is None:
            what = (
                "the comparison of the two trajectories"
                if label == "demo1"
                else "the throughput benchmark"
            )
            what_zh = "两条轨迹的对比" if label == "demo1" else "吞吐量基准测试"
            notices.append(
                notice(
                    f"{label}-missing",
                    "info",
                    f"No {label} result",
                    f"{file} is not in the results directory: {what} has no data on this page.",
                    f"没有 {label} 的结果",
                    f"结果目录里没有 {file}：页面上{what_zh}没有数据。",
                )
            )
    if not legs and legacy is None:
        notices.append(
            notice(
                "demo3-missing",
                "info",
                "No FEP result",
                f"Neither {' nor '.join(DEMO3_LEGS.values())} is in the results directory: the "
                "relative binding free energy has not been measured for this page.",
                "没有 FEP 的结果",
                f"结果目录里没有 {' 和 '.join(DEMO3_LEGS.values())}：这个页面还没有相对结合自由能的测量。",
            )
        )
    elif legs and len(legs) < len(DEMO3_LEGS):
        absent = [name for name in DEMO3_LEGS if name not in legs]
        notices.append(
            notice(
                "fep-leg-missing",
                "warn",
                "One FEP leg is missing",
                f"The {' and the '.join(absent)} leg has no result file "
                f"({', '.join(DEMO3_LEGS[n] for n in absent)}): the page shows the "
                f"{' and the '.join(legs)} leg alone, and no relative binding free energy, which "
                "needs both.",
                "缺 FEP 的一支",
                f"{'、'.join(absent)} 这一支没有结果文件（{', '.join(DEMO3_LEGS[n] for n in absent)}）："
                f"页面只显示 {'、'.join(legs)} 这一支；相对结合自由能需要两支，所以没有。",
            )
        )
    elif len(legs) == len(DEMO3_LEGS) and binding is None and not binding_dropped:
        notices.append(
            notice(
                "binding-missing",
                "warn",
                "No binding summary",
                f"Both legs have a result file but {DEMO3_BINDING} is not there: demo3 writes it "
                "only when both legs finished for an engine. The page shows the two legs and no "
                "relative binding free energy.",
                "没有结合自由能的汇总",
                f"两支都有结果文件，但没有 {DEMO3_BINDING}：demo3 只在两支都对某个引擎跑完时才写它。"
                "页面显示两支各自的结果，没有相对结合自由能。",
            )
        )
    for name, block in legs.items():
        stage = block.get("stage")
        if isinstance(stage, str) and stage != "complete":
            notices.append(
                notice(
                    f"fep-leg-incomplete-{name}",
                    "crit",
                    f"The {name} leg is not complete",
                    f'{DEMO3_LEGS[name]} was written at stage "{stage}", before demo3 finished this '
                    "leg: its numbers are partial.",
                    f"{name} 这一支没有跑完",
                    f'{DEMO3_LEGS[name]} 是在 "{stage}" 阶段写下的，demo3 还没有跑完这一支：它的数字是不完整的。',
                    restates=f"fep_legs.{name}.stage",
                )
            )
    incomplete = (demo2 or {}).get("incomplete")
    if incomplete:
        step = incomplete.get("last_step") if isinstance(incomplete, dict) else None
        after = f' after "{step}"' if step else ""
        after_zh = f'（最后完成的一步："{step}"）' if step else ""
        notices.append(
            notice(
                "demo2-incomplete",
                "crit",
                "The benchmark was interrupted",
                f"{DEMO2_JSON} is marked incomplete: demo2 was interrupted or aborted{after}. The "
                "systems it holds were measured; the ones after them were not.",
                "基准测试被中断了",
                f"{DEMO2_JSON} 带着未完成的标记：demo2 被中断或者异常退出了{after_zh}。"
                "文件里已有的体系是测过的，之后的体系没有测。",
                restates="md.incomplete",
            )
        )
    blocks = [block for block in (demo2, demo1, *legs.values(), legacy) if block is not None]
    # 一个数据集可以是几次运行拼成的：代码指纹或者日期对不上时说出来。
    # A data set can be a mix of runs: say so when the code fingerprints or the dates disagree.
    notices.extend(
        mixed_run_notices(
            [
                (name, block)
                for name, block in (
                    ("demo1", demo1),
                    ("demo2", demo2),
                    *((f"demo3 {leg}", block) for leg, block in legs.items()),
                    ("demo3", legacy),
                )
                if block is not None
            ]
        )
    )
    simulated = any(_is_simulated(block) for block in blocks)
    if simulated:
        notices.append(
            notice(
                "simulated",
                "crit",
                "Simulated run, not a measurement",
                "At least one result file is marked as simulated (environment.simulated): its "
                "numbers were generated without the plugin and say nothing about cuPotential.",
                "模拟运行，不是测量",
                "至少有一个结果文件带着模拟运行的标记（environment.simulated）：它的数字是在没有插件的"
                "情况下生成的，不能说明 cuPotential 的任何情况。",
                restates="simulated",
            )
        )

    # demo1 不记录恒温器的设定温度：和 demo2 用的是同一个 cupo_common.py 时，从 demo2 抄过来并写明出处。
    # demo1 records no set point of its thermostat: taken from demo2, with its source, when both
    # ran from the same cupo_common.py.
    adopt_set_point(demo1, demo2)
    if demo1 is not None:
        series = {arm: read_series(results_dir / name) for arm, name in DEMO1_CSV.items()}
        demo1["series"] = {arm: data for arm, data in series.items() if data is not None}
    # -- the frames: thinned by whole frames, then analysed (C-alpha RMSD and RMSF)
    frames = read_frames(results_dir / DEMO1_FRAMES, max_frames)
    if frames is None:
        if (results_dir / DEMO1_FRAMES).is_file():
            notices.append(
                notice(
                    "frames-unusable",
                    "warn",
                    "Trajectory frames left out",
                    f"{DEMO1_FRAMES} holds no arm whose frames have the expected shape: the page "
                    "has no trajectory to play.",
                    "没有带上轨迹的帧",
                    f"{DEMO1_FRAMES} 里没有一条路径的帧符合预期的形状：页面上没有可播放的轨迹。",
                )
            )
        elif demo1 is not None:
            notices.append(
                notice(
                    "frames-missing",
                    "info",
                    "No trajectory frames",
                    f"{DEMO1_FRAMES} is not in the results directory: the page has the numbers of "
                    "demo1 and no trajectory to play.",
                    "没有轨迹的帧",
                    f"结果目录里没有 {DEMO1_FRAMES}：页面有 demo1 的数字，但没有可播放的轨迹。",
                )
            )
    else:
        absent = [arm for arm in DEMO1_CSV if arm not in frames["arms"]]
        if absent:
            notices.append(
                notice(
                    "frames-arm-missing",
                    "warn",
                    "Frames of one arm are missing",
                    f"{DEMO1_FRAMES} has no usable frames of the {' and '.join(absent).upper()} "
                    "arm: the trajectory view shows one engine only.",
                    "缺一条路径的帧",
                    f"{DEMO1_FRAMES} 里没有 {'、'.join(absent).upper()} 这条路径可用的帧：轨迹视图只显示一个引擎。",
                )
            )
        try:
            analyse_frames(frames)
        except Exception as err:  # noqa: BLE001  (the analysis must never stop the collection)
            print(f"collect_results: frames not analysed: {err}", file=sys.stderr)
    # -- the structures of the 3D views
    structures = (
        build_structures(data_dir, demo1, demo2, legs, binding, notices) if data_dir else None
    )

    # 页面顶部的"测量环境"取 demo2 的（标题数字来自它），没有就依次取 demo1、demo3；每个块仍保留自己的。
    # The page header shows demo2's environment (the headline comes from it), falling back to
    # demo1 and then demo3; every block keeps its own as well.
    environment = next(
        (b["environment"] for b in blocks if isinstance(b.get("environment"), dict)), None
    )
    data = {
        "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "measured",
        "results_dir": results_dir.name,  # 只记目录名，不把本机路径带进页面 / the name only: no local path goes into the page
        "simulated": simulated,
        "environment": environment,
        "md_validation": demo1,
        "md": demo2,
        "fep": legacy,
        "fep_legs": legs or None,
        "fep_binding": binding,
        "notices": notices,
    }
    # 配体的 2D 图是一份 SVG 文档：标签名和属性不能被"屏蔽用户名"误伤，所以它只做家目录 -> "~" 这一步，
    # 不做按单词屏蔽的第二步（RDKit 画的图里本来也不会有路径）。
    # The 2D depiction of a ligand is an SVG document. Its tags and attributes must not be hit by
    # the masking of user names as words, so it only gets the home directory -> "~" step (a
    # drawing made by RDKit holds no path in the first place).
    drawings: dict[str, Any] = {}
    for key in ("ligand_a", "ligand_b"):
        ligand = (
            ((binding or {}).get("edge") or {}).get(key)
            if isinstance((binding or {}).get("edge"), dict)
            else None
        )
        if isinstance(ligand, dict) and "svg" in ligand:
            drawings[key] = ligand.pop("svg")
    # 所有的块放在一起处理：在一个块的路径里见过的用户名，在另一个块的文字里也会被屏蔽。
    # All blocks are scrubbed together: a user name seen in a path of one block is masked in the
    # text of the others as well.
    scrubbed, names = scrub(data, local_user_names())
    left = remaining_user_names(scrubbed, names)
    if left:  # cannot happen by construction; said aloud rather than assumed
        print(
            f"collect_results: WARNING: {len(left)} user name(s) are still in the output",
            file=sys.stderr,
        )
    for key, drawing in drawings.items():
        scrubbed["fep_binding"]["edge"][key]["svg"] = (
            scrub_text(drawing) if isinstance(drawing, str) else drawing
        )
    # 帧和结构在屏蔽用户名之后才放进去：base64 里碰巧出现的 "/home/..." 不是路径，一个字符都不能改；
    # 结构是本脚本自己写的 PDB 文本，里面没有路径。
    # The frames and the structures go in after the scrubbing: a "/home/..." that happens to turn
    # up inside base64 is not a path, and not one character of it may change; the structures are
    # PDB text this script wrote itself, with no path in it.
    scrubbed["frames"] = frames
    scrubbed["structures"] = structures
    return scrubbed


def write_atomic(path: Path, data: dict[str, Any]) -> None:
    """先写临时文件再替换，打包器不会读到写了一半的文件。 / Write a temporary file, then replace: the bundler never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    # On Windows the replace fails while another program holds the old file open (a bundler or a
    # dev server reading it): wait for it instead of giving up, ten seconds at most.
    for attempt in range(40):
        try:
            temporary.replace(path)
            return
        except OSError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def main(argv: list[str] | None = None) -> int:
    """命令行入口；返回退出码。 / Command-line entry point; returns the exit code."""
    for stream in (
        sys.stdout,
        sys.stderr,
    ):  # the notices are bilingual; a cp1252 console must not crash on them
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass
    parser = argparse.ArgumentParser(
        description="Collect demo1/demo2/demo3 results and the 3D structures for the ON vs OFF page."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_RESULTS,
        help="directory holding the demo result files (default: ../../results relative to the dashboard)",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output JSON (default: src/data/results.json)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=MAX_FRAMES,
        help=f"most frames per arm taken from {DEMO1_FRAMES} (default: {MAX_FRAMES}; "
        "more are thinned evenly)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="the project's data directory with the vendored structures (default: ../../data)",
    )
    parser.add_argument(
        "--no-structures",
        action="store_true",
        help='write "structures": null (a page without 3D structures, about 2 MB smaller)',
    )
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    data_dir = None if args.no_structures else args.data_dir.resolve()
    data = collect(results_dir, args.max_frames, data_dir)
    if data is None:
        print(
            f"collect_results: no result file in {results_dir} that belongs to a run "
            f"(looked for {DEMO1_JSON}, {DEMO2_JSON}, {', '.join(DEMO3_LEGS.values())}, "
            f"{DEMO3_JSON}); nothing written",
            file=sys.stderr,
        )
        return EXIT_NO_RESULTS
    write_atomic(args.out, data)
    legs = data["fep_legs"] or {}
    found = ", ".join(
        [
            f"{label}: {'yes' if data[key] is not None else 'missing'}"
            for label, key in (
                ("demo1", "md_validation"),
                ("demo1 frames", "frames"),
                ("demo2", "md"),
            )
        ]
        + [
            "demo3: "
            + (
                " + ".join(sorted(legs)) + " leg"
                if legs
                else "the one-leg file of an older demo3"
                if data["fep"] is not None
                else "missing"
            ),
            f"demo3 binding summary: {'yes' if data['fep_binding'] is not None else 'missing'}",
        ]
    )
    for entry in data["notices"]:
        print(f"collect_results: NOTE [{entry['kind']}] {entry['text']}")
    demo1_settings = (data["md_validation"] or {}).get("settings") or {}
    if demo1_settings.get("temperature_k_source") == SET_POINT_SOURCE:
        print(
            f"collect_results: demo1 records no set point of its thermostat; "
            f"{demo1_settings['temperature_k']} K taken from demo2's settings "
            f"(both files fingerprint the same {SHARED_MODULE})"
        )
    frames = data["frames"] or {}
    for name, arm in (frames.get("arms") or {}).items():
        analysed = "C-alpha RMSD and RMSF added" if "rmsd_ca_A" in arm else "not analysed"
        print(
            f"collect_results: frames of {name}: {arm['n_frames']} of {arm['n_frames_in_file']} "
            f"in the file, {arm['n_atoms']} atoms, {analysed}"
        )
    structures = data["structures"] or {}
    for name, entry in (structures.get("targets") or {}).items():
        moved = entry.get("periodic_images_moved")
        print(
            f"collect_results: structure {name}: {entry['n_atoms']} heavy atoms, "
            f"{entry['n_residues']} residues, {entry['n_chains']} chain(s)"
            + (
                f", chain(s) {', '.join(moved)} moved to the image beside the largest"
                if moved
                else ""
            )
        )
    site = structures.get("tyk2_site")
    if site:
        ligand = site["ligand_a"] + (f" -> {site['ligand_b']}" if site["ligand_b"] else "")
        print(
            f"collect_results: binding site: {site['n_atoms_protein']} protein heavy atoms, ligand "
            f"{ligand} ({site['n_core']} core, {site['n_only_a']} only A, {site['n_only_b']} only "
            f"B), {len(site['pocket_residues'])} pocket residues"
        )
    print(
        f"collect_results: {results_dir} -> {args.out}  ({found}; {args.out.stat().st_size} bytes)"
        f"{'  [SIMULATED RUN]' if data['simulated'] else ''}"
    )
    print(
        'collect_results: home directories in recorded command lines and paths were written as "~"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
