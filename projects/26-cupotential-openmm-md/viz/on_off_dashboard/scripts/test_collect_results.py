#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
test_collect_results.py -- collect_results.py 和 make_sample.py 的自测（只用标准库，不碰 GPU）
                           Self-test of collect_results.py and make_sample.py (standard library
                           only, no GPU)
=====================================================================================

[中文]
检查这些事：
  1. 结果文件里记录的命令行和路径中的家目录会被换成 "~"，页面里不会带上任何用户名（包括运行脚本的
     账户名）；不是家目录的路径原样保留；配体的 SVG 不会被按单词屏蔽误伤。
  2. 非有限浮点数换成 null、缺文件给 null 块。
  3. demo1_frames.json 的帧：每条路径默认至多 60 帧，抽稀只整帧地取，一个坐标都不改；schema 2 的原子名、
     残基和链原样到达页面；C-alpha 的 RMSD / RMSF 对已知答案的合成轨迹是对的（刚体运动给 0，均匀
     放大 ε 倍给 ε 乘以回转半径）。
  4. 结构：PDB 的读法（水、离子、封端、氢、多构象、插入码、没有链号、没有元素列、多模型）、周期映像、
     以质心为原点、TER / END、杂化配体（LIG / LGA / LGB、唯一的原子名、CONECT、映射的下标换算）、
     口袋残基、SDF。
  5. 提示：旧文件、过期文件、缺一支、缺汇总、demo2 没跑完、模拟运行、缺 demo3、缺帧，中英文都有。
  6. make_sample.py 的合成样例是确定的、标明是样例，形状和收集器的输出相同（11 个体系两组、两支、汇总、
     一个有螺旋和发夹的小蛋白的帧、几个靶点的结构和一个带杂化配体的口袋）；ON 的 ns/day 在每个
     体系里都更高，频率、功率、利用率、显存和力误差的方向在 11 个体系里各占一半左右，互不相随。
  7. 如果环境变量 CUPO_IT_RESULTS 指向一个放着集成运行（弱数据）结果的目录，并且项目的 data/ 在，
     就在它们上面跑一遍收集器；否则跳过。
  8. demo1 没有记录恒温器的设定温度时，只在两个文件给 cupo_common.py 记下的指纹相同时才从 demo2 抄过来，
     并写明出处；指纹不同、缺少，或者 demo1 自己有记录时不动。
项目的 pytest 不收集 viz/ 下的文件（pytest.ini 的 norecursedirs），所以本文件既可以用 pytest 跑，
也可以直接运行。

[English]
What is checked:
  1. home directories in the command lines and paths recorded by the result files become "~",
     and no user name reaches the page (the name of the account that runs the script included);
     paths that are not a home directory are left as they are; the SVG of a ligand is not hit by
     the masking of names as words;
  2. non-finite floats become null, a missing file gives a null block;
  3. the frames of demo1_frames.json: at most 60 per arm by default, thinning copies whole
     frames and changes no coordinate; the atom names, residues and chains of schema 2 reach the
     page; the C-alpha RMSD / RMSF are right on synthetic trajectories with a known answer (a
     rigid motion gives 0, a uniform expansion by eps gives eps times the radius of gyration);
  4. structures: reading PDB (water, ions, caps, hydrogens, alternate locations, insertion codes,
     no chain id, no element column, several models), periodic images, centring, TER / END, the
     hybrid ligand (LIG / LGA / LGB, unique atom names, CONECT, the index translation of the
     mapping), pocket residues, SDF;
  5. notices: a legacy file, a stale file, a missing leg, a missing summary, an interrupted demo2,
     a simulated run, no demo3, no frames, each in English and Chinese;
  6. the synthetic sample of make_sample.py is deterministic, says that it is a sample, and has
     the shape of the collector's output (eleven systems in two groups, both legs, the summary,
     frames of a small protein with a helix and a hairpin, structures for a few targets and a
     site with a hybrid ligand); ON runs more ns/day than OFF in every system, while
     clock, power, utilisation, memory and force error point each way in about half of the
     eleven systems and do not move together;
  7. when the environment variable CUPO_IT_RESULTS names a folder with integration runs (weak
     data) and the project's data/ exists, the collector is run on them; skipped otherwise;
  8. a demo1 that records no set point of its thermostat gets it from demo2, with its source,
     only when both files fingerprint the same cupo_common.py; with a different or a missing
     fingerprint, or when demo1 records its own, nothing is copied.
The project's pytest run does not collect files under viz/ (norecursedirs in pytest.ini), so
this file runs under pytest as well as on its own.

运行 / run:
    python3 scripts/test_collect_results.py          # 直接运行 / directly
    python3 -m pytest scripts/test_collect_results.py -q
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import collect_results as cr  # noqa: E402  (the path line above has to come first)
import make_sample as ms  # noqa: E402

USER = "alice"

# 家目录的各种写法 -> 期望的结果 / spellings of a home directory -> the expected result
HOME_CASES: dict[str, str] = {
    "demo2_md_on_off.py --repeats 2 --out /home/alice/cupo_logs/it": "demo2_md_on_off.py --repeats 2 --out ~/cupo_logs/it",
    "/home/alice": "~",
    "--out=/home/alice/x --csv /home/alice/y": "--out=~/x --csv ~/y",
    "/Users/alice/miniconda3/envs/cupotential/bin/python": "~/miniconda3/envs/cupotential/bin/python",
    "/mnt/c/Users/alice/coding/results": "~/coding/results",
    "C:\\Users\\alice\\AppData\\Local\\Temp\\out.json": "~\\AppData\\Local\\Temp\\out.json",
    "C:/Users/alice/results": "~/results",
    "/root/cupo_logs/it": "~/cupo_logs/it",
    'File "/home/alice/a.py", line 3, in main': 'File "~/a.py", line 3, in main',
}

# 不是家目录，必须原样保留 / not a home directory: must come through unchanged
UNTOUCHED = [
    "bash in_env.sh python demo2_md_on_off.py --systems benzene:3.2,water:4.0",
    "/opt/home/alice/data",
    "/homework/alice",
    "/mnt/c/work/projects/26-cupotential-openmm-md",
    "nv.NonbondedForce (C2 Prolate splitting)",
    "minimised and equilibrated on stock OpenMM (NPT, 2 fs), shared by both arms",
    "/rootfs/x",
]

# The integration runs on weak data: a results folder named by the environment variable
# CUPO_IT_RESULTS (there is no default: such runs exist only where somebody made them).
IT_RESULTS = Path(os.environ["CUPO_IT_RESULTS"]) if os.environ.get("CUPO_IT_RESULTS") else None


# ---- 1. user names ------------------------------------------------------------------------------


def test_home_directories_become_tilde() -> None:
    """每一种家目录写法都换成 "~"。 / Every spelling of a home directory becomes "~"."""
    for text, expected in HOME_CASES.items():
        assert cr.scrub_text(text) == expected, text


def test_other_text_is_left_alone() -> None:
    """不是家目录的文字不动。 / Text that holds no home directory is not touched."""
    for text in UNTOUCHED:
        assert cr.scrub_text(text) == text, text


def test_scrub_walks_nested_data_and_keeps_numbers() -> None:
    """递归处理 dict / list，数字、布尔值和键名不动。 / Nested data is walked; numbers, booleans and keys stay."""
    data = {
        "environment": {"command": "demo1.py --out /home/alice/logs", "python": "3.12.16"},
        "settings": {"repeats": 2, "quick": False, "reproduce": "x --out /home/alice/r"},
        "/home/alice/as-a-key": [1.5, None, "/home/alice/in/a/list"],
    }
    out, names = cr.scrub(data)
    assert out["environment"] == {"command": "demo1.py --out ~/logs", "python": "3.12.16"}
    assert out["settings"] == {"repeats": 2, "quick": False, "reproduce": "x --out ~/r"}
    assert out["/home/alice/as-a-key"] == [1.5, None, "~/in/a/list"]
    assert names == {USER}


def test_user_name_outside_a_path_is_masked() -> None:
    """路径之外再出现的同一个用户名也不留。 / The same user name outside a path does not survive either."""
    data = {
        "command": "x --out /home/alice/y",
        "note": "conda env of alice; malice and alice2 are other words",
    }
    out, _ = cr.scrub(data)
    assert out["note"] == "conda env of <user>; malice and alice2 are other words"


def test_generic_account_names_are_not_masked_as_words() -> None:
    """root 这类通用账户名只在路径里替换，不当作用户名去屏蔽普通文字。
    Generic account names such as root are replaced in paths only, never masked as words."""
    out, names = cr.scrub({"a": "/root/x", "b": "the square root of the mean"})
    assert out == {"a": "~/x", "b": "the square root of the mean"}
    assert names == set()


def test_the_account_that_runs_the_script_is_masked_too() -> None:
    """A name given from outside (the login name) is masked as a word although no path shows it;
    generic and very short names are not."""
    out, names = cr.scrub({"host": "built on bob-laptop by bob", "n": 3}, ["bob", "ab", "root"])
    assert out == {"host": "built on <user>-laptop by <user>", "n": 3}
    assert names == {"bob"}
    assert cr.remaining_user_names(out, names) == []
    assert cr.remaining_user_names({"x": ["seen by bob"]}, ["bob"]) == ["bob"]
    assert all(len(name) >= 3 for name in cr.local_user_names())


def test_collect_carries_no_user_name_and_keeps_old_behaviour() -> None:
    """端到端：读一个结果目录，输出里没有用户名；NaN 变 null、缺的块是 null 的行为不变。
    End to end: a results directory goes in, no user name comes out; NaN still becomes null and a
    missing block is still null."""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / "results"
        results.mkdir()
        demo2 = {
            "kind": "md_on_off",
            "environment": {
                "command": "demo2_md_on_off.py --out /home/alice/cupo_logs/it",
                "simulated": False,
            },
            "settings": {
                "reproduce": "bash in_env.sh python demo2_md_on_off.py --out /home/alice/cupo_logs/it"
            },
            "systems": [{"name": "water", "runs": {"npt": {"speedup": float("nan")}}}],
        }
        # 旧文件里可能有裸的 NaN：json.dumps 默认就写成 NaN / an old file may hold a bare NaN
        (results / cr.DEMO2_JSON).write_text(json.dumps(demo2), encoding="utf-8")
        data = cr.collect(results)
    assert data is not None
    text = json.dumps(data, allow_nan=False)
    assert USER not in text
    assert data["md"]["environment"]["command"] == "demo2_md_on_off.py --out ~/cupo_logs/it"
    assert data["environment"]["command"] == "demo2_md_on_off.py --out ~/cupo_logs/it"
    assert data["md"]["systems"][0]["runs"]["npt"]["speedup"] is None
    assert data["md_validation"] is None and data["fep"] is None
    assert data["source"] == "measured" and data["simulated"] is False
    assert data["structures"] is None  # no data directory was given


# ---- 3. frames ----------------------------------------------------------------------------------


def _frames_file(n_frames: int, n_atoms: int = 3) -> dict:
    """一个符合契约 C 的小帧文件：第 f 帧第 a 个原子的坐标值是 (f, a, f + a)。
    A small frames file in the shape of part C: atom a of frame f holds the values (f, a, f + a)."""
    raw = b"".join(struct.pack("<3h", f, a, f + a) for f in range(n_frames) for a in range(n_atoms))
    arm = {
        "n_frames": n_frames,
        "n_atoms": n_atoms,
        "time_ps": [float(f + 1) for f in range(n_frames)],
        "box_nm": [[3.2, 3.2, 3.2 + 0.001 * f] for f in range(n_frames)],
        "encoding": "int16le-base64; coordinate = value / 32767 x box length",
        "xyz": base64.b64encode(raw).decode("ascii"),
    }
    return {
        "schema": 1,
        "selection": "solute atoms and water oxygens",
        "atoms": {"element": ["C", "H", "O"], "solute": [True, True, False]},
        "bonds_solute": [[0, 1]],
        "arms": {"off": arm, "on": dict(arm)},
    }


def _decode(arm: dict) -> list[tuple[int, ...]]:
    raw = base64.b64decode(arm["xyz"])
    return [struct.unpack_from("<3h", raw, i) for i in range(0, len(raw), 6)]


def test_thin_indices_keep_both_ends() -> None:
    """抽稀的下标等间隔、不重复，首尾两帧总在其中。 / Thinned indices are evenly spaced, unique, and hold both ends."""
    assert cr.thin_indices(5, 10) == [0, 1, 2, 3, 4]
    picked = cr.thin_indices(120, 72)
    assert len(picked) == 72 and picked[0] == 0 and picked[-1] == 119
    assert picked == sorted(set(picked))
    assert cr.thin_indices(120, 2) == [0, 119]


def test_frames_are_thinned_by_whole_frames() -> None:
    """抽稀后每一帧的字节与文件里那一帧完全相同，时间和盒长跟着走。
    After thinning every kept frame is byte for byte the frame of the file; times and box
    lengths follow."""
    source = _frames_file(10)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / cr.DEMO1_FRAMES
        path.write_text(json.dumps(source), encoding="utf-8")
        frames = cr.read_frames(path, max_frames=4)
        whole = cr.read_frames(path, max_frames=100)
    assert frames is not None and whole is not None
    arm = frames["arms"]["on"]
    assert arm["n_frames"] == 4 and arm["n_frames_in_file"] == 10 and arm["n_atoms"] == 3
    assert arm["time_ps"] == [1.0, 4.0, 7.0, 10.0]
    assert [round(box[2], 3) for box in arm["box_nm"]] == [3.2, 3.203, 3.206, 3.209]
    assert _decode(arm) == [(f, a, f + a) for f in (0, 3, 6, 9) for a in range(3)]
    # 不需要抽稀时 base64 原样返回 / without thinning the base64 comes back as it is
    assert whole["arms"]["off"]["xyz"] == source["arms"]["off"]["xyz"]
    assert whole["arms"]["off"]["n_frames_in_file"] == 10
    assert frames["bonds_solute"] == [[0, 1]] and frames["atoms"]["solute"] == [True, True, False]


def test_both_arms_are_thinned_to_sixty_frames_by_default() -> None:
    """A file with 120 frames per arm reaches the page with 60 per arm (the first and the last
    among them), and says how many the file had."""
    assert cr.MAX_FRAMES == 60
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        (results / cr.DEMO1_FRAMES).write_text(json.dumps(_frames_file(120)), encoding="utf-8")
        (results / cr.DEMO1_JSON).write_text(json.dumps({"n_atoms": 3}), encoding="utf-8")
        data = cr.collect(results)
    assert data is not None
    for arm in data["frames"]["arms"].values():
        assert arm["n_frames"] == 60 == len(arm["time_ps"]) == len(arm["box_nm"])
        assert arm["n_frames_in_file"] == 120
        assert arm["time_ps"][0] == 1.0 and arm["time_ps"][-1] == 120.0
        assert len(base64.b64decode(arm["xyz"])) == 60 * 3 * 6
        assert "rmsd_ca_A" not in arm  # schema 1 has no residues: nothing to analyse
    assert "rmsf_ca_A" not in data["frames"]


def test_broken_frames_are_dropped_not_fatal() -> None:
    """形状不对的帧块被丢掉；两条路径都不可用时整个帧块是 None，其余的块照常收集，并留下一条提示。
    A frame block of the wrong shape is left out; with no usable arm the frames are None, the
    other blocks are collected as usual, and a notice says so."""
    source = _frames_file(6)
    source["arms"]["on"]["xyz"] = source["arms"]["on"]["xyz"][:-8]  # 不是整帧 / not whole frames
    source["arms"]["off"]["time_ps"] = [1.0]  # 时间个数和帧数对不上 / times do not match the frames
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        (results / cr.DEMO1_FRAMES).write_text(json.dumps(source), encoding="utf-8")
        (results / cr.DEMO1_JSON).write_text(json.dumps({"n_atoms": 3}), encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            data = cr.collect(results)
    assert data is not None and data["frames"] is None
    assert data["md_validation"]["n_atoms"] == 3
    assert "frames-unusable" in _ids(data)


def test_frames_are_not_scrubbed() -> None:
    """base64 里碰巧出现的 "/home/alice/" 不是路径：帧数据一个字符都不改。
    A "/home/alice/" that happens to appear inside base64 is not a path: not one character of
    the frame data changes."""
    source = _frames_file(2, n_atoms=1)
    raw = base64.b64decode("+/home/alice/+/home/alice/++++++/root/+/")  # 30 bytes
    for arm in source["arms"].values():
        arm.update(n_atoms=len(raw) // 6 // 1, n_frames=1, time_ps=[1.0], box_nm=[[3.2] * 3])
        arm["xyz"] = base64.b64encode(raw).decode("ascii")
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        (results / cr.DEMO1_FRAMES).write_text(json.dumps(source), encoding="utf-8")
        demo1 = {"environment": {"command": "demo1_simple_md.py --out /home/alice/logs"}}
        (results / cr.DEMO1_JSON).write_text(json.dumps(demo1), encoding="utf-8")
        data = cr.collect(results)
    assert data is not None
    assert data["md_validation"]["environment"]["command"] == "demo1_simple_md.py --out ~/logs"
    assert data["frames"]["arms"]["off"]["xyz"] == source["arms"]["off"]["xyz"]
    assert "/home/alice/" in data["frames"]["arms"]["off"]["xyz"]


# ---- 3b. superposition, RMSD, RMSF ----------------------------------------------------------------

# Six points that span space (no symmetry that would make the best fit ambiguous), angstrom.
POINTS: list[cr.Vec] = [
    (0.0, 0.0, 0.0),
    (3.8, 0.0, 0.0),
    (5.1, 3.5, 0.4),
    (2.0, 5.9, 2.7),
    (-1.2, 4.1, 5.5),
    (0.7, 0.9, 7.6),
]


def _rotation(axis: tuple[float, float, float], degrees: float) -> list[list[float]]:
    """The rotation matrix about `axis` (Rodrigues)."""
    length = math.sqrt(sum(v * v for v in axis))
    x, y, z = (v / length for v in axis)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ]


def _moved(points: list[cr.Vec], matrix: list[list[float]], shift: cr.Vec) -> list[cr.Vec]:
    return [
        tuple(sum(matrix[i][k] * p[k] for k in range(3)) + shift[i] for i in range(3))  # type: ignore[misc]
        for p in points
    ]


def test_top_eigenvector_of_a_known_matrix() -> None:
    """[[2, 1], [1, 2]] has the eigenvalues 1 and 3; the eigenvector of 3 is (1, 1) / sqrt 2."""
    vector = cr.top_eigenvector([[2.0, 1.0], [1.0, 2.0]])
    assert abs(abs(vector[0]) - math.sqrt(0.5)) < 1e-12 and abs(vector[0] - vector[1]) < 1e-12
    diagonal = cr.top_eigenvector([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 2.0]])
    assert [abs(round(v, 12)) for v in diagonal] == [0.0, 1.0, 0.0]


def test_superposition_recovers_a_known_rigid_motion() -> None:
    """A copy that was turned and shifted is put back exactly: the rotation found is the inverse
    of the one applied, and the RMSD after the fit is zero."""
    turn = _rotation((1.0, -2.0, 0.5), 77.0)
    copy = _moved(POINTS, turn, (12.0, -7.5, 3.25))
    rotation, _, _ = cr.superpose(copy, POINTS)
    for i in range(3):
        for k in range(3):
            assert abs(rotation[i][k] - turn[k][i]) < 1e-9  # the transpose undoes the turn
    assert cr.rmsd(cr.fitted(copy, POINTS), POINTS) < 1e-9
    assert cr.rmsd(copy, POINTS) > 5.0  # and without the fit the two are far apart
    # a proper rotation, never a reflection: a mirror image cannot be superposed
    mirror = [(-x, y, z) for x, y, z in POINTS]
    assert cr.rmsd(cr.fitted(mirror, POINTS), POINTS) > 0.5


def test_rmsd_and_rmsf_have_the_known_answers() -> None:
    """Rigid motion: RMSD 0 and RMSF 0. A uniform expansion by eps about the centroid: the best
    fit is no rotation, so the RMSD is eps times the radius of gyration. One atom displaced by d
    in half the frames, about their mean: its RMSF tends to d / 2."""
    rigid = [
        _moved(POINTS, _rotation((0.3, 1.0, -0.2), 9.0 * f), (0.1 * f, 0.0, -0.2 * f))
        for f in range(6)
    ]
    distances, moved = cr.rmsd_series(rigid)
    assert max(distances) < 1e-9 and max(cr.rmsf(moved)) < 1e-9

    centre = cr.centroid(POINTS)
    gyration = math.sqrt(
        sum(sum((p[k] - centre[k]) ** 2 for k in range(3)) for p in POINTS) / len(POINTS)
    )
    eps = 0.03
    swollen = [tuple(centre[k] + (1 + eps) * (p[k] - centre[k]) for k in range(3)) for p in POINTS]
    distances, _ = cr.rmsd_series(
        [POINTS, _moved(swollen, _rotation((0, 0, 1), 40.0), (5.0, 5.0, 5.0))]
    )  # type: ignore[list-item]
    assert distances[0] == 0.0 and abs(distances[1] - eps * gyration) < 1e-9

    # many fixed atoms hold the fit in place; one extra atom jumps by 1 angstrom in every second frame
    lattice = [(4.0 * i, 4.0 * j, 4.0 * k) for i in range(4) for j in range(4) for k in range(4)]
    frames = [[*lattice, (1.5, 1.5, 1.5 + (f % 2))] for f in range(8)]
    fluctuation = cr.rmsf(cr.rmsd_series(frames)[1])
    assert abs(fluctuation[-1] - 0.5) < 0.02 and max(fluctuation[:-1]) < 0.02


def _protein_frames(n_frames: int = 5, box: float = 4.0) -> dict:
    """A schema-2 frames file: the backbone of four residues (N, CA, C, O) of chain A, residues
    11..14; frame f of the OFF arm is frame 0 turned and shifted (a rigid motion), the ON arm
    swells by 1 % per frame about its centroid."""
    base: list[cr.Vec] = []
    for r in range(4):
        base += [
            (10.0 + 3.6 * r, 12.0 + 1.1 * (r % 2), 15.0 + 0.9 * r * r),
            (11.3 + 3.6 * r, 12.6 + 1.3 * (r % 2), 15.4 + 0.9 * r * r),
            (12.4 + 3.6 * r, 11.7 + 1.0 * (r % 2), 15.9 + 0.9 * r * r),
            (12.5 + 3.6 * r, 10.5 + 1.2 * (r % 2), 15.7 + 0.9 * r * r),
        ]
    centre = cr.centroid(base)

    def pack(frames: list[list[cr.Vec]]) -> dict:
        raw = bytearray()
        for frame in frames:
            for point in frame:
                # angstrom -> nm -> fraction of the box -> int16
                raw += struct.pack("<3h", *(round(v / 10.0 / box * 32767) for v in point))
        return {
            "n_frames": len(frames),
            "n_atoms": len(base),
            "time_ps": [float(f + 1) for f in range(len(frames))],
            "box_nm": [[box] * 3 for _ in frames],
            "encoding": "int16le-base64; coordinate = value / 32767 x box length",
            "xyz": base64.b64encode(bytes(raw)).decode("ascii"),
        }

    off = [
        _moved(
            [tuple(p[k] - centre[k] for k in range(3)) for p in base],  # type: ignore[misc]
            _rotation((1.0, 0.4, -0.3), 6.0 * f),
            (centre[0] + 0.2 * f, centre[1], centre[2] - 0.1 * f),
        )
        for f in range(n_frames)
    ]
    on = [
        [tuple(centre[k] + (1 + 0.01 * f) * (p[k] - centre[k]) for k in range(3)) for p in base]
        for f in range(n_frames)
    ]
    n = len(base)
    return {
        "schema": 2,
        "selection": "non-water, non-ion heavy atoms",
        "atoms": {
            "element": ["N", "C", "C", "O"] * 4,
            "solute": [True] * n,
            "name": ["N", "CA", "C", "O"] * 4,
            "resname": [name for name in ("ALA", "GLY", "SER", "VAL") for _ in range(4)],
            "resid": [11 + r for r in range(4) for _ in range(4)],
            "chain": ["A"] * n,
        },
        "bonds_solute": [[0, 1], [1, 2], [2, 3]],
        "arms": {"off": pack(off), "on": pack(on)},  # type: ignore[arg-type]
    }


def test_frames_get_rmsd_and_rmsf_and_keep_their_atom_columns() -> None:
    """Through the collector: the names, residues and chains of schema 2 reach the page; the OFF
    arm (a rigid motion) has RMSD 0 to the precision of the int16 grid, the ON arm (1 % expansion
    per frame) the RMSD f x 0.01 x radius of gyration of its C-alpha atoms; keys are chain:resid."""
    source = _protein_frames()
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        (results / cr.DEMO1_FRAMES).write_text(json.dumps(source), encoding="utf-8")
        (results / cr.DEMO1_JSON).write_text(json.dumps({"n_atoms": 16}), encoding="utf-8")
        data = cr.collect(results)
    assert data is not None
    frames = data["frames"]
    assert frames["atoms"] == source["atoms"] and frames["bonds_solute"] == source["bonds_solute"]
    assert frames["arms"]["off"]["xyz"] == source["arms"]["off"]["xyz"]
    grid = 10.0 * 4.0 / 32767  # one int16 step in angstrom
    off, on = frames["arms"]["off"]["rmsd_ca_A"], frames["arms"]["on"]["rmsd_ca_A"]
    assert len(off) == len(on) == 5 and off[0] == on[0] == 0.0
    assert max(off) < 2 * grid
    ca = cr.decode_frames(source["arms"]["on"], [1, 5, 9, 13])[0]
    centre = cr.centroid(ca)
    gyration = math.sqrt(sum(sum((p[k] - centre[k]) ** 2 for k in range(3)) for p in ca) / 4)
    for f, value in enumerate(on):
        assert abs(value - 0.01 * f * gyration) < 2 * grid, (f, value)
    fluctuation = frames["rmsf_ca_A"]
    assert fluctuation["residue_keys"] == ["A:11", "A:12", "A:13", "A:14"]
    assert len(fluctuation["off"]) == len(fluctuation["on"]) == 4
    assert max(fluctuation["off"]) < 2 * grid < min(fluctuation["on"])
    assert "superposed" in fluctuation["method"]


def test_frames_without_residues_are_not_analysed() -> None:
    """Schema 1 (no atom names), fewer than three C-alpha atoms, or columns of unequal length:
    nothing is added and nothing fails."""
    assert cr.analyse_frames(_frames_file(4)) is False
    short = _protein_frames()
    short["atoms"]["name"] = ["N", "CB", "C", "O"] * 2 + ["N", "CA", "C", "O"] * 2
    assert cr.analyse_frames(short) is False and "rmsf_ca_A" not in short
    ragged = _protein_frames()
    ragged["atoms"]["chain"] = ["A"]
    assert cr.analyse_frames(ragged) is False
    one_arm = _protein_frames()
    one_arm["arms"]["on"]["box_nm"] = []  # no box: this arm cannot be decoded, the other still is
    assert cr.analyse_frames(one_arm) is True
    assert "rmsd_ca_A" in one_arm["arms"]["off"] and "rmsd_ca_A" not in one_arm["arms"]["on"]
    assert "on" not in one_arm["rmsf_ca_A"]


# ---- 4. structures ---------------------------------------------------------------------------------


def _atom(
    record: str,
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resid: int | str,
    xyz: tuple[float, float, float],
    element: str = "",
    altloc: str = " ",
    icode: str = " ",
) -> str:
    """One hand-made PDB record; an empty element leaves columns 77-78 blank."""
    padded = name if len(name) >= 4 else " " + name
    return "%-6s%5d %-4s%1s%3s %1s%4s%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % (
        record,
        serial,
        padded,
        altloc,
        resname,
        chain,
        resid,
        icode,
        xyz[0],
        xyz[1],
        xyz[2],
        1.0,
        0.0,
        element,
    )


def _residue(
    resname: str, chain: str, resid: int | str, x: float, first: int, **extra: str
) -> list[str]:
    """N, CA, C, O, CB and one hydrogen of a residue around x (angstrom), ATOM records."""
    spots = [("N", "N", 0.0), ("CA", "C", 1.4), ("C", "C", 2.6), ("O", "O", 2.9), ("CB", "C", 1.5)]
    lines = [
        _atom(
            "ATOM",
            first + i,
            name,
            resname,
            chain,
            resid,
            (x + dx, 1.0 * i, 0.5 * i),
            element,
            **extra,
        )
        for i, (name, element, dx) in enumerate(spots)
    ]
    lines.append(
        _atom("ATOM", first + 5, "HA", resname, chain, resid, (x + 1.4, 9.0, 9.0), "H", **extra)
    )
    return lines


def check_pdb(text: str, n_atoms: int, n_chains: int) -> list[dict]:
    """What every PDB text of the structures block must satisfy (src/mol/api.ts): a TITLE, ATOM
    then HETATM records in the standard columns with serial numbers 1, 2, ... and an element, a
    TER after every chain, CONECT only after the atoms, END as the last line, lines of at most 80
    characters, plain ASCII. Returns the parsed atoms."""
    assert text.isascii() and text.endswith("\nEND\n")
    lines = text.splitlines()
    assert lines[0].startswith("TITLE     ") and all(len(line) <= 80 for line in lines)
    n_title = 1
    while lines[n_title].startswith("TITLE"):  # a long title goes on in numbered continuations
        assert lines[n_title][:11] == "TITLE   %2d " % (n_title + 1)
        n_title += 1
    atoms = []
    ters = 0
    seen_conect = False
    for line in lines[n_title:-1]:
        record = line[:6]
        if record in ("ATOM  ", "HETATM"):
            assert not seen_conect
            atom = {
                "record": record.strip(),
                "serial": int(line[6:11]),
                "name": line[12:16].strip(),
                "resname": line[17:20].strip(),
                "chain": line[21],
                "resid": int(line[22:26]),
                "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                "element": line[76:78].strip(),
            }
            assert line[16] == " " and line[26] == " "  # no alternate location, no insertion code
            assert atom["serial"] == len(atoms) + 1 and atom["element"] and atom["name"]
            assert atom["element"] not in ("H", "D") or record == "HETATM"
            # a one-letter element starts its atom name in column 14, a two-letter one in 13
            assert (line[12] == " ") == (len(atom["element"]) == 1 and len(atom["name"]) < 4)
            assert record == "ATOM  " or not any(a["record"] == "ATOM" for a in atoms[len(atoms) :])
            atoms.append(atom)
        elif record.startswith("TER"):
            ters += 1
            assert atoms and atoms[-1]["record"] == "ATOM"
        elif record == "CONECT":
            seen_conect = True
            numbers = [int(line[i : i + 5]) for i in range(6, len(line), 5)]
            assert len(numbers) >= 2 and all(1 <= n <= len(atoms) for n in numbers)
        else:
            raise AssertionError(f"unexpected record {line!r}")
    assert len(atoms) == n_atoms and ters == n_chains
    hetero = [i for i, atom in enumerate(atoms) if atom["record"] == "HETATM"]
    assert not hetero or hetero == list(range(hetero[0], len(atoms)))  # hetero atoms come last
    return atoms


SOLVATED = [
    "REMARK   1 a hand-made file with everything the reader must cope with",
    "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1",
    _atom("HETATM", 1, "CH3", "ACE", "A", 1, (0.0, 0.0, 0.0), "C"),  # a cap: left out
    *_residue("ALA", "A", 2, 4.0, 2),
    # an alternate location of CA (the first stays) and a residue under a force-field name
    _atom("ATOM", 8, "CA", "HID", "A", 3, (9.4, 1.0, 0.5), "C", altloc="A"),
    _atom("ATOM", 9, "CA", "HID", "A", 3, (9.9, 1.0, 0.5), "C", altloc="B"),
    _atom("ATOM", 10, "N", "HID", "A", 3, (8.0, 0.0, 0.0), "N"),
    # no element column: the name decides (1HB is a hydrogen, CB a carbon, SD a sulfur)
    _atom("ATOM", 11, "1HB", "MET", "A", 4, (12.0, 9.0, 9.0)),
    _atom("ATOM", 12, "CB", "MET", "A", 4, (12.0, 1.0, 0.0)),
    _atom("ATOM", 13, "SD", "MET", "A", 4, (13.5, 2.0, 0.0)),
    # an insertion code that survived a renumbering: the number is unique, the code is dropped
    *_residue("GLY", "A", 5, 16.0, 14, icode="A"),
    _atom("HETATM", 20, "N", "NME", "A", 6, (20.0, 0.0, 0.0), "N"),  # a cap: left out
    "TER      21      NME A   6",
    # chain B sits one box edge away along y: the image beside chain A is at y - 50
    *_residue("SER", "B", 1, 6.0 + 0.0, 22)[:5],
    "ANISOU   22  N   SER B   1     7518  10026   6175    728   -144    994",
    "TER      27      SER B   1",
    _atom("HETATM", 28, "O", "HOH", "W", 1, (30.0, 30.0, 30.0), "O"),
    _atom("HETATM", 29, "H1", "HOH", "W", 1, (30.9, 30.0, 30.0), "H"),
    _atom("HETATM", 30, "NA", "NA", "W", 2, (35.0, 30.0, 30.0), "NA"),
    _atom("HETATM", 31, "C1", "LIG", "X", 1, (25.0, 25.0, 25.0), "C"),  # a ligand: left out
    "END",
]
for _index in range(22, 27):  # move chain B by one box edge along y
    _line = SOLVATED[SOLVATED.index("TER      21      NME A   6") + 1 + (_index - 22)]
    SOLVATED[SOLVATED.index(_line)] = (
        _line[:38] + "%8.3f" % (float(_line[38:46]) + 50.0) + _line[46:]
    )


def test_read_protein_keeps_heavy_atoms_of_amino_acids_only() -> None:
    """Water, ions, caps, ligands, hydrogens, second alternate locations and ANISOU records are
    left out; a force-field residue name is written as its parent; the element comes from the
    atom name where the file has no element column; an insertion code is dropped when the number
    is unique."""
    protein = cr.read_protein(SOLVATED)
    atoms = protein["atoms"]
    assert protein["n_atoms_file"] == 29  # every ATOM / HETATM record (ANISOU is not one)
    assert protein["box_A"] == [50.0, 50.0, 50.0] and protein["renumbered_chains"] == []
    assert [(a["resname"], a["resid"], a["name"], a["element"]) for a in atoms] == [
        *[
            ("ALA", 2, name, element)
            for name, element in zip("N CA C O CB".split(), "NCCOC", strict=True)
        ],
        ("HIS", 3, "CA", "C"),
        ("HIS", 3, "N", "N"),
        ("MET", 4, "CB", "C"),
        ("MET", 4, "SD", "S"),
        *[
            ("GLY", 5, name, element)
            for name, element in zip("N CA C O CB".split(), "NCCOC", strict=True)
        ],
        *[
            ("SER", 1, name, element)
            for name, element in zip("N CA C O CB".split(), "NCCOC", strict=True)
        ],
    ]
    assert atoms[5]["xyz"] == (9.4, 1.0, 0.5)  # the first alternate location
    assert [a["chain"] for a in atoms] == ["A"] * 14 + ["B"] * 5
    assert [a["run"] for a in atoms] == [0] * 14 + [1] * 5
    assert cr.chain_table(atoms) == [
        {"id": "A", "n_residues": 4, "first_resid": 2, "last_resid": 5},
        {"id": "B", "n_residues": 1, "first_resid": 1, "last_resid": 1},
    ]


def test_chains_without_an_id_get_letters_and_real_insertion_codes_renumber() -> None:
    """No chain id anywhere: A, B, ... after every TER (never L, the ligand's chain). Two
    residues that share a number (27 and 27A) cannot both be `chain:27`: that chain is numbered
    1, 2, ... and reported. Only the first model of a multi-model file is read; residue numbers
    above 9999 are OpenMM's hexadecimal."""
    lines = [
        "MODEL        1",
        *_residue("ALA", " ", 27, 0.0, 1),
        *_residue("GLY", " ", 27, 4.0, 7, icode="A"),
        *_residue("SER", " ", 28, 8.0, 13),
        "TER",
        *_residue("VAL", " ", 5, 20.0, 19),
        "TER",
        "ENDMDL",
        "MODEL        2",
        *_residue("ALA", " ", 27, 0.5, 1),
        "ENDMDL",
    ]
    protein = cr.read_protein(lines)
    atoms = protein["atoms"]
    assert protein["box_A"] is None and protein["n_atoms_file"] == 24
    assert protein["renumbered_chains"] == ["A"]
    assert [(a["chain"], a["resid"]) for a in atoms[::5]] == [
        ("A", 1),
        ("A", 2),
        ("A", 3),
        ("B", 5),
    ]
    assert cr._residue_number("  12") == 12 and cr._residue_number("A000") == 0xA000
    assert cr._residue_number("    ") is None
    many = cr.read_protein(
        [*_residue("ALA", "A", "A000", 0.0, 1), *_residue("GLY", "A", "A001", 4.0, 7)]
    )
    assert many["renumbered_chains"] == ["A"]  # 40960 does not fit the four columns
    assert [a["resid"] for a in many["atoms"][::5]] == [1, 2]
    letters = cr.read_protein(
        [line for i in range(14) for line in (*_residue("ALA", " ", 1, 5.0 * i, 1), "TER")]
    )
    assert [a["chain"] for a in letters["atoms"][::5]] == list("ABCDEFGHIJKMNO")


def test_target_structure_is_centred_whole_and_well_formed() -> None:
    """The entry of one target: counts, chains, the chain in another periodic image moved beside
    the largest one (by a whole box edge, so distances inside a chain do not change), the
    centroid at the origin, serial number = index + 1, a TER after every chain, END."""
    entry = cr.target_structure(SOLVATED, "TEST", "data/jacs_set/test/solvated.pdb.gz")
    assert entry is not None
    assert (entry["n_atoms_system"], entry["n_atoms"], entry["n_residues"], entry["n_chains"]) == (
        29,
        19,
        5,
        2,
    )
    assert entry["title"] == "TEST" and entry["source"] == "data/jacs_set/test/solvated.pdb.gz"
    assert entry["periodic_images_moved"] == {"B": [0, -1, 0]} and "renumbered_chains" not in entry
    atoms = check_pdb(entry["pdb"], n_atoms=19, n_chains=2)
    assert all(atom["record"] == "ATOM" for atom in atoms)
    for k in range(3):
        assert abs(sum(atom["xyz"][k] for atom in atoms) / len(atoms)) < 1e-3
    # chain B was written at y + 50; after the move its N is 2 angstrom in x from where chain A's
    # ALA N would be (x 6 against 4) and at the same y
    a_n, b_n = atoms[0]["xyz"], atoms[14]["xyz"]
    assert abs((b_n[0] - a_n[0]) - 2.0) < 2e-3 and abs(b_n[1] - a_n[1]) < 2e-3
    assert cr.target_structure(["REMARK only water", SOLVATED[-5]], "x", "y") is None
    assert "box_A" in entry and entry["box_A"] == [50.0, 50.0, 50.0]


def _ligand(
    elements: str, xyz0: tuple[float, float, float], bonds: list[tuple[int, int]], name: str
) -> dict:
    """A ligand as cr.ligand_from_binding returns it: atoms 1.5 angstrom apart along x."""
    return {
        "name": name,
        "atoms": [
            {"element": element, "xyz": (xyz0[0] + 1.5 * i, xyz0[1], xyz0[2])}
            for i, element in enumerate(elements.split())
        ],
        "bonds": bonds,
    }


def test_hybrid_ligand_has_three_groups_unique_names_and_all_bonds() -> None:
    """A: C C Cl H(only A) H; B: C C Cl H C(new) H(new). The mapping skips A's atom 3 and sends
    A's atom 4 to B's atom 3, as the real edge does (31 -> 30). Core atoms are LIG 1 at A's
    coordinates, A's atom 3 is LGA 2, B's atoms 4 and 5 are LGB 3; names are element + number;
    CONECT holds A's bonds and B's bonds to its new atoms, translated through the mapping."""
    lig_a = _ligand("C C Cl H H", (0.0, 0.0, 0.0), [(0, 1), (1, 2), (1, 3), (0, 4)], "a")
    lig_b = _ligand("C C Cl H C H", (0.1, 0.0, 0.0), [(0, 1), (1, 2), (0, 3), (1, 4), (4, 5)], "b")
    mapping = {0: 0, 1: 1, 2: 2, 4: 3}
    hybrid = cr.hybrid_ligand(lig_a, lig_b, mapping, first_serial=101)
    assert (hybrid["n_core"], hybrid["n_only_a"], hybrid["n_only_b"]) == (4, 1, 2)
    assert [(a["name"], a["group"], a["index_a"], a["index_b"]) for a in hybrid["atoms"]] == [
        ("C1", "LIG", 0, 0),
        ("C2", "LIG", 1, 1),
        ("CL1", "LIG", 2, 2),
        ("H1", "LGA", 3, None),
        ("H2", "LIG", 4, 3),
        ("C3", "LGB", None, 4),
        ("H3", "LGB", None, 5),
    ]
    records = hybrid["records"]
    assert all(line.startswith("HETATM") and line[21] == "L" for line in records)
    assert [(line[17:20], int(line[22:26]), int(line[6:11])) for line in records] == [
        ("LIG", 1, 101),
        ("LIG", 1, 102),
        ("LIG", 1, 103),
        ("LGA", 2, 104),
        ("LIG", 1, 105),
        ("LGB", 3, 106),
        ("LGB", 3, 107),
    ]
    assert records[2][12:16] == "CL1 " and records[0][12:16] == " C1 "  # the column of the name
    assert float(records[1][30:38]) == 1.5 and float(records[5][30:38]) == 6.1  # A's and B's own
    bonds = set()
    for line in hybrid["conect"]:
        numbers = [int(line[i : i + 5]) for i in range(6, len(line), 5)]
        bonds |= {tuple(sorted((numbers[0], other))) for other in numbers[1:]}
    # A's four bonds, then B's (1, 4) -> C2-C3 and (4, 5) -> C3-H3; B's (0, 3) is A's (0, 4)
    assert bonds == {(101, 102), (102, 103), (102, 104), (101, 105), (102, 106), (106, 107)}
    plain = cr.hybrid_ligand(lig_a, None, {}, first_serial=1)
    assert {a["group"] for a in plain["atoms"]} == {"LIG"} and plain["n_only_a"] == 0
    assert all(a["index_b"] is None for a in plain["atoms"])


def test_hybrid_ligand_refuses_a_mapping_that_does_not_fit() -> None:
    """Out of range, two atoms of A on one atom of B, or empty: ValueError, never a wrong picture."""
    lig = _ligand("C C", (0.0, 0.0, 0.0), [(0, 1)], "a")
    for mapping in ({0: 5}, {0: 0, 1: 0}, {}, {7: 0}):
        try:
            cr.hybrid_ligand(lig, lig, mapping, 1)
        except ValueError:
            continue
        raise AssertionError(f"mapping {mapping} was accepted")
    for block in (
        None,
        {"atoms": []},
        {"atoms": [{"element": "C"}]},
        {"atoms": [{"element": "C", "xyz_nm": [0, 0, 0]}], "bonds": [[0, 3]]},
    ):
        try:
            cr.ligand_from_binding(block)
        except ValueError:
            continue
        raise AssertionError(f"ligand block {block} was accepted")
    names = [cr._atom_name("C", n) for n in range(1, 5000)] + [
        cr._atom_name("Cl", n) for n in range(1, 1000)
    ]
    assert len(set(names)) == len(names) and max(map(len, names)) == 4
    assert cr._atom_name("C", 7) == "C7" and cr._atom_name("Cl", 12) == "CL12"
    assert cr._atom_name("C", 1000) == "CA00" and cr._atom_name("Cl", 100) == "CLA0"
    try:
        cr._atom_name("Cl", 99 + 26 * 36 + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("a name that cannot be unique was made up")


def test_a_long_title_goes_on_in_continuation_records() -> None:
    """A PDB line holds 80 columns: a short title is one TITLE record, a long one is broken
    between words into numbered continuations that give the title back when joined."""
    assert cr.title_records("MCL1") == ["TITLE     MCL1"]
    title = "TYK2 with the hybrid ligand ejm_31 -> ejm_42 (LIG core, LGA only in ejm_31, LGB only in ejm_42)"
    records = cr.title_records(title)
    assert len(records) == 2 and all(len(line) <= 80 for line in records)
    assert records[0].startswith("TITLE     TYK2 with") and records[1].startswith("TITLE    2 ")
    assert " ".join([records[0][10:], records[1][11:]]) == title


def test_pocket_residues_are_those_within_five_angstrom() -> None:
    """A residue is in the pocket when one of its atoms is within the cutoff of a ligand atom:
    4.9 angstrom is in, 5.1 is out; the order is that of the chain."""
    protein = [
        {"chain": "A", "resid": 10, "xyz": (0.0, 0.0, 9.0)},
        {"chain": "A", "resid": 10, "xyz": (0.0, 0.0, 4.9)},
        {"chain": "A", "resid": 11, "xyz": (0.0, 5.1, 0.0)},
        {"chain": "B", "resid": 3, "xyz": (3.0, 3.0, 2.0)},
    ]
    assert cr.pocket_residues(protein, [(0.0, 0.0, 0.0)]) == ["A:10", "B:3"]
    assert cr.pocket_residues(protein, [(0.0, 0.0, 0.0), (0.0, 9.0, 0.0)]) == [
        "A:10",
        "A:11",
        "B:3",
    ]
    assert cr.pocket_residues(protein, []) == []


def test_site_structure_puts_the_ligand_behind_the_protein() -> None:
    """The site: the protein in its own frame (not centred), TER, the ligand as HETATM of chain
    L with serial numbers that continue, CONECT, END; the pocket counts heavy atoms only."""
    # the ligand lies along x at y = 1, z = 1: within 5 angstrom of ALA 2 (x 4..7), away from SER
    lig_a = _ligand("C N H", (4.0, 1.0, 4.0), [(0, 1), (1, 2)], "one")
    lig_b = _ligand("C N C", (4.0, 1.0, 4.0), [(0, 1), (1, 2)], "two")
    site = cr.site_structure(SOLVATED, "data/p.pdb", "T", lig_a, lig_b, {0: 0, 1: 1}, "binding")
    assert site is not None
    atoms = check_pdb(site["pdb"], n_atoms=19 + 4, n_chains=2)
    assert atoms[0]["xyz"] == (4.0, 0.0, 0.0)  # as in the file: the frame of the ligand
    assert [(a["resname"], a["resid"], a["chain"], a["record"]) for a in atoms[19:]] == [
        ("LIG", 1, "L", "HETATM"),
        ("LIG", 1, "L", "HETATM"),
        ("LGA", 2, "L", "HETATM"),
        ("LGB", 3, "L", "HETATM"),
    ]
    assert (
        site["pdb"].count("\nCONECT") == 4
        and site["ligand_a"] == "one"
        and site["ligand_b"] == "two"
    )
    assert (site["n_core"], site["n_only_a"], site["n_only_b"], site["n_atoms_protein"]) == (
        2,
        1,
        1,
        19,
    )
    assert site["pocket_residues"] == ["A:2", "A:3"] and site["pocket_cutoff_A"] == 5.0
    assert [a["name"] for a in site["ligand_atoms"]] == ["C1", "N1", "H1", "C2"]
    assert "one -> two" in site["title"] and site["ligand_source"] == "binding"
    plain = cr.site_structure(SOLVATED, "data/p.pdb", "T", lig_a, None, {}, "sdf")
    assert plain is not None and plain["ligand_b"] is None and plain["n_only_a"] == 0
    assert cr.site_structure(["END"], "x", "T", lig_a, None, {}, "sdf") is None


SDF = """first
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    1.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    2.0000    3.0000 Cl  0  0  0  0  0  0  0  0  0  0  0  0
    0.4000    2.9000    3.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
M  END
>  <r_exp_dg>  (1)
-9.54

>  <ofe-name>  (1)
lig_one

$$$$
second
     RDKit          3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
broken
     RDKit          3D

  9  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
"""


def test_the_site_is_linked_to_the_target_with_the_same_sequence() -> None:
    """The protein of the site and a benchmark target are the same chain under two numberings
    when their residue names agree one for one and the numbers differ by a constant: the link
    carries that constant. A different residue, another length or a second chain: no link."""
    target = cr.target_structure(SOLVATED, "TGT", "x")
    assert target is not None
    assert cr.chain_sequences(target["pdb"]) == [
        ("A", [(2, "ALA"), (3, "HIS"), (4, "MET"), (5, "GLY")]),
        ("B", [(1, "SER")]),
    ]
    # chain A alone, numbered 100 higher (the crystal numbering against the benchmark's)
    chain_a = [
        line[:22] + "%4d" % (int(line[22:26]) + 100) + line[26:]
        for line in SOLVATED
        if line.startswith(("ATOM", "HETATM")) and line[21] == "A"
    ]
    ligand = _ligand("C N", (4.0, 1.0, 4.0), [(0, 1)], "one")
    site = cr.site_structure(chain_a, "p.pdb", "TGT", ligand, None, {}, "sdf")
    assert site is not None and site["pocket_residues"] == ["A:102", "A:103"]
    other = dict(target, pdb=target["pdb"].replace("MET", "LEU"))
    assert cr.same_chain(site["pdb"], {"tgt": target}) == {
        "target": "tgt",
        "chain": "A",
        "resid_offset": 100,
    }
    assert cr.same_chain(site["pdb"], {"other": other}) is None
    assert cr.same_chain(site["pdb"], {}) is None
    # several targets match: the one named like the site's target is taken
    both = {"aaa": target, "tgt": target}
    assert cr.same_chain(site["pdb"], both)["target"] == "aaa"
    assert cr.same_chain(site["pdb"], both, "TGT (crystal)")["target"] == "tgt"
    two_chains = cr.site_structure(SOLVATED, "p.pdb", "TGT", ligand, None, {}, "sdf")
    assert two_chains is not None and cr.same_chain(two_chains["pdb"], {"tgt": target}) is None


def test_read_sdf_takes_names_coordinates_and_bonds() -> None:
    """The dataset's name item wins over the title line; coordinates are angstrom; a record whose
    counts do not match its lines is skipped."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ligands.sdf"
        path.write_text(SDF, encoding="utf-8")
        molecules = cr.read_sdf(path)
    assert sorted(molecules) == ["lig_one", "second"]
    one = molecules["lig_one"]
    assert [a["element"] for a in one["atoms"]] == ["C", "Cl", "H"]
    assert one["atoms"][1]["xyz"] == (2.5, 2.0, 3.0) and one["bonds"] == [(0, 1), (0, 2)]
    assert one["data"]["r_exp_dg"] == "-9.54"


# ---- 5. which files belong to the run, and the notices -------------------------------------------


def test_ligand_block_is_carried_along() -> None:
    """demo3 的 ligand 块原样到达页面数据。 / The ligand block of demo3 reaches the page data unchanged."""
    ligand = {
        "atoms": [
            {"element": "C", "role": "core", "xyz_nm": [1.0, 2.0, 3.0]},
            {"element": "H", "role": "unique_old", "xyz_nm": [1.1, 2.0, 3.0]},
        ],
        "bonds": [[0, 1]],
    }
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        demo3 = {"kind": "fep_on_off", "stage": "complete", "ligand": ligand}
        (results / cr.DEMO3_JSON).write_text(json.dumps(demo3), encoding="utf-8")
        data = cr.collect(results)
    assert data is not None and data["fep"]["ligand"] == ligand and data["frames"] is None


def _write(folder: Path, name: str, data: dict) -> None:
    (folder / name).write_text(json.dumps(data), encoding="utf-8")


def _ids(data: dict) -> list[str]:
    return [entry["id"] for entry in data["notices"]]


def _leg(name: str, date: str = "2026-11-27 02:00:00", stage: str = "complete") -> dict:
    """一支的最小结果文件。 / A minimal result file of one leg."""
    return {
        "kind": "fep_on_off",
        "stage": stage,
        "leg": name,
        "contexts": "shared",
        "edge": "lig_one -> lig_two (%s leg)" % name,
        "environment": {"date": date, "command": "demo3_fep_on_off.py --out /home/alice/r"},
    }


def _binding(date: str = "2026-11-27 02:00:00") -> dict:
    """A minimal binding summary whose ligands sit beside ALA 2 of the SOLVATED protein."""

    def ligand(name: str, elements: str) -> dict:
        return {
            "name": name,
            "svg": '<svg xmlns="http://www.w3.org/2000/svg"><path d="M 1,2 L 3,4"/></svg>',
            "atoms": [
                {"element": element, "xyz_nm": [0.4 + 0.15 * i, 0.1, 0.4], "role": "core"}
                for i, element in enumerate(elements.split())
            ],
            "bonds": [[0, 1, 1.0], [1, 2, 1.0]],
        }

    return {
        "kind": "fep_binding",
        "environment": {"date": date},
        "edge": {
            "target": "T",
            "ligand_a": ligand("lig_one", "C N H"),
            "ligand_b": ligand("lig_two", "C N C"),
            "mapping": {"0": 0, "1": 1},
        },
        "engines": {"off": {"ddg_bind_kcal_mol": -0.3}},
    }


def test_per_leg_files_are_collected_and_the_legacy_file_is_left_out() -> None:
    """每一支一个文件时：两支和汇总都收进来，旧版的单支文件不读并留下提示；配体的 SVG 原样带上。
    With one file per leg: both legs and the summary are collected, the one-leg file of an older
    demo3 is not read and a notice says so; the SVG of a ligand comes through as it is."""
    binding = _binding()
    svg = binding["edge"]["ligand_a"]["svg"]
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        for name, file in cr.DEMO3_LEGS.items():
            _write(results, file, _leg(name))
        _write(results, cr.DEMO3_BINDING, binding)
        _write(results, cr.DEMO3_JSON, {"kind": "fep_on_off", "stage": "sampling", "edge": "old"})
        data = cr.collect(results)
    assert data is not None
    assert sorted(data["fep_legs"]) == ["complex", "solvent"] and data["fep"] is None
    assert data["fep_legs"]["complex"]["environment"]["command"] == "demo3_fep_on_off.py --out ~/r"
    assert _ids(data) == ["legacy-fep-with-legs", "demo1-missing", "demo2-missing"]
    assert data["fep_binding"]["edge"]["ligand_a"]["svg"] == svg
    assert USER not in json.dumps(data)


def test_an_svg_keeps_its_markup_and_loses_a_home_directory() -> None:
    """The drawing of a ligand is markup: a user called "path" must not turn <path> into
    <<user>>. A home directory inside it still becomes "~"."""
    binding = _binding()
    binding["edge"]["ligand_a"]["svg"] = '<svg><path d="M 1,2"/><text>/home/path/x.png</text></svg>'
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        leg = _leg("complex")
        leg["environment"]["command"] = "demo3 --out /home/path/r"  # the account is called "path"
        _write(results, cr.DEMO3_LEGS["complex"], leg)
        _write(results, cr.DEMO3_LEGS["solvent"], _leg("solvent"))
        _write(results, cr.DEMO3_BINDING, binding)
        data = cr.collect(results)
    assert data is not None
    assert data["fep_legs"]["complex"]["environment"]["command"] == "demo3 --out ~/r"
    assert (
        data["fep_binding"]["edge"]["ligand_a"]["svg"]
        == '<svg><path d="M 1,2"/><text>~/x.png</text></svg>'
    )


def test_a_stale_legacy_file_is_left_out_and_a_current_one_is_kept() -> None:
    """旧版的单支文件比 demo2 的结果旧：不读，留下提示；和 demo2 同一次运行（或者没有 demo2）：照常读。
    A one-leg file older than demo2's result is not read and a notice says so; one from the same
    run as demo2 (or without any demo2 file) is read as before."""
    legacy = {
        "kind": "fep_on_off",
        "stage": "complete",
        "environment": {"date": "2000-01-01 00:30:00"},
    }
    for demo2_date, kept in (
        ("2026-11-27 01:00:00", False),
        ("2000-01-01 00:00:00", True),
        (None, True),
    ):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            _write(results, cr.DEMO3_JSON, legacy)
            if demo2_date:
                _write(
                    results,
                    cr.DEMO2_JSON,
                    {"kind": "md_on_off", "environment": {"date": demo2_date}},
                )
            data = cr.collect(results)
        assert data is not None
        assert (data["fep"] is not None) is kept, demo2_date
        assert ("legacy-fep-stale" in _ids(data)) is (not kept), demo2_date
        assert ("demo3-missing" in _ids(data)) is (not kept), demo2_date
        assert data["fep_legs"] is None and data["fep_binding"] is None


def test_a_binding_summary_needs_its_legs_and_must_not_be_older() -> None:
    """汇总没有任何一支、或者比它引用的一支旧时不读，并留下提示。
    A binding summary without a leg, or older than a leg it refers to, is not read; a notice says so."""
    binding = {"kind": "fep_binding", "environment": {"date": "2026-11-26 10:00:00"}}
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        _write(results, cr.DEMO3_BINDING, binding)
        assert (
            cr.collect(results) is None
        )  # 只有汇总：没有属于一次运行的结果 / the summary alone is no result
        _write(results, cr.DEMO3_LEGS["solvent"], _leg("solvent", "2026-11-27 02:00:00"))
        data = cr.collect(results)
    assert data is not None and data["fep_binding"] is None
    assert "binding-stale" in _ids(data) and "fep-leg-missing" in _ids(data)
    assert "binding-missing" not in _ids(data)  # said once, by the notice that names the reason


def test_notices_announce_what_the_page_must_say() -> None:
    """One leg missing; both legs without the summary; a leg that did not finish; demo2
    interrupted; a simulated run; no FEP at all; no frames. Every notice has an id, a kind, and a
    head and a text in English and in Chinese."""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder)
        demo2 = {
            "kind": "md_on_off",
            "environment": {"date": "2026-11-27 01:00:00", "simulated": True},
            "incomplete": {"last_step": "system 3 of 11: thrombin", "note": "interrupted"},
            "systems": [],
        }
        _write(results, cr.DEMO2_JSON, demo2)
        _write(results, cr.DEMO1_JSON, {"n_atoms": 3})
        only_demo12 = cr.collect(results)
        _write(results, cr.DEMO3_LEGS["complex"], _leg("complex", stage="sampling"))
        one_leg = cr.collect(results)
        _write(results, cr.DEMO3_LEGS["solvent"], _leg("solvent"))
        two_legs = cr.collect(results)
        _write(results, cr.DEMO3_BINDING, _binding())
        complete = cr.collect(results)
    assert only_demo12 and one_leg and two_legs and complete
    assert _ids(only_demo12) == ["demo3-missing", "demo2-incomplete", "simulated", "frames-missing"]
    assert only_demo12["simulated"] is True
    assert _ids(one_leg) == [
        "fep-leg-missing",
        "fep-leg-incomplete-complex",
        "demo2-incomplete",
        "simulated",
        "frames-missing",
    ]
    assert "binding-missing" in _ids(two_legs) and "fep-leg-missing" not in _ids(two_legs)
    assert "binding-missing" not in _ids(complete) and complete["fep_binding"] is not None
    text = {entry["id"]: entry for entry in one_leg["notices"]}
    assert (
        "solvent" in text["fep-leg-missing"]["text"]
        and cr.DEMO3_LEGS["solvent"] in text["fep-leg-missing"]["text"]
    )
    assert (
        "thrombin" in text["demo2-incomplete"]["text"]
        and "thrombin" in text["demo2-incomplete"]["text_zh"]
    )
    assert '"sampling"' in text["fep-leg-incomplete-complex"]["text"]
    # a notice that puts a field of the data into words says which, so the page shows it once
    assert text["fep-leg-incomplete-complex"]["restates"] == "fep_legs.complex.stage"
    assert text["demo2-incomplete"]["restates"] == "md.incomplete"
    assert text["simulated"]["restates"] == "simulated"
    assert {text[i]["kind"] for i in ("demo2-incomplete", "simulated")} == {"crit"}
    assert "restates" not in text["fep-leg-missing"] and text["fep-leg-missing"]["kind"] == "warn"
    for data in (only_demo12, one_leg, two_legs, complete):
        for entry in data["notices"]:
            assert set(entry) - {"restates"} == {"id", "kind", "head", "text", "head_zh", "text_zh"}
            assert entry["kind"] in ("info", "warn", "crit") and all(entry.values())
            assert re.search("[\u4e00-\u9fff]", entry["text_zh"]) and re.search(
                "[\u4e00-\u9fff]", entry["head_zh"]
            )
            assert not re.search("[\u4e00-\u9fff]", entry["text"] + entry["head"])
        ids = _ids(data)
        assert len(ids) == len(set(ids))


def _data_dir(folder: Path, with_sdf: bool = True) -> Path:
    """A project folder with a data directory: one JACS-style target ("tgt") and the two files
    of the binding site, all made of the SOLVATED protein."""
    data = folder / "project" / "data"
    target = data / "jacs_set" / "tgt"
    target.mkdir(parents=True)
    with gzip.open(target / "solvated.pdb.gz", "wt", encoding="utf-8") as handle:
        handle.write("\n".join(SOLVATED) + "\n")
    site = data / "tyk2_openfe_benchmarks"
    site.mkdir()
    (site / "protein.pdb").write_text("\n".join(SOLVATED) + "\n", encoding="utf-8")
    if with_sdf:
        (site / "ligands_antechamber_am1bcc.sdf").write_text(SDF, encoding="utf-8")
    return data


def _demo2(names: list[str]) -> dict:
    return {
        "kind": "md_on_off",
        "environment": {"date": "2026-11-27 01:00:00"},
        "systems": [
            {
                "name": name,
                "spec": name,
                "group": "reference"
                if ":" in name or name == "dhfr"
                else "JACS / FEP+ benchmark set",
                "description": "%s (JACS / FEP+ benchmark set) in TIP3P water" % name.upper(),
                "n_atoms": 29,
            }
            for name in names
        ],
    }


def test_structures_are_built_for_the_measured_targets_and_the_site() -> None:
    """With a data directory: a target structure for every demo2 system that has a vendored
    file, none for reference systems, a notice for a JACS target without a file; the site with
    the hybrid ligand of the binding summary. Sources are paths relative to the project."""
    with tempfile.TemporaryDirectory() as folder:
        data_dir = _data_dir(Path(folder))
        results = Path(folder) / "results"
        results.mkdir()
        _write(results, cr.DEMO2_JSON, _demo2(["benzene:3.2", "tgt", "gone", "dhfr"]))
        for name, file in cr.DEMO3_LEGS.items():
            _write(results, file, _leg(name))
        _write(results, cr.DEMO3_BINDING, _binding())
        data = cr.collect(results, data_dir=data_dir)
    assert data is not None
    structures = data["structures"]
    assert list(structures["targets"]) == ["tgt"]
    target = structures["targets"]["tgt"]
    assert target["title"] == "TGT" and target["source"] == "data/jacs_set/tgt/solvated.pdb.gz"
    assert target["n_atoms_system"] == 29 and target["n_chains"] == 2
    check_pdb(target["pdb"], n_atoms=19, n_chains=2)
    site = structures["tyk2_site"]
    assert site["source"] == "data/tyk2_openfe_benchmarks/protein.pdb"
    assert site["ligand_source"] == cr.DEMO3_BINDING and site["target"] == "T"
    assert (site["ligand_a"], site["ligand_b"]) == ("lig_one", "lig_two")
    assert (site["n_core"], site["n_only_a"], site["n_only_b"]) == (2, 1, 1)
    assert site["pocket_residues"] == ["A:2", "A:3"]
    assert site["same_chain_as"] is None  # this site has two chains: no single chain to link
    check_pdb(site["pdb"], n_atoms=23, n_chains=2)
    ids = _ids(data)
    assert "structure-file-missing" in ids and "site-ligand-a-only" not in ids
    missing = next(entry for entry in data["notices"] if entry["id"] == "structure-file-missing")
    assert (
        "gone" in missing["text"]
        and "dhfr" not in missing["text"]
        and "benzene" not in missing["text"]
    )
    assert folder not in json.dumps(data) and str(Path(folder).name) not in json.dumps(data)


def test_the_site_falls_back_to_ligand_a_of_the_dataset() -> None:
    """No binding summary: the site carries ligand A of the SDF file alone (named by the legs'
    edge text) and a notice says that the transformation is not shown. A binding summary whose
    ligands cannot be used is treated the same way. Without the SDF file, or without the protein,
    there is no site and a notice says why. A structure whose atom count differs from the
    measured system is announced."""
    with tempfile.TemporaryDirectory() as folder:
        data_dir = _data_dir(Path(folder))
        results = Path(folder) / "results"
        results.mkdir()
        demo2 = _demo2(["tgt"])
        demo2["systems"][0]["n_atoms"] = 31
        _write(results, cr.DEMO2_JSON, demo2)
        _write(results, cr.DEMO3_LEGS["complex"], _leg("complex"))
        fallback = cr.collect(results, data_dir=data_dir)
        broken = _binding()
        broken["edge"]["mapping"] = {"0": 0, "1": 9}  # points outside ligand B
        _write(results, cr.DEMO3_LEGS["solvent"], _leg("solvent"))
        _write(results, cr.DEMO3_BINDING, broken)
        unusable = cr.collect(results, data_dir=data_dir)
        (data_dir / cr.TYK2_LIGANDS).unlink()
        no_sdf = cr.collect(results, data_dir=data_dir)
        (data_dir / cr.TYK2_PROTEIN).unlink()
        no_protein = cr.collect(results, data_dir=data_dir)
    assert fallback and unusable and no_sdf and no_protein
    site = fallback["structures"]["tyk2_site"]
    assert site["ligand_a"] == "lig_one" and site["ligand_b"] is None
    assert site["ligand_source"] == "data/tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf"
    assert (site["n_core"], site["n_only_a"], site["n_only_b"]) == (3, 0, 0)
    atoms = check_pdb(site["pdb"], n_atoms=22, n_chains=2)
    assert {a["resname"] for a in atoms if a["record"] == "HETATM"} == {"LIG"}
    assert "site-ligand-a-only" in _ids(fallback) and "structure-atom-count-tgt" in _ids(fallback)
    assert unusable["structures"]["tyk2_site"]["ligand_b"] is None
    note = next(entry for entry in unusable["notices"] if entry["id"] == "site-ligand-a-only")
    assert "outside" in note["text"]
    assert no_sdf["structures"]["tyk2_site"] is None and "site-missing" in _ids(no_sdf)
    assert no_protein["structures"]["tyk2_site"] is None and "site-missing" in _ids(no_protein)
    assert no_protein["fep_binding"] is not None  # the numbers are not affected


def test_without_any_fep_file_the_default_edge_names_the_ligand() -> None:
    """demo3 has not run: the site shows the starting ligand of the project's default edge, read
    from cupo_targets.py as text, and the only FEP notice is that there is no FEP result."""
    with tempfile.TemporaryDirectory() as folder:
        data_dir = _data_dir(Path(folder))
        (data_dir.parent / cr.TARGETS_MODULE).write_text(
            'X = 1\nTYK2_EDGE = ("lig_one", "second")\n', encoding="utf-8"
        )
        results = Path(folder) / "results"
        results.mkdir()
        _write(results, cr.DEMO2_JSON, _demo2(["tgt"]))
        data = cr.collect(results, data_dir=data_dir)
        assert cr.default_edge(data_dir.parent) == ("lig_one", "second")
        assert cr.default_edge(data_dir) is None
    assert data is not None
    assert data["structures"]["tyk2_site"]["ligand_a"] == "lig_one"
    assert [i for i in _ids(data) if "site" in i or "fep" in i or "demo3" in i] == ["demo3-missing"]
    assert cr.edge_names({"x": {"edge": "ejm_31 -> ejm_42 bound to TYK2 (complex leg)"}}) == (
        "ejm_31",
        "ejm_42",
    )
    assert cr.edge_names({"x": {"edge": "something else"}}) is None


def test_main_writes_the_file_and_says_when_there_is_nothing() -> None:
    """The command line: exit code 3 and no file for an empty directory; otherwise the JSON is
    written (strict JSON: no NaN) and the summary is printed."""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / "results"
        results.mkdir()
        out = Path(folder) / "out" / "results.json"
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            assert (
                cr.main([str(results), "--out", str(out), "--no-structures"]) == cr.EXIT_NO_RESULTS
            )
        assert not out.exists()
        _write(results, cr.DEMO2_JSON, _demo2(["tgt"]))
        data_dir = _data_dir(Path(folder))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            assert cr.main([str(results), "--out", str(out), "--data-dir", str(data_dir)]) == 0
        data = json.loads(out.read_text(encoding="utf-8"), parse_constant=lambda name: 1 / 0)
        assert "structure tgt: 19 heavy atoms" in printed.getvalue()
    assert (
        data["structures"]["targets"]["tgt"]["n_atoms"] == 19 and data["results_dir"] == "results"
    )


# ---- 6. the synthetic sample ---------------------------------------------------------------------


def test_sample_is_deterministic_and_follows_the_contract() -> None:
    """两种形状的合成样例都是确定的；帧的字节数 = 帧数 x 原子数 x 6；配体有三种角色；标明是样例。
    Both shapes of the synthetic sample come out identical twice; the frames hold frames x atoms
    x 6 bytes; the ligand has the three roles; the data says that it is a sample."""
    for shape in ms.SHAPES:
        first, second = ms.build(shape), ms.build(shape)
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True), shape
        json.dumps(first, allow_nan=False)
        assert first["source"] == "sample" and "SYNTHETIC" in first["note"]
        assert "SAMPLE" in first["environment"]["gpu"]["name"]
        frames = first["frames"]
        n_atoms = len(frames["atoms"]["element"])
        assert all(len(column) == n_atoms for column in frames["atoms"].values()), shape
        assert all(0 <= i < n_atoms and 0 <= j < n_atoms for i, j in frames["bonds_solute"])
        for arm in frames["arms"].values():
            raw = base64.b64decode(arm["xyz"], validate=True)
            assert len(raw) == arm["n_frames"] * arm["n_atoms"] * 6
            assert len(arm["time_ps"]) == arm["n_frames"] == len(arm["box_nm"]) <= cr.MAX_FRAMES
            assert arm["n_atoms"] == n_atoms
            # 都在盒子里 / all inside the box
            assert min(struct.unpack("<%dh" % (len(raw) // 2), raw)) >= 0
        legs = first["fep_legs"] or {"single": first["fep"]}
        for leg in legs.values():
            roles = {atom["role"] for atom in leg["ligand"]["atoms"]}
            assert roles == {"core", "unique_old", "unique_new"}
            n_ligand = len(leg["ligand"]["atoms"])
            assert all(0 <= i < n_ligand and 0 <= j < n_ligand for i, j in leg["ligand"]["bonds"])
            comparison = leg["comparison"]
            assert (
                comparison["n_windows_used"] + len(comparison["windows_excluded"])
                == leg["n_windows"]
            )
            assert comparison["break_even_reason"] in (
                "crossover",
                "on_always_ahead",
                "on_never_ahead",
            )
        runs = [run for system in first["md"]["systems"] for run in system["runs"].values()]
        assert first["md"]["summary"]["n_runs"] == len(runs)
        assert (
            first["md"]["summary"]["n_flagged"] == sum(1 for run in runs if not run["clean"]) >= 1
        )
        for run in runs:
            for key in ("off", "on"):
                arm = run[key]
                assert arm["n_blocks"] == len(arm["blocks_ns_per_day"])
                assert arm["bounds_kind"] == "min-max"
                assert arm["ns_per_day_low"] <= arm["ns_per_day"] <= arm["ns_per_day_high"]
                assert "ns_per_day_p05" not in arm and "setup_seconds" not in arm
                assert all("trace" not in repeat["gpu"] for repeat in arm["repeats"])


def test_the_default_sample_has_the_shape_the_demos_write_now() -> None:
    """默认的样例（v3）：demo2 的 11 个体系分两组、带 "group"，clock_mismatch 是注记不是标记；帧是 schema 2；
    demo3 每一支一个块并带 time_to_solution，汇总里的 ddG 是两支之差；键和收集器的输出相同。
    The default sample (v3): the eleven systems of demo2 in two groups, clock_mismatch as a note
    and not a flag; frames of schema 2; one demo3 block per leg with time_to_solution, the ddG of
    the summary the difference of the two legs; the same top-level keys as the collector writes."""
    data = ms.build()
    assert data["fep"] is None and sorted(data["fep_legs"]) == ["complex", "solvent"]
    systems = data["md"]["systems"]
    assert len(systems) == 11
    groups = [system["group"] for system in systems]
    assert sorted(set(groups)) == ["JACS / FEP+ benchmark set", "reference"]
    assert groups.count("JACS / FEP+ benchmark set") == 8
    assert all(list(system["runs"]) == ["npt"] for system in systems)
    noted = [system["name"] for system in systems if system["runs"]["npt"]["notes"]]
    # every run carries the note but the one the sample keeps free of it
    assert "tyk2" in noted and [s["name"] for s in systems if s["name"] not in noted] == [
        ms.UNNOTED_SYSTEM
    ]
    for system in systems:
        run = system["runs"]["npt"]
        assert run["flags"]["run"] == [] and set(run["notes"]) <= {"clock_mismatch"}
        assert (abs(run["clock_ratio_on_over_off"] - 1) > 0.05) is bool(run["notes"])
        assert run["clean"] is not any(run["flags"].values())  # a note does not make a run unclean
    frames = data["frames"]
    assert frames["schema"] == 2 and all(frames["atoms"]["solute"])
    assert {"name", "resname", "resid", "chain"} <= set(frames["atoms"])
    assert frames["atoms"]["name"].count("CA") == ms.PROTEIN_RESIDUES
    assert data["md_validation"]["settings"]["system_spec"] == "tyk2"
    for name, leg in data["fep_legs"].items():
        assert leg["leg"] == name and leg["contexts"] == "shared"
        tts = leg["comparison"]["time_to_solution"]
        measured = tts["measured"]
        assert abs(measured["speedup"] - measured["off_s"] / measured["on_s"]) < 1e-6
        assert tts["n_windows"] == leg["comparison"]["n_windows_used"]
        assert set(tts["break_even_ps_per_window"]) == {"shared", "per_window"}
        assert all(
            w["context_s"] == 0 and w["state_switch_s"] > 0 for w in leg["engines"]["on"]["windows"]
        )
    # which arm pays more once is arbitrary in the sample: the two legs disagree about it, so
    # that the sample states no relation between the arms
    more_on = {
        name: leg["engines"]["on"]["one_off_s"]["total_s"]
        > leg["engines"]["off"]["one_off_s"]["total_s"]
        for name, leg in data["fep_legs"].items()
    }
    assert sorted(more_on.values()) == [False, True]
    binding = data["fep_binding"]
    for key in ("off", "on"):
        engine = binding["engines"][key]
        expected = engine["dg_complex_kcal_mol"] - engine["dg_solvent_kcal_mol"]
        assert abs(engine["ddg_bind_kcal_mol"] - expected) < 1e-6
    assert binding["edge"]["ligand_a"]["svg"].startswith("<svg")
    assert "sample data" in binding["note"]
    # the keys the collector writes, plus the sample's own "note"
    with tempfile.TemporaryDirectory() as folder:
        _write(Path(folder), cr.DEMO2_JSON, {"kind": "md_on_off"})
        collected = cr.collect(Path(folder))
    assert collected is not None and set(data) == set(collected) | {"note"}


def test_the_sample_protein_is_a_helix_and_a_hairpin_with_ideal_geometry() -> None:
    """`place` builds what `torsion_angle` measures; the invented protein has ideal bond lengths,
    a right-handed helix (C-alpha pseudo-torsion about +50 degrees), two extended strands side
    by side (pseudo-torsion beyond +-140 degrees, partners 4 to 6.5 angstrom apart), L residues,
    and no two atoms of different residues on top of each other."""
    a, b, c = (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    for wanted in (-170.0, -60.0, 0.0, 45.0, 120.0, 180.0):
        d = ms.place(a, b, c, 1.5, 110.0, wanted)
        assert abs((ms.torsion_angle(a, b, c, d) - wanted + 180.0) % 360.0 - 180.0) < 1e-9
        assert abs(math.dist(c, d) - 1.5) < 1e-12
    assert (
        abs(ms.torsion_angle((0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 0, 1)) - 90.0) < 1e-9
    )  # IUPAC sign
    atoms, bonds = ms.sample_protein()
    assert len(ms.SAMPLE_TORSIONS) == len(ms.SAMPLE_SEQUENCE) == ms.PROTEIN_RESIDUES == 36
    lengths = [10 * math.dist(atoms[i]["xyz"], atoms[j]["xyz"]) for i, j in bonds]
    assert 1.2 < min(lengths) and max(lengths) < 1.54
    ca = [tuple(10 * v for v in atom["xyz"]) for atom in atoms if atom["name"] == "CA"]
    steps = [math.dist(ca[i], ca[i + 1]) for i in range(len(ca) - 1)]
    assert 3.7 < min(steps) and max(steps) < 3.9  # trans peptide bonds throughout
    twist = [ms.torsion_angle(*ca[i : i + 4]) for i in range(len(ca) - 3)]
    assert all(40.0 < value < 62.0 for value in twist[2:13])  # the helix, residues 3 to 16
    assert all(abs(value) > 140.0 for value in twist[19:23] + twist[27:31])  # the two strands
    # antiparallel partners: strand residue 20 + k faces residue 33 - k (0-based), around the turn
    for k in range(6):
        assert 4.0 < math.dist(ca[20 + k], ca[33 - k]) < 6.5, k
    by_residue: dict[int, dict[str, tuple[float, ...]]] = {}
    for atom in atoms:
        by_residue.setdefault(atom["residue"], {})[atom["name"]] = tuple(
            10 * v for v in atom["xyz"]
        )

    # What a viewer assigns secondary structure from: backbone N and O within 3.2 angstrom (the
    # distance rule of 3Dmol; DSSP's energy criterion is met by the same pairs). Along the helix
    # every N has the O four residues back; across the hairpin at least two pairs of residues
    # hold two hydrogen bonds each, which is what makes a reader call the strands a sheet.
    def bonded(i: int, j: int) -> bool:
        return math.dist(by_residue[i]["N"], by_residue[j]["O"]) <= 3.2

    assert all(bonded(i, i - 4) for i in range(6, 17))
    pairs = [
        (i, j)
        for i in range(19, 26)
        for j in range(28, 35)
        if j - i >= 4 and bonded(i, j) and bonded(j, i)
    ]
    assert len(pairs) >= 2, pairs
    for residue in by_residue.values():
        if "CB" in residue:  # the chirality of an L amino acid
            n, ca_, c_, cb = (residue[name] for name in ("N", "CA", "C", "CB"))
            u, v, w = ([p[k] - ca_[k] for k in range(3)] for p in (n, c_, cb))
            volume = sum(
                u[i] * (v[(i + 1) % 3] * w[(i + 2) % 3] - v[(i + 2) % 3] * w[(i + 1) % 3])
                for i in range(3)
            )
            assert volume > 2.0
    closest = min(
        math.dist(p["xyz"], q["xyz"]) * 10
        for i, p in enumerate(atoms)
        for q in atoms[i + 1 :]
        if abs(p["residue"] - q["residue"]) >= 2
    )
    assert closest > 2.4
    assert {atom["resname"] for atom in atoms} <= cr.AMINO_ACIDS


def test_the_sample_carries_frames_analysis_and_structures_like_a_measured_set() -> None:
    """The sample's frames have the collector's RMSD / RMSF (60 frames per arm, zero at the
    start, a few tenths of an angstrom, the small amplitudes make_sample.py gives the invented
    chain on purpose, termini more mobile than the core); its structures pass the checks of
    measured ones: three targets (one with two chains that were moved together), the others
    without a structure, and a site whose ligand touches the protein without overlapping it."""
    data = ms.build()
    frames = data["frames"]
    keys = frames["rmsf_ca_A"]["residue_keys"]
    assert keys == ["A:%d" % (i + 1) for i in range(ms.PROTEIN_RESIDUES)]
    for name, arm in frames["arms"].items():
        distances = arm["rmsd_ca_A"]
        assert arm["n_frames"] == 60 == len(distances) and distances[0] == 0.0
        assert 0.1 < max(distances) < 3.0 and all(value > 0 for value in distances[1:])
        fluctuation = frames["rmsf_ca_A"][name]
        assert len(fluctuation) == len(keys) and 0.03 < min(fluctuation) and max(fluctuation) < 3.0
        assert fluctuation[0] > 1.3 * sorted(fluctuation)[len(keys) // 2]  # a frayed terminus
    assert frames["arms"]["off"]["rmsd_ca_A"] != frames["arms"]["on"]["rmsd_ca_A"]
    structures = data["structures"]
    assert sorted(structures["targets"]) == ["cdk2", "mcl1", "tyk2"]
    by_name = {system["name"]: system for system in data["md"]["systems"]}
    for name, target in structures["targets"].items():
        chains = 2 if name == "cdk2" else 1
        atoms = check_pdb(target["pdb"], n_atoms=target["n_atoms"], n_chains=chains)
        assert target["n_chains"] == chains and target["n_residues"] == 36 * chains
        assert target["n_atoms_system"] == by_name[name]["n_atoms"]
        assert "sample" in target["source"] and "sample" in target["title"]
        assert {atom["resname"] for atom in atoms} <= cr.AMINO_ACIDS  # caps, water, ion left out
        for k in range(3):
            assert abs(sum(atom["xyz"][k] for atom in atoms) / len(atoms)) < 1e-3
    two = check_pdb(
        structures["targets"]["cdk2"]["pdb"], structures["targets"]["cdk2"]["n_atoms"], 2
    )
    assert structures["targets"]["cdk2"]["periodic_images_moved"] == {"B": [0, -1, 0]}
    gap = min(
        math.dist(p["xyz"], q["xyz"])
        for p in two
        if p["chain"] == "A"
        for q in two
        if q["chain"] == "B"
    )
    assert 3.0 < gap < 12.0  # side by side: neither overlapping nor a box edge apart
    site = structures["tyk2_site"]
    binding = data["fep_binding"]
    n_a, n_b = len(binding["edge"]["ligand_a"]["atoms"]), len(binding["edge"]["ligand_b"]["atoms"])
    assert site["n_core"] == binding["edge"]["n_mapped"] == len(binding["edge"]["mapping"])
    assert site["n_core"] + site["n_only_a"] == n_a and site["n_core"] + site["n_only_b"] == n_b
    assert (site["n_only_a"], site["n_only_b"]) == (1, 4)  # a hydrogen becomes a methyl group
    # the site's protein is the benchmark's TYK2 under the crystal numbering: every pocket
    # residue is a residue of the trajectory once the constant between the two is taken off
    link = site["same_chain_as"]
    assert link is not None and link["target"] == "tyk2"
    keys = set(data["frames"]["rmsf_ca_A"]["residue_keys"])
    for key in site["pocket_residues"]:
        chain, number = key.split(":")
        assert "%s:%d" % (chain, int(number) - link["resid_offset"]) in keys, key
    assert (site["ligand_a"], site["ligand_b"]) == ("ejm_31", "ejm_42") and "sample" in site[
        "title"
    ]
    atoms = check_pdb(site["pdb"], site["n_atoms_protein"] + n_a + site["n_only_b"], 1)
    ligand = [atom for atom in atoms if atom["record"] == "HETATM"]
    protein = [atom for atom in atoms if atom["record"] == "ATOM"]
    assert {atom["resname"] for atom in ligand} == {"LIG", "LGA", "LGB"}
    assert len({atom["name"] for atom in ligand}) == len(ligand)
    assert {atom["element"] for atom in ligand} >= {"C", "N", "O", "CL", "H"}
    closest = min(math.dist(p["xyz"], q["xyz"]) for p in protein for q in ligand)
    assert 2.2 < closest < 4.5
    assert len(site["pocket_residues"]) >= 5 and set(site["pocket_residues"]) <= set(keys)
    # the complex leg's ligand block is the same pose: the hybrid of the two end states
    leg = data["fep_legs"]["complex"]["ligand"]["atoms"]
    assert leg[0]["xyz_nm"] == binding["edge"]["ligand_a"]["atoms"][0]["xyz_nm"]
    assert site["same_chain_as"] == {"target": "tyk2", "chain": "A", "resid_offset": 0}


def test_the_committed_sample_file_is_what_make_sample_writes() -> None:
    """src/data/sample.json is the output of make_sample.py as it is now (the page imports the
    file, not the script)."""
    path = ms.OUT
    if not path.is_file():
        return
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(ms.build())), "run: python scripts/make_sample.py"


# ---- 7. the integration runs, when they are on this machine ---------------------------------------


def _check_measured(data: dict) -> None:
    """What must hold for the output of the collector on any real results directory of this
    project, whatever it holds: strict JSON without a user name; every run flagged or clean with
    the codes to show for it; a structure for every benchmark protein that was measured, whole
    and well formed; frames of at most 60 per arm with their analysis; a site whose ligand sits
    in the protein without overlapping it; bilingual notices."""
    text = json.dumps(data, allow_nan=False)
    for name in cr.local_user_names():
        assert not re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(name), text), name
    assert "/home/" not in text and "\\\\Users\\\\" not in text and "/Users/" not in text
    assert data["source"] == "measured" and data["results_dir"] and "/" not in data["results_dir"]
    systems = (data["md"] or {}).get("systems") or []
    for system in systems:
        for run in (system.get("runs") or {}).values():
            if "clean" in run:  # every flagged run carries the codes that say why
                assert run["clean"] is not any(run["flags"].values()), system["name"]
    structures = data["structures"]
    jacs = [system["name"] for system in systems if "JACS" in system.get("group", "")]
    assert set(jacs) <= set(structures["targets"]) <= set(jacs) | {"tyk2"}
    for name, target in structures["targets"].items():
        atoms = check_pdb(target["pdb"], target["n_atoms"], target["n_chains"])
        system = next((s for s in systems if s["name"] == name), None)
        assert system is None or target["n_atoms_system"] == system["n_atoms"]
        assert {atom["resname"] for atom in atoms} <= cr.AMINO_ACIDS
        assert len({(atom["chain"], atom["resid"]) for atom in atoms}) == target["n_residues"]
        assert target["source"] == "data/jacs_set/%s/solvated.pdb.gz" % name
        for k in range(3):
            assert abs(sum(atom["xyz"][k] for atom in atoms) / len(atoms)) < 1e-3
        if target["n_chains"] > 1:  # the chains of one complex touch after the image move
            first = atoms[0]["chain"]
            gap = min(
                math.dist(p["xyz"], q["xyz"])
                for p in atoms[::3]
                if p["chain"] == first
                for q in atoms[::3]
                if q["chain"] != first
            )
            assert gap < 6.0, (name, gap)
    frames = data["frames"]
    if frames is not None:
        n_atoms = len(frames["atoms"]["element"])
        assert all(len(column) == n_atoms for column in frames["atoms"].values())
        for arm in frames["arms"].values():
            assert arm["n_frames"] <= 60 and arm["n_atoms"] == n_atoms
        if frames["schema"] == 2:
            keys = frames["rmsf_ca_A"]["residue_keys"]
            assert len(keys) == len(set(keys)) == frames["atoms"]["name"].count("CA")
            for name, arm in frames["arms"].items():
                assert len(arm["rmsd_ca_A"]) == arm["n_frames"] and arm["rmsd_ca_A"][0] == 0.0
                assert 0.2 < max(arm["rmsd_ca_A"]) < 4.0  # a folded protein over a short run
                assert len(frames["rmsf_ca_A"][name]) == len(keys)
                assert 0.1 < min(frames["rmsf_ca_A"][name]) and max(frames["rmsf_ca_A"][name]) < 6.0
    site = structures["tyk2_site"]
    if site is not None:
        n_ligand = site["n_core"] + site["n_only_a"] + site["n_only_b"]
        atoms = check_pdb(site["pdb"], site["n_atoms_protein"] + n_ligand, site["n_chains"])
        ligand = [atom for atom in atoms if atom["record"] == "HETATM"]
        protein = [atom for atom in atoms if atom["record"] == "ATOM"]
        assert len(ligand) == n_ligand == len(site["ligand_atoms"])
        assert len({atom["name"] for atom in ligand}) == n_ligand
        assert {atom["chain"] for atom in ligand} == {"L"}
        # a ligand in its pocket: in contact with the protein, overlapping nothing
        heavy = [atom for atom in ligand if atom["element"] != "H"]
        closest = min(math.dist(p["xyz"], q["xyz"]) for p in protein for q in heavy)
        assert 2.5 < closest < 4.5, closest
        assert 12 <= len(site["pocket_residues"]) <= 40
        residues = {"%s:%d" % (atom["chain"], atom["resid"]) for atom in protein}
        assert set(site["pocket_residues"]) <= residues
        binding = data["fep_binding"]
        if binding is not None:
            edge = binding["edge"]
            assert (site["ligand_a"], site["ligand_b"]) == (
                edge["ligand_a"]["name"],
                edge["ligand_b"]["name"],
            )
            assert site["n_core"] == edge["n_mapped"]
            assert site["n_core"] + site["n_only_a"] == len(edge["ligand_a"]["atoms"])
            assert site["n_core"] + site["n_only_b"] == len(edge["ligand_b"]["atoms"])
            # every atom of the text is the atom of the summary it says it is (nm -> angstrom)
            for atom, entry in zip(ligand, site["ligand_atoms"], strict=True):
                source = (
                    edge["ligand_a"]["atoms"][entry["index_a"]]
                    if entry["index_a"] is not None
                    else edge["ligand_b"]["atoms"][entry["index_b"]]
                )
                assert (
                    atom["element"] == source["element"].upper()
                    and atom["resname"] == entry["group"]
                )
                assert math.dist(atom["xyz"], [10 * v for v in source["xyz_nm"]]) < 1e-3
        else:
            assert site["ligand_b"] is None and site["n_only_a"] == site["n_only_b"] == 0
    for entry in data["notices"]:
        assert entry["kind"] in ("info", "warn", "crit")
        assert re.search("[一-鿿]", entry["text_zh"])


def test_the_collector_on_the_integration_runs() -> None:
    """What this test demands of the folder that the environment variable CUPO_IT_RESULTS names:
    at least one flagged demo2 run, both demo3 legs of the default TYK2 edge with windows shorter
    than 100 ps, and the binding summary. The collector must carry the flagged runs with their
    flags and the short windows as they are (weak data stays weak), and build the structures of
    what was measured. Skipped unless CUPO_IT_RESULTS names such a folder and the project's data
    directory is on this machine."""
    if (
        IT_RESULTS is None
        or not IT_RESULTS.is_dir()
        or not (cr.DEFAULT_DATA / cr.TYK2_PROTEIN).is_file()
    ):
        print(
            "     (skipped: CUPO_IT_RESULTS names no results folder, or the project's data "
            "directory is not on this machine)"
        )
        return
    data = cr.collect(IT_RESULTS, data_dir=cr.DEFAULT_DATA)
    assert data is not None
    _check_measured(data)
    flagged = [s["name"] for s in data["md"]["systems"] if not s["runs"]["npt"]["clean"]]
    assert flagged and data["md"]["summary"]["n_flagged"] == len(flagged)
    assert sorted(data["fep_legs"]) == ["complex", "solvent"] and data["fep_binding"] is not None
    for leg in data["fep_legs"].values():
        assert leg["production_ps_actual"] < 100.0  # the short windows, as demo3 wrote them
    site = data["structures"]["tyk2_site"]
    assert (site["n_only_a"], site["n_only_b"]) == (
        1,
        4,
    )  # a hydrogen becomes a methyl group


def test_the_collector_on_the_projects_own_results() -> None:
    """The project's results directory as it is today (read, never written): whatever it holds
    must come through the same checks. Skipped when it holds no result file."""
    if not (cr.DEFAULT_DATA / cr.TYK2_PROTEIN).is_file():
        print("     (skipped: the project's data directory is not on this machine)")
        return
    before = sorted(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in cr.DEFAULT_RESULTS.glob("*")
    )
    data = cr.collect(cr.DEFAULT_RESULTS, data_dir=cr.DEFAULT_DATA) if before else None
    after = sorted(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in cr.DEFAULT_RESULTS.glob("*")
    )
    assert before == after  # nothing in the results directory was touched
    if data is None:
        print("     (skipped: no result file in the project's results directory)")
        return
    _check_measured(data)
    if data["fep_legs"] is None and data["fep"] is None:
        assert "demo3-missing" in _ids(data) and data["fep_binding"] is None


def test_a_mix_of_runs_is_announced() -> None:
    """Blocks that fingerprint a shared file differently, or that were recorded more than an hour
    apart, give a notice that names the blocks; blocks of one run give none. All values here are
    invented."""

    def block(date: str, common: str, own: str) -> dict:
        # every demo fingerprints the shared module and its own script
        code = {"cupo_common.py": common, own: "cccccccc33"}
        return {"environment": {"date": date, "code": code}}

    one_run = [
        ("demo1", block("2000-01-01 00:00:00", "aaaaaaaa11", "demo1.py")),
        ("demo2", block("2000-01-01 00:20:00", "aaaaaaaa11", "demo2.py")),
    ]
    assert cr.mixed_run_notices(one_run) == []
    mixed = [*one_run, ("demo3 complex", block("2000-01-01 03:30:00", "bbbbbbbb22", "demo3.py"))]
    notices = {entry["id"]: entry for entry in cr.mixed_run_notices(mixed)}
    assert sorted(notices) == ["mixed-code", "mixed-dates"]
    code = notices["mixed-code"]
    assert code["kind"] == "warn" and "cupo_common.py" in code["text"]
    assert "aaaaaaaa (demo1, demo2)" in code["text"] and "bbbbbbbb (demo3 complex)" in code["text"]
    assert "demo3.py" not in code["text"], "a file that one block alone records is not shared"
    assert "aaaaaaaa" in code["text_zh"] and "demo3 complex" in code["text_zh"]
    dates = notices["mixed-dates"]
    assert "3.5 h" in dates["text"] and "demo1 at 2000-01-01 00:00" in dates["text"]
    assert "demo3 complex at 2000-01-01 03:30" in dates["text"]
    # a block without an environment is not a reason for a notice, and does not break one
    assert cr.mixed_run_notices([("demo1", {}), ("demo2", {"environment": None})]) == []


# ---- 8. the set point of demo1's thermostat ------------------------------------------------------


def _with_code(sha: str | None, settings: dict | None = None) -> dict:
    """A result block that fingerprints cupo_common.py as `sha` (None: records no fingerprint)."""
    code = {} if sha is None else {cr.SHARED_MODULE: sha}
    block: dict = {"environment": {"date": "2000-01-01 00:00:00", "code": code}}
    if settings is not None:
        block["settings"] = settings
    return block


def test_demo1_takes_its_set_point_from_demo2_only_from_the_same_common_module() -> None:
    """同一个 cupo_common.py：抄过来并写明出处；指纹不同或者缺少：不抄。所有的数都是编的。
    The same cupo_common.py: the set point is copied, with its source. A different or a missing
    fingerprint: nothing is copied. Every value here is invented."""
    demo2 = _with_code("aaaaaaaa11", {"temperature_k": 312.5, "pressure_bar": 1.0})
    # the same fingerprint: copied, and the source says where from
    demo1 = _with_code("aaaaaaaa11", {"ps": 50.0})
    assert cr.adopt_set_point(demo1, demo2) is True
    assert demo1["settings"] == {
        "ps": 50.0,
        "temperature_k": 312.5,
        "temperature_k_source": cr.SET_POINT_SOURCE,
    }
    assert "demo2" in cr.SET_POINT_SOURCE and cr.SHARED_MODULE in cr.SET_POINT_SOURCE
    # a demo1 without any settings block gets one
    bare = _with_code("aaaaaaaa11")
    assert cr.adopt_set_point(bare, demo2) is True and bare["settings"]["temperature_k"] == 312.5
    # a different fingerprint, a fingerprint on one side only, none at all: not copied
    for sha1, sha2 in (
        ("aaaaaaaa11", "bbbbbbbb22"),
        (None, "aaaaaaaa11"),
        ("aaaaaaaa11", None),
        (None, None),
        ("", ""),
    ):
        one = _with_code(sha1, {"ps": 50.0})
        two = _with_code(sha2, {"temperature_k": 312.5})
        assert cr.adopt_set_point(one, two) is False, (sha1, sha2)
        assert one["settings"] == {"ps": 50.0}, (sha1, sha2)
    # demo1 records its own set point: it stays, and no source is added
    own = _with_code("aaaaaaaa11", {"temperature_k": 298.0})
    assert cr.adopt_set_point(own, demo2) is False and own["settings"] == {"temperature_k": 298.0}
    # nothing to copy: no demo2, no settings, no number, not a finite number
    for other in (
        None,
        _with_code("aaaaaaaa11"),
        _with_code("aaaaaaaa11", {"pressure_bar": 1.0}),
        _with_code("aaaaaaaa11", {"temperature_k": "300"}),
        _with_code("aaaaaaaa11", {"temperature_k": float("nan")}),
        _with_code("aaaaaaaa11", {"temperature_k": True}),
    ):
        one = _with_code("aaaaaaaa11", {"ps": 50.0})
        assert cr.adopt_set_point(one, other) is False and one["settings"] == {"ps": 50.0}
    assert cr.adopt_set_point(None, demo2) is False
    # a block without an environment does not break the rule
    assert cr.adopt_set_point({"settings": {}}, demo2) is False


def test_collect_supplies_the_set_point_and_leaves_measured_numbers_alone() -> None:
    """Through collect(): the set point arrives in md_validation.settings with its source when
    both files ran from one cupo_common.py, and not otherwise; demo2's own settings and demo1's
    results are what the files hold. Every value here is invented."""
    means = {"off": {"temperature_k": {"mean": 313.25}}, "on": {"temperature_k": {"mean": 313.5}}}
    for sha1, copied in (("aaaaaaaa11", True), ("bbbbbbbb22", False)):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder)
            demo1 = _with_code(sha1, {"ps": 50.0})
            demo1["results"] = json.loads(json.dumps(means))
            _write(results, cr.DEMO1_JSON, demo1)
            demo2 = _with_code("aaaaaaaa11", {"temperature_k": 312.5})
            demo2.update(kind="md_on_off", systems=[])
            _write(results, cr.DEMO2_JSON, demo2)
            data = cr.collect(results)
        assert data is not None
        settings = data["md_validation"]["settings"]
        assert (settings.get("temperature_k") == 312.5) is copied, sha1
        assert (settings.get("temperature_k_source") == cr.SET_POINT_SOURCE) is copied, sha1
        assert data["md_validation"]["results"] == means
        assert data["md"]["settings"] == {"temperature_k": 312.5}


def test_the_sample_takes_its_set_point_by_that_rule_and_marks_its_clocks_as_invented() -> None:
    """The sample's demo1 carries the set point of the sample's demo2 with the collector's source
    string. Every core clock of the sample is a multiple of 15 plus 7 (the mark of an invented
    clock, see make_sample.gpu_summary), none is above the invented limit, and no pair of arms
    has a clock ratio of exactly one."""
    data = ms.build()
    settings = data["md_validation"]["settings"]
    assert settings["temperature_k"] == data["md"]["settings"]["temperature_k"]
    assert settings["temperature_k_source"] == cr.SET_POINT_SOURCE
    top = data["environment"]["gpu_limits"]["clock_max_graphics_mhz"]

    def clocks(obj: object, key: str = "") -> list[float]:
        if isinstance(obj, dict):
            return [value for name, inner in obj.items() for value in clocks(inner, name)]
        if isinstance(obj, list):
            return [value for inner in obj for value in clocks(inner, key)]
        is_clock = key.startswith("clock_mhz") and isinstance(obj, (int, float))
        return [float(obj)] if is_clock else []

    found = clocks({k: data[k] for k in ("md", "md_validation", "fep_legs")})
    assert len(found) > 100
    for value in found:
        assert value % 15 == 7 and value <= top, value
    md_ratios = [s["runs"]["npt"]["clock_ratio_on_over_off"] for s in data["md"]["systems"]]
    fep_ratios = [leg["comparison"]["clock_ratio_on_over_off"] for leg in data["fep_legs"].values()]
    assert all(abs(ratio - 1) > 0.01 for ratio in md_ratios + fep_ratios), md_ratios + fep_ratios
    noted = [abs(ratio - 1) > ms.FLAG_THRESHOLDS["clock_mismatch"] for ratio in md_ratios]
    assert any(noted) and not all(noted)  # the note is on show, and so is a run without it


def test_the_sample_fixes_no_direction_of_on_against_off_besides_speed() -> None:
    """方向规则管的五个量，样例都不固定 ON 对 OFF 的方向：核心频率、整板功率、利用率、显存、对收敛
    参考的力误差（ON 取 Prolate 分解），11 个体系里每个方向出现的次数和反方向差不多，任意两个量
    不一起变；FEP 的两支在前四个量上方向相反。固定的是速度（ON 的 ns/day 更高，MD 的每个体系和
    FEP 的每一支）和体系越大 OFF 的 ns/day 越低，这里一并检查。这里看的是生成出来的数，不是生成
    它们的规则；规则不管的量，这个测试不作断言。
    For the five quantities under the direction rule the sample fixes no direction of ON against
    OFF: core clock, board power, utilisation, memory and the force error against the converged
    reference (ON with the Prolate splitting). Over the eleven systems each direction occurs
    about as often as its opposite and no two quantities move together; the two FEP legs point
    opposite ways in the first four. What is fixed is the speed (ON runs more ns/day, in every
    MD system and in each FEP leg) and that a larger system runs fewer ns/day with OFF; both are
    checked here as well. Read from the generated numbers, not from the rule that makes them;
    the test asserts nothing about quantities the rule does not cover."""
    data = ms.build()
    systems = data["md"]["systems"]
    on_larger: dict[str, list[bool]] = {}
    for system in systems:
        run, reference = system["runs"]["npt"], system["accuracy"]["reference"]
        gpu_off, gpu_on = run["off"]["gpu"], run["on"]["gpu"]
        assert run["on"]["ns_per_day"] > run["off"]["ns_per_day"], system["name"]
        for name, off, on in (
            ("clock", gpu_off["clock_mhz_p50"], gpu_on["clock_mhz_p50"]),
            ("power", gpu_off["power_w_p50"], gpu_on["power_w_p50"]),
            ("utilization", gpu_off["utilization_pct_p50"], gpu_on["utilization_pct_p50"]),
            ("memory", gpu_off["memory_used_mib_max"], gpu_on["memory_used_mib_max"]),
            (
                "force_error",
                reference["off_rel_force_rmse"],
                reference["on_prolate_rel_force_rmse"],
            ),
        ):
            assert on != off, (system["name"], name)
            on_larger.setdefault(name, []).append(on > off)
    n = len(systems)
    for name, flags in on_larger.items():
        assert n // 2 - 1 <= sum(flags) <= n - (n // 2 - 1), (name, flags)
    names = sorted(on_larger)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            same = sum(a == b for a, b in zip(on_larger[first], on_larger[second], strict=True))
            assert n // 2 - 1 <= same <= n - (n // 2 - 1), (first, second, same)
    by_size = sorted(systems, key=lambda system: system["n_atoms"])
    rates = [system["runs"]["npt"]["off"]["ns_per_day"] for system in by_size]
    assert rates == sorted(rates, reverse=True)
    legs = data["fep_legs"]
    sides = []
    for leg in legs.values():
        off, on = leg["engines"]["off"], leg["engines"]["on"]
        assert on["ns_per_day_median"] > off["ns_per_day_median"]
        gpu_off, gpu_on = off["windows"][0]["gpu"], on["windows"][0]["gpu"]
        sides.append(
            (
                gpu_on["clock_mhz_p50"] > gpu_off["clock_mhz_p50"],
                gpu_on["power_w_p50"] > gpu_off["power_w_p50"],
                gpu_on["utilization_pct_p50"] > gpu_off["utilization_pct_p50"],
                gpu_on["memory_used_mib_max"] > gpu_off["memory_used_mib_max"],
            )
        )
    assert all(a != b for a, b in zip(*sides, strict=True)), sides


def main() -> int:
    """不依赖 pytest：依次跑每个 test_ 函数；返回退出码。 / Without pytest: run every test_ function; returns the exit code."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass
    tests = [
        (name, value)
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    failed = 0
    for name, test in tests:
        try:
            test()
        except AssertionError as err:
            failed += 1
            print(f"FAIL {name}: {err}")
        except Exception as err:  # noqa: BLE001  (a crash is a failure too, and the run goes on)
            failed += 1
            print(f"FAIL {name}: {type(err).__name__}: {err}")
        else:
            print(f"ok   {name}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
