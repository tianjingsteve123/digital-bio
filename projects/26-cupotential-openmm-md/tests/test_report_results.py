#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_report_results.py -- report_results.py 的单元测试（只用标准库和 pytest，不用 GPU）
                                Unit tests of report_results.py (standard library and pytest
                                only, no GPU)
==============================================================================================

[中文]
为什么有这个测试
    report_results.py 把 demo1 / demo2 / demo3 的结果文件变成一份给人读的报告。报告里的每一句话、
    每一个数都是从文件算出来的，所以它出错的方式是"照样写出一份报告，只是数不对"：把带标记的运行
    算进干净的范围、把说明当成标记、少了一个文件就抛异常、把文件里没有的数悄悄写成 0。这些只有拿
    已知的输入去核对才看得出来。

本文件里的数全部是编造的
    下面的 ns/day、秒、瓦、MHz、自由能、指纹、GPU 和驱动的名字都是为了测试编出来的，没有一个来自
    真实的运行，更没有一个来自 NVIDIA GPU 上的 cuPotential。挑它们的标准有两条：算出来的结果一眼
    能核对（20 和 200 的比是 10.00），并且不取自任何测量，只取好算的整数（20、200、250、900 这样
    的数）。本文件进 git，所以第二条是必须的：未经 NVIDIA 事先书面许可，不得向第三方分发或披露
    cuPotential 的性能、基准、精度或功能数据（见 README 里关于许可的说明）。这一条不是只凭一句话：
    运行测试的机器上有测量结果时（results/ 和 results_archive/，都被 git 忽略），
    test_invented_numbers_stay_far_from_any_local_measurement 拿编造的数和同一位置上的测量值逐个
    比，相差不到 20 % 就失败；没有测量结果的机器上它跳过。

它测什么
    出口            一个结果文件都没有时退出码是 3、什么都不写；有文件时退出码是 0，报告写在结果
                    目录里；--out、--also、--quiet、--lang 各自起作用
    不该写的地方    git 不忽略的位置：拒绝，什么都不写，除非加 --allow-unignored；结果文件和别的
                    已有文件：绝不被报告覆盖
    横幅和环境      "仅限本机"和许可证的理由；开始时间、最后一个计时窗口、写出时间是三个不同的
                    时间；GPU、驱动、OpenMM、插件、CUDA 运行库、精度、WSL、代码指纹、每个 demo
                    的命令
    结论            在报告的第一屏；干净的运行和带标记的运行各有各的范围和个数；sigma、ddG、离
                    实验值的距离、到拿到结果的时间都是算出来的，± 和 σ 是什么当场说明
    文件自己对不上  存下来的派生值和它旁边的数对不上时，在表下面和结论里指出来
    demo2           两组的顺序（基准集在前、按原子数排）；带标记的运行写出它的标记；说明不是标记；
                    上下界按 bounds_kind 命名；精度表；出现过的标记和说明各有解释
    demo1           后半段均值、块标准误、两条路径之差是几个 sigma；有帧文件时算 C-alpha 的 RMSD
                    和 RMSF（刚体运动的 RMSD 是 0，被周期性边界切开的链会被接好）
    demo3           每一支的 dG、sigma、重叠、哈密顿量检查（最大值对限值）、一次性开销、到拿到
                    结果的时间、盈亏平衡点旁边有"外推"二字、用了和剔除了的窗口；结合自由能的小结
    不完整的输入    缺文件、缺块、null、NaN、被中断的 demo2、没有自由能的一支、模拟运行：每一种
                    都在报告里用文字说出来，不抛异常
    --compare       两次运行的对照表（demo2、demo1、demo3），和一句算出来的话（说的是哪些体系、
                    两次相差多少、哪条路径动了、参照体系怎么样）
    约定            四舍五入的规则（正中间的值进位）；只用标准库；打印不了中文的控制台不会让脚本
                    崩溃；.gitignore 里有报告会写到的位置；编造的数拿去和运行测试的机器上的测量
                    结果（有的话）比对

它不测什么
    真实结果文件里的数对不对（那是三个 demo 和它们各自的测试的事），以及报告的措辞好不好读（那要
    人来读）。

怎么运行（本目录的上一级；几秒钟）
    bash in_env.sh python -m pytest tests/test_report_results.py -q
    python -m pytest tests/test_report_results.py -q        # 不用 conda 环境也可以，只要有 pytest

[English]
Why this test exists
    report_results.py turns the result files of demo1 / demo2 / demo3 into a report for people.
    Every sentence and number of the report is computed from the files, so the way it goes wrong
    is "a report is written all the same, only the numbers are off": a flagged run counted into
    the clean range, a note taken for a flag, an exception because one file is missing, a number
    the file does not hold quietly written as 0. Only a check against known input shows these.

Every number in this file is invented
    The ns/day, seconds, watts, MHz, free energies, fingerprints and the names of the GPU and the
    driver below were made up for the tests. None of them comes from a real run, let alone from
    cuPotential on an NVIDIA GPU. They were picked by two criteria: the result can be checked at
    a glance (200 over 20 is 10.00), and it is taken from no measurement, only from round numbers
    that are easy to compute with (numbers such as 20, 200, 250 and 900). This file is tracked by
    git, which makes the second criterion a requirement: performance, benchmark, accuracy or
    functionality data of cuPotential must not be distributed or disclosed to third parties
    without NVIDIA's prior written permission (see the licence note in the README). That is not
    merely claimed: where the machine that runs the tests holds a measurement (results/ and
    results_archive/, both ignored by git),
    test_invented_numbers_stay_far_from_any_local_measurement compares every invented number with
    the measured values at the same place and fails when one is closer than 20 %; on a machine
    without a measurement it is skipped.

What it tests
    exits           exit status 3 and nothing written when there is no result file at all; exit
                    status 0 and a report in the results folder when there is one; --out,
                    --also, --quiet and --lang each do what they say
    places it must not write to
                    a place git does not ignore: refused with nothing written, unless
                    --allow-unignored is given; a result file or any other existing file: never
                    replaced by the report
    banner and environment
                    "local only" with the licence reason; start, last timed window and time of
                    writing are three different dates; GPU, driver, OpenMM, plugin, CUDA
                    runtime, precision, WSL, code fingerprints and the command of each demo
    headline        on the first screen of the report; clean runs and flagged runs each have
                    their own range and count; the sigmas, ddG, the distance from experiment and
                    the time to solution are computed, and what ± and σ are is said on the spot
    a file that contradicts itself
                    a stored derived value that does not agree with the numbers next to it is
                    pointed out under the table and in the headline
    demo2           the order of the two groups (benchmark set first, by atom count); a flagged
                    run shows its flags; a note is not a flag; the bounds are named by
                    bounds_kind; the accuracy tables; every flag and note that occurs is explained
    demo1           second-half means, block standard errors, the difference of the arms in
                    sigma; with the frames file the C-alpha RMSD and RMSF (the RMSD of a rigid
                    motion is 0, and a chain cut by the periodic boundary is made whole)
    demo3           per leg dG, sigma, overlap, the Hamiltonian check (largest value against the
                    limit), the one-off cost, the time to solution, the word "extrapolated" next
                    to the break-evens, windows used and excluded; the binding summary
    incomplete input
                    a missing file, a missing block, null, NaN, an interrupted demo2, a leg
                    without free energies, a simulated run: each is said in words in the report
                    and none raises
    --compare       the run-to-run tables (demo2, demo1, demo3) and one computed sentence (which
                    systems it is about, how far the runs are apart, which arm moved, and what
                    the reference systems did)
    conventions     the rounding rules (half-way values round up); standard library only; a
                    console that cannot print Chinese does not crash the script; .gitignore
                    lists the places the report is written to; the invented numbers are compared
                    with any measurement found on the machine that runs the tests

What it does not test
    Whether the numbers in real result files are right (that is the business of the three demos
    and their own tests), nor whether the report reads well (a person has to read it).

How to run (from the directory above this one; a few seconds)
    bash in_env.sh python -m pytest tests/test_report_results.py -q
    python -m pytest tests/test_report_results.py -q        # works without the conda env, given pytest
"""

from __future__ import annotations

import ast
import base64
import copy
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import report_results as rr  # noqa: E402

Json = dict[str, Any]

BENCHMARK = "JACS / FEP+ benchmark set"
REFERENCE = "reference"

# 真正去问 git 的那个函数。下面的 fixture 在每个测试里把 rr.git_ignores 换成"git 答不上来"，所以
# 要问真的 git 的测试用这个名字。
# The function that really asks git. The fixture below replaces rr.git_ignores by "git cannot
# tell" in every test, so a test that wants the real git uses this name.
REAL_GIT_IGNORES = rr.git_ignores


@pytest.fixture(autouse=True)
def _git_cannot_tell(monkeypatch: pytest.MonkeyPatch) -> None:
    """每个测试里，默认 git 对报告的位置"答不上来"（和不在仓库里一样）：测试的结果不取决于临时
    目录碰巧在不在某个 git 仓库里，也不用每写一份报告就起一个 git 进程。
    In every test git "cannot tell" about the place of the report by default (as outside a
    repository): the outcome of a test does not depend on whether the temporary folder happens
    to lie inside some git repository, and no git process is started per report."""
    monkeypatch.setattr(rr, "git_ignores", lambda path: None)


# ==============================================================================================
# 1. 编造的结果文件 / invented result files
# ==============================================================================================
def make_env(script: str, **changes: Any) -> Json:
    """一个编造的 environment 块（GPU、驱动、版本号都不存在）。
    An invented environment block (the GPU, the driver and the versions do not exist)."""
    env: Json = {
        "date": "2031-02-03 04:05:06",
        "utc_offset": "+0130",
        "python": "9.8.7",
        "os": "ExampleOS 1.2 (x86_64)",
        "openmm": "9.9",
        "openmm_git_revision": "abcdef0123456789abcdef0123456789abcdef01",
        "plugin": "nv_openmm_plugin 9.9.9",
        "simulated": False,
        "platform": "CUDA",
        "precision": "mixed",
        "gpu": {"name": "Example GPU 9000", "driver": "999.99", "memory_total_mib": 12345.0},
        "cpu": "Example CPU 77",
        "wsl": True,
        "cuda_runtime": {"cudart": "99.1.2", "cufft": "88.3.4"},
        "env_vars": {"CUDA_CACHE_DISABLE": "1"},
        "command": script,
        "code": {"cupo_common.py": "0123456789abcdef", script: "fedcba9876543210"},
        "gpu_clocks_locked": False,
        "gpu_limits": {"power_limit_w": None, "clock_max_graphics_mhz": 4500.0},
    }
    env.update(changes)
    return env


def epoch(local: str, offset_minutes: int = 90) -> float:
    """一个编造的当地时间（"2031-02-03 07:00:00"，UTC 偏移默认是 make_env 的 +0130）的 Unix 秒数。
    The Unix seconds of an invented local time ("2031-02-03 07:00:00"; the UTC offset defaults to
    the +0130 of make_env)."""
    zone = dt.timezone(dt.timedelta(minutes=offset_minutes))
    return dt.datetime.strptime(local, "%Y-%m-%d %H:%M:%S").replace(tzinfo=zone).timestamp()


# write_results 给每个结果文件设的修改时间（编造的"写出时间"），在所有编造的开始时间之后。
# The modification time write_results gives every result file (the invented "written" time); it
# lies after every invented start.
WRITTEN = "2031-02-03 07:00:00"


def make_arm(ns_per_day: float, kind: str = "min-max", **changes: Any) -> Json:
    """demo2 的一条路径：中位数 ns_per_day，上下界是它的 0.95 和 1.05 倍；功耗 250 W、时钟 900 MHz、
    温度 40 °C 都是编造的整数，不取自任何显卡。
    One arm of demo2: the median ns_per_day with bounds at 0.95 and 1.05 times it; a board power
    of 250 W, a clock of 900 MHz and 40 °C are invented round numbers, read from no card."""
    arm: Json = {
        "ns_per_day": ns_per_day,
        "ns_per_day_low": 0.95 * ns_per_day,
        "ns_per_day_high": 1.05 * ns_per_day,
        "bounds_kind": kind,
        "n_blocks": 32,
        "n_repeats": 4,
        "ns_per_day_per_gpu_board_watt": ns_per_day / 250.0,
        "clock_mhz_p50_median": 900.0,
        "power_w_p50_median": 250.0,
        "temperature_c_p50_median": 40.0,
        "throttled_any": False,
        "notes": {"force": "an invented force", "precision": "mixed"},
    }
    arm.update(changes)
    return arm


def make_run(
    off: float | None,
    on: float | None,
    off_flags: tuple[str, ...] = (),
    on_flags: tuple[str, ...] = (),
    notes: tuple[str, ...] = (),
) -> Json:
    """demo2 的一个结果（一个体系的一个系综）。clean 由标记推出来：没有标记就是干净的。带
    clock_mismatch 说明的编造的运行里，ON 的时钟设成 OFF 的一半。
    One result of demo2 (one ensemble of one system). clean follows from the flags: no flag
    means clean. In an invented run with the clock_mismatch note the ON clock is set to half the
    OFF clock."""
    run: Json = {
        "flags": {"off": list(off_flags), "on": list(on_flags), "run": []},
        "notes": list(notes),
        "clean": not off_flags and not on_flags,
        "clock_ratio_on_over_off": 0.5 if "clock_mismatch" in notes else 1.0,
    }
    if off is not None:
        run["off"] = make_arm(off)
    if on is not None:
        run["on"] = make_arm(on, clock_mhz_p50_median=450.0 if "clock_mismatch" in notes else 900.0)
    if off is not None and on is not None:
        ratio = on / off
        run.update(
            speedup=ratio,
            speedup_low=0.95 * ratio / 1.05,
            speedup_high=1.05 * ratio / 0.95,
            speedup_per_repeat=[0.992 * ratio, ratio, ratio, 1.012 * ratio],
            speedup_per_repeat_min=0.992 * ratio,
            speedup_per_repeat_max=1.012 * ratio,
        )
    else:
        run["flags"]["run"].append("missing_arm")
        run["clean"] = False
    return run


def make_system(name: str, n_atoms: int, group: str, run: Json) -> Json:
    """demo2 的一个体系，带一张精度表。 / One system of demo2 with an accuracy block."""
    return {
        "spec": name,
        "name": name,
        "group": group,
        "description": "an invented system called %s" % name,
        "n_atoms": n_atoms,
        "accuracy": {
            "prolate": {"rel_energy_diff": 3.0e-9, "rel_force_rmse": 7.0e-8},
            "pme": {"rel_energy_diff": 2.0e-10, "rel_force_rmse": 6.0e-9},
            "reference": {
                "description": "an invented converged reference",
                "off_rel_force_rmse": 4.0e-8,
                "off_rel_energy_diff": 8.0e-10,
                "on_prolate_rel_force_rmse": 1.0e-8,
                "on_prolate_rel_energy_diff": 5.0e-9,
                "on_pme_rel_force_rmse": 4.5e-8,
                "on_pme_rel_energy_diff": 9.0e-10,
            },
        },
        "runs": {"npt": run},
    }


def make_demo2() -> Json:
    """六个体系：基准集四个（两个干净：10.00 和 11.00；两个带标记：12.40 和 13.60），参照两个
    （18.00 带标记，10.40 干净）。文件里的顺序故意是乱的。
    Six systems: four of the benchmark set (two clean: 10.00 and 11.00; two flagged: 12.40 and
    13.60) and two reference systems (18.00 flagged, 10.40 clean). The order in the file is
    shuffled on purpose."""
    systems = [
        make_system("tiny", 3000, REFERENCE, make_run(30.0, 540.0, off_flags=("noisy",))),
        make_system("beta", 50000, BENCHMARK, make_run(16.0, 176.0)),
        make_system(
            "mcl1",
            20000,
            BENCHMARK,
            make_run(
                32.5,
                403.0,
                off_flags=("unstable", "noisy"),
                on_flags=("cpu_contention",),
                notes=("clock_mismatch",),
            ),
        ),
        make_system("water_box", 90000, REFERENCE, make_run(15.0, 156.0)),
        make_system("alpha", 30000, BENCHMARK, make_run(20.0, 200.0, notes=("clock_mismatch",))),
        make_system("gamma", 40000, BENCHMARK, make_run(25.0, 340.0, on_flags=("cpu_contention",))),
    ]
    return {
        "kind": "md_on_off",
        "environment": make_env("demo2_md_on_off.py", date="2031-02-03 05:00:00"),
        "settings": {
            "timestep_fs": 4.0,
            "repeats": 4,
            "n_blocks": 8,
            "order": "off,on,on,off",
            "ensembles": ["npt"],
            "statistic": "an invented description of the statistic",
            "flag_thresholds": {
                "unstable_block_tolerance": 0.07,
                "repeats_disagree_pct": 11.0,
                "noisy_spread_pct": 12.0,
                "cpu_contention_ratio": 1.4,
                "clock_mismatch_tolerance": 0.06,
            },
            "quick": False,
            "reproduce": "bash in_env.sh python demo2_md_on_off.py --invented-option 1",
        },
        "summary": {"n_requested": 6, "n_runs": 6, "n_clean": 3, "n_flagged": 3},
        "systems": systems,
    }


def make_quantity(mean: float, sem: float) -> Json:
    """demo1 的一个量：后半段均值和块标准误。 / One quantity of demo1: mean and block SE."""
    return {
        "mean": mean,
        "sem_naive": sem / 2.0,
        "sem_block": sem,
        "n_blocks": 5,
        "block_samples": 20,
    }


def make_demo1() -> Json:
    """demo1：温度差 -1.00 K（-1.00 sigma），密度差 +0.0100（+2.00 sigma），势能差 +3900
    （+3.00 sigma）；吞吐 90 和 630 ns/day（7.00 倍）。comparison 块由这些数算出来，所以文件内部
    是对得上的。
    demo1: a temperature difference of -1.00 K (-1.00 sigma), a density difference of +0.0100
    (+2.00 sigma) and a potential-energy difference of +3900 (+3.00 sigma); 90 and 630 ns/day
    (7.00 times). The comparison block is computed from these numbers, so the file agrees with
    itself."""

    def arm(ns: float, t: Json, rho: Json, e: Json, window: tuple[str, str]) -> Json:
        return {
            "steps": 25000,
            "wall_seconds": 100.0,
            "n_intervals": 100,
            "ns_per_day_p50": ns,
            "ns_per_day_p05": 0.9 * ns,
            "ns_per_day_p95": 1.1 * ns,
            "ns_per_day_including_reporting": 0.99 * ns,
            "temperature_k": t,
            "density_g_ml": rho,
            "potential_kj_mol": e,
            "samples": 50,
            "disturbed": False,
            "timed_window_unix": [epoch(window[0]), epoch(window[1])],
            "gpu": {"clock_mhz_p50": 900.0, "power_w_p50": 250.0, "throttled": False},
        }

    off = arm(
        90.0,
        make_quantity(400.50, 0.60),
        make_quantity(1.5000, 0.0030),
        make_quantity(-200000.0, 500.0),
        ("2031-02-03 04:06:00", "2031-02-03 04:07:40"),
    )
    on = arm(
        630.0,
        make_quantity(399.50, 0.80),
        make_quantity(1.5100, 0.0040),
        make_quantity(-196100.0, 1200.0),
        ("2031-02-03 04:08:00", "2031-02-03 04:09:40"),
    )
    comparison: Json = {
        "speed_ratio": on["ns_per_day_p50"] / off["ns_per_day_p50"],
        "speed_ratio_note": "one run per arm; demo2 is the benchmark",
    }
    for key, short, unit in (
        ("temperature_k", "temperature", "k"),
        ("density_g_ml", "density", "g_ml"),
        ("potential_kj_mol", "potential", "kj_mol"),
    ):
        diff = on[key]["mean"] - off[key]["mean"]
        comparison["%s_diff_%s" % (short, unit)] = diff
        comparison["%s_diff_sigma" % short] = diff / math.hypot(
            off[key]["sem_block"], on[key]["sem_block"]
        )
    return {
        "environment": make_env("demo1_simple_md.py"),
        "system": "an invented protein in water",
        "n_atoms": 43210,
        "ensemble": "npt",
        "settings": {
            "ps": 100.0,
            "report_ps": 1.0,
            "timestep_fs": 4.0,
            "seed": 7,
            "quick": False,
            "reproduce": "bash in_env.sh python demo1_simple_md.py --invented-option 2",
        },
        "results": {"off": off, "on": on},
        "comparison": comparison,
    }


# write_results 默认写的两支：（dG OFF, dG ON, 每条路径的 sigma, OFF 的时间, ON 的时间）。
# The two legs write_results writes by default: (dG OFF, dG ON, sigma of each arm, wall time of
# OFF, wall time of ON).
COMPLEX_LEG = (40.00, 40.90, 0.30, 300.0, 100.0)
SOLVENT_LEG = (37.00, 36.00, 0.40, 150.0, 50.0)


def make_leg(
    leg: str, dg_off: float, dg_on: float, sigma: float, wall_off: float, wall_on: float
) -> Json:
    """demo3 的一支：三个窗口，哈密顿量检查通过，共享 Context；吞吐 120 和 720 ns/day，一次性开销
    7 + 3 + 5 和 9 + 4 + 6 秒。
    One leg of demo3: three windows, a Hamiltonian check that passes, shared Contexts; 120 and
    720 ns/day, one-off costs of 7 + 3 + 5 and 9 + 4 + 6 seconds."""

    def arm(
        dg: float, ns: float, one_off: tuple[float, float, float], wall: float, clock: float
    ) -> Json:
        return {
            "dg_kcal_mol": dg,
            "ddg_kcal_mol": sigma,
            "min_neighbour_overlap": 0.375,
            "ns_per_day_median": ns,
            "ns_per_day_min": 0.98 * ns,
            "ns_per_day_max": 1.02 * ns,
            "one_off_s": {
                "context_s": one_off[0],
                "first_use_s": one_off[1],
                "first_sweep_s": one_off[2],
                "total_s": sum(one_off),
            },
            "wall_time_to_solution_s": wall,
            "disturbed_windows": 0,
            "clock_mhz_p50_median": clock,
            "windows": [{"lambda": x, "disturbed": False, "finite": True} for x in (0.0, 0.5, 1.0)],
        }

    check_row = {
        "pme": {
            "rel_energy_diff": 7.0e-9,
            "rel_force_rmse": 3.0e-7,
            "rel_force_diff_alchemical": 9.0e-8,
        },
        "prolate": {
            "rel_energy_diff": 4.0e-8,
            "rel_force_rmse": 6.0e-6,
            "rel_force_diff_alchemical": 2.0e-5,
        },
    }
    return {
        "kind": "fep_on_off",
        "edge_id": "invented",
        "leg": leg,
        "contexts": "shared",
        "stage": "complete",
        "system_source": "an invented source of the %s leg" % leg,
        "environment": make_env("demo3_fep_on_off.py", date="2031-02-03 06:00:00"),
        "settings": {
            "quick": False,
            "reproduce": "bash in_env.sh python demo3_fep_on_off.py --invented-option 3",
        },
        "edge": "lig_a -> lig_b (%s leg)" % leg,
        "n_atoms": 30000 if leg == "complex" else 3000,
        "n_windows": 3,
        "temperature_k": 298.15,
        "timestep_fs": 4.0,
        "production_ps": 100.0,
        "production_ps_actual": 100.0,
        "sample_ps": 1.0,
        "equilibration_ps": 20.0,
        "on_method": "prolate",
        "engines": {
            "off": arm(dg_off, 120.0, (7.0, 3.0, 5.0), wall_off, 900.0),
            "on": arm(dg_on, 720.0, (9.0, 4.0, 6.0), wall_on, 1350.0),
        },
        "hamiltonian_check": [
            dict(copy.deepcopy(check_row), **{"lambda": x}) for x in (0.0, 0.5, 1.0)
        ],
        "hamiltonian_check_method": "prolate",
        "hamiltonian_check_ok": True,
        "hamiltonian_check_limits": {
            "pme": {
                "rel_energy_diff": 1e-7,
                "rel_force_rmse": 4e-6,
                "rel_force_diff_alchemical": 4e-6,
            },
            "prolate": {
                "rel_energy_diff": 3e-7,
                "rel_force_rmse": 5e-5,
                "rel_force_diff_alchemical": 5e-4,
            },
        },
        "comparison": {
            "n_windows_used": 3,
            "windows_used": [0, 1, 2],
            "windows_excluded": [],
            "dynamics_speedup": 6.0,
            "dynamics_speedup_per_window": [5.5, 6.0, 6.5],
            "dynamics_speedup_per_window_median": 6.0,
            "dynamics_speedup_per_window_min": 5.5,
            "dynamics_speedup_per_window_max": 6.5,
            "dg_difference_kcal_mol": dg_on - dg_off,
            "dg_combined_sigma_kcal_mol": math.hypot(sigma, sigma),
            "clock_ratio_on_over_off": 1.5,
            "time_to_solution": {
                "contexts": "shared",
                "n_windows": 3,
                "one_off_s_off": 15.0,
                "one_off_s_on": 19.0,
                "measured": {"off_s": wall_off, "on_s": wall_on, "speedup": wall_off / wall_on},
                "break_even_ps_per_window": {"shared": 5.5, "per_window": 33.3},
                "break_even_reason": {"shared": "crossover", "per_window": "crossover"},
                "includes": "an invented list of what is included",
                "excludes": "an invented list of what is excluded",
            },
        },
        "recorded_problems": [],
    }


def make_binding() -> Json:
    """结合自由能的小结，由 COMPLEX_LEG 和 SOLVENT_LEG 算出来（所以和两支的文件对得上）：ddG 是
    OFF +3.00、ON +4.90（各 ± 0.50），实验值 -2.00，OFF 450 s、ON 150 s。
    The binding summary, computed from COMPLEX_LEG and SOLVENT_LEG (so it agrees with the files
    of the two legs): ddG +3.00 (OFF) and +4.90 (ON), ± 0.50 each, experiment -2.00, 450 s (OFF)
    and 150 s (ON)."""
    experiment = -2.0
    sigma = math.hypot(COMPLEX_LEG[2], SOLVENT_LEG[2])

    def arm(index: int) -> Json:
        return {
            "dg_complex_kcal_mol": COMPLEX_LEG[index],
            "dg_complex_sigma": COMPLEX_LEG[2],
            "dg_solvent_kcal_mol": SOLVENT_LEG[index],
            "dg_solvent_sigma": SOLVENT_LEG[2],
            "ddg_bind_kcal_mol": COMPLEX_LEG[index] - SOLVENT_LEG[index],
            "ddg_bind_sigma": sigma,
        }

    off, on = arm(0), arm(1)
    diff = on["ddg_bind_kcal_mol"] - off["ddg_bind_kcal_mol"]
    wall_off, wall_on = COMPLEX_LEG[3] + SOLVENT_LEG[3], COMPLEX_LEG[4] + SOLVENT_LEG[4]
    return {
        "kind": "fep_binding",
        "environment": make_env("demo3_fep_on_off.py", date="2031-02-03 06:00:00"),
        "edge": {
            "target": "TARGET-X",
            "ligand_a": {"name": "lig_a", "exp_dg_kcal_mol": -30.0},
            "ligand_b": {"name": "lig_b", "exp_dg_kcal_mol": -32.0},
        },
        "legs": {"complex": "demo3_fep_complex.json", "solvent": "demo3_fep_solvent.json"},
        "engines": {"off": off, "on": on},
        "experiment": {"ddg_bind_kcal_mol": experiment, "source": "an invented dataset"},
        "comparison": {
            "on_minus_off_kcal_mol": diff,
            "on_minus_off_combined_sigma_kcal_mol": math.hypot(sigma, sigma),
            "on_minus_off_sigma": diff / math.hypot(sigma, sigma),
            "off_minus_experiment_kcal_mol": off["ddg_bind_kcal_mol"] - experiment,
            "on_minus_experiment_kcal_mol": on["ddg_bind_kcal_mol"] - experiment,
            "off_minus_experiment_sigma": (off["ddg_bind_kcal_mol"] - experiment) / sigma,
            "on_minus_experiment_sigma": (on["ddg_bind_kcal_mol"] - experiment) / sigma,
            "wall_s_off": wall_off,
            "wall_s_on": wall_on,
            "time_to_solution_speedup": wall_off / wall_on,
            "time_to_solution_windows": {
                "complex": {"used": 3, "excluded": 0},
                "solvent": {"used": 3, "excluded": 0},
            },
        },
        "note": "an invented note of the file",
    }


def rotate(point: tuple[float, float, float], angle: float) -> tuple[float, float, float]:
    """绕 (1, 1, 1) 方向转 angle 弧度（Rodrigues 公式）。
    Rotate by angle radians about the (1, 1, 1) direction (Rodrigues' formula)."""
    k = 1.0 / math.sqrt(3.0)
    x, y, z = point
    dot = k * (x + y + z)
    cross = (k * (z - y), k * (x - z), k * (y - x))
    c, s = math.cos(angle), math.sin(angle)
    moved = [v * c + cr * s + k * dot * (1.0 - c) for v, cr in zip(point, cross, strict=True)]
    return moved[0], moved[1], moved[2]


def make_frames(displace_last_nm: float = 0.0, box_nm: float = 5.0, n_frames: int = 4) -> Json:
    """一个帧文件：八个 C-alpha 排成一条不规则的链（外加两个不是 C-alpha 的原子），跨在盒子的边界
    上。每一帧是第一帧的刚体转动加平移；displace_last_nm 不为零时，最后一帧的第四个 C-alpha 另外
    沿 x 挪这么远。坐标按 demo1 的编码写：int16 小端，base64，数值 = 坐标 / 盒子边长 x 32767。
    A frames file: eight C-alpha atoms in an irregular chain (plus two atoms that are no
    C-alpha) lying across the box boundary. Every frame is the first one moved rigidly (rotation
    and translation); with displace_last_nm non-zero the fourth C-alpha of the last frame is
    moved that far along x in addition. Coordinates are written in demo1's encoding: int16
    little-endian in base64, value = coordinate / box length x 32767."""
    rng = random.Random(11)
    chain = [(0.0, 0.0, 0.0)]
    for _ in range(7):
        last = chain[-1]
        chain.append(
            (last[0] + 0.30, last[1] + rng.uniform(-0.2, 0.2), last[2] + rng.uniform(-0.2, 0.2))
        )
    names = ["N", "CA", "CA", "CA", "CA", "CA", "CA", "CA", "CA", "O"]
    base = [(-0.1, 0.1, 0.0), *chain, (2.3, 0.1, 0.1)]

    def encode(angle: float, shift: float, last: bool) -> bytes:
        values: list[int] = []
        for index, point in enumerate(base):
            x, y, z = rotate(point, angle)
            if last and index == 4:
                x += displace_last_nm
            for coordinate in (x + box_nm - 1.0 + shift, y + 2.5, z + 2.5):
                wrapped = coordinate % box_nm  # 卷回盒子里 / wrapped into the box
                values.append(int(round(wrapped / box_nm * 32767.0)))
        return struct.pack("<%dh" % len(values), *values)

    def arm(scale: float) -> Json:
        raw = b"".join(
            encode(scale * 0.2 * k, 0.05 * k, last=(k == n_frames - 1)) for k in range(n_frames)
        )
        return {
            "n_frames": n_frames,
            "n_atoms": len(base),
            "time_ps": [25.0 * (k + 1) for k in range(n_frames)],
            "box_nm": [[box_nm, box_nm, box_nm]] * n_frames,
            "encoding": "int16le-base64",
            "xyz": base64.b64encode(raw).decode("ascii"),
        }

    return {
        "schema": 2,
        "selection": "an invented selection",
        "atoms": {
            "element": [name[0] for name in names],
            "name": names,
            "resname": ["ALA"] * len(names),
            "resid": [1, 1, 2, 3, 4, 5, 6, 7, 8, 8],
            "chain": ["A"] * len(names),
        },
        "arms": {"off": arm(1.0), "on": arm(-1.5)},
    }


def full_set() -> dict[str, Json]:
    """默认的全套五个结果文件（文件名不带扩展名 -> 内容），彼此对得上。
    The default full set of the five result files (file name without extension -> content);
    they agree with one another."""
    return {
        "demo1_simple_md": make_demo1(),
        "demo2_md_on_off": make_demo2(),
        "demo3_fep_complex": make_leg("complex", *COMPLEX_LEG),
        "demo3_fep_solvent": make_leg("solvent", *SOLVENT_LEG),
        "demo3_fep_binding": make_binding(),
    }


def write_results(folder: Path, **files: Json | None) -> Path:
    """把给出的文件写进 folder；没给的按默认全套写，值为 None 的不写。每个文件的修改时间设成
    WRITTEN（编造的"写出时间"），这样报告里的时间不随运行测试的时刻变。
    Write the given files into folder; a file that is not given is written from the default
    full set, and a file given as None is left out. Every file gets WRITTEN as its modification
    time (the invented "written" time), so the dates of the report do not depend on when the
    tests run."""
    full: dict[str, Json | None] = dict(full_set())
    full.update(files)
    folder.mkdir(parents=True, exist_ok=True)
    for stem, data in full.items():
        if data is not None:
            path = folder / (stem + ".json")
            path.write_text(json.dumps(data), encoding="utf-8")
            os.utime(path, (epoch(WRITTEN), epoch(WRITTEN)))
    return folder


def report(folder: Path, *options: str, lang: str = "en") -> str:
    """生成报告并返回它的文本；退出码不是 0 就让测试失败。
    Generate the report and return its text; any exit status but 0 fails the test."""
    status = rr.main([str(folder), "--quiet", "--lang", lang, *options])
    assert status == 0
    return (folder / "REPORT.md").read_text(encoding="utf-8")


def section(text: str, title: str) -> str:
    """标题里含 title 的那个二级小节的正文（到下一个二级标题为止）。
    The body of the level-two section whose heading contains title (up to the next level-two
    heading)."""
    parts = re.split(r"(?m)^## ", text)
    found = [part for part in parts[1:] if title in part.splitlines()[0]]
    assert len(found) == 1, "section %r: %d matches" % (title, len(found))
    return found[0]


def table_row(text: str, first_cell: str) -> list[str]:
    """第一格等于 first_cell 的第一行表格的各格内容。
    The cells of the first table row whose first cell equals first_cell."""
    for line in text.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells and cells[0] == first_cell:
                return cells
    raise AssertionError("no table row starting with %r" % first_cell)


# ==============================================================================================
# 2. 出口和选项 / exits and options
# ==============================================================================================
def test_no_result_file_exits_3_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """结果目录里一个认得的文件都没有：退出码 3，不写报告，控制台说出它找的是哪些文件。
    No known file in the results folder: exit status 3, no report, and the console names the
    files that were looked for."""
    (tmp_path / "unrelated.json").write_text("{}", encoding="utf-8")
    assert rr.main([str(tmp_path)]) == 3
    assert not (tmp_path / "REPORT.md").exists()
    out = capsys.readouterr().out
    assert "demo2_md_on_off.json" in out and "demo3_fep_binding.json" in out


def test_a_folder_that_does_not_exist_exits_3(tmp_path: Path) -> None:
    """结果目录不存在也是"没有结果文件"：退出码 3，不抛异常，也不创建这个目录。
    A results folder that does not exist is "no result file" as well: exit status 3, no
    exception, and the folder is not created."""
    missing = tmp_path / "nowhere"
    assert rr.main([str(missing), "--quiet"]) == 3
    assert not missing.exists()


def test_report_is_written_into_the_results_folder(tmp_path: Path) -> None:
    """默认写到 RESULTS_DIR/REPORT.md，退出码 0，七个小节都在，结论是第一节。
    By default the report goes to RESULTS_DIR/REPORT.md with exit status 0, all seven sections
    are there, and the headline is the first of them."""
    write_results(tmp_path / "res")
    write_results(tmp_path / "other")
    text = report(tmp_path / "res", "--compare", str(tmp_path / "other"))
    headings = re.findall(r"(?m)^## (.*)$", text)
    assert len(headings) == 7
    for position, word in enumerate(
        ("Headline", "demo2", "demo1", "demo3", "measured", "Run to run", "Where")
    ):
        assert word in headings[position], headings
    assert headings[0].startswith("1.") and headings[6].startswith("7.")


def test_the_headline_is_on_the_first_screen(tmp_path: Path) -> None:
    """打开报告先看到结果：结论紧跟在横幅的两段话后面，前面没有任何表格；环境表、命令和代码指纹在
    各个 demo 之后。结论下面直接是基准集的表（没有参照体系）和 ddG 的小表。
    Opening the report shows the results first: the headline follows the two paragraphs of the
    banner with no table before it, and the environment table, the commands and the code
    fingerprints come after the demos. Right under the headline are the table of the benchmark
    set (without the reference systems) and the small ddG table."""
    for lang in ("en", "both"):
        text = report(write_results(tmp_path / lang), lang=lang)
        lead = text.split("\n## ")[0]
        assert not [line for line in lead.splitlines() if line.startswith("|")]
        assert len(lead.splitlines()) <= 12, lead
        assert "Example GPU 9000" in lead and "fedcba9876543210" not in lead
        assert text.index("Headline") < text.index("Example CPU 77")
        assert text.index("ΔG (kcal/mol)") < text.index("Example CPU 77")
    head = section(text, "Headline")
    assert table_row(head, "alpha")[1:] == [
        "30,000",
        "20.0",
        "200",
        "10.00×",
        "9.92×–10.12×",
        "干净 / clean",
    ]
    assert table_row(head, "MCL1")[4:] == ["12.40× †", "12.30×–12.55×", "带标记 / flagged"]
    assert "| tiny |" not in head and "| water_box |" not in head
    assert table_row(head, "ΔΔG_bind (kcal/mol)")[1:] == ["+3.00 ± 0.50", "+4.90 ± 0.50"]


def test_section_numbers_in_the_text_match_the_headings(tmp_path: Path) -> None:
    """正文里说"见第 N 节"的地方，第 N 节确实是它说的那一节（各节换过顺序，这些数字不能写死成旧的）。
    Where the text says "see section N", section N is the one it means (the sections were
    reordered once; these numbers must not be left at their old values)."""
    folder = write_results(tmp_path, demo3_fep_binding=None)
    text = report(folder, "--compare", str(folder))
    number = {word: section(text, word).split(".")[0] for word in ("demo2", "demo3", "measured")}
    head = section(text, "Headline")
    assert "table of section %s)" % number["demo2"] in head
    assert "see section %s" % number["demo3"] in head
    assert "section %s" % number["measured"] in text.split("\n## ")[0]
    assert "see section %s)" % number["demo2"] in section(text, "Run to run")


def test_out_and_also_write_identical_copies(tmp_path: Path) -> None:
    """--out 换掉默认的位置（中间缺的目录会建出来），--also 再写一份一模一样的。
    --out replaces the default place (missing folders in between are created) and --also writes
    a second, identical copy."""
    write_results(tmp_path / "res")
    out, also = tmp_path / "deep" / "er" / "mine.md", tmp_path / "copy.local.md"
    status = rr.main([str(tmp_path / "res"), "--quiet", "--out", str(out), "--also", str(also)])
    assert status == 0
    assert not (tmp_path / "res" / "REPORT.md").exists()
    assert out.read_bytes() == also.read_bytes()
    assert b"\r" not in out.read_bytes()  # LF 行尾 / LF line endings


def test_console_summary_and_quiet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """不加 --quiet 时控制台有一段小结（报告写到了哪里、几句结论）；加了就什么都不打印。
    Without --quiet the console carries a short summary (where the report went and the
    headline); with it nothing is printed."""
    write_results(tmp_path)
    assert rr.main([str(tmp_path), "--lang", "en"]) == 0
    out = capsys.readouterr().out
    assert "REPORT.md" in out and "10.00×" in out
    assert len(out.splitlines()) < 30
    assert rr.main([str(tmp_path), "--quiet"]) == 0
    assert capsys.readouterr().out == ""


def test_language_switch(tmp_path: Path) -> None:
    """--lang en 的报告里没有汉字；--lang zh 的没有英文的句子；both（默认）两种都有，而表格只有一份。
    The report of --lang en holds no Chinese character; that of --lang zh no English sentence;
    both (the default) holds the two, and the tables only once."""
    write_results(tmp_path)
    (tmp_path / "demo1_frames.json").write_text(json.dumps(make_frames()), encoding="utf-8")
    english = report(tmp_path, lang="en")
    # 汉字的范围 U+4E00 到 U+9FFF / the range of Chinese characters, U+4E00 to U+9FFF
    assert not re.search("[%s-%s]" % (chr(0x4E00), chr(0x9FFF)), english)
    chinese = report(tmp_path, lang="zh")
    assert "仅限本机" in chinese and "LOCAL ONLY" not in chinese
    assert "not a converged prediction" not in chinese
    assert rr.main([str(tmp_path), "--quiet"]) == 0
    both = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "仅限本机" in both and "LOCAL ONLY" in both
    count = lambda text: sum(1 for line in text.splitlines() if line.startswith("|"))  # noqa: E731
    assert count(both) == count(english) == count(chinese)


# ==============================================================================================
# 3. 横幅和环境 / banner and environment
# ==============================================================================================
def test_banner_says_local_only_with_the_licence_reason(tmp_path: Path) -> None:
    """报告一开头就说"仅限本机"和原因（许可证第 2.12 条），在任何一个数之前。
    The report opens with "local only" and the reason (section 2.12 of the licence), before any
    number."""
    text = report(write_results(tmp_path))
    head = text.split("## ")[0]
    assert "LOCAL ONLY" in head and "2.12" in head and "git" in head
    assert "×" not in head and "ns/day" not in head


def test_when_and_where_come_from_the_environment_blocks(tmp_path: Path) -> None:
    """时间带 UTC 偏移；GPU、驱动、OpenMM、插件、CUDA 运行库、精度、WSL、指纹和每个 demo 的命令都在。
    The date carries its UTC offset; GPU, driver, OpenMM, plugin, CUDA runtime, precision, WSL,
    the fingerprints and the command of each demo are all there."""
    part = section(report(write_results(tmp_path)), "measured")
    for expected in (
        "2031-02-03 04:05:06 +0130",
        "2031-02-03 05:00:00 +0130",
        "Example GPU 9000",
        "999.99",
        "9.9 (abcdef012345)",
        "nv_openmm_plugin 9.9.9",
        "cudart 99.1.2",
        "mixed",
        "0123456789abcdef",
        "fedcba9876543210",
        "bash in_env.sh python demo1_simple_md.py --invented-option 2",
        "bash in_env.sh python demo2_md_on_off.py --invented-option 1",
        "bash in_env.sh python demo3_fep_on_off.py --invented-option 3",
    ):
        assert expected in part, expected
    assert table_row(part, "WSL")[1] == "yes"


def test_started_last_window_and_written_are_three_different_times(tmp_path: Path) -> None:
    """environment.date 是 demo 开始的时刻，不是结果写出的时刻：表里把它叫"开始"，另有两栏给出
    文件里最后一个计时窗口的结束时间和文件的修改时间（写出时间），都按文件记下的 UTC 偏移写。横幅
    下面那段话说出整次测量从什么时候到什么时候。
    environment.date is the moment a demo started, not the moment its result was written: the
    table calls it "started", and two more columns give the end of the last timed window in the
    file and the file's modification time (when it was written), both in the UTC offset the
    file records. The paragraph under the banner says from when to when the whole run lasted."""
    folder = write_results(tmp_path)
    late = folder / "demo3_fep_binding.json"
    os.utime(late, (epoch("2031-02-03 08:09:10"), epoch("2031-02-03 08:09:10")))
    text = report(folder)
    part = section(text, "measured")
    header = next(line for line in part.splitlines() if line.startswith("| result file"))
    assert "run started" in header and "file written" in header and "recorded" not in header
    assert "last timed window ended" in header
    demo1 = table_row(part, "`demo1_simple_md.json`")
    assert demo1[1:4] == [
        "2031-02-03 04:05:06 +0130",
        "2031-02-03 04:09:40 +0130",
        "2031-02-03 07:00:00 +0130",
    ]
    binding = table_row(part, "`demo3_fep_binding.json`")
    assert binding[1] == "2031-02-03 06:00:00 +0130" and binding[2].startswith("n/a")
    assert binding[3] == "2031-02-03 08:09:10 +0130"
    lead = text.split("\n## ")[0]
    assert "from 2031-02-03 04:05:06 +0130" in lead and "to 2031-02-03 08:09:10 +0130" in lead


def test_a_modification_time_before_the_run_is_not_called_the_time_of_writing(
    tmp_path: Path,
) -> None:
    """复制文件而不保留时间戳会改掉修改时间。修改时间比这次运行的开始（或者文件里最后一个计时窗口）
    还早时，它不可能是写出的时间：报告照样写出它，但说明这一点，并且不用它来说整次测量到什么时候
    为止。
    Copying a file without keeping its time stamps changes the modification time. One that lies
    before the start of the run (or before the last timed window in the file) cannot be when the
    file was written: the report still gives it, says so, and does not use it for the end of
    the whole run."""
    folder = write_results(tmp_path)
    for name in ("demo3_fep_binding.json", "demo3_fep_solvent.json", "demo3_fep_complex.json"):
        os.utime(folder / name, (epoch("2031-02-03 05:59:00"), epoch("2031-02-03 05:59:00")))
    os.utime(folder / "demo1_simple_md.json", (epoch("2031-02-03 04:09:00"),) * 2)
    text = report(folder)
    part = section(text, "measured")
    assert "not when it was written" in table_row(part, "`demo3_fep_binding.json`")[3]
    assert "not when it was written" in table_row(part, "`demo1_simple_md.json`")[3]
    assert table_row(part, "`demo2_md_on_off.json`")[3] == "2031-02-03 07:00:00 +0130"
    assert "to 2031-02-03 07:00:00 +0130" in text.split("\n## ")[0]


def test_times_without_a_usable_utc_offset_are_written_in_utc(tmp_path: Path) -> None:
    """环境块里没有 UTC 偏移（或者写得认不出来）时，计时窗口和修改时间按 UTC 写出来，不抛异常。
    Without a UTC offset in the environment block (or with one that cannot be read) the timed
    window and the modification time are written in UTC, and nothing raises."""
    demo1 = make_demo1()
    demo1["environment"]["utc_offset"] = "somewhere"
    part = section(report(write_results(tmp_path, demo1_simple_md=demo1)), "measured")
    row = table_row(part, "`demo1_simple_md.json`")
    assert row[2] == "2031-02-03 02:39:40 +0000" and row[3] == "2031-02-03 05:30:00 +0000"


def test_environments_that_differ_are_listed_per_file(tmp_path: Path) -> None:
    """各个文件的环境不一样时（这里是驱动），报告把每个值和它出自哪个文件都写出来，不挑一个。
    When the environments of the files differ (the driver, here) the report lists every value
    with the files it comes from instead of picking one."""
    demo1 = make_demo1()
    demo1["environment"]["gpu"]["driver"] = "111.11"
    part = section(report(write_results(tmp_path, demo1_simple_md=demo1)), "measured")
    driver = " ".join(table_row(part, "driver"))
    assert "111.11 (demo1)" in driver and "999.99 (demo2" in driver


def test_simulated_run_is_announced(tmp_path: Path) -> None:
    """模拟运行（ON 是插件 API 后面的原版 OpenMM）在横幅里就说出来，并且说明比值不代表 cuPotential。
    A simulated run (ON is stock OpenMM behind the plugin's API) is announced in the banner,
    with the statement that the ratios say nothing about cuPotential."""
    demo2 = make_demo2()
    demo2["environment"]["simulated"] = True
    text = report(write_results(tmp_path, demo2_md_on_off=demo2))
    head = text.split("## ")[0]
    assert "SIMULATED" in head and "demo2_md_on_off.json" in head
    assert "SIMULATED" in section(text, "demo2")
    assert "SIMULATED" not in report(write_results(tmp_path / "real"))


# ==============================================================================================
# 4. 结论 / headline
# ==============================================================================================
def test_headline_gives_clean_and_flagged_ranges_separately(tmp_path: Path) -> None:
    """基准集的四个体系：干净的两个是 10.00 到 11.00，带标记的两个是 12.40 到 13.60；参照体系
    （18.00 和 10.40）不进这个范围；带说明（clock_mismatch）的运行仍然算干净的。
    The four systems of the benchmark set: the two clean ones span 10.00 to 11.00, the two
    flagged ones 12.40 to 13.60; the reference systems (18.00 and 10.40) stay out of the range;
    a run with a note (clock_mismatch) still counts as clean."""
    head = section(report(write_results(tmp_path)), "Headline")
    assert re.search(r"2 clean runs[^;.]*10\.00× to 11\.00×", head)
    assert re.search(r"2 flagged runs[^;.]*12\.40× to 13\.60×", head)
    assert "18.00" not in head and "10.40" not in head
    assert "6 systems" in head and "3 clean" in head and "3 flagged" in head


def test_headline_sigmas_ddg_experiment_and_time(tmp_path: Path) -> None:
    """demo1 的三个 sigma、demo3 的 ddG（带误差）、ON 减 OFF 是几个 sigma、离实验值多远、到拿到
    结果的时间，都出现在结论里，而且是算出来的数。
    The three sigmas of demo1, ddG of demo3 with errors, ON minus OFF in sigma, the distance
    from experiment and the time to solution are all in the headline, as computed numbers."""
    head = section(report(write_results(tmp_path)), "Headline")
    for expected in ("-1.00 σ", "+2.00 σ", "+3.00 σ", "largest magnitude is 3.00 σ"):
        assert expected in head, expected
    assert "+3.00 ± 0.50" in head and "+4.90 ± 0.50" in head
    assert "+1.90 ± 0.71" in head and "+2.69 σ" in head
    assert "-2.00" in head and "+5.00" in head and "+6.90" in head
    assert "10.0 and 13.8 times the arm's own standard error" in head
    assert "3.00×" in head and "7.5 min" in head and "2.5 min" in head


def test_headline_says_what_its_plus_minus_and_sigma_are(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """结论是会被单独引用的一段，所以 demo3 那句自己说明 ± 和 σ 是什么（demo1 那句本来就说了），
    不让读者翻到两百行以后去找；控制台上的小结是同一句话。
    The headline is the part that gets quoted on its own, so the demo3 sentence itself says
    what its ± and σ are (the demo1 sentence always did) instead of sending the reader two
    hundred lines down; the summary on the console is the same sentence."""
    folder = write_results(tmp_path)
    bullet = next(
        line for line in section(report(folder), "Headline").splitlines() if "ΔΔG_bind is" in line
    )
    assert "± = MBAR standard error, the two legs in quadrature" in bullet
    assert "σ = the combined standard error of the two arms" in bullet
    assert bullet.index("+2.69 σ") < bullet.index("± = MBAR") < bullet.index("Experiment")
    chinese = section(report(folder, lang="zh"), "结论")
    assert "± 是 MBAR 的标准误，两支按平方和合并" in chinese
    assert rr.main([str(folder), "--lang", "en"]) == 0
    assert "± = MBAR standard error" in capsys.readouterr().out


def test_headline_makes_no_verdict_about_experiment(tmp_path: Path) -> None:
    """离实验值多远只报数，不下结论：没有"agrees"、"good"、"accurate"这样的词。
    The distance from experiment is reported as numbers without a verdict: no word like
    "agrees", "good" or "accurate"."""
    head = section(report(write_results(tmp_path)), "Headline").lower()
    for word in ("agree", "good", "accurate", "excellent", "confirm"):
        assert word not in head, word


def test_headline_says_what_is_missing(tmp_path: Path) -> None:
    """只有 demo1 的目录：结论里 demo2 和 demo3 各有一句 n/a，带着缺的文件名。
    A folder with demo1 only: the headline has an n/a line each for demo2 and demo3 that names
    the missing file."""
    folder = write_results(
        tmp_path,
        demo2_md_on_off=None,
        demo3_fep_complex=None,
        demo3_fep_solvent=None,
        demo3_fep_binding=None,
    )
    head = section(report(folder), "Headline")
    assert re.search(r"n/a[^\n]*demo2_md_on_off\.json", head)
    assert re.search(r"n/a[^\n]*demo3_fep_binding\.json", head)
    assert "-1.00 σ" in head


# ==============================================================================================
# 5. demo2
# ==============================================================================================
def test_demo2_table_order_marks_and_notes(tmp_path: Path) -> None:
    """基准集在前（按原子数），参照体系在后；带标记的运行写出每条路径的标记；说明在说明那一栏，
    不进判定。
    The benchmark set comes first (by atom count), the reference systems after it; a flagged run
    shows the flags of each arm; a note sits in the notes column and stays out of the verdict."""
    part = section(report(write_results(tmp_path)), "demo2")
    order = [name for name in re.findall(r"(?m)^\| ([A-Za-z0-9_]+) \| [0-9,]+ \|", part)]
    assert order[:6] == ["MCL1", "alpha", "gamma", "beta", "tiny", "water_box"]
    mcl1 = table_row(part, "MCL1")
    assert mcl1[1:5] == ["20,000", "32.5", "403", "12.40× †"]
    assert "unstable" in mcl1[7] and "noisy" in mcl1[7] and "cpu_contention" in mcl1[7]
    assert "OFF" in mcl1[7] and "ON" in mcl1[7] and "clean" not in mcl1[7]
    assert "clock_mismatch" in mcl1[8] and "clock_mismatch" not in mcl1[7]
    alpha = table_row(part, "alpha")
    assert alpha[4] == "10.00×" and alpha[7] == "clean" and "clock_mismatch" in alpha[8]
    assert table_row(part, "beta")[8] == "-"


def test_demo2_envelope_and_per_repeat_range(tmp_path: Path) -> None:
    """包络和各次重复的加速比范围各占一栏，都是文件里的数四舍五入到两位小数。
    The envelope and the range of the per-repeat speedups have a column each, both the file's
    values rounded to two decimals."""
    alpha = table_row(section(report(write_results(tmp_path)), "demo2"), "alpha")
    assert alpha[5] == "9.05×–11.05×"
    assert alpha[6] == "9.92×–10.12×"


def test_demo2_bounds_are_named_by_bounds_kind(tmp_path: Path) -> None:
    """每条路径的上下界带着文件里写的名字（min-max 或 p05-p95），不由报告自己猜。
    The bounds of each arm carry the name the file gives them (min-max or p05-p95); the report
    does not guess."""
    demo2 = make_demo2()
    demo2["systems"][1]["runs"]["npt"]["on"]["bounds_kind"] = "p05-p95"
    part = section(report(write_results(tmp_path, demo2_md_on_off=demo2)), "demo2")
    rows = [line for line in part.splitlines() if line.startswith("| beta |")]
    arms = {
        cells[1]: cells
        for cells in ([c.strip() for c in row.strip("|").split("|")] for row in rows)
    }
    assert "min-max" in arms["OFF"][3] and "15.2–16.8" in arms["OFF"][3]
    assert "p05-p95" in arms["ON"][3] and "167–185" in arms["ON"][3]
    assert arms["OFF"][5] == "0.0640" and arms["ON"][6] == "900" and arms["ON"][7] == "250.0"


def test_demo2_accuracy_tables(tmp_path: Path) -> None:
    """精度：ON 对 OFF（Prolate 和 PME 分裂，各有能量和力），以及每个引擎对收敛的参照。
    Accuracy: ON against OFF (Prolate and PME splitting, energy and forces each) and each engine
    against the converged reference."""
    part = section(report(write_results(tmp_path)), "demo2")
    assert "an invented converged reference" in part
    rows = [line for line in part.splitlines() if line.startswith("| alpha |")]
    joined = " ".join(rows)
    for expected in ("3.0e-09", "7.0e-08", "2.0e-10", "6.0e-09", "4.0e-08", "1.0e-08", "4.5e-08"):
        assert expected in joined, expected


def test_demo2_flags_and_notes_are_explained_with_the_files_thresholds(tmp_path: Path) -> None:
    """出现过的标记和说明各有一行解释，阈值取自文件（这里是编造的 7 %、12 %、1.4、6 %）；没出现过的
    标记不解释。
    Every flag and note that occurs has a line of explanation, with the thresholds taken from
    the file (the invented 7 %, 12 %, 1.4 and 6 % here); a flag that does not occur is not
    explained."""
    part = section(report(write_results(tmp_path)), "demo2")
    assert "7 %" in " ".join(table_row(part, "`unstable`"))
    assert "12 %" in " ".join(table_row(part, "`noisy`"))
    assert "1.4" in " ".join(table_row(part, "`cpu_contention`"))
    mismatch = table_row(part, "`clock_mismatch`")
    assert "6 %" in " ".join(mismatch) and mismatch[1] == "note"
    assert table_row(part, "`noisy`")[1] == "flag"
    assert "`repeats_disagree`" not in part and "`disturbed`" not in part
    # 标记出现在哪条路径的哪些体系上 / on which arm of which systems a flag occurs
    assert re.search(r"OFF: MCL1, tiny", " ".join(table_row(part, "`noisy`")))


def test_older_file_with_clock_mismatch_as_a_flag_is_taken_at_its_word(tmp_path: Path) -> None:
    """旧文件把 clock_mismatch 记在 flags.run 里、没有 notes：报告按文件说的把它当标记。
    An older file keeps clock_mismatch under flags.run and has no notes: the report takes the
    file at its word and shows it as a flag."""
    demo2 = make_demo2()
    run = demo2["systems"][4]["runs"]["npt"]  # alpha
    del run["notes"]
    run["flags"]["run"], run["clean"] = ["clock_mismatch"], False
    part = section(report(write_results(tmp_path, demo2_md_on_off=demo2)), "demo2")
    alpha = table_row(part, "alpha")
    assert alpha[4] == "10.00× †" and "clock_mismatch" in alpha[7] and alpha[8] == "-"
    assert table_row(part, "`clock_mismatch`")[1] == "flag"


def test_interrupted_demo2_is_said(tmp_path: Path) -> None:
    """文件里还留着 "incomplete"（运行被中断）：报告说出来，并写出最后完成的一步。
    The file still carries "incomplete" (the run was interrupted): the report says so and names
    the last completed step."""
    demo2 = make_demo2()
    demo2["incomplete"] = {"last_step": "gamma npt off repeat 2", "note": "invented"}
    demo2["systems"] = demo2["systems"][:3]
    demo2["summary"] = {"n_requested": 6, "n_runs": 3, "n_clean": 1, "n_flagged": 2}
    text = report(write_results(tmp_path, demo2_md_on_off=demo2))
    part = section(text, "demo2")
    assert "interrupted" in part and "gamma npt off repeat 2" in part
    assert "interrupted" in section(text, "Headline")
    assert "3 of the 6 requested" in part


def test_missing_arm_skipped_system_and_errors_are_said(tmp_path: Path) -> None:
    """少一条路径的运行没有加速比（n/a，带原因）；被跳过的体系和记录下来的错误照原话写出来。
    A run with one arm missing has no speedup (n/a with the reason); a skipped system and a
    recorded error are quoted as the file words them."""
    demo2 = make_demo2()
    demo2["systems"][1]["runs"]["npt"] = make_run(16.0, None)  # beta
    demo2["systems"][1]["errors"] = {"npt": "an invented error text"}
    demo2["systems"][5] = {
        "name": "gamma",
        "group": BENCHMARK,
        "n_atoms": 40000,
        "skipped": "an invented reason to skip",
    }
    text = report(write_results(tmp_path, demo2_md_on_off=demo2))
    part = section(text, "demo2")
    beta = table_row(part, "beta")
    assert beta[2] == "16.0" and beta[3].startswith("n/a") and beta[4].startswith("n/a")
    assert "missing_arm" in beta[7]
    assert "an invented error text" in part and "an invented reason to skip" in part
    assert table_row(part, "gamma")[4].startswith("n/a")
    assert re.search(r"1 flagged run[^s][^;.]*12\.40×", section(text, "Headline"))


# ==============================================================================================
# 6. demo1
# ==============================================================================================
def test_demo1_means_errors_and_sigmas(tmp_path: Path) -> None:
    """每条路径的后半段均值和块标准误、ON 减 OFF 及其 sigma、吞吐、轨迹长度。
    Per arm the second-half means with block standard errors, ON minus OFF with its sigma, the
    throughput and the trajectory length."""
    part = section(report(write_results(tmp_path)), "demo1")
    temperature = table_row(part, "temperature (K)")
    assert temperature[1:] == ["400.50 ± 0.60", "399.50 ± 0.80", "-1.00", "-1.00 σ"]
    density = table_row(part, "density (g/mL)")
    assert density[1:] == ["1.5000 ± 0.0030", "1.5100 ± 0.0040", "+0.0100", "+2.00 σ"]
    energy = table_row(part, "potential energy (kJ/mol)")
    assert energy[1:] == ["-200,000 ± 500", "-196,100 ± 1,200", "+3,900", "+3.00 σ"]
    speed = table_row(part, "throughput, p50 (ns/day)")
    assert speed[1].startswith("90.0 ") and "81.0–99.0" in speed[1] and speed[2].startswith("630 ")
    assert "100 ps" in part and "43,210" in part and "one run per arm" in part
    assert "7.00×" in part


def test_demo1_structure_from_the_frames_file(tmp_path: Path) -> None:
    """有帧文件时报告给出每条路径最后一帧的 C-alpha RMSD 和最大的 RMSF；没有时用一句话说明。
    With the frames file the report gives the C-alpha RMSD of the last frame and the largest
    RMSF of each arm; without it one sentence says so."""
    folder = write_results(tmp_path)
    without = section(report(folder), "demo1")
    assert "demo1_frames.json" in without and "RMSD" not in without.replace("RMSD and RMSF", "")
    (folder / "demo1_frames.json").write_text(json.dumps(make_frames(0.2)), encoding="utf-8")
    part = section(report(folder), "demo1")
    rmsd = table_row(part, "Cα RMSD of the last frame (Å)")
    assert 0.3 < float(rmsd[1]) < 0.75 and 0.3 < float(rmsd[2]) < 0.75
    assert "100 ps" in " ".join(rmsd) or "100 ps" in part
    rmsf = table_row(part, "largest Cα RMSF (Å)")
    assert rmsf[1].endswith("(A 4)") and rmsf[2].endswith("(A 4)")


def test_demo1_structure_wording_edges(tmp_path: Path) -> None:
    """帧的时间照设置值的写法写（75 ps，不是 75.0 ps）；帧文件里的残基号是 null 时写 "?"，不写
    "None"。
    The time of the frames is written the way a setting is (75 ps, not 75.0 ps); a residue number
    that is null in the frames file is written "?", not "None"."""
    folder = write_results(tmp_path)
    frames = make_frames(0.2, n_frames=3)
    frames["atoms"]["resid"] = [None] * 10
    (folder / "demo1_frames.json").write_text(json.dumps(frames), encoding="utf-8")
    part = section(report(folder), "demo1")
    assert "up to 75 ps" in part
    rmsf = table_row(part, "largest Cα RMSF (Å)")
    assert rmsf[1].endswith("(A ?)") and "None" not in part


def test_rigid_motion_has_zero_rmsd_even_across_the_periodic_boundary() -> None:
    """帧只是刚体转动加平移时，叠合后的 RMSD 和 RMSF 是 0（只剩 int16 量化的误差），即使链被周期性
    边界切开。
    When the frames are rigid rotations and translations only, RMSD and RMSF after
    superposition are 0 (the quantisation of int16 is all that is left), even though the chain
    is cut by the periodic boundary."""
    structure = rr.ca_structure(make_frames(0.0))
    assert structure["reason"] == "" and structure["n_ca"] == 8
    for arm in ("off", "on"):
        record = structure["arms"][arm]
        assert record["n_frames"] == 4 and record["time_end_ps"] == 100.0
        assert record["rmsd_end"] < 0.02 and record["rmsd_max"] < 0.02 and record["rmsf_max"] < 0.02


def test_one_displaced_atom_gives_the_expected_rmsd() -> None:
    """最后一帧里一个原子挪了 0.2 nm：RMSD 不超过不叠合时的值 2 Å / sqrt(8)，也不会小到它的一半。
    One atom moved by 0.2 nm in the last frame: the RMSD is at most the value without
    superposition, 2 Å / sqrt(8), and not as small as half of it."""
    record = rr.ca_structure(make_frames(0.2))["arms"]["off"]
    upper = 2.0 / math.sqrt(8.0)
    assert 0.5 * upper < record["rmsd_end"] <= upper + 0.01
    assert record["rmsf_max_at"] == ("A", 4)


def test_superpose_is_a_rotation_never_a_reflection() -> None:
    """superpose 把刚体运动过的坐标叠回原处；镜像不是旋转，叠不回去。
    superpose brings rigidly moved coordinates back; a mirror image is no rotation and does not
    come back."""
    rng = random.Random(5)
    reference = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(12)]
    moved = [[v + 3.0 for v in rotate((p[0], p[1], p[2]), 1.1)] for p in reference]
    back = rr.superpose(moved, reference)
    assert (
        max(
            abs(a - b)
            for row, ref in zip(back, reference, strict=True)
            for a, b in zip(row, ref, strict=True)
        )
        < 1e-9
    )
    mirrored = [[-p[0], p[1], p[2]] for p in reference]
    back = rr.superpose(mirrored, reference)
    assert (
        max(
            abs(a - b)
            for row, ref in zip(back, reference, strict=True)
            for a, b in zip(row, ref, strict=True)
        )
        > 0.1
    )


def test_frames_file_that_cannot_be_used_is_explained(tmp_path: Path) -> None:
    """帧文件坏了、或者里面的 C-alpha 不到四个：报告说明原因，不抛异常。
    A broken frames file, or one with fewer than four C-alpha atoms: the report gives the
    reason and does not raise."""
    folder = write_results(tmp_path)
    (folder / "demo1_frames.json").write_text("{not json", encoding="utf-8")
    assert "could not be read" in section(report(folder), "demo1")
    frames = make_frames()
    frames["atoms"]["name"] = ["N"] * 10
    (folder / "demo1_frames.json").write_text(json.dumps(frames), encoding="utf-8")
    assert "fewer than four" in section(report(folder), "demo1")
    frames = make_frames()
    frames["arms"]["on"]["xyz"] = frames["arms"]["on"]["xyz"][:40]
    (folder / "demo1_frames.json").write_text(json.dumps(frames), encoding="utf-8")
    part = section(report(folder), "demo1")
    assert table_row(part, "Cα RMSD of the last frame (Å)")[2].startswith("n/a")


# ==============================================================================================
# 7. demo3
# ==============================================================================================
def test_demo3_leg_tables(tmp_path: Path) -> None:
    """每一支：体系和原子数、窗口数和长度、dG 和误差、ON 减 OFF 的 sigma、最小重叠、吞吐和各窗口的
    加速比范围、一次性开销、到拿到结果的时间及其比值、用了几个窗口。
    Per leg: system and atoms, windows and their length, dG with error, ON minus OFF in sigma,
    the smallest overlap, throughput with the per-window speedup range, the one-off cost, the
    time to solution with its ratio, and the windows used."""
    part = section(report(write_results(tmp_path)), "demo3")
    assert "lig_a -> lig_b (complex leg)" in part and "30,000" in part and "3,000" in part
    assert "3 windows" in part and "100 ps" in part
    complex_part = part.split("### ")[1]
    dg = table_row(complex_part, "ΔG (kcal/mol)")
    assert dg[1:3] == ["+40.00 ± 0.30", "+40.90 ± 0.30"]
    assert "+0.90 ± 0.42" in dg[3] and "+2.12 σ" in dg[3]
    assert table_row(complex_part, "smallest neighbour overlap")[1:3] == ["0.375", "0.375"]
    speed = table_row(complex_part, "dynamics throughput, median over windows (ns/day)")
    assert speed[1].startswith("120 ") and speed[2].startswith("720 ")
    assert "5.50×–6.50×" in speed[3]
    one_off = table_row(complex_part, "one-off cost (s): Context + first use + first sweep = total")
    assert one_off[1] == "7.00 + 3.00 + 5.00 = 15.0" and one_off[2] == "9.00 + 4.00 + 6.00 = 19.0"
    solution = table_row(complex_part, "time to solution, measured")
    assert solution[1] == "300 s (5.0 min)" and solution[2] == "100.0 s"
    assert "3.00×" in solution[3]
    assert "3 of 3" in " ".join(table_row(complex_part, "windows used by the comparison"))


def test_one_off_parts_that_do_not_add_up_as_printed_say_so(tmp_path: Path) -> None:
    """一次性开销的各项和合计各自舍入。不到 1 秒的项写三位小数（小数位数随这一项的大小定：1 秒起
    两位，10 秒起一位）；写出来的各项加起来不等于写出来的合计时，旁边注明"各项分别舍入"，加得起来时
    不注。
    The parts of the one-off cost and their total are rounded separately. A part below one second
    gets three decimals (the decimals follow the size of the part: two from 1 s, one from 10 s);
    when the parts as printed do not add up to the total as printed, "parts rounded separately"
    is said next to them, and nothing is said when they do add up."""
    leg = make_leg("complex", *COMPLEX_LEG)
    leg["engines"]["off"]["one_off_s"] = {
        "context_s": 1.004,
        "first_use_s": 1.004,
        "first_sweep_s": 1.004,
        "total_s": 3.012,
    }
    leg["engines"]["on"]["one_off_s"] = {
        "context_s": 6.5,
        "first_use_s": 0.0456,
        "first_sweep_s": 0.25,
        "total_s": 6.7956,
    }
    part = section(report(write_results(tmp_path, demo3_fep_complex=leg)), "demo3").split("### ")[1]
    one_off = table_row(part, "one-off cost (s): Context + first use + first sweep = total")
    assert one_off[1] == "1.00 + 1.00 + 1.00 = 3.01 (parts rounded separately)"
    assert one_off[2] == "6.50 + 0.046 + 0.250 = 6.80"


def test_break_evens_are_labelled_extrapolated(tmp_path: Path) -> None:
    """两个盈亏平衡点（共享 Context、每窗口一个 Context）都写出来，旁边有 extrapolated 这个词，
    说法和结果文件自己的一样（由这一次运行做的线性外推）；"ON 始终领先"和"ON 永远不领先"用文字
    说，不写数。
    Both break-evens (shared Contexts, one Context per window) are given next to the word
    "extrapolated", worded as the result file words it (a linear extrapolation from this one
    run); "ON always ahead" and "ON never ahead" are said in words, without a number."""
    part = section(report(write_results(tmp_path)), "demo3")
    lines = [line for line in part.splitlines() if "5.50 ps" in line]
    assert lines and all("extrapolat" in line and "33.3 ps" in line for line in lines)
    assert all("linear extrapolation from this one run" in line for line in lines)
    assert "linear model fitted" not in part
    leg = make_leg("complex", *COMPLEX_LEG)
    solution = leg["comparison"]["time_to_solution"]
    solution["break_even_ps_per_window"] = {"shared": None, "per_window": None}
    solution["break_even_reason"] = {"shared": "on_always_ahead", "per_window": "on_never_ahead"}
    part = section(report(write_results(tmp_path / "b", demo3_fep_complex=leg)), "demo3")
    line = next(line for line in part.splitlines() if "ahead at every window length" in line)
    assert "extrapolat" in line and "never ahead" in line


def test_hamiltonian_check_compares_the_largest_values_with_the_limits(tmp_path: Path) -> None:
    """哈密顿量检查：每种分裂取各个 lambda 里最大的差，和限值并排写；超限时写 OUTSIDE，并且写出
    文件自己的判定。
    The Hamiltonian check: per splitting the largest difference over the lambdas next to its
    limit; OUTSIDE when a limit is exceeded, and the file's own verdict is given."""
    part = section(report(write_results(tmp_path)), "demo3").split("### ")[1]
    prolate = table_row(part, "prolate (the splitting of this run)")
    assert prolate[1:5] == ["4.0e-08 (3.0e-07)", "6.0e-06 (5.0e-05)", "2.0e-05 (5.0e-04)", "within"]
    assert table_row(part, "pme")[1:5] == [
        "7.0e-09 (1.0e-07)",
        "3.0e-07 (4.0e-06)",
        "9.0e-08 (4.0e-06)",
        "within",
    ]
    assert "hamiltonian_check_ok = true" in part
    leg = make_leg("complex", *COMPLEX_LEG)
    leg["hamiltonian_check"][1]["prolate"]["rel_force_rmse"] = 2.5e-4
    leg["hamiltonian_check_ok"] = False
    part = section(report(write_results(tmp_path / "b", demo3_fep_complex=leg)), "demo3")
    prolate = table_row(part.split("### ")[1], "prolate (the splitting of this run)")
    assert prolate[2] == "2.5e-04 (5.0e-05)" and prolate[4] == "OUTSIDE"
    assert "hamiltonian_check_ok = false" in part


def test_excluded_windows_and_recorded_problems_are_listed(tmp_path: Path) -> None:
    """被剔除的窗口带着原因列出来；文件记下的问题、没跑完的阶段照原话写出来。
    Excluded windows are listed with their reasons; problems the file recorded and a stage that
    is not complete are quoted as the file words them."""
    leg = make_leg("solvent", *SOLVENT_LEG)
    leg["comparison"]["n_windows_used"] = 2
    leg["comparison"]["windows_excluded"] = [{"index": 1, "reason": "an invented disturbance"}]
    leg["recorded_problems"] = ["an invented problem"]
    leg["stage"] = "sampling"
    part = section(report(write_results(tmp_path, demo3_fep_solvent=leg)), "demo3").split("### ")[2]
    used = " ".join(table_row(part, "windows used by the comparison"))
    assert "2 of 3" in used and "window 1" in used and "an invented disturbance" in used
    assert "an invented problem" in part and "sampling" in part and "not complete" in part


def test_leg_without_free_energies_is_said(tmp_path: Path) -> None:
    """ON 失败、没有自由能的一支：dG 是 n/a（带原因），失败的阶段和原话写出来，报告照常写完。
    A leg whose ON arm failed and has no free energy: dG is n/a with the reason, the stage and
    the words of the failure are given, and the report is written to the end."""
    leg = make_leg("complex", *COMPLEX_LEG)
    del leg["engines"]["on"]
    leg["on_failed"] = {"stage": "window 2", "error": "an invented failure"}
    leg["comparison"] = {"void_reason": "an invented void reason"}
    text = report(write_results(tmp_path, demo3_fep_complex=leg, demo3_fep_binding=None))
    part = section(text, "demo3").split("### ")[1]
    dg = table_row(part, "ΔG (kcal/mol)")
    assert dg[1] == "+40.00 ± 0.30" and dg[2].startswith("n/a") and dg[3].startswith("n/a")
    assert (
        "window 2" in part and "an invented failure" in part and "an invented void reason" in part
    )
    assert "Where everything is" in text


def test_binding_summary(tmp_path: Path) -> None:
    """结合自由能的小结：每一支每条路径的 dG、ddG 及误差、ON 减 OFF 的 sigma、实验值和出处、计算值
    减实验值（kcal/mol 和这条路径自己的标准误的倍数）、总时间和比值，以及"不是收敛的预测"这句话。
    The binding summary: dG of each leg per arm, ddG with error, ON minus OFF in sigma,
    experiment with its source, computed minus experiment (in kcal/mol and in the arm's own
    standard errors), the total wall time with its ratio, and the sentence "not a converged
    prediction"."""
    part = section(report(write_results(tmp_path)), "demo3").split("### ")[3]
    assert table_row(part, "ΔG, complex leg (kcal/mol)")[1:] == ["+40.00 ± 0.30", "+40.90 ± 0.30"]
    assert table_row(part, "ΔG, solvent leg (kcal/mol)")[1:] == ["+37.00 ± 0.40", "+36.00 ± 0.40"]
    assert table_row(part, "ΔΔG_bind = complex - solvent (kcal/mol)")[1:] == [
        "+3.00 ± 0.50",
        "+4.90 ± 0.50",
    ]
    assert table_row(part, "computed - experiment (kcal/mol)")[1:] == ["+5.00", "+6.90"]
    assert table_row(part, "the same in the arm's own standard errors")[1:] == ["10.0", "13.8"]
    assert table_row(part, "wall time, both legs")[1:] == ["450 s (7.5 min)", "150 s (2.5 min)"]
    assert "-2.00 kcal/mol" in part and "an invented dataset" in part
    assert "+1.90 ± 0.71" in part and "+2.69 σ" in part and "3.00×" in part
    assert "not a converged prediction" in part and "TARGET-X" in part


def test_binding_file_missing_is_said(tmp_path: Path) -> None:
    """没有 demo3_fep_binding.json：两支照常报告，小结那里说明文件不在，不自己拼一个 ddG。
    Without demo3_fep_binding.json the two legs are reported as usual and the summary says the
    file is not there; no ddG is pieced together."""
    part = section(report(write_results(tmp_path, demo3_fep_binding=None)), "demo3")
    assert "+40.00 ± 0.30" in part
    summary = part.split("### ")[3]
    assert "demo3_fep_binding.json" in summary and "n/a" in summary and "+3.00" not in summary


# ==============================================================================================
# 8. 不完整的输入 / incomplete input
# ==============================================================================================
def test_null_missing_and_non_finite_values_become_na_with_the_reason(tmp_path: Path) -> None:
    """null、缺键、NaN 各自变成 n/a，括号里是各自的原因；没有一个变成 0，也不抛异常。
    null, a missing key and NaN each become n/a with their own reason in brackets; none becomes
    0 and nothing raises."""
    demo2 = make_demo2()
    beta = demo2["systems"][1]["runs"]["npt"]
    beta["speedup"] = None
    del beta["speedup_low"]
    beta["speedup_per_repeat_min"] = float("nan")
    beta["off"]["ns_per_day"] = "fast"
    part = section(report(write_results(tmp_path, demo2_md_on_off=demo2)), "demo2")
    row = table_row(part, "beta")
    assert row[2] == "n/a (not a number in the file)"
    assert row[4] == "n/a (null in the file)"
    assert row[5] == "n/a (not in the file)"
    assert row[6] == "n/a (not a finite number in the file)"


@pytest.mark.parametrize(
    "stem",
    [
        "demo1_simple_md",
        "demo2_md_on_off",
        "demo3_fep_complex",
        "demo3_fep_solvent",
        "demo3_fep_binding",
    ],
)
def test_any_single_file_alone_gives_a_report(tmp_path: Path, stem: str) -> None:
    """五个文件里只有任何一个在：照样写出报告（退出码 0），别的部分说明文件不在。
    With any single one of the five files present a report is still written (exit status 0), and
    the other parts say that their file is not there."""
    names = (
        "demo1_simple_md",
        "demo2_md_on_off",
        "demo3_fep_complex",
        "demo3_fep_solvent",
        "demo3_fep_binding",
    )
    folder = write_results(tmp_path, **{name: None for name in names if name != stem})
    text = report(folder, "--compare", str(tmp_path / "does_not_exist"))
    absent = [name for name in names if name != stem]
    assert all("%s.json" % name in text for name in absent)
    assert text.count("n/a") >= 3


@pytest.mark.parametrize("damage", ["empty", "blocks", "types", "list", "text"])
def test_damaged_files_never_raise(tmp_path: Path, damage: str) -> None:
    """文件是空对象、少了整块、块的类型不对、根本不是对象、不是 JSON：报告都写得出来。
    A file that is an empty object, lacks whole blocks, has blocks of the wrong type, is no
    object at all or no JSON: a report is written in every case."""
    files: dict[str, Any] = {}
    for stem, data in full_set().items():
        if damage == "empty":
            files[stem] = {}
        elif damage == "blocks":
            for key in (
                "environment",
                "settings",
                "comparison",
                "engines",
                "results",
                "summary",
                "experiment",
            ):
                data.pop(key, None)
            files[stem] = data
        elif damage == "types":
            files[stem] = {
                key: "text" if isinstance(value, (dict, list)) else [value]
                for key, value in data.items()
            }
        else:
            files[stem] = data
    folder = write_results(tmp_path, **files)
    if damage == "list":
        (folder / "demo2_md_on_off.json").write_text("[1, 2, 3]", encoding="utf-8")
    if damage == "text":
        (folder / "demo3_fep_binding.json").write_text("{broken", encoding="utf-8")
        (folder / "demo1_simple_md.json").write_bytes(b"\xff\xfe\x00not utf-8")
    text = report(folder, "--compare", str(folder), lang="both")
    assert "n/a" in text
    if damage == "text":
        assert "could not be read" in text


def test_quick_run_is_called_a_control_flow_check(tmp_path: Path) -> None:
    """--quick 的运行不是测量：报告在那个 demo 的小节里说明。
    A --quick run is no measurement: the report says so in the section of that demo."""
    demo2 = make_demo2()
    demo2["settings"]["quick"] = True
    text = report(write_results(tmp_path, demo2_md_on_off=demo2))
    assert "--quick" in section(text, "demo2") and "--quick" in section(text, "Headline")
    assert "--quick" not in section(text, "demo1")


def test_a_result_file_saved_with_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    """用 Windows 的编辑器另存过的结果文件开头可能带 UTF-8 的 BOM：照样读得了，不算"读不了"。
    A result file re-saved by a Windows editor may begin with a UTF-8 byte order mark: it is
    read all the same and not called unreadable."""
    folder = write_results(
        tmp_path,
        demo2_md_on_off=None,
        demo3_fep_complex=None,
        demo3_fep_solvent=None,
        demo3_fep_binding=None,
    )
    path = folder / "demo1_simple_md.json"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    text = report(folder)
    assert "-1.00 σ" in section(text, "Headline")
    assert "demo1_simple_md.json could not be read" not in text


def test_absurd_but_finite_numbers_do_not_break_the_layout(tmp_path: Path) -> None:
    """文件里的数是有限的但荒唐（均值 1e308）时：不把它写成三百位数字，由它算出来的量溢出时写
    n/a，不写 inf 或 nan。
    A number of the file that is finite but absurd (a mean of 1e308) is not written out as three
    hundred digits, and a quantity computed from it that overflows is written n/a, never inf or
    nan."""
    demo1 = make_demo1()
    demo1["results"]["on"]["temperature_k"]["mean"] = 1e308
    demo1["results"]["off"]["temperature_k"]["mean"] = -1e308
    del demo1["comparison"]["temperature_diff_k"], demo1["comparison"]["temperature_diff_sigma"]
    binding = make_binding()
    binding["engines"]["on"]["ddg_bind_kcal_mol"] = 1e308
    binding["engines"]["on"]["ddg_bind_sigma"] = 1e-308
    del binding["comparison"]["on_minus_experiment_sigma"]
    folder = write_results(tmp_path, demo1_simple_md=demo1, demo3_fep_binding=binding)
    text = report(folder, "--compare", str(folder), lang="both")
    assert max(len(word) for word in text.split()) < 200
    assert not re.search(r"(?<![A-Za-z])(inf|nan)(?![A-Za-z])", text)
    row = table_row(section(text, "demo1"), "温度 (K) / temperature (K)")
    assert "1.000e+308" in row[2] and row[3].startswith("n/a") and row[4].startswith("n/a")
    # 溢出的那个 σ 不参加"绝对值最大的是"：剩下的两个里最大的是 3.00。
    # The σ that overflowed takes no part in "the largest magnitude": of the two that are left
    # the largest is 3.00.
    assert "the largest magnitude is 3.00 σ" in section(text, "Headline")


# ==============================================================================================
# 9. --compare
# ==============================================================================================
def slower_off(data: Json, factor: float) -> Json:
    """另一次运行：OFF 这一路整体慢到 factor 倍，ON 不变，加速比跟着变。
    Another run: the OFF arm is slower by factor throughout, ON is unchanged, and the speedups
    follow."""
    other = copy.deepcopy(data)
    for system in other["systems"]:
        run = system["runs"]["npt"]
        run["off"]["ns_per_day"] *= factor
        run["speedup"] = run["on"]["ns_per_day"] / run["off"]["ns_per_day"]
    return other


def test_compare_table_and_the_arm_that_moved(tmp_path: Path) -> None:
    """对照表逐个体系给出两次的加速比、变化的百分比和两条路径两次的中位数；那句话说出相差多少、
    动的是哪条路径（这里另一次的 OFF 慢到 0.8 倍，所以这次的加速比低 20 %，动的是 OFF）。那句话
    说的是基准集的四个体系，并且说明它们两次都测了；参照体系另有一个分句，不会只出现在表里。
    The table gives, per system, the speedup of both runs, the change in per cent and the
    medians of both arms in both runs; the sentence says how far the runs are apart and which
    arm moved (the OFF arm of the other run is slower by a factor of 0.8 here, so this run's
    speedups are 20 % lower and the arm that moved is OFF). The sentence is about the four
    systems of the benchmark set and says that all of them were measured in both runs; the
    reference systems get a clause of their own instead of appearing in the table only."""
    write_results(tmp_path / "here")
    write_results(tmp_path / "there", demo2_md_on_off=slower_off(make_demo2(), 0.80))
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "there")), "Run to run")
    alpha = table_row(part, "alpha")
    assert alpha[1:4] == ["10.00×", "12.50×", "-20.0 %"]
    assert alpha[4:7] == ["20.0", "16.0", "+25.0 %"] and alpha[7:10] == ["200", "200", "+0.0 %"]
    sentence = next(line for line in part.splitlines() if "moved" in line)
    assert (
        "Over the 4 systems of the JACS / FEP+ benchmark set (all measured in both runs)"
        in sentence
    )
    assert "20.0 %" in sentence
    assert "lower here in 4" in sentence and re.search(r"moved more is OFF", sentence)
    assert "+25.0 %" in sentence and "+0.0 %" in sentence
    assert "The other 2 systems (reference systems): -20.0 %" in sentence
    assert "2031-02-03 05:00:00 +0130" in part


def test_compare_sentence_says_how_many_systems_it_covers(tmp_path: Path) -> None:
    """基准集里有一个体系在另一次运行里没有加速比时，那句话说"4 个里的 3 个"，不让人以为基准集只有
    3 个体系；参照体系各自的变化从最小到最大写出来（带正负号）。
    When one system of the benchmark set has no speedup in the other run the sentence says "3 of
    the 4" instead of suggesting a set of 3; the changes of the reference systems are given from
    the smallest to the largest, with their signs."""
    other = slower_off(make_demo2(), 0.80)
    other["systems"][1]["runs"]["npt"] = make_run(16.0, None)  # beta
    tiny = other["systems"][0]["runs"]["npt"]
    tiny["off"]["ns_per_day"] = 27.0
    tiny["speedup"] = 20.0
    write_results(tmp_path / "here")
    write_results(tmp_path / "there", demo2_md_on_off=other)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "there")), "Run to run")
    sentence = next(line for line in part.splitlines() if "moved" in line)
    assert (
        "(3 of them have a speedup in both runs)" in sentence and "Over the 4 systems" in sentence
    )
    assert "The other 2 systems (reference systems): -20.0 % to -10.0 %" in sentence


def test_compare_demo1_is_compared_too(tmp_path: Path) -> None:
    """两个目录都有 demo1 时，对照那一节也比 demo1：两条路径两次的 p50 和变化、比值、两次各自的三个
    σ；另一个目录没有 demo1 时用一句话说明（和 demo3 一样）。
    With demo1 in both folders the run-to-run section compares demo1 as well: the p50 of each
    arm in both runs with its change, the ratio, and the three σ of each run; without demo1 in
    the other folder one sentence says so (as for demo3)."""
    other = make_demo1()
    other["results"]["off"]["ns_per_day_p50"] = 100.0
    other["comparison"]["speed_ratio"] = 6.3
    other["comparison"]["temperature_diff_sigma"] = 0.25
    write_results(tmp_path / "here")
    write_results(tmp_path / "there", demo1_simple_md=other)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "there")), "Run to run")
    assert [line for line in part.splitlines() if line.startswith("### ")] == [
        "### demo2",
        "### demo1",
        "### demo3",
    ]
    demo1 = part.split("### ")[2]
    assert table_row(demo1, "OFF throughput, p50 (ns/day)")[1:] == ["90.0", "100", "-10.0 %"]
    assert table_row(demo1, "ON throughput, p50 (ns/day)")[1:] == ["630", "630", "+0.0 %"]
    assert table_row(demo1, "p50 ratio ON ÷ OFF")[1:] == ["7.00×", "6.30×", "+11.1 %"]
    assert table_row(demo1, "ON - OFF, temperature (in σ)")[1:] == ["-1.00 σ", "+0.25 σ", "-"]
    assert table_row(demo1, "ON - OFF, density (in σ)")[1:3] == ["+2.00 σ", "+2.00 σ"]
    assert "one trajectory per arm" in demo1
    write_results(tmp_path / "bare", demo1_simple_md=None)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "bare")), "Run to run")
    assert re.search(r"n/a[^\n]*demo1_simple_md\.json", part.split("### ")[2])


def test_compare_gives_started_and_written_of_both_runs(tmp_path: Path) -> None:
    """对照一节的时间表里，两次运行各有"开始"和"写出"两栏。
    The table of dates of the run-to-run section has a "started" and a "written" column for each
    of the two runs."""
    write_results(tmp_path / "here")
    there = write_results(tmp_path / "there")
    for path in there.glob("*.json"):
        os.utime(path, (epoch("2031-02-03 09:00:00"),) * 2)
    part = section(report(tmp_path / "here", "--compare", str(there)), "Run to run")
    header = next(line for line in part.splitlines() if line.startswith("| result file"))
    assert header.count("started") == 2 and header.count("written") == 2
    assert "recorded" not in header
    assert table_row(part, "`demo2_md_on_off.json`")[1:] == [
        "2031-02-03 05:00:00 +0130",
        "2031-02-03 07:00:00 +0130",
        "2031-02-03 05:00:00 +0130",
        "2031-02-03 09:00:00 +0130",
    ]


def test_compare_demo3_and_missing_parts(tmp_path: Path) -> None:
    """另一个目录有 demo3 时给出两次的 ddG；没有时用一句话说明；另一个目录是空的也不抛异常。
    With demo3 in the other folder the ddG of both runs is given; without it one sentence says
    so; an empty other folder does not raise either."""
    write_results(tmp_path / "here")
    other = make_binding()
    other["engines"]["on"]["ddg_bind_kcal_mol"] = 6.33
    write_results(tmp_path / "there", demo3_fep_binding=other)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "there")), "Run to run")
    on = table_row(part, "ON")
    assert on[1:3] == ["+4.90 ± 0.50", "+6.33 ± 0.50"] and on[3].startswith("-1.43")
    write_results(tmp_path / "bare", demo3_fep_binding=None)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "bare")), "Run to run")
    assert re.search(r"n/a[^\n]*demo3_fep_binding\.json", part) and "alpha" in part
    (tmp_path / "empty").mkdir()
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "empty")), "Run to run")
    assert "demo2_md_on_off.json" in part and "alpha" not in part


def test_compare_says_when_the_two_runs_differ_in_environment_or_code(tmp_path: Path) -> None:
    """两次运行的环境或代码指纹不一样时，对照那一节说出哪里不一样。
    When the two runs differ in environment or code fingerprints the run-to-run section says
    where."""
    write_results(tmp_path / "here")
    other = make_demo2()
    other["environment"]["gpu"]["driver"] = "111.11"
    other["environment"]["code"]["cupo_common.py"] = "aaaaaaaaaaaaaaaa"
    write_results(tmp_path / "there", demo2_md_on_off=other)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "there")), "Run to run")
    assert "111.11" in part and "999.99" in part and "cupo_common.py" in part


def test_compare_marks_the_flagged_results_of_each_run(tmp_path: Path) -> None:
    """对照表里，每次运行里带标记的加速比各自带着 †：这次的 gamma 带标记，另一次的 gamma 是干净的。
    In the run-to-run table a flagged speedup carries † in the run it is flagged in: gamma is
    flagged in this run and clean in the other."""
    write_results(tmp_path / "here")
    other = make_demo2()
    other["systems"][5] = make_system("gamma", 40000, BENCHMARK, make_run(25.0, 340.0))
    write_results(tmp_path / "there", demo2_md_on_off=other)
    part = section(report(tmp_path / "here", "--compare", str(tmp_path / "there")), "Run to run")
    assert table_row(part, "gamma")[1:3] == ["13.60× †", "13.60×"]
    assert "Clean results: 3 of 6 in this run, 4 of 6 in the other run." in part


# ==============================================================================================
# 10. 文件在哪里、指纹、重复的话 / where the files are, fingerprints, repeated words
# ==============================================================================================
def test_where_section_lists_files_and_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """最后一节列出结果目录里 demo 写的文件，并给出重画图、建网页、重新生成报告的命令（重新生成的
    命令带着这次用过的 --compare、--out、--also）。说"以前的运行留在 results_archive/"的那句话只在
    项目目录里真有这个目录时才写，而且不替 git 说话。
    The last section lists the files the demos wrote into the results folder and gives the
    commands to redraw the figures, to build the page and to regenerate the report (the latter
    with the --compare, --out and --also of this call). The sentence about earlier runs under
    results_archive/ is written only when the project folder really has that folder, and it
    makes no statement on behalf of git."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(rr, "HERE", str(project))
    folder = write_results(tmp_path / "res")
    for name in ("demo2_md_on_off.png", "demo2_md_on_off.svg", "demo1_final_on.pdb", "notes.txt"):
        (folder / name).write_bytes(b"x")
    out, also = tmp_path / "mine.md", tmp_path / "copy.md"
    options = ["--compare", str(tmp_path / "other"), "--out", str(out), "--also", str(also)]
    assert rr.main([str(folder), "--quiet", "--lang", "en", *options]) == 0
    part = section(out.read_text(encoding="utf-8"), "Where")
    assert "results_archive" not in part
    (project / "results_archive").mkdir()
    assert rr.main([str(folder), "--quiet", "--lang", "en", *options]) == 0
    part = section(out.read_text(encoding="utf-8"), "Where")
    assert "results_archive/" in part and "ignored by git" not in part
    assert table_row(part, "`demo2_md_on_off`")[1] == ".json .png .svg"
    assert table_row(part, "`demo1_final_on`")[1] == ".pdb"
    assert "notes" not in part
    for expected in ("plot_on_off.py", "build.sh", "bundle.html"):
        assert expected in part, expected
    command = re.search(r"`(python report_results\.py [^`]*)`", part)
    assert command and " --compare " in command.group(1)
    assert " --out " in command.group(1) and " --also " in command.group(1)
    assert "mine.md" in command.group(1) and "copy.md" in command.group(1)


def test_code_fingerprints_are_compared_with_the_files_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指纹的定义是文件内容 sha256 的前 16 位；指纹表的最后一栏说出它和项目目录里现在的文件相同、
    不同，还是找不到这个文件。
    A fingerprint is the first 16 hex digits of the sha256 of the file; the last column of the
    fingerprint table says whether it is the same as the file in the project folder now,
    differs from it, or whether that file is not found."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "same.py").write_bytes(b"print('an invented module')\n")
    (project / "changed.py").write_bytes(b"print('changed after the run')\n")
    known = rr.fingerprint(str(project / "same.py"))
    assert known == hashlib.sha256(b"print('an invented module')\n").hexdigest()[:16]
    assert rr.fingerprint(str(project / "gone.py")) is None
    monkeypatch.setattr(rr, "HERE", str(project))
    demo1 = make_demo1()
    demo1["environment"]["code"] = {
        "same.py": known,
        "changed.py": "0000000000000000",
        "gone.py": "1111111111111111",
    }
    part = section(report(write_results(tmp_path / "res", demo1_simple_md=demo1)), "measured")
    assert table_row(part, "`same.py`")[3] == "same"
    assert table_row(part, "`changed.py`")[3] == "differs"
    assert table_row(part, "`gone.py`")[3] == "file not found"
    # "不同"只说明磁盘上的不是测量时的那个版本，不说明它是之后被改的。
    # "differs" only says that the file on disk is not the measured version, not that it was
    # changed afterwards.
    assert "is not the version that was measured" in part and "was changed after" not in part


def test_words_shared_by_both_legs_are_quoted_once(tmp_path: Path) -> None:
    """两支的结果文件里一样的原话（"到拿到结果的时间"包括什么、不包括什么）只引一次；文件自己的
    说明和报告的那句话说的是同一件事时，不再引一遍。
    Words that are the same in the files of both legs (what the time to solution includes and
    excludes) are quoted once; the file's own note is not quoted again when it says what the
    sentence of the report says anyway."""
    part = section(report(write_results(tmp_path)), "demo3")
    assert part.count("an invented list of what is included") == 1
    assert part.count("an invented list of what is excluded") == 1
    assert part.count("an invented note of the file") == 1
    binding = make_binding()
    binding["note"] = (
        "one edge with short windows: a comparison of ON with OFF and a plausibility check "
        "against experiment, not a converged prediction"
    )
    leg = make_leg("solvent", *SOLVENT_LEG)
    leg["comparison"]["time_to_solution"]["includes"] = "another invented list"
    folder = write_results(tmp_path / "b", demo3_fep_binding=binding, demo3_fep_solvent=leg)
    part = section(report(folder), "demo3")
    assert part.count("not a converged prediction") == 1 and "own note" not in part
    assert "another invented list" in part and "an invented list of what is included" in part


# ==============================================================================================
# 11. 约定 / conventions
# ==============================================================================================
@pytest.mark.parametrize(
    ("value", "text"),
    [
        (4321.987, "4,322"),
        (876.54, "877"),
        (98.437, "98.4"),
        (7.8765, "7.88"),
        (12345.6, "12,346"),
        (7654321.0, "7,654,321"),
        (999.96, "1,000"),
        (0.0, "0"),
    ],
)
def test_throughput_is_rounded_to_three_or_four_significant_digits(value: float, text: str) -> None:
    """吞吐：1000 以上四位有效数字，以下三位，带千位分隔符；从 10000 起整数部分写全（12345.6 写成
    12,346，不写成看上去是精确值的 12,350）。
    Throughput: four significant digits from 1000 on, three below, with a thousands separator;
    from 10000 on the integer part is written in full (12345.6 as 12,346, not as a 12,350 that
    looks exact)."""
    assert rr.fmt_throughput(value) == text


def test_speedups_and_energies_have_two_decimals() -> None:
    """加速比和能量都是两位小数；能量带正负号；舍入成 0 的负数写成 0，不写成 -0。
    Speedups and energies have two decimals; an energy carries its sign; a negative number that
    rounds to 0 is written 0, not -0."""
    assert rr.fmt_ratio(2.3456) == "2.35×"
    assert rr.fmt_energy(7.4567) == "+7.46"
    assert rr.fmt_energy(-0.0449) == "-0.04"
    assert rr.fmt_energy(-0.001) == "+0.00"
    assert rr.fmt_percent(-0.04) == "+0.0 %"
    assert rr.fmt_sigma(-0.004) == "+0.00 σ"
    assert rr.fixed(1)(-0.04) == "0.0"


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (lambda: rr.fmt_throughput(62.25), "62.3"),
        (lambda: rr.fmt_throughput(2468.5), "2,469"),
        (lambda: rr.fmt_count(6234.5), "6,235"),
        (lambda: rr.fmt_count(6232.5), "6,233"),
        (lambda: rr.fixed(1)(6.25), "6.3"),
        (lambda: rr.fixed(1)(6.35), "6.4"),
        (lambda: rr.fmt_ratio(7.125), "7.13×"),
        (lambda: rr.fmt_energy(-0.125), "-0.13"),
        (lambda: rr.fmt_exp(2.25e-7), "2.3e-07"),
        (lambda: rr.fmt_exp(9.96e-5), "1.0e-04"),
        (lambda: rr.fmt_seconds(130.5), "131 s (2.2 min)"),
    ],
)
def test_ties_are_rounded_half_up_everywhere(written: Any, expected: str) -> None:
    """恰好在两个可写的数正中间的值一律进位（四舍五入），不"取偶"：否则同一张表里 6232.5 写成
    6,232 而 6234.5 写成 6,235，看上去像是算错了。这里的数是编造的。
    A value exactly half-way between two printable numbers always rounds up (half-up), never
    half-even: otherwise one table shows 6232.5 as 6,232 and 6234.5 as 6,235, which looks like a
    mistake. The numbers here are invented."""
    assert written() == expected


def test_only_the_standard_library_is_imported() -> None:
    """report_results.py 只导入标准库：没有 conda 环境的普通 Python 也能生成报告。
    report_results.py imports the standard library only, so a plain Python without the conda
    environment can generate the report as well."""
    tree = ast.parse((PROJECT_DIR / "report_results.py").read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            modules.add((node.module or "").split(".")[0])
    assert modules <= set(sys.stdlib_module_names), sorted(modules - set(sys.stdlib_module_names))


def test_a_console_that_cannot_print_chinese_does_not_crash(tmp_path: Path) -> None:
    """控制台的编码是 cp1252（打印不了中文）时，脚本照常结束，报告是完整的 UTF-8。
    With a console encoding of cp1252 (which cannot print Chinese) the script ends normally and
    the report is complete UTF-8."""
    write_results(tmp_path)
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    # 这里起的是真的脚本，它会去问真的 git；--allow-unignored 让结果不取决于临时目录在不在某个
    # 仓库里。
    # This starts the real script, which asks the real git; --allow-unignored makes the outcome
    # independent of whether the temporary folder lies inside some repository.
    done = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "report_results.py"),
            str(tmp_path),
            "--allow-unignored",
        ],
        capture_output=True,
        env=env,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "REPORT.md" in done.stdout.decode("utf-8", "replace")
    assert "仅限本机" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def test_a_place_git_does_not_ignore_is_refused_before_anything_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """报告里全是实测值。git 说目标位置没有被忽略时：什么都不写（--out 和 --also 两份都不写），
    退出码 1，控制台说明原因和 --allow-unignored；被忽略、或者 git 答不上来（不在仓库里）时照常写，
    不警告。
    The report consists of measured values. When git says the target is not ignored, nothing is
    written (neither the --out nor the --also copy), the exit status is 1, and the console gives
    the reason and names --allow-unignored; when the target is ignored, or git cannot tell
    (outside a repository), the report is written as usual without a warning."""
    folder = write_results(tmp_path / "res")
    out, also = tmp_path / "tracked_place" / "REPORT.md", tmp_path / "RESULTS.local.md"
    options = [str(folder), "--lang", "en", "--out", str(out), "--also", str(also)]
    # git 只不忽略第一个位置：第二个位置也不能写。
    # git only fails to ignore the first place: the second one must not be written either.
    monkeypatch.setattr(rr, "git_ignores", lambda path: "tracked_place" not in str(path))
    assert rr.main(options) == 1
    captured = capsys.readouterr()
    assert not out.exists() and not out.parent.exists() and not also.exists()
    assert "--allow-unignored" in captured.err and "2.12" in captured.err
    assert "REPORT.md" in captured.err and captured.out == ""
    for answer in (True, None):
        monkeypatch.setattr(rr, "git_ignores", lambda path, answer=answer: answer)
        assert rr.main(options) == 0
        captured = capsys.readouterr()
        assert out.exists() and also.exists() and captured.err == ""
        assert "--allow-unignored" not in out.read_text(encoding="utf-8")


def test_allow_unignored_writes_warns_and_says_so_in_the_banner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """加了 --allow-unignored 才写到 git 不忽略的位置：控制台警告"不要提交"，报告的横幅也写明这一份
    在哪个没被忽略的位置。
    Only with --allow-unignored is a report written to a place git does not ignore: the console
    warns "do not commit", and the banner of the report names the unignored place of this copy."""
    folder = write_results(tmp_path / "res")
    out = tmp_path / "docs" / "REPORT.md"
    monkeypatch.setattr(rr, "git_ignores", lambda path: False)
    status = rr.main([str(folder), "--lang", "en", "--out", str(out), "--allow-unignored"])
    captured = capsys.readouterr()
    assert status == 0 and "do not commit" in captured.err
    head = out.read_text(encoding="utf-8").split("\n## ")[0]
    assert "--allow-unignored" in head and "docs/REPORT.md" in head and "do not commit" in head


def test_the_banner_instructs_and_does_not_claim(tmp_path: Path) -> None:
    """横幅说"只把它放在 git 忽略的位置"，这在哪里都成立；它不说"本报告只写在 git 忽略的位置"
    （脚本并不总是知道），也不替许可证加上"即 NVIDIA 之外"、"带出 NVIDIA"、"对外披露"这类说法。
    The banner says "keep it only in places git ignores", which holds wherever the report is;
    it does not say "this report is written only to places git ignores" (the script does not
    always know that), and it does not add "i.e. outside NVIDIA" to the licence, nor any other
    wording that makes NVIDIA the boundary ("leave NVIDIA" and its Chinese forms)."""
    for lang in ("en", "zh"):
        head = report(write_results(tmp_path / lang), lang=lang).split("\n## ")[0]
        assert "written only to" not in head and "只写在" not in head
        assert "outside NVIDIA" not in head and "NVIDIA 之外" not in head
        assert "leave NVIDIA" not in head and "带出 NVIDIA" not in head and "对外披露" not in head
    assert "keep it only in places git ignores" in report(tmp_path / "en").split("\n## ")[0]
    assert "third parties without NVIDIA's prior written permission" in report(tmp_path / "en")


def test_git_is_asked_before_the_target_folder_exists(tmp_path: Path) -> None:
    """问 git 的那个函数在目标目录还不存在时也答得出来（报告是在写之前检查的）：被 .gitignore 列出
    的位置是 True，没列出的是 False，不在任何仓库里是 None。需要 PATH 上有 git，没有就跳过。
    The function that asks git has an answer before the target folder exists (the report is
    checked before it is written): True for a place .gitignore lists, False for one it does not
    list, None outside any repository. Needs git on PATH and is skipped without it."""
    if shutil.which("git") is None:
        pytest.skip("no git on PATH")
    repo = tmp_path / "repo"
    repo.mkdir()
    done = subprocess.run(
        ["git", "init", "-q", str(repo)], capture_output=True, check=False, timeout=60
    )
    if done.returncode != 0:
        pytest.skip("git init failed: %s" % done.stderr.decode("utf-8", "replace"))
    (repo / ".gitignore").write_text("local/\nRESULTS.local.md\n", encoding="utf-8")
    assert REAL_GIT_IGNORES(str(repo / "local" / "deep" / "REPORT.md")) is True
    assert REAL_GIT_IGNORES(str(repo / "RESULTS.local.md")) is True
    assert REAL_GIT_IGNORES(str(repo / "docs" / "REPORT.md")) is False
    assert REAL_GIT_IGNORES(str(repo / "README.md")) is False
    assert not (repo / "local").exists() and not (repo / "docs").exists()
    # 临时目录的上级如果碰巧在某个仓库里，这一条说明不了什么，所以只在 git 也说不在仓库里时才断言。
    # Should the parent of the temporary folder happen to lie inside a repository this last case
    # proves nothing, so it is asserted only when git itself says there is no repository.
    outside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(tmp_path),
        capture_output=True,
        check=False,
        timeout=60,
    )
    if outside.returncode != 0:
        assert REAL_GIT_IGNORES(str(tmp_path / "elsewhere" / "REPORT.md")) is None


@pytest.mark.parametrize(
    "name", ["demo2_md_on_off.json", "demo3_fep_binding.json", "demo1_frames.json", "notes.md"]
)
def test_a_result_file_is_never_replaced_by_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    """--out 或 --also 指到一个结果文件（或者任何已经存在而不是报告的文件）上：拒绝，退出码 1，那个
    文件一个字节都不变，另一份报告也不写。结果文件丢了，只能在 GPU 上把那个 demo 重跑一遍。
    --out or --also pointed at a result file (or at any existing file that is not a report):
    refused with exit status 1, the file keeps every byte, and the other copy is not written
    either. A result file cannot be had again without running its demo on the GPU again."""
    folder = write_results(tmp_path)
    (folder / "demo1_frames.json").write_text(json.dumps(make_frames()), encoding="utf-8")
    (folder / "notes.md").write_text("# my own notes\n", encoding="utf-8")
    target = folder / name
    before = target.read_bytes()
    for option in ("--out", "--also"):
        assert rr.main([str(folder), "--lang", "en", option, str(target)]) == 1
        captured = capsys.readouterr()
        assert target.read_bytes() == before
        assert not (folder / "REPORT.md").exists()
        assert name in captured.err and "not" in captured.err and captured.out == ""


def test_a_result_file_name_is_refused_even_where_no_such_file_exists(tmp_path: Path) -> None:
    """目标的文件名是某个结果文件的名字时，即使那里现在没有这个文件也拒绝（demo 以后会往那里写）；
    以前的报告、空文件可以被替换。
    A target whose name is that of a result file is refused even where no such file exists yet
    (a demo will write there later); an earlier report and an empty file may be replaced."""
    folder = write_results(tmp_path / "res")
    elsewhere = tmp_path / "elsewhere"
    assert rr.main([str(folder), "--quiet", "--out", str(elsewhere / "demo1_simple_md.json")]) == 1
    assert rr.main([str(folder), "--quiet", "--out", str(elsewhere / "DEMO1_FRAMES.JSON")]) == 1
    assert not elsewhere.exists()
    empty = tmp_path / "empty.md"
    empty.write_bytes(b"")
    assert rr.main([str(folder), "--quiet", "--out", str(empty)]) == 0
    first = empty.read_bytes()
    assert first.startswith(b"# cuPotential ON / OFF")
    assert rr.main([str(folder), "--quiet", "--lang", "zh", "--out", str(empty)]) == 0
    assert empty.read_bytes() != first


def test_gitignore_keeps_every_place_of_the_report_out_of_git() -> None:
    """报告默认写到 results/，交付时再写一份 RESULTS.local.md，旧的运行放在 results_archive/：三处
    都必须在 .gitignore 里，因为里面全是实测值。
    The report goes to results/ by default, a second copy to RESULTS.local.md, and older runs
    live in results_archive/: all three have to be in .gitignore, since they hold nothing but
    measured values."""
    lines = (PROJECT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    for entry in ("results/", "RESULTS.local.md", "results_archive/"):
        assert entry in lines, entry
    assert rr.DEFAULT_RESULTS == str(PROJECT_DIR / "results")
    assert rr.REPORT_NAME == "REPORT.md"


# ==============================================================================================
# 12. 文件自己对不对得上 / whether a file agrees with itself
# ==============================================================================================
def test_files_that_agree_with_themselves_draw_no_remark(tmp_path: Path) -> None:
    """默认的全套文件内部是对得上的（派生值都是由旁边的数算出来的）：报告里没有"对不上"的话。
    The default full set agrees with itself (every derived value is computed from the numbers
    next to it): the report carries no "does not agree" remark."""
    folder = write_results(tmp_path)
    text = report(folder, "--compare", str(folder))
    assert "agree with itself" not in text


def test_a_stored_value_that_contradicts_its_neighbours_is_pointed_out(tmp_path: Path) -> None:
    """结果文件把派生值（σ、加速比、差）和算出它们的数存在一起。两者对不上时，报告照文件存的写，
    但在那张表下面指出来（存的是多少、重新算出来是多少），结论里也有一句，不让一个自相矛盾的文件
    悄悄变成一份自相矛盾的报告。
    A result file stores derived values (σ, speedup, difference) next to the numbers they follow
    from. When the two disagree the report prints what the file stores, points it out under that
    table (what is stored, what the recomputation gives) and says so in the headline, so that a
    file contradicting itself does not quietly become a report contradicting itself."""
    demo1 = make_demo1()
    demo1["comparison"]["temperature_diff_sigma"] = 9.99
    text = report(write_results(tmp_path / "a", demo1_simple_md=demo1))
    part = section(text, "demo1")
    assert table_row(part, "temperature (K)")[4] == "+9.99 σ"
    remark = next(line for line in part.splitlines() if "temperature_diff_sigma" in line)
    assert "+9.99 σ" in remark and "-1.00 σ" in remark
    bullet = next(line for line in section(text, "Headline").splitlines() if "demo1, same" in line)
    assert "does not agree with itself in 1 place" in bullet and "section 3" in bullet

    demo2 = make_demo2()
    demo2["systems"][4]["runs"]["npt"]["speedup"] = 12.0  # alpha: 200 / 20 = 10
    text = report(write_results(tmp_path / "b", demo2_md_on_off=demo2))
    part = section(text, "demo2")
    assert table_row(part, "alpha")[4] == "12.00×"
    remark = next(line for line in part.splitlines() if "alpha" in line and "recomputed" in line)
    assert "`speedup`" in remark and "12.00×" in remark and "10.00×" in remark
    bullet = next(line for line in section(text, "Headline").splitlines() if "demo2, MD" in line)
    assert "does not agree with itself in 1 place" in bullet and "section 2" in bullet

    leg = make_leg("complex", *COMPLEX_LEG)
    leg["comparison"]["time_to_solution"]["measured"]["speedup"] = 9.0
    binding = make_binding()
    binding["engines"]["off"]["dg_complex_kcal_mol"] = 41.5
    folder = write_results(tmp_path / "c", demo3_fep_complex=leg, demo3_fep_binding=binding)
    text = report(folder)
    parts = section(text, "demo3").split("### ")
    remark = next(line for line in parts[1].splitlines() if "measured.speedup" in line)
    assert "9.00×" in remark and "3.00×" in remark
    assert "agree with itself" not in parts[2]
    remarks = [line for line in parts[3].splitlines() if line.startswith("- `")]
    assert len(remarks) == 2 and all("the file stores" in line for line in remarks)
    assert any(
        "ddg_bind_kcal_mol" in line and "+3.00" in line and "+4.50" in line for line in remarks
    )
    assert any(
        "demo3_fep_complex.json" in line and "+41.50" in line and "+40.00" in line
        for line in remarks
    )
    bullet = next(line for line in section(text, "Headline").splitlines() if "ΔΔG_bind is" in line)
    assert "does not agree with itself in 2 places" in bullet and "section 4" in bullet


def test_a_stored_speedup_without_both_arms_is_pointed_out(tmp_path: Path) -> None:
    """文件里存着加速比，而算出它的那条路径不在文件里：表里照样是文件的数，下面说明它核对不了。
    The file stores a speedup while the arm it follows from is not in the file: the table shows
    the file's number, and the remark under it says that it cannot be checked."""
    demo2 = make_demo2()
    del demo2["systems"][1]["runs"]["npt"]["on"]  # beta
    part = section(report(write_results(tmp_path, demo2_md_on_off=demo2)), "demo2")
    beta = table_row(part, "beta")
    assert beta[3].startswith("n/a") and beta[4] == "11.00×"
    remark = next(line for line in part.splitlines() if "cannot be checked" in line)
    assert "beta" in remark and "`speedup`" in remark and "11.00×" in remark


# ==============================================================================================
# 13. 编造的数和本地测量结果的比对 / the invented numbers are checked against any local measurement
# ==============================================================================================
# 每个结果文件里放实测值的块。别的块是设置、环境和公开数据集里的实验值，不比。
# The blocks of each result file that hold measured values. The other blocks are settings, the
# environment and experimental values from a public dataset, and are not compared.
MEASURED_BLOCKS: dict[str, tuple[str, ...]] = {
    "demo1_simple_md": ("results", "comparison"),
    "demo2_md_on_off": ("systems",),
    "demo3_fep_complex": ("engines", "comparison", "hamiltonian_check"),
    "demo3_fep_solvent": ("engines", "comparison", "hamiltonian_check"),
    "demo3_fep_binding": ("engines", "comparison"),
}
# 这些键不是测量值：lambda 和时间步长是设置，Unix 时间是时刻；两条路径的时钟之比在没有
# clock_mismatch 说明的运行里按定义就是 1 左右，编造的文件要自己对得上就避不开这个值。
# These keys are no measured values: lambda and the time step are settings, a Unix time is a
# moment; the clock ratio of the two arms is about 1 by definition in a run without the
# clock_mismatch note, which an invented file cannot avoid if it is to agree with itself.
NOT_MEASURED = {"lambda", "timestep_fs", "timed_window_unix", "clock_ratio_on_over_off"}
TOO_CLOSE = 0.20


def float_leaves(obj: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], float]]:
    """obj 里每个有限的浮点数和它的位置（列表的下标一律写成 "[]"，所以各个体系、各个窗口算同一个
    位置）；整数是个数，不算。
    Every finite float of obj with its place (a list index is always written "[]", so all
    systems and all windows count as one place); integers are counts and are left out."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key not in NOT_MEASURED:
                yield from float_leaves(value, (*path, str(key)))
    elif isinstance(obj, list):
        for value in obj:
            yield from float_leaves(value, (*path, "[]"))
    elif isinstance(obj, float) and math.isfinite(obj):
        yield path, obj


def local_measurements() -> list[Path]:
    """本机上放着测量结果的目录：results/ 和 results_archive/ 的每个子目录（都被 git 忽略）。
    The folders of this machine that hold a measurement: results/ and every folder under
    results_archive/ (all ignored by git)."""
    archive = PROJECT_DIR / "results_archive"
    folders = [PROJECT_DIR / "results"]
    folders += (
        sorted(path for path in archive.iterdir() if path.is_dir()) if archive.is_dir() else []
    )
    return [
        folder
        for folder in folders
        if any((folder / (stem + ".json")).is_file() for stem in MEASURED_BLOCKS)
    ]


def test_invented_numbers_stay_far_from_any_local_measurement() -> None:
    """本文件进 git，测量值不许进 git，所以编造的数不能"碰巧"和实测值差不多。本机有测量结果时，把
    每个编造的数和同一位置上的每个实测值比：相差不到 20 % 就失败。失败信息只写编造的数和它的位置，
    不写实测值。没有测量结果的机器（别人的检出、CI）上跳过。
    This file is tracked by git and measured values may not be, so an invented number must not
    "happen" to be about the measured one. Where the machine holds a measurement, every invented
    number is compared with every measured value at the same place, and the test fails when one
    is closer than 20 %. The failure message names the invented number and its place only, never
    the measured value. Skipped on a machine without a measurement (someone else's checkout,
    CI)."""
    folders = local_measurements()
    if not folders:
        pytest.skip("no local measurement to compare the invented numbers with")
    invented = full_set()
    close: list[str] = []
    for folder in folders:
        for stem, blocks in MEASURED_BLOCKS.items():
            path = folder / (stem + ".json")
            if not path.is_file():
                continue
            try:
                measured_file = json.loads(path.read_text(encoding="utf-8-sig"))
            except ValueError:
                continue
            measured: dict[tuple[str, ...], list[float]] = {}
            for block in blocks:
                for place, value in float_leaves(_block(measured_file, block), (block,)):
                    measured.setdefault(place, []).append(value)
            for block in blocks:
                for place, value in float_leaves(_block(invented[stem], block), (block,)):
                    if any(
                        abs(value - real) <= TOO_CLOSE * abs(real)
                        for real in measured.get(place, [])
                        if real != 0.0
                    ):
                        close.append("%s: %s = %r" % (stem, ".".join(place), value))
    assert not close, "invented numbers within 20 % of a local measurement:\n" + "\n".join(
        sorted(set(close))
    )


def _block(data: Any, key: str) -> Any:
    """data[key]，data 不是 dict 或者没有这个键时是 None。 / data[key], or None without it."""
    return data.get(key) if isinstance(data, dict) else None
