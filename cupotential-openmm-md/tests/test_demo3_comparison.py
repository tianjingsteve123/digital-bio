#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_demo3_comparison.py -- demo3 里不用 GPU 的那部分逻辑：对比、平衡点、续跑、退出状态
                                  The parts of demo3 that need no GPU: the comparison, the
                                  break-even, the resume decision, the exit status
==============================================================================================

[中文]
为什么有这个测试
    demo3 的 FEP 加速比是由二十几个窗口的计时算出来的。算错的方式很具体：把受干扰的窗口
    算进比值；把发散的一路的计时拿来比较；引用一个中途被打断的 demo2 文件里的数；一次已经完成的测量被
    重跑覆盖。这些都是"由记录算出结论"的逻辑，不需要 GPU 就能用构造出来的窗口记录逐条钉住。

它检验什么（都是 demo3_fep_on_off.py 里的纯函数）
    sampling_plan / chunk_statistics   步数、样本数、实际模拟的长度；各计时段的百分位数。
    window_exclusions                  两路按序号配对；受干扰、非有限、缺失的窗口成对排除，并给出原因。
    break_even                         四种情况：有交点、ON 始终不落后、ON 始终不领先、反向的交点。
    build_comparison                   只用干净的窗口对；一个都没有时比值全是 None；逐窗口比值的中位数、
                                       最小、最大；启动的定义（不含热身）；每 ps 的成本用实际长度。
    plain_md_reference                 demo2 的对照只在文件完整、不是 --quick、NPT 那一项干净时才采用。
    resume_plan / load_resume_state    磁盘上的文件是不是同一个计算、每一路采完了几个窗口：对着一份形状和
                                       上一版的运行中途停下时磁盘上已有的文件一样的记录（每窗口
                                       500 ps，这里取 OFF 采完 3 个窗口、ON 采完 2 个）检验。
    recorded_problems                  退出状态 0 和 3 的分界。
    ligand_block                       给演示页面的配体结构：角色、局部下标的键。
    reproduce_options / run_settings   重现命令能原样解析回同一组选项；续跑核对的项都记录在案。
    _exit_if_stuck                     看门狗：超时的进程以状态 1 结束，按时结束的不受影响（在子进程里检验）。
    这里的窗口记录都是"每个窗口一个 Context"（--contexts per-window）的那一种，也就是上一版的全部内容；
    各支的安排、共用的 Context、time_to_solution 和结合自由能的汇总由 tests/test_demo3_legs.py 检验。

那份中断记录是怎么来的
    INTERRUPTED_RUN 的形状和上一版的运行在采样中途停下时磁盘上已有的结果 JSON 一样：顶层的体系和
    长度，以及每个已采完窗口的一条记录（这里取 OFF 3 个、ON 2 个）。里面的计时、速度、GPU 读数和计数
    全部是编的，不是测量值（真实的测量值不进 git：见 README 里关于许可的说明）。上一版写的文件没有
    "settings"，也就没有记录种子；测试既检验"这样的文件不会被续跑"，也检验"补上新版本会写的 settings
    之后，同一份记录可以续跑"。

它不检验什么
    任何要创建 CUDA Context 的东西：run_window 的计时本身、真实插件的行为。那些只能在 GPU 上运行 demo3
    来看。

[English]
Why this test exists
    The FEP speedup of demo3 is computed from the timings of some twenty windows. The ways to get
    it wrong are specific: a disturbed window inside the ratio; the timings
    of an arm that diverged used in the comparison; a number quoted from a demo2 file that was
    interrupted; a finished measurement overwritten by a repeat. All of these are logic that turns
    records into conclusions, and synthetic window records pin it down without a GPU.

What it checks (pure functions of demo3_fep_on_off.py, all of them)
    sampling_plan / chunk_statistics   steps, samples, the simulated length; percentiles over the
                                       timed chunks.
    window_exclusions                  the arms are paired by index; disturbed, non-finite and
                                       missing windows are excluded as pairs, with the reason.
    break_even                         the four cases: a crossing, ON never behind, ON never
                                       ahead, the crossing the other way round.
    build_comparison                   only clean pairs are used; with none left every ratio is
                                       None; median, minimum and maximum of the per-window ratios;
                                       what the set-up is (the thermal warm-up is not in it); the
                                       cost per ps uses the simulated length.
    plain_md_reference                 the reference of demo2 is taken only from a file that is
                                       complete, not --quick and clean in its NPT run.
    resume_plan / load_resume_state    whether the file on disk is the same calculation and how
                                       many windows each arm has finished: checked against a
                                       record shaped like the file a run of the previous version
                                       has on disk when it stops during sampling (500 ps per
                                       window; here 3 windows of OFF and 2 of ON finished).
    recorded_problems                  where exit status 0 ends and 3 begins.
    ligand_block                       the ligand structure for the demo page: roles, bonds in
                                       local indices.
    reproduce_options / run_settings   the reproduce command parses back into the same options;
                                       everything a resume checks is on record.
    _exit_if_stuck                     the watchdog: a process that overruns ends with status 1,
                                       one that is in time is left alone (checked in a child
                                       process).
    The window records here are all of the kind "one Context per window" (--contexts per-window),
    i.e. everything the previous version had; the plan of the legs, the shared Context,
    time_to_solution and the binding summary are checked by tests/test_demo3_legs.py.

Where the record of an interrupted run comes from
    INTERRUPTED_RUN has the shape of the result JSON a run of the previous version has on disk
    when it stops during sampling: the system and the lengths at the top level and one record
    for every finished window (here 3 of OFF, 2 of ON). Every timing, speed, GPU reading and
    counter in it is invented and no measurement (measured values stay out of git: see the
    licence note in the README). A file of that older version has no "settings" and therefore
    records no seed; the tests check both that such a file will not be resumed, and that the
    same record resumes once it carries the settings a current version writes.

What it does not check
    Anything that creates a CUDA Context: the timing of run_window itself and the behaviour of the
    real plugin. Those can only be seen by running demo3 on the GPU.

运行 / run (从任何目录都可以 / from any directory):
    bash in_env.sh python -m pytest tests -q
    bash in_env.sh python -m pytest tests/test_demo3_comparison.py -q
"""

from __future__ import annotations

import copy
import json
import math
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 缺少 OpenMM 时跳过整个文件（例如用错了解释器），而不是在收集阶段报 ImportError：demo3 在模块顶层
# 导入 openmm。
# Without OpenMM (the wrong interpreter, for instance) skip the whole file instead of failing with
# an ImportError during collection: demo3 imports openmm at module level.
pytest.importorskip("openmm")
from openmm import app  # noqa: E402

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# cupo_common 必须最先导入：它在导入时设置 PYMBAR_DISABLE_JAX=1 和 CUDA_CACHE_DISABLE=1。
# cupo_common has to come first: at import it sets PYMBAR_DISABLE_JAX=1 and CUDA_CACHE_DISABLE=1.
import cupo_common as cc  # noqa: E402
import demo3_fep_on_off as demo3  # noqa: E402

# 一份形状和上一版的运行在采样中途停下时磁盘上已有的结果 JSON 一样的记录（命令
# demo3_fep_on_off.py --prod-ps 500）：这里取 OFF 采完 3 个窗口、ON 采完 2 个。计时、速度、GPU 读数
# 和计数都是编的，不是测量值；它们彼此自洽（ns_per_day 由 500 ps 和 dynamics_s 换算，
# energy_ms_per_sweep 由 energy_s 和 500 个样本换算），并且取成有平衡点的那种情况（ON 的启动成本
# 更高、每 ps 成本更低），好让 test_comparison_of_an_interrupted_run 有一个交点可以检验。
# A record shaped like the result JSON a run of the previous version has on disk when it stops
# during sampling (command demo3_fep_on_off.py --prod-ps 500): here OFF has finished 3 windows
# and ON 2. The timings, speeds, GPU readings and counters are invented and no measurements;
# they agree with one another (ns_per_day follows from 500 ps and dynamics_s,
# energy_ms_per_sweep from energy_s and 500 samples) and are set to the case with a break-even
# (a higher set-up and a lower cost per ps for ON), so that
# test_comparison_of_an_interrupted_run has a crossing to check.
INTERRUPTED_RUN: dict[str, Any] = json.loads(
    r"""
{
 "kind": "fep_on_off",
 "stage": "sampling",
 "edge": "benzene -> toluene (solvent leg)",
 "n_atoms": 3739,
 "n_windows": 11,
 "temperature_k": 298.15,
 "pressure_bar": 1.0,
 "timestep_fs": 4.0,
 "production_ps": 500.0,
 "sample_ps": 1.0,
 "equilibration_ps": 20.0,
 "on_method": "prolate",
 "fused_mask": "classes",
 "environment": {"date": "2000-01-01 00:00:00", "simulated": false,
                 "command": "demo3_fep_on_off.py --prod-ps 500", "cuda_cache_disabled": true},
 "engines_partial": {
  "off": {"windows": [
   {"lambda": 0.0, "setup_s": 2.0, "dynamics_s": 60.0,
    "energy_s": 2.0, "n_samples": 500, "ns_per_day": 720.0,
    "energy_ms_per_sweep": 4.0,
    "notes": {"integrator": "openmm.LangevinMiddleIntegrator", "setup_seconds": 1.0},
    "gpu": {"clock_mhz_p50": 1500.0, "temperature_c_p50": 70.0, "throttled": false},
    "disturbed": false, "attempts": 1},
   {"lambda": 0.1, "setup_s": 2.0, "dynamics_s": 50.0,
    "energy_s": 2.0, "n_samples": 500, "ns_per_day": 864.0,
    "energy_ms_per_sweep": 4.0,
    "notes": {"integrator": "openmm.LangevinMiddleIntegrator", "setup_seconds": 1.0},
    "gpu": {"clock_mhz_p50": 1500.0, "temperature_c_p50": 70.0, "throttled": false},
    "disturbed": false, "attempts": 2},
   {"lambda": 0.2, "setup_s": 2.0, "dynamics_s": 55.0,
    "energy_s": 2.0, "n_samples": 500, "ns_per_day": 785.4545454545455,
    "energy_ms_per_sweep": 4.0,
    "notes": {"integrator": "openmm.LangevinMiddleIntegrator", "setup_seconds": 1.0},
    "gpu": {"clock_mhz_p50": 1500.0, "temperature_c_p50": 70.0, "throttled": false},
    "disturbed": false, "attempts": 1}
  ]},
  "on": {"windows": [
   {"lambda": 0.0, "setup_s": 30.0, "dynamics_s": 15.0,
    "energy_s": 3.0, "n_samples": 500, "ns_per_day": 2880.0,
    "energy_ms_per_sweep": 6.0,
    "notes": {"integrator": "nv.LangevinMiddleIntegrator", "setup_seconds": 1.0},
    "gpu": {"clock_mhz_p50": 1500.0, "temperature_c_p50": 70.0, "throttled": false},
    "disturbed": false, "attempts": 1, "wholeStepGraphReplayCount": 0},
   {"lambda": 0.1, "setup_s": 30.0, "dynamics_s": 10.0,
    "energy_s": 3.0, "n_samples": 500, "ns_per_day": 4320.0,
    "energy_ms_per_sweep": 6.0,
    "notes": {"integrator": "nv.LangevinMiddleIntegrator", "setup_seconds": 1.0},
    "gpu": {"clock_mhz_p50": 1500.0, "temperature_c_p50": 70.0, "throttled": false},
    "disturbed": false, "attempts": 1, "wholeStepGraphReplayCount": 0}
  ]}
 }
}
"""
)

# 一份代码指纹，测试里当作"本次运行"的 environment["code"]。
# A set of code fingerprints, used in the tests as environment["code"] of "this run".
CODE = {name: "0123456789abcdef" for name in demo3.MEASUREMENT_CODE}
# 这份记录按上一版的做法写；用现在的选项和顶层键写出来就是这两项。那一支的文件名由 LEG 决定。
# The record does things the way of the previous version; in today's options and top-level keys
# that reads as these two. LEG decides on the file names of that leg.
PREVIOUS_VERSION_OPTIONS = [
    "--edge",
    "benzene_toluene",
    "--contexts",
    "per-window",
    "--prod-ps",
    "500",
]
PREVIOUS_VERSION_IDENTITY = {
    "edge_id": "benzene_toluene",
    "leg": "solvent",
    "contexts": "per-window",
}
LEG = PREVIOUS_VERSION_IDENTITY["leg"]


def window(
    dynamics_s: float,
    energy_s: float,
    first_use_s: float,
    *,
    context_s: float = 1.0,
    warmup_s: float = 0.1,
    first_sweep_s: float = 0.01,
    thermal_warmup_s: float = 10.0,
    disturbed: bool | None = False,
    finite: bool = True,
    clock_mhz: float | None = None,
    temperature_c: float | None = None,
    replays: int | None = None,
) -> dict[str, Any]:
    """构造一条窗口记录，键和 demo3.run_window 的 info（加上 run_leg 补的几项）一致；是"每个窗口一个
    Context"的那一种，所以没有换窗口的时间（state_switch_s = 0）。
    Build one window record with the keys of the info of demo3.run_window (plus what run_leg
    adds); of the kind "one Context per window", so there is no state switch (state_switch_s = 0).

    setup_s 按 demo3.SETUP_PARTS 求和，和 run_window 一样；ns_per_day 按 100 ps、4 fs 换算，只是为了让
    记录完整，测试里的断言不依赖它的绝对值。
    setup_s is the sum over demo3.SETUP_PARTS, as in run_window; ns_per_day is converted for
    100 ps at 4 fs merely to make the record complete, and no assertion depends on its absolute
    value."""
    record: dict[str, Any] = {
        "contexts": "per-window",
        "context_s": context_s,
        "first_use_s": first_use_s,
        "state_switch_s": 0.0,
        "warmup_s": warmup_s,
        "first_sweep_s": first_sweep_s,
        "thermal_warmup_s": thermal_warmup_s,
        "dynamics_s": dynamics_s,
        "energy_s": energy_s,
        "n_samples": 100,
        "ns_per_day": 100e-3 / dynamics_s * 86400.0,
        "disturbed": disturbed,
        "finite": finite,
        "notes": {"integrator": "test"},
        "gpu": {},
    }
    record["setup_s"] = sum(record[part] for part in demo3.SETUP_PARTS)
    if clock_mhz is not None:
        record["gpu"]["clock_mhz_p50"] = clock_mhz
    if temperature_c is not None:
        record["gpu"]["temperature_c_p50"] = temperature_c
    if replays is not None:
        record["wholeStepGraphReplayCount"] = replays
    return record


def arm(windows: list[dict[str, Any]], dg: float | None = None, ddg: float | None = None) -> dict:
    """一路的记录：窗口列表，加上（可选的）MBAR 的 dG 和误差。
    The record of one arm: the list of windows and, optionally, dG and its error from MBAR."""
    return {"windows": windows, "dg_kcal_mol": dg, "ddg_kcal_mol": ddg}


# ==============================================================================================
# 采样安排和计时段的统计 / the sampling plan and the statistics over the chunks
# ==============================================================================================
def test_sampling_plan_reports_the_simulated_length() -> None:
    """步数和样本数取整之后，实际模拟的长度可以不等于命令行上的名义值；函数给出的是实际长度。
    After the rounding of steps and samples the simulated length can differ from the nominal value
    of the command line; the function returns the simulated one."""
    # 默认设置：100 ps、每 1 ps 一个样本、4 fs。 / The defaults: 100 ps, a sample every 1 ps, 4 fs.
    assert demo3.sampling_plan(100.0, 1.0, 4.0) == (250, 100, pytest.approx(100.0))
    # --quick：4 ps、每 0.4 ps 一个样本。 / --quick: 4 ps, a sample every 0.4 ps.
    assert demo3.sampling_plan(4.0, 0.4, 4.0) == (100, 10, pytest.approx(4.0))
    # 10 / 3 不是整数：取 3 个样本，实际只模拟 9 ps。
    # 10 / 3 is no whole number: 3 samples are taken and only 9 ps are simulated.
    assert demo3.sampling_plan(10.0, 3.0, 4.0) == (750, 3, pytest.approx(9.0))
    # 至少 2 个样本：名义上 0.5 ps，实际模拟 2 ps。
    # At least 2 samples: nominally 0.5 ps, 2 ps are simulated.
    assert demo3.sampling_plan(0.5, 1.0, 4.0) == (250, 2, pytest.approx(2.0))


def test_chunk_statistics_are_percentiles_of_the_time_per_step() -> None:
    """计时段的统计是"每步耗时"的百分位数；ns/day 由中位数换算，不是由平均值。
    The statistics over the chunks are percentiles of the time per step; ns/day comes from the
    median, not from the mean."""
    # 101 个计时段，每段 250 步，耗时 0.100, 0.101, ..., 0.200 s：百分位数正好落在样本上。
    # 101 chunks of 250 steps lasting 0.100, 0.101, ..., 0.200 s: the percentiles fall exactly on
    # samples.
    chunk_s = [0.100 + 0.001 * k for k in range(101)]
    stats = demo3.chunk_statistics(chunk_s, 250, 4.0)
    assert stats["n_chunks"] == 101
    assert stats["dynamics_ms_per_step_p05"] == pytest.approx(1000.0 * 0.105 / 250)
    assert stats["dynamics_ms_per_step_p50"] == pytest.approx(1000.0 * 0.150 / 250)
    assert stats["dynamics_ms_per_step_p95"] == pytest.approx(1000.0 * 0.195 / 250)
    # 0.6 ms/step、4 fs：86400 s x 4e-6 ns / 0.6e-3 s = 576 ns/day。
    # 0.6 ms per step at 4 fs: 86400 s x 4e-6 ns / 0.6e-3 s = 576 ns/day.
    assert stats["ns_per_day_p50"] == pytest.approx(576.0)
    # 一个慢得离谱的计时段不改变中位数。 / One absurdly slow chunk does not move the median.
    slow = demo3.chunk_statistics(chunk_s[:-1] + [50.0], 250, 4.0)
    assert slow["ns_per_day_p50"] == pytest.approx(576.0)
    # 没有计时段时给 nan，而不是抛异常。 / Without a chunk the result is nan, not an exception.
    assert math.isnan(demo3.chunk_statistics([], 250, 4.0)["ns_per_day_p50"])


# ==============================================================================================
# 看门狗 / the watchdog
# ==============================================================================================
def test_watchdog_ends_a_stuck_process_with_status_1() -> None:
    """with 块按时结束时什么也不发生；超时的话，进程打印调用栈并以状态 1 结束（"崩溃"一类，不是 3）。
    A with block that ends in time is left alone; one that overruns makes the process print its
    stacks and end with status 1 (a crash, not the 3 of a final result).

    在子进程里做：看门狗结束的是整个进程。
    Done in a child process: the watchdog ends the whole process."""
    code = (
        "import time\n"
        "import cupo_common\n"
        "import demo3_fep_on_off as demo3\n"
        "with demo3._exit_if_stuck(30.0):\n"
        "    pass\n"
        "with demo3._exit_if_stuck(None):\n"
        "    pass\n"
        "print('in time', flush=True)\n"
        "with demo3._exit_if_stuck(0.5):\n"
        "    time.sleep(60.0)\n"
        "print('not reached', flush=True)\n"
    )
    child = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert child.returncode == 1, child.stderr[-2000:]
    assert "in time" in child.stdout
    assert "not reached" not in child.stdout
    # faulthandler 把超时和调用栈写到 stdout 的文件描述符。
    # faulthandler writes the timeout and the stacks to the file descriptor of stdout.
    assert "Timeout" in child.stdout


# ==============================================================================================
# 窗口的配对和排除 / pairing and excluding windows
# ==============================================================================================
def test_windows_are_paired_by_index_and_excluded_with_reasons() -> None:
    """一个窗口只要有一路受干扰、非有限或缺失，这一对就整个排除，并写明是哪一路、为什么。
    A window is excluded as a pair as soon as one arm is disturbed, non-finite or missing, and the
    exclusion says which arm and why."""
    off = [
        window(10.0, 0.4, 0.2),
        window(12.0, 0.4, 0.2, disturbed=True),
        window(11.0, 0.4, 0.2),
        window(9.0, 0.4, 0.2),
        window(9.5, 0.4, 0.2),
    ]
    on = [
        window(5.0, 0.5, 30.0),
        window(4.0, 0.5, 30.0),
        window(5.5, 0.5, 30.0, finite=False, disturbed=True),
        window(3.0, 0.5, 30.0, disturbed=None),
    ]
    used, excluded = demo3.window_exclusions(off, on)
    # disturbed 为 None（无法判断）不排除。 / disturbed None ("cannot tell") does not exclude.
    assert used == [0, 3]
    assert excluded == [
        {"index": 1, "reason": "off: disturbed"},
        {"index": 2, "reason": "on: disturbed; on: non-finite"},
        {"index": 4, "reason": "on: no such window"},
    ]


# ==============================================================================================
# 平衡点 / the break-even length
# ==============================================================================================
def test_break_even_crossover_is_where_the_two_totals_are_equal() -> None:
    """ON 启动更贵、每 ps 更便宜：平衡点正好是两路"启动 + 每 ps 成本 x 长度"相等的地方。
    ON dearer to start and cheaper per ps: the break-even is exactly where set-up + cost per ps x
    length is the same for both arms."""
    setup_off, setup_on, rate_off, rate_on = 2.0, 30.0, 0.12, 0.05
    length, reason = demo3.break_even(setup_off, setup_on, rate_off, rate_on)
    assert reason == "crossover"
    assert setup_off + rate_off * length == pytest.approx(setup_on + rate_on * length)
    # 比它长一点，ON 的总时间更少；短一点则更多。
    # A little longer and ON takes less in total; a little shorter and it takes more.
    assert setup_on + rate_on * (length + 1.0) < setup_off + rate_off * (length + 1.0)
    assert setup_on + rate_on * (length - 1.0) > setup_off + rate_off * (length - 1.0)


@pytest.mark.parametrize(
    ("setup_off", "setup_on", "rate_off", "rate_on", "expected"),
    [
        # ON 启动不更贵、每 ps 不更慢：始终不落后。 / ON never behind.
        (5.0, 2.0, 0.10, 0.05, "on_always_ahead"),
        (5.0, 5.0, 0.10, 0.05, "on_always_ahead"),
        (5.0, 2.0, 0.10, 0.10, "on_always_ahead"),
        # 两项都相等的平局也归在这里。 / The tie, with both equal, is filed here as well.
        (5.0, 5.0, 0.10, 0.10, "on_always_ahead"),
        # ON 启动不更便宜、每 ps 不更快（而且不是两项都相等）：始终不领先。 / ON never ahead.
        (2.0, 5.0, 0.05, 0.10, "on_never_ahead"),
        (2.0, 5.0, 0.10, 0.10, "on_never_ahead"),
        (5.0, 5.0, 0.05, 0.10, "on_never_ahead"),
    ],
)
def test_break_even_without_a_crossing(
    setup_off: float, setup_on: float, rate_off: float, rate_on: float, expected: str
) -> None:
    """两条直线不相交的两种情况都不给长度，只给原因。
    The two cases without a crossing give no length, only the reason."""
    assert demo3.break_even(setup_off, setup_on, rate_off, rate_on) == (None, expected)


def test_break_even_reverse_crossing_is_not_reported_as_a_break_even() -> None:
    """ON 启动更便宜而每 ps 更慢：两条直线也相交，但 ON 只在交点以下领先，这不是"超过它 ON 就划算"。
    ON cheaper to start and slower per ps: the lines cross as well, but ON is ahead only below the
    crossing, which is not a length beyond which ON pays off."""
    length, reason = demo3.break_even(5.0, 2.0, 0.05, 0.10)
    assert reason == "reverse_crossover"
    assert length == pytest.approx(60.0)
    assert 2.0 + 0.10 * 59.0 < 5.0 + 0.05 * 59.0  # 交点以下 ON 领先 / ON ahead below it
    assert 2.0 + 0.10 * 61.0 > 5.0 + 0.05 * 61.0  # 交点以上 ON 落后 / ON behind above it
    # build_comparison 不把它写进 break_even_ps_per_window。
    # build_comparison does not store it as break_even_ps_per_window.
    off = arm([window(5.0, 0.0, 4.0, context_s=1.0, warmup_s=0.0, first_sweep_s=0.0)])
    on = arm([window(10.0, 0.0, 1.0, context_s=1.0, warmup_s=0.0, first_sweep_s=0.0)])
    c = demo3.build_comparison(off, on, 100.0)
    assert c["break_even_reason"] == "reverse_crossover"
    assert c["break_even_ps_per_window"] is None
    assert c["break_even_ps_total_one_context"] is None
    assert c["reverse_crossover_ps_per_window"] == pytest.approx(60.0)


# ==============================================================================================
# 两路的对比 / the comparison of the two arms
# ==============================================================================================
def comparison_fixture() -> tuple[dict, dict]:
    """四个窗口：第 2 个的 OFF 受干扰，第 3 个的 ON 发散，第 4 个的 ON 无法判断是否受干扰。
    Four windows: OFF of the second is disturbed, ON of the third diverged, ON of the fourth could
    not be judged."""
    off = arm(
        [
            window(10.0, 0.4, 0.2, clock_mhz=1500.0, temperature_c=76.0),
            window(120.0, 0.4, 0.2, disturbed=True, clock_mhz=1000.0, temperature_c=70.0),
            window(11.0, 0.4, 0.2, clock_mhz=1500.0, temperature_c=77.0),
            window(9.0, 0.4, 0.2, clock_mhz=1440.0, temperature_c=78.0),
        ],
        dg=-0.50,
        ddg=0.03,
    )
    on = arm(
        [
            window(5.0, 0.5, 30.0, context_s=1.5, warmup_s=0.05, clock_mhz=1500.0, replays=0),
            window(4.0, 0.5, 30.0, context_s=1.5, warmup_s=0.05, clock_mhz=1500.0, replays=0),
            window(5.5, 0.5, 30.0, context_s=1.5, warmup_s=0.05, finite=False, replays=0),
            window(
                3.0,
                0.5,
                28.0,
                context_s=1.5,
                warmup_s=0.05,
                disturbed=None,
                clock_mhz=1400.0,
                temperature_c=72.0,
                replays=0,
            ),
        ],
        dg=-0.46,
        ddg=0.04,
    )
    return off, on


def test_comparison_uses_only_windows_clean_and_finite_in_both_arms() -> None:
    """比值只由干净的窗口对算出：受干扰的 OFF 窗口（慢了十倍）和发散的 ON 窗口都不进入任何一个比值。
    The ratios come from the clean pairs only: the disturbed OFF window (ten times slower) and the
    diverged ON window enter none of them."""
    off, on = comparison_fixture()
    c = demo3.build_comparison(off, on, 100.0, cuda_cache_disabled=True)
    assert c["n_windows_used"] == 2
    assert c["windows_used"] == [0, 3]
    assert c["windows_excluded"] == [
        {"index": 1, "reason": "off: disturbed"},
        {"index": 2, "reason": "on: non-finite"},
    ]
    assert c["n_windows_quiet_check_unavailable"] == 1
    assert "void_reason" not in c
    # 动力学：用到的窗口的合计之比，以及逐窗口的比。
    # Dynamics: the ratio of the totals over the used windows, and the ratio of every window.
    assert c["dynamics_speedup"] == pytest.approx((10.0 + 9.0) / (5.0 + 3.0))
    assert c["dynamics_speedup_per_window"] == pytest.approx([2.0, 3.0])
    assert c["dynamics_speedup_per_window_median"] == pytest.approx(2.5)
    assert c["dynamics_speedup_per_window_min"] == pytest.approx(2.0)
    assert c["dynamics_speedup_per_window_max"] == pytest.approx(3.0)
    # 如果把四个窗口都算进去，这个比会是 (10 + 120 + 11 + 9) / (5 + 4 + 5.5 + 3) = 8.57。
    # With all four windows counted the ratio would be (10 + 120 + 11 + 9) / (5 + 4 + 5.5 + 3) = 8.57.
    assert c["dynamics_speedup"] < 3.0
    assert c["energy_sweep_ratio_off_over_on"] == pytest.approx(0.8 / 1.0)
    assert c["total_speedup"] == pytest.approx((19.0 + 0.8) / (8.0 + 1.0))
    # 整步 graph 的重放次数不是计时，用全部 ON 窗口。
    # The whole-step graph replay count is no timing and uses every ON window.
    assert c["whole_step_graph_replays_on"] == 0


def test_comparison_setup_excludes_the_thermal_warmup_and_gives_the_break_even() -> None:
    """启动 = 建 Context + 第一次使用 + 预热 + 第一遍能量重算；热身不算。平衡点由这些数按公式得出。
    The set-up = Context + first use + warm-up + first energy sweep; the thermal warm-up is not
    counted. The break-even follows from these numbers by the formula."""
    off, on = comparison_fixture()
    production_ps_actual = 100.0
    c = demo3.build_comparison(off, on, production_ps_actual, cuda_cache_disabled=True)
    # 换窗口那一段也列在里面；"每个窗口一个 Context"时它是 0，不改变下面的数。
    # The state switch is listed as well; with one Context per window it is 0 and changes none
    # of the numbers below.
    assert c["setup_parts"] == [
        "context_s",
        "first_use_s",
        "state_switch_s",
        "warmup_s",
        "first_sweep_s",
    ]
    assert c["per_window_reading"]["source"] == "windows"
    setup_off = 1.0 + 0.2 + 0.1 + 0.01
    setup_on = (1.5 + 30.0 + 0.05 + 0.01 + 1.5 + 28.0 + 0.05 + 0.01) / 2.0
    assert c["setup_s_per_window_off"] == pytest.approx(setup_off)
    assert c["setup_s_per_window_on"] == pytest.approx(setup_on)
    # 各段的中位数只取用到的窗口（0 和 3）。 / The medians of the parts use the used windows (0, 3).
    assert c["first_use_s_median_off"] == pytest.approx(0.2)
    assert c["first_use_s_median_on"] == pytest.approx(29.0)
    assert c["context_s_median_on"] == pytest.approx(1.5)
    assert c["thermal_warmup_s_median_off"] == pytest.approx(10.0)
    assert c["thermal_warmup_s_median_on"] == pytest.approx(10.0)
    # 把启动算进去：两路各 10 s 的热身不在分子、分母里。
    # With the set-up included: the 10 s of thermal warm-up of each arm are in neither the
    # numerator nor the denominator.
    expected = (2 * setup_off + 19.0 + 0.8) / (2 * setup_on + 8.0 + 1.0)
    assert c["sampling_plus_setup_speedup"] == pytest.approx(expected)
    assert c["total_speedup_including_setup"] == c["sampling_plus_setup_speedup"]
    assert c["excludes"].startswith("equilibration, the Hamiltonian check and MBAR")
    assert "thermal warm-up" in c["excludes"]
    # 每 ps 的成本按实际模拟的长度和用到的窗口数。
    # The cost per ps uses the simulated length and the number of used windows.
    rate_off = (19.0 + 0.8) / (2 * production_ps_actual)
    rate_on = (8.0 + 1.0) / (2 * production_ps_actual)
    assert c["sampling_s_per_ps_off"] == pytest.approx(rate_off)
    assert c["sampling_s_per_ps_on"] == pytest.approx(rate_on)
    assert c["break_even_reason"] == "crossover"
    length = c["break_even_ps_per_window"]
    assert length == pytest.approx((setup_on - setup_off) / (rate_off - rate_on))
    assert c["break_even_ps_total_one_context"] == pytest.approx(length)
    assert c["setup_conditions"] == {
        "cuda_cache_disabled": True,
        "contexts": "per-window",
        "contexts_per_arm": 4,
    }
    # 实际长度减半，每 ps 的成本加倍，平衡点减半：平衡点确实是按实际长度算的。
    # Half the simulated length doubles the cost per ps and halves the break-even: the break-even
    # really is computed from the simulated length.
    half = demo3.build_comparison(off, on, production_ps_actual / 2.0)
    assert half["break_even_ps_per_window"] == pytest.approx(length / 2.0)


def test_comparison_reports_the_clocks_of_the_used_windows() -> None:
    """两路的 GPU 时钟取用到的窗口的中位数；它们的比让读者看到两路是否跑在同样的时钟上。
    The GPU clocks of the two arms are medians over the used windows; their ratio shows whether
    both arms ran at the same clock."""
    off, on = comparison_fixture()
    c = demo3.build_comparison(off, on, 100.0)
    # 用到的是窗口 0 和 3：OFF 1500 / 1440，ON 1500 / 1400。受干扰的那个 1000 MHz 不参与。
    # Windows 0 and 3 are used: 1500 / 1440 for OFF, 1500 / 1400 for ON. The 1000 MHz of the
    # disturbed window does not take part.
    assert c["clock_mhz_p50_median_off"] == pytest.approx(1470.0)
    assert c["clock_mhz_p50_median_on"] == pytest.approx(1450.0)
    assert c["clock_ratio_on_over_off"] == pytest.approx(1450.0 / 1470.0)
    assert c["temperature_c_p50_median_off"] == pytest.approx(77.0)
    # ON 只有窗口 3 有温度读数。 / Only window 3 of ON has a temperature reading.
    assert c["temperature_c_p50_median_on"] == pytest.approx(72.0)
    # 没有时钟读数时比值是 None，而不是 0 或异常。
    # Without clock readings the ratio is None, neither 0 nor an exception.
    bare = demo3.build_comparison(
        arm([window(10.0, 0.4, 0.2)]), arm([window(5.0, 0.5, 30.0)]), 100.0
    )
    assert bare["clock_ratio_on_over_off"] is None
    assert bare["clock_mhz_p50_median_off"] is None


def test_comparison_is_void_when_no_window_is_usable() -> None:
    """一个可用的窗口都没有：比值全是 None，并写明 void_reason；自由能之差不受影响。
    Not one usable window: every ratio is None and void_reason says so; the free energy difference
    is not affected."""
    off = arm([window(10.0, 0.4, 0.2, disturbed=True), window(11.0, 0.4, 0.2)], dg=-0.5, ddg=0.03)
    on = arm([window(5.0, 0.5, 30.0), window(5.5, 0.5, 30.0, disturbed=True)], dg=-0.46, ddg=0.04)
    c = demo3.build_comparison(off, on, 100.0)
    assert c["n_windows_used"] == 0
    assert "all 2 excluded" in c["void_reason"]
    for key in (
        "dynamics_speedup",
        "dynamics_speedup_per_window_median",
        "dynamics_speedup_per_window_min",
        "dynamics_speedup_per_window_max",
        "energy_sweep_ratio_off_over_on",
        "total_speedup",
        "sampling_plus_setup_speedup",
        "total_speedup_including_setup",
        "setup_s_per_window_off",
        "setup_s_per_window_on",
        "sampling_s_per_ps_off",
        "sampling_s_per_ps_on",
        "break_even_ps_per_window",
        "break_even_reason",
        "break_even_ps_total_one_context",
        "clock_ratio_on_over_off",
    ):
        assert c[key] is None, key
    assert c["dynamics_speedup_per_window"] == []
    # 别的任务干扰的是计时，不是采样到的构型：dG 之差照常给出。
    # Another job disturbs the timing, not the configurations sampled: the difference of dG is
    # still given.
    assert c["dg_difference_kcal_mol"] == pytest.approx(0.04)
    assert c["dg_combined_sigma_kcal_mol"] == pytest.approx(0.05)


def test_comparison_gives_no_free_energy_difference_without_both_estimates() -> None:
    """有一路的 MBAR 没有给出数值（JSON 里是 null）时，不写自由能之差。
    When MBAR gave no number for one arm (null in the JSON) no free energy difference is written."""
    off = arm([window(10.0, 0.4, 0.2)], dg=-0.5, ddg=0.03)
    on = arm([window(5.0, 0.5, 30.0)], dg=None, ddg=None)
    c = demo3.build_comparison(off, on, 100.0)
    assert "dg_difference_kcal_mol" not in c
    assert "dg_combined_sigma_kcal_mol" not in c
    assert c["dynamics_speedup"] == pytest.approx(2.0)


def test_comparison_of_an_interrupted_run() -> None:
    """中断运行那份记录（数值是编的）的两对窗口：两个窗口各自的动力学比不同，只报一个数就看不出来。
    The two window pairs of the record of an interrupted run (its numbers are invented): the
    dynamics ratios of the two windows differ from each other, which a single figure would hide."""
    partial = INTERRUPTED_RUN["engines_partial"]
    c = demo3.build_comparison(partial["off"], partial["on"], 500.0, cuda_cache_disabled=True)
    # OFF 采完了 3 个窗口，ON 只有 2 个：第 3 个没有配对。
    # OFF finished 3 windows and ON only 2: the third has no partner.
    assert c["windows_used"] == [0, 1]
    assert c["windows_excluded"] == [{"index": 2, "reason": "on: no such window"}]
    # 60 / 15 和 50 / 10。 / 60 / 15 and 50 / 10.
    assert c["dynamics_speedup_per_window"] == pytest.approx([4.0, 5.0])
    assert c["dynamics_speedup_per_window_min"] < c["dynamics_speedup"]
    assert c["dynamics_speedup"] < c["dynamics_speedup_per_window_max"]
    # 这份编出来的记录给 ON 的能量重算每个窗口 3 s、OFF 2 s：比值小于 1。
    # The invented record gives the energy re-evaluation 3 s per window for ON and 2 s for OFF: the
    # ratio is below 1.
    assert c["energy_sweep_ratio_off_over_on"] < 1.0
    # 这份编出来的记录给 ON 更高的启动成本（setup_s 30 对 2）和更低的每 ps 成本：有平衡点，并且满足
    # 定义它的等式。
    # The invented record gives ON a higher set-up (setup_s 30 against 2) and a lower cost per ps:
    # there is a break-even, and it satisfies the equation that defines it.
    assert c["break_even_reason"] == "crossover"
    length = c["break_even_ps_per_window"]
    assert c["setup_s_per_window_off"] + c["sampling_s_per_ps_off"] * length == pytest.approx(
        c["setup_s_per_window_on"] + c["sampling_s_per_ps_on"] * length
    )


# ==============================================================================================
# demo2 的对照 / the reference taken from demo2
# ==============================================================================================
def demo2_file(**npt: Any) -> dict[str, Any]:
    """一个 demo2 结果的骨架：两个体系，各有一个 NPT 的测量；npt 覆盖小体系那一项的键。
    The skeleton of a demo2 result: two systems with one NPT measurement each; `npt` overrides the
    keys of the small system's entry."""
    small = {
        "speedup": 3.0,
        "clean": True,
        "flags": {"off": [], "on": [], "run": []},
    }
    small.update(npt)
    return {
        "environment": {"simulated": False},
        "settings": {"quick": False},
        "systems": [
            {"name": "benzene_3.2nm", "n_atoms": 3183, "runs": {"npt": small}},
            {
                "name": "water_4.0nm",
                "n_atoms": 6402,
                "runs": {"npt": {"speedup": 2.5, "clean": True, "flags": {}}},
            },
        ],
    }


def test_reference_is_taken_from_a_clean_complete_demo2_file() -> None:
    """文件完整、不是 --quick、NPT 那一项干净：采用原子数最接近的体系的 NPT 加速比。
    A complete file, not --quick, clean in its NPT run: the NPT speedup of the system closest in
    atom count is taken."""
    reference, rejected = demo3.plain_md_reference(demo2_file(), 3739)
    assert rejected is None
    assert reference == {"system": "benzene_3.2nm", "n_atoms": 3183, "speedup": 3.0}
    # 原子数更接近第二个体系时，取第二个。 / With an atom count closer to the second, that one.
    reference, _ = demo3.plain_md_reference(demo2_file(), 6000)
    assert reference["system"] == "water_4.0nm"


def test_reference_is_rejected_with_a_reason() -> None:
    """不满足条件的 demo2 文件一律不采用，并说明原因。
    A demo2 file that does not qualify is never used, and the reason is stated."""
    assert demo3.plain_md_reference(None, 3739) == (
        None,
        "no demo2_md_on_off.json in the output directory",
    )
    # 中途被打断的文件带着 "incomplete" 标记。 / An interrupted file carries the "incomplete" marker.
    incomplete = demo2_file()
    incomplete["incomplete"] = {"last_step": "water_4.0nm NPT ON repeat 2 of 2"}
    reference, rejected = demo3.plain_md_reference(incomplete, 3739)
    assert reference is None and "incomplete" in rejected
    # --quick 的运行只是流程检查。 / A --quick run is a check of the control flow only.
    quick = demo2_file()
    quick["settings"]["quick"] = True
    reference, rejected = demo3.plain_md_reference(quick, 3739)
    assert reference is None and "--quick" in rejected
    # 被标记的测量：原因里列出标记。 / A flagged measurement: the reason lists the flags.
    flagged = demo2_file(
        clean=False, flags={"off": ["disturbed", "repeats_disagree"], "on": [], "run": []}
    )
    reference, rejected = demo3.plain_md_reference(flagged, 3739)
    assert reference is None
    assert "flagged" in rejected and "off: disturbed, repeats_disagree" in rejected
    # 最接近的体系被标记了，就没有对照：不会悄悄换成更远的那个干净体系。
    # With the closest system flagged there is no reference: the clean, more distant system is not
    # silently used in its place.
    assert "benzene_3.2nm" in rejected
    # 旧版本的 demo2 文件没有 clean 这个结论。 / A file of an older demo2 has no clean verdict.
    old = demo2_file()
    del old["systems"][0]["runs"]["npt"]["clean"]
    reference, rejected = demo3.plain_md_reference(old, 3739)
    assert reference is None and "no clean verdict" in rejected
    # 模拟运行：无论是 demo2 的文件还是本次运行。 / Simulated: the demo2 file, or this run.
    simulated = demo2_file()
    simulated["environment"]["simulated"] = True
    assert demo3.plain_md_reference(simulated, 3739)[0] is None
    assert demo3.plain_md_reference(demo2_file(), 3739, simulate=True)[0] is None
    # 没有 NPT 的测量，或加速比不是一个数。 / No NPT measurement, or a speedup that is no number.
    nvt_only = demo2_file()
    for system in nvt_only["systems"]:
        system["runs"] = {"nvt": system["runs"]["npt"]}
    assert "no NPT measurement" in demo3.plain_md_reference(nvt_only, 3739)[1]
    assert "no speedup" in demo3.plain_md_reference(demo2_file(speedup=None), 3739)[1]


# ==============================================================================================
# 打印的报告 / the printed report
# ==============================================================================================
def finished_arm(
    windows: list[dict[str, Any]], dg: float, ddg: float, integrator: str
) -> dict[str, Any]:
    """结果 JSON 里完成的一路（ARM）：_arm_summary 的键，加上 MBAR 的 dG 和 main 补的几项。
    A finished arm (ARM) of the result JSON: the keys of _arm_summary plus dG from MBAR and what
    main adds."""
    for record in windows:
        record["notes"] = {"integrator": integrator}
    return dict(
        demo3._arm_summary(windows),
        dg_kcal_mol=dg,
        ddg_kcal_mol=ddg,
        min_neighbour_overlap=0.21,
        integrators=[integrator],
    )


def result_for_report(off: dict[str, Any] | None, on: dict[str, Any] | None) -> dict[str, Any]:
    """report() 读的那部分结果字典，带着给定的两路（None = 没有这一路）。
    The part of the result dict report() reads, with the two arms given (None = no such arm)."""
    data: dict[str, Any] = {
        "n_atoms": 3739,
        "production_ps": 100.0,
        "production_ps_actual": 100.0,
        "on_method": "prolate",
        "environment": {"simulated": False, "cuda_cache_disabled": True},
        "engines": {},
    }
    if off is not None:
        data["engines"]["off"] = off
    if on is not None:
        data["engines"]["on"] = on
        data.update(
            hamiltonian_check_ok=True,
            hamiltonian_check_method="prolate",
            hamiltonian_check=[{"lambda": 0.1 * k} for k in range(11)],
        )
    return data


def clean_arms() -> tuple[dict[str, Any], dict[str, Any]]:
    """两路各两个干净的窗口，数是编的：取成有平衡点的那种情况（ON 的启动成本更高、每 ps 成本更低）。
    Two clean windows per arm with invented numbers, set to the case with a break-even (a higher
    set-up and a lower cost per ps for ON)."""
    off = finished_arm(
        [window(10.0, 0.4, 0.2, clock_mhz=1500.0), window(9.0, 0.4, 0.2, clock_mhz=1500.0)],
        -0.50,
        0.03,
        "openmm.LangevinMiddleIntegrator",
    )
    on = finished_arm(
        [
            window(5.0, 0.5, 30.0, clock_mhz=1440.0, replays=0),
            window(3.0, 0.5, 28.0, clock_mhz=1440.0, replays=0),
        ],
        -0.46,
        0.04,
        "nv.LangevinMiddleIntegrator",
    )
    return off, on


def test_report_prints_every_part_and_stores_the_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """两路都完成、输出目录里有一个干净的 demo2 文件：报告的每一部分都打印出来，对比写进结果字典。
    Both arms finished and a clean demo2 file in the output directory: every part of the report is
    printed and the comparison is stored in the result dict."""
    (tmp_path / "demo2_md_on_off.json").write_text(json.dumps(demo2_file()), encoding="utf-8")
    data = result_for_report(*clean_arms())
    demo3.report(data, False, str(tmp_path))
    text = capsys.readouterr().out
    for phrase in (
        "Hamiltonian check (prolate splitting, 11 lambda states",
        "passed.",
        "-0.50 +- 0.03",
        "of 2 windows 2 are used and 0 excluded",
        "dynamics: ON is 2.38x OFF (the ratios of the 2 windows: median 2.50, min 2.00, max 3.00)",
        "energy re-evaluation: 0.80x",
        "one-off cost of a Context (Context + first use + first energy sweep)",
        "this run built a Context for every window and paid it 2 times",
        "time to solution (measured, 2 windows",
        "break-even (a linear extrapolation",
        "one Context for all windows (--contexts shared): ON takes less time in total than OFF",
        "a new Context for every window (--contexts per-window): ON takes less time in total",
        "CUDA_CACHE_DISABLE=1",
        "graphics clock 1500 MHz for OFF and 1440 MHz for ON (ON/OFF = 0.960)",
        "dG(ON) - dG(OFF) = +0.04 kcal/mol",
        "whole-step graph replays in the ON arm: 0",
        "plain MD of similar size in demo2 (benzene_3.2nm, 3183 atoms, NPT, a clean measurement) "
        "has a speedup of 3.00x",
    ):
        assert phrase in text, phrase
    # 中文和英文各一行，成对出现。 / A Chinese and an English line, in pairs.
    assert text.count("[中] ") == text.count("[EN] ") > 5
    c = data["comparison"]
    assert c["n_windows_used"] == 2
    assert c["break_even_reason"] == "crossover"
    assert c["plain_md_npt_speedup_reference"] == {
        "system": "benzene_3.2nm",
        "n_atoms": 3183,
        "speedup": 3.0,
    }
    assert "plain_md_reference_rejected" not in c
    # 对比能原样写成 JSON。 / The comparison goes into JSON as it is.
    json.dumps(c)


def test_report_states_why_there_is_no_reference_or_no_speedup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """demo2 的文件不合格、所有窗口都受干扰、只有一路：报告都说明情况，而不是出错或给出一个数。
    A demo2 file that does not qualify, every window disturbed, a single arm: in each case the
    report says what is the matter instead of failing or printing a number."""
    # 中途被打断的 demo2 文件不被引用。 / An interrupted demo2 file is not quoted.
    incomplete = demo2_file()
    incomplete["incomplete"] = {"last_step": "water_4.0nm NPT ON repeat 2 of 2"}
    (tmp_path / "demo2_md_on_off.json").write_text(json.dumps(incomplete), encoding="utf-8")
    data = result_for_report(*clean_arms())
    demo3.report(data, False, str(tmp_path))
    text = capsys.readouterr().out
    assert "is not quoted for comparison: the demo2 file is incomplete" in text
    assert data["comparison"]["plain_md_npt_speedup_reference"] is None
    assert "incomplete" in data["comparison"]["plain_md_reference_rejected"]

    # 所有窗口都受干扰：对比作废，不打印加速比；自由能之差照常打印。
    # Every window disturbed: the comparison is void and no speedup is printed; the difference of
    # the free energies still is.
    off, on = clean_arms()
    for record in off["windows"]:
        record["disturbed"] = True
    data = result_for_report(off, on)
    demo3.report(data, False, str(tmp_path / "nothing here"))
    text = capsys.readouterr().out
    assert "of 2 windows 0 are used and 2 excluded (window 1 (off: disturbed); window 2" in text
    assert "the comparison of the speeds is void" in text
    assert "dynamics: ON is" not in text
    assert "dG(ON) - dG(OFF)" in text
    assert "no demo2_md_on_off.json in the output directory" in text
    assert data["comparison"]["void_reason"]
    assert demo3.recorded_problems(data, ["off", "on"]) != []

    # 只有 OFF：没有对比，也没有一致性检查的结论。
    # OFF alone: no comparison, and no verdict of the Hamiltonian check.
    data = result_for_report(clean_arms()[0], None)
    demo3.report(data, False, str(tmp_path))
    text = capsys.readouterr().out
    assert "Hamiltonian check: no verdict (ON was not requested)" in text
    assert "comparison" not in data

    # 模拟运行：说明速度比没有意义，也不引用 demo2。
    # A simulated run: the output says that the speed ratios mean nothing, and demo2 is not quoted.
    data = result_for_report(*clean_arms())
    demo3.report(data, True, str(tmp_path))
    text = capsys.readouterr().out
    assert "this was a simulated run" in text
    assert data["comparison"]["plain_md_npt_speedup_reference"] is None


@pytest.mark.parametrize(
    ("on_first_use_s", "on_dynamics_s", "phrase"),
    [
        (0.1, 5.0, "no break-even: ON has no higher fixed cost than OFF and is no slower per ps"),
        (30.0, 20.0, "no break-even: ON has no lower fixed cost than OFF and is no faster per ps"),
        (0.1, 20.0, "only for windows shorter than about"),
    ],
)
def test_report_names_the_case_without_a_break_even(
    on_first_use_s: float,
    on_dynamics_s: float,
    phrase: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """没有"超过它 ON 就划算"的平衡点时，报告说明属于哪一种情况。
    Without a break-even beyond which ON pays off the report says which case applies."""
    off = finished_arm([window(10.0, 0.4, 0.2)], -0.50, 0.03, "openmm.LangevinMiddleIntegrator")
    on = finished_arm(
        [window(on_dynamics_s, 0.4, on_first_use_s)], -0.46, 0.04, "nv.LangevinMiddleIntegrator"
    )
    data = result_for_report(off, on)
    demo3.report(data, False, str(tmp_path))
    assert phrase in capsys.readouterr().out
    assert data["comparison"]["break_even_ps_per_window"] is None


# ==============================================================================================
# 续跑的判断 / the resume decision
# ==============================================================================================
def this_run_like(record: dict[str, Any]) -> dict[str, Any]:
    """用和那份中断记录相同的计算重新启动的一次运行会有的结果字典。
    The result dict a run would have that is started again as the calculation of the interrupted
    record.

    那份记录写的是上一版的一个计算：苯 -> 甲苯的溶剂一支，每个窗口新建一个 Context，--prod-ps 500，其余
    默认。用现在的选项写出来就是 PREVIOUS_VERSION_OPTIONS。settings 由 demo3.parse_args 和
    demo3.run_settings 生成，和真实运行走的是同一条路径。
    The record describes a calculation of the previous version: the solvent leg of benzene ->
    toluene, a new Context for every window, --prod-ps 500 and defaults otherwise. In today's
    options that is PREVIOUS_VERSION_OPTIONS. The settings come from demo3.parse_args and
    demo3.run_settings, the path a real run takes."""
    args = demo3.parse_args(PREVIOUS_VERSION_OPTIONS)
    sample_steps, n_samples, _ = demo3.sampling_plan(args.prod_ps, args.sample_ps, 4.0)
    run = {key: record.get(key) for key in demo3.IDENTITY_KEYS}
    run.update(PREVIOUS_VERSION_IDENTITY)
    run["kind"] = "fep_on_off"
    run["settings"] = demo3.run_settings(
        args, "am1bcc", ["off", "on"], sample_steps, n_samples, False, True
    )
    run["environment"] = {"code": dict(CODE)}
    return run


def as_written_by_this_version(record: dict[str, Any]) -> dict[str, Any]:
    """中断运行的记录，补上当前版本会写进去的东西：哪条边、哪一支、Context 的用法、settings 和代码指纹；
    其余原样。
    The record of the interrupted run with what a current version writes added: the edge, the leg,
    the way Contexts are used, the settings and the code fingerprints; everything else as it is."""
    on_disk = copy.deepcopy(record)
    run = this_run_like(record)
    on_disk.update(PREVIOUS_VERSION_IDENTITY)
    on_disk["settings"] = copy.deepcopy(run["settings"])
    on_disk["environment"] = dict(on_disk.get("environment") or {}, code=dict(CODE))
    return on_disk


def test_an_interrupted_file_of_the_older_version_is_not_resumed_for_want_of_a_seed() -> None:
    """旧版本写的中断文件没有记录种子：无法确认是同一个计算，所以不续跑，并说明原因。
    The interrupted file written by the older version records no seed: that it is the same
    calculation cannot be confirmed, so it is not resumed, and the reason says so."""
    plan = demo3.resume_plan(
        INTERRUPTED_RUN, this_run_like(INTERRUPTED_RUN), {"off": 3, "on": 2}, ["off", "on"]
    )
    assert plan["resume"] is False
    assert plan["finished"] == {}
    assert "settings.seed" in plan["reason"]
    assert "older version" in plan["reason"]


def test_the_interrupted_run_resumes_once_it_is_on_record_as_the_same_calculation() -> None:
    """同一份中断记录，带上当前版本的 settings：OFF 的 3 个窗口和 ON 的 2 个窗口都读回。
    The same interrupted record with the settings of a current version: the 3 windows of OFF and
    the 2 of ON are read back."""
    on_disk, run = as_written_by_this_version(INTERRUPTED_RUN), this_run_like(INTERRUPTED_RUN)
    plan = demo3.resume_plan(on_disk, run, {"off": 3, "on": 2}, ["off", "on"])
    assert plan["resume"] is True
    assert plan["finished"] == {"off": 3, "on": 2}
    # 只请求 OFF 的一次运行只读回 OFF。 / A run that asks for OFF only reads back OFF only.
    assert demo3.resume_plan(on_disk, run, {"off": 3, "on": 2}, ["off"])["finished"] == {"off": 3}


def test_resume_counts_only_windows_that_are_in_the_json_and_in_the_array() -> None:
    """每一路读回的窗口数 = JSON 里的窗口数和数组里的窗口数中较小的一个；没有数组就没有可读回的窗口。
    The windows read back for an arm = the smaller of the count in the JSON and the count in the
    array; without an array nothing can be read back."""
    on_disk, run = as_written_by_this_version(INTERRUPTED_RUN), this_run_like(INTERRUPTED_RUN)
    both = ["off", "on"]
    # 进程死在"数组已写、JSON 未写"之间：数组多一个窗口，以 JSON 为准。
    # The process died between "array written" and "JSON written": the array holds one more
    # window, and the JSON decides.
    assert demo3.resume_plan(on_disk, run, {"off": 4, "on": 2}, both)["finished"] == {
        "off": 3,
        "on": 2,
    }
    # 数组里的窗口比 JSON 少：只读回有数据的那些。
    # Fewer windows in the array than in the JSON: only those with data are read back.
    assert demo3.resume_plan(on_disk, run, {"off": 1, "on": 2}, both)["finished"] == {
        "off": 1,
        "on": 2,
    }
    # ON 的数组不存在：只续跑 OFF。 / No array for ON: only OFF resumes.
    assert demo3.resume_plan(on_disk, run, {"off": 3, "on": None}, both)["finished"] == {"off": 3}
    # 两路都没有数组：不续跑。 / No array for either arm: no resume.
    plan = demo3.resume_plan(on_disk, run, {"off": None, "on": None}, both)
    assert plan["resume"] is False and "reduced potentials" in plan["reason"]


def test_resume_is_refused_for_another_calculation_other_code_or_another_stage() -> None:
    """不是同一个计算、代码变了、或文件不是停在采样中途：都不续跑，并说明原因。
    Another calculation, changed code, or a file that did not stop during sampling: no resume in
    any of these cases, with the reason."""
    on_disk, run = as_written_by_this_version(INTERRUPTED_RUN), this_run_like(INTERRUPTED_RUN)
    arrays, both = {"off": 3, "on": 2}, ["off", "on"]
    assert demo3.resume_plan(None, run, arrays, both)["resume"] is False
    # 换了种子。 / Another seed.
    other = copy.deepcopy(run)
    other["settings"]["seed"] = 7
    plan = demo3.resume_plan(on_disk, other, arrays, both)
    assert plan["resume"] is False and "settings.seed" in plan["reason"]
    # 换了窗口长度。 / Another window length.
    other = copy.deepcopy(run)
    other["production_ps"] = 100.0
    plan = demo3.resume_plan(on_disk, other, arrays, both)
    assert plan["resume"] is False and "production_ps" in plan["reason"]
    # 换了热身的长度：已有的窗口和将要采的窗口不再是同一种测量。
    # Another thermal warm-up: the windows on disk and those still to come would no longer be the
    # same kind of measurement.
    other = copy.deepcopy(run)
    other["settings"]["thermal_warmup_s"] = 0.0
    assert demo3.resume_plan(on_disk, other, arrays, both)["resume"] is False
    # 测量代码变了。画图的 plot_on_off.py 变了不算。
    # The measurement code changed. A change of plot_on_off.py, which only draws, does not count.
    other = copy.deepcopy(run)
    other["environment"]["code"]["cupo_common.py"] = "ffffffffffffffff"
    plan = demo3.resume_plan(on_disk, other, arrays, both)
    assert plan["resume"] is False and "cupo_common.py" in plan["reason"]
    other = copy.deepcopy(run)
    other["environment"]["code"]["plot_on_off.py"] = "ffffffffffffffff"
    assert demo3.resume_plan(on_disk, other, arrays, both)["resume"] is True
    # 已经完成的文件不续跑。 / A complete file is not resumed.
    complete = dict(on_disk, stage="complete")
    plan = demo3.resume_plan(complete, run, arrays, both)
    assert plan["resume"] is False and "'complete'" in plan["reason"]
    # 续跑的那一次又停在它自己的一致性检查里：窗口记录还在，可以再续。
    # A resumed run that stopped again during its own Hamiltonian check still carries the window
    # records and can be resumed once more.
    again = dict(on_disk, stage="hamiltonian_check")
    assert demo3.resume_plan(again, run, arrays, both)["finished"] == {"off": 3, "on": 2}
    # 不是 demo3 的结果。 / Not a demo3 result.
    assert demo3.resume_plan(dict(on_disk, kind="md_on_off"), run, arrays, both)["resume"] is False


def write_partial(folder: Path, engine: str, shape: tuple[int, ...], fill: float = 0.0) -> None:
    """在 folder 里写这一支一路的 partial 约化势数组（形状 shape，全是 fill）。
    Write the partial array of reduced potentials of one arm of the leg into `folder` (shape
    `shape`, filled with `fill`)."""
    np.save(folder / demo3.leg_files(LEG)["u_kn_partial"][engine], np.full(shape, fill))


def test_load_resume_state_reads_windows_and_arrays_back(tmp_path: Path) -> None:
    """磁盘上有 JSON 和两路的数组：读回的窗口记录和约化势一一对应。
    With the JSON and the arrays of both arms on disk the window records and the reduced
    potentials read back correspond one to one."""
    on_disk, run = as_written_by_this_version(INTERRUPTED_RUN), this_run_like(INTERRUPTED_RUN)
    (tmp_path / demo3.leg_files(LEG)["json"]).write_text(json.dumps(on_disk), encoding="utf-8")
    # 没有数组文件：不续跑。 / No array file: no resume.
    state = demo3.load_resume_state(str(tmp_path), run, ["off", "on"], 500)
    assert state["plan"]["resume"] is False
    assert state["windows"] == {} and state["samples"] == {}
    # 数组的形状是 (窗口, 样本, 状态) = (3, 500, 11) 和 (2, 500, 11)，和这样一次运行留下的文件一样。
    # The arrays have the shape (windows, samples, states) = (3, 500, 11) and (2, 500, 11), like
    # the files such a run leaves behind.
    write_partial(tmp_path, "off", (3, 500, 11), 1.5)
    write_partial(tmp_path, "on", (2, 500, 11), 2.5)
    state = demo3.load_resume_state(str(tmp_path), run, ["off", "on"], 500)
    assert state["plan"]["finished"] == {"off": 3, "on": 2}
    assert [w["lambda"] for w in state["windows"]["off"]] == [0.0, 0.1, 0.2]
    assert [w["lambda"] for w in state["windows"]["on"]] == [0.0, 0.1]
    assert [u.shape for u in state["samples"]["off"]] == [(500, 11)] * 3
    assert [u.shape for u in state["samples"]["on"]] == [(500, 11)] * 2
    assert float(state["samples"]["on"][1][0, 0]) == 2.5
    # 读回的窗口能直接交给汇总函数。 / The windows read back go straight into the summary.
    assert demo3._arm_summary(state["windows"]["on"])["ns_per_day_median"] == pytest.approx(
        statistics.median(
            w["ns_per_day"] for w in INTERRUPTED_RUN["engines_partial"]["on"]["windows"]
        )
    )


def test_load_resume_state_ignores_arrays_that_do_not_fit(tmp_path: Path) -> None:
    """样本数不对、含有非有限数或根本不是数组的文件都当作不存在。
    A file with another number of samples, with non-finite numbers, or that is no array at all
    counts as missing."""
    on_disk, run = as_written_by_this_version(INTERRUPTED_RUN), this_run_like(INTERRUPTED_RUN)
    (tmp_path / demo3.leg_files(LEG)["json"]).write_text(json.dumps(on_disk), encoding="utf-8")
    write_partial(tmp_path, "off", (3, 100, 11))  # 另一次运行的样本数 / samples of another run
    write_partial(tmp_path, "on", (2, 500, 11), float("nan"))
    assert (
        demo3.load_resume_state(str(tmp_path), run, ["off", "on"], 500)["plan"]["resume"] is False
    )
    write_partial(tmp_path, "on", (2, 500, 11))
    for garbage in (b"not an array", b""):
        (tmp_path / demo3.leg_files(LEG)["u_kn_partial"]["off"]).write_bytes(garbage)
        state = demo3.load_resume_state(str(tmp_path), run, ["off", "on"], 500)
        assert state["plan"]["finished"] == {"on": 2}
    # 没有 JSON，或 JSON 写坏了：不续跑，不抛异常。
    # No JSON, or a broken one: no resume and no exception.
    (tmp_path / demo3.leg_files(LEG)["json"]).write_text("{ not json", encoding="utf-8")
    assert (
        demo3.load_resume_state(str(tmp_path), run, ["off", "on"], 500)["plan"]["resume"] is False
    )
    (tmp_path / demo3.leg_files(LEG)["json"]).unlink()
    assert (
        demo3.load_resume_state(str(tmp_path), run, ["off", "on"], 500)["plan"]["resume"] is False
    )


# ==============================================================================================
# 退出状态 / the exit status
# ==============================================================================================
def finished_run(**extra: Any) -> dict[str, Any]:
    """一次两路都完成的运行的结果字典（只含 recorded_problems 要看的键）。
    The result dict of a run in which both arms finished (only the keys recorded_problems looks
    at)."""
    data: dict[str, Any] = {
        "stage": "complete",
        "engines": {
            "off": {"dg_kcal_mol": -0.50, "ddg_kcal_mol": 0.03},
            "on": {"dg_kcal_mol": -0.46, "ddg_kcal_mol": 0.04},
        },
        "comparison": {"n_windows_used": 11, "dynamics_speedup": 1.0},
    }
    data.update(extra)
    return data


def test_a_complete_run_records_no_problem() -> None:
    """请求的每一路都有自由能、对比有效：没有问题，退出状态 0。
    Every requested arm has a free energy and the comparison is valid: no problem, exit status 0."""
    assert demo3.recorded_problems(finished_run(), ["off", "on"]) == []
    assert demo3.EXIT_COMPLETE == 0
    assert demo3.EXIT_RECORDED_PROBLEM == 3
    # 只请求 OFF 的运行，没有 ON 不算问题。 / For an OFF-only run a missing ON is no problem.
    off_only = finished_run()
    del off_only["engines"]["on"], off_only["comparison"]
    assert demo3.recorded_problems(off_only, ["off"]) == []


def test_recorded_errors_and_refusals_are_listed() -> None:
    """记录在案的错误和拒绝各产生一条说明；有任何一条，退出状态就是 3。
    Every error or refusal on record yields one sentence; with any of them the exit status is 3."""
    refused = finished_run(on_refused="box too small")
    del refused["engines"]["on"], refused["comparison"]
    problems = demo3.recorded_problems(refused, ["off", "on"])
    assert any("refused" in p for p in problems)
    assert any("no result for the requested ON arm" in p for p in problems)

    failed = finished_run(on_failed={"stage": "window 3", "error": "FloatingPointError: nan"})
    del failed["engines"]["on"], failed["comparison"]
    assert any("failed at window 3" in p for p in demo3.recorded_problems(failed, ["off", "on"]))

    # MBAR 没有给出数值（JSON 里是 null）。 / MBAR gave no number (null in the JSON).
    no_dg = finished_run()
    no_dg["engines"]["on"] = {"dg_kcal_mol": None, "note": "neighbouring windows do not overlap"}
    problems = demo3.recorded_problems(no_dg, ["off", "on"])
    assert len(problems) == 1 and "do not overlap" in problems[0]

    void = finished_run(comparison={"n_windows_used": 0, "void_reason": "all 11 excluded"})
    assert any("void" in p for p in demo3.recorded_problems(void, ["off", "on"]))

    broken = finished_run(comparison_error="KeyError: 'x'")
    assert any("could not be computed" in p for p in demo3.recorded_problems(broken, ["off", "on"]))

    protocol = finished_run(openfe_protocol={"on": {"ok": False, "error": "boom"}})
    assert any("OpenFE" in p for p in demo3.recorded_problems(protocol, ["off", "on"]))
    protocol = finished_run(openfe_protocol={"off": {"ok": True}})
    assert demo3.recorded_problems(protocol, ["off", "on"]) == []


# ==============================================================================================
# 一路的合计 / the totals of one arm
# ==============================================================================================
def test_arm_summary_totals_and_flags() -> None:
    """合计、受干扰的窗口数、速度的中位数和范围、时钟的中位数。
    Totals, the count of disturbed windows, median and range of the speed, the median clock."""
    windows = [
        window(10.0, 0.4, 0.2, clock_mhz=1500.0, temperature_c=61.0),
        window(20.0, 0.6, 0.3, disturbed=True, clock_mhz=1300.0),
        window(12.5, 0.5, 0.1, disturbed=None, clock_mhz=1400.0, temperature_c=59.0),
    ]
    summary = demo3._arm_summary(windows)
    assert summary["wall_dynamics_s"] == pytest.approx(42.5)
    assert summary["wall_energy_s"] == pytest.approx(1.5)
    assert summary["wall_total_s"] == pytest.approx(44.0)
    # 启动不含热身；热身单独合计。 / The set-up excludes the thermal warm-up, totalled on its own.
    assert summary["wall_setup_s"] == pytest.approx(3 * (1.0 + 0.1 + 0.01) + 0.2 + 0.3 + 0.1)
    assert summary["wall_thermal_warmup_s"] == pytest.approx(30.0)
    assert summary["wall_total_with_setup_s"] == pytest.approx(
        summary["wall_setup_s"] + summary["wall_total_s"]
    )
    assert summary["disturbed_windows"] == 1
    assert summary["quiet_check_unavailable_windows"] == 1
    speeds = sorted(w["ns_per_day"] for w in windows)
    assert summary["ns_per_day_min"] == pytest.approx(speeds[0])
    assert summary["ns_per_day_median"] == pytest.approx(speeds[1])
    assert summary["ns_per_day_max"] == pytest.approx(speeds[2])
    assert summary["clock_mhz_p50_median"] == pytest.approx(1400.0)
    assert summary["temperature_c_p50_median"] == pytest.approx(60.0)
    # 没有 GPU 读数时是 None。 / None without GPU readings.
    assert demo3._arm_summary([window(10.0, 0.4, 0.2)])["clock_mhz_p50_median"] is None
    # 每个窗口一个 Context：一次性开销是各窗口的平均值（建 Context 1.0 s、第一遍能量重算 0.01 s、第一次使用
    # 0.2 / 0.3 / 0.1 s），它已经在各窗口的 setup_s 里，所以 wall_setup_s 不再另加。
    # One Context per window: the one-off cost is the mean over the windows (1.0 s for the
    # Context, 0.01 s for the first energy sweep, 0.2 / 0.3 / 0.1 s for the first use); it is
    # inside the setup_s of the windows already, so wall_setup_s does not add it again.
    assert summary["contexts"] == "per-window"
    assert summary["n_contexts"] == 3
    assert summary["one_off_s"]["first_use_s"] == pytest.approx(0.2)
    assert summary["one_off_s"]["total_s"] == pytest.approx(1.0 + 0.2 + 0.01)
    assert summary["one_off_repeats"] == []
    assert summary["wall_one_off_s"] == pytest.approx(3 * (1.0 + 0.01) + 0.2 + 0.3 + 0.1)
    # 采样这一步实际等的时间 = 启动 + 热身 + 动力学 + 能量重算。
    # What the sampling step really made one wait = set-up + thermal warm-up + dynamics + energy
    # sweeps.
    assert summary["wall_time_to_solution_s"] == pytest.approx(
        summary["wall_setup_s"] + 30.0 + 44.0
    )


# ==============================================================================================
# 给演示页面的配体结构 / the ligand structure for the demo page
# ==============================================================================================
def test_ligand_block_lists_roles_and_bonds_in_local_indices() -> None:
    """配体原子按杂化体系里的下标排序，各带角色；键只留两端都是配体原子的，下标换成列表里的位置。
    The ligand atoms are sorted by their index in the hybrid System and carry their role; only
    bonds with both ends in the ligand remain, with the indices turned into positions in the list."""
    topology = app.Topology()
    chain = topology.addChain()
    water = topology.addResidue("HOH", chain)
    ligand = topology.addResidue("LIG", chain)
    carbon, hydrogen, oxygen = (app.Element.getBySymbol(s) for s in ("C", "H", "O"))
    # 杂化体系里的下标：0、1 是水，2 到 5 是配体。
    # Indices in the hybrid System: 0 and 1 are water, 2 to 5 the ligand.
    o_w = topology.addAtom("O", oxygen, water)
    h_w = topology.addAtom("H1", hydrogen, water)
    c_core = topology.addAtom("C1", carbon, ligand)
    c_core2 = topology.addAtom("C2", carbon, ligand)
    h_old = topology.addAtom("H1", hydrogen, ligand)
    c_new = topology.addAtom("C7", carbon, ligand)
    topology.addBond(o_w, h_w)
    topology.addBond(c_core, c_core2)
    topology.addBond(c_core2, h_old)
    topology.addBond(c_new, c_core2)
    positions = np.arange(18, dtype=float).reshape(6, 3) / 10.0 + 0.00004
    classes = {
        "core_atoms": {3, 2},
        "unique_old_atoms": {4},
        "unique_new_atoms": {5},
        "environment_atoms": {0, 1},
    }
    block = demo3.ligand_block(topology, positions, classes)
    assert [a["element"] for a in block["atoms"]] == ["C", "C", "H", "C"]
    assert [a["role"] for a in block["atoms"]] == ["core", "core", "unique_old", "unique_new"]
    # 坐标取自杂化体系的第 2 到 5 行，保留四位小数。
    # The coordinates are rows 2 to 5 of the hybrid System, four decimals.
    assert block["atoms"][0]["xyz_nm"] == [0.6, 0.7, 0.8]
    assert block["atoms"][3]["xyz_nm"] == [1.5, 1.6, 1.7]
    # 水的那条键不在里面；下标是列表里的位置，每条键 i < j，按顺序排列。
    # The bond of the water is not listed; indices are positions in the list, i < j in every bond,
    # in sorted order.
    assert block["bonds"] == [[0, 1], [1, 2], [1, 3]]
    # 结果能原样写成 JSON。 / The result goes into JSON as it is.
    assert json.loads(json.dumps(block)) == block


# ==============================================================================================
# 重现命令和 settings / the reproduce command and the settings
# ==============================================================================================
def test_reproduce_options_parse_back_into_the_same_run() -> None:
    """重现命令里的选项重新解析之后，得到和原来完全相同的一组设置。
    The options of the reproduce command, parsed again, give exactly the settings of the original
    run."""
    for argv in (
        [],
        ["--prod-ps", "37.5", "--sample-ps", "0.3", "--windows", "7", "--seed", "11"],
        ["--quick", "--out", "some folder/with a space", "--engines", "on,off"],
        [
            "--openfe-protocol",
            "both",
            "--openfe-prod-ps",
            "8",
            "--method",
            "pme",
            "--mask",
            "flags",
        ],
        ["--thermal-warmup-s", "0", "--wait-quiet-s", "0", "--max-total-wait-s", "60"],
        ["--edge", "benzene_toluene", "--contexts", "per-window"],
        ["--legs", "solvent", "--contexts", "shared"],
    ):
        args = demo3.parse_args(argv)
        out_is_default = "--out" not in argv
        options = demo3.reproduce_options(args, "am1bcc", False, out_is_default)
        again = demo3.parse_args(options)
        expected = dict(vars(args), charges="am1bcc")
        assert vars(again) == expected, argv
        # 哪条边、哪几支、Context 的用法都逐项写在命令里，不依赖默认值。
        # The edge, the legs and the way Contexts are used are spelled out in the command and do
        # not rest on defaults.
        for option in ("--edge", "--legs", "--contexts"):
            assert option in options, option
        # 经过 shell 的引号规则也不变（输出目录里有空格）。
        # Unchanged by the quoting rules of a shell as well (the output directory has a space).
        command = cc.reproduce_command("demo3_fep_on_off.py", options)
        assert (
            shlex.split(command) == ["bash", "in_env.sh", "python", "demo3_fep_on_off.py"] + options
        )
    # 模拟运行（--simulate 或环境变量）在命令里写明。
    # A simulated run (--simulate or the environment variable) is spelled out in the command.
    assert "--simulate" in demo3.reproduce_options(demo3.parse_args([]), "nagl", True, True)
    # TYK2 用数据集的电荷（"dataset" 不是 --charges 认得的值）：命令里原样写命令行上的 --charges，重新解析
    # 之后还是同一组设置。
    # TYK2 uses the charges of the dataset ("dataset" is no value --charges accepts): the command
    # carries --charges as it was on the command line and parses back into the same settings.
    args = demo3.parse_args(["--charges", "nagl"])
    options = demo3.reproduce_options(args, "dataset", False, True)
    assert options[options.index("--charges") + 1] == "nagl"
    assert vars(demo3.parse_args(options)) == vars(args)


def test_settings_record_everything_a_resume_checks() -> None:
    """续跑核对的每一项都在 settings 里，而且有值；否则续跑会永远因为"没有记录"而被拒绝。
    Everything a resume checks is in the settings and has a value; otherwise every resume would be
    refused for a value that is not on record."""
    args = demo3.parse_args([])
    settings = demo3.run_settings(args, "am1bcc", ["off", "on"], 250, 100, False, True)
    for key in demo3.IDENTITY_SETTINGS:
        assert settings.get(key) is not None, key
    assert settings["seed"] == args.seed
    assert settings["warmup_steps"] == args.warmup
    assert settings["thermal_warmup_s"] == demo3.THERMAL_WARMUP_S
    # settings 写明 setup_s 由哪几段组成：热身不在其中。
    # The settings state which parts make up setup_s: the thermal warm-up is not among them.
    assert settings["setup_parts"] == list(demo3.SETUP_PARTS)
    assert "thermal_warmup_s" not in settings["setup_parts"]
    assert settings["one_off_parts"] == ["context_s", "first_use_s", "first_sweep_s"]
    # 默认：TYK2 的两支，每一路每一支共用一个 Context。
    # The defaults: both legs of TYK2, one Context per arm and leg.
    assert (settings["edge"], settings["legs"], settings["contexts"]) == (
        "tyk2",
        ["complex", "solvent"],
        "shared",
    )
    for option in ("--edge tyk2", "--legs complex,solvent", "--contexts shared"):
        assert option in settings["reproduce"], option
    assert settings["reproduce"].startswith("bash in_env.sh python demo3_fep_on_off.py ")
    for option in ("--seed 2026", "--warmup", "--thermal-warmup-s", "--method prolate"):
        assert option in settings["reproduce"], option
    for option in ("--mask auto", "--padding-nm 1.7", "--charges am1bcc", "--wait-quiet-s"):
        assert option in settings["reproduce"], option
    assert "--max-total-wait-s" in settings["reproduce"]
    # run_identity 从一个结果字典里取出的正是这些项。
    # run_identity takes exactly these entries out of a result dict.
    identity = demo3.run_identity({"n_atoms": 3739, "settings": settings})
    assert identity["n_atoms"] == 3739
    assert identity["settings.seed"] == args.seed
    assert identity["n_windows"] is None
    assert set(identity) == set(demo3.IDENTITY_KEYS) | {
        "settings." + key for key in demo3.IDENTITY_SETTINGS
    }
