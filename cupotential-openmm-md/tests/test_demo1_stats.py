#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_demo1_stats.py -- demo1 的统计量、帧文件编码和运行流程（不需要 GPU，也不需要插件）
                             Statistics, frame encoding and control flow of demo1 (needs neither
                             a GPU nor the plugin)
==============================================================================================

[中文]
为什么有这个测试
    demo1 写进 JSON 的每一个统计量都要名副其实：块平均标准误、间隔速度的百分位数、两条路径之差
    相当于合并标准误的多少倍。演示网页还要按文字说明的编码把 demo1_frames.json 解回坐标。这些
    都是纯函数，用手算的例子和合成的数据就能钉死，不需要跑一次 GPU 模拟才知道对不对。

它检查什么
    统计量
      * block_standard_error：手算的例子；除不尽时丢掉最前面的样本；样本不够时是 nan；一条块状
        相关的序列上，它比朴素标准误大（这正是要用块平均的原因）。
      * mean_and_errors：平均值和朴素标准误的手算值。
      * interval_speed：手算的 p05 / p50 / p95；200 个间隔时与 numpy.percentile 一致；最后一个
        间隔可以更短；耗时为 0 的间隔不计入。
      * difference_in_sigma / compare_arms：合并标准误的算术（3-4-5 三角形），差的符号是 ON 减
        OFF，NVT 下密度的倍数没有定义，速度比的说明文字。
    帧文件
      * frame_atoms（schema 1）：留下溶质原子和水的氧原子；水按组成认定；键的下标指向保留下来的
        原子。
      * frame_selection：非水原子不超过 200 个的体系仍然是 schema 1；多于 200 个的（带蛋白质的）
        换成 schema 2：只留非水、非离子的重原子，原子名、残基名、残基编号、链四个列表和元素
        列表等长，键只连保留下来的原子；一盒盐水没有重原子可留，仍是 schema 1。
      * frame_indices：schema 1 最多 120 帧，schema 2 最多 60 帧，均匀，首尾都在。
      * centre_and_wrap / encode_frames（schema 1）：把一份"已知答案"的坐标整体平移、再给每个
        原子加上任意的周期镜像，编码后按文字说明独立地解码，应当回到已知答案（差不超过一个量化
        台阶）；溶质的中心在盒子中心；所有坐标都在盒子里；字节序是小端。
      * molecule_plan / centre_whole_molecules / encode_frames（schema 2）：一个合成的"蛋白质"
        （两条链，合起来占了盒子的九成长度）被盒子的边界切开，不管是按分子还是按原子切的，
        出来都是完整的一个复合物，几何中心在盒子中心，没有一根键被拉长；这里按两条链的中心取
        最近镜像会把第二条链放错。尾巴伸出盒子时整体平移回来；比盒子还长的分子被拒绝。
      * 随项目提供的 thrombin（它的一条链存在盒子的另一个镜像里）：三条链拼成一个复合物。数据
        文件不在时跳过。
      * 三斜盒子、非有限的坐标被拒绝；取帧和写帧文件出错时不抛出异常。
    体系的选择
      * build_requested_system：没有给 --system 时用 tyk2；它建不出来时打印一行双语说明并退回
        原来的小体系；点名要的体系建不出来时异常照常抛出。
    运行流程（OpenMM 的 CPU 平台，一个小水盒子）
      * run_production：间隔个数、CSV 行数、计时区间、帧的个数和时间轴（帧数的上限取自缓冲的
        limit）；观测量不再有限时立刻停下。
      * run_arm：开跑前和跑完后各检查一次，跑完后的检查在 Context 释放之后；disturbed 和
        quiet_check_unavailable 的取值；GPU 采样拿到的是成品模拟的区间。安静检查和 GPU 采样在
        这里用替身，所以测试不调用 nvidia-smi。
      * main：用模拟器（cupo_sim）在 CPU 平台上从头到尾跑两遍。一遍没有给 --system、默认体系
        又建不出来：退回小体系，两条路径都跑完（退出码 0，JSON、帧文件、reproduce 命令都在）；
        一遍 ON 被预检查拒绝（退出码 3，OFF 的结果仍在）。
    报告
      * reproduce_options、run_settings、wait_budget_exhausted、build_report 的条件键、
        print_summary 给速度比加的说明。

它不检查什么
    不运行插件，不创建 CUDA Context：真实的 ON 路径、nvidia-smi 的读数、真实的速度都不在这里。
    cupo_common 里的安静检查和 GPU 采样本身也不是这里检验的对象，出图同样不是。带蛋白质的体系
    没有在这里从头到尾跑过（在 CPU 平台上太慢）：schema 2 只在选择、几何和编码这三层被检验。

[English]
Why this test exists
    Every statistic demo1 writes into its JSON has to be what its name says: the block standard
    error, the percentiles of the interval speeds, the difference between the arms in units of
    the combined standard error. The demo page, in turn, decodes demo1_frames.json by the
    encoding described in words. All of this is pure functions that hand-computed cases and
    synthetic data can pin down; no GPU simulation is needed to know whether they are right.

What it checks
    Statistics
      * block_standard_error: a hand-computed case; a remainder drops the earliest samples; too
        few samples give nan; on a block-correlated series it exceeds the naive standard error
        (the very reason for block averaging).
      * mean_and_errors: hand-computed mean and naive standard error.
      * interval_speed: hand-computed p05 / p50 / p95; agreement with numpy.percentile for 200
        intervals; a shorter last interval; an interval of zero time is left out.
      * difference_in_sigma / compare_arms: the arithmetic of the combined standard error (a
        3-4-5 triangle), the sign of a difference (ON minus OFF), the undefined ratio of the
        density under NVT, the wording of the note on the speed ratio.
    Frame file
      * frame_atoms (schema 1): solute atoms and water oxygens are kept; water is recognised by
        composition; bond indices point into the kept atoms.
      * frame_selection: a system with up to 200 non-water atoms stays at schema 1; one with more
        (a system with a protein) switches to schema 2: only the non-water, non-ion heavy atoms
        are kept, the four lists of atom name, residue name, residue number and chain are as
        long as the list of elements, and the bonds connect kept atoms only; a box of brine has
        no heavy atom to keep and stays at schema 1.
      * frame_indices: at most 120 frames in schema 1 and 60 in schema 2, evenly spaced, first
        and last included.
      * centre_and_wrap / encode_frames (schema 1): coordinates with a known answer are
        translated as a whole and every atom is given arbitrary periodic images; encoded and
        then decoded independently, by the encoding as described in words, they must return to
        the known answer (within one quantisation step); the solute centre sits at the box
        centre; every coordinate is inside the box; the byte order is little-endian.
      * molecule_plan / centre_whole_molecules / encode_frames (schema 2): a synthetic "protein"
        (two chains that together take up nine tenths of the box length) is cut by the faces of
        the box, by molecule or by atom, and comes out as one whole complex with its geometric
        centre at the box centre and not one bond stretched; a nearest image taken between the
        centres of the two chains would misplace the second chain here. A tail that sticks out
        of the box is brought back by moving everything; a molecule longer than the box is
        refused.
      * the thrombin that ships with the project (one of its chains is stored in another image
        of the box): the three chains come out as one complex. Skipped when the data file is
        absent.
      * a triclinic box and non-finite coordinates are refused; a failing frame read and a
        failing frame file do not raise.
    Choice of the system
      * build_requested_system: without --system it is tyk2; when that cannot be built, one
        bilingual line says so and the former small system takes its place; a system asked for
        by name that cannot be built still raises.
    Control flow (OpenMM's CPU platform, a small water box)
      * run_production: number of intervals, CSV rows, timed window, number and time axis of the
        frames (their largest number comes from the limit of the buffer); it stops at once when
        an observable is no longer finite.
      * run_arm: one check before and one after the arm, the latter once the Context is released;
        the values of disturbed and quiet_check_unavailable; the GPU sampling is given the
        production section. The quiet check and the GPU sampling are stand-ins here, so the test
        never calls nvidia-smi.
      * main: two runs from start to finish with the simulator (cupo_sim) on the CPU platform.
        In one --system is not given and the default system cannot be built: the small system
        takes its place and both arms finish (exit status 0; the JSON, the frame file and the
        reproduce command are all there); in the other the pre-check refuses ON (exit status 3,
        with the OFF result still in place).
    Report
      * reproduce_options, run_settings, wait_budget_exhausted, the conditional keys of
        build_report and the note print_summary attaches to the speed ratio.

What it does not check
    The plugin is not run and no CUDA Context is created: the real ON arm, the readings of
    nvidia-smi and real speeds are out of scope. The quiet check and the GPU sampling of
    cupo_common themselves are not what is under test here, and neither is the figure. No system
    with a protein is run from start to finish here (too slow on the CPU platform): schema 2 is
    checked at the three levels of selection, geometry and encoding only.

运行 / run (从任何目录都可以 / from any directory):
    bash in_env.sh python -m pytest tests/test_demo1_stats.py -q
    Cursor: 任务 / task "cuPotential: run tests"，或测试面板 / or the Testing panel
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import functools
import gzip
import io
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

# 缺少 OpenMM 时跳过整个文件（例如用错了解释器），而不是在收集阶段报 ImportError。
# Without OpenMM (the wrong interpreter, for instance) skip the whole file instead of failing with
# an ImportError during collection.
mm = pytest.importorskip("openmm")
app = pytest.importorskip("openmm.app")
unit = mm.unit

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import cupo_common as cc  # noqa: E402
import demo1_simple_md as demo1  # noqa: E402

# 4 fs 步长下，每步 1 ms 对应的 ns/day：86400 s x 4e-6 ns / 1e-3 s。下面手算百分位数时用它。
# ns/day of 1 ms per step at a 4 fs time step: 86400 s x 4e-6 ns / 1e-3 s. The hand-computed
# percentiles below are built on it.
NS_PER_DAY_AT_1_MS = 345.6


# ==============================================================================================
# 统计量 / statistics
# ==============================================================================================
def test_block_standard_error_matches_a_hand_computed_case() -> None:
    """1..10 切成 5 块：块平均值 1.5, 3.5, 5.5, 7.5, 9.5，样本方差 10，标准误 sqrt(10 / 5) = sqrt(2)。
    1..10 in 5 blocks: block means 1.5, 3.5, 5.5, 7.5, 9.5, sample variance 10, standard error
    sqrt(10 / 5) = sqrt(2).
    """
    result = demo1.block_standard_error([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_blocks=5)
    assert result["sem_block"] == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert result["n_blocks"] == 5
    assert result["block_samples"] == 2


def test_block_standard_error_drops_the_earliest_samples_of_a_remainder() -> None:
    """12 个样本、5 块：每块 2 个，最前面的 2 个被丢掉，所以它们再离谱也不影响结果。
    12 samples in 5 blocks: 2 per block, the first 2 are dropped, so however wild they are they
    do not change the result.
    """
    result = demo1.block_standard_error([1e6, -1e6, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert result["sem_block"] == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert result["block_samples"] == 2


def test_block_standard_error_is_undefined_with_fewer_samples_than_blocks() -> None:
    """样本数少于块数时没有块可言：标准误是 nan，n_blocks 和 block_samples 是 0，不是硬凑的数。
    Fewer samples than blocks leave no blocks to speak of: the standard error is nan and n_blocks
    and block_samples are 0, not made-up numbers.
    """
    result = demo1.block_standard_error([1.0, 2.0, 3.0, 4.0])
    assert math.isnan(result["sem_block"])
    assert result["n_blocks"] == 0
    assert result["block_samples"] == 0
    # 恰好 5 个样本：5 块，每块 1 个，块平均标准误就是朴素标准误。
    # Exactly 5 samples: 5 blocks of 1, and the block standard error is the naive one.
    five = [1.0, 2.0, 4.0, 8.0, 16.0]
    both = demo1.mean_and_errors(five)
    assert both["n_blocks"] == 5 and both["block_samples"] == 1
    assert both["sem_block"] == pytest.approx(both["sem_naive"], rel=1e-12)


def test_block_standard_error_exceeds_the_naive_one_on_a_correlated_series() -> None:
    """一条块状相关的序列：20 个 0、20 个 1 交替五段。朴素标准误把 100 个样本当作互不相关，得到
    0.049；块平均（块平均值 0, 1, 0, 1, 0）得到 sqrt(0.3 / 5) = 0.245，大了约五倍。
    A block-correlated series: five alternating stretches of 20 zeros and 20 ones. The naive
    standard error treats the 100 samples as uncorrelated and gives 0.049; block averaging (block
    means 0, 1, 0, 1, 0) gives sqrt(0.3 / 5) = 0.245, about five times as much.
    """
    series = ([0.0] * 20 + [1.0] * 20) * 2 + [0.0] * 20
    result = demo1.mean_and_errors(series)
    assert result["mean"] == pytest.approx(0.4, abs=1e-12)
    assert result["sem_block"] == pytest.approx(math.sqrt(0.3 / 5.0), rel=1e-12)
    # 朴素标准误：样本方差 (60 x 0.4^2 + 40 x 0.6^2) / 99，再除以 100 开方。
    # Naive standard error: sample variance (60 x 0.4^2 + 40 x 0.6^2) / 99, over 100, square root.
    assert result["sem_naive"] == pytest.approx(math.sqrt(24.0 / 99.0 / 100.0), rel=1e-12)
    assert result["sem_block"] > 4.0 * result["sem_naive"]


def test_standard_errors_of_constant_and_of_non_finite_series() -> None:
    """常数序列的两种标准误正好是 0（不是舍入误差）；含 nan 或 inf 的序列得到 nan，而不是异常。
    Both standard errors of a constant series are exactly 0 (not a rounding error); a series with
    a nan or an inf gives nan, not an exception.
    """
    constant = demo1.mean_and_errors([0.9871234567891234] * 100)
    assert constant["mean"] == 0.9871234567891234
    assert constant["sem_naive"] == 0.0 and constant["sem_block"] == 0.0
    assert constant["n_blocks"] == 5 and constant["block_samples"] == 20
    for bad in (float("nan"), float("inf")):
        broken = demo1.mean_and_errors([1.0, 2.0, bad, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        assert math.isnan(broken["mean"])
        assert math.isnan(broken["sem_naive"]) and math.isnan(broken["sem_block"])
    # 非有限的样本落在被丢掉的那一段里时，块平均标准误不受影响。
    # A non-finite sample inside the dropped remainder leaves the block standard error alone.
    dropped = demo1.block_standard_error([float("nan"), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert dropped["sem_block"] == pytest.approx(math.sqrt(2.0), rel=1e-12)


def test_mean_and_errors_matches_a_hand_computed_case() -> None:
    """1..10：平均值 5.5；样本方差 82.5 / 9，朴素标准误 sqrt(82.5 / 9 / 10)。
    1..10: mean 5.5; sample variance 82.5 / 9, naive standard error sqrt(82.5 / 9 / 10).
    """
    result = demo1.mean_and_errors(range(1, 11))
    assert set(result) == {"mean", "sem_naive", "sem_block", "n_blocks", "block_samples"}
    assert result["mean"] == pytest.approx(5.5, rel=1e-12)
    assert result["sem_naive"] == pytest.approx(math.sqrt(82.5 / 9.0 / 10.0), rel=1e-12)
    assert result["sem_block"] == pytest.approx(math.sqrt(2.0), rel=1e-12)
    # 只有一个样本时两种标准误都没有定义。 / With a single sample neither error is defined.
    single = demo1.mean_and_errors([3.0])
    assert single["mean"] == 3.0
    assert math.isnan(single["sem_naive"]) and math.isnan(single["sem_block"])


def test_interval_speed_percentiles_match_a_hand_computed_case() -> None:
    """三个间隔，每步 1、2、4 ms：速度 345.6、172.8、86.4 ns/day。排序后线性插值：p50 = 172.8，
    p05 = 86.4 + 0.1 x 86.4 = 95.04，p95 = 172.8 + 0.9 x 172.8 = 328.32。
    Three intervals at 1, 2 and 4 ms per step: speeds of 345.6, 172.8 and 86.4 ns/day. Sorted and
    linearly interpolated: p50 = 172.8, p05 = 86.4 + 0.1 x 86.4 = 95.04, p95 = 172.8 + 0.9 x
    172.8 = 328.32.
    """
    result = demo1.interval_speed([0.1, 0.2, 0.4], [100, 100, 100], timestep_fs=4.0)
    assert result["interval_ms_per_step"] == pytest.approx([1.0, 2.0, 4.0], rel=1e-12)
    assert result["n_intervals"] == 3
    assert result["ns_per_day_p50"] == pytest.approx(NS_PER_DAY_AT_1_MS / 2.0, rel=1e-12)
    assert result["ns_per_day_p05"] == pytest.approx(95.04, rel=1e-12)
    assert result["ns_per_day_p95"] == pytest.approx(328.32, rel=1e-12)


def test_interval_speed_uses_the_steps_of_each_interval() -> None:
    """最后一个间隔只有一半的步数、用了一半的时间：每步耗时相同，所以三个百分位数都是同一个值。
    The last interval has half the steps and took half the time: the time per step is the same,
    and all three percentiles coincide.
    """
    result = demo1.interval_speed([0.1, 0.1, 0.05], [100, 100, 50], timestep_fs=4.0)
    assert result["interval_ms_per_step"] == pytest.approx([1.0, 1.0, 1.0], rel=1e-12)
    for key in ("ns_per_day_p05", "ns_per_day_p50", "ns_per_day_p95"):
        assert result[key] == pytest.approx(NS_PER_DAY_AT_1_MS, rel=1e-12)


def test_interval_speed_agrees_with_numpy_for_the_default_number_of_intervals() -> None:
    """200 个间隔（默认设置的个数）：三个百分位数和 numpy.percentile 在 ns/day 空间里算的一致。
    200 intervals (the number of the defaults): the three percentiles agree with numpy.percentile
    taken in the space of ns/day.
    """
    rng = np.random.default_rng(20261126)
    seconds = rng.uniform(0.004, 0.006, size=200)
    steps = [250] * 200
    result = demo1.interval_speed(list(seconds), steps, timestep_fs=4.0)
    speeds = 86400.0 * 4.0e-6 / (seconds / 250.0)
    expected = np.percentile(speeds, [5.0, 50.0, 95.0])
    assert result["n_intervals"] == 200
    assert len(result["interval_ms_per_step"]) == 200
    assert result["ns_per_day_p05"] == pytest.approx(expected[0], rel=1e-12)
    assert result["ns_per_day_p50"] == pytest.approx(expected[1], rel=1e-12)
    assert result["ns_per_day_p95"] == pytest.approx(expected[2], rel=1e-12)
    # p05 是慢的一端，p95 是快的一端。 / p05 is the slow end and p95 the fast one.
    assert result["ns_per_day_p05"] < result["ns_per_day_p50"] < result["ns_per_day_p95"]


def test_interval_speed_leaves_out_an_interval_without_a_measurable_time() -> None:
    """耗时为 0 的间隔没有速度：它留在耗时序列里，但不进入百分位数，n_intervals 也不数它。
    An interval of zero time has no speed: it stays in the series of times but not in the
    percentiles, and n_intervals does not count it.
    """
    result = demo1.interval_speed([0.1, 0.0], [100, 100], timestep_fs=4.0)
    assert result["interval_ms_per_step"] == [1.0, 0.0]
    assert result["n_intervals"] == 1
    assert result["ns_per_day_p50"] == pytest.approx(NS_PER_DAY_AT_1_MS, rel=1e-12)
    # 一个可用的间隔都没有：nan，而不是异常。 / No usable interval at all: nan, not an exception.
    assert math.isnan(demo1.interval_speed([], [])["ns_per_day_p50"])
    with pytest.raises(ValueError):
        demo1.interval_speed([0.1, 0.2], [100])


def test_difference_in_sigma_uses_the_root_of_the_summed_squares() -> None:
    """标准误 0.3 和 0.4 合并成 0.5（3-4-5 三角形），所以差 0.6 是 1.2 倍，差 -0.25 是 -0.5 倍。
    Standard errors of 0.3 and 0.4 combine to 0.5 (a 3-4-5 triangle), so a difference of 0.6 is
    1.2 of it and a difference of -0.25 is -0.5 of it.
    """
    assert demo1.difference_in_sigma(0.6, 0.3, 0.4) == pytest.approx(1.2, rel=1e-12)
    assert demo1.difference_in_sigma(-0.25, 0.4, 0.3) == pytest.approx(-0.5, rel=1e-12)
    # 没有定义的情况都是 nan：两个标准误都是 0，或者其中一个是 nan。
    # The undefined cases are nan: both standard errors are 0, or one of them is nan.
    assert math.isnan(demo1.difference_in_sigma(0.1, 0.0, 0.0))
    assert math.isnan(demo1.difference_in_sigma(0.1, float("nan"), 0.2))


def arm_result(
    temperature: tuple[float, float],
    density: tuple[float, float],
    potential: tuple[float, float],
    speed: float,
) -> dict[str, Any]:
    """一条路径的结果里 compare_arms() 要读的那几个键；每个元组是 (平均值, 块平均标准误)。
    The keys of an arm's result that compare_arms() reads; each tuple is (mean, block standard
    error).
    """
    return {
        "temperature_k": {"mean": temperature[0], "sem_block": temperature[1]},
        "density_g_ml": {"mean": density[0], "sem_block": density[1]},
        "potential_kj_mol": {"mean": potential[0], "sem_block": potential[1]},
        "ns_per_day_p50": speed,
    }


def test_compare_arms_reports_on_minus_off_in_units_of_the_combined_error() -> None:
    """每个量的两个标准误都取成 3 : 4，合并标准误就是 5 份，倍数可以心算。
    The two standard errors of every observable are chosen 3 : 4, so the combined error is 5
    parts and the ratios can be done in the head.
    """
    off = arm_result((300.0, 0.3), (0.990, 0.003), (-42000.0, 30.0), 1000.0)
    on = arm_result((300.6, 0.4), (0.985, 0.004), (-42050.0, 40.0), 4000.0)
    comparison = demo1.compare_arms(off, on)
    assert comparison["temperature_diff_k"] == pytest.approx(0.6, abs=1e-9)
    assert comparison["temperature_diff_sigma"] == pytest.approx(1.2, rel=1e-9)
    assert comparison["density_diff_g_ml"] == pytest.approx(-0.005, abs=1e-12)
    assert comparison["density_diff_sigma"] == pytest.approx(-1.0, rel=1e-9)
    assert comparison["potential_diff_kj_mol"] == pytest.approx(-50.0, abs=1e-9)
    assert comparison["potential_diff_sigma"] == pytest.approx(-1.0, rel=1e-9)
    assert comparison["speed_ratio"] == pytest.approx(4.0, rel=1e-12)
    # 速度比带着说明，文字是数据契约的一部分。
    # The speed ratio carries its note, whose wording is part of the data contract.
    assert comparison["speed_ratio_note"] == "one run per arm; demo2 is the benchmark"
    assert "ns_per_day_p50" in comparison["speed_ratio_basis"]


def test_compare_arms_leaves_undefined_ratios_undefined() -> None:
    """NVT 下体积不变，密度的两个标准误都是 0：差仍然给出，倍数是 nan（写进 JSON 后是 null）。
    Under NVT the volume is fixed and both standard errors of the density are 0: the difference
    is still reported, the ratio is nan (null in the JSON).
    """
    off = arm_result((300.0, 0.3), (0.990, 0.0), (-42000.0, 30.0), 0.0)
    on = arm_result((300.0, 0.4), (0.990, 0.0), (-42000.0, 40.0), 4000.0)
    comparison = demo1.compare_arms(off, on)
    assert comparison["density_diff_g_ml"] == 0.0
    assert math.isnan(comparison["density_diff_sigma"])
    assert comparison["temperature_diff_sigma"] == 0.0
    # OFF 的速度不是正数时，速度比没有定义。 / Without a positive OFF speed there is no ratio.
    assert math.isnan(comparison["speed_ratio"])


# ==============================================================================================
# 帧文件 / the frame file
# ==============================================================================================
def small_topology() -> Any:
    """一个手工搭的拓扑：3 原子的溶质、两个三点水（残基名不同）、一个带虚拟位点的四点水、一个离子。
    A hand-built topology: a 3-atom solute, two three-site waters (under different residue names),
    a four-site water with a virtual site, and an ion.

    原子序号 / atom indices: 溶质 / solute C 0, C 1, H 2; 水 / waters O 3, H 4, H 5; O 6, H 7, H 8;
    O 9, H 10, H 11, M 12（没有元素 / no element）; 离子 / ion Na 13.
    """
    element = app.Element.getBySymbol
    topology = app.Topology()
    chain = topology.addChain()
    ligand = topology.addResidue("LIG", chain)
    c1 = topology.addAtom("C1", element("C"), ligand)
    c2 = topology.addAtom("C2", element("C"), ligand)
    h1 = topology.addAtom("H1", element("H"), ligand)
    topology.addBond(c1, c2)
    topology.addBond(h1, c1)
    for name in ("HOH", "anything"):
        water = topology.addResidue(name, chain)
        oxygen = topology.addAtom("O", element("O"), water)
        for hydrogen in ("H1", "H2"):
            topology.addBond(oxygen, topology.addAtom(hydrogen, element("H"), water))
    four_site = topology.addResidue("HOH", chain)
    oxygen = topology.addAtom("O", element("O"), four_site)
    for hydrogen in ("H1", "H2"):
        topology.addBond(oxygen, topology.addAtom(hydrogen, element("H"), four_site))
    topology.addAtom("M", None, four_site)
    topology.addAtom("NA", element("Na"), topology.addResidue("NA", chain))
    return topology


def test_frame_atoms_keeps_the_solute_and_the_water_oxygens() -> None:
    """留下：溶质的 3 个原子、三个水的氧、离子。水按组成认定，所以残基名叫什么都行，虚拟位点也不
    妨碍；键 (H1, C1) 以保留列表里的下标 [0, 2] 出现。
    Kept: the 3 solute atoms, the oxygens of the three waters and the ion. Water is recognised by
    composition, so the residue name does not matter and a virtual site does not get in the way;
    the bond (H1, C1) appears as [0, 2], in indices of the kept list.
    """
    selection = demo1.frame_atoms(small_topology())
    assert selection["index"] == [0, 1, 2, 3, 6, 9, 13]
    assert selection["element"] == ["C", "C", "H", "O", "O", "O", "Na"]
    assert selection["solute"] == [True, True, True, False, False, False, True]
    assert selection["bonds_solute"] == [[0, 1], [0, 2]]


def test_residue_kind_goes_by_composition() -> None:
    """水和离子按组成认定：元素的顺序、残基名和虚拟位点都不影响结果。
    Water and ions are recognised by composition: the order of the elements, residue names and
    virtual sites do not matter.
    """
    assert demo1.residue_kind(["O", "H", "H"]) == "water"
    assert demo1.residue_kind(["H", "O", "H", None]) == "water"
    assert demo1.residue_kind(["Na"]) == "ion"
    assert demo1.residue_kind(["Cl", None]) == "ion"
    assert demo1.residue_kind(["C", "C", "H"]) == "other"
    assert demo1.residue_kind(["O", "H"]) == "other"  # 氢氧根不是水 / hydroxide is not water
    assert demo1.residue_kind([None]) == "other"
    residues = list(small_topology().residues())
    kinds = [demo1.residue_kind(demo1.residue_symbols(residue)) for residue in residues]
    assert kinds == ["other", "water", "water", "water", "ion"]


# 合成"蛋白质"里一个残基的原子，按拓扑里的顺序：(原子名, 元素)。五个重原子、两个氢。
# The atoms of one residue of the synthetic "protein", in the order of the topology: (atom name,
# element). Five heavy atoms and two hydrogens.
RESIDUE_ATOMS = (
    ("N", "N"),
    ("H", "H"),
    ("CA", "C"),
    ("HA", "H"),
    ("CB", "C"),
    ("C", "C"),
    ("O", "O"),
)
# 残基内部的键（原子名）；相邻两个残基之间另有一根 C - N。
# The bonds inside a residue (by atom name); neighbouring residues are joined by one more, C - N.
RESIDUE_BONDS = (("N", "H"), ("N", "CA"), ("CA", "HA"), ("CA", "CB"), ("CA", "C"), ("C", "O"))
# 五个重原子相对残基基点的位置 (nm)，顺序同 RESIDUE_ATOMS 里的重原子。残基内部的键长在 0.12 到
# 0.15 nm 之间；相邻残基之间的那根键由 protein_truth() 里基点的间距决定，最长约 0.52 nm。这不是
# 真实的肽键长度：这里要的只是"键比半个盒子短得多"。
# The positions (nm) of the five heavy atoms relative to the base point of their residue, in the
# order of the heavy atoms of RESIDUE_ATOMS. The bonds inside a residue are 0.12 to 0.15 nm long;
# the bond between neighbouring residues follows from the spacing of the base points in
# protein_truth() and is about 0.52 nm at most. That is not the length of a real peptide bond:
# all that matters here is that a bond is far shorter than half the box.
HEAVY_OFFSETS = np.array(
    [
        [0.00, 0.00, 0.00],
        [0.10, 0.08, 0.00],
        [0.10, 0.20, 0.08],
        [0.22, 0.02, 0.05],
        [0.24, -0.08, 0.12],
    ]
)


def protein_topology(
    chain_lengths: tuple[int, ...] = (40, 30), n_water: int = 3, n_ions: int = 2
) -> Any:
    """一个手工搭的"蛋白质"体系：几条肽链，加几个水和离子。
    A hand-built "protein" system: a few peptide chains plus some waters and ions.

    每条链是 chain_lengths 里的一项那么多个残基（RESIDUE_ATOMS，7 个原子，其中 5 个重原子），
    相邻残基用 C - N 键连起来。链的标识是 "A"、"B" ...；第一条链的残基编号从 5 开始（所以编号
    不等于位置），其余的链从 1 开始。水和离子放在最后一条链 "W" 里。默认的两条链共有 70 x 7 =
    490 个非水、非离子的原子，远多于 200。
    Each chain has as many residues as its item of chain_lengths (RESIDUE_ATOMS: 7 atoms, 5 of
    them heavy), neighbours joined by a C - N bond. The chains are called "A", "B" ...; the
    residue numbers of the first chain start at 5 (so that a number is not a position), those of
    the other chains at 1. Waters and ions go into a last chain "W". The two default chains have
    70 x 7 = 490 non-water, non-ion atoms, far more than 200.
    """
    element = app.Element.getBySymbol
    topology = app.Topology()
    for chain_number, length in enumerate(chain_lengths):
        chain = topology.addChain(id="ABCDEFGH"[chain_number])
        previous_c = None
        for position in range(length):
            number = position + (5 if chain_number == 0 else 1)
            residue = topology.addResidue("ALA", chain, id=str(number))
            atoms = {
                name: topology.addAtom(name, element(symbol), residue)
                for name, symbol in RESIDUE_ATOMS
            }
            for first, second in RESIDUE_BONDS:
                topology.addBond(atoms[first], atoms[second])
            if previous_c is not None:
                topology.addBond(previous_c, atoms["N"])
            previous_c = atoms["C"]
    solvent = topology.addChain(id="W")
    for _ in range(n_water):
        water = topology.addResidue("HOH", solvent)
        oxygen = topology.addAtom("O", element("O"), water)
        for hydrogen in ("H1", "H2"):
            topology.addBond(oxygen, topology.addAtom(hydrogen, element("H"), water))
    for k in range(n_ions):
        symbol = ("Na", "Cl")[k % 2]
        topology.addAtom(
            symbol.upper(), element(symbol), topology.addResidue(symbol.upper(), solvent)
        )
    return topology


def protein_truth(chain_lengths: tuple[int, ...] = (40, 30)) -> np.ndarray:
    """protein_topology() 里保留下来的重原子的"已知答案"坐标 (nm)，形状 (重原子数, 3)。
    The known-answer coordinates (nm) of the heavy atoms kept from protein_topology(), shape
    (heavy atoms, 3).

    第一条链故意做得不对称：前四分之三的残基绕成一个半径 0.5 nm 的线团，后四分之一沿 +x 拉成
    一条每个残基 0.36 nm 的尾巴，所以它的几何中心离尾巴尖很远。第二条链是一个线团，放在第一条
    链尾巴尖的外面，两条链不成键。默认的两条链合起来在 x 方向上跨 6.5 nm，两条链的中心相距约
    4.5 nm。
    The first chain is asymmetric on purpose: the first three quarters of its residues are wound
    into a coil of 0.5 nm radius and the last quarter is pulled out along +x into a tail of
    0.36 nm per residue, so its geometric centre is far from the tip of the tail. The second
    chain is a coil placed beyond the tip of the tail of the first; the two chains are not
    bonded. Together the two default chains span 6.5 nm along x, and the centres of the two
    chains are about 4.5 nm apart.
    """

    def coil(n_residues: int, origin: np.ndarray) -> list[np.ndarray]:
        turn = 0.9 * np.arange(n_residues)
        points = np.column_stack(
            [0.04 * np.arange(n_residues), 0.5 * np.cos(turn), 0.5 * np.sin(turn)]
        )
        return list(points + origin)

    n_coil = (3 * chain_lengths[0]) // 4
    bases = coil(n_coil, np.zeros(3))
    for _ in range(chain_lengths[0] - n_coil):
        bases.append(bases[-1] + np.array([0.36, 0.0, 0.0]))
    tip = bases[-1]
    for length in chain_lengths[1:]:
        bases.extend(coil(length, tip + np.array([0.35, 0.0, 0.0])))
    return np.vstack([base + HEAVY_OFFSETS for base in bases])


def test_frame_selection_keeps_schema_1_for_a_small_solute() -> None:
    """小溶质（3 个原子加一个离子）：schema 1，选择和 frame_atoms() 相同，每条路径最多 120 帧。
    A small solute (3 atoms plus an ion): schema 1, the selection of frame_atoms(), at most 120
    frames per arm.
    """
    topology = small_topology()
    assert demo1.non_water_atom_count(topology) == 4
    selection = demo1.frame_selection(topology)
    small = demo1.frame_atoms(topology)
    assert selection["schema"] == demo1.FRAMES_SCHEMA == 1
    assert selection["selection"] == "solute atoms and water oxygens"
    assert selection["limit"] == demo1.FRAME_LIMIT == 120
    assert selection["index"] == small["index"]
    assert selection["atoms"] == {"element": small["element"], "solute": small["solute"]}
    assert selection["bonds_solute"] == small["bonds_solute"]


def test_frame_selection_switches_to_heavy_atoms_for_a_protein() -> None:
    """带蛋白质的体系：schema 2。只留非水、非离子的重原子；四个附加的列表和元素列表等长；键只连
    保留下来的原子；每条路径最多 60 帧。
    A system with a protein: schema 2. Only the non-water, non-ion heavy atoms are kept; the four
    additional lists are as long as the list of elements; the bonds connect kept atoms only; at
    most 60 frames per arm.
    """
    topology = protein_topology()
    assert demo1.non_water_atom_count(topology) == 70 * 7 + 2
    selection = demo1.frame_selection(topology)
    assert selection["schema"] == demo1.FRAMES_SCHEMA_HEAVY == 2
    assert selection["selection"] == "non-water, non-ion heavy atoms"
    assert selection["limit"] == demo1.FRAME_LIMIT_HEAVY == 60

    atoms = selection["atoms"]
    assert set(atoms) == {"element", "solute", "name", "resname", "resid", "chain"}
    n_kept = 70 * 5
    assert len(selection["index"]) == n_kept
    assert all(len(column) == n_kept for column in atoms.values())
    # 第一个残基的 7 个原子里留下 N、CA、CB、C、O，也就是体系里的 0、2、4、5、6 号原子。
    # Of the 7 atoms of the first residue N, CA, CB, C and O remain: atoms 0, 2, 4, 5 and 6 of
    # the system.
    assert selection["index"][:5] == [0, 2, 4, 5, 6]
    assert selection["index"] == sorted(selection["index"])
    assert atoms["name"][:5] == ["N", "CA", "CB", "C", "O"]
    assert atoms["element"][:5] == ["N", "C", "C", "C", "O"]
    assert set(atoms["element"]) == {"N", "C", "O"} and set(atoms["solute"]) == {True}
    assert set(atoms["resname"]) == {"ALA"}
    # 残基编号取自拓扑（第一条链从 5 开始），不是残基的位置；链的标识原样保留。
    # The residue numbers come from the topology (the first chain starts at 5), not from the
    # position of a residue; the chain identifiers are kept as they are.
    assert atoms["resid"][:6] == [5, 5, 5, 5, 5, 6]
    assert atoms["resid"][199] == 44 and atoms["resid"][200] == 1 and atoms["resid"][-1] == 30
    assert atoms["chain"][:200] == ["A"] * 200 and atoms["chain"][200:] == ["B"] * 150
    assert all(isinstance(number, int) for number in atoms["resid"])

    # 每个残基 4 根重原子之间的键，每条链另有（残基数 - 1）根肽键；氢的键都不在。
    # 4 bonds among the heavy atoms of every residue plus (residues - 1) peptide bonds per chain;
    # no bond of a hydrogen is left.
    bonds = selection["bonds_solute"]
    assert len(bonds) == 70 * 4 + 39 + 29
    assert bonds[:5] == [[0, 1], [1, 2], [1, 3], [3, 4], [3, 5]]
    assert all(0 <= first < second < n_kept for first, second in bonds)
    assert bonds == sorted(bonds)


def test_frame_selection_parts_at_200_non_water_atoms() -> None:
    """分界正好在 200：200 个非水原子还是 schema 1，201 个就是 schema 2。全是离子的体系没有
    重原子可留，不管有多少个都是 schema 1。残基编号不是整数时，用残基在链里的位置。
    The two schemas part exactly at 200: 200 non-water atoms are still schema 1, 201 are schema
    2. A system of ions alone has no heavy atom to keep and is schema 1 however many there are.
    A residue number that is not an integer is replaced by the position of the residue in its
    chain.
    """
    assert demo1.LARGE_SOLUTE_ATOMS == 200
    at_the_limit = protein_topology(chain_lengths=(28,), n_ions=4)  # 28 x 7 + 4 = 200
    assert demo1.non_water_atom_count(at_the_limit) == 200
    assert demo1.frame_selection(at_the_limit)["schema"] == 1
    above = protein_topology(chain_lengths=(28,), n_ions=5)
    assert demo1.non_water_atom_count(above) == 201
    selection = demo1.frame_selection(above)
    assert selection["schema"] == 2 and len(selection["index"]) == 28 * 5

    brine = protein_topology(chain_lengths=(), n_water=10, n_ions=300)
    assert demo1.non_water_atom_count(brine) == 300
    selection = demo1.frame_selection(brine)
    assert selection["schema"] == 1 and selection["limit"] == 120
    assert selection["atoms"]["solute"].count(True) == 300
    assert demo1.frame_heavy_atoms(brine)["index"] == []

    odd = protein_topology(chain_lengths=(41,))
    list(odd.residues())[2].id = "7A"
    assert demo1.frame_heavy_atoms(odd)["resid"][5:16] == [6] * 5 + [3] * 5 + [8]


def test_frame_indices_are_at_most_the_limit_and_evenly_spaced() -> None:
    """不超过上限时全留；超过时恰好留 120 帧（schema 2 是 60 帧），首尾都在，相邻两帧的间距只差 1。
    Up to the limit everything is kept; beyond it exactly 120 frames remain (60 in schema 2),
    first and last among them, and the gaps between neighbours differ by at most 1.
    """
    assert demo1.frame_indices(0) == []
    assert demo1.frame_indices(7) == list(range(7))
    assert demo1.frame_indices(120) == list(range(120))
    for available in (121, 200, 300, 5000):
        picked = demo1.frame_indices(available)
        assert len(picked) == demo1.FRAME_LIMIT == 120
        assert picked[0] == 0 and picked[-1] == available - 1
        gaps = np.diff(picked)
        assert gaps.min() >= 1 and gaps.max() - gaps.min() <= 1
    assert demo1.frame_indices(10, limit=4) == [0, 3, 6, 9]
    # schema 2 的上限：默认设置的 200 个记录间隔里留 60 帧。
    # The limit of schema 2: 60 frames out of the 200 report intervals of the defaults.
    assert demo1.frame_indices(60, demo1.FRAME_LIMIT_HEAVY) == list(range(60))
    for available in (61, 200, 5000):
        picked = demo1.frame_indices(available, demo1.FRAME_LIMIT_HEAVY)
        assert len(picked) == demo1.FRAME_LIMIT_HEAVY == 60
        assert picked[0] == 0 and picked[-1] == available - 1
        gaps = np.diff(picked)
        assert gaps.min() >= 1 and gaps.max() - gaps.min() <= 1
    assert demo1.frame_limit_of({"schema": 1}) == 120 and demo1.frame_limit_of({"schema": 2}) == 60


def test_box_lengths_refuse_a_triclinic_box() -> None:
    """长方盒子给出三个边长；三斜盒子写不成"每个方向一个边长"的格式，所以被拒绝。
    A rectangular box gives its three edges; a triclinic box cannot be written as "one edge per
    direction" and is refused.
    """
    lengths = demo1.box_lengths_nm([[3.2, 0.0, 0.0], [0.0, 3.1, 0.0], [0.0, 0.0, 3.0]])
    assert lengths.tolist() == [3.2, 3.1, 3.0]
    with pytest.raises(ValueError):
        demo1.box_lengths_nm([[3.2, 0.0, 0.0], [1.0, 3.1, 0.0], [0.0, 0.0, 3.0]])
    with pytest.raises(ValueError):
        demo1.box_lengths_nm([[3.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])


def known_answer_frames(
    n_frames: int, n_solute: int = 12, n_water: int = 40, seed: int = 20261126
) -> dict[str, Any]:
    """合成一组带"已知答案"的帧，返回 {"solute", "time_ps", "box_nm", "truth", "raw"}。
    Synthesise frames with a known answer; returns {"solute", "time_ps", "box_nm", "truth",
    "raw"}.

    truth：溶质的几何中心正好在盒子中心（溶质约 0.5 nm 大），水均匀地撒在盒子里。raw：同一帧整体
    平移一个任意的量，再给每个原子的每个坐标加上任意整数倍的盒子边长。正确的"居中 + 折回"应当把
    raw 变回 truth。每一帧的盒子都不一样（NPT 下就是这样），三个方向的边长也不同。
    truth: the geometric centre of the solute sits exactly at the box centre (the solute is about
    0.5 nm across) and the water is scattered uniformly over the box. raw: the same frame moved
    as a whole by an arbitrary vector, with an arbitrary integer multiple of the box edge added
    to every coordinate of every atom. A correct "centre and wrap" must turn raw back into truth.
    Every frame has a box of its own (as under NPT), with three different edges.
    """
    rng = np.random.default_rng(seed)
    shape = rng.uniform(-0.25, 0.25, size=(n_solute, 3))
    shape -= shape.mean(axis=0)
    truth, raw, boxes = [], [], []
    for _ in range(n_frames):
        box = 3.2 * (1.0 + 0.01 * rng.uniform(-1.0, 1.0)) * np.array([1.0, 1.05, 0.95])
        centred = np.vstack([shape + 0.5 * box, rng.uniform(0.0, 1.0, size=(n_water, 3)) * box])
        translation = rng.uniform(-3.0, 3.0, size=3) * box
        images = rng.integers(-2, 3, size=centred.shape) * box
        truth.append(centred)
        raw.append(centred + translation + images)
        boxes.append(box)
    return {
        "solute": [True] * n_solute + [False] * n_water,
        "time_ps": [1.0 * (k + 1) for k in range(n_frames)],
        "box_nm": boxes,
        "truth": truth,
        "raw": raw,
    }


def decode_frames(record: dict[str, Any]) -> np.ndarray:
    """按帧文件里的文字说明独立地解码一条记录，返回 (帧, 原子, 3) 的坐标 (nm)。
    Decode one record independently, by the encoding as the frame file describes it in words;
    returns coordinates (nm) of shape (frames, atoms, 3).

    "int16le-base64; coordinate = value / 32767 x box length"：这里故意不调用 demo1 里的任何
    函数，网页的解码器要做的就是这几行。
    "int16le-base64; coordinate = value / 32767 x box length": no function of demo1 is called
    here on purpose; these few lines are what the decoder of the page has to do.
    """
    raw = base64.b64decode(record["xyz"])
    values = np.frombuffer(raw, dtype="<i2").reshape(record["n_frames"], record["n_atoms"], 3)
    box = np.asarray(record["box_nm"], dtype=float)[:, None, :]
    return values / 32767.0 * box


def test_centre_and_wrap_recovers_the_known_answer_from_any_periodic_images() -> None:
    """一帧：raw 经过居中和折回，应当回到 truth（差只剩浮点舍入）；溶质没有被盒子的边界切开。
    One frame: centring and wrapping raw must give truth back (up to floating-point rounding);
    the solute is not cut by a face of the box.
    """
    data = known_answer_frames(n_frames=5)
    solute = np.array(data["solute"])
    for raw, truth, box in zip(data["raw"], data["truth"], data["box_nm"], strict=True):
        wrapped = demo1.centre_and_wrap(raw, box, solute)
        assert wrapped.min() >= 0.0 and np.all(wrapped <= box)
        assert wrapped[solute].mean(axis=0) == pytest.approx(0.5 * box, abs=1e-9)
        assert np.ptp(wrapped[solute], axis=0).max() < 0.6
        difference = wrapped - truth
        difference -= box * np.round(difference / box)
        assert np.abs(difference).max() < 1e-9


def test_centre_and_wrap_only_wraps_without_a_solute() -> None:
    """纯水盒子：没有溶质可居中，坐标只折回盒子里，不平移。
    A pure water box: there is no solute to centre, so the coordinates are wrapped into the box
    and not shifted.
    """
    box = np.array([2.0, 3.0, 4.0])
    xyz = np.array([[0.5, 0.5, 0.5], [2.5, -0.5, 9.0], [-3.5, 6.25, -0.25]])
    wrapped = demo1.centre_and_wrap(xyz, box, np.zeros(3, dtype=bool))
    expected = np.array([[0.5, 0.5, 0.5], [0.5, 2.5, 1.0], [0.5, 0.25, 3.75]])
    assert wrapped == pytest.approx(expected, abs=1e-12)


def test_encoded_frames_decode_to_the_known_answer() -> None:
    """往返：300 帧编码后只剩 120 帧；独立解码的坐标和已知答案的差不超过一个量化台阶，溶质的中心
    在盒子中心，所有坐标都在盒子里。输入用 float32，和运行时缓冲里存的一样。
    Round trip: 300 frames leave 120 after encoding; the independently decoded coordinates differ
    from the known answer by at most one quantisation step, the solute centre sits at the box
    centre, and every coordinate is inside the box. The input is float32, as the buffer holds it
    at run time.
    """
    data = known_answer_frames(n_frames=300)
    solute = np.array(data["solute"])
    record = demo1.encode_frames(
        data["time_ps"],
        data["box_nm"],
        [frame.astype(np.float32) for frame in data["raw"]],
        data["solute"],
    )
    assert set(record) == {"n_frames", "n_atoms", "time_ps", "box_nm", "encoding", "xyz"}
    assert record["encoding"] == (
        "int16le-base64; coordinate = value / 32767 x box length; solute centred in the box, "
        "positions wrapped into the box"
    )
    kept = demo1.frame_indices(300)
    assert record["n_frames"] == 120 and record["n_atoms"] == len(solute)
    assert record["time_ps"] == [data["time_ps"][k] for k in kept]
    assert record["time_ps"][0] == data["time_ps"][0]
    assert record["time_ps"][-1] == data["time_ps"][-1]
    # 字节数正好是 帧 x 原子 x 3 个 int16；值都不为负（坐标在 0 和盒子边长之间）。
    # The byte count is exactly frames x atoms x 3 int16 values; no value is negative (the
    # coordinates lie between 0 and the box edge).
    raw = base64.b64decode(record["xyz"])
    assert len(raw) == 120 * len(solute) * 3 * 2
    values = np.frombuffer(raw, dtype="<i2")
    assert values.min() >= 0 and values.max() <= 32767

    decoded = decode_frames(record)
    box = np.asarray(record["box_nm"], dtype=float)
    assert box == pytest.approx(np.array([data["box_nm"][k] for k in kept]), abs=0.0)
    step = box / 32767.0
    assert decoded.min() >= 0.0 and np.all(decoded <= box[:, None, :])
    truth = np.array([data["truth"][k] for k in kept])
    difference = decoded - truth
    difference -= box[:, None, :] * np.round(difference / box[:, None, :])
    assert np.all(np.abs(difference) <= step[:, None, :])
    centre = decoded[:, solute, :].mean(axis=1)
    assert np.all(np.abs(centre - 0.5 * box) <= step)


def test_encoded_frames_are_little_endian_int16() -> None:
    """一个原子、没有溶质：坐标取成 258、0、4660 个台阶，字节串必须是 02 01 | 00 00 | 34 12。
    One atom and no solute: with coordinates of 258, 0 and 4660 steps the bytes must read
    02 01 | 00 00 | 34 12.
    """
    box = [3.2, 3.2, 3.2]
    xyz = np.array([[3.2 * 258 / 32767, 0.0, 3.2 * 4660 / 32767]])
    record = demo1.encode_frames([0.004], [box], [xyz], [False])
    assert base64.b64decode(record["xyz"]) == bytes([0x02, 0x01, 0x00, 0x00, 0x34, 0x12])
    assert record["n_frames"] == 1 and record["n_atoms"] == 1
    assert record["box_nm"] == [box] and record["time_ps"] == [0.004]


def test_encode_frames_refuses_what_it_cannot_represent() -> None:
    """非有限的坐标、形状不对的帧、长度不一致的序列都被拒绝，而不是写出一份错的文件。
    Non-finite coordinates, a frame of the wrong shape and sequences of different lengths are
    refused instead of producing a wrong file.
    """
    box = [3.0, 3.0, 3.0]
    good = np.zeros((2, 3))
    with pytest.raises(ValueError):
        demo1.encode_frames([1.0], [box], [np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0]])], [0, 0])
    with pytest.raises(ValueError):
        demo1.encode_frames([1.0], [box], [np.zeros((3, 3))], [False, False])
    with pytest.raises(ValueError):
        demo1.encode_frames([1.0, 2.0], [box], [good], [False, False])


# ---- schema 2：把分子接完整、拼好、整体居中 / schema 2: whole molecules, put together, centred ----
# 合成"蛋白质"的盒子 (nm)。x 方向 7.2 nm：两条链合起来跨 6.5 nm，占了其中的九成，而两条链的
# 中心相距约 4.5 nm，超过半个盒子（3.6 nm）。
# The box (nm) of the synthetic "protein". 7.2 nm along x: the two chains together span 6.5 nm,
# nine tenths of it, while the centres of the two chains are about 4.5 nm apart, more than half
# the box (3.6 nm).
PROTEIN_BOX = np.array([7.2, 4.0, 3.6])


def cut_by_the_box(
    truth: np.ndarray,
    box: np.ndarray,
    molecules: Any,
    how: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """把"已知答案"整体平移一个任意的量，再按 how 让盒子的边界把它切开。
    Move the known answer as a whole by an arbitrary vector, then let the faces of the box cut
    it in the way `how` names.

    how / how:
        "unwrapped"       不折回：只有整体的平移 / not wrapped: the translation alone
        "by molecule"     每个分子整个地移到一个任意的周期镜像里
                          every molecule goes, as a whole, into an arbitrary periodic image
        "by atom"         每个原子各自折回盒子里（一条按原子折回的轨迹就是这样）
                          every atom is wrapped into the box on its own (what a trajectory
                          wrapped by atom looks like)
        "random images"   每个原子的每个坐标各加任意整数倍的盒子边长
                          an arbitrary integer multiple of the box edge is added to every
                          coordinate of every atom
    """
    raw = truth + rng.uniform(-3.0, 3.0, size=3) * box
    if how == "by molecule":
        for molecule in molecules:
            raw[molecule] += rng.integers(-2, 3, size=3) * box
    elif how == "by atom":
        raw = raw - box * np.floor(raw / box)
    elif how == "random images":
        raw = raw + rng.integers(-2, 3, size=raw.shape) * box
    return raw


def longest_bond_nm(xyz_nm: np.ndarray, bonds: list[list[int]]) -> float:
    """一组坐标里最长的那根键的长度 (nm)。 / The length (nm) of the longest bond of a frame."""
    pairs = np.asarray(bonds)
    return float(np.linalg.norm(xyz_nm[pairs[:, 0]] - xyz_nm[pairs[:, 1]], axis=1).max())


def test_molecule_plan_finds_the_molecules_and_sorts_their_atoms_by_bond_distance() -> None:
    """7 个原子：一个带尾巴的三元环 {1, 2, 3, 5}、一对 {0, 4}、一个没有键的原子 {6}。分子按大小
    排列；每一层里是离起点同样多根键的原子和它们的父原子。重复的键和环都不碍事。
    7 atoms: a three-membered ring with a tail {1, 2, 3, 5}, a pair {0, 4} and an atom without a
    bond {6}. The molecules are ordered by size; each level holds the atoms at one bond distance
    from the start together with their parents. Duplicate bonds and rings do no harm.
    """
    plan = demo1.molecule_plan(7, [[1, 2], [2, 3], [3, 1], [3, 5], [0, 4], [2, 1]])
    assert [molecule.tolist() for molecule in plan.molecules] == [[1, 2, 3, 5], [0, 4], [6]]
    levels = [(children.tolist(), parents.tolist()) for children, parents in plan.levels]
    assert levels == [([4, 2, 3], [0, 1, 1]), ([5], [3])]
    # 大小相同的分子按最小下标排列。 / Molecules of equal size follow their smallest index.
    tie = demo1.molecule_plan(4, [[2, 3], [0, 1]])
    assert [molecule.tolist() for molecule in tie.molecules] == [[0, 1], [2, 3]]
    empty = demo1.molecule_plan(0, [])
    assert empty.molecules == () and empty.levels == ()
    for bad in ([[0, 7]], [[-1, 2]]):
        with pytest.raises(ValueError):
            demo1.molecule_plan(7, bad)


@pytest.mark.parametrize("how", ["unwrapped", "by molecule", "by atom", "random images"])
def test_a_protein_cut_by_the_box_comes_out_whole_and_centred(how: str) -> None:
    """合成的"蛋白质"不管怎样被盒子的边界切开，出来都是已知答案的一个整体平移：没有一根键被
    拉长，两条链回到彼此身边，几何中心在盒子中心，所有原子都在盒子里。
    However the faces of the box cut the synthetic "protein", what comes out is the known answer
    moved as a whole: not one bond is stretched, the two chains are back at each other's side,
    the geometric centre sits at the box centre and every atom is inside the box.
    """
    truth = protein_truth()
    selection = demo1.frame_selection(protein_topology())
    bonds = selection["bonds_solute"]
    plan = demo1.molecule_plan(len(truth), bonds)
    assert [len(molecule) for molecule in plan.molecules] == [200, 150]
    box = PROTEIN_BOX
    # 这个例子的两个要点：复合物占了盒子长度的九成；两条链的中心相距超过半个盒子，所以在两个
    # 中心之间取最近镜像会把第二条链放到另一边去。
    # The two points of this case: the complex takes up nine tenths of the box length; and the
    # centres of the two chains are more than half a box edge apart, so a nearest image taken
    # between the two centres would put the second chain on the other side.
    assert np.ptp(truth[:, 0]) > 0.9 * box[0]
    between_centres = truth[plan.molecules[1]].mean(axis=0) - truth[plan.molecules[0]].mean(axis=0)
    assert abs(between_centres[0]) > 0.5 * box[0]

    rng = np.random.default_rng(20261126)
    for _ in range(5):
        raw = cut_by_the_box(truth, box, plan.molecules, how, rng)
        before = raw.copy()
        placed = demo1.centre_whole_molecules(raw, box, plan)
        assert np.array_equal(raw, before)  # 输入没有被改动 / the input is untouched
        # 整体平移：每个原子相对已知答案的位移都相同。
        # A translation of the whole: every atom is displaced from the known answer by the same
        # vector.
        assert np.ptp(placed - truth, axis=0).max() < 1e-9
        assert longest_bond_nm(placed, bonds) == pytest.approx(longest_bond_nm(truth, bonds))
        assert placed.mean(axis=0) == pytest.approx(0.5 * box, abs=1e-9)
        assert placed.min() >= 0.0 and np.all(placed <= box)
        # make_whole() 只把原子移动整数个盒子边长。
        # make_whole() moves atoms by whole box edges only.
        images = (demo1.make_whole(raw, box, plan) - raw) / box
        assert np.abs(images - np.round(images)).max() < 1e-9


def test_wrapping_a_protein_atom_by_atom_would_tear_it_apart() -> None:
    """为什么 schema 2 不能用 schema 1 的做法：对同一个合成"蛋白质"，centre_and_wrap() 把它切成
    两半，最长的"键"变得比半个盒子还长；centre_whole_molecules() 不会。
    Why schema 2 cannot use the treatment of schema 1: centre_and_wrap() cuts the same synthetic
    "protein" in two, and its longest "bond" becomes longer than half the box;
    centre_whole_molecules() does not.
    """
    truth = protein_truth()
    bonds = demo1.frame_selection(protein_topology())["bonds_solute"]
    plan = demo1.molecule_plan(len(truth), bonds)
    assert longest_bond_nm(truth, bonds) < 0.6
    torn = demo1.centre_and_wrap(truth, PROTEIN_BOX, np.ones(len(truth), dtype=bool))
    assert longest_bond_nm(torn, bonds) > 0.5 * PROTEIN_BOX[0]
    whole = demo1.centre_whole_molecules(truth, PROTEIN_BOX, plan)
    assert longest_bond_nm(whole, bonds) == pytest.approx(longest_bond_nm(truth, bonds))


def test_a_protruding_tail_moves_the_whole_protein_and_a_spanning_one_is_refused() -> None:
    """一条链、一个小一点的盒子：几何中心放到盒子中心之后，尾巴尖伸出盒子。整体再平移刚好够的
    那一点：尾巴尖落在盒子的面上，没有一个原子被单独折回，几何中心因此偏离盒子中心同样多。比
    盒子还长的链放不进去，被拒绝。
    One chain and a smaller box: with the geometric centre at the box centre the tip of the tail
    sticks out of the box. Everything is moved on by just as much as it takes: the tip ends on
    the face of the box, no atom is wrapped on its own, and the geometric centre is that far off
    the box centre. A chain longer than the box cannot be placed and is refused.
    """
    truth = protein_truth(chain_lengths=(40,))
    selection = demo1.frame_selection(protein_topology(chain_lengths=(40,)))
    plan = demo1.molecule_plan(len(truth), selection["bonds_solute"])
    assert [len(molecule) for molecule in plan.molecules] == [200]
    box = np.array([5.4, 4.0, 3.6])
    protrusion = (truth[:, 0].max() - truth[:, 0].mean()) - 0.5 * box[0]
    assert protrusion > 0.5  # 这个例子确实伸出去了 / the case does stick out

    rng = np.random.default_rng(7)
    raw = cut_by_the_box(truth, box, plan.molecules, "by atom", rng)
    placed = demo1.centre_whole_molecules(raw, box, plan)
    assert np.ptp(placed - truth, axis=0).max() < 1e-9
    assert placed[:, 0].max() == pytest.approx(box[0], abs=1e-9)
    assert placed.min() >= 0.0 and np.all(placed <= box + 1e-12)
    expected_centre = 0.5 * box - np.array([protrusion, 0.0, 0.0])
    assert placed.mean(axis=0) == pytest.approx(expected_centre, abs=1e-9)
    # 镜像过来，尾巴从另一头伸出去：这回落在 x = 0 的面上。
    # Mirrored, the tail sticks out at the other end and comes to rest on the face x = 0.
    mirrored = demo1.centre_whole_molecules(raw * np.array([-1.0, 1.0, 1.0]), box, plan)
    assert mirrored[:, 0].min() == pytest.approx(0.0, abs=1e-9)
    assert np.all(mirrored <= box) and mirrored.min() >= -1e-12

    too_small = np.array([4.9, 4.0, 3.6])
    assert np.ptp(truth[:, 0]) > too_small[0]
    with pytest.raises(ValueError, match="span"):
        demo1.centre_whole_molecules(truth, too_small, plan)


def test_encoded_heavy_atom_frames_decode_to_the_whole_centred_protein() -> None:
    """往返（schema 2）：70 帧编码后只剩 60 帧；每一帧的盒子都不一样，每个原子都被单独折回过；
    独立解码的坐标就是居中的已知答案，差不超过一个量化台阶。
    Round trip (schema 2): 70 frames leave 60 after encoding; every frame has a box of its own
    and every atom was wrapped on its own; the independently decoded coordinates are the centred
    known answer within one quantisation step.
    """
    truth = protein_truth()
    selection = demo1.frame_selection(protein_topology())
    bonds = selection["bonds_solute"]
    plan = demo1.molecule_plan(len(truth), bonds)
    rng = np.random.default_rng(20261126)
    boxes, raws = [], []
    for _ in range(70):
        box = PROTEIN_BOX * (1.0 + 0.01 * rng.uniform(-1.0, 1.0))
        boxes.append(box)
        raws.append(cut_by_the_box(truth, box, plan.molecules, "by atom", rng).astype(np.float32))
    times = [1.0 * (k + 1) for k in range(70)]
    record = demo1.encode_frames(
        times,
        boxes,
        raws,
        selection["atoms"]["solute"],
        limit=selection["limit"],
        bonds=bonds,
    )
    kept = demo1.frame_indices(70, 60)
    assert record["n_frames"] == 60 and record["n_atoms"] == len(truth) == 350
    assert record["time_ps"] == [times[k] for k in kept]
    assert record["encoding"] == demo1.FRAMES_ENCODING_HEAVY
    # 解码的规则和 schema 1 是同一条。 / The decoding rule is that of schema 1.
    rule = "int16le-base64; coordinate = value / 32767 x box length; "
    assert record["encoding"].startswith(rule) and demo1.FRAMES_ENCODING.startswith(rule)
    values = np.frombuffer(base64.b64decode(record["xyz"]), dtype="<i2")
    assert values.min() >= 0 and values.max() <= 32767

    decoded = decode_frames(record)
    for row, k in enumerate(kept):
        expected = truth - truth.mean(axis=0) + 0.5 * boxes[k]
        assert np.all(np.abs(decoded[row] - expected) <= boxes[k] / 32767.0)

    # 给了键，就不能再有不是溶质的原子；键的下标也必须在范围内。
    # With bonds there must be no atom that is not a solute atom, and the bond indices have to be
    # in range.
    mixed = [True] * (len(truth) - 1) + [False]
    with pytest.raises(ValueError):
        demo1.encode_frames(times[:1], boxes[:1], raws[:1], mixed, bonds=bonds)
    with pytest.raises(ValueError):
        demo1.encode_frames(times[:1], boxes[:1], raws[:1], [True] * 350, bonds=[[0, 350]])


# 随项目提供的 thrombin（data/ 的布局见数据契约）。它有三条链，其中一条存在盒子的另一个镜像里。
# The thrombin that ships with the project (the layout of data/ is part of the data contract). It
# has three chains, one of which is stored in another image of the box.
THROMBIN_PDB = PROJECT_DIR / "data" / "jacs_set" / "thrombin" / "solvated.pdb.gz"


def test_the_vendored_thrombin_comes_out_as_one_complex() -> None:
    """真实的数据：thrombin 的 38,106 个原子里留下 2,409 个重原子（schema 2）。按文件里的坐标，
    这些原子的跨度超过盒子；接完整、拼好之后是一个放得进盒子的复合物，小的那条链贴着大的那个
    分子。只读文件、不建 System，更不创建 Context。
    Real data: of the 38,106 atoms of thrombin 2,409 heavy atoms are kept (schema 2). By the
    coordinates of the file these atoms span more than the box; made whole and put together they
    are one complex that fits into the box, with the small chain touching the large molecule.
    The file is only read: no System is built, let alone a Context.
    """
    if not THROMBIN_PDB.is_file():
        pytest.skip("the vendored file %s is not there" % THROMBIN_PDB)
    with gzip.open(THROMBIN_PDB, "rt") as fh:
        pdb = app.PDBFile(io.StringIO(fh.read()))
    topology = pdb.topology
    assert topology.getNumAtoms() == 38106
    box = demo1.box_lengths_nm(topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))

    selection = demo1.frame_selection(topology)
    atoms = selection["atoms"]
    n_kept = len(selection["index"])
    assert selection["schema"] == 2 and n_kept == 2409
    assert all(len(column) == n_kept for column in atoms.values())
    assert sorted(set(atoms["chain"])) == ["A", "B", "C"]
    assert "H" not in atoms["element"] and "CA" in atoms["name"]
    assert not {"HOH", "NA", "CL"} & set(atoms["resname"])
    assert all(isinstance(number, int) for number in atoms["resid"])

    xyz = np.asarray(pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    xyz = xyz[np.asarray(selection["index"])]
    bonds = selection["bonds_solute"]
    plan = demo1.molecule_plan(n_kept, bonds)
    # 两个分子：链 A 和 B 之间有二硫键，是一个分子；链 C 是另一个。
    # Two molecules: chains A and B are joined by a disulfide bond into one; chain C is the other.
    assert [len(molecule) for molecule in plan.molecules] == [2321, 88]
    assert {atoms["chain"][k] for k in plan.molecules[1]} == {"C"}
    assert np.ptp(xyz, axis=0).max() > box.max()  # 文件里的坐标 / as stored in the file

    placed = demo1.centre_whole_molecules(xyz, box, plan)
    assert np.ptp(placed, axis=0).max() < box.min()
    assert placed.min() >= 0.0 and np.all(placed <= box)
    assert placed.mean(axis=0) == pytest.approx(0.5 * box, abs=1e-9)
    assert longest_bond_nm(placed, bonds) < 0.3
    # 每个原子只移动了整数个盒子边长（再加上整体的那一次平移）。
    # Every atom has moved by whole box edges only (on top of the one translation of the whole).
    images = (placed - xyz - (placed[0] - xyz[0])) / box
    assert np.abs(images - np.round(images)).max() < 1e-9
    large, small = placed[plan.molecules[0]], placed[plan.molecules[1]]
    distances = np.linalg.norm(small[:, None, :] - large[None, :, :], axis=2)
    assert distances.min() < 0.4


class FakeState:
    """只带 record_frame() 要用的两个方法的 State 替身。
    A stand-in for a State with the two methods record_frame() uses.
    """

    def __init__(self, xyz_nm: np.ndarray, box_vectors_nm: Any) -> None:
        self.xyz_nm = np.asarray(xyz_nm, dtype=float)
        self.box_vectors_nm = np.asarray(box_vectors_nm, dtype=float)

    def getPositions(self, asNumpy: bool = False) -> Any:  # noqa: N802, N803 (OpenMM's names)
        return unit.Quantity(self.xyz_nm, unit.nanometer)

    def getPeriodicBoxVectors(self, asNumpy: bool = False) -> Any:  # noqa: N802, N803
        return unit.Quantity(self.box_vectors_nm, unit.nanometer)


def fake_sim(state: Any) -> Any:
    """一个 context.getState() 返回 state（或者抛出 state，如果它是异常）的 Sim 替身。
    A stand-in for a Sim whose context.getState() returns `state` (or raises it, when it is an
    exception).
    """

    def get_state(**_: Any) -> Any:
        if isinstance(state, Exception):
            raise state
        return state

    return types.SimpleNamespace(context=types.SimpleNamespace(getState=get_state))


def test_record_frame_keeps_the_selected_atoms_only() -> None:
    """keep 为真时缓冲里多一帧，只含选中的原子；keep 为假时坐标照读，但什么都不存。
    With keep true the buffer gains one frame holding the selected atoms only; with keep false
    the positions are read all the same and nothing is stored.
    """
    xyz = np.arange(15, dtype=float).reshape(5, 3)
    state = FakeState(xyz, np.diag([3.0, 3.1, 3.2]))
    frames = demo1.FrameBuffer(atom_index=np.array([0, 3]))
    demo1.record_frame(fake_sim(state), frames, 0.4, keep=False)
    assert frames.xyz_nm == [] and frames.problem is None
    demo1.record_frame(fake_sim(state), frames, 0.8, keep=True)
    assert frames.time_ps == [0.8]
    assert frames.box_nm[0].tolist() == [3.0, 3.1, 3.2]
    assert frames.xyz_nm[0].dtype == np.float32
    assert frames.xyz_nm[0].tolist() == xyz[[0, 3]].tolist()


def test_record_frame_never_raises(capsys: pytest.CaptureFixture[str]) -> None:
    """取坐标失败、盒子是三斜的：都只记下原因、打印一条双语消息，之后不再取帧；不抛出异常。
    A failing read and a triclinic box: both only record the reason and print one bilingual
    message, after which no further frame is read; nothing is raised.
    """
    frames = demo1.FrameBuffer(atom_index=np.array([0]))
    demo1.record_frame(fake_sim(RuntimeError("device lost")), frames, 0.4, keep=True)
    assert frames.problem == "RuntimeError: device lost"
    printed = capsys.readouterr().out
    assert "[中]" in printed and "[EN]" in printed
    # 出过错之后不再读坐标：再给一个会抛出异常的替身也没有新的消息。
    # After a failure the positions are no longer read: another raising stand-in prints nothing.
    demo1.record_frame(fake_sim(RuntimeError("again")), frames, 0.8, keep=True)
    assert frames.problem == "RuntimeError: device lost"
    assert capsys.readouterr().out == ""

    triclinic = FakeState(np.zeros((1, 3)), [[3.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
    frames = demo1.FrameBuffer(atom_index=np.array([0]))
    demo1.record_frame(fake_sim(triclinic), frames, 0.4, keep=True)
    assert frames.problem is not None and frames.problem.startswith("ValueError")
    assert frames.xyz_nm == []


def test_frame_file_is_written_arm_by_arm_and_never_fails_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """帧文件：旧文件先删掉；每条路径写完都是一份完整的 JSON；写不出来时只打印一行、返回 False。
    The frame file: an old file is removed first; after each arm it is one complete JSON; when it
    cannot be written, one line is printed and False is returned.
    """
    path = tmp_path / demo1.FRAMES_FILE
    path.write_text("left by an earlier run", encoding="utf-8")
    prepared = demo1.start_frames_document(str(path), small_topology())
    assert prepared is not None and not path.exists()
    document, atom_index = prepared
    assert atom_index.tolist() == [0, 1, 2, 3, 6, 9, 13]
    assert document["schema"] == 1
    assert document["selection"] == "solute atoms and water oxygens"
    assert set(document) == {"schema", "selection", "atoms", "bonds_solute", "arms"}
    assert set(document["atoms"]) == {"element", "solute"}
    assert document["arms"] == {}

    rng = np.random.default_rng(1)
    for engine in ("off", "on"):
        frames = demo1.FrameBuffer(atom_index=atom_index)
        for k in range(3):
            frames.time_ps.append(0.4 * (k + 1))
            frames.box_nm.append(np.array([3.0, 3.0, 3.0]))
            frames.xyz_nm.append(rng.uniform(0.0, 3.0, size=(7, 3)).astype(np.float32))
        assert demo1.save_frames(str(path), document, engine, frames) is True
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert sorted(on_disk["arms"]) == sorted({"off", engine})
        assert on_disk["arms"][engine]["n_frames"] == 3
        assert on_disk["arms"][engine]["n_atoms"] == 7
        assert decode_frames(on_disk["arms"][engine]).shape == (3, 7, 3)
    assert on_disk["bonds_solute"] == [[0, 1], [0, 2]]

    # 取帧中途出过错的路径不写；编码出错（这里是 nan）时打印一行，文档里不留这条路径。
    # An arm whose recording failed is not written; an encoding error (nan here) prints one line
    # and leaves no record of the arm in the document.
    broken = demo1.FrameBuffer(atom_index=atom_index, problem="RuntimeError: device lost")
    assert demo1.save_frames(str(path), document, "on", broken) is False
    capsys.readouterr()
    bad = demo1.FrameBuffer(atom_index=atom_index)
    bad.time_ps.append(0.4)
    bad.box_nm.append(np.array([3.0, 3.0, 3.0]))
    bad.xyz_nm.append(np.full((7, 3), np.nan, dtype=np.float32))
    assert demo1.save_frames(str(path), document, "on", bad) is False
    assert "on" not in document["arms"]
    printed = capsys.readouterr().out
    assert "[中]" in printed and "[EN]" in printed
    # 拓扑读不了：准备阶段返回 None，同样不抛出异常。
    # A topology that cannot be read: the preparation returns None and does not raise either.
    assert demo1.start_frames_document(str(path), None) is None


def test_frame_file_of_a_protein_is_schema_2_and_keeps_the_protein_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """带蛋白质的体系的帧文件：schema 2，"atoms" 里六个等长的列表；65 帧只写 60 帧；每个原子都被
    单独折回过的帧，写进文件再解码，蛋白质是完整的、居中的。放不进盒子的蛋白质只让这条路径不进
    帧文件，不抛出异常。
    The frame file of a system with a protein: schema 2 with six lists of equal length under
    "atoms"; of 65 frames 60 are written; frames in which every atom was wrapped on its own come
    back, written and decoded, with the protein whole and centred. A protein that does not fit
    into the box keeps its arm out of the frame file and raises nothing.
    """
    path = tmp_path / demo1.FRAMES_FILE
    prepared = demo1.start_frames_document(str(path), protein_topology())
    assert prepared is not None
    document, atom_index = prepared
    assert document["schema"] == 2
    assert document["selection"] == "non-water, non-ion heavy atoms"
    assert set(document) == {"schema", "selection", "atoms", "bonds_solute", "arms"}
    assert set(document["atoms"]) == {"element", "solute", "name", "resname", "resid", "chain"}
    assert {len(column) for column in document["atoms"].values()} == {len(atom_index)} == {350}
    limit = demo1.frame_limit_of(document)
    assert limit == 60

    truth = protein_truth()
    plan = demo1.molecule_plan(len(truth), document["bonds_solute"])
    rng = np.random.default_rng(3)
    frames = demo1.FrameBuffer(atom_index=atom_index, limit=limit)
    for k in range(65):
        raw = cut_by_the_box(truth, PROTEIN_BOX, plan.molecules, "by atom", rng)
        frames.time_ps.append(1.0 * (k + 1))
        frames.box_nm.append(PROTEIN_BOX)
        frames.xyz_nm.append(raw.astype(np.float32))
    assert demo1.save_frames(str(path), document, "off", frames) is True
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["schema"] == 2 and on_disk["atoms"]["resid"][:6] == [5, 5, 5, 5, 5, 6]
    record = on_disk["arms"]["off"]
    assert record["n_frames"] == 60 and record["n_atoms"] == 350
    assert record["encoding"] == demo1.FRAMES_ENCODING_HEAVY
    decoded = decode_frames(record)
    expected = truth - truth.mean(axis=0) + 0.5 * PROTEIN_BOX
    assert np.all(np.abs(decoded - expected) <= PROTEIN_BOX / 32767.0)

    # 盒子比蛋白质短：编码被拒绝，打印一行，文档里不留这条路径；OFF 的记录不受影响。
    # A box shorter than the protein: the encoding is refused, one line is printed and no record
    # of the arm stays in the document; the record of OFF is not affected.
    capsys.readouterr()
    short = demo1.FrameBuffer(atom_index=atom_index, limit=limit)
    short.time_ps.append(1.0)
    short.box_nm.append(np.array([4.9, 4.0, 3.6]))
    short.xyz_nm.append(truth.astype(np.float32))
    assert demo1.save_frames(str(path), document, "on", short) is False
    assert sorted(document["arms"]) == ["off"]
    printed = capsys.readouterr().out
    assert "[中]" in printed and "[EN]" in printed and "ValueError" in printed


# ==============================================================================================
# 体系的选择 / the choice of the system
# ==============================================================================================
def test_default_system_is_tyk2_and_falls_back_when_it_cannot_be_built(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """没有给 --system：先试 tyk2；它建不出来时打印一行双语说明（原因在里面），改用原来的默认
    体系。点名要的体系建不出来时不退回，异常照常抛出。这里的 build_system 是替身，不读任何文件。
    Without --system tyk2 is tried first; when it cannot be built, one bilingual line says so
    (with the reason) and the former default takes its place. A system asked for by name that
    cannot be built is not replaced: the exception propagates. build_system is a stand-in here
    and reads no file.
    """
    calls: list[str] = []
    missing: set[str] = set()

    def build_system(spec: str) -> str:
        calls.append(spec)
        if spec in missing:
            raise FileNotFoundError("vendored data file is missing")
        return "built " + spec

    monkeypatch.setattr(demo1.cupo_targets, "build_system", build_system)
    monkeypatch.setattr(demo1, "auto_system_spec", lambda: "water:3.2")
    assert demo1.DEFAULT_SYSTEM == "tyk2" and demo1.FALLBACK_SYSTEM == "auto"

    # 数据在：默认体系就是 tyk2，什么都不打印。
    # With the data in place the default system is tyk2 and nothing is printed.
    assert demo1.build_requested_system(None) == ("tyk2", "built tyk2")
    assert capsys.readouterr().out == ""

    missing.add("tyk2")
    calls.clear()
    assert demo1.build_requested_system(None) == ("water:3.2", "built water:3.2")
    assert calls == ["tyk2", "water:3.2"]
    printed = capsys.readouterr().out
    assert printed.count("[中] ") == 1 and printed.count("[EN] ") == 1
    assert "FileNotFoundError: vendored data file is missing" in printed
    assert "the default system tyk2 cannot be built" in printed
    assert "falling back to the former default (--system auto)" in printed

    with pytest.raises(FileNotFoundError):
        demo1.build_requested_system("tyk2")
    assert capsys.readouterr().out == ""
    # 其他的规格原样交给 cupo_targets.build_system；"auto" 先换成具体的规格。
    # Any other spec goes to cupo_targets.build_system as it is; "auto" is first replaced by a
    # concrete spec.
    assert demo1.build_requested_system("mcl1") == ("mcl1", "built mcl1")
    assert demo1.build_requested_system("pdb:my file.pdb") == (
        "pdb:my file.pdb",
        "built pdb:my file.pdb",
    )
    assert demo1.build_requested_system("auto") == ("water:3.2", "built water:3.2")


def test_auto_system_is_one_of_the_two_small_systems() -> None:
    """ "auto" 是 benzene:3.2 或 water:3.2，取决于这台机器上有没有小分子的工具包。
    "auto" is benzene:3.2 or water:3.2, depending on whether this machine has the small-molecule
    toolkits.
    """
    assert demo1.auto_system_spec() in ("benzene:3.2", "water:3.2")


# ==============================================================================================
# 报告 / the report
# ==============================================================================================
def options_namespace(**overrides: Any) -> argparse.Namespace:
    """reproduce_options() 和 run_settings() 要读的命令行选项，取默认值，可以逐项覆盖。
    The command-line options reproduce_options() and run_settings() read, at their defaults, with
    overrides item by item.
    """
    values: dict[str, Any] = {
        "engine": "both",
        "ensemble": "npt",
        "ps": 200.0,
        "report_ps": 1.0,
        "equil_ps": 20.0,
        "seed": 2026,
        "precision": "mixed",
        "wait_quiet_s": 900.0,
        "max_total_wait_s": 1800.0,
        "device_index": None,
        "stock_deterministic": False,
        "trajectory": False,
        "quick": False,
        "out": "/somewhere/results",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_reproduce_options_spell_out_every_option_that_defines_the_run() -> None:
    """默认运行：决定运行的选项全部带着值写出，用到了才写的开关一个都没有；--out 只在用户指定过时
    出现。
    A default run: every option that defines the run is written with its value and none of the
    switches that are written only when used; --out appears only when the user chose one.
    """
    options = demo1.reproduce_options(
        options_namespace(), "benzene:3.2", simulate=False, out_given=False
    )
    assert options == [
        "--system",
        "benzene:3.2",
        "--engine",
        "both",
        "--ensemble",
        "npt",
        "--ps",
        "200.0",
        "--report-ps",
        "1.0",
        "--equil-ps",
        "20.0",
        "--seed",
        "2026",
        "--precision",
        "mixed",
        "--wait-quiet-s",
        "900.0",
        "--max-total-wait-s",
        "1800.0",
    ]
    used = demo1.reproduce_options(
        options_namespace(
            device_index="1", stock_deterministic=True, trajectory=True, quick=True, out="/my out"
        ),
        "water:4.0",
        simulate=True,
        out_given=True,
    )
    assert used[:2] == ["--system", "water:4.0"]
    assert used[len(options) :] == [
        "--device-index",
        "1",
        "--stock-deterministic",
        "--trajectory",
        "--quick",
        "--simulate",
        "--out",
        "/my out",
    ]
    # 拼成一条命令之后，带空格的路径有引号，粘回 shell 不会被拆开。
    # Joined into one command, the path with a blank is quoted and survives a paste into a shell.
    command = cc.reproduce_command("demo1_simple_md.py", used)
    assert command.startswith("bash in_env.sh python demo1_simple_md.py --system water:4.0 ")
    assert command.endswith("--out '/my out'")


def test_run_settings_record_the_lengths_actually_simulated() -> None:
    """settings 里的长度由整数步数换算回来；决定运行的选项和 reproduce 都在里面。
    The lengths in the settings are converted back from the integer step counts; the options that
    define the run and reproduce are all there.
    """
    settings = demo1.run_settings(
        options_namespace(seed=7), "benzene:3.2", 50000, 250, 10000, "the command"
    )
    assert settings["ps"] == pytest.approx(200.0, rel=1e-12)
    assert settings["report_ps"] == pytest.approx(1.0, rel=1e-12)
    assert settings["equil_ps"] == pytest.approx(20.0, rel=1e-12)
    assert settings["timestep_fs"] == cc.TIMESTEP_FS
    assert settings["warmup_steps"] == cc.WARMUP_STEPS
    assert settings["system_spec"] == "benzene:3.2" and settings["seed"] == 7
    assert settings["wait_quiet_s"] == 900.0 and settings["max_total_wait_s"] == 1800.0
    assert settings["sem_blocks"] == 5 and settings["frame_limit"] == 120
    assert settings["reproduce"] == "the command"
    # 带蛋白质的体系：帧数的上限是调用者按帧文件的 schema 给的那个数。
    # A system with a protein: the frame limit is the number the caller derives from the schema
    # of the frame file.
    protein = demo1.run_settings(options_namespace(), "tyk2", 50000, 250, 10000, "the command", 60)
    assert protein["frame_limit"] == 60 and protein["system_spec"] == "tyk2"


def quiet_check(quiet: bool | None, budget_left_s: float) -> dict[str, Any]:
    """一条路径的结果里只带 gpu_quiet_check["before"] 的那一部分。
    The part of an arm's result that carries gpu_quiet_check["before"] and nothing else.
    """
    before = {"quiet": quiet, "waited_s": 0.0, "foreign": None, "budget_left_s": budget_left_s}
    return {"gpu_quiet_check": {"before": before, "after": {"quiet": True, "foreign": None}}}


def test_wait_budget_exhausted_needs_a_loaded_gpu_and_an_empty_budget() -> None:
    """只有"开跑时 GPU 不安静"和"预算已经用完"同时成立才算；其余的组合都不算。
    Only "the GPU was not quiet when the arm started" together with "the budget was used up"
    counts; no other combination does.
    """
    assert demo1.wait_budget_exhausted({}) is False
    assert demo1.wait_budget_exhausted({"off": quiet_check(True, 0.0)}) is False
    assert demo1.wait_budget_exhausted({"off": quiet_check(False, 900.0)}) is False
    assert demo1.wait_budget_exhausted({"off": quiet_check(None, 0.0)}) is False
    assert demo1.wait_budget_exhausted({"off": quiet_check(False, 0.0)}) is True
    both = {"off": quiet_check(True, 1800.0), "on": quiet_check(False, 0.0)}
    assert demo1.wait_budget_exhausted(both) is True


def test_build_report_adds_its_conditional_keys_only_when_they_apply() -> None:
    """ "comparison" 要两条路径都在；"errors" 要有错误；"quiet_wait_budget_exhausted" 要真的发生过。
    "comparison" needs both arms; "errors" needs an error; "quiet_wait_budget_exhausted" needs to
    have happened.
    """
    built = types.SimpleNamespace(description="a test system", n_atoms=3)
    start = types.SimpleNamespace(info={"ensemble": "npt"})
    off = arm_result((300.0, 0.3), (0.990, 0.003), (-42000.0, 30.0), 1000.0)
    on = arm_result((300.6, 0.4), (0.985, 0.004), (-42050.0, 40.0), 4000.0)

    alone = demo1.build_report({}, built, "npt", start, {}, {"off": off}, {})
    assert set(alone) == {
        "environment",
        "system",
        "n_atoms",
        "ensemble",
        "start",
        "settings",
        "results",
    }
    refused = demo1.build_report({}, built, "npt", start, {}, {"off": off}, {"on": "CupoRefusal"})
    assert refused["errors"] == {"on": "CupoRefusal"} and "comparison" not in refused

    on.update(quiet_check(False, 0.0))
    both = demo1.build_report({}, built, "npt", start, {}, {"off": off, "on": on}, {})
    assert both["comparison"]["temperature_diff_sigma"] == pytest.approx(1.2, rel=1e-9)
    assert both["quiet_wait_budget_exhausted"] is True
    assert "errors" not in both and "comparison_error" not in both

    # 对比算不出来（这里是 ON 的结果缺了一个键）：两条路径的结果照样进报告，原因单独记下。
    # A comparison that cannot be computed (here a key is missing from the ON result): the
    # results of both arms still reach the report, and the reason is recorded on its own.
    del on["ns_per_day_p50"]
    broken = demo1.build_report({}, built, "npt", start, {}, {"off": off, "on": on}, {})
    assert "comparison" not in broken
    assert broken["comparison_error"] == "KeyError: 'ns_per_day_p50'"
    assert broken["results"] == {"off": off, "on": on}


def test_print_summary_labels_the_speed_ratio_as_one_run_per_arm(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """终端上的速度比带着"每条路径只跑一次，请看 demo2"；没有定义的倍数印成 n/a。
    The speed ratio on the terminal carries "one run per arm, see demo2"; an undefined ratio is
    printed as n/a.
    """
    results = {}
    for engine, speed in (("off", 1000.0), ("on", 4000.0)):
        arm = arm_result((300.0, 0.3), (0.990, 0.0), (-42000.0, 30.0), speed)
        arm.update(ns_per_day_p05=0.9 * speed, ns_per_day_p95=1.1 * speed, gpu={})
        results[engine] = arm
    comparison = demo1.compare_arms(results["off"], results["on"])
    demo1.print_summary(results, 1.0, False, comparison)
    printed = capsys.readouterr().out
    assert "4.00x" in printed
    assert "One run per arm, see demo2" in printed
    assert "每条路径只跑了一次" in printed
    assert "density +0.0000 g/mL (n/a)" in printed
    assert "1000.0 (900.0 .. 1100.0)" in printed
    assert demo1.sigma_text(None) == "n/a" and demo1.sigma_text(-1.26) == "-1.3"


# ==============================================================================================
# 运行流程：OpenMM 的 CPU 平台上的一个小水盒子
# Control flow: a small water box on OpenMM's CPU platform
# ==============================================================================================
# 这些测试里的预热步数。真实运行用 cc.WARMUP_STEPS（越过 GPU 的启动瞬态）；这里检验的是流程和
# 记账，不是速度，在 CPU 平台上走完整的预热只是白白多花几秒。
# The number of warm-up steps in these tests. A real run uses cc.WARMUP_STEPS (to get past the
# start-up transients of the GPU); what is checked here is control flow and bookkeeping, not
# speed, and the full warm-up on the CPU platform would only cost seconds.
SHORT_WARMUP_STEPS = 20


@pytest.fixture(scope="module")
def water_start() -> dict[str, Any]:
    """一个 2.2 nm 的 TIP3P 水盒子和它在 CPU 平台上的共同起点；整个文件只建一次。
    A 2.2 nm TIP3P water box and its common start on the CPU platform; built once for the whole
    file.

    明确指定 "CPU" 平台：这个测试绝不能创建 CUDA Context（会和正在进行的测量抢显卡）。
    The platform is "CPU" by name: this test must never create a CUDA Context (it would compete
    with a running measurement for the GPU).
    """
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    if "CPU" not in names:
        pytest.skip("this OpenMM has no CPU platform")
    plat = cc.Plat(mm.Platform.getPlatformByName("CPU"), {}, "CPU", "cpu-default")
    built = cc.build_water_box(2.2)
    start = cc.prepare_start(
        built,
        built.positions,
        plat,
        ensemble="npt",
        equil_steps=50,
        seed=7,
        minimize_iterations=100,
        log=None,
    )
    return {"plat": plat, "built": built, "start": start}


def test_run_production_times_every_interval_and_collects_frames(
    monkeypatch: pytest.MonkeyPatch, water_start: dict[str, Any], tmp_path: Path
) -> None:
    """130 个间隔、每个间隔 1 步：每个间隔一行 CSV、一个耗时；帧缓冲里正好 120 帧，首尾都在。
    130 intervals of 1 step each: one CSV row and one time per interval; the frame buffer holds
    exactly 120 frames, the first and the last among them.
    """
    monkeypatch.setattr(cc, "WARMUP_STEPS", SHORT_WARMUP_STEPS)
    built, start, plat = water_start["built"], water_start["start"], water_start["plat"]
    steps = demo1.FRAME_LIMIT + 10
    selection = demo1.frame_atoms(built.topology)
    n_water = built.n_atoms // 3
    assert selection["solute"] == [False] * n_water
    frames = demo1.FrameBuffer(atom_index=np.asarray(selection["index"]))
    csv_path = tmp_path / "demo1_off.csv"
    sim = demo1.create_simulation(start, "off", None, plat, "npt", seed=7)
    try:
        summary = demo1.run_production(sim, built.topology, steps, 1, str(csv_path), None, frames)
    finally:
        sim.close()

    assert summary["steps"] == steps
    assert summary["n_intervals"] == steps
    assert len(summary["interval_ms_per_step"]) == steps
    assert all(ms > 0.0 for ms in summary["interval_ms_per_step"])
    assert summary["wall_seconds"] == pytest.approx(
        sum(summary["interval_ms_per_step"]) / 1000.0, rel=1e-9
    )
    assert summary["ns_per_day_p05"] <= summary["ns_per_day_p50"] <= summary["ns_per_day_p95"]
    assert summary["first_use_seconds"] > 0.0 and summary["warmup_seconds"] > 0.0
    # 计时区间从第一个间隔之前到最后一个间隔之后，所以不短于各间隔耗时之和（两种时钟之间留 50 ms
    # 的余量）。
    # The timed window runs from before the first interval to after the last, so it is not
    # shorter than the interval times summed (with 50 ms of slack between the two clocks).
    window_start, window_end = summary["timed_window_unix"]
    assert window_end - window_start >= summary["wall_seconds"] - 0.05
    assert summary["samples"] == steps - steps // 2
    for key in ("temperature_k", "density_g_ml", "potential_kj_mol"):
        assert summary[key]["n_blocks"] == 5
        assert summary[key]["block_samples"] == summary["samples"] // 5
        assert math.isfinite(summary[key]["mean"]) and math.isfinite(summary[key]["sem_block"])
    assert 0.9 < summary["density_g_ml"]["mean"] < 1.1

    with open(csv_path, newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == demo1.CSV_COLUMNS
    assert len(rows) == steps + 1
    times = [float(row[0]) for row in rows[1:]]
    assert times[0] == pytest.approx(0.004) and times[-1] == pytest.approx(steps * 0.004)

    assert frames.problem is None
    assert len(frames.xyz_nm) == demo1.FRAME_LIMIT
    assert frames.time_ps == pytest.approx([times[k] for k in demo1.frame_indices(steps)])
    assert all(frame.shape == (n_water, 3) for frame in frames.xyz_nm)
    record = demo1.encode_frames(frames.time_ps, frames.box_nm, frames.xyz_nm, selection["solute"])
    decoded = decode_frames(record)
    box = np.asarray(record["box_nm"], dtype=float)[:, None, :]
    assert decoded.shape == (demo1.FRAME_LIMIT, n_water, 3)
    assert decoded.min() >= 0.0 and np.all(decoded <= box)


def test_run_production_stops_a_diverged_trajectory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """第三次记录的温度是 nan：run_production() 立刻抛出 FloatingPointError，消息里有时间；之前
    写出的两行 CSV 留在磁盘上。模拟和观测量在这里都是替身。
    The temperature of the third record is nan: run_production() raises FloatingPointError at
    once, with the time in its message; the two CSV rows written before stay on disk. The
    simulation and the observables are stand-ins here.
    """
    records = {"count": 0}

    def observables(sim: Any) -> dict[str, float]:
        records["count"] += 1
        temperature = float("nan") if records["count"] >= 3 else 300.0
        return {
            "temperature_k": temperature,
            "potential_kj_mol": -42000.0,
            "volume_nm3": 27.0,
            "density_g_ml": 1.0,
        }

    monkeypatch.setattr(cc, "observables", observables)
    sim = types.SimpleNamespace(
        integrator=types.SimpleNamespace(step=lambda n: None),
        context=types.SimpleNamespace(getState=lambda **_: None),
    )
    csv_path = tmp_path / "demo1_on.csv"
    with pytest.raises(FloatingPointError, match=r"0\.024 ps .*temperature_k=nan"):
        demo1.run_production(sim, None, 100, 2, str(csv_path))
    assert records["count"] == 3
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 3


def test_run_production_keeps_as_many_frames_as_the_buffer_allows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """200 个记录间隔（默认设置的个数）、缓冲的上限是 schema 2 的 60：正好留下 60 帧，首尾都在。
    模拟和观测量在这里都是替身。
    200 report intervals (the number of the defaults) and a buffer limited to the 60 of schema 2:
    exactly 60 frames are kept, the first and the last among them. The simulation and the
    observables are stand-ins here.
    """
    steady = {
        "temperature_k": 300.0,
        "potential_kj_mol": -42000.0,
        "volume_nm3": 27.0,
        "density_g_ml": 1.0,
    }
    monkeypatch.setattr(cc, "observables", lambda sim: dict(steady))
    state = FakeState(np.arange(12, dtype=float).reshape(4, 3), np.diag([3.0, 3.0, 3.0]))
    sim = types.SimpleNamespace(
        integrator=types.SimpleNamespace(step=lambda n: None),
        context=types.SimpleNamespace(getState=lambda **_: state),
    )
    frames = demo1.FrameBuffer(atom_index=np.array([1, 3]), limit=demo1.FRAME_LIMIT_HEAVY)
    summary = demo1.run_production(sim, None, 200, 1, str(tmp_path / "demo1_off.csv"), None, frames)
    assert summary["steps"] == 200 and len(summary["interval_ms_per_step"]) == 200
    assert frames.problem is None and len(frames.xyz_nm) == 60
    kept = demo1.frame_indices(200, 60)
    assert frames.time_ps == pytest.approx([0.004 * (k + 1) for k in kept])
    assert frames.time_ps[0] == pytest.approx(0.004) and frames.time_ps[-1] == pytest.approx(0.8)
    assert frames.xyz_nm[0].tolist() == [[3.0, 4.0, 5.0], [9.0, 10.0, 11.0]]


class RecordingSampler:
    """cc.GpuSampler 的替身：不调用 nvidia-smi，只记下 summary() 拿到的计时区间。
    A stand-in for cc.GpuSampler: it does not call nvidia-smi and only records the window that
    summary() is given.
    """

    # 两个列表属于类，不属于某个实例：run_arm() 自己创建采样器，测试只能通过类拿到记录。
    # install_stand_ins() 每次都换上新的列表。
    # Both lists belong to the class, not to an instance: run_arm() creates the sampler itself,
    # so the class is the only way for a test to reach what was recorded. install_stand_ins()
    # puts fresh lists in place every time.
    events: ClassVar[list[str]] = []
    windows: ClassVar[list[Any]] = []

    def __init__(self, index: int = 0) -> None:
        self.index = index

    def __enter__(self) -> RecordingSampler:
        self.events.append("sampler starts")
        return self

    def __exit__(self, *exc: object) -> None:
        self.events.append("sampler stops")

    def summary(self, window: tuple[float, float] | None = None) -> dict[str, Any]:
        self.windows.append(window)
        return {"samples": 0}


def install_stand_ins(
    monkeypatch: pytest.MonkeyPatch, before_quiet: bool | None, after_quiet: bool | None
) -> list[str]:
    """把 cupo_common 的安静检查、主机快照和 GPU 采样换成替身；返回记录事件先后顺序的列表。
    Replace the quiet check, the host snapshot and the GPU sampling of cupo_common by stand-ins;
    returns the list that records the order of the events.

    替身不调用 nvidia-smi，两次检查的结论由参数给定。cc.disturbed_verdict 没有被替换：这里要看的
    正是 demo1 把两次检查交给它之后得到什么。
    The stand-ins never call nvidia-smi, and the outcome of the two checks is given by the
    arguments. cc.disturbed_verdict is not replaced: what demo1 gets after handing it the two
    checks is the very thing under test.
    """
    events: list[str] = []
    RecordingSampler.events, RecordingSampler.windows = events, []

    def wait_for_quiet_gpu(index: int = 0, max_wait_s: float = 0.0, **_: Any) -> dict[str, Any]:
        events.append("check before (wait up to %g s)" % max_wait_s)
        return {"quiet": before_quiet, "waited_s": 0.0, "foreign": None, "budget_left_s": 1800.0}

    def gpu_quiet_state(index: int = 0) -> dict[str, Any]:
        events.append("check after")
        return {"quiet": after_quiet, "foreign": None}

    def host_snapshot() -> dict[str, Any]:
        events.append("host snapshot")
        return {"loadavg_1m": 0.5, "cpu_canary_ms": 30.0, "cpu_canary_ratio": 1.0}

    monkeypatch.setattr(cc, "wait_for_quiet_gpu", wait_for_quiet_gpu)
    monkeypatch.setattr(cc, "gpu_quiet_state", gpu_quiet_state)
    monkeypatch.setattr(cc, "host_snapshot", host_snapshot)
    monkeypatch.setattr(cc, "GpuSampler", RecordingSampler)
    return events


def arm_options() -> argparse.Namespace:
    """run_arm() 要读的命令行选项。 / The command-line options run_arm() reads."""
    return argparse.Namespace(
        ensemble="nvt", seed=7, stock_deterministic=False, trajectory=False, wait_quiet_s=900.0
    )


def test_run_arm_checks_the_gpu_before_and_after_the_context(
    monkeypatch: pytest.MonkeyPatch, water_start: dict[str, Any], tmp_path: Path
) -> None:
    """一次真的 OFF 运行（CPU 平台）。顺序：开跑前的检查 -> 主机快照 -> 建 Context -> 采样 ->
    释放 Context -> 跑完后的检查。跑完后的检查看到别的任务，这条路径就是 disturbed。
    One real OFF run (CPU platform). The order: check before -> host snapshot -> Context created
    -> sampling -> Context released -> check after. With the check after the run seeing another
    job, the arm is disturbed.
    """
    monkeypatch.setattr(cc, "WARMUP_STEPS", SHORT_WARMUP_STEPS)
    events = install_stand_ins(monkeypatch, before_quiet=True, after_quiet=False)
    real_create = demo1.create_simulation

    def create_simulation(*args: Any, **kwargs: Any) -> Any:
        sim = real_create(*args, **kwargs)
        real_close = sim.close

        def close() -> None:
            events.append("context released")
            real_close()

        sim.close = close
        events.append("context created")
        return sim

    monkeypatch.setattr(demo1, "create_simulation", create_simulation)
    (tmp_path / "demo1_off.csv").write_text("left by an earlier run", encoding="utf-8")
    summary = demo1.run_arm(
        "off",
        water_start["start"],
        None,
        water_start["plat"],
        water_start["built"].topology,
        arm_options(),
        steps=10,
        report_steps=2,
        out_dir=str(tmp_path),
        save_final_pdb=True,
    )
    assert events == [
        "check before (wait up to 900 s)",
        "host snapshot",
        "context created",
        "sampler starts",
        "sampler stops",
        "context released",
        "check after",
    ]
    assert summary["disturbed"] is True
    assert summary["quiet_check_unavailable"] is False
    assert summary["gpu_quiet_check"]["before"]["quiet"] is True
    assert summary["gpu_quiet_check"]["after"] == {"quiet": False, "foreign": None}
    # GPU 采样拿到的是成品模拟的区间，不是 None。
    # The GPU sampling is given the production section, not None.
    assert RecordingSampler.windows == [tuple(summary["timed_window_unix"])]
    assert summary["gpu"] == {"samples": 0}
    assert summary["host"]["cpu_canary_ratio"] == 1.0
    assert summary["context_seconds"] > 0.0
    assert summary["n_intervals"] == 5 and summary["csv"] == "demo1_off.csv"
    # 上一次运行留下的 CSV 被这次的取代；最后一帧存成了 PDB。
    # The CSV an earlier run left is replaced by this run's; the last frame is saved as a PDB.
    assert (tmp_path / "demo1_off.csv").read_text(encoding="utf-8").startswith("time_ps,")
    assert (tmp_path / "demo1_final_off.pdb").stat().st_size > 0


@pytest.mark.parametrize(
    ("before_quiet", "after_quiet", "disturbed", "unavailable"),
    [
        (True, True, False, False),
        (False, True, True, False),
        (None, True, None, True),
        (True, None, None, True),
        (None, False, True, True),
    ],
)
def test_run_arm_combines_the_two_quiet_checks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    before_quiet: bool | None,
    after_quiet: bool | None,
    disturbed: bool | None,
    unavailable: bool,
) -> None:
    """两次检查的每一种组合：看到别的任务压过"查不了"；只要有一次查不了，quiet_check_unavailable
    就是真。这里连模拟也用替身，所以只检验 run_arm() 自己的逻辑。
    Every combination of the two checks: a job that was seen outranks "could not check", and
    quiet_check_unavailable is true whenever one of the checks could not be made. The simulation
    is a stand-in here as well, so only the logic of run_arm() itself is exercised.
    """
    events = install_stand_ins(monkeypatch, before_quiet, after_quiet)
    monkeypatch.setattr(
        demo1, "create_simulation", lambda *_, **__: types.SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        demo1, "run_production", lambda *_, **__: {"timed_window_unix": [10.0, 20.0]}
    )
    # 模拟器（带 IS_SIMULATOR 标记的模块）只检查一次、不等待。
    # The simulator (a module that carries IS_SIMULATOR) is checked once without waiting.
    simulator = types.SimpleNamespace(IS_SIMULATOR=True)
    summary = demo1.run_arm(
        "off", None, simulator, None, None, arm_options(), 10, 2, str(tmp_path), False
    )
    assert events[0] == "check before (wait up to 0 s)" and events[-1] == "check after"
    assert summary["disturbed"] is disturbed
    assert summary["quiet_check_unavailable"] is unavailable
    assert RecordingSampler.windows == [(10.0, 20.0)]


def run_main(monkeypatch: pytest.MonkeyPatch, out_dir: Path, *options: str) -> int:
    """在本进程里把 demo1.main() 从头到尾跑一遍：模拟器、CPU 平台、极短的轨迹；返回它的退出码。
    Run demo1.main() from start to finish in this process: the simulator, the CPU platform and a
    very short trajectory; returns its exit status.

    怎样保证不碰 GPU：OPENMM_PLATFORM=CPU 让 cc.pick_platform 只尝试 CPU 平台；--simulate 加载的是
    cupo_sim 而不是插件；cc.nvidia_smi 换成"查不到"，所以也不会启动 nvidia-smi。后者还让真的安静
    检查走"无法判断"那条路：cc.wait_for_quiet_gpu、cc.gpu_quiet_state、cc.disturbed_verdict 和
    cc.GpuSampler 在这里都是真的。出图用替身：画图不是这个测试要检验的。为了省时间，预热和能量
    最小化都缩短了。
    What keeps the GPU out of it: OPENMM_PLATFORM=CPU makes cc.pick_platform try the CPU platform
    only; --simulate loads cupo_sim, not the plugin; cc.nvidia_smi is replaced by "cannot tell",
    so nvidia-smi is never started either. The latter also sends the real quiet check down its
    "undecidable" branch: cc.wait_for_quiet_gpu, cc.gpu_quiet_state, cc.disturbed_verdict and
    cc.GpuSampler are the real ones here. The figure is a stand-in: drawing is not what this test
    is about. To save time, the warm-up and the energy minimisation are shortened.
    """
    monkeypatch.setenv("OPENMM_PLATFORM", "CPU")
    monkeypatch.setattr(cc, "nvidia_smi", lambda fields: None)
    monkeypatch.setattr(cc.GpuSampler, "_fields_cache", {}, raising=False)
    # main() 会改动 cupo_common 里整个进程共用的状态（等待预算、每个进程只说一次的提示、CPU 探针的
    # 最小值）。让它改的是副本，测试结束后原样还回去，排在后面的测试看到的还是原来的状态。
    # main() changes state of cupo_common that the whole process shares (the wait budget, the
    # once-per-process notices, the fastest CPU canary). It is given copies to change, and the
    # originals come back when the test ends, so later tests see the state as it was.
    for name, value in list(vars(cc).items()):
        if name.startswith("_") and not name.startswith("__") and isinstance(value, dict):
            monkeypatch.setattr(cc, name, copy.deepcopy(value))
    monkeypatch.setattr(cc, "WARMUP_STEPS", SHORT_WARMUP_STEPS)
    monkeypatch.setattr(
        cc, "prepare_start", functools.partial(cc.prepare_start, minimize_iterations=50)
    )
    figure = types.SimpleNamespace(plot_validation=lambda json_path, results_dir, png: png)
    monkeypatch.setitem(sys.modules, "plot_on_off", figure)
    argv = ["demo1_simple_md.py", "--simulate", "--ensemble", "nvt", "--out", str(out_dir)]
    argv += ["--ps", "0.08", "--report-ps", "0.008", "--equil-ps", "0.1", *options]
    monkeypatch.setattr(sys, "argv", argv)
    return demo1.main()


def test_main_runs_both_arms_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """没有给 --system，默认体系又建不出来：打印一行说明，退回小体系（这里是 2.8 nm 的水盒子），
    两条路径都跑完，退出码 0。JSON 里有每个间隔的耗时、块平均标准误、comparison 和 reproduce
    （写的是实际用的体系）；帧文件里两条路径都在；安静检查做不了，所以 disturbed 是 null。
    --system is not given and the default system cannot be built: one line says so, the small
    system takes its place (a 2.8 nm water box here), both arms finish and the exit status is 0.
    The JSON holds the time of every interval, the block standard errors, the comparison and
    reproduce (which names the system really used); the frame file holds both arms; the quiet
    check cannot be made, so disturbed is null.
    """
    real_build = demo1.cupo_targets.build_system

    def build_system(spec: str) -> Any:
        # 模拟"data/ 不在"：默认体系读不到文件，其余的规格照常建。
        # Stands for "data/ is not there": the default system finds no file, every other spec is
        # built as usual.
        if spec == demo1.DEFAULT_SYSTEM:
            raise FileNotFoundError("vendored data file is missing")
        return real_build(spec)

    monkeypatch.setattr(demo1.cupo_targets, "build_system", build_system)
    monkeypatch.setattr(demo1, "auto_system_spec", lambda: "water:2.8")
    status = run_main(monkeypatch, tmp_path)
    printed = capsys.readouterr().out
    assert status == demo1.EXIT_COMPLETE == 0
    assert "the default system tyk2 cannot be built (FileNotFoundError: " in printed

    data = json.loads((tmp_path / "demo1_simple_md.json").read_text(encoding="utf-8"))
    assert data["environment"]["simulated"] is True and data["environment"]["platform"] == "CPU"
    # 建体系的模块也在代码指纹里：16 个十六进制数字，和 cupo_common 自己算的那几个一样。
    # The module that builds the systems is among the code fingerprints: 16 hex digits, like the
    # ones cupo_common computes itself.
    code = data["environment"]["code"]
    assert len(code["cupo_targets.py"]) == 16 and int(code["cupo_targets.py"], 16) >= 0
    assert "cupo_common.py" in code
    assert sorted(data["results"]) == ["off", "on"]
    assert "errors" not in data and "quiet_wait_budget_exhausted" not in data
    for engine, arm in data["results"].items():
        assert arm["steps"] == 20 and arm["n_intervals"] == 10
        assert len(arm["interval_ms_per_step"]) == 10
        assert arm["ns_per_day_p05"] <= arm["ns_per_day_p50"] <= arm["ns_per_day_p95"]
        assert arm["timed_window_unix"][0] <= arm["timed_window_unix"][1]
        assert arm["context_seconds"] > 0.0 and arm["first_use_seconds"] > 0.0
        assert arm["samples"] == 5
        assert arm["temperature_k"]["n_blocks"] == 5
        assert arm["temperature_k"]["sem_block"] > 0.0
        # nvidia-smi 查不到：采样是空的，两次检查都做不了。
        # nvidia-smi cannot tell: the sampling is empty and neither check could be made.
        assert arm["gpu"] == {}
        assert arm["disturbed"] is None and arm["quiet_check_unavailable"] is True
        assert arm["gpu_quiet_check"]["before"]["quiet"] is None
        assert arm["gpu_quiet_check"]["after"]["quiet"] is None
        assert set(arm["host"]) == {"loadavg_1m", "cpu_canary_ms", "cpu_canary_ratio"}
        assert arm["csv"] == "demo1_%s.csv" % engine and (tmp_path / arm["csv"]).exists()

    comparison = data["comparison"]
    off, on = data["results"]["off"], data["results"]["on"]
    assert comparison["temperature_diff_k"] == pytest.approx(
        on["temperature_k"]["mean"] - off["temperature_k"]["mean"], abs=1e-9
    )
    assert comparison["speed_ratio"] == pytest.approx(
        on["ns_per_day_p50"] / off["ns_per_day_p50"], rel=1e-9
    )
    assert comparison["speed_ratio_note"] == "one run per arm; demo2 is the benchmark"
    # NVT：体积不变，密度的倍数没有定义，写进 JSON 是 null。
    # NVT: the volume is fixed, the ratio of the density is undefined and null in the JSON.
    assert comparison["density_diff_g_ml"] == pytest.approx(0.0, abs=1e-9)
    assert comparison["density_diff_sigma"] is None

    settings = data["settings"]
    assert settings["ps"] == pytest.approx(0.08) and settings["report_ps"] == pytest.approx(0.008)
    assert settings["system_spec"] == "water:2.8" and settings["warmup_steps"] == 20
    # 小体系：schema 1，每条路径最多 120 帧；reproduce 写的是实际用的体系，不是 tyk2。
    # A small system: schema 1 with at most 120 frames per arm; reproduce names the system
    # really used, not tyk2.
    assert settings["frame_limit"] == 120
    expected_start = (
        "bash in_env.sh python demo1_simple_md.py --system water:2.8 --engine both "
        "--ensemble nvt --ps 0.08 --report-ps 0.008 --equil-ps 0.1 --seed 2026 "
        "--precision mixed --wait-quiet-s 900.0 --max-total-wait-s 1800.0 --simulate --out "
    )
    assert settings["reproduce"].startswith(expected_start)

    frames = json.loads((tmp_path / demo1.FRAMES_FILE).read_text(encoding="utf-8"))
    assert frames["schema"] == 1 and sorted(frames["arms"]) == ["off", "on"]
    n_kept = len(frames["atoms"]["element"])
    assert n_kept == data["n_atoms"] // 3 and set(frames["atoms"]["element"]) == {"O"}
    assert frames["bonds_solute"] == []
    for record in frames["arms"].values():
        assert record["n_frames"] == 10 and record["n_atoms"] == n_kept
        assert record["time_ps"][0] == pytest.approx(0.008)
        assert record["time_ps"][-1] == pytest.approx(0.08)
        assert decode_frames(record).shape == (10, n_kept, 3)

    assert "One run per arm, see demo2" in printed
    assert "quiet_check_unavailable = true" in printed


def test_main_ends_with_status_3_when_the_plugin_refuses_the_system(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """2.2 nm 的盒子比插件要求的 3 x 截断小：ON 被预检查拒绝。运行照样走到结尾，OFF 的结果、JSON 和
    帧文件都在，退出码是 3（不是 0，也不是崩溃）。
    A 2.2 nm box is smaller than the 3 x cutoff the plugin requires: the pre-check refuses ON.
    The run still reaches its end with the OFF result, the JSON and the frame file in place, and
    the exit status is 3 (neither 0 nor a crash).
    """
    status = run_main(monkeypatch, tmp_path, "--system", "water:2.2")
    assert status == demo1.EXIT_RECORDED_PROBLEM == 3
    data = json.loads((tmp_path / "demo1_simple_md.json").read_text(encoding="utf-8"))
    assert sorted(data["results"]) == ["off"]
    assert data["errors"]["on"].startswith("CupoRefusal: ")
    assert "comparison" not in data
    frames = json.loads((tmp_path / demo1.FRAMES_FILE).read_text(encoding="utf-8"))
    assert sorted(frames["arms"]) == ["off"]
    assert (tmp_path / "demo1_off.csv").exists() and not (tmp_path / "demo1_on.csv").exists()


if __name__ == "__main__":
    # 直接运行本文件等同于对它运行 pytest。 / Running this file is running pytest on it.
    sys.exit(pytest.main([__file__, "-q"]))
