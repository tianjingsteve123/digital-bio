#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_demo2_aggregation.py -- demo2 的统计、判定和复现命令（不需要 GPU，也不需要插件）
                                   the statistics, the verdict and the reproducer of demo2 (needs
                                   neither a GPU nor the plugin)
==============================================================================================

[中文]
为什么有这个测试
    demo2 的计时本身只能在 GPU 上检验，但"测到的数怎么变成结果文件里的数"是纯计算：把各次重复
    合成一条路径、给结果打标记、算加速比和它的包络、决定退出码、写出复现命令。一次独立的审查发现，
    错误恰恰出在这一层：受干扰的、不稳定的、各次重复互相矛盾的测量照样能进加速比，名叫 p05 / p95
    的数其实是最小值和最大值，复现命令漏了选项。这些正是测试钉得住的东西，所以每一条都在这里有
    一个测试。

它检查什么（全部用人造的记录，不创建任何 Context）
    * 池子的中位数：每次重复的块数相同，所以权重相同
    * 上下界的名字：池子不足 40 块时是 min-max，从 40 块起是 p05-p95
    * 每个标记只在它的条件成立时出现：disturbed、quiet_check_unavailable、unstable、
      repeats_disagree（10 %）、noisy、cpu_contention、non_finite、clock_mismatch、missing_arm；
      有任何一个标记时 clean 为 False
    * 加速比包络的方向（ON 下界 / OFF 上界 到 ON 上界 / OFF 下界）和逐次重复的配对
    * 每瓦性能：各次重复的中位数；没有功耗读数时是 None
    * 1 到 4 对重复的测量顺序（ABBA）
    * 默认值：默认的体系列表（一个小体系、JACS / FEP+ 基准集的八个蛋白、有 PDB 时的 DHFR、
      water_100k，按这个顺序）和默认只测 NPT
    * 每个体系的记录都有 "group"，建体系失败或因原子数太多被跳过的也有；汇总表在组变化的地方
      打印组名
    * 开始时打印的用时估计：它是一个只吃选项的纯函数，消息里明说是估计值；每块的时长不由选项
      决定时不给总数
    * 带标记的结果怎么办：只为"换个时候测可能不同"的标记给出重测的命令，命令只列那些体系，
      --out 指向另一个目录
    * 复现命令写出了解析器的每一个选项，重新解析后得到的是同一组选项
    * 退出码、"受干扰后要不要重测"的规则、顶层的 summary、对收敛参考值的对比，以及终端上的一行
      绝不会把没有判定的结果写成 clean

它不检查什么
    计时本身（cc.time_md）、安静检查（cc.wait_for_quiet_gpu 等）和 GPU 遥测：它们属于
    cupo_common，这里只用它们按约定返回的字典的形状。真实体系的搭建属于 cupo_targets；这里
    只检查 demo2 把哪些规格交给它、怎样记下它的失败。

[English]
Why this test exists
    The timing of demo2 can only be checked on the GPU, but how a measured number becomes a number
    in the results file is pure arithmetic: combining repeats into an arm, flagging a result,
    forming the speedup and its envelope, deciding on the exit status, writing the reproducer. An
    independent audit found the defects in exactly this layer: disturbed, unstable and mutually
    contradicting repeats could still enter a speedup, numbers called p05 / p95 were a minimum
    and a maximum, and the reproducer left options out. Those are the things a test can pin down,
    so each of them has a test here.

What it checks (with synthetic records throughout; no Context is ever created)
    * the pooled median: every repeat has the same number of blocks and hence the same weight
    * the name of the bounds: min-max below 40 pooled blocks, p05-p95 from 40 on
    * every flag appears when its condition holds and only then: disturbed,
      quiet_check_unavailable, unstable, repeats_disagree (10 %), noisy, cpu_contention,
      non_finite, clock_mismatch, missing_arm; clean is False as soon as there is one flag
    * the orientation of the speedup envelope (ON low / OFF high to ON high / OFF low) and the
      pairing of the per-repeat speedups
    * the per-watt figure: the median over the repeats; None without a power reading
    * the order of the measurements (ABBA) for 1 to 4 pairs
    * the defaults: the default list of systems (one small system, the eight proteins of the JACS
      / FEP+ benchmark set, DHFR when its PDB is there, water_100k, in this order) and NPT as the
      only ensemble measured by default
    * every system record has "group", one whose build failed or that was skipped for its size
      included; the summary table prints the name of the group wherever the group changes
    * the estimate of the duration printed at the start: a pure function of the options, whose
      message says in so many words that it is an estimate; no total is given when the options
      do not determine how long a block lasts
    * what to do about a flagged result: a command that measures again is given only for flags
      that another moment may change, it lists just those systems, and its --out names another
      directory
    * the reproducer spells out every option of the parser, and parsing it again gives the same
      set of options
    * the exit status, the rule for repeating a disturbed measurement, the top-level summary, the
      comparison with the converged reference, and that a line on the terminal never calls a
      result without a verdict clean

What it does not check
    The timing itself (cc.time_md), the quiet checks (cc.wait_for_quiet_gpu and friends) and the
    GPU telemetry: those belong to cupo_common, and only the shape of the dicts they return by
    contract is used here. Building the real systems belongs to cupo_targets; all that is checked
    here is which specs demo2 hands to it and how it records a failure.

用时 / duration
    本机实测（2026-11-26，机器上同时还有别的 CPU 任务）：pytest 报告整个文件用时 1.0 到 1.7 s。
    Measured on this machine (2026-11-26, with other CPU jobs running at the same time): pytest
    reports 1.0 to 1.7 s for the whole file.

运行 / run (从任何目录都可以 / from any directory):
    bash in_env.sh python -m pytest tests/test_demo2_aggregation.py -q
    bash in_env.sh python -m pytest tests -q
    Cursor: 任务 / task "cuPotential: run tests"，或测试面板 / or the Testing panel
"""

from __future__ import annotations

import json
import os
import shlex
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 缺少 OpenMM 或 matplotlib 时跳过整个文件（例如用错了解释器），而不是在收集阶段报 ImportError：
# demo2 导入 cupo_common（需要 openmm）和 plot_on_off（需要 matplotlib）。
# Without OpenMM or matplotlib (the wrong interpreter, for instance) skip the whole file instead of
# failing with an ImportError during collection: demo2 imports cupo_common (which needs openmm) and
# plot_on_off (which needs matplotlib).
pytest.importorskip("openmm")
pytest.importorskip("matplotlib")

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import cupo_common as cc  # noqa: E402
import demo2_md_on_off as demo2  # noqa: E402

Record = dict[str, Any]


# ==============================================================================================
# 人造的测量记录 / synthetic measurement records
# ==============================================================================================
def measurement(
    blocks: list[float],
    *,
    stable: bool = True,
    finite: bool = True,
    disturbed: bool | None = False,
    spread_pct: float = 1.0,
    canary_ratio: float = 1.0,
    clock_mhz: float | None = 1800.0,
    power_w: float | None = 80.0,
    block_steps: int = 3000,
) -> Record:
    """造一条干净的测量记录，形状和 demo2.measure() + measure_ensemble() 给出的一样。
    Build one clean measurement record in the shape demo2.measure() + measure_ensemble() produce.

    每个关键字参数对应一个标记的条件；默认值都在阈值以内，所以默认的记录不触发任何标记。测试每次
    只改一个参数，这样就能断言"这个条件只触发这一个标记"。
    Every keyword argument belongs to the condition of one flag; the defaults are all inside the
    thresholds, so a default record raises no flag. A test changes one argument at a time, which is
    what allows it to assert that a condition raises this one flag and no other.

    参数 / Args:
        blocks: 每个计时块的速度 (ns/day)。 / The speed of every timed block (ns/day).
        stable, finite: cc.time_md() 的两个判断。 / The two verdicts of cc.time_md().
        disturbed: cc.disturbed_verdict() 的结果：True、False 或 None。
            The result of cc.disturbed_verdict(): True, False or None.
        spread_pct: 这次重复内部的离散度 (%)。 / The spread inside this repeat (%).
        canary_ratio: cc.host_snapshot() 的 cpu_canary_ratio。
            cpu_canary_ratio of cc.host_snapshot().
        clock_mhz, power_w: 计时区间内 GPU 时钟和功耗的中位数；None = 没有这个读数。
            Median GPU clock and power inside the timed section; None = no such reading.
        block_steps: 每块的步数。 / Steps per block.
    """
    gpu: Record = {"temperature_c_p50": 70.0, "throttled": True, "trace": {"t_s": [0.0, 0.5]}}
    if clock_mhz is not None:
        gpu["clock_mhz_p50"] = clock_mhz
    if power_w is not None:
        gpu["power_w_p50"] = power_w
    return {
        "blocks_ns_per_day": list(blocks),
        "block_steps": block_steps,
        "spread_pct": spread_pct,
        "stable": stable,
        "finite": finite,
        "disturbed": disturbed,
        "gpu_quiet_check": {"before": {"quiet": True}, "after": {"quiet": True}},
        "host": {"loadavg_1m": 0.5, "cpu_canary_ms": 30.0, "cpu_canary_ratio": canary_ratio},
        "notes": {"context_seconds": 1.5, "integrator": "synthetic"},
        "first_use_seconds": 0.4,
        "warmup_seconds": 0.2,
        "probe_ms_per_step": 0.05,
        "calibration_block_seconds": 2.0,
        "timed_window_unix": [100.0, 116.0],
        "gpu": gpu,
        "plugin_convolution": None,
        "order_position": 1,
        "attempts": 1,
    }


def clean_samples() -> dict[str, list[Record]]:
    """两条路径各两次干净的重复。数字是编的，哪一路取较大的数也只是这个夹具的取法：OFF 约
    100 ns/day，ON 约 500 ns/day。
    Two clean repeats per arm. The numbers are invented, and which arm gets the larger one is
    merely the choice of this fixture: OFF at about 100 ns/day, ON at about 500 ns/day.
    """
    return {
        "off": [measurement([99.0, 100.0, 101.0]), measurement([99.5, 100.0, 100.5])],
        "on": [measurement([495.0, 500.0, 505.0]), measurement([498.0, 500.0, 502.0])],
    }


# ==============================================================================================
# 池子的统计 / the statistics of the pool
# ==============================================================================================
def test_pooled_median_gives_every_repeat_the_same_weight() -> None:
    """块数相同的两次重复在池子里权重相同：中位数落在两者正中间。
    Two repeats with the same number of blocks weigh the same in the pool: the median lies right
    between them.

    反例用编出来的整数来演示：一次 5 块 1000、一次 8 块 800 时，池子的中位数是 800，慢的那次重复
    独占结果。块数固定以后，8 块对 8 块给出 900。
    The counter-example, with invented round numbers: with 5 blocks at 1000 and 8 blocks at 800
    the pooled median is 800 and the slow repeat owns the result. With a fixed block count, 8
    against 8 gives 900.
    """
    arm = demo2.aggregate_arm([measurement([1000.0] * 8), measurement([800.0] * 8)])
    assert arm["ns_per_day"] == 900.0
    assert arm["n_blocks"] == 16
    assert arm["n_repeats"] == 2
    assert arm["ns_per_day_per_repeat"] == [1000.0, 800.0]
    assert arm["blocks_ns_per_day"] == [1000.0] * 8 + [800.0] * 8  # 按重复的先后 / in repeat order
    assert arm["steps_timed"] == 2 * 8 * 3000
    assert statistics.median([1000.0] * 5 + [800.0] * 8) == 800.0  # 旧做法的结果 / the old outcome


def test_ms_per_step_is_derived_from_ns_per_day() -> None:
    """ms_per_step 由 ns_per_day 换算，两者永远对得上。
    ms_per_step is derived from ns_per_day, so the two always agree.
    """
    arm = demo2.aggregate_arm([measurement([400.0, 500.0, 700.0, 900.0])])
    assert arm["ns_per_day"] == 600.0
    assert arm["ms_per_step"] == pytest.approx(86.4 * cc.TIMESTEP_FS / 600.0)
    assert cc.ns_per_day(arm["ms_per_step"], cc.TIMESTEP_FS) == pytest.approx(arm["ns_per_day"])


def test_bounds_are_min_max_below_40_blocks_and_percentiles_from_40_on() -> None:
    """bounds_kind 在 40 块处切换，上下界的数值和名字一致。
    bounds_kind switches at 40 blocks, and the values of the bounds match their name.
    """
    below = demo2.aggregate_arm([measurement([float(v) for v in range(1, 40)])])  # 39 块 / blocks
    assert below["n_blocks"] == 39
    assert below["bounds_kind"] == "min-max"
    assert (below["ns_per_day_low"], below["ns_per_day_high"]) == (1.0, 39.0)

    pool = [float(v) for v in range(1, 41)]  # 5 次重复 x 8 块 = 40 块 / 5 repeats x 8 blocks = 40
    at = demo2.aggregate_arm([measurement(pool[i : i + 8]) for i in range(0, 40, 8)])
    assert at["n_blocks"] == demo2.PERCENTILE_MIN_BLOCKS == 40
    assert at["bounds_kind"] == "p05-p95"
    # 线性插值：位置 39 x 0.05 = 1.95，即 2.95；39 x 0.95 = 37.05，即 38.05。
    # Linear interpolation: position 39 x 0.05 = 1.95, i.e. 2.95; 39 x 0.95 = 37.05, i.e. 38.05.
    assert at["ns_per_day_low"] == pytest.approx(2.95)
    assert at["ns_per_day_high"] == pytest.approx(38.05)
    # 最小值和最大值在任何块数下都是它们名字说的那个数。
    # Minimum and maximum are what their names say, whatever the number of blocks.
    assert (at["ns_per_day_min"], at["ns_per_day_max"]) == (1.0, 40.0)
    assert (below["ns_per_day_min"], below["ns_per_day_max"]) == (1.0, 39.0)


def test_representative_repeat_supplies_trace_and_repeats_carry_none() -> None:
    """路径的 gpu 取自中位数最接近总中位数的那次重复（带曲线）；每次重复的 gpu 不带曲线。
    The gpu record of an arm comes from the repeat whose median is nearest the pooled median (with
    its trace); the gpu record of every repeat has no trace.
    """
    repeats = [
        measurement([100.0] * 4, clock_mhz=1700.0),
        measurement([200.0] * 4, clock_mhz=1800.0),
        measurement([900.0] * 4, clock_mhz=1900.0),
    ]
    arm = demo2.aggregate_arm(repeats)
    assert arm["ns_per_day"] == 200.0
    assert arm["gpu"]["clock_mhz_p50"] == 1800.0
    assert "trace" in arm["gpu"]
    assert all("trace" not in rep["gpu"] for rep in arm["repeats"])
    assert "trace" in repeats[0]["gpu"]  # 传入的记录没有被改动 / the input record is untouched
    assert [rep["gpu"]["clock_mhz_p50"] for rep in arm["repeats"]] == [1700.0, 1800.0, 1900.0]
    assert arm["clock_mhz_p50_median"] == 1800.0
    assert arm["context_seconds"] == 1.5
    assert arm["first_use_seconds"] == 0.4


# ==============================================================================================
# 标记 / the flags
# ==============================================================================================
def test_clean_measurements_raise_no_flag() -> None:
    """默认的人造记录是干净的：没有标记，clean 为 True。
    The default synthetic records are clean: no flag, and clean is True.
    """
    run = demo2.aggregate_run(clean_samples())
    assert run["flags"] == {"off": [], "on": [], "run": []}
    assert run["clean"] is True


@pytest.mark.parametrize(
    ("flag", "change"),
    [
        ("disturbed", {"disturbed": True}),
        ("quiet_check_unavailable", {"disturbed": None}),
        ("unstable", {"stable": False}),
        ("noisy", {"spread_pct": 10.1}),
        ("cpu_contention", {"canary_ratio": 1.31}),
        ("non_finite", {"finite": False}),
    ],
)
def test_one_condition_raises_exactly_its_own_arm_flag(flag: str, change: Record) -> None:
    """只改一次重复的一个条件：这条路径只多出对应的那一个标记，另一条路径不受影响，clean 为 False。
    One condition of one repeat is changed: the arm gains exactly the matching flag, the other arm
    is not affected, and clean is False.
    """
    samples = clean_samples()
    samples["on"][1] = measurement([498.0, 500.0, 502.0], **change)
    run = demo2.aggregate_run(samples)
    assert run["flags"] == {"off": [], "on": [flag], "run": []}
    assert run["clean"] is False
    assert run["on"]["disturbed_repeats"] == (1 if flag == "disturbed" else 0)


@pytest.mark.parametrize(
    "change",
    [{"spread_pct": 10.0}, {"canary_ratio": 1.3}, {"disturbed": False}, {"stable": True}],
)
def test_a_value_at_the_threshold_raises_no_flag(change: Record) -> None:
    """阈值上的值不触发标记：比较是严格的"大于"。
    A value exactly at the threshold raises no flag: the comparisons are strictly "greater than".
    """
    samples = clean_samples()
    samples["off"][0] = measurement([99.0, 100.0, 101.0], **change)
    assert demo2.aggregate_run(samples)["clean"] is True


def test_repeats_disagree_fires_above_ten_percent_only() -> None:
    """repeats_disagree：各次重复的中位数的 (最大 - 最小) / 中位数 超过 10 % 才出现。
    repeats_disagree appears only when (max - min) / median of the repeats' medians is above 10 %.
    """
    agree = demo2.aggregate_arm([measurement([100.0] * 3), measurement([109.0] * 3)])
    assert agree["repeats_disagreement_pct"] == pytest.approx(100.0 * 9.0 / 104.5)
    assert demo2.arm_flags(agree) == []

    disagree = demo2.aggregate_arm([measurement([100.0] * 3), measurement([112.0] * 3)])
    assert disagree["repeats_disagreement_pct"] == pytest.approx(100.0 * 12.0 / 106.0)
    assert demo2.arm_flags(disagree) == ["repeats_disagree"]

    # 审查要求有标记的那种情形：两次重复的中位数相差很远，而每次重复各自都"稳定"。
    # The kind of case the audit asked a flag for: two repeats whose medians are far apart, each
    # repeat "stable" by itself.
    audit = demo2.aggregate_arm([measurement([800.0] * 5), measurement([250.0] * 5)])
    assert audit["stable"] is True
    assert demo2.arm_flags(audit) == ["repeats_disagree"]
    assert demo2.aggregate_arm([measurement([100.0] * 3)])["repeats_disagreement_pct"] == 0.0


def test_a_non_finite_block_counts_as_non_finite() -> None:
    """一个不是有限值的计时块也让路径变成 non_finite，即使势能是有限的。
    A timed block that is not finite makes the arm non_finite as well, even with a finite energy.
    """
    arm = demo2.aggregate_arm([measurement([100.0, float("nan"), 101.0])])
    assert arm["finite"] is False
    assert "non_finite" in demo2.arm_flags(arm)


@pytest.mark.parametrize(
    ("clock_on", "flagged"),
    [(1800.0, False), (1880.0, False), (1900.0, True), (1700.0, True)],
)
def test_clock_mismatch_fires_beyond_five_percent(clock_on: float, flagged: bool) -> None:
    """clock_mismatch：两条路径时钟中位数之比偏离 1 超过 5 % 才出现（两个方向都算）。
    clock_mismatch appears only when the ratio of the arms' median clocks is more than 5 % away
    from 1 (in either direction).
    """
    samples = clean_samples()
    samples["on"] = [measurement([500.0] * 3, clock_mhz=clock_on) for _ in range(2)]
    run = demo2.aggregate_run(samples)
    assert run["clock_ratio_on_over_off"] == pytest.approx(clock_on / 1800.0)
    # 时钟不同是说明（notes），不是标记：它不让结果变成 not clean（理由见 aggregate_run()）。
    # Different clocks are a note, not a flag: they do not make a result unclean (the reason is
    # in aggregate_run()).
    assert run["notes"] == (["clock_mismatch"] if flagged else [])
    assert run["flags"]["run"] == []
    assert run["clean"] is True


def test_clock_ratio_is_none_without_clock_readings() -> None:
    """没有时钟读数时，比值是 None，也不打 clock_mismatch：没有证据不等于不一致。
    Without clock readings the ratio is None and clock_mismatch is not raised: no evidence is not
    a mismatch.
    """
    samples = clean_samples()
    samples["on"] = [measurement([500.0] * 3, clock_mhz=None)]
    run = demo2.aggregate_run(samples)
    assert run["clock_ratio_on_over_off"] is None
    assert run["flags"]["run"] == []


def test_missing_arm_is_flagged_and_has_no_speedup() -> None:
    """只有一条路径有数据：标记 missing_arm，没有任何加速比的键，clean 为 False。
    Only one arm has data: the flag missing_arm, no speedup key at all, and clean is False.
    """
    run = demo2.aggregate_run({"off": clean_samples()["off"], "on": []})
    assert run["flags"] == {"off": [], "on": [], "run": ["missing_arm"]}
    assert run["clean"] is False
    assert "on" not in run
    assert not [key for key in run if key.startswith("speedup")]
    assert demo2.aggregate_run({"off": [], "on": []}) == {}


def test_every_flag_has_an_explanation() -> None:
    """收尾报告要解释每一个可能出现的标记，所以 FLAG_MEANING 必须覆盖全部九个。
    The closing report has to explain every flag that can occur, so FLAG_MEANING must cover all
    nine.
    """
    assert list(demo2.FLAG_MEANING) == [
        "disturbed",
        "quiet_check_unavailable",
        "unstable",
        "repeats_disagree",
        "noisy",
        "cpu_contention",
        "non_finite",
        "clock_mismatch",
        "missing_arm",
    ]


# ==============================================================================================
# 加速比 / the speedup
# ==============================================================================================
def test_speedup_envelope_divides_opposite_bounds() -> None:
    """包络的下端是"最慢的 ON / 最快的 OFF"，上端反过来；加速比本身在两者之间。
    The lower end of the envelope is slowest ON over fastest OFF and the upper end the reverse;
    the speedup itself lies between them.
    """
    run = demo2.aggregate_run(
        {"off": [measurement([90.0, 100.0, 110.0])], "on": [measurement([400.0, 500.0, 600.0])]}
    )
    assert run["speedup"] == pytest.approx(5.0)
    assert run["speedup_low"] == pytest.approx(400.0 / 110.0)
    assert run["speedup_high"] == pytest.approx(600.0 / 90.0)
    assert run["speedup_low"] < run["speedup"] < run["speedup_high"]
    assert run["off"]["bounds_kind"] == run["on"]["bounds_kind"] == "min-max"


def test_speedup_per_repeat_pairs_the_i_th_repeats() -> None:
    """speedup_per_repeat 把 ON 的第 i 次和 OFF 的第 i 次配对，而不是别的组合。
    speedup_per_repeat pairs the i-th repeat of ON with the i-th repeat of OFF and no other
    combination.
    """
    samples = {
        "off": [measurement([100.0] * 3), measurement([200.0] * 3)],
        "on": [measurement([300.0] * 3), measurement([800.0] * 3)],
    }
    run = demo2.aggregate_run(samples)
    assert run["speedup_per_repeat"] == pytest.approx([3.0, 4.0])
    assert run["speedup_per_repeat_min"] == pytest.approx(3.0)
    assert run["speedup_per_repeat_max"] == pytest.approx(4.0)
    # 运行到一半：ON 只有一次重复时，只配第一对。
    # Half-way through a run: with a single ON repeat only the first pair exists.
    samples["on"] = samples["on"][:1]
    assert demo2.aggregate_run(samples)["speedup_per_repeat"] == pytest.approx([3.0])


def test_per_watt_is_the_median_over_the_repeats() -> None:
    """每瓦性能先逐次重复算，再取中位数；不是"总中位数 / 代表性那次的功耗"。
    The per-watt figure is computed per repeat and then the median is taken; it is not the pooled
    median divided by the power of the representative repeat.
    """
    arm = demo2.aggregate_arm(
        [
            measurement([1000.0] * 3, power_w=50.0),  # 20 ns/day/W
            measurement([900.0] * 3, power_w=100.0),  # 9
            measurement([800.0] * 3, power_w=40.0),  # 20
        ]
    )
    assert [rep["ns_per_day_per_gpu_board_watt"] for rep in arm["repeats"]] == [20.0, 9.0, 20.0]
    assert arm["ns_per_day_per_gpu_board_watt"] == 20.0
    assert arm["ns_per_day"] / arm["gpu"]["power_w_p50"] == 9.0  # 旧的算法 / the old definition
    assert "ns_per_day_per_watt" not in arm  # 旧名字不再出现 / the old name is gone


def test_per_watt_is_none_without_power_data() -> None:
    """没有可用的功耗读数（缺失或 nan）时每瓦性能是 None；只有部分重复有读数时取这些重复的中位数。
    Without a usable power reading (missing or nan) the per-watt figure is None; when only some
    repeats have one, the median is over those repeats.
    """
    none = demo2.aggregate_arm([measurement([500.0] * 3, power_w=None) for _ in range(2)])
    assert none["ns_per_day_per_gpu_board_watt"] is None
    nan = demo2.aggregate_arm([measurement([500.0] * 3, power_w=float("nan"))])
    assert nan["ns_per_day_per_gpu_board_watt"] is None
    partial = demo2.aggregate_arm(
        [measurement([500.0] * 3, power_w=None), measurement([500.0] * 3, power_w=50.0)]
    )
    assert partial["ns_per_day_per_gpu_board_watt"] == 10.0


def test_run_record_is_json_serialisable() -> None:
    """RUN 记录只含 JSON 能表示的值（结果文件每测完一次就重写一次）。
    The RUN record holds JSON-representable values only (the results file is rewritten after
    every measurement).
    """
    text = json.dumps(demo2.aggregate_run(clean_samples()))
    assert json.loads(text)["clean"] is True


# ==============================================================================================
# 运行计划、复现命令、退出码 / the plan of a run, the reproducer, the exit status
# ==============================================================================================
@pytest.mark.parametrize(
    ("repeats", "expected"),
    [
        (1, ["off", "on"]),
        (2, ["off", "on", "on", "off"]),
        (3, ["off", "on", "on", "off", "off", "on"]),
        (4, ["off", "on", "on", "off", "off", "on", "on", "off"]),
    ],
)
def test_measurement_order_is_abba(repeats: int, expected: list[str]) -> None:
    """ABBA 顺序；偶数对时两条路径的平均位置相同，线性漂移正好抵消。
    The ABBA order; with an even number of pairs both arms have the same mean position, so a
    linear drift cancels exactly.
    """
    order = demo2.measurement_order(repeats)
    assert order == expected
    assert order.count("off") == order.count("on") == repeats
    if repeats % 2 == 0:
        positions = {arm: [i for i, name in enumerate(order) if name == arm] for arm in demo2.ARMS}
        assert statistics.mean(positions["off"]) == statistics.mean(positions["on"])


def test_default_options_match_the_contract() -> None:
    """默认值：4 对重复、每次测量固定 8 块、每块约 2 s；只测 NPT；--max-atoms 远在最大的默认体系
    之上。
    The defaults: 4 pairs, a fixed 8 blocks per measurement, blocks of about 2 s; NPT alone; and
    --max-atoms far above the largest default system.
    """
    args = demo2.build_parser().parse_args([])
    assert (args.repeats, args.min_blocks, args.min_block_s) == (4, 8, 2.0)
    assert demo2.timing_problems(args) == []
    assert args.repeats * args.min_blocks < demo2.PERCENTILE_MIN_BLOCKS  # 32 块：min-max
    assert args.systems is None
    assert args.ensembles == "npt" and demo2.parse_ensembles(args.ensembles) == ["npt"]
    # NVT 仍然可以要求，顺序照给出的来。 / NVT can still be asked for, in the order given.
    assert demo2.parse_ensembles("nvt,npt") == ["nvt", "npt"]
    assert args.max_atoms == 450000 > 100002  # water_100k 的原子数 / the atoms of water_100k


def small_reference_spec() -> str:
    """默认列表的第一项在这台机器上应该是什么：benzene:3.2，没有小分子工具包时是 water:3.2。
    What the first item of the default list should be on this machine: benzene:3.2, or water:3.2
    without the small-molecule toolkits.
    """
    try:
        import openff.toolkit  # noqa: F401
        import openmmforcefields  # noqa: F401
    except ImportError:
        return "water:3.2"
    return "benzene:3.2"


def test_default_systems_are_the_real_targets_in_the_order_of_the_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认的体系列表：一个小体系，JACS / FEP+ 基准集的八个蛋白（按原子数），有 PDB 时的 DHFR，
    最后是 water_100k。没有 DHFR 的 PDB 时不列入；没有小分子工具包时小体系换成纯水。
    The default list of systems: one small system, the eight proteins of the JACS / FEP+
    benchmark set (by atom count), DHFR when its PDB is there, and water_100k last. DHFR is left
    out without its PDB; without the small-molecule toolkits pure water stands in for the small
    system.
    """
    jacs = ["mcl1", "thrombin", "tyk2", "ptp1b", "jnk1", "p38", "bace", "cdk2"]
    assert list(demo2.cupo_targets.JACS_TARGETS) == jacs
    small = small_reference_spec()

    monkeypatch.setattr(cc, "find_openmm_benchmark", lambda name: "/somewhere/%s.pdb" % name)
    with_dhfr = demo2.default_systems(quick=False)
    assert with_dhfr == [small, *jacs, "dhfr", "water_100k"]
    assert len(with_dhfr) == 11

    monkeypatch.setattr(cc, "find_openmm_benchmark", lambda name: None)
    assert demo2.default_systems(quick=False) == [small, *jacs, "water_100k"]

    # --quick 仍然只测两个小体系。 / --quick still measures two small systems only.
    assert demo2.default_systems(quick=True) == [small, "water:4.0"]

    # 没有小分子工具包：sys.modules 里的 None 让 import 抛出 ImportError。
    # Without the small-molecule toolkits: None in sys.modules makes the import raise
    # ImportError.
    monkeypatch.setitem(sys.modules, "openff.toolkit", None)
    without_toolkit = demo2.default_systems(quick=False)
    assert without_toolkit[0] == "water:3.2" and without_toolkit[1:] == [*jacs, "water_100k"]
    assert demo2.default_systems(quick=True) == ["water:3.2", "water:4.0"]


def test_every_default_system_has_a_group() -> None:
    """默认列表里每个体系的组：八个蛋白属于 JACS / FEP+ 基准集，其余的都是 reference。
    The group of every system of the default list: the eight proteins belong to the JACS / FEP+
    benchmark set, everything else is reference.
    """
    groups = {spec: demo2.cupo_targets.system_group(spec) for spec in demo2.default_systems(False)}
    jacs = [spec for spec, group in groups.items() if group == "JACS / FEP+ benchmark set"]
    assert jacs == ["mcl1", "thrombin", "tyk2", "ptp1b", "jnk1", "p38", "bace", "cdk2"]
    others = {group for spec, group in groups.items() if spec not in jacs}
    assert others == {"reference"}


def measurement_options(**overrides: Any) -> Any:
    """解析器的默认选项，可以逐项覆盖。 / The defaults of the parser, with overrides item by item."""
    args = demo2.build_parser().parse_args([])
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def test_a_system_that_cannot_be_built_is_skipped_with_its_group(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """建体系失败（这里是数据文件不在）：体系被跳过，原因和组都记在它的记录里，运行继续。
    measure_system() 在碰平台之前就返回，所以这里不需要 GPU；build_system 是替身。
    A build that fails (the data file is missing here): the system is skipped, its record holds
    the reason and the group, and the run goes on. measure_system() returns before it touches the
    platform, so no GPU is needed here; build_system is a stand-in.
    """
    asked: list[str] = []

    def build_system(spec: str) -> Any:
        asked.append(spec)
        raise FileNotFoundError("vendored data file is missing")

    monkeypatch.setattr(demo2.cupo_targets, "build_system", build_system)
    steps: list[str] = []
    for spec, group in (("tyk2", "JACS / FEP+ benchmark set"), ("water:3.2", "reference")):
        entry: Record = {"spec": spec}
        going_on = demo2.measure_system(
            spec,
            entry,
            None,
            None,
            False,
            ["npt"],
            ["off", "on"],
            measurement_options(),
            steps.append,
        )
        assert going_on is True
        assert entry == {
            "spec": spec,
            "group": group,
            "name": spec,
            "skipped": "build failed: FileNotFoundError: vendored data file is missing",
        }
    # 每个体系都只交给 cupo_targets.build_system，规格原样传过去。
    # Every system goes to cupo_targets.build_system and nowhere else, with its spec as it is.
    assert asked == ["tyk2", "water:3.2"]
    assert steps == []
    printed = capsys.readouterr().out
    assert "building system tyk2 (JACS / FEP+ benchmark set) ..." in printed
    assert "skipping water:3.2: build failed" in printed
    assert demo2.exit_status([entry], ["npt"]) == demo2.EXIT_RECORDED_PROBLEM


def test_a_system_above_max_atoms_is_skipped_with_its_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--max-atoms 还在：原子数超过它的体系被跳过，记录里有组、名字、说明和原子数。
    --max-atoms is still there: a system with more atoms is skipped, and its record holds the
    group, the name, the description and the number of atoms.
    """

    class Built:
        """只带 measure_system() 在跳过之前要读的三个属性。
        Carries the three attributes measure_system() reads before it skips, and nothing else.
        """

        name = "cdk2"
        description = "CDK2 (JACS / FEP+ benchmark set) in TIP3P water, Amber14"
        n_atoms = 96009

    monkeypatch.setattr(demo2.cupo_targets, "build_system", lambda spec: Built())
    entry: Record = {"spec": "cdk2"}
    args = measurement_options(max_atoms=50000)
    assert demo2.measure_system(
        "cdk2", entry, None, None, False, ["npt"], ["off", "on"], args, lambda step: None
    )
    assert entry == {
        "spec": "cdk2",
        "group": "JACS / FEP+ benchmark set",
        "name": "cdk2",
        "description": "CDK2 (JACS / FEP+ benchmark set) in TIP3P water, Amber14",
        "n_atoms": 96009,
        "skipped": "more than --max-atoms",
    }


# ==============================================================================================
# 用时的估计 / the estimate of the duration
# ==============================================================================================
def test_quiet_check_seconds_follow_the_parameters_of_the_check() -> None:
    """一次安静检查里等待的秒数由 cc.gpu_foreign_load() 的默认参数算出：第一、二次读数之间至少隔
    settle_s，之后每两次之间隔 pause_s。
    The seconds one quiet check pauses follow from the default arguments of
    cc.gpu_foreign_load(): at least settle_s between the first and the second reading, pause_s
    between any two after that.
    """
    parameters = demo2.quiet_check_parameters()
    pause, samples = parameters["pause_s"], parameters["samples"]
    settle = parameters.get("settle_s", pause)
    expected = max(pause, settle) + (max(2, samples) - 2) * pause
    assert demo2.quiet_check_seconds() == pytest.approx(expected)
    assert demo2.quiet_check_seconds() > 0.0


def test_estimated_duration_is_computed_from_the_options() -> None:
    """默认选项、11 个体系：88 次测量，每次 3 + 2 x 2 + 9 x 2 = 25 s，合计 2200 s。估计只吃
    选项：同样的参数总给出同样的数。
    The default options and 11 systems: 88 measurements of 3 + 2 x 2 + 9 x 2 = 25 s each, 2200 s
    in all. The estimate is a function of the options alone: the same arguments always give the
    same numbers.
    """
    estimate = demo2.estimate_duration(11, 1, 4, 8, 2.0, 3.0, 2.0)
    assert estimate == {
        "n_systems": 11,
        "n_ensembles": 1,
        "repeats": 4,
        "n_blocks": 8,
        "min_block_seconds": 2.0,
        "cooldown_seconds": 3.0,
        "quiet_check_seconds": 2.0,
        "measurements": 88,
        "blocks_counted": True,
        "seconds_per_measurement": 25.0,
        "seconds": 2200.0,
    }
    assert demo2.estimate_duration(11, 1, 4, 8, 2.0, 3.0, 2.0) == estimate
    # 每一项都按比例进入：两个系综是两倍；多一块，每次测量多一个 min_block_s。
    # Every factor enters in proportion: two ensembles double it; one more block adds one
    # min_block_s to every measurement.
    assert demo2.estimate_duration(11, 2, 4, 8, 2.0, 3.0, 2.0)["seconds"] == 4400.0
    assert demo2.estimate_duration(11, 1, 4, 9, 2.0, 3.0, 2.0)["seconds_per_measurement"] == 27.0
    assert demo2.estimate_duration(0, 1, 4, 8, 2.0, 3.0, 2.0)["seconds"] == 0.0
    json.dumps(estimate)


def test_estimated_duration_admits_what_the_options_do_not_determine() -> None:
    """--min-block-s 0（--quick 也是）：一块要多少秒不由选项决定，所以块不算进去，并且明说。
    --min-block-s 0 (as with --quick): the options do not determine how long a block lasts, so
    the blocks are left out, and that is said.
    """
    estimate = demo2.estimate_duration(2, 1, 2, 2, 0.0, 0.0, 2.0)
    assert estimate["measurements"] == 8
    assert estimate["blocks_counted"] is False
    assert estimate["seconds_per_measurement"] == 4.0 and estimate["seconds"] == 32.0
    zh, en = demo2.duration_message(estimate, 200, 1800.0)
    assert "estimated duration: no estimate." in en and "--block = 200 steps" in en
    assert "8 measurements (2 systems x 1 ensemble(s) x 2 arms x 2 repeats)" in en
    assert "about 32 s (0 s + 2 x 2 s each)" in en
    assert "估计不出来" in zh and "8 次测量" in zh


def test_duration_message_is_labelled_as_an_estimate() -> None:
    """开始时打印的那条消息：明说是估计值、不是测量；写出算法和没有算进去的东西。
    The message printed at the start: it says in so many words that this is an estimate and not a
    measurement, how it is computed and what is not counted.
    """
    estimate = demo2.estimate_duration(11, 1, 4, 8, 2.0, 3.0, 2.0)
    zh, en = demo2.duration_message(estimate, 3000, 1800.0)
    assert en.startswith("estimated duration (an estimate, not a measurement): about 37 min.")
    assert "88 measurements (11 systems x 1 ensemble(s) x 2 arms x 4 repeats)" in en
    assert "each counted as 25 s = 3 s of cool-down + two quiet checks of 2 s" in en
    assert "1 untimed calibration block and 8 timed blocks of about 2 s" in en
    assert "Not counted: building the systems" in en and "--block = 3000 steps" in en
    assert "at most 1800 s over the whole run" in en
    assert "What is not counted can only add to the real duration." in en
    assert zh.startswith("预计用时（估计值，不是测量）：约 37 min。")
    assert "88 次测量（11 个体系 x 1 个系综 x 2 条路径 x 4 次重复）" in zh
    # 时长的写法：两分钟以内写秒，两小时以内写分钟，再长写小时。
    # How a duration is written: seconds below two minutes, minutes below two hours, hours
    # beyond.
    assert demo2.duration_text(32.0) == "32 s"
    assert demo2.duration_text(119.4) == "119 s"
    assert demo2.duration_text(120.0) == "2 min"
    assert demo2.duration_text(2200.0) == "37 min"
    assert demo2.duration_text(7200.0) == "2.0 h"


EVERY_OPTION = [
    "--systems",
    "benzene:3.2,pdb:my file.pdb",
    "--ensembles",
    "npt",
    "--repeats",
    "5",
    "--warmup",
    "700",
    "--block",
    "4000",
    "--min-blocks",
    "6",
    "--min-block-s",
    "1.2345678901",
    "--equil-ps",
    "7.5",
    "--cooldown-s",
    "0.25",
    "--wait-quiet-s",
    "123.5",
    "--max-total-wait-s",
    "456.75",
    "--max-atoms",
    "99999",
    "--seed",
    "7",
    "--precision",
    "single",
    "--device-index",
    "1",
    "--out",
    "some dir/with blank",
    "--theme",
    "dark",
    "--stock-deterministic",
    "--quick",
    "--simulate",
]


@pytest.mark.parametrize("argv", [[], EVERY_OPTION], ids=["defaults", "every-option"])
def test_reproducer_parses_back_to_the_same_options(argv: list[str]) -> None:
    """复现命令重新解析后得到的选项和原来的完全相同：没有漏掉的，也没有走样的。
    Parsing the reproducer again gives exactly the options of the original run: none is missing
    and none has changed.
    """
    parser = demo2.build_parser()
    args = parser.parse_args(argv)
    specs = (args.systems or "benzene:3.2,dhfr").split(",")
    ensembles = demo2.parse_ensembles(args.ensembles)
    command = demo2.reproducer_command(
        args, specs, ensembles, args.simulate, demo2.explicit_out(args.out)
    )
    words = shlex.split(command)
    assert words[:4] == ["bash", "in_env.sh", "python", "demo2_md_on_off.py"]

    expected = dict(vars(args), systems=",".join(specs), ensembles=",".join(ensembles))
    if argv:  # 用户指定的 --out 以绝对路径写出 / an --out the user chose is written as absolute
        expected["out"] = os.path.abspath(args.out)
    assert vars(parser.parse_args(words[4:])) == expected


def test_reproducer_contains_every_option_of_the_parser() -> None:
    """解析器定义的每一个选项都出现在复现命令里；以后新增选项而忘了复现命令，这个测试就会失败。
    Every option the parser defines appears in the reproducer; an option added later and forgotten
    in the reproducer makes this test fail.
    """
    parser = demo2.build_parser()
    args = parser.parse_args(EVERY_OPTION)
    command = demo2.reproducer_command(
        args, args.systems.split(","), ["npt"], args.simulate, demo2.explicit_out(args.out)
    )
    words = shlex.split(command)
    # argparse 没有公开的"全部选项"列表，所以读它的 _actions；-h / --help 不是运行的选项。
    # argparse has no public list of all options, hence its _actions; -h / --help is not an option
    # of a run.
    options = [
        option
        for action in parser._actions
        for option in action.option_strings
        if action.dest != "help"
    ]
    assert len(options) >= 20  # 本脚本的 13 个加上 cupo_common 的 7 个 / 13 of demo2 + 7 common
    assert [option for option in options if option not in words] == []


def test_explicit_out_tells_a_chosen_directory_from_the_default() -> None:
    """默认的 --out 不写进复现命令（--quick / --simulate 会另选默认目录）；用户指定的写成绝对路径。
    A default --out stays out of the reproducer (--quick / --simulate choose another default
    directory); one the user chose is written as an absolute path.
    """
    assert demo2.explicit_out(cc.DEFAULT_OUT) is None
    assert demo2.explicit_out("elsewhere") == os.path.abspath("elsewhere")


def test_settings_record_what_defines_the_verdict() -> None:
    """settings 里有块数、等待的上限、重测次数、标记的阈值、安静检查的参数和复现命令。
    settings holds the block count, the limits of the waiting, the number of retries, the
    thresholds of the flags, the parameters of the quiet check and the reproducer.
    """
    args = demo2.build_parser().parse_args([])
    order = demo2.measurement_order(args.repeats)
    settings = demo2.run_settings(args, ["dhfr"], ["nvt", "npt"], order, "the command")
    assert settings["n_blocks"] == settings["min_blocks"] == settings["max_blocks"] == 8
    assert settings["min_block_seconds"] == 2.0
    assert settings["order"] == "off,on,on,off,off,on,on,off"
    assert settings["wait_quiet_s"] == args.wait_quiet_s
    assert settings["max_total_wait_s"] == args.max_total_wait_s
    assert settings["disturbed_retries"] == demo2.DISTURBED_RETRIES
    assert settings["flag_thresholds"] == {
        "unstable_block_tolerance": 0.05,
        "repeats_disagree_pct": 10.0,
        "noisy_spread_pct": 10.0,
        "cpu_contention_ratio": cc.CPU_CONTENTION_RATIO,
        "clock_mismatch_tolerance": 0.05,
        "percentile_min_blocks": 40,
    }
    assert settings["quiet_check"]["utilization_limit_pct"] == cc.QUIET_GPU_UTILIZATION_PCT
    assert all(settings["quiet_check"][key] is not None for key in ("samples", "pause_s"))
    assert settings["reproduce"] == "the command"
    json.dumps(settings)  # 只含 JSON 能表示的值 / JSON-representable values only


def test_exit_status_is_0_only_with_every_requested_arm() -> None:
    """0：每个体系、每个要求的系综两条路径都有数据（带标记也算）；否则是 3。
    0: both arms of every system have data under every requested ensemble (flagged or not);
    3 otherwise.
    """
    full = demo2.aggregate_run(clean_samples())
    flagged = demo2.aggregate_run(
        {"off": [measurement([100.0] * 3, disturbed=True)], "on": [measurement([500.0] * 3)]}
    )
    one_arm = demo2.aggregate_run({"off": clean_samples()["off"], "on": []})
    assert flagged["clean"] is False

    complete = [{"spec": "a", "runs": {"nvt": full, "npt": flagged}}]
    assert demo2.exit_status(complete, ["nvt", "npt"]) == demo2.EXIT_COMPLETE == 0
    assert demo2.exit_status(complete, ["npt"]) == 0

    problem = demo2.EXIT_RECORDED_PROBLEM
    assert problem == 3
    assert demo2.exit_status([{"spec": "a", "runs": {"nvt": full}}], ["nvt", "npt"]) == problem
    assert demo2.exit_status([{"spec": "a", "runs": {"nvt": one_arm}}], ["nvt"]) == problem
    assert demo2.exit_status([{"spec": "a", "skipped": "refused"}], ["nvt"]) == problem
    assert demo2.exit_status(complete + [{"spec": "b", "runs": {}}], ["nvt"]) == problem


def test_run_summary_counts_clean_and_flagged_results() -> None:
    """summary：要求的、有数据的、干净的和带标记的结果各有多少。
    summary: how many results were requested, have data, are clean and are flagged.
    """
    clean = demo2.aggregate_run(clean_samples())
    one_arm = demo2.aggregate_run({"off": clean_samples()["off"], "on": []})
    systems = [
        {"spec": "a", "runs": {"nvt": clean, "npt": one_arm}},
        {"spec": "b", "skipped": "refused"},
    ]
    assert demo2.run_summary(systems, 4) == {
        "n_requested": 4,
        "n_runs": 2,
        "n_clean": 1,
        "n_flagged": 1,
    }
    assert demo2.run_summary([], 10) == {
        "n_requested": 10,
        "n_runs": 0,
        "n_clean": 0,
        "n_flagged": 0,
    }


@pytest.mark.parametrize(
    ("disturbed", "attempts", "wait_s", "budget_left_s", "expected"),
    [
        (True, 1, 900.0, 1800.0, True),
        (True, 2, 900.0, 0.1, True),
        (True, 3, 900.0, 1800.0, False),  # 已经做了 1 + 2 遍 / taken 1 + 2 times already
        (True, 1, 900.0, 0.0, False),  # 预算用完 / the budget is used up
        (True, 1, 0.0, 1800.0, False),  # --wait-quiet-s 0，或模拟运行 / or a simulated run
        (False, 1, 900.0, 1800.0, False),  # 没有受干扰 / not disturbed
        (None, 1, 900.0, 1800.0, False),  # 检查给不出结论 / the check could not tell
    ],
)
def test_a_disturbed_measurement_is_repeated_only_while_the_budget_lasts(
    disturbed: bool | None, attempts: int, wait_s: float, budget_left_s: float, expected: bool
) -> None:
    """重测的四个条件：明确受干扰、没有做满 3 遍、启用了等待、预算还有剩余。
    The four conditions of a repeat: explicitly disturbed, fewer than 3 attempts so far, waiting
    switched on, and some budget left.
    """
    assert demo2.DISTURBED_RETRIES == 2
    assert demo2.retry_disturbed(disturbed, attempts, wait_s, budget_left_s) is expected


# ==============================================================================================
# 精度对比 / the accuracy comparison
# ==============================================================================================
def test_reference_comparison_measures_every_engine_against_the_reference() -> None:
    """三个引擎各自对收敛参考值的相对力 RMSE 和相对能量差，键名和约定一致。
    Relative force RMSE and relative energy difference of each of the three engines against the
    converged reference, under the keys of the contract.
    """
    f_ref = np.ones((5, 3))
    singles = {
        "off": (-1000.0, f_ref * (1.0 + 7e-2)),
        "on_prolate": (-1000.5, f_ref * (1.0 + 3e-2)),
        "on_pme": (-1000.0, f_ref.copy()),
    }
    block = demo2.reference_comparison(singles, (-1000.0, f_ref))
    assert block["description"] == "stock PME, Ewald tolerance 1e-6, double precision"
    assert block["off_rel_force_rmse"] == pytest.approx(7e-2)
    assert block["on_prolate_rel_force_rmse"] == pytest.approx(3e-2)
    assert block["on_pme_rel_force_rmse"] == 0.0
    assert block["off_rel_energy_diff"] == 0.0
    assert block["on_prolate_rel_energy_diff"] == pytest.approx(0.5 / 1000.0)
    assert block["on_pme_rel_energy_diff"] == 0.0
    assert demo2.REFERENCE_EWALD_TOLERANCE == 1e-6


def test_reference_failure_is_recorded_and_never_raised() -> None:
    """参考值算不出来时只记录原因：这里给它一个根本不能用的起点，它必须正常返回。
    A reference that cannot be computed is recorded with its reason: handed a start that cannot
    work at all, the function has to return normally.

    没有平台、没有起点，所以这里不可能创建任何 Context。
    Without a platform and without a start, no Context can possibly be created here.
    """
    out = demo2.reference_accuracy(None, None, {})  # type: ignore[arg-type]
    assert out["reference"] is None
    assert isinstance(out["reference_error"], str) and out["reference_error"]


# ==============================================================================================
# 终端上的一行 / a line on the terminal
# ==============================================================================================
def test_table_line_always_carries_the_verdict() -> None:
    """汇总表的第一行里有界的种类和判定；带标记的结果照样打印，标记就在同一行。
    The first table line holds the kind of the bounds and the verdict; a flagged result is printed
    all the same, with its flags on that very line.
    """
    clean = demo2.run_lines("benzene_3.2nm", 3183, "nvt", demo2.aggregate_run(clean_samples()))
    assert len(clean) == 3
    assert "min-max" in clean[0] and clean[0].rstrip().endswith("clean")
    assert " 5.00x" in clean[0]

    samples = clean_samples()
    samples["off"][0] = measurement([99.0, 100.0, 101.0], disturbed=True, spread_pct=25.0)
    samples["on"] = [measurement([500.0] * 3, clock_mhz=2000.0)]
    flagged = demo2.run_lines("benzene_3.2nm", 3183, "npt", demo2.aggregate_run(samples))
    assert flagged[0].rstrip().endswith("OFF: disturbed, noisy (note: clock_mismatch)")
    assert "100.0" in flagged[0] and "500.0" in flagged[0]  # 数字没有被丢掉 / numbers still there

    one_arm = demo2.aggregate_run({"off": clean_samples()["off"], "on": []})
    lines = demo2.run_lines("benzene_3.2nm", 3183, "nvt", one_arm)
    assert "not measured" in lines[0] and lines[0].rstrip().endswith("run: missing_arm")


def synthetic_results() -> Record:
    """一份人造的结果：一个干净的、一个带标记的、一个只有一条路径的结果，外加一个被跳过的体系。
    A synthetic results file: one clean result, one flagged one, one with a single arm, plus a
    skipped system.

    accuracy 里的数是随手取的整数倍，只用来认出它们有没有被打印出来；它们不是任何测量值。
    The numbers under accuracy are arbitrary round values that only serve to recognise them in the
    output; they are not measurements of anything.
    """
    samples = clean_samples()
    samples["off"][0] = measurement([99.0, 100.0, 101.0], disturbed=True)
    compared = {"rel_force_rmse": 3e-2, "rel_energy_diff": 9e-2}
    systems = [
        {
            "spec": "benzene:3.2",
            "name": "benzene_3.2nm",
            "n_atoms": 3183,
            "accuracy": {
                "prolate": compared,
                "pme": {"rel_force_rmse": 5e-9, "rel_energy_diff": 8e-10},
                "reference": {
                    "off_rel_force_rmse": 2e-2,
                    "on_prolate_rel_force_rmse": 4e-2,
                    "on_pme_rel_force_rmse": 6e-2,
                },
            },
            "runs": {
                "nvt": demo2.aggregate_run(clean_samples()),
                "npt": demo2.aggregate_run(samples),
            },
        },
        {
            "spec": "dhfr",
            "name": "dhfr",
            "n_atoms": 23558,
            "accuracy": {
                "prolate": compared,
                "pme": compared,
                "reference": None,
                "reference_error": "RuntimeError: synthetic failure",
            },
            "runs": {"nvt": demo2.aggregate_run({"off": clean_samples()["off"], "on": []})},
            "errors": {"nvt": "ON arm: Exception: synthetic"},
            "refusals": {"npt": "synthetic refusal"},
        },
        {"spec": "water:1", "name": "water:1", "skipped": "build failed: synthetic"},
    ]
    return {"systems": systems, "summary": demo2.run_summary(systems, 6)}


def test_closing_report_counts_clean_results_and_lists_every_flagged_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """收尾报告：干净的结果有几个，带标记的逐个列出并解释；缺失的原因也都打印出来。
    The closing report: how many results are clean, every flagged one listed and explained; the
    reasons for what is missing are printed as well.
    """
    data = synthetic_results()
    demo2.print_table(data["systems"])
    demo2.accuracy_report(data["systems"], simulate=False)
    demo2.verdict_report(data)
    out = capsys.readouterr().out

    assert "verdict: 1 of 3 results are clean and 2 are flagged; 6 were requested." in out
    flagged = [line for line in out.splitlines() if line.lstrip().startswith("FLAGGED")]
    assert len(flagged) == 2
    assert "benzene_3.2nm" in flagged[0] and flagged[0].endswith("NPT  OFF: disturbed")
    assert "dhfr" in flagged[1] and flagged[1].endswith("NVT  run: missing_arm")
    # 只解释出现过的标记。 / Only the flags that occurred are explained.
    assert "[EN] disturbed: " in out and "[EN] missing_arm: " in out
    assert "[EN] noisy: " not in out and "[EN] clock_mismatch: " not in out
    # 没有数据的原因。 / Why data is missing.
    assert "skipped: build failed: synthetic" in out
    assert "NVT error: ON arm: Exception: synthetic" in out
    assert "NPT refusal: synthetic refusal" in out
    # ON 是 Prolate、OFF 是 PME，以及它们各自对参考值的力误差。
    # ON is Prolate and OFF is PME, with the force error of each against the reference.
    assert "ON (Prolate splitting) with OFF (PME) at the same nominal Ewald tolerance" in out
    assert "ON(Prolate) vs OFF(PME) 3.0e-02, ON(PME) vs OFF(PME) 5.0e-09" in out
    assert "vs reference: OFF 2.0e-02, ON(Prolate) 4.0e-02, ON(PME) 6.0e-02" in out
    assert "vs reference: not available (RuntimeError: synthetic failure)" in out

    data["quiet_wait_budget_exhausted"] = True
    demo2.verdict_report(data)
    assert "--max-total-wait-s" in capsys.readouterr().out


def test_table_names_the_group_wherever_it_changes(capsys: pytest.CaptureFixture[str]) -> None:
    """汇总表：组名打印在每一段同组体系的上方（默认顺序下是 reference、JACS、reference 三段）；
    被跳过的体系也归在它的组下面；没有 "group" 的旧记录不打印组名。
    The summary table: the name of a group is printed above every stretch of systems of that
    group (reference, JACS, reference in the default order); a skipped system is listed under
    its group as well; an old record without "group" gets no heading.
    """
    jacs, reference = "JACS / FEP+ benchmark set", "reference"
    clean = demo2.aggregate_run(clean_samples())
    systems = [
        {"spec": "benzene:3.2", "name": "benzene_3.2nm", "n_atoms": 3183, "group": reference},
        {"spec": "mcl1", "name": "mcl1", "n_atoms": 20303, "group": jacs},
        {"spec": "tyk2", "name": "tyk2", "n_atoms": 48940, "group": jacs},
        {"spec": "dhfr", "name": "dhfr", "group": reference, "skipped": "build failed: synthetic"},
        {"spec": "water_100k", "name": "water_100k", "n_atoms": 100002, "group": reference},
        {"spec": "old", "name": "old_record", "n_atoms": 10},
    ]
    for entry in systems:
        if "skipped" not in entry:
            entry["runs"] = {"npt": clean}
    demo2.print_table(systems)
    lines = capsys.readouterr().out.splitlines()
    assert demo2.group_heading(jacs) == "---- JACS / FEP+ benchmark set ----"
    headings = [line for line in lines if line.startswith("---- ")]
    assert headings == ["---- reference ----", "---- %s ----" % jacs, "---- reference ----"]

    def first_line_with(text: str) -> int:
        return next(k for k, line in enumerate(lines) if line.startswith(text))

    order = [
        first_line_with("---- reference ----"),
        first_line_with("benzene_3.2nm"),
        first_line_with("---- JACS"),
        first_line_with("mcl1"),
        first_line_with("tyk2"),
        len(lines) - 1 - lines[::-1].index("---- reference ----"),
        first_line_with("dhfr"),
        first_line_with("water_100k"),
        first_line_with("old_record"),
    ]
    assert order == sorted(order)
    assert lines[first_line_with("dhfr")].endswith("skipped: build failed: synthetic")


def test_only_flags_of_the_moment_lead_to_a_command_that_measures_again() -> None:
    """带标记的结果怎么办：带着 RECHECKABLE_FLAGS 里的标记（这里是 noisy 和 disturbed）的结果进入
    重测的命令；只带 missing_arm、clock_mismatch、quiet_check_unavailable 或 non_finite 的不进。
    What to do about a flagged result: a result carrying a flag of RECHECKABLE_FLAGS (noisy and
    disturbed here) enters the command that measures again; one whose only flags are
    missing_arm, clock_mismatch, quiet_check_unavailable or non_finite does not.
    """
    assert demo2.RECHECKABLE_FLAGS == (
        "disturbed",
        "unstable",
        "repeats_disagree",
        "noisy",
        "cpu_contention",
    )
    assert set(demo2.RECHECKABLE_FLAGS) < set(demo2.FLAG_MEANING)

    def flagged(arm: str, **change: Any) -> Record:
        samples = clean_samples()
        samples[arm][0] = measurement(samples[arm][0]["blocks_ns_per_day"], **change)
        return demo2.aggregate_run(samples)

    clean = demo2.aggregate_run(clean_samples())
    one_arm = demo2.aggregate_run({"off": clean_samples()["off"], "on": []})
    clocks = clean_samples()
    clocks["on"] = [measurement([500.0] * 3, clock_mhz=2000.0)]
    systems = [
        {"spec": "benzene:3.2", "runs": {"nvt": clean, "npt": flagged("off", spread_pct=21.0)}},
        {"spec": "mcl1", "runs": {"npt": clean}},
        {"spec": "tyk2", "runs": {"npt": flagged("on", disturbed=True)}},
        {"spec": "ptp1b", "runs": {"npt": one_arm}},
        {"spec": "jnk1", "runs": {"npt": demo2.aggregate_run(clocks)}},
        {"spec": "p38", "runs": {"npt": flagged("on", disturbed=None)}},
        {"spec": "bace", "runs": {"npt": flagged("off", finite=False)}},
        {"spec": "cdk2", "skipped": "build failed: synthetic"},
    ]
    assert systems[0]["runs"]["npt"]["flags"]["off"] == ["noisy"]
    assert systems[4]["runs"]["npt"]["notes"] == ["clock_mismatch"]
    assert systems[4]["runs"]["npt"]["clean"] is True
    assert demo2.recheck_targets(systems) == (["benzene:3.2", "tyk2"], ["npt"])
    assert demo2.recheck_targets(systems[1:2] + systems[3:]) == ([], [])
    # 两个系综都有带标记的结果时，系综按 nvt、npt 的顺序列出。
    # With flagged results under both ensembles, the ensembles are listed as nvt, npt.
    systems[0]["runs"]["nvt"] = flagged("on", stable=False)
    assert demo2.recheck_targets(systems) == (["benzene:3.2", "tyk2"], ["nvt", "npt"])

    # 消息里的命令：本次运行的全部选项，只把体系、系综和输出目录换掉。
    # The command of the message: every option of this run, with the systems, the ensembles and
    # the output directory replaced.
    args = demo2.build_parser().parse_args(["--repeats", "6"])
    json_path = os.path.join("some dir", "results", demo2.JSON_NAME)
    message = demo2.recheck_message(systems, args, False, json_path)
    assert message is not None
    zh, en = message
    assert "what to do about a flagged result" in en and "Once the machine is quiet" in en
    assert "带标记的结果怎么办" in zh and "noisy" in zh
    command = en.split("measure just those systems again: ")[1].split(" . The --out")[0]
    words = shlex.split(command)
    assert words[:4] == ["bash", "in_env.sh", "python", "demo2_md_on_off.py"]
    again = demo2.build_parser().parse_args(words[4:])
    assert again.systems == "benzene:3.2,tyk2" and again.ensembles == "nvt,npt"
    assert again.repeats == 6
    assert again.out == os.path.abspath(os.path.join("some dir", "results")) + "_recheck"
    # 除了这三项，重测用的选项和本次运行完全相同。
    # Apart from these three, the repeat has exactly the options of this run.
    same = dict(vars(args), systems=again.systems, ensembles=again.ensembles, out=again.out)
    assert vars(again) == same
    assert command in zh
    assert demo2.recheck_message(systems[1:2], args, False, json_path) is None


def test_report_of_a_finished_ensemble_repeats_the_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """一个系综测完时打印的那几行：带标记的结果附带一条说明，干净的没有。
    The lines printed when an ensemble is finished: a flagged result comes with a note, a clean
    one without.
    """
    runs = synthetic_results()["systems"][0]["runs"]
    demo2.report_ensemble("benzene_3.2nm", 3183, "nvt", runs["nvt"])
    assert "flagged" not in capsys.readouterr().out
    demo2.report_ensemble("benzene_3.2nm", 3183, "npt", runs["npt"])
    out = capsys.readouterr().out
    assert "this result is flagged (OFF: disturbed)" in out
    assert "Medians of the repeats: OFF 100.0, 100.0 / ON 500.0, 500.0 ns/day." in out


def test_a_record_without_a_verdict_is_never_called_clean() -> None:
    """没有 flags / clean 的记录（旧版本写的文件）不能显示成 clean。
    A record without flags / clean (a file written by an older version) must not read "clean".
    """
    assert demo2.flags_text({}) == "no verdict"
    assert demo2.flags_text({"clean": False, "flags": {"off": [], "on": [], "run": []}}) != "clean"
    assert demo2.flags_text({"clean": True, "flags": {"off": [], "on": [], "run": []}}) == "clean"


def test_progress_line_reports_the_quiet_check() -> None:
    """进度行写出安静检查的结论；没有结论时写 unavailable，而不是 quiet。
    The progress line states the outcome of the quiet check; without one it says unavailable, not
    quiet.
    """
    for disturbed, word in ((False, "quiet"), (True, "DISTURBED"), (None, "unavailable")):
        record = measurement([100.0, 101.0, 102.0], disturbed=disturbed)
        line = demo2.progress_line(3, 8, "nvt", "on", 2, record)
        assert line.endswith("quiet check: " + word)
        assert "[3/8] NVT ON  repeat 2" in line and "101.0 ns/day" in line


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
