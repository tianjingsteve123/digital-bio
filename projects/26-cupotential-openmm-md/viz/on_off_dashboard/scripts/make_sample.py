#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
make_sample.py -- 生成仪表盘的"合成样例数据" src/data/sample.json
                  Generate the dashboard's SYNTHETIC sample data set, src/data/sample.json
=============================================================================================================

[中文]
这里的每一个数字都是用固定随机种子编出来的，不是测量值：没有跑过任何模拟，也没有碰过 GPU。
它只有一个用途：在真实结果出来之前，让页面和现场演示有东西可画、可播放。文件的形状与
collect_results.py 的输出完全相同，只有 "source" 是 "sample"；页面一旦显示它，就会一直挂着"样例
数据，不是测量"的横幅。硬件名称故意写成一眼能看出是假的。为了让页面上"带标记的数字"的画法也有
东西可看，样例里故意放了一个带标记的 MD 测量（repeats_disagree）和一个受干扰、被排除在比较之外的
FEP 窗口。

**每一个数字、数字之间的每一种关系都是编的，没有一个取自或改自某次测量。** 这个文件要提交进
git，而 cuPotential 的许可（第 2.12 条）规定：未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的
性能、基准、精度或功能数据。所以样例不能是某次测量"改一改"的结果：速度、加速比、功耗、利用率、
温度、时钟、各项开销、自由能及其标准误、重叠、力和能量的误差，全都是编的，不取自任何一次运行；
自由能的符号和大小是随手取的。样例没有编的，只有运行之前就已经定下来的东西：数据文件里的原子数、
窗口数和 λ 表、demo 的默认设置和各项判定的阈值、数据集里的实验值，以及由设置决定的热力学状态
（恒温器的温度、水的密度和随之而来的体积）。修改这里的任何一个数字之后，新的数也必须是编的：
不从任何结果文件里取，也不拿结果文件里的数改一改。把样例和收集到的结果放在一起的文件（脚本和它的
输出）含有测量值，所以不进 git（第 2.12 条，见上）。

数字之间的关系同样是编的：哪个体系的加速比更高（排名是随手排的，和体系大小无关）、两种分解哪个
误差更小、哪条路径在第一次采样之前花得更多、哪一支的加速比更高，在样例里都是任意的，不反映任何
一次运行。

有意固定的方向是两个。第一，样例里 ON 的 ns/day 始终高于 OFF：这是 NVIDIA 公开的说法
（upstream/README.md 顶部的加速比图，那张图画的是 2.4 万到 40.9 万原子的六个体系的普通 MD）；
样例把同一个方向也用在更小的体系和 FEP 的两支上，这是样例自己的选择。第二，体系越大 ns/day
越低：这对任何 MD 程序都成立。

除此之外，下面列出的这些量在 ON 和 OFF 之间都没有固定的方向。它们在两条路径之间谁大谁小，由
一条和引擎、和体系大小都无关的任意规则逐个体系（FEP 部分逐支）决定：原子数除以一个奇数，余数是
偶数就把较大的值给 ON，是奇数就给 OFF（见 on_gets_larger）。每个量用自己的除数
（DIRECTION_MODULI）。这些量是：GPU 核心频率、整板功率、GPU 利用率、显存、对收敛参考的力误差。
它们的除数是这样挑的：demo2 的 11 个体系里每个方向出现的次数和它的反方向差不多，任何两个量都不
一起变；scripts/test_collect_results.py 对这五个量检查这两点（次数相当、互不相随）。demo1 里
计时段之前的那一段时间按同样的规则由它那一个体系的原子数决定，测试不检查它。

样例里仍然跟着引擎走的，是下面这几处。它们同样是编出来的数据的性质，不说明任何一次真实运行里
两条路径有什么不同：
  * gpu_summary 在每一份摘要里故意丢掉一个功率读数（为了让页面有缺口可画），而且只在 OFF 那条
    路径的摘要里丢。
  * 带标记的那一次 MD 测量在 OFF 上（FLAGGED_V3），受干扰的那一个 FEP 窗口在 ON 上（LEGS_V3）。
  * 整步 graph 的计数只有 ON 才有：MD 测量的 ON 带大于零的计数，FEP 的 ON 窗口带的是零。这是照
    公开的源码写的，不是照哪一次运行：upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/
    CudaLangevinMiddleKernel.cu 在 nv.NonbondedForce 处于 Custom 模式或带截断表达式时不启用整步
    graph（"Custom mode and attached cutoff expressions perform host-side parameter and
    long-range preparation. Keep their ordinary execution path."），而样例把 FEP 部分 ON 的力
    记成带截断表达式的（has_cutoff_expression）。
  * 精度块里 ON 的单点能量是 OFF 的能量乘以（1 + 一个编出来的正数），所以每个体系里它都在 OFF 的
    同一侧。
  * 由速度推出来的量跟着第一个方向走：较快的那条路径跑同样的步数用时更少，于是它的计时段往往
    更短、GPU 采样点往往更少、编出来的温度往往更低；它每瓦的 ns/day 更高。

两种形状（--shape）：
  v3（默认）  现在的 demo 写出的形状：demo2 的 11 个体系（JACS / FEP+ 基准集的八个蛋白和三个参照
              体系，只有 NPT，每个体系带 "group"，时钟不一致记成注记 run.notes）；demo1 的帧是 schema 2
              （一个蛋白的重原子，带原子名、残基和链，没有水，每条路径 60 帧），带收集器算的 C-alpha
              RMSD / RMSF；demo3 每一支一个块（复合物、溶剂，每一路共用一个 Context，带
              comparison.time_to_solution），外加结合自由能的汇总；"structures" 块（三个靶点的结构，其中
              一个是两条链；一个带杂化配体的结合口袋），走的是 collect_results.py 读真实文件的同一套函数。
              蛋白是编出来的 36 个残基：一段螺旋靠着一个 β 发夹，由一串主链二面角按理想键长键角搭出来；
              配体是编出来的一个类药分子，摆在蛋白表面。它们只是让画面有东西可画，不是任何真实体系的结构，
              更不是对接或测量出来的结合模式。
  v2          上一版的形状：五个小体系、NVT 和 NPT、水盒子里的苯环（schema 1）、苯 -> 甲苯一支、每个
              窗口一个 Context。collect_results.py 遇到旧版结果文件时页面走的就是这条路；留着它是为了
              让这条路一直有东西可测。

[English]
Every number here is made up from a fixed random seed. Nothing was simulated and no GPU was
touched. The file has one purpose: to give the page and its live demo something to draw and to
play before measurements exist. Its shape is exactly that of the output of collect_results.py
except that "source" is "sample"; whenever the page shows it, a persistent banner says: sample
data, not a measurement. The hardware names are written so that nobody can mistake them for
real ones. So that the page's treatment of flagged numbers has something to show, the sample
deliberately holds one flagged MD run (repeats_disagree) and one disturbed FEP window that the
comparison leaves out.

**Every number and every relation between numbers is invented; none is taken or adapted from a
measurement.** This file is committed to git, and under the cuPotential licence (section 2.12)
its performance, benchmark, accuracy or functionality data must not be distributed or disclosed
to third parties without NVIDIA's prior written permission. The sample must therefore not be a
measurement with the digits changed: rates, speedups, power, utilisation, temperatures, clocks,
set-up costs, free energies and their standard errors, overlaps, force and energy errors are
all invented and taken from no run; the sign and the size of the free energies are arbitrary.
What the sample does not invent is what is fixed before any run starts: the atom counts of the
data files, the window count and the lambda schedule, the default settings of the demos and the
limits of their verdicts, the experimental values of the dataset, and the thermodynamic state
the settings fix (the thermostat's temperature, the density of water and the volume that
follows). After changing any number here, the new number has to be invented as well: take none
from a result file and adapt none from one. Any file that sets the sample beside collected
results (a script and its output) holds measured values, so it is kept out of git (section
2.12, above).

The relations between the numbers are invented as well. Which system gains more (the ranking
is arbitrary and does not follow the size of the system), which of the two splittings has the
smaller error, which arm pays more before its first sample, which leg gains more: all of that
is arbitrary in the sample and reflects no run.

Two directions are fixed on purpose. First, ON runs more ns/day than OFF throughout the
sample: that is NVIDIA's own public statement (the speedup chart at the top of
upstream/README.md, which shows plain MD of six systems of 24k to 409k atoms); the sample
applies the same direction to its smaller systems and to the two FEP legs as its own choice.
Second, a larger system runs fewer ns/day, which is true of any MD code.

Beyond these two, none of the quantities named below has a fixed direction of ON against OFF.
For each of them, which arm has the larger value is decided per system (per leg in the FEP
part) by an arbitrary rule that has nothing to do with the engine or with the size of the
system: the remainder of the atom count by an odd number, where an even remainder gives the
larger value to ON and an odd one to OFF (on_gets_larger). Each quantity has its own divisor
(DIRECTION_MODULI). The quantities are the GPU core clock, the board power, the GPU
utilisation, the GPU memory and the force error against the converged reference. Their
divisors are picked so that over the eleven systems of demo2 each direction occurs about as
often as its opposite and no two quantities move together, and
scripts/test_collect_results.py holds the sample to both for these five (about as often, not
together). The span before the timed section of demo1 follows the same kind of rule for its
one system; the test does not look at it.

What still goes with the engine in the sample is listed here. These too are properties of
invented data and say nothing about how the two arms differ in any real run:
  * gpu_summary plants one dropped power reading per summary (so that the page has a gap to
    draw), and only in the summaries of the OFF arm.
  * The one flagged MD run sits on OFF (FLAGGED_V3) and the one disturbed FEP window on ON
    (LEGS_V3).
  * Whole-step-graph counters exist for ON only: the ON arm of an MD run carries counts above
    zero, the ON windows of the FEP part carry zeros. That is written after the public source,
    not after a run: upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/
    CudaLangevinMiddleKernel.cu does not enable the whole-step graph when an
    nv.NonbondedForce is in Custom mode or has a cutoff expression attached ("Custom mode and
    attached cutoff expressions perform host-side parameter and long-range preparation. Keep
    their ordinary execution path."), and the sample records the ON force of the FEP part as
    carrying one (has_cutoff_expression).
  * In the accuracy block the single-point energy of ON is that of OFF times one plus an
    invented positive fraction, so it lies on the same side of OFF's in every system.
  * What follows from the speed follows the first direction: the faster arm needs less time
    for the same steps, so it tends to have a shorter timed section, fewer GPU samples and a
    lower invented temperature, and its ns/day per watt is higher.

Two shapes (--shape):
  v3 (default)  what the demos write now: the 11 systems of demo2 (the eight proteins of the
                JACS / FEP+ benchmark set and three reference systems, NPT only, each with its
                "group", a clock mismatch recorded as a note in run.notes); frames of schema 2
                for demo1 (the heavy atoms of a protein with atom names, residues and chain, no
                water, 60 frames per arm) with the C-alpha RMSD / RMSF the collector computes;
                one demo3 block per leg (complex, solvent, one shared Context per arm, with
                comparison.time_to_solution) and the binding summary; the "structures" block
                (three targets, one of them with two chains, and a binding site with the hybrid
                ligand), made by the very functions collect_results.py reads real files with.
                The protein is an invented chain of 36 residues, a helix packed on a beta
                hairpin, built from a list of backbone torsion angles with ideal bond geometry;
                the ligand is an invented drug-like molecule set on the protein's surface. They
                give the screens something to draw and are not the structure of any real
                system, let alone a docked or measured binding mode.
  v2            the previous shape: five small systems, NVT and NPT, a benzene ring in a box of
                water (schema 1), one benzene -> toluene leg with one Context per window. It is
                the path the page takes for the result files of an older demo; it is kept so
                that this path always has something to be tested with.

运行 / run:    python3 scripts/make_sample.py                  # 重写 / rewrites src/data/sample.json
               python3 scripts/make_sample.py --shape v2 --out /tmp/sample_v2.json
"""

from __future__ import annotations

import argparse
import base64
import functools
import itertools
import json
import math
import random
import statistics
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import collect_results as cr  # noqa: E402  (the path line above has to come first)

DASHBOARD = Path(__file__).resolve().parent.parent
OUT = DASHBOARD / "src" / "data" / "sample.json"
SEED = 26
TIMESTEP_FS = 4.0
# 计时块的两个下限是样例自己的（编的），不是 demo2 的默认值：这样由它们决定的量（一个块有多少步、多长）
# 也是样例自己的。
# The two lower bounds of a timed block are the sample's own (invented), not demo2's defaults, so
# that what follows from them (the steps and the seconds of a block) is the sample's own as
# well.
BLOCK_STEPS = 2000  # 每个计时块至少这么多步 / a timed block has at least this many steps
MIN_BLOCK_SECONDS = 3.0  # 也至少这么长（--min-block-s）/ and lasts at least this long
N_BLOCKS = 8  # 每次重复固定的计时块数 / the fixed number of timed blocks per repeat
WARMUP_STEPS = 500
REPEATS = 4
ORDER = "off,on,on,off,off,on,on,off"  # 平衡顺序 / balanced order
FEP_PRODUCTION_PS = 500.0
FEP_SAMPLE_PS = 1.0
FEP_THERMAL_WARMUP_S = 10.0
DEMO1_PS = 200.0
DEMO1_REPORT_PS = 1.0
FRAMES_PER_ARM = 40
T0_UNIX = 946684800.0  # 2000-01-01T00:00:00Z：一眼能看出是假的 / visibly not a real date

QUIET_CHECK = {"utilization_limit_pct": 15.0, "samples": 4, "pause_s": 0.5}
FLAG_THRESHOLDS = {
    "repeats_disagree_pct": 10.0,
    "noisy_spread_pct": 10.0,
    "cpu_contention_ratio": 1.3,
    "clock_mismatch": 0.05,
}
# 样例里两条路径的核心频率相差多少（比例）：一条路径的频率比另一条低这么多，低的是哪一条由
# on_gets_larger("clock", 原子数) 决定。两个数都是编的：大的那个超过 clock_mismatch 的阈值，于是
# 那次测量带上注记；小的那个不到阈值，不带注记，只是为了让样例里没有一个频率比值恰好是 1。
# By how much the core clocks of the two arms differ in the sample, as a fraction: the clock of
# one arm is that much below the other's, and which arm it is follows
# on_gets_larger("clock", atoms). Both numbers are invented: the large one is beyond the
# clock_mismatch threshold, so the run carries the note; the small one is under it and raises no
# note, there only so that no clock ratio of the sample is exactly one.
CLOCK_DROP_NOTED = 0.33
CLOCK_DROP_UNNOTED = 0.02
# 样例里不带 clock_mismatch 注记的那个体系（v3）；其余的都带。
# The one system of the sample (v3) whose run carries no clock_mismatch note; all the others do.
UNNOTED_SYSTEM = "dhfr"

# 编出来的 GPU 读数（gpu_summary 用）：满载时的整板功率和利用率、空闲时的功率、空闲和满载时温度趋向的值。
# 全都是编的，没有一个是任何一块 GPU 的读数。IDLE_POWER_W 是空闲时功率取值的区间（瓦）；空闲时的
# 利用率不在这里，gpu_summary 直接把它写成 0。
# The invented GPU readings (used by gpu_summary): board power and utilisation under load, power
# when idle, and the temperatures the board tends to when idle and under load. All of them are
# invented and none is a reading of any GPU. IDLE_POWER_W is the range (W) the idle power is
# drawn from; the idle utilisation is not here, gpu_summary writes it as exactly 0.
# 满载时的功率和利用率各有两个值（大的、小的）：一个体系里哪条路径拿大的那个，由
# on_gets_larger("power" / "utilization", 原子数) 决定，和引擎无关。
# Power and utilisation under load come as two values each (the larger, the smaller): which arm of
# a system gets the larger one follows on_gets_larger("power" / "utilization", atoms), not the
# engine.
LOAD_POWER_W = (152.0, 131.0)
LOAD_UTILIZATION_PCT = (33.0, 26.0)
IDLE_POWER_W = (2.2, 4.4)
TEMPERATURE_C = {"start": 38.0, "idle": 36.0, "load": 51.0}
# 一个体系里显存占用较多的那条路径多占多少（MiB）：编的；是哪一条由
# on_gets_larger("memory", 原子数) 决定。
# How much more GPU memory (MiB) the arm with the larger footprint holds in a system: invented;
# which arm that is follows on_gets_larger("memory", atoms).
MEMORY_EXTRA_MIB = 140.0

# 方向规则。ON 和 OFF 之间，下面每个量谁大谁小，由原子数除以这里的除数所得的余数决定：余数是偶数，
# 较大的值给 ON；是奇数，给 OFF。规则和引擎、和体系大小都无关（它只看余数）。除数是挑出来的：
# demo2 的 11 个体系里，那里用到的五个量（"lead_in" 以外的）各有五六个体系是 ON 大、其余是 OFF 大，
# 其中任意两个量在五六个体系里同向、在其余体系里反向（test_collect_results.py 检查）。"lead_in" 是
# demo1 里计时段之前的那一段时间，只有一个体系用到，测试不检查它。
# The direction rules. Which arm, ON or OFF, has the larger value of each quantity below follows
# the remainder of the atom count by the divisor given here: an even remainder gives the larger
# value to ON, an odd one to OFF. The rule has nothing to do with the engine or with the size of
# the system (it looks at a remainder only). The divisors are picked: over the eleven systems of
# demo2 each of the five quantities demo2 uses (all but "lead_in") is larger with ON in five or
# six systems and with OFF in the others, and any two of them point the same way in five or six
# systems and opposite ways in the others (test_collect_results.py holds the sample to it).
# "lead_in" is the span before the timed section of demo1, used for one system only and not
# looked at by the test.
DIRECTION_MODULI = {
    "clock": 11,
    "power": 19,
    "utilization": 43,
    "memory": 5,
    "force_error": 45,
    "lead_in": 9,
}
# 旧形状（v2）的 FEP 那一支没有带原子数的表；方向规则用这个数（convolution 也用它）。
# The FEP leg of the older shape (v2) has no table with an atom count; the direction rules (and
# convolution) use this one.
FEP_V2_ATOMS = 3739


def on_gets_larger(quantity: str, atoms: int) -> bool:
    """方向规则：这个体系里 `quantity` 较大的值是不是给 ON（否则给 OFF）；只看原子数的余数。
    The direction rule: whether ON (else OFF) gets the larger value of `quantity` in the system
    with this atom count; it looks at a remainder of the atom count only."""
    return (atoms % DIRECTION_MODULI[quantity]) % 2 == 0


def larger_arm(quantity: str, atoms: int) -> str:
    """同一条规则，给出路径的名字（"on" 或 "off"）。 / The same rule as the name of the arm."""
    return "on" if on_gets_larger(quantity, atoms) else "off"


def clock_drop_of(engine: str, atoms: int, drop: float) -> float:
    """`drop` 落在哪条路径上：频率较低的那一条拿到它，另一条是 0。
    Where `drop` lands: the arm with the lower clock gets it, the other one gets 0."""
    return 0.0 if engine == larger_arm("clock", atoms) else drop


ENVIRONMENT: dict[str, Any] = {
    "date": "2000-01-01 00:00:00",
    "utc_offset": "+0000",
    "python": "3.12.16",
    "os": "Linux (sample data)",
    "openmm": "8.4.0",
    "openmm_git_revision": "0000000000000000000000000000000000000000",
    "plugin": "nv_openmm_plugin 0.3.5",
    "simulated": False,
    "platform": "CUDA",
    "precision": "mixed",
    "gpu": {
        "name": "SAMPLE GPU (synthetic, not measured)",
        "driver": "000.00",
        "memory_total_mib": 20000.0,
        "memory_used_mib": 512.0,
        "temperature_c": 37.0,
    },
    "gpu_clocks_locked": False,
    # 编的上限：样例里所有的核心频率都由它算出来，见 gpu_summary。
    # Invented limits: every core clock of the sample is computed from this one, see gpu_summary.
    "gpu_limits": {
        "power_limit_w": 190.0,
        "clock_max_graphics_mhz": 1087.0,
        "clock_max_memory_mhz": 5200.0,
    },
    "cpu": "SAMPLE CPU (synthetic, not measured)",
    "wsl": True,
    "loadavg_1m": 0.05,
    "cuda_runtime": {
        "nvrtc": "13.4.92",
        "cudart": "13.4.92",
        "cufft": "12.3.0",
        "nvJitLink": "13.4.92",
    },
    "packages": {
        "numpy": "2.5.5",
        "openfe": "1.13.0",
        "openmmtools": "0.26.0",
        "pymbar": "4.2.0",
        "openff-toolkit": "0.19.0",
    },
    "env_vars": {"CUDA_CACHE_DISABLE": "1"},
    "command": "make_sample.py",
    "code": {
        "cupo_common.py": "0000000000000000",
        "cupo_alchemy.py": "0000000000000000",
        "plot_on_off.py": "0000000000000000",
    },
    "quiet_check": dict(QUIET_CHECK, wait_budget_s=1800.0),
    "cuda_cache_disabled": True,
}

# (spec, name, description, atoms, OFF ns/day under NPT, NPT speedup, NVT speedup): all invented.
SYSTEMS: list[tuple[str, str, str, int, float, float, float]] = [
    (
        "benzene:3.2",
        "benzene-3.2",
        "benzene in TIP3P water, 3.2 nm cubic box",
        3183,
        900,
        1.9,
        2.4,
    ),
    ("benzene:4.5", "benzene-4.5", "benzene in TIP3P water, 4.5 nm cubic box", 8862, 760, 1.5, 1.7),
    ("dhfr", "dhfr", "DHFR in explicit water (OpenMM benchmark input)", 23558, 520, 2.1, 1.6),
    (
        "benzene:6.5",
        "benzene-6.5",
        "benzene in TIP3P water, 6.5 nm cubic box",
        26748,
        470,
        1.7,
        2.2,
    ),
    (
        "benzene:9.0",
        "benzene-9.0",
        "benzene in TIP3P water, 9.0 nm cubic box",
        71229,
        370,
        2.0,
        1.8,
    ),
]
# 样例里每个原子的势能（kJ/mol）：编的。
# The potential energy per atom of the sample (kJ/mol): invented.
ENERGY_PER_ATOM_KJ_MOL = -9.2

# 故意带标记的那个测量 / the one deliberately flagged run
FLAGGED = ("benzene-9.0", "npt", "off")

# 契约 v3：demo2 默认的 11 个体系，按默认的顺序；(spec, name, description, atoms, OFF ns/day (NPT),
# NPT speedup, group)。原子数是数据文件里的真实原子数；速度和加速比全是编的，不取自任何
# 一次运行。加速比的排名是随手排的：和体系大小无关（大小相邻的体系一高一低），不反映任何一次测量。
# 体系越大 ns/day 越低，这对任何 MD 程序、任何硬件都成立，所以这样定；ON 始终比 OFF 快，见文件头。
# Contract v3: the 11 default systems of demo2 in their default order; (spec, name, description,
# atoms, OFF ns/day under NPT, NPT speedup, group). The atom counts are those of the data files;
# every rate and speedup is invented and taken from no run. The ranking of the
# speedups is arbitrary: it does not follow the size of the system (neighbours in size go up
# and down) and reflects no measurement. That a larger system runs fewer ns/day holds for any
# MD code on any hardware and is fixed that way; ON is faster than OFF throughout, see the header.
JACS = "JACS / FEP+ benchmark set"
SYSTEMS_V3: list[tuple[str, str, str, int, float, float, str]] = [
    (
        "benzene:3.2",
        "benzene_3.2nm",
        "benzene (OpenFF 2.2.1, am1bcc charges) in TIP3P water, 3.2 nm cubic box",
        3183,
        410,
        1.71,
        "reference",
    ),
    ("mcl1", "mcl1", f"MCL1 ({JACS}) in TIP3P water, Amber14", 20303, 236, 1.59, JACS),
    ("thrombin", "thrombin", f"Thrombin ({JACS}) in TIP3P water, Amber14", 38106, 188, 1.52, JACS),
    ("tyk2", "tyk2", f"TYK2 ({JACS}) in TIP3P water, Amber14", 48940, 163, 1.68, JACS),
    ("ptp1b", "ptp1b", f"PTP1B ({JACS}) in TIP3P water, Amber14", 50415, 160, 1.83, JACS),
    ("jnk1", "jnk1", f"JNK1 ({JACS}) in TIP3P water, Amber14", 61471, 142, 1.97, JACS),
    ("p38", "p38", f"p38 ({JACS}) in TIP3P water, Amber14", 64242, 138, 1.55, JACS),
    ("bace", "bace", f"BACE ({JACS}) in TIP3P water, Amber14", 69983, 130, 1.76, JACS),
    ("cdk2", "cdk2", f"CDK2 ({JACS}) in TIP3P water, Amber14", 96009, 106, 1.88, JACS),
    (
        "dhfr",
        "dhfr",
        "DHFR in explicit water (OpenMM benchmark input)",
        23558,
        224,
        1.91,
        "reference",
    ),
    (
        "water_100k",
        "water_100k",
        "TIP3P water box of 100002 atoms (reference), Amber14",
        100002,
        103,
        1.62,
        "reference",
    ),
]
FLAGGED_V3 = ("bace", "npt", "off")
SHAPES = ("v3", "v2")


def environment(script: str) -> dict[str, Any]:
    """一个 demo 的环境块：命令行和代码指纹里带上脚本名。 / The environment block of one demo."""
    env = json.loads(json.dumps(ENVIRONMENT))
    env["command"] = f"{script}  # sample data: no run was made"
    env["code"][script] = "0000000000000000"
    return env


def percentile(values: list[float], q: float) -> float:
    """分位数（q 取 0-100，线性插值），与 cupo_common.percentile 相同。
    Percentile for q in 0..100 with linear interpolation, as cupo_common.percentile."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def gpu_summary(
    rng: random.Random,
    engine: str,
    seconds: float,
    memory_mib: float,
    idle_s: float,
    capped: float,
    clock_drop: float = 0.0,
    *,
    atoms: int,
) -> dict[str, Any]:
    """编一份带计时窗口的 GpuSampler.summary(window)（契约 A2），带 0.5 s 间隔的曲线。
    Invent one GpuSampler.summary(window) (contract A2) with its trace at 0.5 s.

    `atoms` 是体系的原子数：满载时的功率和利用率，这条路径拿大的那个值还是小的那个，由方向规则
    （on_gets_larger）按它决定，和 `engine` 是哪一个无关。
    `atoms` is the atom count of the system: whether this arm gets the larger or the smaller value
    of the power and of the utilisation under load follows the direction rule (on_gets_larger)
    for that count, not which engine `engine` is.

    前 idle_s 秒是建 Context、首次使用和预热，之后到结束是计时区间（timed_window_s）。`capped` 是
    计时区间内带限功率标志的样本所占的比例。`clock_drop` 再把核心频率按这个比例调低：这样样例里就有
    两条路径频率不同的测量（clock_mismatch 备注）可以展示。这里不表达任何原因：结果文件只记录频率和
    功率，不记录频率为什么不同。
    The first idle_s seconds are Context creation, first use and warm-up; from there to the end
    is the timed section (timed_window_s). `capped` is the share of the samples inside it that
    carry the power-cap flag. `clock_drop` lowers the clock by that fraction on top of it, so that
    the sample holds runs whose two arms ran at different clocks (the clock_mismatch note) for the
    page to show. No cause is meant by it: a result file records clocks and power, not why the
    clocks differ."""
    load_power = LOAD_POWER_W[0 if engine == larger_arm("power", atoms) else 1]
    load_util = LOAD_UTILIZATION_PCT[0 if engine == larger_arm("utilization", atoms) else 1]
    n_samples = max(8, int(seconds / 0.5))
    stride = max(1, math.ceil(n_samples / 120))
    t_s, util, power, temp = [], [], [], []
    temperature = TEMPERATURE_C["start"] + rng.uniform(-1, 1)
    dropped = 0
    for i in range(n_samples):
        t = i * 0.5
        loaded = t >= idle_s
        # 空闲时利用率正好是 0：样例的 GPU 在计时区间之外什么也不做 / idle is exactly 0 %: outside the timed section the sample's GPU does nothing
        u = load_util + rng.gauss(0, 1.2) if loaded else 0.0
        p: float | None = (load_power + rng.gauss(0, 2.0)) if loaded else rng.uniform(*IDLE_POWER_W)
        target = TEMPERATURE_C["load"] if loaded else TEMPERATURE_C["idle"]
        temperature += (target - temperature) * 0.035 + rng.gauss(0, 0.1)
        if engine == "off" and i == n_samples // 2:
            # 一个不可信的功耗读数被丢弃：页面要能画出缺口 / one implausible reading, dropped
            p, dropped = None, 1
        if i % stride == 0:
            t_s.append(round(t, 2))
            util.append(round(min(100.0, max(0.0, u)), 1))
            power.append(None if p is None else round(p, 2))
            temp.append(round(temperature, 1))
    under_load = max(0, sum(1 for i in range(n_samples) if i * 0.5 >= idle_s) - 1)
    clock_top = ENVIRONMENT["gpu_limits"]["clock_max_graphics_mhz"]
    # 编的频率：15 的倍数再加 7，由上面那个编的上限算出来。样例里的频率不是任何一次读数。
    # An invented clock: a multiple of 15 plus 7, computed from the invented limit above. No
    # clock of the sample is a reading of any GPU.
    clock_p50 = round(clock_top * (1.0 - 0.14 * capped - clock_drop) / 15.0) * 15.0 + 7.0
    return {
        "samples": n_samples,
        "timed_window_s": [round(idle_s, 3), round((n_samples - 1) * 0.5, 3)],
        "samples_under_load": under_load,
        "memory_used_mib_max": round(memory_mib, 1),
        "temperature_c_max": round(max(temp), 1),
        "temperature_c_p50": round(statistics.median(temp[len(temp) // 3 :]), 1),
        "power_w_p50": round(load_power + rng.uniform(-1.5, 1.5), 2),
        "power_w_p95": round(load_power + 5.5 + rng.uniform(-1, 1), 2),
        "power_samples_dropped": dropped,
        "utilization_pct_p50": round(load_util + rng.uniform(-1, 1), 1),
        "clock_mhz_p50": clock_p50,
        "clock_mhz_p05": clock_p50 - (90.0 if capped > 0 else 0.0),
        "clock_mhz_max": clock_top,
        "throttle_flags_under_load_hex": "0x4" if capped > 0 else "0x0",
        "throttle_flags_idle_hex": "0x0",
        "throttle_fraction_under_load": round(capped, 3),
        "throttled": capped >= 0.1,
        "trace": {"t_s": t_s, "utilization_pct": util, "power_w": power, "temperature_c": temp},
    }


def strip_trace(summary: dict[str, Any]) -> dict[str, Any]:
    """去掉曲线的摘要副本（契约 A2 的 strip_trace）。 / A copy of a summary without its trace (A2)."""
    return {key: value for key, value in summary.items() if key != "trace"}


def notes(engine: str, ensemble: str, context_seconds: float) -> dict[str, Any]:
    """编一份 make_sim 的 notes（契约 A5）。 / Invent the notes of make_sim (contract A5)."""
    out: dict[str, Any] = {
        "engine": engine,
        "ensemble": ensemble,
        "timestep_fs": TIMESTEP_FS,
        "com_removal_every_steps": 100,
        "precision": "mixed",
        "context_seconds": context_seconds,
        "setup_seconds": context_seconds,  # 旧读者用的同一个值 / the same value for older readers
    }
    if engine == "off":
        out.update(
            force="openmm.NonbondedForce (PME)",
            integrator="openmm.LangevinMiddleIntegrator",
            barostat="openmm.MonteCarloBarostat" if ensemble == "npt" else None,
            deterministic_forces=False,
        )
    else:
        out.update(
            force="nv.NonbondedForce (C2 Prolate splitting)",
            integrator="nv.LangevinMiddleIntegrator",
            barostat="nv.MonteCarloBarostat" if ensemble == "npt" else None,
        )
    return out


def convolution(rng: random.Random, atoms: int) -> dict[str, Any]:
    """编一行插件的 "convolution selection"（契约 A4）。 / Invent one parsed "convolution selection" line (A4)."""
    mesh = max(24, int(round((atoms / 97.0) ** (1 / 3) / 0.1 / 4.0)) * 4)
    pick = rng.choice([("cuFFT", "cuFFT", "compact"), ("compact", "cuFFT", "cuFFT")])
    return {
        "potential": pick[0],
        "energy": pick[1],
        "both": pick[2],
        "setup_ms": round(rng.uniform(210.0, 290.0), 1),
        "mesh": [mesh, mesh, mesh],
        "support": [6, 6, 6],
        "mode": "autotune",
    }


def quiet_check(quiet: bool | None = True, waited: float = 0.0) -> dict[str, Any]:
    """一次 wait_for_quiet_gpu 的结果（契约 A1）。 / One result of wait_for_quiet_gpu (contract A1)."""
    return {"quiet": quiet, "waited_s": waited, "foreign": None, "budget_left_s": 1800.0}


def host(rng: random.Random) -> dict[str, Any]:
    """一份 host_snapshot（契约 A1）。 / One host_snapshot (contract A1)."""
    canary = rng.uniform(11.0, 11.9)
    return {
        "loadavg_1m": round(rng.uniform(0.02, 0.09), 2),
        "cpu_canary_ms": round(canary, 2),
        "cpu_canary_ratio": round(canary / 11.0, 3),
    }


def arm(
    rng: random.Random,
    engine: str,
    ensemble: str,
    target_ns_day: float,
    atoms: int,
    clock: list[float],
    disagree: bool,
    clock_drop: float = 0.0,
) -> dict[str, Any]:
    """编一条路径的测量结果（契约 B 的 ARM，含逐次重复的 REPEAT）。
    Invent one arm of a measurement (ARM in part B of the contract, with its REPEAT list)."""
    # 样例里时钟被压低的程度只取决于体系的原子数（按下面那条任意规则），两条路径相同；clock_drop 是
    # 编出来的、这条路径的时钟频率在此之外再低多少（调用方按方向规则决定它落在哪条路径上）：它只是
    # 为了让样例里有一条 clock_mismatch 的备注。样例不说明原因，页面也不说。
    # In the sample, how far the clock is held down depends on the atom count of the system only
    # (through the arbitrary rule below) and is the same for both arms; clock_drop is an invented
    # amount by which this arm's clock is lower on top of it (the caller puts it on the arm the
    # direction rule names), there only so that the sample carries a clock_mismatch note. The
    # sample names no cause for it, and neither does the page.
    # 编的：带限功率标志的样本占多少，由原子数除以 5 和除以 7 的余数决定，也就是和体系大小无关的
    # 任意规则：前一个余数为 0 的体系一个也没有，其余的不到一半。
    # Invented: the share of samples with the power-cap flag follows the remainders of the atom
    # count by 5 and by 7, an arbitrary rule that has nothing to do with the size of the system:
    # none where the first remainder is 0, somewhat less than half everywhere else.
    capped = 0.0 if atoms % 5 == 0 else 0.42 + 0.06 * (atoms % 7) / 6.0
    positions = [i for i, name in enumerate(ORDER.split(",")) if name == engine]
    repeats: list[dict[str, Any]] = []
    for index in range(REPEATS):
        # 编的：计时块之间抖动的幅度（万分之几），不取自任何一次运行。
        # Invented: the size of the scatter between the timed blocks (a few parts in ten
        # thousand), taken from no run.
        drift = rng.gauss(0, 0.0003)
        if disagree and index == 2:
            drift -= 0.14  # 这一次重复慢了 14%：演示 repeats_disagree / one repeat 14 % slow: shows the flag
        blocks = [target_ns_day * (1 + drift + rng.gauss(0, 0.0004)) for _ in range(N_BLOCKS)]
        median = statistics.median(blocks)
        ms_per_step = 86.4 * TIMESTEP_FS / median
        block_steps = max(BLOCK_STEPS, math.ceil(MIN_BLOCK_SECONDS * 1000.0 / ms_per_step))
        # 编的：建 Context 和首次使用的秒数，两条路径取自同一个区间，和体系大小无关；哪条路径
        # 更长由随机数决定，不反映任何一次运行。
        # Invented: the seconds of Context creation and of the first use come from one band
        # for both arms and do not depend on the size of the system; which arm takes longer
        # is left to the random draw and reflects no run.
        context_s = 1.9 + 6.0 * rng.uniform(0, 0.2)
        first_use_s = 2.6 + 9.0 * rng.uniform(0, 0.15)
        warmup_s = WARMUP_STEPS * ms_per_step / 1000.0
        idle_s = round(context_s + first_use_s + warmup_s + block_steps * ms_per_step / 1000.0, 1)
        timed_s = N_BLOCKS * block_steps * ms_per_step / 1000.0
        gpu = gpu_summary(
            rng,
            engine,
            idle_s + timed_s,
            1150.0
            + atoms * 0.006
            + (MEMORY_EXTRA_MIB if engine == larger_arm("memory", atoms) else 0.0),
            idle_s,
            capped,
            clock_drop,
            atoms=atoms,
        )
        start = clock[0] + idle_s
        clock[0] += idle_s + timed_s + 6.0
        repeats.append(
            {
                "order_position": positions[index],
                "blocks_ns_per_day": [round(b, 3) for b in blocks],
                "block_steps": block_steps,
                "n_blocks": N_BLOCKS,
                "ns_per_day": median,
                "spread_pct": 100.0 * (max(blocks) - min(blocks)) / median,
                "stable": True,
                "finite": True,
                "disturbed": False,
                "gpu_quiet_check": {"before": quiet_check(), "after": quiet_check()},
                "host": host(rng),
                "context_seconds": round(context_s, 3),
                "first_use_seconds": round(first_use_s, 3),
                "warmup_seconds": round(warmup_s, 4),
                "probe_ms_per_step": round(ms_per_step * 1.02, 5),
                "calibration_block_seconds": round(block_steps * ms_per_step / 1000.0, 3),
                "timed_window_unix": [round(start, 3), round(start + timed_s, 3)],
                "gpu": gpu,
                "plugin_convolution": convolution(rng, atoms) if engine == "on" else None,
            }
        )
    pooled = [b for r in repeats for b in r["blocks_ns_per_day"]]
    median = statistics.median(pooled)
    per_repeat = [r["ns_per_day"] for r in repeats]
    typical = min(repeats, key=lambda r: abs(r["ns_per_day"] - median))
    n_blocks = len(pooled)
    kind = "min-max" if n_blocks < 40 else "p05-p95"
    context_s = statistics.median(r["context_seconds"] for r in repeats)
    out: dict[str, Any] = {
        "ns_per_day": median,
        "ns_per_day_low": min(pooled) if kind == "min-max" else percentile(pooled, 5),
        "ns_per_day_high": max(pooled) if kind == "min-max" else percentile(pooled, 95),
        "bounds_kind": kind,
        "ns_per_day_min": min(pooled),
        "ns_per_day_max": max(pooled),
        "ms_per_step": 86.4 * TIMESTEP_FS / median,
        "n_blocks": n_blocks,
        "n_repeats": REPEATS,
        "blocks_ns_per_day": pooled,
        "ns_per_day_per_repeat": [round(v, 3) for v in per_repeat],
        "repeats_disagreement_pct": 100.0
        * (max(per_repeat) - min(per_repeat))
        / statistics.median(per_repeat),
        "clock_mhz_p50_median": statistics.median(r["gpu"]["clock_mhz_p50"] for r in repeats),
        "power_w_p50_median": statistics.median(r["gpu"]["power_w_p50"] for r in repeats),
        "temperature_c_p50_median": statistics.median(
            r["gpu"]["temperature_c_p50"] for r in repeats
        ),
        "repeats": [dict(r, gpu=strip_trace(r["gpu"])) for r in repeats],
        "steps_timed": sum(r["block_steps"] * r["n_blocks"] for r in repeats),
        "stable": True,
        "finite": True,
        "disturbed_repeats": 0,
        "throttled_any": any(r["gpu"]["throttled"] for r in repeats),
        "gpu": typical["gpu"],
        "ns_per_day_per_gpu_board_watt": statistics.median(
            r["ns_per_day"] / r["gpu"]["power_w_p50"] for r in repeats
        ),
        "context_seconds": context_s,
        "first_use_seconds": statistics.median(r["first_use_seconds"] for r in repeats),
        "notes": notes(engine, ensemble, context_s),
        "plugin_convolution": typical["plugin_convolution"],
    }
    if engine == "on":
        # nv 积分器用到整步 graph 时，每次 step(n) 调用重新捕获一次，然后回放其余的步（executeSteps
        # 上方的注释："Graphs live for ONE step(n) call"，见
        # upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu）。
        # Where the nv integrator uses the whole-step graph, it captures it anew in every step(n)
        # call and replays it for the remaining steps ("Graphs live for ONE step(n) call", above
        # executeSteps in
        # upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu).
        calls = (
            N_BLOCKS + 3
        )  # 首次使用、预热、校准块、各计时块 / first use, warm-up, calibration, timed blocks
        out["wholeStepGraphCaptureCount"] = calls
        out["wholeStepGraphReplayCount"] = (
            WARMUP_STEPS + typical["block_steps"] * (N_BLOCKS + 1) - 2 * calls
        )
    return out


def run_record(off: dict[str, Any], on: dict[str, Any], with_notes: bool = False) -> dict[str, Any]:
    """把两条路径合成一次测量的记录（契约 B 的 runs[ensemble]）。
    Combine two arms into the record of one run (runs[ensemble] in part B).

    with_notes：现在的 demo2 把 clock_mismatch 记成"注记"（run.notes，不影响 clean），不再记成
    标记；旧版记在 flags["run"] 里。
    with_notes: the current demo2 records clock_mismatch as a note (run.notes, which leaves the
    run's "clean" untouched) and no longer as a flag; the older one put it into flags["run"]."""
    flags: dict[str, list[str]] = {"off": [], "on": [], "run": []}
    run_notes: list[str] = []
    for key, data in (("off", off), ("on", on)):
        per = data["ns_per_day_per_repeat"]
        disagreement = 100.0 * (max(per) - min(per)) / statistics.median(per)
        if disagreement > FLAG_THRESHOLDS["repeats_disagree_pct"]:
            flags[key].append("repeats_disagree")
        if any(r["spread_pct"] > FLAG_THRESHOLDS["noisy_spread_pct"] for r in data["repeats"]):
            flags[key].append("noisy")
    clock_ratio = on["gpu"]["clock_mhz_p50"] / off["gpu"]["clock_mhz_p50"]
    if abs(clock_ratio - 1.0) > FLAG_THRESHOLDS["clock_mismatch"]:
        (run_notes if with_notes else flags["run"]).append("clock_mismatch")
    per_repeat = [
        a / b
        for a, b in zip(on["ns_per_day_per_repeat"], off["ns_per_day_per_repeat"], strict=True)
    ]
    return {
        "off": off,
        "on": on,
        "speedup": on["ns_per_day"] / off["ns_per_day"],
        # 用相反的界做出来的包络，不是置信区间 / an envelope from opposite bounds, not a confidence interval
        "speedup_low": on["ns_per_day_low"] / off["ns_per_day_high"],
        "speedup_high": on["ns_per_day_high"] / off["ns_per_day_low"],
        "speedup_per_repeat": per_repeat,
        "speedup_per_repeat_min": min(per_repeat),
        "speedup_per_repeat_max": max(per_repeat),
        "clock_ratio_on_over_off": clock_ratio,
        "flags": flags,
        **({"notes": run_notes} if with_notes else {}),
        "clean": not any(flags.values()),
    }


def md_block(rng: random.Random, shape: str = "v2") -> dict[str, Any]:
    """编 demo2 的结果（契约 B；shape "v3" 时是 11 个体系、只有 NPT、每个体系带 "group"）。
    Invent the demo2 result (part B of the contract; with shape "v3" the 11 systems, NPT only,
    each with its "group")."""
    systems = []
    clock = [T0_UNIX + 600.0]
    v3 = shape == "v3"
    # (spec, name, description, atoms, OFF ns/day (NPT), {ensemble: speedup}, group)
    table: list[tuple[str, str, str, int, float, dict[str, float], str | None]] = (
        [(s, n, d, a, off, {"npt": gain}, group) for s, n, d, a, off, gain, group in SYSTEMS_V3]
        if v3
        else [
            (s, n, d, a, off, {"nvt": nvt, "npt": npt}, None)
            for s, n, d, a, off, npt, nvt in SYSTEMS
        ]
    )
    ensembles = ["npt"] if v3 else ["nvt", "npt"]
    flagged_run = FLAGGED_V3 if v3 else FLAGGED
    for spec, name, description, atoms, off_npt, gains, group in table:
        edge = round((atoms / 97.0) ** (1 / 3), 4)
        entry: dict[str, Any] = {
            "spec": spec,
            "name": name,
            **({"group": group} if group else {}),
            "description": description,
            "n_atoms": atoms,
            "start": {
                "ensemble": "npt",
                "equil_steps": 10000,
                "prepare_seconds": round(41 + atoms / 1500, 2),
                "box_nm": [edge, edge, edge],
                "potential_energy_kj_mol": round(ENERGY_PER_ATOM_KJ_MOL * atoms, 1),
            },
            "accuracy": {},
            "runs": {},
        }
        e_off = ENERGY_PER_ATOM_KJ_MOL * atoms
        measured: dict[str, tuple[float, float]] = {}
        # 编的：两种分解的误差取同一个数量级、同一个区间，哪一个更大由随机数决定；数值不取自
        # 任何一次运行。
        # Invented: the errors of the two splittings share one decade and one band, and which
        # of the two is larger is left to the random draw; the values are taken from no run.
        for method, e_rel, f_rel in (("prolate", 3.1e-4, 4.2e-5), ("pme", 3.1e-4, 4.2e-5)):
            rel = e_rel * rng.uniform(0.7, 1.4)
            rmse = f_rel * rng.uniform(0.7, 1.4)
            measured[method] = (rel, rmse)
            entry["accuracy"][method] = {
                "rel_energy_diff": rel,
                "rel_force_rmse": rmse,
                "energy_on_kj_mol": e_off * (1 + rel),
                "energy_off_kj_mol": e_off,
            }
        # 三个引擎各自对同一个收敛参考（原版 PME、容差 1e-6、双精度）的误差。全是编的，不取自
        # 任何一次运行。力误差：ON 的两种分解和 OFF 相差一个编出来的倍数；它们在 OFF 之下还是之上，
        # 由方向规则逐个体系决定（on_gets_larger("force_error", 原子数)），两种分解彼此谁大谁小
        # 由随机数决定。能量差：三个引擎取自同一个区间，谁大谁小由随机数决定。
        # Each of the three engines against one converged reference (stock PME, tolerance 1e-6,
        # double). All invented and taken from no run. The force error: both splittings of ON
        # differ from OFF by an invented factor; whether they lie below OFF or above it follows
        # the direction rule per system (on_gets_larger("force_error", atoms)), and which of the
        # two splittings is the smaller is left to the random draw. The energy difference: the
        # three engines draw from one band, and which is the larger is left to the random draw.
        off_error = 3.4e-3 * rng.uniform(0.9, 1.1)
        factors = (rng.uniform(0.55, 0.97), rng.uniform(0.55, 0.97))
        if on_gets_larger("force_error", atoms):
            factors = (1.0 / factors[0], 1.0 / factors[1])
        entry["accuracy"]["reference"] = {
            "description": "stock PME, Ewald tolerance 1e-6, double precision",
            "off_rel_force_rmse": off_error,
            "on_prolate_rel_force_rmse": off_error * factors[0],
            "on_pme_rel_force_rmse": off_error * factors[1],
            "off_rel_energy_diff": 2.6e-4 * rng.uniform(0.8, 1.2),
            "on_prolate_rel_energy_diff": 2.6e-4 * rng.uniform(0.8, 1.2),
            "on_pme_rel_energy_diff": 2.6e-4 * rng.uniform(0.8, 1.2),
        }
        for ensemble in ensembles:
            off_target = off_npt * (1.04 if ensemble == "nvt" else 1.0)
            gain = gains[ensemble]
            flagged = (name, ensemble)
            # v3：除了 UNNOTED_SYSTEM 这一个体系，两条路径的时钟都相差一大截；低的是哪一条，由方向
            # 规则逐个体系决定（clock_drop_of）。这个差是编的，放在这里只是为了让样例里有
            # clock_mismatch 的注记可以展示（超过 FLAG_THRESHOLDS["clock_mismatch"] 就记注记），
            # 也有一个不带注记的测量。
            # v3: in every system but UNNOTED_SYSTEM the clocks of the two arms are well apart;
            # which arm has the lower one follows the direction rule per system (clock_drop_of).
            # The difference is invented, there so that the sample carries the clock_mismatch note
            # for the page to show (beyond FLAG_THRESHOLDS["clock_mismatch"] a note is recorded),
            # and one run without it.
            drop = (
                (CLOCK_DROP_UNNOTED if name == UNNOTED_SYSTEM else CLOCK_DROP_NOTED) if v3 else 0.0
            )
            off = arm(
                rng,
                "off",
                ensemble,
                off_target,
                atoms,
                clock,
                flagged + ("off",) == flagged_run,
                clock_drop_of("off", atoms, drop),
            )
            on = arm(
                rng,
                "on",
                ensemble,
                off_target * gain,
                atoms,
                clock,
                False,
                clock_drop_of("on", atoms, drop),
            )
            entry["runs"][ensemble] = run_record(off, on, with_notes=v3)
        systems.append(entry)
    runs = [run for s in systems for run in s["runs"].values()]
    return {
        "kind": "md_on_off",
        "environment": environment("demo2_md_on_off.py"),
        "settings": {
            "timestep_fs": TIMESTEP_FS,
            "cutoff_nm": 0.9,
            "ewald_tolerance": 5e-4,
            "hydrogen_mass_amu": 1.5,
            "temperature_k": 300.0,
            "friction_per_ps": 1.0,
            "pressure_bar": 1.0,
            "barostat_frequency": 25,
            "constraint_tolerance": 1e-5,
            "com_removal_every_steps": 100,
            "warmup_steps": WARMUP_STEPS,
            "block_steps": BLOCK_STEPS,
            "n_blocks": N_BLOCKS,
            "min_blocks": N_BLOCKS,
            "max_blocks": N_BLOCKS,
            "min_block_seconds": MIN_BLOCK_SECONDS,
            "block_tolerance": 0.05,
            "repeats": REPEATS,
            "order": ORDER,
            "wait_quiet_s": 900.0,
            "max_total_wait_s": 1800.0,
            "disturbed_retries": 2,
            "flag_thresholds": FLAG_THRESHOLDS,
            "quiet_check": QUIET_CHECK,
            "statistic": "ns_per_day = median over the pooled timed blocks of all repeats of an arm; "
            "low / high = the bounds named by bounds_kind over the same pool",
            "reproduce": "bash in_env.sh python demo2_md_on_off.py --repeats 4 --min-blocks 8 "
            f"--min-block-s {MIN_BLOCK_SECONDS:g} --wait-quiet-s 900 --max-total-wait-s 1800   "
            "# sample data: no run was made",
            "stock_deterministic_forces": False,
            "start": "minimised and equilibrated on stock OpenMM (NPT, 2 fs), shared by both arms",
            "system_specs": [spec for spec, *_ in table],
            "ensembles": ensembles,
            "quick": False,
        },
        "systems": systems,
        "summary": {
            "n_requested": len(systems),
            "n_runs": len(runs),
            "n_clean": sum(1 for run in runs if run["clean"]),
            "n_flagged": sum(1 for run in runs if not run["clean"]),
        },
        "quiet_wait_budget_exhausted": False,
    }


def block_sem(values: list[float], n_blocks: int = 5) -> float:
    """n_blocks 个块均值的标准误（demo1 对后半段的做法）。 / Standard error from n_blocks block means."""
    size = len(values) // n_blocks
    means = [statistics.fmean(values[i * size : (i + 1) * size]) for i in range(n_blocks)]
    return statistics.stdev(means) / n_blocks**0.5


def md_validation_block(rng: random.Random, shape: str = "v2") -> dict[str, Any]:
    """编 demo1 的结果和两条时间序列（契约 C；shape "v3" 时是一个蛋白体系的大小和速度）。
    Invent the demo1 result and its two time series (part C; with shape "v3" at the size and the
    rates of a protein system)."""
    v3 = shape == "v3"
    atoms, ps, report_ps = (48940 if v3 else 3183), DEMO1_PS, DEMO1_REPORT_PS
    mass_amu, n_rows = atoms * 6.02, int(ps / report_ps)
    steps_per_interval = int(report_ps * 1000 / TIMESTEP_FS)
    results: dict[str, Any] = {}
    series: dict[str, Any] = {}
    start = T0_UNIX + 60.0
    # 编的速度：v3 的和 SYSTEMS_V3 里 tyk2 那一行是一个量级 / invented rates: for v3 of the order of the tyk2 row of SYSTEMS_V3
    rates_ns_day = (165.0, 283.0) if v3 else (800.0, 2900.0)
    # 势能：每原子的势能乘原子数，再加有相关性的涨落（幅度也是编的）
    # the potential energy: the energy per atom times the atom count, plus correlated fluctuations of an invented size
    u_mean, u_noise = ENERGY_PER_ATOM_KJ_MOL * atoms, (170.0 if v3 else 95.0)
    for engine, ns_day, t_mean, rho_mean in (
        ("off", rates_ns_day[0], 300.12, 0.9950),
        ("on", rates_ns_day[1], 300.31, 0.9946),
    ):
        cols: dict[str, list[float]] = {
            k: []
            for k in ("time_ps", "temperature_k", "potential_kj_mol", "volume_nm3", "density_g_ml")
        }
        t_dev = rho_dev = u_dev = 0.0
        for i in range(n_rows):
            t_dev = 0.55 * t_dev + rng.gauss(0, 4.6)  # 有相关性的涨落 / correlated fluctuations
            rho_dev = 0.80 * rho_dev + rng.gauss(0, 0.0031)
            u_dev = 0.70 * u_dev + rng.gauss(0, u_noise)
            rho = rho_mean + rho_dev
            cols["time_ps"].append(round((i + 1) * report_ps, 3))
            cols["temperature_k"].append(round(t_mean + t_dev, 6))
            cols["potential_kj_mol"].append(round(u_mean + u_dev, 6))
            cols["volume_nm3"].append(round(mass_amu * 1.66053907e-3 / rho, 6))
            cols["density_g_ml"].append(round(rho, 6))
        half = n_rows // 2

        def mean_sem(key: str) -> dict[str, Any]:
            values = cols[key][half:]
            return {
                "mean": statistics.fmean(values),
                "sem_naive": statistics.stdev(values) / len(values) ** 0.5,
                "sem_block": block_sem(values),
                "n_blocks": 5,
            }

        # 每个报告间隔的 ms/step（含一次能量读取）：200 个间隔，所以是真正的分位数。
        # ms per step of every report interval (one energy read-out included): 200 of them, so
        # these are real percentiles.
        base_ms = 86.4 * TIMESTEP_FS / ns_day
        intervals = [base_ms * (1 + abs(rng.gauss(0, 0.012))) for _ in range(n_rows)]
        rates = [86.4 * TIMESTEP_FS / ms for ms in intervals]
        wall = sum(ms * steps_per_interval for ms in intervals) / 1000.0
        steps = int(ps * 1000 / TIMESTEP_FS)
        # 计时段之前的那一段（秒）：两个编出来的值，长的那个给哪条路径由方向规则决定。
        # The span before the timed section (seconds): two invented values, and which arm gets
        # the longer one follows the direction rule.
        idle_s = 9.8 if engine == larger_arm("lead_in", atoms) else 6.4
        results[engine] = {
            "steps": steps,
            "wall_seconds": wall,
            "ns_per_day_including_reporting": steps * TIMESTEP_FS * 1e-6 / wall * 86400.0,
            "ns_per_day_p50": statistics.median(rates),
            "ns_per_day_p05": percentile(rates, 5),
            "ns_per_day_p95": percentile(rates, 95),
            "interval_ms_per_step": [round(ms, 6) for ms in intervals],
            "timed_window_unix": [round(start + idle_s, 3), round(start + idle_s + wall, 3)],
            "temperature_k": mean_sem("temperature_k"),
            "density_g_ml": mean_sem("density_g_ml"),
            "potential_kj_mol": mean_sem("potential_kj_mol"),
            "samples": n_rows - half,
            "gpu": gpu_summary(
                rng,
                engine,
                wall + idle_s,
                1150.0 + atoms * 0.006,
                idle_s,
                0.0,
                clock_drop_of(engine, atoms, CLOCK_DROP_UNNOTED if v3 else 0.0),
                atoms=atoms,
            ),
            "disturbed": False,  # 运行前后 GPU 都是空闲的 / the GPU was quiet before and after the run
            "csv": "demo1_%s.csv" % engine,
        }
        start += idle_s + wall + 8.0
        series[engine] = dict(cols, rows_in_file=n_rows, stride=1, file="demo1_%s.csv" % engine)

    def difference(key: str) -> tuple[float, float]:
        off, on = results["off"][key], results["on"][key]
        delta = on["mean"] - off["mean"]
        return delta, delta / math.hypot(on["sem_block"], off["sem_block"])

    d_t, s_t = difference("temperature_k")
    d_rho, s_rho = difference("density_g_ml")
    # the box of the solvated system, by the rule md_block uses (the frames carry the chain alone, in a box of their own)
    box = round((atoms / 97.0) ** (1 / 3), 4) if v3 else 3.2
    return {
        "environment": environment("demo1_simple_md.py"),
        "system": "TYK2 (JACS / FEP+ benchmark set) in TIP3P water, Amber14 "
        "(sample data: the frames are an invented chain, not this protein)"
        if v3
        else "benzene in TIP3P water, 3.2 nm cubic box",
        "n_atoms": atoms,
        "ensemble": "npt",
        "start": {
            "ensemble": "npt",
            "equil_steps": 10000,
            "prepare_seconds": round(41 + atoms / 1500, 2),
            "box_nm": [box, box, box],
            "potential_energy_kj_mol": round(ENERGY_PER_ATOM_KJ_MOL * atoms, 1),
        },
        "settings": {
            "ps": ps,
            "report_ps": report_ps,
            "timestep_fs": TIMESTEP_FS,
            "com_removal_every_steps": 100,
            **({"system_spec": "tyk2", "frame_limit": PROTEIN_FRAMES} if v3 else {}),
            "reproduce": "bash in_env.sh python demo1_simple_md.py --ps 200 --report-ps 1   "
            "# sample data: no run was made",
        },
        "results": results,
        "comparison": {
            "temperature_diff_k": d_t,
            "temperature_diff_sigma": s_t,
            "density_diff_g_ml": d_rho,
            "density_diff_sigma": s_rho,
            "speed_ratio": results["on"]["ns_per_day_p50"] / results["off"]["ns_per_day_p50"],
            "speed_ratio_note": "one run per arm; demo2 is the benchmark",
        },
        "series": series,
    }


# ---- demo1_frames.json：给现场演示用的帧 / the frames for the live demo ---------------------------


def ring(center: list[float], radius: float, phase: float = 0.0) -> list[list[float]]:
    """xy 平面上以 center 为心的正六边形顶点。 / The corners of a regular hexagon in the xy plane."""
    return [
        [
            center[0] + radius * math.cos(phase + k * math.pi / 3),
            center[1] + radius * math.sin(phase + k * math.pi / 3),
            center[2],
        ]
        for k in range(6)
    ]


def rotate(point: list[float], center: list[float], yaw: float, pitch: float) -> list[float]:
    """绕 center 先绕 x 轴转 pitch、再绕 z 轴转 yaw。 / Rotate about `center`: pitch about x, then yaw about z."""
    x, y, z = (point[i] - center[i] for i in range(3))
    y, z = y * math.cos(pitch) - z * math.sin(pitch), y * math.sin(pitch) + z * math.cos(pitch)
    x, y = x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw)
    return [center[0] + x, center[1] + y, center[2] + z]


def frames_block() -> dict[str, Any]:
    """编 demo1_frames.json（契约 C）：盒子正中一个苯环，周围是水的氧原子，两条路径各一段平滑的运动。
    Invent demo1_frames.json (part C): a benzene ring in the middle of the box, water oxygens
    around it, and one smooth motion per arm.

    两条路径从同一个起始构型出发（真实运行里也是），之后各走各的：运动是几条正弦曲线加一个缓慢
    的漂移，周期和相位来自各自的随机数流。坐标按契约量化成 int16（值 / 32767 x 盒长）。
    Both arms leave from one start configuration (as in a real run) and then go their own way:
    the motion is a few sinusoids plus a slow drift, with periods and phases from each arm's own
    random stream. Coordinates are quantised to int16 as the contract says (value / 32767 x box)."""
    box = 3.2
    center = [box / 2] * 3
    rng = random.Random(SEED * 1000 + 1)
    carbons = ring(center, 0.1395)
    hydrogens = ring(center, 0.2475)
    solute = [rotate(p, center, 0.4, 0.9) for p in carbons + hydrogens]
    bonds = [[k, (k + 1) % 6] for k in range(6)] + [[k, 6 + k] for k in range(6)]
    # 水的氧原子：抖动过的格点，避开苯环周围，随机去掉多余的，凑成 (3183 - 12) / 3 个。
    # Water oxygens: a jittered lattice that avoids the ring, thinned at random to (3183 - 12) / 3.
    n_side, n_water = 11, (3183 - 12) // 3
    spacing = box / n_side
    sites = []
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                p = [(v + 0.5) * spacing + rng.uniform(-0.09, 0.09) for v in (i, j, k)]
                if math.dist(p, center) > 0.46:
                    sites.append(p)
    rng.shuffle(sites)
    waters = sites[:n_water]
    times = [
        round(1.0 + (DEMO1_PS - 1.0) * i / (FRAMES_PER_ARM - 1), 3) for i in range(FRAMES_PER_ARM)
    ]

    def arm_frames(seed: int) -> dict[str, Any]:
        arm_rng = random.Random(seed)
        # 每个氧原子：每个方向两条正弦加一个漂移速度；t = 0 时位移为零。
        # Per oxygen and axis: two sinusoids and a drift velocity; the displacement is zero at t = 0.
        motion = [
            [
                (
                    arm_rng.uniform(0.05, 0.16),
                    2 * math.pi / arm_rng.uniform(25.0, 70.0),
                    arm_rng.uniform(0.02, 0.07),
                    2 * math.pi / arm_rng.uniform(6.0, 14.0),
                    arm_rng.uniform(0, 2 * math.pi),
                    arm_rng.gauss(0, 0.0022),
                )
                for _ in range(3)
            ]
            for _ in waters
        ]
        tumble = (arm_rng.uniform(0.004, 0.007), arm_rng.uniform(0.002, 0.004))
        packed = bytearray()
        boxes = []
        for t in times:
            length = box * (1 + 0.0012 * math.sin(2 * math.pi * t / 37.0 + seed))
            boxes.append([round(length, 4)] * 3)
            positions = [
                rotate(p, center, tumble[0] * t, tumble[1] * t * math.sin(t / 40.0)) for p in solute
            ]
            for p0, axes in zip(waters, motion, strict=True):
                positions.append(
                    [
                        p0[d]
                        + a1 * (math.sin(w1 * t + ph) - math.sin(ph))
                        + a2 * (math.sin(w2 * t + 2 * ph) - math.sin(2 * ph))
                        + v * t
                        for d, (a1, w1, a2, w2, ph, v) in enumerate(axes)
                    ]
                )
            for p in positions:
                for d in range(3):
                    fraction = (p[d] / box) % 1.0  # 卷回盒子里 / wrapped into the box
                    packed += struct.pack("<h", min(32767, int(round(fraction * 32767))))
        return {
            "n_frames": len(times),
            "n_atoms": len(solute) + len(waters),
            "time_ps": times,
            "box_nm": boxes,
            "encoding": "int16le-base64; coordinate = value / 32767 x box length; "
            "solute centred in the box, positions wrapped into the box",
            "xyz": base64.b64encode(bytes(packed)).decode("ascii"),
        }

    return {
        "schema": 1,
        "selection": "solute atoms and water oxygens",
        "atoms": {
            "element": ["C"] * 6 + ["H"] * 6 + ["O"] * n_water,
            "solute": [True] * 12 + [False] * n_water,
        },
        "bonds_solute": bonds,
        "arms": {"off": arm_frames(SEED * 1000 + 2), "on": arm_frames(SEED * 1000 + 3)},
    }


# ---- demo3 ------------------------------------------------------------------------------------


def ligand_block() -> dict[str, Any]:
    """编 demo3 的配体块（契约 D）：苯 -> 甲苯的杂化拓扑，11 个 core 原子、1 个只属于旧态的 H、
    4 个只属于新态的原子（甲基）。
    Invent demo3's ligand block (part D): the hybrid topology of benzene -> toluene with 11 core
    atoms, one hydrogen unique to the old state and the four atoms (a methyl group) unique to
    the new one."""
    center = [1.671, 1.712, 1.644]
    carbons = ring(center, 0.1395)
    hydrogens = ring(center, 0.2475)
    out_x = [
        math.cos(0.0),
        math.sin(0.0),
        0.0,
    ]  # 环上 0 号碳的径向 / radial direction at ring carbon 0
    methyl_c = [center[i] + (0.1395 + 0.151) * out_x[i] for i in range(3)]
    methyl_h = []
    for k in range(3):
        angle = 2 * math.pi * k / 3 + 0.5
        methyl_h.append(
            [
                methyl_c[0] + 0.036,
                methyl_c[1] + 0.103 * math.cos(angle),
                methyl_c[2] + 0.103 * math.sin(angle),
            ]
        )
    raw: list[tuple[str, str, list[float]]] = (
        [("C", "core", p) for p in carbons]
        + [("H", "core", hydrogens[k]) for k in range(1, 6)]
        + [("H", "unique_old", hydrogens[0])]
        + [("C", "unique_new", methyl_c)]
        + [("H", "unique_new", p) for p in methyl_h]
    )
    atoms = [
        {
            "element": element,
            "role": role,
            "xyz_nm": [round(v, 4) for v in rotate(p, center, 0.35, 0.6)],
        }
        for element, role, p in raw
    ]
    bonds = (
        [[k, (k + 1) % 6] for k in range(6)]
        + [[k, 5 + k] for k in range(1, 6)]  # 环上的 C-H / the ring's C-H bonds
        + [[0, 11], [0, 12], [12, 13], [12, 14], [12, 15]]
    )
    return {"atoms": atoms, "bonds": bonds}


# 编出来的 FEP 统计量的形状，和数字一样是编的：相邻窗口的重叠很窄（只有紧挨着的两个窗口有重叠，
# 再远就是 0），统计低效因子很大（去相关的样本很少），自由能误差在第一个窗口就到了终值的八成多。
# The shapes of the invented FEP statistics are made up like the numbers: the overlap is
# narrow (only the two windows next to a window overlap with it, anything further is 0), the
# statistical inefficiency is large (few decorrelated samples), and the error of the free energy
# reaches more than four fifths of its final value at the first window.
OVERLAP_WIDTH = 0.42  # in windows: the width of the Gaussian the overlap matrix is drawn from
INEFFICIENCY = (8.4, 12.5)  # the range the statistical inefficiency of a window is drawn from


def profile_error(ddg_final: float, state: int, n_states: int) -> float:
    """样例里自由能曲线在第 state 个状态处的标准误：0 处是 0，之后从终值的 0.82 线性涨到终值。
    The standard error of the sample's free-energy profile at a state: zero at state 0, then
    rising linearly from 0.82 of the final value to the final value."""
    if state == 0:
        return 0.0
    return ddg_final * (0.82 + 0.18 * state / (n_states - 1))


def fep_engine(
    rng: random.Random,
    engine: str,
    lambdas: list[float],
    dg_final: float,
    clock: list[float],
    ddg_final: float | None = None,
) -> dict[str, Any]:
    """编 demo3 一条路径的结果（契约 D 的 E）。 / Invent one arm of demo3 (E in part D of the contract).

    dg_final 是这一支的 ΔG，ddg_final 是它的标准误（不给时用旧形状的两个值）；自由能曲线、它的误差和
    正向 / 反向收敛曲线都由这两个数算出来，所以它们彼此一致。
    dg_final is the dG of the leg and ddg_final its standard error (the two values of the older
    shape when not given); the free-energy profile, its error and the forward / reverse
    convergence curves are all computed from these two, so that they agree with each other."""
    n = len(lambdas)
    # 编出来的量：动力学速度、一遍能量重算的毫秒数，以及每个窗口启动的各个部分。两条路径的
    # 各个部分谁长谁短是随手取的，不反映任何一次运行。
    # Invented quantities: speed of the dynamics, milliseconds per energy sweep, and the parts of
    # a window's set-up. Which arm is the longer one in which part is arbitrary and reflects
    # no run.
    ns_day, sweep_ms = (700.0, 3.0) if engine == "off" else (1150.0, 4.0)
    context, first_use, warmup = (2.2, 3.4, 0.2) if engine == "off" else (2.9, 2.8, 0.1)
    n_samples = int(round(FEP_PRODUCTION_PS / FEP_SAMPLE_PS))
    sample_steps = int(FEP_SAMPLE_PS * 1000 / TIMESTEP_FS)
    windows = []
    for index, lam in enumerate(lambdas):
        disturbed = (engine, index) == ("on", 7)  # 一个受干扰的窗口 / the one disturbed window
        speed = ns_day * (1 + rng.gauss(0, 0.012)) * (0.86 if disturbed else 1.0)
        base_ms = 86.4 * TIMESTEP_FS / speed
        chunks = [base_ms * (1 + abs(rng.gauss(0, 0.015))) for _ in range(n_samples)]
        dynamics_s = sum(ms * sample_steps for ms in chunks) / 1000.0
        energy_ms = sweep_ms * (1 + rng.gauss(0, 0.02))
        parts = {
            "context_s": context * (1 + rng.gauss(0, 0.04)),
            "first_use_s": first_use * (1 + rng.gauss(0, 0.05)),
            "warmup_s": warmup * (1 + rng.gauss(0, 0.05)),
            "thermal_warmup_s": FEP_THERMAL_WARMUP_S + rng.uniform(0.0, 0.05),
            "first_sweep_s": energy_ms / 1000.0 * (2.2 if engine == "on" else 2.6),
        }
        setup = sum(parts.values())
        energy_s = n_samples * energy_ms / 1000.0
        start = clock[0] + setup
        clock[0] += setup + dynamics_s + energy_s + 4.0
        fep_notes = notes(engine, "npt", parts["context_s"])
        fep_notes["com_removal_every_steps"] = 0
        if engine == "on":
            fep_notes["has_cutoff_expression"] = True
        window: dict[str, Any] = {
            "lambda": lam,
            **parts,
            "setup_s": setup,
            "dynamics_s": dynamics_s,
            "energy_s": energy_s,
            "n_samples": n_samples,
            "n_chunks": n_samples,
            "ns_per_day": FEP_PRODUCTION_PS * 1.0e-3 / dynamics_s * 86400.0,
            "ns_per_day_p50": 86.4 * TIMESTEP_FS / statistics.median(chunks),
            "dynamics_ms_per_step_p05": percentile(chunks, 5),
            "dynamics_ms_per_step_p50": statistics.median(chunks),
            "dynamics_ms_per_step_p95": percentile(chunks, 95),
            "energy_ms_per_sweep": energy_ms,
            "timed_window_unix": [round(start, 3), round(start + dynamics_s + energy_s, 3)],
            "finite": True,
            "disturbed": disturbed,
            # 受干扰的那次作废重采；这个窗口重采两次后仍然受干扰，于是留下并带上标记。
            # A disturbed attempt is voided and repeated; this window was still disturbed after
            # two more attempts, so it is kept and flagged.
            "attempts": 3 if disturbed else (2 if (engine, index) == ("off", 3) else 1),
            "plugin_convolution": convolution(rng, FEP_V2_ATOMS) if engine == "on" else None,
            "host": host(rng),
            "notes": fep_notes,
            "gpu": gpu_summary(
                rng,
                engine,
                setup + dynamics_s + energy_s,
                610.0 if engine == larger_arm("memory", FEP_V2_ATOMS) else 540.0,
                round(setup, 1),
                0.0,
                clock_drop_of(engine, FEP_V2_ATOMS, CLOCK_DROP_UNNOTED),
                atoms=FEP_V2_ATOMS,
            ),
        }
        if engine == "on":
            window.update(wholeStepGraphCaptureCount=0, wholeStepGraphReplayCount=0)
        windows.append(window)
    overlap = []
    for i in range(n):
        row = [
            math.exp(-((i - j) ** 2) / (2 * OVERLAP_WIDTH**2)) * (1 + rng.uniform(-0.06, 0.06))
            for j in range(n)
        ]
        total = sum(row)
        overlap.append([round(v / total, 4) for v in row])
    shape = [0.5 * (1 - math.cos(math.pi * lam)) for lam in lambdas]
    if ddg_final is None:
        ddg_final = 0.09 if engine == "off" else 0.10
    profile = [
        {
            "state": i,
            "lambda": lam,
            "dg_kcal_mol": dg_final * s + (0.0 if i in (0, n - 1) else rng.gauss(0, 0.02)),
            "ddg_kcal_mol": profile_error(ddg_final, i, n),
        }
        for i, (lam, s) in enumerate(zip(lambdas, shape, strict=True))
    ]
    profile[0].update(dg_kcal_mol=0.0)
    profile[-1].update(dg_kcal_mol=dg_final)
    fractions = [round(0.1 * k, 1) for k in range(1, 11)]
    forward_dg: list[float | None] = []
    forward_ddg: list[float | None] = []
    reverse_dg: list[float | None] = []
    reverse_ddg: list[float | None] = []
    for k, fraction in enumerate(fractions):
        ddg = ddg_final / math.sqrt(fraction)
        # 样本太少的子集没有估计值（第一项是 None）/ a subset with too few samples has no estimate
        forward_dg.append(
            None if k == 0 else dg_final + 0.42 * math.exp(-4.0 * fraction) + rng.gauss(0, 0.012)
        )
        forward_ddg.append(None if k == 0 else ddg)
        reverse_dg.append(dg_final - 0.30 * math.exp(-4.5 * fraction) + rng.gauss(0, 0.012))
        reverse_ddg.append(ddg)
    forward_dg[-1], reverse_dg[-1] = dg_final, dg_final
    inefficiency = [round(rng.uniform(*INEFFICIENCY), 2) for _ in range(n)]
    wall_dynamics = sum(w["dynamics_s"] for w in windows)
    wall_energy = sum(w["energy_s"] for w in windows)
    wall_setup = sum(w["setup_s"] for w in windows)
    return {
        "n_samples_per_window": [n_samples] * n,
        "dg_kcal_mol": dg_final,
        "ddg_kcal_mol": ddg_final,
        "dg_all_samples_kcal_mol": dg_final + 0.01,
        "ddg_all_samples_kcal_mol": ddg_final * 0.72,
        "statistical_inefficiency": inefficiency,
        "n_decorrelated_per_window": [int(n_samples / g) for g in inefficiency],
        "neighbour_overlap": [overlap[i][i + 1] for i in range(n - 1)],
        "min_neighbour_overlap": min(overlap[i][i + 1] for i in range(n - 1)),
        "overlap_matrix": overlap,
        "free_energy_profile": profile,
        "convergence": {
            "fraction": fractions,
            "forward_dg": forward_dg,
            "forward_ddg": forward_ddg,
            "reverse_dg": reverse_dg,
            "reverse_ddg": reverse_ddg,
        },
        "windows": windows,
        "wall_setup_s": wall_setup,
        "wall_dynamics_s": wall_dynamics,
        "wall_energy_s": wall_energy,
        "wall_total_s": wall_dynamics + wall_energy,
        "wall_total_with_setup_s": wall_setup + wall_dynamics + wall_energy,
        "disturbed_windows": sum(1 for w in windows if w["disturbed"]),
        "ns_per_day_median": statistics.median(w["ns_per_day"] for w in windows),
        "clock_mhz_p50_median": statistics.median(w["gpu"]["clock_mhz_p50"] for w in windows),
        "temperature_c_p50_median": statistics.median(
            w["gpu"]["temperature_c_p50"] for w in windows
        ),
        "integrators": sorted({w["notes"]["integrator"] for w in windows}),
        "gpu_memory_mib_max": max(w["gpu"]["memory_used_mib_max"] for w in windows),
        "gpu_temperature_c_max": max(w["gpu"]["temperature_c_max"] for w in windows),
        "gpu_throttled": False,
    }


def fep_comparison(
    off: dict[str, Any], on: dict[str, Any], md: dict[str, Any], production_ps: float
) -> dict[str, Any]:
    """按 demo3 的规则做比较块（契约 D）：只用两条路径里都干净、都有限的窗口，按下标配对。
    The comparison block by demo3's rules (part D): only the windows that are clean and finite in
    BOTH arms, paired by index."""
    w_off, w_on = off["windows"], on["windows"]
    excluded = []
    used = []
    for index in range(len(w_off)):
        reasons = [
            f"{name}: {why}"
            for name, w in (("off", w_off[index]), ("on", w_on[index]))
            for why, bad in (
                ("disturbed", w["disturbed"] is True),
                ("not finite", w["finite"] is False),
            )
            if bad
        ]
        if reasons:
            excluded.append({"index": index, "reason": "; ".join(reasons)})
        else:
            used.append(index)

    def total(windows: list[dict[str, Any]], key: str) -> float:
        return sum(windows[i][key] for i in used)

    def med(windows: list[dict[str, Any]], key: str) -> float:
        return statistics.median(windows[i][key] for i in used)

    parts = ("context_s", "first_use_s", "warmup_s", "thermal_warmup_s", "first_sweep_s")
    setup_off, setup_on = med(w_off, "setup_s"), med(w_on, "setup_s")
    sampling_off = total(w_off, "dynamics_s") + total(w_off, "energy_s")
    sampling_on = total(w_on, "dynamics_s") + total(w_on, "energy_s")
    rate_off = sampling_off / (len(used) * production_ps)
    rate_on = sampling_on / (len(used) * production_ps)
    per_window = [w_off[i]["dynamics_s"] / w_on[i]["dynamics_s"] for i in used]
    if rate_off > rate_on and setup_on > setup_off:
        reason, break_even = "crossover", (setup_on - setup_off) / (rate_off - rate_on)
    elif rate_on <= rate_off:
        reason, break_even = "on_always_ahead", None
    else:
        reason, break_even = "on_never_ahead", None
    reference = next(s for s in md["systems"] if s["spec"] == "benzene:3.2")
    with_setup = (total(w_off, "setup_s") + sampling_off) / (total(w_on, "setup_s") + sampling_on)
    return {
        "n_windows_used": len(used),
        "windows_excluded": excluded,
        "dynamics_speedup": total(w_off, "dynamics_s") / total(w_on, "dynamics_s"),
        "dynamics_speedup_per_window": per_window,
        "dynamics_speedup_per_window_median": statistics.median(per_window),
        "dynamics_speedup_per_window_min": min(per_window),
        "dynamics_speedup_per_window_max": max(per_window),
        "energy_sweep_ratio_off_over_on": total(w_off, "energy_s") / total(w_on, "energy_s"),
        "total_speedup": sampling_off / sampling_on,
        "sampling_plus_setup_speedup": with_setup,
        "total_speedup_including_setup": with_setup,
        "excludes": "equilibration, the Hamiltonian check and MBAR",
        "setup_s_per_window_off": setup_off,
        "setup_s_per_window_on": setup_on,
        "setup_breakdown_off": {key: med(w_off, key) for key in parts},
        "setup_breakdown_on": {key: med(w_on, key) for key in parts},
        "sampling_s_per_ps_off": rate_off,
        "sampling_s_per_ps_on": rate_on,
        "break_even_ps_per_window": break_even,
        "break_even_reason": reason,
        "break_even_ps_total_one_context": break_even,
        "setup_conditions": {"cuda_cache_disabled": True, "contexts_per_arm": len(w_off)},
        "clock_ratio_on_over_off": on["clock_mhz_p50_median"] / off["clock_mhz_p50_median"],
        "whole_step_graph_replays_on": 0,
        "dg_difference_kcal_mol": on["dg_kcal_mol"] - off["dg_kcal_mol"],
        "dg_combined_sigma_kcal_mol": math.hypot(on["ddg_kcal_mol"], off["ddg_kcal_mol"]),
        "plain_md_npt_speedup_reference": {
            "system": reference["name"],
            "n_atoms": reference["n_atoms"],
            "speedup": reference["runs"]["npt"]["speedup"],
        },
    }


def fep_block(rng: random.Random, md: dict[str, Any]) -> dict[str, Any]:
    """编 demo3 的结果（契约 D）。 / Invent the demo3 result (part D of the contract)."""
    lambdas = [round(0.1 * i, 2) for i in range(11)]
    check = []
    for lam in lambdas:
        row: dict[str, Any] = {"lambda": lam}
        # 编的，都在下面 hamiltonian_check_limits 的限值之内 / invented, all inside the limits of hamiltonian_check_limits below
        for method, e_rel, f_rel, a_rel in (
            # 两种分解取同一个数量级、同一个区间（哪个更大由随机数决定），这个数量级和样例里
            # 别的数一样是编的。
            # Both splittings share one decade and one band (which is larger is left to the
            # random draw); the decade is invented like every other number of the sample.
            ("pme", 3.0e-8, 5.0e-7, 3.0e-8),
            ("prolate", 3.0e-8, 5.0e-7, 3.0e-8),
        ):
            row[method] = {
                "rel_energy_diff": e_rel * rng.uniform(0.6, 1.3),
                "rel_force_rmse": f_rel * rng.uniform(0.7, 1.4),
                "rel_force_diff_alchemical": a_rel * rng.uniform(0.7, 1.4),
                "within_limits": True,
            }
        check.append(row)
    clock = [T0_UNIX + 7200.0]
    engines = {
        "off": fep_engine(rng, "off", lambdas, 3.42, clock),
        "on": fep_engine(rng, "on", lambdas, 3.35, clock),
    }
    sample_steps = int(FEP_SAMPLE_PS * 1000 / TIMESTEP_FS)
    production_ps_actual = (
        int(round(FEP_PRODUCTION_PS / FEP_SAMPLE_PS)) * sample_steps * TIMESTEP_FS / 1000.0
    )
    return {
        "kind": "fep_on_off",
        "stage": "complete",
        "environment": environment("demo3_fep_on_off.py"),
        "edge": "benzene -> toluene (solvent leg)",
        "n_atoms": 3739,
        "n_windows": len(lambdas),
        "production_ps": FEP_PRODUCTION_PS,
        "production_ps_actual": production_ps_actual,
        "sample_ps": FEP_SAMPLE_PS,
        "equilibration_ps": 20.0,
        "lambdas": lambdas,
        "temperature_k": 298.15,
        "pressure_bar": 1.0,
        "timestep_fs": TIMESTEP_FS,
        "settings": {
            "thermal_warmup_s": FEP_THERMAL_WARMUP_S,
            "wait_quiet_s": 900.0,
            "max_total_wait_s": 1800.0,
            "disturbed_retries": 2,
            "seed": 2026,
            "quiet_check": QUIET_CHECK,
            "reproduce": "bash in_env.sh python demo3_fep_on_off.py --windows 11 --prod-ps 500 "
            "--sample-ps 1 --thermal-warmup-s 10 --seed 2026   # sample data: no run was made",
        },
        "openfe": {
            "openfe": "1.13.0",
            "charges": "am1bcc",
            "mapped_atoms": 11,
            "atom_classes": {
                "unique_old_atoms": 1,
                "unique_new_atoms": 4,
                "core_atoms": 11,
                "environment_atoms": 3723,
            },
        },
        "ligand": ligand_block(),
        "on_method": "prolate",
        "fused_mask": "classes",
        "box_nm": [3.35, 3.35, 3.35],
        "hamiltonian_check": check,
        "hamiltonian_check_method": "prolate",
        "hamiltonian_check_ok": True,
        "hamiltonian_check_limits": {
            "pme": {
                "rel_energy_diff": 1e-5,
                "rel_force_rmse": 2e-4,
                "rel_force_diff_alchemical": 2e-4,
            },
            "prolate": {
                "rel_energy_diff": 1e-4,
                "rel_force_rmse": 1e-3,
                "rel_force_diff_alchemical": 2e-3,
            },
        },
        "hamiltonian_check_coordinates": {"window": 5, "lambda": 0.5},
        "engines": engines,
        "comparison": fep_comparison(engines["off"], engines["on"], md, production_ps_actual),
        "quiet_wait_budget_exhausted": False,
    }


# ---- 契约 v3 的部件 / the pieces of contract v3 ---------------------------------------------------

PROTEIN_BOX_NM = 4.4
PROTEIN_FRAMES = 60

# (phi, psi) in degrees of the invented protein: two coil residues, a 14-residue helix, a
# four-residue loop, a beta hairpin (six residues, a two-residue turn, six residues) and two coil
# residues. The helix has the textbook angles; the loop, turn and strand angles were adjusted by
# a seeded random search, offline, until both ways a viewer finds secondary structure agreed on a
# helix and two paired strands: the hydrogen-bond energy of DSSP, and the plain distance rule of
# 3Dmol (backbone N and O within 3.2 angstrom, at least four residues apart), with no backbone
# atoms on top of each other. It is the backbone of no real protein: it exists so that a cartoon
# view has a helix and a sheet to draw.
SAMPLE_TORSIONS: list[tuple[float, float]] = [
    (-85.7, 155.5),
    (145.3, 0.3),
    *[(-57.0, -47.0)] * 14,
    (-61.9, -68.3),
    (147.7, -112.5),
    (-90.2, 129.7),
    (164.3, -95.7),
    (-93.5, 163.3),
    (-156.5, 158.8),
    (-132.2, 149.1),
    (-145.3, 111.8),
    (-96.9, 123.9),
    (-148.6, 129.0),
    (70.2, 19.1),
    (88.5, -5.0),
    (-95.5, 135.9),
    (-103.2, 122.2),
    (-123.1, 149.3),
    (-122.2, 129.4),
    (-123.9, 163.9),
    (-116.9, 135.9),
    (141.9, 163.7),
    (56.1, 111.1),
]
# One letter per residue, invented: coil, helix, loop, strand, the Asn-Gly turn, strand, coil.
SAMPLE_SEQUENCE = "GS" + "AEELLKKALELAKK" + "GSNT" + "KVTVEV" + "NG" + "KTLTVK" + "GS"
PROTEIN_RESIDUES = len(SAMPLE_SEQUENCE)
THREE_LETTER = {
    "G": "GLY",
    "A": "ALA",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "L": "LEU",
    "N": "ASN",
    "D": "ASP",
    "K": "LYS",
    "E": "GLU",
}
# Side chains beyond CB: (atom name, element, the three atoms it is placed from, bond length in
# angstrom, bond angle and torsion in degrees, what the torsion is measured from: 0 = it is the
# torsion itself, 1 = an offset from chi1, 2 = an offset from chi2). Ideal values to the precision
# a drawing needs.
SIDE_CHAINS: dict[str, list[tuple[str, str, tuple[str, str, str], float, float, float, int]]] = {
    "G": [],
    "A": [],
    "S": [("OG", "O", ("N", "CA", "CB"), 1.417, 110.8, 0.0, 1)],
    "T": [
        ("OG1", "O", ("N", "CA", "CB"), 1.433, 109.2, 0.0, 1),
        ("CG2", "C", ("N", "CA", "CB"), 1.529, 111.0, -120.0, 1),
    ],
    "V": [
        ("CG1", "C", ("N", "CA", "CB"), 1.527, 110.9, 0.0, 1),
        ("CG2", "C", ("N", "CA", "CB"), 1.527, 110.9, 120.0, 1),
    ],
    "L": [
        ("CG", "C", ("N", "CA", "CB"), 1.521, 115.5, 0.0, 1),
        ("CD1", "C", ("CA", "CB", "CG"), 1.524, 110.5, 0.0, 2),
        ("CD2", "C", ("CA", "CB", "CG"), 1.524, 110.5, 120.0, 2),
    ],
    "N": [
        ("CG", "C", ("N", "CA", "CB"), 1.516, 112.6, 0.0, 1),
        ("OD1", "O", ("CA", "CB", "CG"), 1.231, 120.8, 0.0, 2),
        ("ND2", "N", ("CA", "CB", "CG"), 1.328, 116.4, 180.0, 2),
    ],
    "D": [
        ("CG", "C", ("N", "CA", "CB"), 1.516, 112.6, 0.0, 1),
        ("OD1", "O", ("CA", "CB", "CG"), 1.249, 118.4, 0.0, 2),
        ("OD2", "O", ("CA", "CB", "CG"), 1.249, 118.4, 180.0, 2),
    ],
    "K": [
        ("CG", "C", ("N", "CA", "CB"), 1.520, 114.1, 0.0, 1),
        ("CD", "C", ("CA", "CB", "CG"), 1.520, 111.5, 0.0, 2),
        ("CE", "C", ("CB", "CG", "CD"), 1.520, 111.5, 180.0, 0),
        ("NZ", "N", ("CG", "CD", "CE"), 1.489, 111.7, 180.0, 0),
    ],
    "E": [
        ("CG", "C", ("N", "CA", "CB"), 1.520, 114.1, 0.0, 1),
        ("CD", "C", ("CA", "CB", "CG"), 1.516, 113.2, 0.0, 2),
        ("OE1", "O", ("CB", "CG", "CD"), 1.249, 118.4, -10.0, 0),
        ("OE2", "O", ("CB", "CG", "CD"), 1.249, 118.4, 170.0, 0),
    ],
}
# what each side-chain atom is bonded to (the atom before it in the chain of placements)
SIDE_CHAIN_PARENT = {
    "OG": "CB",
    "OG1": "CB",
    "CG": "CB",
    "CG1": "CB",
    "CG2": "CB",
    "CD": "CG",
    "CD1": "CG",
    "CD2": "CG",
    "OD1": "CG",
    "OD2": "CG",
    "ND2": "CG",
    "CE": "CD",
    "OE1": "CD",
    "OE2": "CD",
    "NZ": "CE",
}

Point = tuple[float, float, float]
ROTAMER_ANGLES = (-60.0, 180.0, 60.0)  # the staggered values of a side-chain torsion


def _unit(v: Sequence[float]) -> Point:
    length = math.sqrt(sum(c * c for c in v)) or 1.0
    return (v[0] / length, v[1] / length, v[2] / length)


def _cross(a: Sequence[float], b: Sequence[float]) -> Point:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def place(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    bond: float,
    angle: float,
    torsion: float,
) -> Point:
    """The position of an atom d bonded to c: |cd| = bond, the angle b-c-d and the torsion
    a-b-c-d in degrees (IUPAC sign: positive is clockwise looking from b to c)."""
    theta, phi = math.radians(angle), math.radians(torsion)
    bc = _unit([c[k] - b[k] for k in range(3)])
    normal = _unit(_cross([b[k] - a[k] for k in range(3)], bc))
    side = _cross(normal, bc)
    x = -bond * math.cos(theta)
    y = bond * math.sin(theta) * math.cos(phi)
    z = bond * math.sin(theta) * math.sin(phi)
    return (
        c[0] + x * bc[0] + y * side[0] + z * normal[0],
        c[1] + x * bc[1] + y * side[1] + z * normal[1],
        c[2] + x * bc[2] + y * side[2] + z * normal[2],
    )


def torsion_angle(
    a: Sequence[float], b: Sequence[float], c: Sequence[float], d: Sequence[float]
) -> float:
    """The torsion a-b-c-d in degrees, IUPAC sign (the inverse of `place`)."""
    b1 = [b[k] - a[k] for k in range(3)]
    b2 = [c[k] - b[k] for k in range(3)]
    b3 = [d[k] - c[k] for k in range(3)]
    n1, n2 = _cross(b1, b2), _cross(b2, b3)
    along = _unit(b2)
    turn = _cross(n1, n2)
    return math.degrees(
        math.atan2(
            sum(along[k] * turn[k] for k in range(3)),
            sum(n1[k] * n2[k] for k in range(3)),
        )
    )


def backbone(torsions: Sequence[tuple[float, float]]) -> list[dict[str, Point]]:
    """A polypeptide backbone with CB from (phi, psi) per residue: ideal bond lengths and angles,
    trans peptide bonds, L residues. Returns one {"N", "CA", "C", "O", "CB"} per residue, angstrom."""
    n0: Point = (0.0, 0.0, 0.0)
    ca0: Point = (1.458, 0.0, 0.0)
    residues = [{"N": n0, "CA": ca0, "C": place((0.0, 1.0, 0.0), n0, ca0, 1.525, 111.0, -60.0)}]
    for index in range(1, len(torsions)):
        before = residues[-1]
        psi = torsions[index - 1][1]
        n = place(before["N"], before["CA"], before["C"], 1.329, 116.2, psi)
        ca = place(before["CA"], before["C"], n, 1.458, 121.7, 180.0)
        c = place(before["C"], n, ca, 1.525, 111.0, torsions[index][0])
        before["O"] = place(before["N"], before["CA"], before["C"], 1.231, 120.5, psi + 180.0)
        residues.append({"N": n, "CA": ca, "C": c})
    last = residues[-1]
    last["O"] = place(last["N"], last["CA"], last["C"], 1.231, 120.5, torsions[-1][1] + 180.0)
    for residue in residues:
        residue["CB"] = place(residue["N"], residue["C"], residue["CA"], 1.53, 110.5, 122.6)
    return residues


@functools.lru_cache(maxsize=1)
def _sample_protein() -> tuple[tuple[dict[str, Any], ...], tuple[tuple[int, int], ...]]:
    residues = backbone(SAMPLE_TORSIONS)
    placed: list[tuple[int, Point]] = [
        (index, xyz)
        for index, residue in enumerate(residues)
        for name, xyz in residue.items()
        if name != "CB" or SAMPLE_SEQUENCE[index] != "G"
    ]
    side: list[dict[str, Point]] = []
    for index, (letter, residue) in enumerate(zip(SAMPLE_SEQUENCE, residues, strict=True)):
        best: tuple[float, dict[str, Point]] = (-1.0, {})
        levels = {level for *_, level in SIDE_CHAINS[letter]}
        for chi1, chi2 in itertools.product(
            ROTAMER_ANGLES if 1 in levels else (0.0,), ROTAMER_ANGLES if 2 in levels else (0.0,)
        ):
            known = dict(residue)
            new: dict[str, Point] = {}
            for name, _element, refs, bond, angle, torsion, level in SIDE_CHAINS[letter]:
                a, b, c = (known[ref] for ref in refs)
                known[name] = new[name] = place(
                    a, b, c, bond, angle, torsion + (0.0, chi1, chi2)[level]
                )
            # the rotamer that stays furthest from everything placed so far in other residues
            room = min(
                (
                    math.dist(xyz, other)
                    for xyz in new.values()
                    for i, other in placed
                    if i != index
                ),
                default=99.0,
            )
            if room > best[0]:
                best = (room, new)
        side.append(best[1])
        placed.extend((index, xyz) for xyz in best[1].values())
    centre = [statistics.fmean(residue["CA"][k] for residue in residues) for k in range(3)]
    atoms: list[dict[str, Any]] = []
    bonds: list[tuple[int, int]] = []
    previous_c: int | None = None
    for index, (letter, residue) in enumerate(zip(SAMPLE_SEQUENCE, residues, strict=True)):
        # (atom name, element, position, the atom it is bonded to), in the order of the records
        entries: list[tuple[str, str, Point, str | None]] = [
            ("N", "N", residue["N"], None),
            ("CA", "C", residue["CA"], "N"),
            ("C", "C", residue["C"], "CA"),
            ("O", "O", residue["O"], "C"),
        ]
        if letter != "G":
            entries.append(("CB", "C", residue["CB"], "CA"))
            entries += [
                (name, element, side[index][name], SIDE_CHAIN_PARENT[name])
                for name, element, *_ in SIDE_CHAINS[letter]
            ]
        own: dict[str, int] = {}
        for name, element, xyz, parent in entries:
            own[name] = len(atoms)
            atoms.append(
                {
                    "element": element,
                    "name": name,
                    "resname": THREE_LETTER[letter],
                    "resid": index + 1,
                    "chain": "A",
                    # nm, relative to the centroid of the C-alpha atoms
                    "xyz": [(xyz[k] - centre[k]) / 10.0 for k in range(3)],
                    "residue": index,
                }
            )
            if parent is not None:
                bonds.append((own[parent], own[name]))
        if previous_c is not None:
            bonds.append((previous_c, own["N"]))  # the peptide bond
        previous_c = own["C"]
    return tuple(atoms), tuple(bonds)


def sample_protein() -> tuple[list[dict[str, Any]], list[list[int]]]:
    """The invented protein of the sample: a helix packed on a beta hairpin, 36 residues, heavy
    atoms only, built from SAMPLE_TORSIONS with ideal geometry.

    It is not the structure of any real protein. Returns (atoms, bonds); an atom is {"element",
    "name", "resname", "resid", "chain", "xyz" (nm, relative to the centroid of the C-alpha
    atoms), "residue" (index from 0)}. Side chains take the staggered chi1 and chi2 that keep them
    furthest from what was placed before them."""
    atoms, bonds = _sample_protein()
    return [dict(atom, xyz=list(atom["xyz"])) for atom in atoms], [list(bond) for bond in bonds]


FRAMES_ENCODING = (
    "int16le-base64; coordinate = value / 32767 x box length; molecules made whole along their "
    "bonds, put together and centred in the box as one body, no atom wrapped on its own"
)


def frames_block_protein() -> dict[str, Any]:
    """编 demo1_frames.json 的 schema 2（契约 v3）：一个"蛋白"的重原子，没有水，两条路径各一段平滑的运动。
    Invent demo1_frames.json in schema 2 (contract v3): the heavy atoms of a "protein", no water,
    one smooth motion per arm, with the C-alpha RMSD / RMSF the collector adds.

    运动是三样东西叠在一起：整体缓慢转动、一个"铰链"（发夹绕着连接螺旋和发夹的那段环摆动）、沿着序列
    平滑变化的小幅正弦运动（两端更大，像真实蛋白的末端）。两条路径从同一个构型出发，周期和相位来自
    各自的随机数流。
    The motion is three things on top of each other: a slow rigid rotation, a "hinge" (the hairpin
    swings about the loop that joins it to the helix) and small sinusoidal displacements that vary
    smoothly along the sequence (larger at both ends, as the termini of a real protein are). Both
    arms leave from one configuration; periods and phases come from each arm's own random stream."""
    box = PROTEIN_BOX_NM
    atoms, bonds = sample_protein()
    n_residues = PROTEIN_RESIDUES
    times = [
        round(1.0 + (DEMO1_PS - 1.0) * i / (PROTEIN_FRAMES - 1), 0) for i in range(PROTEIN_FRAMES)
    ]
    pivot_residue = 18  # in the loop between the helix and the hairpin
    pivot = next(a["xyz"] for a in atoms if a["residue"] == pivot_residue and a["name"] == "CA")
    fray = [
        1.0 + 1.8 * (math.exp(-r / 2.5) + math.exp(-(n_residues - 1 - r) / 2.5))
        for r in range(n_residues)
    ]

    def arm_frames(seed: int) -> dict[str, Any]:
        arm_rng = random.Random(seed)
        # per axis: three modes (amplitude in nm, wave number along the sequence, its phase,
        # angular frequency in 1/ps, its phase). The amplitudes and the swing of the hinge are
        # small on purpose: the invented chain moves by a few tenths of an angstrom, so that its
        # RMSD and RMSF cannot be mistaken for those of a simulation.
        modes = [
            [
                (
                    arm_rng.uniform(0.0036, 0.0078),
                    2 * math.pi / arm_rng.uniform(9.0, 24.0),
                    arm_rng.uniform(0, 2 * math.pi),
                    2 * math.pi / arm_rng.uniform(22.0, 75.0),
                    arm_rng.uniform(0, 2 * math.pi),
                )
                for _ in range(3)
            ]
            for _ in range(3)
        ]
        hinge = (
            arm_rng.uniform(0.021, 0.033),
            2 * math.pi / arm_rng.uniform(70.0, 110.0),
            arm_rng.uniform(0, 2 * math.pi),
        )
        spin = arm_rng.uniform(0.0012, 0.002)
        packed = bytearray()
        boxes = []
        for t in times:
            length = box * (1 + 0.0009 * math.sin(2 * math.pi * t / 41.0 + seed))
            boxes.append([round(length, 4)] * 3)
            swing = hinge[0] * (math.sin(hinge[1] * t + hinge[2]) - math.sin(hinge[2]))
            angle = spin * t  # 整体转动 / the rigid rotation
            for atom in atoms:
                x, y, z = atom["xyz"]
                r = atom["residue"]
                if (
                    r > pivot_residue
                ):  # 铰链：绕过支点、平行于 y 轴的轴 / the hinge: about an axis through the pivot, parallel to y
                    dx, dz = x - pivot[0], z - pivot[2]
                    x = pivot[0] + dx * math.cos(swing) - dz * math.sin(swing)
                    z = pivot[2] + dx * math.sin(swing) + dz * math.cos(swing)
                moved = [
                    value
                    + fray[r]
                    * sum(
                        amplitude
                        * math.sin(wave * r + shift)
                        * (math.sin(omega * t + phase) - math.sin(phase))
                        for amplitude, wave, shift, omega, phase in axis
                    )
                    for value, axis in zip((x, y, z), modes, strict=True)
                ]
                moved[0], moved[1] = (
                    moved[0] * math.cos(angle) - moved[1] * math.sin(angle),
                    moved[0] * math.sin(angle) + moved[1] * math.cos(angle),
                )
                for d in range(3):
                    # 分子居中在盒子里，整体不拆开 / centred in the box, kept whole
                    fraction = min(1.0, max(0.0, (moved[d] + length / 2) / length))
                    packed += struct.pack("<h", int(round(fraction * 32767)))
        return {
            "n_frames": len(times),
            "n_atoms": len(atoms),
            "time_ps": times,
            "box_nm": boxes,
            "encoding": FRAMES_ENCODING,
            "xyz": base64.b64encode(bytes(packed)).decode("ascii"),
        }

    block: dict[str, Any] = {
        "schema": 2,
        "selection": "non-water, non-ion heavy atoms",
        "atoms": {
            "element": [atom["element"] for atom in atoms],
            "solute": [True] * len(atoms),
            "name": [atom["name"] for atom in atoms],
            "resname": [atom["resname"] for atom in atoms],
            "resid": [atom["resid"] for atom in atoms],
            "chain": [atom["chain"] for atom in atoms],
        },
        "bonds_solute": bonds,
        "arms": {
            "off": arm_frames(SEED * 1000 + 12),
            "on": arm_frames(SEED * 1000 + 13),
        },
    }
    # the same analysis the collector runs on measured frames: rmsd_ca_A per arm, rmsf_ca_A
    cr.analyse_frames(block)
    return block


def _step(point: list[float], degrees: float, length: float) -> list[float]:
    """从 point 出发，在 xy 平面里沿 degrees 方向走 length。 / From `point`, `length` along `degrees` in the xy plane."""
    return [
        point[0] + length * math.cos(math.radians(degrees)),
        point[1] + length * math.sin(math.radians(degrees)),
        point[2],
    ]


def druglike_ligand() -> tuple[list[tuple[str, str, list[float]]], list[list[int]]]:
    """编一个类药的杂化配体：二氯苯基 - 酰胺 - 吡啶 - 酰胺，末端的 H（只属于旧态）换成甲基（只属于新态）。
    Invent a drug-like hybrid ligand: dichlorophenyl - amide - pyridine - amide, whose terminal H
    (old state only) becomes a methyl group (new state only).

    它是为了让"非碳重原子写上元素符号"的画法有东西可看，不是数据集里任何一个配体的坐标。返回
    ([(element, role, xyz_nm 平面坐标), ...], bonds)。
    It exists so that the drawing of non-carbon heavy atoms (lettered) has something to show; it
    is not the coordinates of any ligand of the dataset. Returns ([(element, role, planar xyz in
    nm), ...], bonds)."""
    atoms: list[tuple[str, str, list[float]]] = []
    bonds: list[list[int]] = []

    def add(element: str, role: str, xyz: list[float], to: int | None = None) -> int:
        atoms.append((element, role, xyz))
        if to is not None:
            bonds.append([to, len(atoms) - 1])
        return len(atoms) - 1

    ring_a = ring([-0.50, 0.0, 0.0], 0.1395)  # 角度 0, 60, ... / at 0, 60, ... degrees
    a = [add("C", "core", p) for p in ring_a]
    bonds.extend([a[k], a[(k + 1) % 6]] for k in range(6))
    for k in (1, 5):  # 邻位的两个氯 / the two ortho chlorines
        add("Cl", "core", _step(ring_a[k], 60.0 * k, 0.174), a[k])
    for k in (2, 3, 4):
        add("H", "core", _step(ring_a[k], 60.0 * k, 0.108), a[k])
    c7 = add("C", "core", _step(ring_a[0], 0.0, 0.150), a[0])
    add("O", "core", _step(atoms[c7][2], 60.0, 0.123), c7)
    n9 = add("N", "core", _step(atoms[c7][2], -60.0, 0.135), c7)
    add("H", "core", _step(atoms[n9][2], -120.0, 0.101), n9)
    b0_xyz = _step(atoms[n9][2], 0.0, 0.141)
    centre_b = [b0_xyz[0] + 0.1395, b0_xyz[1], 0.0]
    ring_b = [
        _step(centre_b, 180.0 + 60.0 * k, 0.1395) for k in range(6)
    ]  # 180, 240, 300, 0, 60, 120
    b = [add("N" if k == 1 else "C", "core", p) for k, p in enumerate(ring_b)]
    bonds.append([n9, b[0]])
    bonds.extend([b[k], b[(k + 1) % 6]] for k in range(6))
    for k in (2, 4, 5):
        add("H", "core", _step(ring_b[k], 180.0 + 60.0 * k, 0.108), b[k])
    n12 = add("N", "core", _step(ring_b[3], 0.0, 0.141), b[3])
    add("H", "core", _step(atoms[n12][2], 60.0, 0.101), n12)
    c13 = add("C", "core", _step(atoms[n12][2], -60.0, 0.135), n12)
    add("O", "core", _step(atoms[c13][2], -120.0, 0.123), c13)
    add("H", "unique_old", _step(atoms[c13][2], 0.0, 0.109), c13)
    methyl = add("C", "unique_new", _step(atoms[c13][2], 0.0, 0.151), c13)
    for k in range(3):
        angle = 2 * math.pi * k / 3 + 0.5
        base = atoms[methyl][2]
        add(
            "H",
            "unique_new",
            [base[0] + 0.036, base[1] + 0.103 * math.cos(angle), base[2] + 0.103 * math.sin(angle)],
            methyl,
        )
    return atoms, bonds


# druglike_ligand as SMILES: the old end state ends in a formamide (its H is the atom only the
# old state has), the new one in an acetamide (the methyl group only the new state has).
LIGAND_SMILES = {
    "old": "O=CNc1ccc(NC(=O)c2c(Cl)cccc2Cl)nc1",
    "new": "CC(=O)Nc1ccc(NC(=O)c2c(Cl)cccc2Cl)nc1",
}


def twisted_ligand() -> list[list[float]]:
    """druglike_ligand 的坐标（nm），苯环绕它和酰胺之间的键扭了 35 度（完全平面的分子不像口袋里的配体）。
    The coordinates of druglike_ligand in nm with the phenyl ring twisted by 35 degrees about its
    bond to the amide (a perfectly planar molecule does not look like a ligand in a pocket)."""
    out = []
    for _element, _role, (x, y, z) in druglike_ligand()[0]:
        if x < -0.21:
            y, z = y * math.cos(0.61) - z * math.sin(0.61), y * math.sin(0.61) + z * math.cos(0.61)
        out.append([x, y, z])
    return out


# 编出来的配体放在编出来的蛋白上的位置：一个单位四元数 (w, x, y, z) 和一个平移（nm），作用在以质心为
# 原点的 twisted_ligand() 上。它是离线用固定种子随机搜出来的：在不和蛋白相撞的摆法里，取接触残基最多
# 的那个。不是对接结果，更不是测量出来的结合模式。
# Where the invented ligand sits on the invented protein: a unit quaternion (w, x, y, z) and a
# translation in nm, applied to twisted_ligand() about its centroid. Found offline by a seeded
# random search: among the poses that do not clash with the protein, the one with the most
# residues in contact. Not a docked pose, let alone a measured binding mode.
LIGAND_POSE: tuple[tuple[float, float, float, float], tuple[float, float, float]] = (
    (0.5342, -0.3122, -0.3406, -0.7079),
    (-0.1794, 0.8424, -0.5557),
)


def posed_ligand() -> list[list[float]]:
    """twisted_ligand() 放进 sample_protein() 的坐标系（nm）。 / twisted_ligand() in the frame of sample_protein(), nm."""
    quaternion, shift = LIGAND_POSE
    norm = math.sqrt(
        sum(value * value for value in quaternion)
    )  # four decimals are not unit length
    w, x, y, z = (value / norm for value in quaternion)
    matrix = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    points = twisted_ligand()
    centre = [statistics.fmean(p[k] for p in points) for k in range(3)]
    return [
        [sum(matrix[i][k] * (p[k] - centre[k]) for k in range(3)) + shift[i] for i in range(3)]
        for p in points
    ]


def ligand_block_v3(origin: list[float] | None) -> dict[str, Any]:
    """demo3 一支的配体块（契约 D）：origin 是 None 时用蛋白坐标系里的摆法（复合物一支），否则把扭过的
    配体挪到 origin（溶剂一支）。
    The ligand block of one demo3 leg (part D): the pose in the protein's frame when `origin` is
    None (the complex leg), else the twisted ligand moved to `origin` (the solvent leg)."""
    atoms, bonds = druglike_ligand()
    if origin is None:
        points = posed_ligand()
    else:
        points = [
            rotate([x + origin[0], y + origin[1], z + origin[2]], origin, 0.35, 0.3)
            for x, y, z in twisted_ligand()
        ]
    out = [
        {"element": element, "role": role, "xyz_nm": [round(v, 4) for v in point]}
        for (element, role, _), point in zip(atoms, points, strict=True)
    ]
    return {"atoms": out, "bonds": bonds}


def ligand_svg(
    atoms: list[tuple[str, str, list[float]]], bonds: list[list[int]], state: str
) -> str:
    """一个端态的 2D 图（真实运行里是 RDKit 画的）：键是线，非碳重原子写元素符号，两个端态不同的原子有底色。
    A 2D depiction of one end state (RDKit draws it in a real run): bonds as lines, non-carbon
    heavy atoms lettered, the atoms that differ between the end states on a tinted disc."""
    hidden = "unique_new" if state == "old" else "unique_old"
    kept = [i for i, (element, role, _) in enumerate(atoms) if role != hidden and element != "H"]
    xs = [atoms[i][2][0] for i in kept]
    ys = [atoms[i][2][1] for i in kept]
    scale = 150.0 / max(max(xs) - min(xs), 1e-6)
    width, height = 190.0, 140.0

    def at(i: int) -> tuple[float, float]:
        return (
            20.0 + (atoms[i][2][0] - min(xs)) * scale,
            height / 2 - (atoms[i][2][1] - (max(ys) + min(ys)) / 2) * scale,
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" height="{height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>',
    ]
    for i in kept:
        if atoms[i][1] != "core":
            x, y = at(i)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#f5d27a"/>')
    for i, j in bonds:
        if i in kept and j in kept:
            (x1, y1), (x2, y2) = at(i), at(j)
            parts.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#14181a" stroke-width="1.6"/>'
            )
    for i in kept:
        element = atoms[i][0]
        if element != "C":
            x, y = at(i)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="#ffffff"/>')
            parts.append(
                f'<text x="{x:.1f}" y="{y + 3.6:.1f}" font-family="Arial, sans-serif" font-size="10" '
                f'font-weight="bold" text-anchor="middle" fill="#14181a">{element}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


# 每一支编出来的量：OFF / ON 的动力学速度（ns/day）和一遍能量重算（ms），一个 Context 的一次性开销
# （建 Context、第一次使用、第一遍重算，秒），ΔG 和它的标准误（kcal/mol），每个窗口的预热（秒），
# GPU 占用的显存（MiB，小的和大的两个值），以及样例里两条路径的时钟相差多少（两支都超过
# clock_mismatch 的容差）。全是编的，不取自任何一次运行，数字之间的关系也一样：两支里哪条路径的
# 一次性开销更大、首次使用更长、每个窗口的预热更长、一遍能量重算更慢，是随手取的，两支有意取得
# 不一致；哪一支的加速比更高也是随手取的。时钟低的、显存多的、功率和利用率高的是哪条路径，由方向
# 规则按这一支的原子数决定（on_gets_larger，见文件头），所以也不固定。固定的方向只有两处：样例里
# ON 的动力学比 OFF 快（沿用文件头的做法：NVIDIA 公开的加速比图说的是普通 MD，样例把同一个方向
# 也用在 FEP 的两支上，这是样例自己的选择，不取自任何一次运行）；原子多的那一支 ns/day 更低（对
# 任何 MD 程序都成立）。ΔG 的符号和大小、标准误的大小都是随手取的。原子数是数据文件里的真实原子数。
# What is invented per leg: the speed of the dynamics (ns/day) and one energy sweep (ms) for
# OFF / ON, the one-off cost of a Context (creation, first use, first sweep, in seconds), dG and
# its standard error (kcal/mol), the warm-up of a window (seconds), the GPU memory in use (MiB,
# the smaller and the larger of two values), and by how much the clocks of the two arms differ
# in the sample (beyond the clock_mismatch tolerance in both legs). All invented and taken from
# no run, and so are the relations between the numbers: which arm has the larger one-off cost,
# the longer first use, the longer warm-up of a window or the slower energy sweep is arbitrary,
# and the two legs are made to disagree about it; which leg gains more is arbitrary too. Which
# arm has the lower clock, the larger memory, the higher power and the higher utilisation
# follows the direction rule for the atom count of the leg (on_gets_larger, see the header of
# this file), so that is not fixed either. Two directions are fixed: in the sample ON's dynamics
# are faster than OFF's (as in the header of this file: NVIDIA's public speedup chart is about
# plain MD, the sample applies the same direction to the FEP legs as its own choice, and it is
# taken from no run), and the leg with more atoms runs fewer ns/day (true of any MD code). The
# sign and the size of dG and the size of its standard errors are arbitrary. The atom counts are
# those of the data files.
LEGS_V3: dict[str, dict[str, Any]] = {
    "complex": {
        "name": "ejm_31 -> ejm_42 bound to TYK2 (complex leg)",
        "atoms": 34082,
        "ns_day": {"off": 150.0, "on": 226.0},
        "sweep_ms": {"off": 61.0, "on": 44.0},
        "one_off": {"off": (4.1, 6.3, 0.7), "on": (9.8, 4.9, 2.6)},
        "dg": {"off": (-7.62, 0.27), "on": (-7.55, 0.25)},
        "warmup_s": {"off": 2.7, "on": 3.3},
        "memory_mib": (2120.0, 2260.0),
        "clock_drop": 0.29,
        "disturbed": ("on", 7),
        "origin": None,  # 在蛋白的坐标系里 / in the frame of the protein
        "source": "the frozen TYK2 relative-binding system of the cuPotential source (sample data: not read)",
    },
    "solvent": {
        "name": "ejm_31 -> ejm_42 in water (solvent leg)",
        "atoms": 5421,
        "ns_day": {"off": 330.0, "on": 450.0},
        "sweep_ms": {"off": 7.9, "on": 11.6},
        "one_off": {"off": (3.6, 3.8, 0.5), "on": (2.7, 4.4, 0.4)},
        "dg": {"off": (-7.21, 0.23), "on": (-7.19, 0.24)},
        "warmup_s": {"off": 3.1, "on": 2.6},
        "memory_mib": (1840.0, 1960.0),
        "clock_drop": CLOCK_DROP_NOTED,
        "disturbed": None,
        "origin": [1.871, 1.902, 1.844],
        "source": "built with OpenFE from the two ligands of the dataset (sample data: not built)",
    },
}


def fep_engine_v3(
    rng: random.Random, engine: str, lambdas: list[float], leg: dict[str, Any], clock: list[float]
) -> dict[str, Any]:
    """编一支里一条路径的结果（契约 v3，每一路共用一个 Context）：在 fep_engine 的结果上改掉和 Context 有关的量。
    Invent one arm of one leg (contract v3, one shared Context per arm): the result of fep_engine
    with everything that concerns Contexts replaced.

    每个窗口自己只付"换窗口"和预热（setup_s 是它们的和），热身单独记；建 Context、第一次使用和第一遍
    能量重算记在这一路的 one_off_s 里，只付一次。
    A window pays the state switch and the warm-up itself (setup_s is their sum), the thermal
    warm-up is recorded on its own; Context creation, first use and the first energy sweep are in
    the arm's one_off_s, paid once."""
    # the windows of fep_engine are timed on a clock of their own: every time of a window is set anew below
    out = fep_engine(rng, engine, lambdas, leg["dg"][engine][0], [0.0], leg["dg"][engine][1])
    context_s, first_use_s, first_sweep_s = leg["one_off"][engine]
    n_samples = int(round(FEP_PRODUCTION_PS / FEP_SAMPLE_PS))
    sample_steps = int(FEP_SAMPLE_PS * 1000 / TIMESTEP_FS)
    for index, window in enumerate(out["windows"]):
        disturbed = leg["disturbed"] == (engine, index)
        speed = leg["ns_day"][engine] * (1 + rng.gauss(0, 0.012)) * (0.86 if disturbed else 1.0)
        base_ms = 86.4 * TIMESTEP_FS / speed
        chunks = [base_ms * (1 + abs(rng.gauss(0, 0.015))) for _ in range(n_samples)]
        energy_ms = leg["sweep_ms"][engine] * (1 + rng.gauss(0, 0.02))
        parts = {
            "context_s": 0.0,
            "first_use_s": 0.0,
            "state_switch_s": 0.031 * (1 + rng.gauss(0, 0.1)),
            "warmup_s": leg["warmup_s"][engine] * (1 + rng.gauss(0, 0.05)),
            "first_sweep_s": 0.0,
        }
        window.update(parts)
        window.update(
            setup_s=sum(parts.values()),
            thermal_warmup_s=FEP_THERMAL_WARMUP_S + rng.uniform(0.0, 0.05),
            dynamics_s=sum(ms * sample_steps for ms in chunks) / 1000.0,
            energy_s=n_samples * energy_ms / 1000.0,
            energy_ms_per_sweep=energy_ms,
            ns_per_day_p50=86.4 * TIMESTEP_FS / statistics.median(chunks),
            dynamics_ms_per_step_p05=percentile(chunks, 5),
            dynamics_ms_per_step_p50=statistics.median(chunks),
            dynamics_ms_per_step_p95=percentile(chunks, 95),
            disturbed=disturbed,
            attempts=3 if disturbed else (2 if (engine, index) == ("off", 3) else 1),
        )
        window["ns_per_day"] = FEP_PRODUCTION_PS * 1.0e-3 / window["dynamics_s"] * 86400.0
        window["notes"]["context_seconds"] = window["notes"]["setup_seconds"] = context_s
        if engine == "on":
            window["plugin_convolution"] = convolution(rng, leg["atoms"])
        # the GPU trace and the time stamps of the window, from the durations of this leg: what
        # comes before the sampling (the arm's one-off cost before its first window, then the
        # state switch, the warm-up and the thermal warm-up), then the dynamics and the sweeps
        before = window["setup_s"] + window["thermal_warmup_s"]
        if index == 0:
            before += context_s + first_use_s + first_sweep_s
        sampling = window["dynamics_s"] + window["energy_s"]
        window["gpu"] = gpu_summary(
            rng,
            engine,
            before + sampling,
            leg["memory_mib"][1 if engine == larger_arm("memory", leg["atoms"]) else 0],
            round(before, 1),
            0.0,
            clock_drop_of(engine, leg["atoms"], leg["clock_drop"]),
            atoms=leg["atoms"],
        )
        start = clock[0] + before
        window["timed_window_unix"] = [round(start, 3), round(start + sampling, 3)]
        clock[0] += before + sampling + 4.0
    windows = out["windows"]
    out.update(
        one_off_s={
            "context_s": context_s,
            "first_use_s": first_use_s,
            "first_sweep_s": first_sweep_s,
            "total_s": context_s + first_use_s + first_sweep_s,
        },
        wall_setup_s=sum(w["setup_s"] for w in windows),
        wall_dynamics_s=sum(w["dynamics_s"] for w in windows),
        wall_energy_s=sum(w["energy_s"] for w in windows),
        disturbed_windows=sum(1 for w in windows if w["disturbed"]),
        ns_per_day_median=statistics.median(w["ns_per_day"] for w in windows),
        clock_mhz_p50_median=statistics.median(w["gpu"]["clock_mhz_p50"] for w in windows),
        temperature_c_p50_median=statistics.median(w["gpu"]["temperature_c_p50"] for w in windows),
        gpu_memory_mib_max=max(w["gpu"]["memory_used_mib_max"] for w in windows),
        gpu_temperature_c_max=max(w["gpu"]["temperature_c_max"] for w in windows),
    )
    out["wall_total_s"] = out["wall_dynamics_s"] + out["wall_energy_s"]
    out["wall_total_with_setup_s"] = (
        out["wall_setup_s"] + out["wall_total_s"] + out["one_off_s"]["total_s"]
    )
    return out


def time_to_solution(
    off: dict[str, Any], on: dict[str, Any], used: list[int], production_ps: float
) -> dict[str, Any]:
    """按契约 v3 的模型做 comparison.time_to_solution：
        wall(L) = one_off x (shared 时 1，否则 n) + n x (overhead + L x sampling_s_per_ps)。
    comparison.time_to_solution by the model of contract v3:
        wall(L) = one_off x (1 if shared else n) + n x (overhead + L x sampling_s_per_ps)."""
    n = len(used)
    numbers: dict[str, dict[str, float]] = {}
    for key, engine in (("off", off), ("on", on)):
        windows = [engine["windows"][i] for i in used]
        sampling = sum(w["dynamics_s"] + w["energy_s"] for w in windows)
        before = sum(w["setup_s"] + w["thermal_warmup_s"] for w in windows)
        numbers[key] = {
            "one_off": engine["one_off_s"]["total_s"],
            "overhead": statistics.median(w["setup_s"] + w["thermal_warmup_s"] for w in windows),
            "rate": sampling / (n * production_ps),
            "measured": engine["one_off_s"]["total_s"] + before + sampling,
        }

    def crossing(shared: bool) -> tuple[float | None, str]:
        fixed = {
            key: v["one_off"] * (1 if shared else n) + n * v["overhead"]
            for key, v in numbers.items()
        }
        slower, faster = numbers["off"]["rate"], numbers["on"]["rate"]
        if slower > faster and fixed["on"] > fixed["off"]:
            return (fixed["on"] - fixed["off"]) / (n * (slower - faster)), "crossover"
        return None, "on_always_ahead" if faster <= slower else "on_never_ahead"

    shared, per_window = crossing(True), crossing(False)
    return {
        "contexts": "shared",
        "n_windows": n,
        "production_ps_actual": production_ps,
        "one_off_s_off": numbers["off"]["one_off"],
        "one_off_s_on": numbers["on"]["one_off"],
        "one_off_parts_off": {k: v for k, v in off["one_off_s"].items() if k != "total_s"},
        "one_off_parts_on": {k: v for k, v in on["one_off_s"].items() if k != "total_s"},
        "per_window_overhead_s_off": numbers["off"]["overhead"],
        "per_window_overhead_s_on": numbers["on"]["overhead"],
        "sampling_s_per_ps_off": numbers["off"]["rate"],
        "sampling_s_per_ps_on": numbers["on"]["rate"],
        "measured": {
            "off_s": numbers["off"]["measured"],
            "on_s": numbers["on"]["measured"],
            "speedup": numbers["off"]["measured"] / numbers["on"]["measured"],
        },
        "break_even_ps_per_window": {"shared": shared[0], "per_window": per_window[0]},
        "break_even_reason": {"shared": shared[1], "per_window": per_window[1]},
        "model": "wall(L) = one_off_s x (1 if shared else n_windows) + n_windows x "
        "(per_window_overhead_s + L x sampling_s_per_ps)",
        "includes": "the one-off cost of the Context(s), the per-window overhead (state switch, "
        "warm-up, thermal warm-up, the untimed sweep), the dynamics and the energy sweeps of the "
        "windows used",
        "excludes": "building the System, the equilibration on stock OpenMM, the Hamiltonian "
        "check, waiting for a quiet GPU, attempts that were discarded, Contexts that were "
        "rebuilt, and MBAR",
    }


def fep_leg_block(rng: random.Random, md: dict[str, Any], name: str) -> dict[str, Any]:
    """编 demo3 一支的结果文件（契约 v3）：在 v2 的块上换掉体系、配体、Context 的用法和比较块。
    Invent the result file of one demo3 leg (contract v3): the v2 block with the system, the
    ligand, the use of Contexts and the comparison replaced."""
    leg = LEGS_V3[name]
    block = fep_block(rng, md)
    lambdas = block["lambdas"]
    clock = [T0_UNIX + (7200.0 if name == "complex" else 21600.0)]
    engines = {
        "off": fep_engine_v3(rng, "off", lambdas, leg, clock),
        "on": fep_engine_v3(rng, "on", lambdas, leg, clock),
    }
    production_ps = block["production_ps_actual"]
    comparison = fep_comparison(engines["off"], engines["on"], md, production_ps)
    used = [
        i
        for i in range(len(lambdas))
        if i not in {e["index"] for e in comparison["windows_excluded"]}
    ]
    tts = time_to_solution(engines["off"], engines["on"], used, production_ps)
    # 旧的键保留"每个窗口一个 Context"的读法 / the older keys keep the per-window reading
    for key in ("off", "on"):
        comparison[f"setup_s_per_window_{key}"] = (
            tts[f"one_off_s_{key}"] + tts[f"per_window_overhead_s_{key}"]
        )
        comparison.pop(f"setup_breakdown_{key}", None)
    n = len(used)
    per_window = {
        key: n * comparison[f"setup_s_per_window_{key}"]
        + n * production_ps * tts[f"sampling_s_per_ps_{key}"]
        for key in ("off", "on")
    }
    comparison.update(
        time_to_solution=tts,
        break_even_ps_per_window=tts["break_even_ps_per_window"]["per_window"],
        break_even_reason=tts["break_even_reason"]["per_window"],
        sampling_plus_setup_speedup=per_window["off"] / per_window["on"],
        total_speedup_including_setup=per_window["off"] / per_window["on"],
        excludes="equilibration, the Hamiltonian check and MBAR; also the equal thermal warm-up of both arms",
        setup_conditions={"cuda_cache_disabled": True, "contexts_per_arm": 1},
        plain_md_npt_speedup_reference=None,
        plain_md_reference_rejected="no system of comparable size in the demo2 file (sample data)",
    )
    comparison.pop("break_even_ps_total_one_context", None)
    block.update(
        edge=leg["name"],
        edge_id="tyk2",
        leg=name,
        contexts="shared",
        system_source=leg["source"],
        n_atoms=leg["atoms"],
        box_nm=[6.12, 6.12, 6.12] if name == "complex" else [3.82, 3.82, 3.82],
        ligand=ligand_block_v3(leg["origin"]),
        engines=engines,
        comparison=comparison,
        run_id="20000101T000000-sample",
        system_source_files={},
        recorded_problems=[],
    )
    block["settings"]["reproduce"] = (
        "bash in_env.sh python demo3_fep_on_off.py --edge tyk2 --legs complex,solvent "
        "--contexts shared --windows 11 --prod-ps 500 --sample-ps 1 --thermal-warmup-s 10 "
        "--seed 2026   # sample data: no run was made"
    )
    block["openfe"]["atom_classes"] = {
        "unique_old_atoms": 1,
        "unique_new_atoms": 4,
        "core_atoms": 28,
        "environment_atoms": leg["atoms"] - 33,
    }
    block["openfe"]["mapped_atoms"] = 28
    return block


def binding_block(legs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """编 demo3_fep_binding.json（契约 v3）：两支的 ΔG 相减，和实验值放在一起。
    Invent demo3_fep_binding.json (contract v3): the dG of the two legs subtracted, beside the
    experiment."""
    atoms, bonds = druglike_ligand()
    posed = posed_ligand()
    engines: dict[str, Any] = {}
    for key in ("off", "on"):
        c, s = legs["complex"]["engines"][key], legs["solvent"]["engines"][key]
        engines[key] = {
            "dg_complex_kcal_mol": c["dg_kcal_mol"],
            "dg_complex_sigma": c["ddg_kcal_mol"],
            "dg_solvent_kcal_mol": s["dg_kcal_mol"],
            "dg_solvent_sigma": s["ddg_kcal_mol"],
            "ddg_bind_kcal_mol": c["dg_kcal_mol"] - s["dg_kcal_mol"],
            "ddg_bind_sigma": math.hypot(c["ddg_kcal_mol"], s["ddg_kcal_mol"]),
        }
    exp_a, exp_b = -9.54, -9.78
    wall = {
        key: sum(
            leg["comparison"]["time_to_solution"]["measured"][f"{key}_s"] for leg in legs.values()
        )
        for key in ("off", "on")
    }

    def ligand(name: str, exp: float, state: str) -> dict[str, Any]:
        hidden = "unique_new" if state == "old" else "unique_old"
        keep = [i for i, (_, role, _) in enumerate(atoms) if role != hidden]
        local = {i: k for k, i in enumerate(keep)}
        return {
            "name": name,
            "exp_dg_kcal_mol": exp,
            # the invented molecule of druglike_ligand, written out by hand
            "smiles": LIGAND_SMILES[state],
            "svg": ligand_svg(atoms, bonds, state),
            "atoms": [
                {
                    "element": atoms[i][0],
                    # 在样例蛋白的坐标系里 / in the frame of the sample protein
                    "xyz_nm": [round(v, 4) for v in posed[i]],
                    "role": "core" if atoms[i][1] == "core" else "unique",
                }
                for i in keep
            ],
            "bonds": [[local[i], local[j], 1] for i, j in bonds if i in local and j in local],
        }

    # 映射：A 的第 i 个原子对应 B 的第几个原子（两个配体各自去掉了对方独有的原子，下标因此不同）。
    # The mapping: which atom of B an atom of A corresponds to (each ligand lacks the atoms only
    # the other has, so the indices differ).
    index_a = {i: k for k, i in enumerate(i for i, a in enumerate(atoms) if a[1] != "unique_new")}
    index_b = {i: k for k, i in enumerate(i for i, a in enumerate(atoms) if a[1] != "unique_old")}
    mapping = {str(index_a[i]): index_b[i] for i, atom in enumerate(atoms) if atom[1] == "core"}
    difference = engines["on"]["ddg_bind_kcal_mol"] - engines["off"]["ddg_bind_kcal_mol"]
    combined = math.hypot(engines["on"]["ddg_bind_sigma"], engines["off"]["ddg_bind_sigma"])
    experiment = exp_b - exp_a
    return {
        "kind": "fep_binding",
        "environment": environment("demo3_fep_on_off.py"),
        "edge": {
            "target": "TYK2",
            "ligand_a": ligand("ejm_31", exp_a, "old"),
            "ligand_b": ligand("ejm_42", exp_b, "new"),
            "mapping": mapping,
            "n_mapped": len(mapping),
            "source": "sample data: an invented molecule under the names of the project's edge",
            "protein_pdb": "sample data: an invented chain, no file",
        },
        "legs": {"complex": "demo3_fep_complex.json", "solvent": "demo3_fep_solvent.json"},
        "engines": engines,
        "experiment": {
            "ddg_bind_kcal_mol": experiment,
            "source": "sample data: the two values the project's contract quotes for this edge, "
            "not read from the dataset",
        },
        "comparison": {
            "on_minus_off_kcal_mol": difference,
            "on_minus_off_combined_sigma_kcal_mol": combined,
            "on_minus_off_sigma": difference / combined,
            "off_minus_experiment_kcal_mol": engines["off"]["ddg_bind_kcal_mol"] - experiment,
            "on_minus_experiment_kcal_mol": engines["on"]["ddg_bind_kcal_mol"] - experiment,
            "off_minus_experiment_sigma": (engines["off"]["ddg_bind_kcal_mol"] - experiment)
            / engines["off"]["ddg_bind_sigma"],
            "on_minus_experiment_sigma": (engines["on"]["ddg_bind_kcal_mol"] - experiment)
            / engines["on"]["ddg_bind_sigma"],
            "wall_s_off": wall["off"],
            "wall_s_on": wall["on"],
            "time_to_solution_speedup": wall["off"] / wall["on"],
            "time_to_solution_windows": {
                name: {
                    "used": leg["comparison"]["n_windows_used"],
                    "excluded": len(leg["comparison"]["windows_excluded"]),
                }
                for name, leg in legs.items()
            },
        },
        "legs_differ_in": [],
        "reproduce": {name: leg["settings"]["reproduce"] for name, leg in legs.items()},
        "windows": {
            name: {
                "n_windows": leg["n_windows"],
                "production_ps_actual": leg["production_ps_actual"],
                "contexts": leg["contexts"],
            }
            for name, leg in legs.items()
        },
        "note": "sample data: invented numbers. In a real run: one edge with windows of a few "
        "hundred ps, a comparison of ON with OFF and a plausibility check against experiment, "
        "not a converged prediction",
    }


# ---- the structures of the 3D views -------------------------------------------------------------

SAMPLE_SOURCE = "sample data: an invented chain, not a structure file"


def _solvated_lines(
    chains: Sequence[tuple[str, list[dict[str, Any]], Sequence[float]]], box_edge: float
) -> list[str]:
    """The lines of a small "solvated PDB file" around the given chains: a CRYST1 record, per
    chain an ACE cap, the atoms and an NME cap, then a few water molecules and an ion.

    Each chain is (chain id, atoms of sample_protein(), shift in angstrom). The caps, the water
    and the ion are there for the collector's reader to leave out, exactly as it does with a
    real file; their coordinates are placeholders outside the protein."""
    lines = ["REMARK   1 SAMPLE DATA: AN INVENTED CHAIN, NOT A STRUCTURE FILE"]
    lines.append(
        "CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1"
        % (box_edge, box_edge, box_edge)
    )
    serial = 0

    def record(
        kind: str,
        name: str,
        resname: str,
        chain: str,
        resid: int,
        xyz: Sequence[float],
        element: str,
    ) -> None:
        nonlocal serial
        serial += 1
        lines.append(cr.pdb_line(kind, serial, name, resname, chain, resid, xyz, element) + "  ")

    for chain, atoms, shift in chains:
        first = [10.0 * atoms[0]["xyz"][k] + shift[k] for k in range(3)]
        record("HETATM", "CH3", "ACE", chain, 0, [first[0] - 2.4, first[1], first[2]], "C")
        for atom in atoms:
            xyz = [10.0 * atom["xyz"][k] + shift[k] for k in range(3)]  # nm -> angstrom
            record(
                "ATOM", atom["name"], atom["resname"], chain, atom["resid"], xyz, atom["element"]
            )
        last = [10.0 * atoms[-1]["xyz"][k] + shift[k] for k in range(3)]
        record(
            "HETATM",
            "N",
            "NME",
            chain,
            atoms[-1]["resid"] + 1,
            [last[0] + 2.4, last[1], last[2]],
            "N",
        )
        lines.append("TER")
    for index in range(4):
        corner = [0.2 * box_edge + 1.7 * index, 0.1 * box_edge, 0.1 * box_edge]
        record("HETATM", "O", "HOH", "W", index + 1, corner, "O")
        record("HETATM", "H1", "HOH", "W", index + 1, [corner[0] + 0.96, corner[1], corner[2]], "H")
        record(
            "HETATM",
            "H2",
            "HOH",
            "W",
            index + 1,
            [corner[0] - 0.24, corner[1] + 0.93, corner[2]],
            "H",
        )
    record("HETATM", "NA", "NA", "W", 5, [0.4 * box_edge, 0.1 * box_edge, 0.1 * box_edge], "NA")
    lines.append("END")
    return lines


def structures_block(md: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any]:
    """编 "structures" 块（3D 视图画的东西），走的是 collect_results.py 读真实文件的同一套函数。
    Invent the "structures" block (what the 3D views draw) through the very functions
    collect_results.py reads real files with.

    三个靶点有结构（mcl1、tyk2 是那条编出来的链，cdk2 是它的两份拷贝、两条链，第二条放在隔壁的周期
    映像里，让"把链搬回到一起"也有东西可试）；其余的靶点没有，页面要能画出"没有结构"。结合口袋是同一条
    链加上汇总块里的两个配体。
    Three targets have a structure (mcl1 and tyk2 are the invented chain, cdk2 two copies of it
    as two chains, the second one placed in the neighbouring periodic image so that moving chains
    together has something to work on); the other targets have none, and the page must be able to
    show "no structure". The binding site is the same chain with the two ligands of the summary."""
    atoms, _bonds = sample_protein()
    systems = {system["name"]: system for system in md["systems"]}
    box = 60.0  # angstrom; invented, like everything here
    # the second chain of the complex: turned by 180 degrees about x and set beside the first,
    # then moved one box edge along y (the image a solvated file may hold it in)
    turned = [dict(atom, xyz=[atom["xyz"][0], -atom["xyz"][1], -atom["xyz"][2]]) for atom in atoms]
    layouts: dict[str, list[tuple[str, list[dict[str, Any]], Sequence[float]]]] = {
        "mcl1": [("A", atoms, (0.0, 0.0, 0.0))],
        "tyk2": [("A", atoms, (0.0, 0.0, 0.0))],
        "cdk2": [("A", atoms, (0.0, 0.0, 0.0)), ("B", turned, (30.0, box, 0.0))],
    }
    targets: dict[str, Any] = {}
    for name, chains in layouts.items():
        system = systems[name]
        entry = cr.target_structure(
            _solvated_lines(chains, box),
            # the name of the real target with what is drawn under it said beside it
            "%s (sample data: an invented chain)" % system["description"].split(" (")[0],
            SAMPLE_SOURCE,
        )
        assert entry is not None
        # the solvated system of the sample exists as a number only: the atom count of the table
        entry["n_atoms_system"] = system["n_atoms"]
        targets[name] = entry
    edge = binding["edge"]
    site = cr.site_structure(
        _solvated_lines([("A", atoms, (0.0, 0.0, 0.0))], box),
        SAMPLE_SOURCE,
        "%s (sample data: an invented chain and an invented molecule)" % edge["target"],
        cr.ligand_from_binding(edge["ligand_a"]),
        cr.ligand_from_binding(edge["ligand_b"]),
        {int(i): int(j) for i, j in edge["mapping"].items()},
        "sample data: an invented molecule",
    )
    assert site is not None
    site["same_chain_as"] = cr.same_chain(site["pdb"], targets, site["target"])
    return {"targets": targets, "tyk2_site": site}


def round_floats(obj: Any, digits: int = 7) -> Any:
    """把浮点数截到 digits 位有效数字：样例文件要提交进 git，不必带 17 位小数。时间戳原样保留。
    Round every float to `digits` significant digits: the sample is committed to git and has no
    use for 17 decimals. Time stamps (timed_window_unix) are kept as they are."""
    if isinstance(obj, float):
        return float(f"{obj:.{digits}g}")
    if isinstance(obj, dict):
        return {
            key: value if key == "timed_window_unix" else round_floats(value, digits)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [round_floats(value, digits) for value in obj]
    return obj


def build(shape: str = "v3") -> dict[str, Any]:
    """生成整个样例数据对象；shape 是 "v3"（现在的 demo 写出的形状）或 "v2"（上一版的形状）。
    Build the whole sample data object; `shape` is "v3" (what the demos write now) or "v2" (the
    previous shape)."""
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}, not {shape!r}")
    rng = random.Random(SEED)
    md = md_block(rng, shape)
    demo1 = md_validation_block(rng, shape)
    # demo1 记录不了恒温器的设定温度：和收集器对真实文件做的一样，从 demo2 的 settings 取（两个块的
    # cupo_common.py 指纹相同）。
    # A demo1 file records no set point of its thermostat: taken from demo2's settings by the
    # very rule the collector applies to real files (both blocks fingerprint the same
    # cupo_common.py).
    cr.adopt_set_point(demo1, md)
    data: dict[str, Any] = {
        "generated": "2000-01-01T00:00:00+00:00",
        "source": "sample",
        "note": "SYNTHETIC SAMPLE DATA written by scripts/make_sample.py - not a measurement",
        "results_dir": None,
        "simulated": False,
        "environment": md["environment"],
        "md_validation": round_floats(demo1),
        "md": round_floats(md),
        "notices": [],
    }
    if shape == "v2":
        data.update(
            frames=frames_block(),
            fep=round_floats(fep_block(rng, md)),
            fep_legs=None,
            fep_binding=None,
            structures=None,
        )
    else:
        legs = {name: fep_leg_block(rng, md, name) for name in LEGS_V3}
        binding = round_floats(binding_block(legs))
        data.update(
            frames=frames_block_protein(),
            fep=None,
            fep_legs={name: round_floats(block) for name, block in legs.items()},
            fep_binding=binding,
            structures=structures_block(md, binding),
        )
    return data


def main(argv: list[str] | None = None) -> int:
    """生成并写出样例数据；返回退出码。 / Generate and write the sample data; returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Write the SYNTHETIC sample data set of the dashboard."
    )
    parser.add_argument(
        "--shape",
        choices=SHAPES,
        default="v3",
        help="v3: what the demos write now (default); v2: the previous shape",
    )
    parser.add_argument(
        "--out", type=Path, default=OUT, help="output JSON (default: src/data/sample.json)"
    )
    args = parser.parse_args(argv)
    data = build(args.shape)
    # a temporary file first, then a replace: a bundler that reads the file never sees half of it
    cr.write_atomic(args.out, data)
    print(
        f"make_sample: wrote {args.out} ({args.out.stat().st_size} bytes, synthetic, "
        f"shape {args.shape})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
