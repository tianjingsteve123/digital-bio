#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
plot_on_off.py -- 把三个 demo 的结果画成 "cuPotential ON vs OFF" 图
                  Draw the "cuPotential ON vs OFF" figures from the results of the three demos
=============================================================================================

[中文]
每个结果文件一张图（数据契约 v2 和 v3；旧格式 v1 的文件也能画，图里会注明是旧格式）：
    plot_validation  demo1  温度、密度随时间的变化 + 后半段的分布；两条路径之差用"合并块标准误"的
                            倍数表示；含输出的速度（p50，p05 到 p95，每条路径只跑一次）；有
                            demo1_frames.json 时再加两个结构子图：C-alpha 的 RMSD（最优叠合到第一帧）
                            随时间的变化、每个残基的 C-alpha RMSF，并写明轨迹多长
    plot_md          demo2  体系按组排（JACS / FEP+ benchmark set、参照体系），组内按原子数排。文件里有
                            的每个系综一个速度子图（缺省只有 NPT）：中位数、上下界（按 bounds_kind
                            命名）、加速比及其包络和各次重复的范围，标记和说明写在数的旁边（说明不是
                            标记）；每瓦速度；加速比随原子数的变化，NVIDIA 公布的范围作为中性的背景；
                            每个 Context 的启动时间；单点能量/力的一致性；三种算法相对"收敛参考"的力误差
    plot_fep         demo3  每一支一张。到拿到结果要等多久：每条路径实测的总时间拆成一次性开销（建
                            Context、首次使用、第一遍能量重算）、每个窗口的开销、动力学、能量重算，
                            以及各部分的比值；time_to_solution 的模型：两种 Context 用法、两个盈亏平衡点
                            （线性外推，图里写明）；每个窗口的速度（计时片段的 p05 到 p95）和加速比；
                            自由能及其差值；沿 lambda 的自由能曲线；MBAR 重叠矩阵；正向/反向收敛曲线；
                            每个 lambda 状态上的哈密顿量检查，对着限值
    plot_binding     demo3  结合自由能汇总（demo3_fep_binding.json）：这条边（两个配体的二维画法、改变的
                            原子）；两个引擎的 ddG_bind 和实验值；每一支的 ΔG；ON 减 OFF（以合成标准误
                            为单位）；每个引擎离实验值多少 kcal/mol（旁边写出它是这个引擎自己的 MBAR
                            标准误的几倍，不下结论）；两支合计的"到拿到结果的时间"和它的比值。图里
                            总是写明：这是一条边、窗口有多长、不是收敛的预测
demo 跑完会自动调用这些函数；也可以单独运行，从 JSON 重画（不用重跑模拟，也不需要 GPU）：
    python plot_on_off.py                    # 重画 results/ 里每个有 JSON 的图
    python plot_on_off.py results --theme dark
    python plot_on_off.py results/demo2_md_on_off.json
每张图写出同名的 .png（200 dpi）、.svg 和 .csv（图的"表格视图"；深色主题的图和浅色的共用一个
.csv）。图里的文字全部是英文：matplotlib 的默认字体 DejaVu Sans 没有中文字形。

图里的每个数都由数据算出，标题也是：没有任何一个数是写死的，换一份结果文件，句子跟着变。标题只说
一个结论和它的限定（两行以内），次要的数写在标题下面的导语里。被标记的测量（runs[ens].clean 为
false、受干扰的窗口、哈密顿量检查没过的那一支、"incomplete"、stage 不是 complete、模拟运行、安静
等待预算用完）画成空心，并在数的旁边、标题和脚注里写明；标题从不在不说明的情况下引用被标记的数。
缺了哪一块数据（一支、汇总、帧文件、某个字段），对应的子图就写明缺什么，不抛异常。脚注里
"drawn by" 后面是画图时这个文件自己的指纹，不是测量时记下的那个。

本文件的注释里没有任何测量结果：许可证（2.12 条）规定，未经 NVIDIA 事先书面许可，不得向第三方分发
或披露 cuPotential 的性能、基准、精度或功能数据，而源文件是进 git 的。注释里出现的数只有三类：
代码用到的阈值和常数、NVIDIA 公开材料里的数（注明出处）、以及和 GPU 无关的数（字号、英寸、颜色的
对比度）。

[English]
One figure per result file (data contracts v2 and v3; a file in the older v1 format is still
drawn and the figure says that it is an older format):
    plot_validation  demo1  temperature and density against time plus their distributions over
                            the second half; the difference between the arms in units of the
                            combined block standard error; throughput including reporting (p50,
                            p05 to p95, one run per arm); with a demo1_frames.json two structural
                            panels as well: the C-alpha RMSD (after optimal superposition on the
                            first frame) against time and the C-alpha RMSF of every residue, with
                            the length of the trajectory stated
    plot_md          demo2  the systems in groups (JACS / FEP+ benchmark set, reference systems)
                            and by atom count inside a group. One throughput panel for every
                            ensemble in the file (NPT only by default): median, bounds (named by
                            bounds_kind), speedup with its envelope and the per-repeat range, and
                            flags and notes next to the numbers (a note is not a flag); throughput
                            per watt; speedup against the number of atoms with the range NVIDIA
                            published as neutral context; start-up time per Context; single-point
                            agreement of energy and forces; the force error of the three engines
                            against a converged reference
    plot_fep         demo3  one per leg. The time to solution: the measured total of each arm
                            split into the one-off cost (Context creation, first use, first
                            energy sweep), the per-window overhead, the dynamics and the energy
                            re-evaluation, with the ratio of every part; the model of
                            time_to_solution for both ways of using Contexts with both
                            break-evens (a linear extrapolation, labelled as one); throughput
                            (p05 to p95 of the timed chunks) and speedup per window; the free
                            energy and its difference; the profile along lambda; the MBAR overlap
                            matrices; the forward / reverse convergence curves; the Hamiltonian
                            check at every lambda state against its limits
    plot_binding     demo3  the binding summary (demo3_fep_binding.json): the edge (the 2D
                            depiction of the two ligands and the atoms that change); ddG_bind of
                            both engines with the experimental value; the ΔG of each leg; ON minus
                            OFF (in combined standard errors); the distance of each engine from
                            experiment in kcal/mol (with its size in the engine's own MBAR
                            standard errors next to it, without a verdict); the time to solution
                            of both legs and its ratio. The figure always states that this is one
                            edge, how long its windows are, and that it is not a converged
                            prediction
The demos call these functions when they finish; the script also runs on its own and redraws
from the JSON (no simulation is repeated and no GPU is needed; commands above). Every figure is
written as .png (200 dpi), .svg and .csv (the table view of the figure; a dark figure shares the
.csv of the light one) under one name. All text inside a figure is English: DejaVu Sans,
matplotlib's default font, has no CJK glyphs.

Every number in a figure is computed from the data, and so is the title: no number is written
by hand, and with another result file the sentences follow. The title holds one finding with its
qualifier (two lines at most), and the secondary numbers are in the lead below it. A flagged
measurement (runs[ens].clean false, a disturbed window, a leg whose Hamiltonian check failed,
"incomplete", a stage other than complete, a simulated run, an exhausted quiet-wait budget) is
drawn hollow and named next to its number, in the title and in the notes; the title never quotes
a flagged number without saying so. Whatever part of the data is missing (a leg, the summary, the
frames file, a single field), the panel concerned says what is missing; nothing raises. "drawn
by" in the footer is followed by the fingerprint this file has when the figure is drawn, not by
the one recorded with the measurement.

The comments of this file hold no measurement: under the licence (section 2.12) the performance,
benchmark, accuracy or functionality data of cuPotential must not be distributed or disclosed to
third parties without NVIDIA's prior written permission, and the sources are tracked by git.
The numbers that do appear in comments are of three kinds: thresholds and constants the code
uses, numbers from NVIDIA's public material (with their source), and numbers that have nothing
to do with a GPU (font sizes, inches, colour contrasts).

配色 / colours
    颜色只表示一件事：OFF = 蓝，ON = 绿。加速比、差值这类"导出量"用文字色（中性）。这一对颜色在
    浅色、深色两种背景上都用 dataviz 的 validate_palette.js 校验过（亮度带、彩度下限、红绿色盲下的
    色差约 29、与背景的对比度 >= 3:1）。再加橙、紫两种颜色的四色方案通不过"任意两两可分"的检查
    （浅色背景上橙与绿在绿色盲下只差 3.6，深色背景上紫与蓝在红色盲下只差 1.9），所以 NVT / NPT
    两条线用线型和标记形状区分，而不是再加两种颜色。采样之前的各段（建 Context、首次使用、第一遍
    能量重算、每个窗口的开销）用中性灰的四个台阶（validate_palette.js --ordinal，两种背景上都
    通过）：灰 = 采样之前，彩色 = 采样。benchmark 自己加的那段热身单独画成一段，用网格色填充、外面
    一圈细线（填充太淡，靠细线看出它）：它不是引擎的开销。形状也只表示一件事：空心 = 被标记（受
    干扰 / 不干净 / 超出限值），圆 = Prolate 或 OFF，菱形 = PME 分裂。说明（notes）不是标记，不改变
    点的画法。实线 = 测到的或这次运行的用法，虚线 = 来自别处的参照值、限值，或没有跑过的另一种
    用法。
    Colour means one thing only: OFF = blue, ON = green. Derived quantities (speedup, differences)
    wear neutral ink. The pair was validated on the light and on the dark surface with the dataviz
    validate_palette.js (lightness band, chroma floor, a colour difference of about 29 under
    red-green deficiency, contrast >= 3:1 against the surface). A four-colour scheme with orange
    and violet added fails the all-pairs check (on the light surface orange against green is 3.6
    under deuteranopia; on the dark surface violet against blue is 1.9 under protanopia), which
    is why the NVT and NPT lines differ by dash pattern and marker shape instead of by two more
    hues. What an arm pays before it samples (Context creation, first use, first energy sweep,
    per-window overhead) wears four steps of neutral gray (validate_palette.js --ordinal passes on
    both surfaces): gray = before sampling, colour = sampling. The thermal warm-up that the
    benchmark adds itself is drawn apart, in the grid colour inside a hairline outline (the
    outline carries it where the fill is too faint): it is no cost of an engine. Shape means one
    thing only as well: hollow = flagged (disturbed / not clean / outside its limit), circle =
    Prolate or OFF, diamond = PME splitting. A note is not a flag and leaves a marker as it is. A
    solid line is measured or the mode of this run; a dashed one is a reference from elsewhere, a
    limit, or the mode that was not run.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import hashlib
import json
import math
import numbers
import os
import re
import sys
import textwrap
import time
import traceback
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib

# 必须在导入 pyplot 之前选 Agg：WSL、Cursor 任务、CI 里都没有显示器。
# Agg has to be chosen before pyplot is imported: WSL, a Cursor task and CI have no display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402  (matplotlib 自身的依赖 / a dependency of matplotlib itself)
from matplotlib import patheffects  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator  # noqa: E402

Json = dict[str, Any]
Theme = dict[str, Any]

HERE = os.path.dirname(os.path.abspath(__file__))
# 默认目录从脚本自己的位置算，不看当前工作目录：Cursor 任务的工作目录不一定是项目目录。
# The default folder comes from the script's own location, not from the working directory: a
# Cursor task does not necessarily start in the project folder.
DEFAULT_RESULTS = os.path.join(HERE, "results")
DPI = 200

# ---------------------------------------------------------------------------------- themes
# 每个主题的颜色都是单独选的，深色主题不是把浅色主题自动反色。
#   off / on            分类色（validate_palette.js，两种背景上都全部 PASS）
#   off_soft / on_soft  同一色相的第二个台阶：堆叠条里的"能量重算"段
#                       （validate_palette.js --ordinal）
#   ramp                重叠矩阵用的中性单色渐变：浅色主题里越大越深，深色主题里越大越亮。
#                       不用蓝色渐变，因为蓝色在这些图里就是 OFF。校验器确认了亮度单调、相邻台阶
#                       间隔足够；它对"离散有序色"要求的最浅一端对比度 >= 2:1 这里不满足，也不
#                       适用：连续渐变里"接近 0"的一端本来就该退到背景里。
# Each theme has its own selected colours; dark is not an automatic inversion of light.
#   off / on            the categorical pair (validate_palette.js: every check passes on both
#                       surfaces)
#   off_soft / on_soft  a second step of the same hue: the energy re-evaluation segment of the
#                       stacked bars (validate_palette.js --ordinal)
#   ramp                the neutral one-hue ramp of the overlap matrices: more is darker on
#                       light, more is lighter on dark. Not a blue ramp, because blue means OFF
#                       everywhere in these figures. The validator confirms a monotone
#                       lightness with sufficient steps; its 2:1 contrast floor for the lightest
#                       end of a discrete ordinal ramp is not met here and does not apply: in a
#                       continuous ramp the near-zero end is meant to recede into the surface.
#   setup / setup_soft  启动各阶段用的中性灰台阶，共四级。setup 的顺序是（建 Context，预热，首次使用）：
#                       离背景最远的那一级给"首次使用"。setup_soft 是离背景
#                       最近的一级，给热身：它两路一样长，是 benchmark 自己加的一段，最不该抢眼。四级
#                       一起过 validate_palette.js --ordinal：亮度单调、相邻台阶间隔 >= 0.06、最浅
#                       一端对比度 >= 2:1。
#                       four steps of neutral gray for the phases of the set-up. setup holds three
#                       of them in the order (Context creation, warm-up, first use): the step
#                       farthest from the surface goes to the first use. setup_soft is the step
#                       nearest the surface and goes to the thermal warm-up: equal in both arms
#                       and added by the benchmark itself, it should stand out least. The four
#                       together pass validate_palette.js --ordinal: monotone lightness, adjacent
#                       steps >= 0.06 apart, the end nearest the surface at >= 2:1 contrast.
THEMES: dict[str, Theme] = {
    "light": {
        "surface": "#fcfcfb",
        "text": "#0b0b0b",
        "text2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "off": "#2a78d6",
        "on": "#5fa300",
        "off_soft": "#86b6ef",
        "on_soft": "#94c33e",
        "ramp": ("#f0efec", "#c3c2b7", "#898781", "#52514e", "#1f1f1e"),
        "setup": ("#86847d", "#63615c", "#3d3d3a"),
        "setup_soft": "#a9a79e",
    },
    "dark": {
        "surface": "#1a1a19",
        "text": "#f0efec",
        "text2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#4a4a46",
        "off": "#3987e5",
        "on": "#6aa800",
        "off_soft": "#184f95",
        "on_soft": "#3f6400",
        "ramp": ("#232322", "#52514e", "#898781", "#c3c2b7", "#f0efec"),
        "setup": ("#85837c", "#aaa8a0", "#d4d3ca"),
        "setup_soft": "#62615d",
    },
}

ARM_LABEL = {"off": "cuPotential OFF (stock OpenMM)", "on": "cuPotential ON"}
ARM_SHORT = {"off": "OFF", "on": "ON"}
ARMS = ("off", "on")

# 画进图里的字号（pt）。图宽 13.5-15 英寸；缩到 1500 px 宽的网页上，9 pt 约等于 12 px。
# Font sizes (pt) inside a figure. The figures are 13.5 to 15 inches wide; scaled to a web page
# 1500 px wide, 9 pt comes out at about 12 px.
F_TITLE, F_SUB, F_PANEL, F_SMALL, F_NOTE, F_FOOT = 16.0, 10.0, 11.5, 9.0, 8.5, 8.0
# 导语（标题下面那一句带次要数字的话）的字号：比副标题大一点，不加粗。
# The size of the lead (the sentence with the secondary numbers below the title): a little larger
# than the sub-title and not bold.
F_LEAD = 11.0

# 版面尺寸（英寸） / layout sizes (inches):
#   MARGIN        图两侧给标题、脚注留的边距 / side margin of the title and the footer
#   HEAD          子图上方的一条：标题、副标题、图例 / band above a panel: title, sub-title, legend
#   HEAD_COMPACT  同上，但这一行子图都没有图例 / the same for a row of panels without legends
#   XBAND         子图下方的一条：刻度和轴标题 / band below a panel: tick labels and axis label
MARGIN, HEAD, HEAD_COMPACT, XBAND = 0.42, 0.80, 0.60, 0.50

DASH = (0, (4.0, 2.4))  # 一对线里的第二条 / the second line of a pair
REF_DASH = (
    0,
    (3.0, 2.2),
)  # 参照值（不是网格：网格一律实线） / a reference value (never a grid line)

RC: dict[str, Any] = {
    # DejaVu Sans 随 matplotlib 一起安装，所以排版（文字宽度的测量）在任何机器上都一样。
    # DejaVu Sans ships with matplotlib, so the layout (measured text widths) is the same anywhere.
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": True,
    "mathtext.default": "regular",
    # SVG 里的文字转成轮廓：在没有这个字体的 Windows 浏览器里看也不会变形。
    # Text becomes outlines in the SVG: it looks the same in a Windows browser without the font.
    "svg.fonttype": "path",
}

# NVIDIA 公布的数字（upstream/README.md 里那张柱状图的说明文字）：OpenMM 8.4.0 + cuPotential 相对
# 原版的加速比，NPT、混合精度、6 个 24k-409k 原子的体系、7 种 GPU（RTX PRO 6000 Blackwell Server、
# L40S、A10、T4、B200、H100 PCIe、A100 PCIe）；每种 GPU 上最大的加速比在 2.64x 到 3.99x 之间。
# 这个范围只是背景参照，不是要达到的目标：一次运行的 GPU 不一定是这七种之一（见下面的 PUBLISHED_GPUS）。
# NVIDIA's published numbers (the alt text of the bar chart in upstream/README.md): the speedup of
# OpenMM 8.4.0 with cuPotential over stock, NPT, mixed precision, six systems of 24k to 409k atoms
# on seven GPUs (RTX PRO 6000 Blackwell Server, L40S, A10, T4, B200, H100 PCIe, A100 PCIe); the
# largest speedup on each GPU lies between 2.64x and 3.99x. The box is context and not a target:
# the GPU of a run need not be one of the seven (see PUBLISHED_GPUS below).
PUBLISHED = {"low": 2.64, "high": 3.99, "atoms_low": 24_000.0, "atoms_high": 409_000.0}
# 那七种 GPU 的型号里能用来认出它们的词（大写）；"The GPU of this run is not one of the seven" 这句话
# 只有在本次运行的 GPU 名字里一个都没有时才写。
# The words (upper case) by which the model names of those seven GPUs are recognised; the sentence
# "The GPU of this run is not one of the seven" is written only when the name of the GPU of this
# run contains none of them.
PUBLISHED_GPUS = ("6000", "L40S", "A10", "T4", "B200", "H100", "A100")

# 插件测试里写的典型值（upstream/plugins/openmm/tests/test_far_exceptions.py 的注释）：Prolate 分裂
# 相对原版 PME，能量约 2.5e-5、力约 5e-4。它们是两种库仑分解各自截断误差之差的量级，不是合格线。
# Typical values quoted in the plugin's tests (a comment in upstream/plugins/openmm/tests/
# test_far_exceptions.py): about 2.5e-5 (energy) and 5e-4 (force) for the Prolate splitting
# against stock PME. They give the size of the difference between the truncation errors of two
# Coulomb decompositions; they are not pass marks.
TEST_SUITE_TYPICAL = {"rel_energy_diff": 2.5e-5, "rel_force_rmse": 5e-4}

LICENCE_NOTE = (
    "cuPotential licence, section 2.12: its performance, benchmark, accuracy or functionality "
    "data must not be distributed or disclosed to third parties without NVIDIA's prior written "
    "permission."
)
SIMULATED_NOTE = (
    "SIMULATED RUN: the ON arm is stock OpenMM behind the plugin's API (cupo_sim.py). Nothing in "
    "this figure is a cuPotential measurement; the ON / OFF ratios carry no information about "
    "cuPotential."
)
SIMULATED_HEADLINE = (
    "SIMULATED run: the ON arm is stock OpenMM behind the plugin's API, so no ratio here says "
    "anything about cuPotential"
)
WATERMARK = "SIMULATED\nNOT A CUPOTENTIAL MEASUREMENT"

# 契约 v2 里的标记名 -> 写进图里的短语。没列在这里的标记把下划线换成空格后照样写出来。
# The flag names of contract v2 -> the words written into a figure. A flag that is not listed here
# is still written, with its underscores turned into spaces.
FLAG_TEXT = {
    "disturbed": "disturbed",
    "quiet_check_unavailable": "no quiet check",
    "unstable": "unstable",
    "repeats_disagree": "repeats disagree",
    "noisy": "noisy",
    "cpu_contention": "CPU contention",
    "non_finite": "non-finite",
    "clock_mismatch": "clock mismatch",
    "missing_arm": "missing arm",
}
# 契约里的说明名（runs[ens].notes）-> 写进图里的短语。说明不是标记：带说明的运行仍然可以是干净的。
# The note names of the contract (runs[ens].notes) -> the words written into a figure. A note is
# not a flag: a run that carries a note can still be clean.
NOTE_TEXT = {"clock_mismatch": "GPU clock mismatch"}
# 组名等于它（不分大小写）的体系是"参照体系"，不进标题的结论；其余的组里第一个是标题说的那一组。
# A system whose group has this name (case-insensitive) is a reference system and stays out of
# the finding of the title; of the other groups the first is the one the title speaks about.
REFERENCE_GROUP = "reference"
# "repeats_disagree" 的阈值（契约 B）：各次重复的中位数的 (max - min) / median 超过 10 %。旧格式的
# 文件没有 flags，图自己按同一个阈值推出来。
# The threshold of "repeats_disagree" (contract B): (max - min) / median of the per-repeat medians
# above 10 %. A file in the older format has no flags, and the figure derives them with the same
# threshold.
REPEATS_DISAGREE_PCT = 10.0
OLDER_FORMAT = "older file format (before data contract v2)"


# ==============================================================================================
# 1. 小工具：数值、格式 / small helpers: numbers and formatting
# ==============================================================================================
def _num(value: Any) -> float | None:
    """有限的实数返回 float，其余（None、NaN、inf、字符串、bool）返回 None。
    A finite real number as float; None for anything else (None, NaN, inf, strings, bool).

    JSON 里的 null 来自 write_json 对非有限浮点数的替换，所以图里每个数都要先过这一关。
    A null in the JSON is what write_json puts in place of a non-finite float, so every number
    passes through here before it is drawn."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _pos(value: Any) -> float | None:
    """严格大于 0 的有限数，否则 None（对数坐标轴只能画正数）。
    A finite number strictly above zero, otherwise None (a log axis takes positive values only)."""
    number = _num(value)
    return number if number is not None and number > 0.0 else None


def _nan(value: Any) -> float:
    """有限数原样返回，其余变成 NaN：matplotlib 遇到 NaN 会断开线条，正好表示"这里没有数据"。
    The finite number itself, NaN for anything else: matplotlib breaks a line at NaN, which is
    exactly how a missing value should look."""
    number = _num(value)
    return float("nan") if number is None else number


def _dig(obj: Any, *keys: Any) -> Any:
    """沿着 keys 逐层取值；中途缺键或类型不对就返回 None，不抛异常。
    Walk into nested dicts / lists along keys; None when a key is missing or a level has the
    wrong type, never an exception."""
    for key in keys:
        if isinstance(obj, dict):
            obj = obj.get(key)
        elif isinstance(obj, (list, tuple)) and isinstance(key, int) and 0 <= key < len(obj):
            obj = obj[key]
        else:
            return None
    return obj


def _dict(obj: Any) -> Json:
    """obj 是 dict 就原样返回，否则返回空 dict。 / obj itself when it is a dict, otherwise {}."""
    return obj if isinstance(obj, dict) else {}


def _list(obj: Any) -> list[Any]:
    """obj 是 list / tuple 就转成 list，否则返回空 list。
    obj as a list when it is a list or tuple, otherwise []."""
    return list(obj) if isinstance(obj, (list, tuple)) else []


def _fmt(value: Any, spec: str = ".2f", na: str = "n/a") -> str:
    """按 spec 格式化一个数；缺失时返回 na；负号用排版用的减号。
    Format a number with spec; na when it is missing; the minus sign is the typographic one."""
    number = _num(value)
    return na if number is None else format(number, spec).replace("-", "−")


def _sci(value: Any, na: str = "n/a") -> str:
    """科学计数法的短写法，例如 2.5e-5。 / Short scientific notation such as 2.5e-5."""
    number = _num(value)
    if number is None:
        return na
    if number == 0.0:
        return "0"
    exponent = math.floor(math.log10(abs(number)))
    mantissa = number / 10.0**exponent
    if abs(round(mantissa, 1)) >= 10.0:
        mantissa, exponent = mantissa / 10.0, exponent + 1
    return ("%.1fe%d" % (mantissa, exponent)).replace("-", "−")


def _times(value: Any, na: str = "n/a") -> str:
    """倍数的写法：1.25x、12.5x。 / A ratio as text: 1.25x, 12.5x."""
    number = _num(value)
    if number is None:
        return na
    return ("%.2fx" if number < 10.0 else "%.1fx") % number


def _count(value: float) -> str:
    """带千位分隔符的整数：12,345。 / An integer with thousands separators: 12,345."""
    return "{:,.0f}".format(value)


def _ratio(numerator: Any, denominator: Any) -> float | None:
    """两个有限数之比；任何一个缺失或分母不为正时返回 None。
    The ratio of two finite numbers; None when either is missing or the denominator is not
    positive."""
    top, bottom = _num(numerator), _pos(denominator)
    return None if top is None or bottom is None else top / bottom


def _clip(text: Any, limit: int) -> str:
    """把文字截到 limit 个字符以内（多出的用 ... 代替），并去掉换行。
    Cut text to at most limit characters (an ellipsis replaces the rest) and drop line breaks."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: max(1, limit - 3)].rstrip() + "..."


def _ascii(text: Any) -> str:
    """把字体里没有的字符换成 ?：结果文件里的错误信息可能含中文，而图里的字体没有中文字形。
    Replace characters the font cannot draw by ?: an error message stored in the results may
    contain Chinese, and the figure font has no CJK glyphs."""
    return "".join(ch if ord(ch) < 0x2E80 else "?" for ch in str(text))


def _median(values: Sequence[Any]) -> float | None:
    """有限数的中位数；没有数时返回 None。
    The median of the finite numbers; None when there is none."""
    finite = sorted(v for v in (_num(x) for x in values) if v is not None)
    if not finite:
        return None
    mid = len(finite) // 2
    return finite[mid] if len(finite) % 2 else 0.5 * (finite[mid - 1] + finite[mid])


def _faster(ratio: float) -> str:
    """把一个 ON/OFF 速度比写成一句话里的片段："<数>x faster"（比值不小于 1.05）、"<数>x slower"
    （比值不大于 0.95，写的是它的倒数）、"as fast (<数>x)"（两者之间）。小数位数和图里的大数字
    （_times）一样，同一个比值在标题和子图里不会写成两个样子。
    A speed ratio of ON over OFF as a phrase: "<number>x faster" (a ratio of 1.05 or more),
    "<number>x slower" (0.95 or less; the number is its inverse), "as fast (<number>x)" (in
    between). The decimals are those of the large numbers in the panels (_times), so that one
    ratio is never written in two ways in the title and in a panel."""
    if ratio >= 1.05:
        return "%s faster" % _times(ratio)
    if ratio <= 0.95:
        return "%s slower" % _times(1.0 / ratio)
    return "as fast (%s)" % _times(ratio)


def _arrow(text: Any) -> str:
    """把名字里的 ASCII 箭头 " -> " 换成排版用的 " → "（一条边的名字写进图里之前都过这一关）。
    The ASCII arrow " -> " of a name as the typographic " → " (the name of an edge passes through
    here before it enters a figure)."""
    return str(text).replace(" -> ", " → ")


def _decimals_of(sigma: Any, least: int = 0, most: int = 6) -> int:
    """让 sigma 写出两位有效数字要几位小数（限制在 least 到 most 之间）；sigma 缺失时是 least。
    The number of decimals that show sigma with two significant digits (kept between least and
    most); least when sigma is missing."""
    number = _pos(sigma)
    if number is None:
        return least
    return min(most, max(least, 1 - math.floor(math.log10(number))))


def _diff_text(diff: Any, sigma: Any, digits: int = 2) -> str:
    """带正负号的差值，舍入到它的标准误的两位有效数字（标准误在 100 以上时舍入到十位、百位）；没有
    标准误时用 digits 位小数。
    A signed difference rounded to the two significant digits of its standard error (to tens or
    hundreds when the error is 100 or more); digits decimals without a standard error."""
    number, error = _num(diff), _pos(sigma)
    if number is None:
        return "n/a"
    if error is None:
        return _fmt(number, "+.%df" % digits)
    places = 1 - math.floor(math.log10(error))
    return _fmt(round(number, places), "+.%df" % max(0, min(6, places)))


def _ratio_words(ratio: Any) -> tuple[str, str]:
    """把"OFF 的时间 / ON 的时间"拆成 (数字, 词)：("<数>x", "faster")、("<数>x", "slower")、
    ("<数>x", "same")，数字由 _times 写出，界限和 _faster 相同（1.05 和 0.95）；缺失时是
    ("n/a", "")。
    A ratio of OFF time over ON time as (number, word): ("<number>x", "faster"),
    ("<number>x", "slower"), ("<number>x", "same"), the number as _times writes it and with the
    bounds of _faster (1.05 and 0.95); ("n/a", "") when it is missing.

    小于 1 的比值写成它的倒数加 slower：小于 1 的倍数读起来要先在心里取倒数。
    A ratio below 1 is written as its inverse with "slower": a multiple below 1 has to be
    inverted in the head before it means anything."""
    number = _pos(ratio)
    if number is None:
        return "n/a", ""
    if number >= 1.05:
        return _times(number), "faster"
    if number <= 0.95:
        return _times(1.0 / number), "slower"
    return _times(number), "same"


def _seconds(value: Any, na: str = "n/a") -> str:
    """秒数的写法：0.60 s、6.0 s、60 s、6,000 s。 / Seconds as text: 0.60 s, 6.0 s, 60 s, 6,000 s."""
    number = _num(value)
    if number is None:
        return na
    # 先舍入，再按舍入后的数选格式：不到 1 秒的数舍入成 1.00 时写成 1.0 s，而不是 1.00 s。
    # The format is chosen after rounding: a value just below one second that rounds to 1.00 is
    # written 1.0 s and not 1.00 s.
    if abs(float("%.2f" % number)) < 1.0:
        return "%.2f s" % number
    return "%.1f s" % number if abs(float("%.1f" % number)) < 20.0 else "%s s" % _count(number)


def _duration(seconds: Any, na: str = "n/a") -> str:
    """一段时间的写法：30 s、5.5 min、1.5 h。 / A duration as text: 30 s, 5.5 min, 1.5 h."""
    number = _num(seconds)
    if number is None:
        return na
    if number < 90.0:
        return "%.0f s" % number
    return "%.1f min" % (number / 60.0) if number < 5400.0 else "%.1f h" % (number / 3600.0)


def _either(value: Any, when_true: Any, when_false: Any, otherwise: Any = None) -> Any:
    """value 是 True 返回 when_true，是 False 返回 when_false，其余（None、数字、列表……）返回
    otherwise。
    when_true for True, when_false for False and otherwise for anything else (None, a number, a
    list, ...).

    JSON 里一个本该是布尔值的字段可能缺失，也可能是别的类型；用 dict 查表的话，遇到列表会抛
    TypeError（列表不能做键）。
    A field of the JSON that should be a boolean may be missing or of another type; a lookup in
    a dict would raise TypeError on a list (a list cannot be a key)."""
    if value is True:
        return when_true
    return when_false if value is False else otherwise


def _mean(values: Sequence[Any]) -> float | None:
    """有限数的平均值；没有数时返回 None。 / The mean of the finite numbers; None without any."""
    finite = [v for v in (_num(x) for x in values) if v is not None]
    return sum(finite) / len(finite) if finite else None


def _flag_words(flags: Sequence[Any]) -> str:
    """把一组标记名写成图里的短语，逗号分隔。
    A list of flag names as the words written into a figure, separated by commas."""
    return ", ".join(FLAG_TEXT.get(str(flag), str(flag).replace("_", " ")) for flag in flags)


def _listed(items: Sequence[str], limit: int, joiner: str = "; ") -> str:
    """前 limit 项连成一句；还有更多时写明还有几项。
    The first limit items joined; when there are more, the number left out is stated."""
    extra = len(items) - limit
    return joiner.join(items[:limit]) + (" (and %d more)" % extra if extra > 0 else "")


def _ink_on(fill: str) -> str:
    """写在色块里面的文字颜色：深色块上用白色，浅色块上用近黑色。
    The colour of text set inside a fill: white on a dark fill, near-black on a light one.

    分界取相对亮度 0.36：四个分类色（亮度 0.19-0.31）上是白字，两个浅色台阶（0.44、0.46）上是黑字，
    和 dataviz 调色板"分类色里的标注用白色"的规定一致。
    The split is a relative luminance of 0.36: white on the four categorical colours (luminance
    0.19 to 0.31), near-black on the two light steps (0.44, 0.46), in line with the dataviz
    palette rule that a label inside a categorical fill is white."""
    channels = [int(fill.lstrip("#")[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return "#ffffff" if luminance < 0.36 else "#0b0b0b"


def _theme(name: str) -> Theme:
    """按名字取主题；名字不认识时抛 ValueError（这是调用方的错误，不是数据的问题）。
    The theme of that name; ValueError for an unknown name (a caller error, not a data problem)."""
    if name not in THEMES:
        raise ValueError("unknown theme %r (choose from %s)" % (name, ", ".join(sorted(THEMES))))
    return THEMES[name]


def _as_data(source: Any) -> Json:
    """source 是 dict 就直接用；是路径就读 JSON。
    source itself when it is a dict; the JSON read from it when it is a path."""
    if isinstance(source, dict):
        return source
    with open(os.fspath(source), encoding="utf-8") as fh:
        return _dict(json.load(fh))


# ==============================================================================================
# 2. 画布：按英寸摆放 / the canvas: placement in inches
# ==============================================================================================
def _text_width(fig: Figure, text: str, size: float, weight: str = "normal") -> float:
    """这段文字画出来有多宽（英寸）。 / The rendered width of text in inches."""
    probe = fig.text(0.0, 0.0, text, fontsize=size, fontweight=weight)
    width = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    probe.remove()
    return width


def _fit(fig: Figure, text: str, size: float, max_width_in: float) -> str:
    """放得下就原样返回；放不下就在词的边界截断并加上 ...（宽度是实测的）。
    The text itself when it fits; otherwise cut at a word boundary and closed with an ellipsis
    (widths are measured)."""
    words = text.split()
    while len(words) > 1 and _text_width(fig, " ".join(words), size) > max_width_in:
        words = words[: -2 if words[-1] == "..." else -1] + ["..."]
    return " ".join(words)


def _fit_bold(fig: Figure, text: str, size: float, max_width_in: float) -> str:
    """和 _fit 一样，但按粗体的宽度量（子图标题用）。
    The same as _fit, measured in bold type (for panel titles)."""
    words = text.split()
    while len(words) > 1 and _text_width(fig, " ".join(words), size, "bold") > max_width_in:
        words = words[: -2 if words[-1] == "..." else -1] + ["..."]
    return " ".join(words)


class _Canvas:
    """一张按英寸（从左上角量）摆放元素的图。
    A figure whose elements are placed in inches measured from the top-left corner.

    为什么不用 tight_layout / constrained_layout：标题、脚注的行数取决于数据（体系名、错误信息的
    长短），图的高度要跟着变；自己算位置才能保证任何数据下都不重叠。
    Why not tight_layout / constrained_layout: the number of title and footer lines depends on the
    data (system names, the length of an error message) and the figure height has to follow; only
    explicit positions guarantee that nothing overlaps for any data."""

    def __init__(self, theme: Theme, width_in: float) -> None:
        """建一张宽 width_in 英寸的空图，高度稍后由 set_height 决定。
        Create an empty figure width_in inches wide; set_height fixes the height later."""
        self.t = theme
        self.width = width_in
        self.height = 4.0
        self.fig: Figure = plt.figure(figsize=(width_in, self.height), dpi=DPI)
        self.fig.patch.set_facecolor(theme["surface"])

    def wrap(
        self, text: str, size: float, max_width_in: float, weight: str = "normal"
    ) -> list[str]:
        """按实际测量的宽度把文字折成若干行（每行不超过 max_width_in 英寸）。
        Break text into lines no wider than max_width_in inches, using measured widths."""
        lines: list[str] = []
        line = ""
        for word in text.split():
            candidate = (line + " " + word).strip()
            if line and _text_width(self.fig, candidate, size, weight) > max_width_in:
                lines.append(line)
                line = word
            else:
                line = candidate
        return lines + [line] if line else lines

    def set_height(self, height_in: float) -> None:
        """定下图的高度（英寸）。 / Fix the height of the figure (inches)."""
        self.height = height_in
        self.fig.set_size_inches(self.width, height_in)

    def text(self, x_in: float, y_in: float, text: str, **kwargs: Any) -> Text:
        """在距左边 x_in、距顶边 y_in 英寸处写字（va 默认 top）。
        Write text x_in inches from the left and y_in inches from the top (va defaults to top)."""
        kwargs.setdefault("va", "top")
        return self.fig.text(x_in / self.width, 1.0 - y_in / self.height, text, **kwargs)

    def axes(self, left_in: float, top_in: float, width_in: float, height_in: float) -> Axes:
        """加一个坐标系：左上角在 (left_in, top_in)，大小 width_in x height_in（英寸）。
        Add axes whose top-left corner is at (left_in, top_in), width_in x height_in inches."""
        bottom = 1.0 - (top_in + height_in) / self.height
        rect = (left_in / self.width, bottom, width_in / self.width, height_in / self.height)
        return self.fig.add_axes(rect)


def _provenance(env: Json) -> list[str]:
    """脚注里的出处，一项一个片段：GPU、驱动、CPU、OpenMM（及其版本号）、插件、CUDA 运行库、精度、
    平台、WSL、GPU 时钟是否锁定（及功耗上限、最高时钟）、JIT 磁盘缓存是否关闭、带 UTC 偏移的日期、
    代码指纹。全部取自 JSON 的 environment；没有的项不写。
    The provenance of the footer, one chunk per item: GPU, driver, CPU, OpenMM (with its build
    revision), plugin, CUDA runtime, precision, platform, WSL, whether the GPU clocks were locked
    (with the power limit and the maximum clock), whether the JIT disk cache was disabled, the
    date with its UTC offset, and the fingerprint of the code. Everything comes from the
    environment block of the JSON; an item that is not there is left out."""
    gpu = _dict(env.get("gpu"))
    runtime = _dict(env.get("cuda_runtime"))
    limits = _dict(env.get("gpu_limits"))
    code = _dict(env.get("code"))
    libraries = ", ".join("%s %s" % (name, runtime[name]) for name in sorted(runtime))
    revision = str(env.get("openmm_git_revision") or "")
    openmm = "OpenMM %s" % env["openmm"] if env.get("openmm") else None
    if openmm and revision and revision.lower() != "unknown":
        openmm += " (rev %s)" % revision[:8]
    stamp = str(env.get("date") or "")[:16]
    offset = _utc_offset(env.get("utc_offset"))
    clocks = _either(env.get("gpu_clocks_locked"), "GPU clocks locked", "GPU clocks not locked")
    ceiling = [
        "power limit %g W" % limits["power_limit_w"] if _num(limits.get("power_limit_w")) else None,
        "max clock %s MHz" % _count(limits["clock_max_graphics_mhz"])
        if _num(limits.get("clock_max_graphics_mhz"))
        else None,
    ]
    if clocks and any(ceiling):
        clocks += " (%s)" % ", ".join(item for item in ceiling if item)
    cache = _either(
        env.get("cuda_cache_disabled"),
        "JIT disk cache disabled (CUDA_CACHE_DISABLE=1)",
        "JIT disk cache enabled",
    )
    # 测量时记下的代码指纹里不列 plot_on_off.py：画这张图的是现在磁盘上的这一份，不是测量那一刻的
    # 那一份，所以它的指纹在出图的时候现算，单独写成 "drawn by"。
    # plot_on_off.py is left out of the fingerprints recorded with the measurement: what draws
    # this figure is the copy on disk now, not the one of the moment of the measurement, so its
    # fingerprint is computed when the figure is drawn and written apart as "drawn by".
    own = os.path.basename(__file__)
    prints = [
        "%s %s" % (os.path.splitext(str(n))[0], str(code[n])[:8])
        for n in sorted(code)
        if str(n) != own
    ]
    drawn_by = _own_fingerprint()
    parts = [
        _ascii(gpu.get("name") or "GPU not recorded"),
        "driver %s" % gpu["driver"] if gpu.get("driver") else None,
        _ascii(env["cpu"]) if env.get("cpu") else None,
        openmm,
        _ascii(env["plugin"]) if env.get("plugin") else None,
        "CUDA runtime " + libraries if libraries else None,
        "%s precision" % env["precision"] if env.get("precision") else None,
        "%s platform" % env["platform"] if env.get("platform") else None,
        "WSL2" if env.get("wsl") else None,
        clocks,
        cache,
        (stamp + (" " + offset if offset else "")) or None,
        "code " + ", ".join(prints[:6]) if prints else None,
        "drawn by %s %s" % (os.path.splitext(own)[0], drawn_by[:8]) if drawn_by else None,
    ]
    return [p for p in parts if p]


def _own_fingerprint() -> str:
    """本文件磁盘上内容的 sha256 的前 16 个十六进制数字（和 cupo_common.file_fingerprint 同一个
    约定）；读不了时返回 ""。
    The first 16 hex digits of the sha256 of this file as it is on disk (the convention of
    cupo_common.file_fingerprint); "" when it cannot be read."""
    try:
        with open(__file__, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except OSError:
        return ""


def _utc_offset(value: Any) -> str:
    """把 "+0800" 或 "+08:00" 写成 UTC+08:00；认不出来返回 ""。
    "+0800" or "+08:00" as UTC+08:00; "" when the value is not recognised."""
    text = str(value or "").strip().replace(":", "")
    if len(text) == 5 and text[0] in "+-" and text[1:].isdigit():
        return "UTC%s%s:%s" % ("+" if text[0] == "+" else "−", text[1:3], text[3:5])
    return ""


def _wrap_chunks(
    cv: _Canvas, chunks: Sequence[str], size: float, max_width_in: float, lead: str = ""
) -> list[str]:
    """把若干"不可拆的片段"排成行：只在片段之间换行，所以日期、版本号不会被拆到两行。
    Lay unbreakable chunks out in lines: a line breaks between chunks only, so that a date or a
    version number is never split over two lines.

    lead 写在第一行开头。单独一个片段就比一行宽时，这个片段才按词折行。
    lead opens the first line. Only a chunk that is wider than a whole line on its own is wrapped
    at its words."""
    lines: list[str] = []
    line = ""
    for index, chunk in enumerate(chunks):
        piece = (lead if index == 0 else "") + chunk
        candidate = line + "  |  " + piece if line else piece
        if line and _text_width(cv.fig, candidate, size) > max_width_in:
            lines.append(line)
            line = piece
        else:
            line = candidate
        if _text_width(cv.fig, line, size) > max_width_in:
            broken = cv.wrap(line, size, max_width_in)
            lines += broken[:-1]
            line = broken[-1] if broken else ""
    return lines + [line] if line else lines


def _arm_handles(t: Theme, simulated: bool, drawn: Sequence[str]) -> list[Line2D]:
    """整张图的图例：只列出图里真的画了的路径。模拟运行时 ON 的标签写明它其实是原版 OpenMM。
    The figure legend: only the arms that are really drawn in the figure. In a simulated run the
    ON label says what the arm really is.

    为什么不总是列出 OFF 和 ON：只有 OFF 的结果如果图例里还有绿色的 ON，读者会去找一条不存在的线。
    Why not always OFF and ON: with an OFF-only result a green ON entry in the legend would send
    the reader looking for a series that is not there."""
    labels = dict(ARM_LABEL)
    if simulated:
        labels["on"] += " - SIMULATED: stock OpenMM behind the plugin API"
    look = dict(linestyle="none", marker="s", markersize=9, markeredgecolor="none")
    shown = [k for k in ARMS if k in drawn]
    return [Line2D([], [], markerfacecolor=t[k], label=labels[k], **look) for k in shown]


def _frame(
    cv: _Canvas,
    title: str,
    subtitle: str,
    notes: Sequence[str],
    env: Json,
    body_height_in: float,
    drawn: Sequence[str],
    reproduce: str = "",
    lead: str = "",
) -> float:
    """画标题、导语、副标题、图例、脚注，并定下图的高度；返回子图区域的顶边（距图顶的英寸数）。
    Draw the title, the lead, the subtitle, the legend and the footer and fix the figure height;
    returns the top of the panel area in inches from the top of the figure. drawn: the arms
    ("off", "on") that the panels really show; only those enter the legend. reproduce: the
    one-line command that reproduces the run (settings.reproduce of the JSON), printed in the
    footer when given. lead: the computed sentence with the secondary numbers of the finding,
    set below the title in normal weight ("" for none).

    标题只说一个结论和它的限定，放得进两行；次要的数（也是由数据算出的）写在导语里；副标题说体系和
    方法，脚注说出处、复现命令和许可证限制；模拟运行另外加整张图的水印。说明多于 5 条时排成两栏，图
    不会因此变得很高。
    The title states one finding with its qualifier and fits on two lines; the secondary numbers
    (computed from the data as well) are in the lead; the subtitle gives the system and the
    method, the footer the provenance, the reproducer and the licence restriction; a simulated
    run also gets a watermark across the figure. More than five notes are set in two columns, so
    that the figure does not grow tall because of them."""
    t = cv.t
    simulated = bool(env.get("simulated"))
    usable = cv.width - 2.0 * MARGIN
    title_lines = cv.wrap(_ascii(title), F_TITLE, usable, "bold")
    # 标题最多三行（正常是两行；带标记的标题前面多一段）。再长就从后往前去掉整个分句（以 "; " 分开），
    # 这样留下的不会是一个没头没尾的数；只剩一个分句还放不下时才按词截断。截断总是用 ... 标出来。
    # A title has three lines at most (two as a rule; a flagged one opens with one more clause).
    # A longer one loses whole clauses from its end (clauses are separated by "; "), so that what
    # stays is never a number cut off from its meaning; only a single clause that still does not
    # fit is cut at a word. A cut always shows as an ellipsis.
    clauses = _ascii(title).split("; ")
    while len(title_lines) > 3 and len(clauses) > 1:
        clauses = clauses[:-1]
        title_lines = cv.wrap("; ".join(clauses) + " ...", F_TITLE, usable, "bold")
    if len(title_lines) > 3:
        title_lines = title_lines[:3]
        title_lines[-1] = _fit_bold(cv.fig, title_lines[-1] + " ...", F_TITLE, usable)
    lead_lines = cv.wrap(_ascii(lead), F_LEAD, usable) if lead else []
    if len(lead_lines) > 3:  # 截断要看得出来 / a cut has to show
        lead_lines = lead_lines[:3]
        lead_lines[-1] = _fit(cv.fig, lead_lines[-1] + " ...", F_LEAD, usable)
    sub_lines = cv.wrap(_ascii(subtitle), F_SUB, usable)[:3]
    # 说明：每条先按栏宽折行；每一行记成 (缩进, 文字)。
    # The notes: each is wrapped to the column width first; a line is kept as (indent, text).
    every = [note for note in notes if note]
    shown = every[:14]
    if len(every) > 14:  # 省略也要看得出来 / an omission has to show as well
        left_out = len(every) - 13
        shown[13] = "%d further notes are left out for space (the least important ones)." % left_out
    columns = 2 if len(shown) > 5 else 1
    column_w = (usable - 0.45 * (columns - 1)) / columns
    blocks: list[list[tuple[float, str]]] = []
    for note in shown:
        wrapped = cv.wrap(_ascii(note), F_NOTE, column_w - 0.16)
        limit = 3 if columns == 1 else 5
        if len(wrapped) > limit:  # 截断要看得出来 / a cut has to show
            wrapped = wrapped[:limit]
            wrapped[-1] = _fit(cv.fig, wrapped[-1] + " ...", F_NOTE, column_w - 0.16)
        blocks.append(
            [
                (0.0 if k == 0 else 0.13, ("• " if k == 0 else "") + line)
                for k, line in enumerate(wrapped)
            ]
        )
    # 两栏时，左栏放前面的说明，直到它的行数达到总行数的一半。
    # With two columns the left one takes the first notes until it holds half of all lines.
    note_columns: list[list[tuple[float, str]]] = [[] for _ in range(columns)]
    half = sum(len(block) for block in blocks) / 2.0
    for block in blocks:
        target = 0 if columns == 1 or len(note_columns[0]) < half else 1
        note_columns[target] += block
    note_rows = max(len(column) for column in note_columns)
    closing = [
        (line, t["text2"], "normal")
        for line in _wrap_chunks(cv, _provenance(env), F_FOOT, usable, "Measured on: ")
    ]
    if reproduce:
        command = cv.wrap("Reproduce: " + _ascii(reproduce), F_FOOT, usable)
        if len(command) > 2:
            command = [command[0], _fit(cv.fig, command[1] + " ...", F_FOOT, usable)]
        closing += [(line, t["text2"], "normal") for line in command]
    if simulated:
        closing += [
            (line, t["text"], "bold") for line in cv.wrap(SIMULATED_NOTE, F_FOOT, usable, "bold")
        ]
    else:
        closing += [(line, t["text2"], "normal") for line in cv.wrap(LICENCE_NOTE, F_FOOT, usable)]

    lead_h = 0.215 * len(lead_lines) + (0.05 if lead_lines else 0.0)
    head_h = 0.30 + 0.30 * len(title_lines) + 0.06 + lead_h + 0.20 * len(sub_lines) + 0.44
    notes_h = (0.10 + 0.175 * note_rows) if note_rows else 0.0
    cv.set_height(head_h + body_height_in + notes_h + 0.20 + 0.165 * len(closing) + 0.16)

    y = 0.30
    for line in title_lines:
        cv.text(MARGIN, y, line, fontsize=F_TITLE, fontweight="bold", color=t["text"])
        y += 0.30
    y += 0.06
    for line in lead_lines:
        cv.text(MARGIN, y, line, fontsize=F_LEAD, color=t["text"])
        y += 0.215
    y += 0.05 if lead_lines else 0.0
    for line in sub_lines:
        cv.text(MARGIN, y, line, fontsize=F_SUB, color=t["text2"])
        y += 0.20
    anchor = (MARGIN / cv.width, 1.0 - (y + 0.10) / cv.height)
    spacing = dict(
        handlelength=1.0, handletextpad=0.4, columnspacing=2.2, borderaxespad=0.0, borderpad=0.0
    )
    handles = _arm_handles(t, simulated, drawn)
    if handles:
        cv.fig.legend(
            handles=handles, loc="upper left", bbox_to_anchor=anchor, ncol=len(handles),
            frameon=False, fontsize=10.0, labelcolor=t["text"], **spacing,
        )  # fmt: skip

    y = head_h + body_height_in + 0.10
    for index, column in enumerate(note_columns):
        x_column = MARGIN + index * (column_w + 0.45)
        for row, (indent, line) in enumerate(column):
            cv.text(x_column + indent, y + 0.175 * row, line, fontsize=F_NOTE, color=t["text2"])
    y += 0.175 * note_rows + 0.10
    # 一条细线把出处和许可证说明与上面的图隔开。 / A hairline sets provenance and licence apart.
    rule_x, rule_y = [MARGIN / cv.width, 1.0 - MARGIN / cv.width], 1.0 - y / cv.height
    cv.fig.add_artist(Line2D(rule_x, [rule_y, rule_y], color=t["grid"], linewidth=0.8))
    y += 0.10
    for line, colour, weight in closing:
        cv.text(MARGIN, y, line, fontsize=F_FOOT, color=colour, fontweight=weight)
        y += 0.165
    if simulated:
        # 水印盖在所有子图之上：单独截出任何一个子图，都还能看到"这不是 cuPotential 的测量"。
        # The watermark lies over every panel: whichever panel is cropped out of the figure still
        # says that it is not a cuPotential measurement.
        look = dict(fontsize=46, fontweight="bold", color=t["text2"], alpha=0.17, rotation=18)
        cv.fig.text(
            0.5, 0.5, WATERMARK, ha="center", va="center", linespacing=1.3, zorder=50, **look
        )
    return head_h


def _replace(tmp_path: str, final_path: str) -> None:
    """把临时文件换成正式文件；遇到 PermissionError 最多重试 5 次（间隔 0.2 s）。
    Move the temporary file over the final one; up to 5 retries, 0.2 s apart, on PermissionError.

    结果目录在 /mnt/c 上时，Windows 一侧的看图程序可能正占着旧文件（和 cupo_common.write_json
    同一个理由）。
    With the results on /mnt/c a Windows image viewer may hold the old file open (the same reason
    as in cupo_common.write_json)."""
    for attempt in range(5):
        try:
            os.replace(tmp_path, final_path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)


def _save(cv: _Canvas, out_png: str) -> str:
    """把图存成 out_png（200 dpi）和同名的 .svg，关闭图，返回 PNG 的绝对路径。
    Save the figure as out_png (200 dpi) and as an .svg of the same name, close it and return the
    absolute path of the PNG."""
    png_path = os.path.abspath(os.fspath(out_png))
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    try:
        for path, kind in ((png_path, "png"), (os.path.splitext(png_path)[0] + ".svg", "svg")):
            tmp = "%s.tmp%d" % (path, os.getpid())
            cv.fig.savefig(tmp, format=kind, dpi=DPI, facecolor=cv.t["surface"])
            _replace(tmp, path)
    finally:
        plt.close(cv.fig)
    return png_path


def _write_csv(path: str, rows: Sequence[Sequence[Any]]) -> None:
    """把表格写成 CSV（缺失值写成空格子）；先写临时文件再替换，读的人不会看到半个文件。
    Write a table as CSV (a missing value becomes an empty cell); a temporary file is written and
    then moved into place, so a reader never sees half a file."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for row in rows:
            writer.writerow(["" if cell is None else cell for cell in row])
    _replace(tmp, path)


def _csv_path(png_path: str, theme: str) -> str:
    """一张图的表格视图写在哪里：和 PNG 同名的 .csv；PNG 的名字以 "_<主题>" 结尾时（重画深色主题的
    图）去掉这个后缀。表格不随主题变，所以两种主题的图共用一个 CSV，而不是各写一份一模一样的。
    Where the table view of a figure goes: the .csv of the PNG's name, without the "_<theme>"
    ending when the PNG carries one (the redraw of a dark figure). The table does not depend on
    the theme, so the figures of both themes share one CSV instead of two identical ones."""
    stem = os.path.splitext(png_path)[0]
    if theme != "light" and stem.endswith("_" + theme):
        stem = stem[: -len(theme) - 1]
    return stem + ".csv"


# ==============================================================================================
# 3. 子图的通用部件 / the common parts of a panel
# ==============================================================================================
def _marker(
    t: Theme, colour: str, size: float = 9.5, hollow: bool = False, shape: str = "o"
) -> Json:
    """一个标记的 Line2D 参数：实心的带一圈背景色的边，空心的是背景色填充加彩色边。
    Line2D keywords of one marker: a filled one carries a ring in the surface colour (legible
    where it crosses a line); a hollow one is filled with the surface and edged in colour."""
    if hollow:
        look = dict(markerfacecolor=t["surface"], markeredgecolor=colour, markeredgewidth=1.8)
        return dict(look, marker=shape, markersize=size - 2.0)
    look = dict(markerfacecolor=colour, markeredgecolor=t["surface"], markeredgewidth=1.6)
    return dict(look, marker=shape, markersize=size)


def _halo(t: Theme, width: float = 3.0) -> list[Any]:
    """给文字或线加一圈背景色的描边，压在别的线上时仍然看得清。
    A stroke in the surface colour around text or a line, so that it stays legible on top of
    other lines."""
    return [patheffects.withStroke(linewidth=width, foreground=t["surface"])]


def _note(
    ax: Axes, text: str, xy: tuple[Any, Any], offset: tuple[float, float], **kwargs: Any
) -> Text:
    """在点 xy 旁边、偏移 offset（pt）处写字；写在坐标系外面也不会被裁掉。
    Write text next to the point xy, shifted by offset (pt); it is not clipped when it lies
    outside the axes."""
    kwargs.setdefault("fontsize", F_SMALL)
    place = dict(xytext=offset, textcoords="offset points", annotation_clip=False)
    return ax.annotate(text, xy, **place, **kwargs)


def _knockout(t: Theme, pad: float = 0.8) -> Json:
    """文字下面垫的一块背景色（bbox 参数）：网格线、零线在字的后面断开，不从字中间穿过去。
    The patch in the surface colour under a text (the bbox keyword): a grid line or a zero line
    breaks behind the words instead of running through them."""
    return dict(facecolor=t["surface"], edgecolor="none", pad=pad)


def _placeholder(
    ax: Axes, t: Theme, text: str, xy: tuple[Any, Any], offset: tuple[float, float], **kwargs: Any
) -> Text:
    """在本该有数据的地方写一句"这里没有"（次要的颜色），下面垫一块背景色，所以它不会压在网格线或
    零线上。
    A statement that something is missing, written where the data would be (secondary ink) on a
    patch in the surface colour, so that it never sits on a grid line or on a zero line."""
    kwargs.setdefault("color", t["text2"])
    kwargs.setdefault("zorder", 6)
    return _note(ax, text, xy, offset, bbox=_knockout(t, 1.5), **kwargs)


def _first_fit(fig: Figure, candidates: Sequence[str], size: float, max_width_in: float) -> str:
    """几种写法（从长到短）里第一个放得进 max_width_in 英寸的；都放不下时返回最短的那个。
    The first of some wordings (longest first) that fits into max_width_in inches; the shortest
    one when none fits."""
    for text in candidates:
        if _text_width(fig, text, size) <= max_width_in:
            return text
    return candidates[-1]


def _style(ax: Axes, t: Theme, grid: str = "y", spine: str = "bottom") -> None:
    """子图的底色、细实线网格（退到背景里）、只留一条轴线、刻度不画短线。
    Panel surface, a solid hairline grid that recedes, one axis line only, no tick marks.

    grid: "x"、"y"、"both" 或 ""（不画网格）；spine: 留哪一条轴线，"" 表示都不留。
    grid: "x", "y", "both" or "" (no grid); spine: the one axis line to keep, "" for none."""
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side == spine)
        ax.spines[side].set_color(t["axis"])
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(axis="both", which="both", colors=t["text2"], length=0, labelsize=F_SMALL, pad=5)
    ax.grid(False)
    if grid:
        ax.grid(axis=grid, which="major", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(t["text2"])
    ax.yaxis.label.set_color(t["text2"])


def _panel_header(
    ax: Axes,
    t: Theme,
    title: str,
    sub: str = "",
    compact: bool = False,
    width_in: float | None = None,
) -> None:
    """子图的标题（粗体）和副标题，写在坐标系上方固定的高度，一行里的各个子图因此对齐。
    The title (bold) and the sub-title of a panel at fixed heights above the axes, so that the
    panels of one row line up.

    compact: 这一行没有图例，标题和副标题贴近坐标系。width_in: 副标题可用的宽度，超出就截断，
    这样它不会伸进右边的子图。
    compact: the row has no legends, so title and sub-title sit close to the axes. width_in: the
    width available to the sub-title; beyond it the text is cut, so that it cannot run into the
    panel on the right."""
    fig = ax.figure
    if width_in is None:
        width_in = ax.get_position().width * fig.get_figwidth()
    up_title, up_sub = (25, 10) if compact else (39, 24)
    place = dict(xycoords="axes fraction", ha="left", va="baseline")
    # 标题比子图宽时先把字号一级一级缩小（最小 9.5 pt），还放不下再截断：它不能伸进右边的子图。
    # A title wider than its panel is first set in smaller type, step by step down to 9.5 pt, and
    # cut only when that is not enough: it must never run into the panel on its right.
    size, room = F_PANEL, width_in + 0.15
    while size > 9.5 and _text_width(fig, title, size, "bold") > room:
        size -= 0.5
    if _text_width(fig, title, size, "bold") > room:
        title = _fit_bold(fig, title, size, room)
    _note(
        ax,
        title,
        (0.0, 1.0),
        (0, up_title),
        fontsize=size,
        fontweight="bold",
        color=t["text"],
        **place,
    )
    if sub:
        text = _fit(fig, _ascii(sub), F_SMALL, width_in + 0.15)
        _note(ax, text, (0.0, 1.0), (0, up_sub), color=t["text2"], **place)


def _panel_legend(ax: Axes, t: Theme, handles: Sequence[Any], raise_pt: float = 3.0) -> None:
    """子图自己的图例：横着排在坐标系上方、标题下方（永远不会压到数据）。
    The legend of one panel: a row above the axes and below the title (it can never cover data)."""
    # 图例最多比子图宽 0.25 英寸；放不下时先收紧间距，再用小一号的字（用第一个放得下的）。
    # The legend may be at most 0.25 in wider than the panel; when it does not fit, the spacing is
    # tightened first and the type made one step smaller after that (the first that fits is used).
    renderer = ax.figure.canvas.get_renderer()
    limit = ax.get_window_extent(renderer).width + 0.25 * ax.figure.dpi
    loose = dict(handlelength=1.9, handletextpad=0.5, columnspacing=1.3)
    tight = dict(handlelength=1.4, handletextpad=0.4, columnspacing=0.9)
    for size, spacing in ((F_SMALL, loose), (F_SMALL, tight), (F_NOTE, tight), (F_FOOT, tight)):
        legend = ax.legend(
            handles=list(handles), loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(handles),
            frameon=False, fontsize=size, labelcolor=t["text2"], borderaxespad=raise_pt / size,
            borderpad=0.0, **spacing,
        )  # fmt: skip
        if legend.get_window_extent(renderer).width <= limit:
            break


def _arm_tag(ax: Axes, t: Theme, arm: str) -> None:
    """在一个小坐标系上方标出它属于 OFF 还是 ON：一个色块 + 文字色的名字（文字本身不用数据色）。
    Mark a small axes as OFF or ON: a swatch and the name in text ink (text never wears the data
    colour)."""
    place = dict(xycoords="axes fraction", ha="left", va="baseline")
    _note(ax, "■", (0.0, 1.0), (0, 6), fontsize=9.5, color=t[arm], **place)
    _note(ax, ARM_SHORT[arm], (0.0, 1.0), (12, 6), color=t["text2"], **place)


def _blank(ax: Axes, t: Theme, message: str) -> None:
    """把一个子图变成"这里没有数据"的说明：去掉刻度和网格，中间写原因。
    Turn a panel into a statement that there is nothing to draw: no ticks, no grid, the reason in
    the middle."""
    _style(ax, t, grid="", spine="")
    ax.set_xticks([])
    ax.set_yticks([])
    # 不画这个坐标系自己的底色（整张图的底色是同一种）：上面那个坐标系的轴标题伸进来时不会被盖住。
    # The axes do not paint a background of their own (that of the figure is the same colour), so
    # that the axis label of the axes above is not covered where it reaches into this one.
    ax.patch.set_visible(False)
    # 每行的字符数按 DejaVu Sans 平均字宽约 0.62 em 估计（偏保守），两边再各留出一点空。
    # Characters per line from a mean glyph width of about 0.62 em for DejaVu Sans (an estimate on
    # the safe side), with some room left at both ends.
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    chars = max(12, int(width_in * 72.0 / (0.62 * 9.5)) - 5)
    look = dict(ha="center", va="center", fontsize=9.5, color=t["text2"], linespacing=1.5)
    ax.text(
        0.5, 0.5, textwrap.fill(_ascii(message), chars), transform=ax.transAxes, zorder=10, **look
    )


def _panel(
    axes: Axes | Sequence[Axes],
    t: Theme,
    title: str,
    draw: Callable[..., str | None],
    *args: Any,
    compact: bool = False,
) -> None:
    """画一个子图并加上标题；draw 返回副标题。draw 出错时把这个子图标成"画不出来"，其余子图照常。
    Draw one panel and add its header; draw returns the sub-title. When draw fails the panel says
    so and the other panels are drawn as usual. compact: see _panel_header.

    为什么要兜底：出图是一次很长的 GPU 测量之后的最后一步，一个没料到的数据形状不应该让整张图消失
    （traceback 仍然打印到 stderr）。
    Why the catch-all: the figure is the last step after a long GPU measurement, and an
    unforeseen shape of the data must not make the whole figure disappear (the traceback still
    goes to stderr)."""
    group = [axes] if isinstance(axes, Axes) else list(axes)
    try:
        sub = draw(axes, t, *args)
    except Exception as err:  # noqa: BLE001
        traceback.print_exc()
        for ax in group:
            ax.clear()
            ax.set_axis_off()
        group[0].set_axis_on()
        reason = "%s: %s" % (type(err).__name__, _clip(err, 140))
        _blank(group[0], t, "This panel could not be drawn: " + reason)
        sub = ""
    # 副标题可以占满这个子图的所有坐标系（从第一个的左边到最右一个的右边）。
    # The sub-title may span all axes of the panel (left edge of the first to the right-most edge).
    span = max(ax.get_position().x1 for ax in group) - group[0].get_position().x0
    _panel_header(group[0], t, title, sub or "", compact, span * group[0].figure.get_figwidth())


def _axes_size_pt(ax: Axes) -> tuple[float, float]:
    """坐标系的宽和高（pt）。 / Width and height of the axes in points."""
    box, fig = ax.get_position(), ax.figure
    return box.width * fig.get_figwidth() * 72.0, box.height * fig.get_figheight() * 72.0


def _log_ticks(low: float, high: float) -> list[float]:
    """对数坐标轴上"好看"的刻度：先试整十倍，不够 4 个再加 3、再加 2 和 5。
    Tidy ticks for a log axis: decades first, then with 3, then with 2 and 5 until there are
    four."""
    ticks: list[float] = []
    decades = range(math.floor(math.log10(low)) - 1, math.ceil(math.log10(high)) + 1)
    for multipliers in ((1.0,), (1.0, 3.0), (1.0, 2.0, 5.0), (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)):
        ticks = [m * 10.0**e for e in decades for m in multipliers if low <= m * 10.0**e <= high]
        if len(ticks) >= 4:
            break
    return ticks


def _plain(value: float, _position: Any = None) -> str:
    """刻度标签：10 以上用千位分隔的整数，10 以下用最短的写法。
    A tick label: an integer with thousands separators from 10 up, the shortest form below."""
    return _count(value) if value >= 10.0 else "%g" % value


def _spaced_ticks(ax: Axes, ticks: Sequence[float], formatter: Callable[..., str]) -> list[float]:
    """对数横轴上标签互不相碰的那些刻度：先留整十倍的，再留 2、3、5 倍的，最后是其余的；一个刻度的
    标签离已经留下的标签不到半个字宽时就不要它。横轴的范围必须已经设好。
    The ticks of a log x-axis whose labels do not touch: decades are kept first, then the
    multiples 2, 3 and 5, then the rest; a tick is dropped when its label would come closer than
    half an em to a label already kept. The limits of the axis have to be set before the call.

    为什么需要：刻度是按数据范围选的，窄的子图里 15 和 20 这样的相邻刻度会连在一起读成一个数。
    Why: the ticks follow the range of the data, and in a narrow panel neighbours such as 15 and
    20 would run together and read as one number."""
    fig = ax.figure
    to_px = ax.get_xaxis_transform().transform
    gap = 0.5 * F_SMALL * fig.dpi / 72.0

    def rank(value: float) -> int:
        """刻度有多"整"：0 = 整十倍，1 = 2、3、5 倍，2 = 其余。
        How round a tick is: 0 = a decade, 1 = a multiple 2, 3 or 5, 2 = anything else."""
        mantissa = value / 10.0 ** math.floor(math.log10(value) + 1e-9)
        if abs(mantissa - 1.0) < 1e-6:
            return 0
        return 1 if any(abs(mantissa - m) < 1e-6 for m in (2.0, 3.0, 5.0)) else 2

    kept: list[tuple[float, float, float]] = []
    for value in sorted((v for v in ticks if v > 0.0), key=lambda v: (rank(v), v)):
        centre = float(to_px((value, 0.0))[0])
        half = 0.5 * _text_width(fig, formatter(value, None), F_SMALL) * fig.dpi
        if all(abs(centre - other) >= half + width + gap for _, other, width in kept):
            kept.append((value, centre, half))
    return sorted(value for value, _, _ in kept)


def _log_axis(
    ax: Axes, limits: tuple[float, float], ticks: Sequence[float], formatter: Callable[..., str]
) -> None:
    """把横轴设成对数轴：范围、主刻度、刻度标签的写法；不要次刻度。标签会挤在一起的刻度去掉一些
    （_spaced_ticks）。
    Make the x-axis logarithmic: range, major ticks and their labels; no minor ticks. Ticks whose
    labels would touch are thinned out (_spaced_ticks)."""
    ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(FixedLocator(_spaced_ticks(ax, ticks, formatter)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(formatter))


def _bar_axis(ax: Axes, reach: float, x_max: float, nbins: int = 5) -> float:
    """从 0 起的线性横轴（条形图、点图）：定下范围、刻度（_bar_ticks）和刻度标签的写法，返回横轴的
    右端。reach 是数据到哪里；x_max 是按右边标签的宽度算出来的右端，轴至少画到越过 reach 的那个刻度
    再多一点。写在数据右边的标签要自己垫一块背景色（_knockout），越过数据的那条网格线才不会穿过它。
    A linear x-axis that starts at zero (bars, dots): fixes the range, the ticks (_bar_ticks) and
    the form of their labels, and returns the right end of the axis. reach is where the data
    end; x_max is the right end computed from the width of the labels on the right, and the axis
    extends at least a little beyond the tick past reach. A label written right of the data has
    to lie on a patch in the surface colour (_knockout), so that the grid line beyond the data
    does not run through it."""
    ticks = _bar_ticks(reach, nbins)
    x_max = max(x_max, ticks[-1] * 1.02)
    ax.set_xlim(0.0, x_max)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    return x_max


def _bar_ticks(reach: float, nbins: int = 5) -> list[float]:
    """从 0 起的条形图横轴的刻度：步长取 1、2、5 的倍数，一直到越过最长那根条的第一个刻度，所以每根条
    的末端两侧都有带标签的刻度。
    The ticks of the x-axis of bars that start at zero: steps that are multiples of 1, 2 or 5, up
    to the first tick beyond the longest bar, so that the end of every bar lies between two
    labelled ticks."""
    values = [float(v) for v in MaxNLocator(nbins=nbins, steps=[1, 2, 5, 10]).tick_values(0, reach)]
    values = [v for v in values if v >= 0.0]
    step = values[1] - values[0] if len(values) > 1 else reach
    below = [v for v in values if v < reach]
    return below + [below[-1] + step if below else step]


def _tick_below(value: float, fine: bool = False) -> float:
    """对数轴上不大于 value 的最近一个"整"刻度（1、2、3、5 乘以 10 的幂；fine 为真时还有 1.5、4、7，
    给跨度不到一个数量级的轴用）。
    The nearest tidy tick of a log axis that is not above value (1, 2, 3 or 5 times a power of
    ten; with fine also 1.5, 4 and 7, for an axis that spans less than a decade)."""
    decade = 10.0 ** math.floor(math.log10(value))
    series = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0) if fine else (1.0, 2.0, 3.0, 5.0)
    return max(m * decade for m in series if m * decade <= value * (1.0 + 1e-9))


# 哑铃图的横轴从"最小值下方的那个整刻度"再往左多出这么多倍，那个刻度的标签才不会贴在轴的端点上。
# The x-axis of a dumbbell panel starts this factor below the tidy tick under its smallest value,
# so that the label of that tick does not sit on the very end of the axis.
LOW_PAD = 1.07


# 分组标题那一条的高度，以行高为单位。
# The height of the band that carries a group header, in units of a row.
GROUP_BAND = 0.62


def _row_layout(groups: Sequence[str]) -> Json:
    """ "每个体系一行"的子图里各行的位置；groups 是每一行所属的组名（"" = 没有分组）。
    Where the rows of a one-row-per-system panel go; groups holds the group name of every row
    ("" = no group).

    返回 ys（每行中心的纵坐标）, bands（每组标题的 (上沿, 下沿, 组名, 行数)）, rules（同一组里两行之间
    细线的纵坐标）, span（总高度，以行高为单位）, bottom（纵轴的下端）。只要有一行带组名，每组前面
    就留一条标题；一行组名都没有时，和不分组的旧版式完全一样（第 i 行在 y = i）。
    Returns ys (the y of every row's centre), bands (for each group header its top, its bottom,
    the group name and the number of rows), rules (the y of the hairlines between two rows of one
    group), span (the total height in rows) and bottom (the lower end of the y-axis). A header band
    precedes every group as soon as one row carries a group name; without any name the layout is
    exactly the ungrouped one (row i at y = i)."""
    named = any(groups)
    ys: list[float] = []
    bands: list[tuple[float, float, str, int]] = []
    rules: list[float] = []
    y, previous = -0.5, None
    for index, group in enumerate(groups):
        if named and group != previous:
            count = sum(1 for other in groups if other == group)
            bands.append((y, y + GROUP_BAND, group or "other systems", count))
            y += GROUP_BAND
        elif index:
            rules.append(y)
        ys.append(y + 0.5)
        y += 1.0
        previous = group
    return {"ys": ys, "bands": bands, "rules": rules, "span": y + 0.5, "bottom": y}


def _row_unit(ax: Axes, layout: Json) -> float:
    """ "每个体系一行"的子图里，44 pt 相当于多少行高（最多 1）。
    In a one-row-per-system panel, the fraction of a row that 44 pt amount to (at most 1).

    行内各元素的间距乘上它：行高不超过 44 pt 时间距随行高走，行更高时间距固定为 44 pt 的份额。
    The spacings inside a row are multiplied by it: up to a row height of 44 pt they follow the
    row, and in a taller row they stay at their share of 44 pt."""
    pitch_pt = _axes_size_pt(ax)[1] / max(1.0, layout["span"])
    return min(1.0, 44.0 / pitch_pt)


def _rows_axis(ax: Axes, t: Theme, layout: Json, labels: Sequence[tuple[str, str]] | None) -> None:
    """每个体系占一行的纵轴：第一行在最上面，行间画细线，左边写体系名和原子数；分组时每组上面一条
    标题（组名和行数）。
    The y-axis of a one-row-per-system panel: the first row on top, hairlines between rows, on the
    left the system name (first line) with its atom count (second line), and with groups a header
    band above each group (its name and the number of rows).

    行间的细线帮眼睛在并排的几个子图之间沿着同一行看过去。组名只写在带体系名的那个子图上（labels
    不为 None），从体系名那一栏的左边写起；其余子图只留出同样高的一条，行才对得齐。
    The hairlines let the eye follow one row across panels that sit side by side. The group name
    is written on the panel that carries the system names only (labels is not None), starting at
    the left edge of the name column; the other panels just leave a band of the same height, so
    that the rows line up."""
    ax.set_ylim(layout["bottom"], -0.5)
    ax.set_yticks([])
    for y in layout["rules"]:
        ax.axhline(y, color=t["grid"], linewidth=0.8, zorder=0)
    column_pt = 72.0 * (ax.get_position().x0 * ax.figure.get_figwidth() - MARGIN)
    for index, (top, bottom, name, count) in enumerate(layout["bands"]):
        if index:
            ax.axhline(top, color=t["axis"], linewidth=0.9, zorder=0)
        ax.axhline(bottom, color=t["grid"], linewidth=0.8, zorder=0)
        if labels is None:
            continue
        text = "%s  ·  %d %s" % (
            _clip(_ascii(name), 48),
            count,
            "system" if count == 1 else "systems",
        )
        look = dict(fontsize=F_NOTE, fontweight="bold", color=t["text2"], ha="left", va="center")
        # 组名从体系名那一栏写进坐标系里：垫一块背景色，竖的网格线不会从字中间穿过去。
        # The group name starts in the name column and runs into the axes: a patch in the surface
        # colour lies under it, so that no vertical grid line runs through the words.
        look["bbox"] = dict(facecolor=t["surface"], edgecolor="none", pad=1.5)
        spot = dict(xycoords=("axes fraction", "data"), zorder=3)
        _note(ax, text, (0.0, 0.5 * (top + bottom)), (-column_pt, 0), **look, **spot)
    place = dict(xycoords=("axes fraction", "data"), ha="right", va="center")
    for y, (name, sub) in zip(layout["ys"], labels or [], strict=False):
        text = _clip(_ascii(name), 24)
        _note(ax, text, (0.0, y), (-12, 6 if sub else 0), fontsize=9.5, color=t["text"], **place)
        if sub:
            _note(ax, sub, (0.0, y), (-12, -7), fontsize=F_NOTE, color=t["text2"], **place)


# ==============================================================================================
# 4. demo2：MD 的 ON / OFF 对比 / demo2: MD, ON against OFF
# ==============================================================================================
def _bare_point(value: float | None) -> Json | None:
    """只有一个数、没有范围和计时块的"点"（每瓦速度、启动时间用）；value 缺失时返回 None。
    A point that is one number without bounds or timed blocks (throughput per watt, start-up
    time); None when value is missing."""
    if value is None:
        return None
    return {"mid": value, "lo": None, "hi": None, "blocks": [], "shaky": [], "kind": "", "n": 0}


def _arm_point(arm: Any) -> Json | None:
    """从一个 ARM 里取出要画的东西：中位数、上下界及其种类、计时块；中位数缺失时返回 None。
    What is drawn of one ARM: the median, the bounds with their kind, and the timed blocks; None
    without a median.

    返回 mid, lo, hi, kind（"min-max"、"p05-p95" 或 ""）, n（计时块数）, legacy（上下界取自旧格式的
    ns_per_day_p05 / _p95）, blocks（没受干扰的重复里的计时块）, shaky（记为受干扰的重复里的计时块，
    画成空心）。
    Returns mid, lo, hi, kind ("min-max", "p05-p95" or ""), n (number of timed blocks), legacy
    (the bounds come from ns_per_day_p05 / _p95 of the older format), blocks (the timed blocks of
    the undisturbed repeats) and shaky (the timed blocks of repeats recorded as disturbed, drawn
    hollow)."""
    mid = _pos(_dig(arm, "ns_per_day"))
    if mid is None:
        return None
    blocks = [v for v in (_pos(x) for x in _list(_dig(arm, "blocks_ns_per_day"))) if v]
    low, high = _pos(_dig(arm, "ns_per_day_low")), _pos(_dig(arm, "ns_per_day_high"))
    kind, legacy = str(_dig(arm, "bounds_kind") or ""), False
    if low is None and high is None:
        low, high = _pos(_dig(arm, "ns_per_day_p05")), _pos(_dig(arm, "ns_per_day_p95"))
        legacy = low is not None or high is not None
        kind = "p05-p95" if legacy else ""
    shaky: list[float] = []
    for repeat in _list(_dig(arm, "repeats")):
        if _dig(repeat, "disturbed") is True:
            shaky += [v for v in (_pos(x) for x in _list(_dig(repeat, "blocks_ns_per_day"))) if v]
    steady = list(blocks)
    for value in shaky:
        if value in steady:
            steady.remove(value)
    count = int(_num(_dig(arm, "n_blocks")) or len(blocks))
    point = {"mid": mid, "lo": low, "hi": high, "blocks": steady, "shaky": shaky}
    return dict(point, kind=kind, n=count, legacy=legacy)


def _arm_gpu(arm: Any, name: str) -> float | None:
    """一条路径的一个 GPU 读数（"power_w_p50"、"clock_mhz_p50"）：优先用各次重复的中位数
    （<name>_median），没有时用有代表性的那一次重复的读数（gpu[name]）。
    One GPU reading of an arm ("power_w_p50", "clock_mhz_p50"): the median over the repeats
    (<name>_median) when the arm has it, otherwise the reading of the representative repeat
    (gpu[name])."""
    value = _num(_dig(arm, name + "_median"))
    return value if value is not None else _num(_dig(arm, "gpu", name))


def _bounds_text(points: Sequence[Json]) -> str:
    """上下界是什么，用数据里的 bounds_kind 和计时块数写出来（契约 B）。
    What the bounds are, in words, from the bounds_kind and the block counts in the data
    (contract B): "min to max of 32 timed blocks", "p05 to p95 of 64 timed blocks", ..."""
    bounded = [p for p in points if p["lo"] or p["hi"]]
    kinds = {p["kind"] for p in bounded}
    counts = sorted({p["n"] for p in bounded if p["n"]})
    if not bounded:
        return ""
    of = ""
    if counts:
        span = "%d" % counts[0] if len(counts) == 1 else "%d to %d" % (counts[0], counts[-1])
        of = " of %s timed blocks" % span
    if kinds == {"min-max"}:
        return "min to max" + of
    if kinds == {"p05-p95"}:
        return "p05 to p95" + of
    if kinds == {"min-max", "p05-p95"}:
        return "min to max, or p05 to p95 from 40 blocks up"
    return "low to high bound" + of


def _run_flags(run: Json) -> tuple[Json, bool, bool]:
    """一次运行的标记：({"off": [...], "on": [...], "run": [...]}, clean, derived)。
    The flags of one run: ({"off": [...], "on": [...], "run": [...]}, clean, derived).

    契约 v2 的文件自带 flags 和 clean，原样使用。旧格式没有这两项，图自己从 stable、
    disturbed_repeats、finite 和各次重复中位数的离散度推出来（derived 为 True）：旧格式的文件没有
    repeats_disagree 这个标记，一次测量的各次重复不论是否一致都带着加速比；这项检查由图自己来做，
    没通过的数不能不加说明地画出来。
    A contract v2 file carries flags and clean, which are used as they are. The older format has
    neither, and the figure derives them from stable, disturbed_repeats, finite and the spread of
    the per-repeat medians (derived is True): the older format has no repeats_disagree flag, so
    a measurement carries its speedup there whether or not its repeats agree; the figure makes
    that check itself, and a number that fails it must not be drawn without saying so."""
    given, verdict = run.get("flags"), run.get("clean")
    if isinstance(given, dict) or isinstance(verdict, bool):
        flags = {k: [str(f) for f in _list(_dict(given).get(k))] for k in ("off", "on", "run")}
        clean = verdict if isinstance(verdict, bool) else not any(flags.values())
        return flags, clean, False
    flags = {"off": [], "on": [], "run": []}
    for key in ARMS:
        arm = _dict(run.get(key))
        if (_num(arm.get("disturbed_repeats")) or 0.0) > 0.0:
            flags[key].append("disturbed")
        if arm.get("stable") is False:
            flags[key].append("unstable")
        per = [v for v in (_pos(x) for x in _list(arm.get("ns_per_day_per_repeat"))) if v]
        middle = _median(per)
        if (
            len(per) > 1
            and middle
            and 100.0 * (max(per) - min(per)) / middle > REPEATS_DISAGREE_PCT
        ):
            flags[key].append("repeats_disagree")
        if arm.get("finite") is False:
            flags[key].append("non_finite")
    return flags, not any(flags.values()), True


def _flag_line(flags: Json) -> str:
    """一行里写的标记："flagged: OFF <标记>; ON <标记>; run <标记>"：只写有标记的那几项，一项里的
    几个标记用 ", " 连起来（_flag_words）；一项都没有时是 "flagged: no reason recorded"。一次运行
    带哪些标记，写在它自己的 JSON 里。
    The flags as written in a row: "flagged: OFF <flags>; ON <flags>; run <flags>", with only
    the parts that carry flags and the flags of one part joined by ", " (_flag_words);
    "flagged: no reason recorded" when no part carries any. Which flags a run carries is in its
    own JSON."""
    names = (("off", "OFF"), ("on", "ON"), ("run", "run"))
    parts = ["%s %s" % (label, _flag_words(flags[key])) for key, label in names if flags.get(key)]
    return "flagged: " + ("; ".join(parts) if parts else "no reason recorded")


def _run_notes(run: Json) -> list[str]:
    """一次运行的说明（runs[ens].notes，契约 B），只留字符串。说明不是标记：它不改变 clean，也不让
    这一行画成空心。
    The notes of one run (runs[ens].notes of contract B), strings only. A note is not a flag: it
    changes neither clean nor the look of the row (no hollow marker)."""
    return [note for note in _list(run.get("notes")) if isinstance(note, str) and note]


def _note_line(notes: Sequence[str], run: Json) -> str:
    """一行里写的说明："note: GPU clock mismatch (ON / OFF <比值>)"；没有说明时是 ""（<比值> 是
    这次运行的 clock_ratio_on_over_off，文件里没有时不写括号）。
    The notes as written in a row: "note: GPU clock mismatch (ON / OFF <ratio>)"; "" without a
    note (<ratio> is the clock_ratio_on_over_off of the run; the bracket is left out when the
    file has none)."""
    words = []
    for note in notes:
        text = NOTE_TEXT.get(note, note.replace("_", " "))
        ratio = _pos(run.get("clock_ratio_on_over_off"))
        if note == "clock_mismatch" and ratio:
            text += " (ON / OFF %s)" % _fmt(ratio)
        words.append(text)
    return "note: " + "; ".join(words) if words else ""


def _convolution_word(choice: Any) -> str:
    """插件的卷积选择写成 potential/energy/both 三项，用 "/" 连起来，每项是插件自己打印的词，
    "compact" 或 "cuFFT"（upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/
    CudaNonbondedKernels.cu 里 "convolution selection" 那一行）；没有记录时是 ""。
    The plugin's convolution selection as its three entries potential/energy/both joined by "/",
    each the word the plugin itself prints, "compact" or "cuFFT" (the "convolution selection"
    line of upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu);
    "" when nothing was recorded."""
    picked = _dict(choice)
    return "/".join(str(picked[k]) for k in ("potential", "energy", "both") if picked.get(k))


def _convolution_spread(records: Sequence[Any]) -> str:
    """若干次重复（或若干个窗口）的卷积选择不一致时，把每种选择（_convolution_word 的写法）连同它
    出现的次数写出来，次数多的在前："<选择> ×<次数>, <选择> ×<次数>"；一致或没有记录时返回 ""。
    When the convolution selections of several repeats (or windows) differ, each selection (as
    _convolution_word writes it) with the number of times it occurs, the most frequent first:
    "<selection> ×<count>, <selection> ×<count>"; "" when they agree or nothing was recorded."""
    words = [w for w in (_convolution_word(_dig(r, "plugin_convolution")) for r in records) if w]
    tally = Counter(words)
    if len(tally) < 2:
        return ""
    return ", ".join("%s ×%d" % (word, count) for word, count in tally.most_common())


def _md_run(raw: Json) -> Json | None:
    """把 JSON 里的一次运行（一个体系、一个系综）整理成要画的东西；两条路径都没有计时时返回 None。
    One run of the JSON (one system, one ensemble) as what is drawn of it; None when neither arm
    has a timing.

    返回 off, on（_arm_point）, raw, void（末态势能不是有限数）, flags, clean, flagged, derived,
    flag_line, hollow（哪条路径画成空心）, speedup, low, high（包络）, per_repeat, rep_min,
    rep_max, why_no_on。
    Returns off, on (_arm_point), raw, void (a final potential energy that is not finite), flags,
    clean, flagged, derived, flag_line, hollow (the arms drawn hollow), speedup, low, high (the
    envelope), per_repeat, rep_min, rep_max and why_no_on."""
    off, on = _arm_point(raw.get("off")), _arm_point(raw.get("on"))
    if off is None and on is None:
        return None
    # 末态势能不是有限数的一次运行不是有效的模拟：它的计时照样画出来，但不算加速比，
    # 不进标题，也不进"加速比随体系大小"的那条线。
    # A run whose final potential energy is not finite is not a valid simulation: its timings are
    # still drawn, but no speedup is formed from them, and they enter neither the title nor the
    # line of the scaling panel.
    void = any(_dig(raw, key, "finite") is False for key in ARMS)
    flags, clean, derived = _run_flags(raw)
    hollow = [
        key for key in ARMS if flags[key] or flags["run"] or (not clean and not any(flags.values()))
    ]
    entry: Json = {"off": off, "on": on, "raw": raw, "void": void, "why_no_on": ""}
    entry.update(flags=flags, clean=clean, flagged=not clean, derived=derived, hollow=hollow)
    entry["flag_line"] = _flag_line(flags) if not clean else ""
    # clock_mismatch 比的是两条路径的时钟：缺一条路径时这条说明没有意义，不写出来。
    # clock_mismatch compares the clocks of the two arms: with an arm missing the note says
    # nothing and is not written.
    paired = off is not None and on is not None
    entry["notes"] = [n for n in _run_notes(raw) if paired or n != "clock_mismatch"]
    entry["note_line"] = _note_line(entry["notes"], raw)
    entry.update(speedup=None, low=None, high=None, per_repeat=[], rep_min=None, rep_max=None)
    if off and on and not void:
        # 契约 B：speedup_low = ON 的下界 / OFF 的上界，speedup_high = ON 的上界 / OFF 的下界，
        # 是由相反的界组成的"包络"，不是置信区间。JSON 里有就用 JSON 的，没有才自己算。
        # Contract B: speedup_low = the lower bound of ON over the upper bound of OFF and
        # speedup_high = the upper bound of ON over the lower bound of OFF: an envelope built from
        # opposite bounds, not a confidence interval. The JSON's own values win; they are
        # computed here only when absent.
        entry["speedup"] = _pos(raw.get("speedup")) or on["mid"] / off["mid"]
        entry["low"] = _pos(raw.get("speedup_low")) or _ratio(on["lo"], off["hi"])
        entry["high"] = _pos(raw.get("speedup_high")) or _ratio(on["hi"], off["lo"])
        per = [v for v in (_pos(x) for x in _list(raw.get("speedup_per_repeat"))) if v]
        if not per:  # 旧格式：按重复的序号配对 / the older format: paired by repeat index
            pair = [
                [v for v in (_pos(x) for x in _list(_dig(raw, key, "ns_per_day_per_repeat"))) if v]
                for key in ARMS
            ]
            if pair[0] and len(pair[0]) == len(pair[1]):
                per = [b / a for a, b in zip(*pair, strict=False)]
        entry["per_repeat"] = per
        entry["rep_min"] = _pos(raw.get("speedup_per_repeat_min")) or (min(per) if per else None)
        entry["rep_max"] = _pos(raw.get("speedup_per_repeat_max")) or (max(per) if per else None)
    return entry


def _md_systems(data: Json) -> tuple[list[Json], Json]:
    """把 JSON 里的体系整理成要画的行（先按组、组内按原子数排序），并收集写说明要用的材料。
    Turn the systems of the JSON into the rows to draw (ordered by group, and by atom count inside
    a group) and collect what the notes are written from.

    每一行：name, group, n_atoms, accuracy, runs[ensemble]（_md_run 的结果）。组名取自
    systems[i].group（契约 v3）；参照体系那一组排在最后，没有组名的排在它后面。
    Each row: name, group, n_atoms, accuracy, runs[ensemble] (what _md_run returns). The group is
    systems[i].group (contract v3); the group of the reference systems comes last, and systems
    without a group after it."""
    shown: list[Json] = []
    lists = ("no_on", "skipped", "not_finite", "flagged", "convolution", "clocks", "clock_ratios")
    lists += ("noted",)
    remarks: Json = {kind: [] for kind in lists}
    remarks.update(derived=False, legacy=False, arms=0, capped=0, runs=0)
    for system in _list(data.get("systems")):
        if not isinstance(system, dict):
            continue
        name = str(system.get("name") or system.get("spec") or "unnamed system")
        runs: Json = {}
        for ensemble, run in _dict(system.get("runs")).items():
            ens = str(ensemble).lower()
            entry = _md_run(_dict(run))
            if entry is None:
                continue
            tag = "%s %s" % (name, ens.upper())
            if entry["off"] and not entry["on"]:
                refusal = _dig(system, "refusals", ensemble)
                reason = refusal or _dig(system, "errors", ensemble)
                entry["why_no_on"] = (
                    "ON refused" if refusal else ("ON failed" if reason else "ON not run")
                )
                remarks["no_on"].append(tag + (": " + _clip(reason, 90) if reason else ""))
            if entry["void"]:
                remarks["not_finite"].append(tag)
            if entry["flagged"]:
                remarks["flagged"].append("%s (%s)" % (tag, entry["flag_line"][9:]))
                remarks["derived"] = remarks["derived"] or entry["derived"]
            remarks["runs"] += 1
            if entry["notes"]:
                remarks["noted"].append((tag, entry["notes"]))
            ratio = _pos(_dig(run, "clock_ratio_on_over_off"))
            if ratio:
                remarks["clock_ratios"].append(ratio)
            for key in ARMS:
                point, arm = entry[key], _dict(_dig(run, key))
                if not point:
                    continue
                remarks["legacy"] = remarks["legacy"] or point["legacy"]
                remarks["arms"] += 1
                clock = _pos(_arm_gpu(arm, "clock_mhz_p50"))
                if clock:
                    remarks["clocks"].append(clock)
                if _dig(arm, "gpu", "throttled") is True or arm.get("throttled_any") is True:
                    remarks["capped"] += 1
                spread = _convolution_spread(_list(arm.get("repeats")))
                if spread:
                    remarks["convolution"].append("%s %s: %s" % (tag, ARM_SHORT[key], spread))
            runs[ens] = entry
        if not runs:
            # 没有任何计时的体系：写出文件里记下的原因（skipped，或者第一条错误 / 拒绝）。
            # A system without any timing: the reason on record is written out (skipped, or the
            # first error or refusal).
            why = system.get("skipped")
            for key, word in (("errors", "failed"), ("refusals", "refused")):
                texts = [v for v in _dict(system.get(key)).values() if isinstance(v, str) and v]
                if not why and texts:
                    why = "%s: %s" % (word, texts[0])
            remarks["skipped"].append("%s (%s)" % (name, _clip(why or "no timing recorded", 110)))
            continue
        atoms = int(_num(system.get("n_atoms")) or 0)
        accuracy = _dict(system.get("accuracy"))
        group = system.get("group")
        group = " ".join(group.split()) if isinstance(group, str) else ""
        row = {"name": name, "group": group, "n_atoms": atoms, "runs": runs, "accuracy": accuracy}
        shown.append(row)
    # 组的顺序：先是文件里出现的非参照组（按出现的先后），然后是参照组，最后是没有组名的体系。
    # The order of the groups: first the groups of the file that are not the reference group (in
    # order of appearance), then the reference group, and last the systems without a group.
    seen = list(dict.fromkeys(s["group"] for s in shown))

    def rank(group: str) -> tuple[int, int]:
        """一个组在图里的先后。 / Where a group comes in the figure."""
        last = 2 if not group else (1 if group.lower() == REFERENCE_GROUP else 0)
        return last, seen.index(group)

    shown.sort(key=lambda s: (rank(s["group"]), s["n_atoms"], s["name"]))
    return shown, remarks


def _md_primary_group(systems: Sequence[Json]) -> str:
    """标题说的那一组：第一个不是参照组的组名；文件里没有这样的组时返回 ""（标题就说全部体系）。
    The group the title speaks about: the first group name that is not the reference group; ""
    when the file has no such group (the title then speaks about all systems)."""
    for system in systems:
        if system["group"] and system["group"].lower() != REFERENCE_GROUP:
            return system["group"]
    return ""


def _md_notes(data: Json, systems: Sequence[Json], remarks: Json, reference: bool) -> list[str]:
    """demo2 图下方的说明，数据质量的在前：没跑完、等待预算用完、被标记的运行、旧格式，然后是没画出来的
    东西、插件的卷积选择、GPU 时钟和降频标志，最后是各子图怎么读。
    The notes below the demo2 figure, data quality first: an unfinished run, an exhausted wait
    budget, flagged runs, the older format; then whatever is not drawn, the plugin's convolution
    selection, the GPU clocks and throttle flags; and last how the panels are read."""
    notes: list[str] = []
    if data.get("incomplete"):
        last = _clip(_dig(data, "incomplete", "last_step") or "not recorded", 80)
        done, asked = (_num(_dig(data, "summary", key)) for key in ("n_runs", "n_requested"))
        count = ""
        if done is not None and asked:
            count = " %d of the %d requested results are on disk." % (done, asked)
        notes.append(
            'This file carries an "incomplete" marker (last completed step: %s): the run was '
            "interrupted or was still in progress when the file was read.%s No headline is "
            "given; the panels show what was on disk." % (last, count)
        )
    if data.get("quiet_wait_budget_exhausted"):
        notes.append(
            "The quiet-GPU wait budget of this run was used up: a measurement disturbed after "
            "that point could not be repeated and stays flagged."
        )
    if remarks["flagged"]:
        notes.append(
            "Flagged runs (hollow markers, speedup not in bold, left out of the finding in the "
            "title): %s." % _listed(remarks["flagged"], 5)
        )
    if remarks["noted"]:
        # 说明不是标记：写清楚它是什么、为什么不算进 clean。
        # A note is not a flag: what it is and why it does not enter clean is spelled out.
        limit = _pos(_dig(data, "settings", "flag_thresholds", "clock_mismatch_tolerance"))
        apart = "more than %g %% apart" % (100.0 * limit) if limit else "apart"
        kinds = sorted({note for _, listed in remarks["noted"] for note in listed})
        clock = [tag for tag, listed in remarks["noted"] if "clock_mismatch" in listed]
        text = (
            "Notes are not flags: the measurement records them without voiding the run, which "
            "stays clean unless it is flagged for another reason."
        )
        if clock:
            text += (
                ' "GPU clock mismatch" (%d of %d runs): the median GPU clocks of ON and OFF '
                "under load were %s; the ratio ON / OFF is written in the row."
                % (len(clock), remarks["runs"], apart)
            )
        others = [kind.replace("_", " ") for kind in kinds if kind != "clock_mismatch"]
        if others:
            text += " Other notes on record: %s." % _listed(others, 4, ", ")
        notes.append(text)
    if remarks["derived"] or remarks["legacy"]:
        notes.append(
            "This is an %s: it has no clean / flags fields, so the flags were derived by the "
            "figure (stable, disturbed_repeats, per-repeat medians more than %g %% apart); its "
            "bounds are p05 / p95 interpolated from few blocks, i.e. close to min and max."
            % (OLDER_FORMAT, REPEATS_DISAGREE_PCT)
        )
    if remarks["no_on"]:
        notes.append("No ON timing for %s." % _listed(remarks["no_on"], 4))
    if remarks["skipped"]:
        notes.append("Not shown: %s." % _listed(remarks["skipped"], 5))
    if remarks["not_finite"]:
        notes.append(
            "The final potential energy was not finite in: %s. Those timings do not describe a "
            "valid simulation and give no speedup." % _listed(remarks["not_finite"], 6, ", ")
        )
    if remarks["convolution"]:
        notes.append(
            "The plugin's convolution selection (potential/energy/both, parsed from its own log "
            "line) differed between repeats of one arm in: %s." % _listed(remarks["convolution"], 4)
        )
    if remarks["clocks"]:
        limits = _dict(_dig(data, "environment", "gpu_limits"))
        clocks = "GPU clock p50 under load: %s to %s MHz" % (
            _count(min(remarks["clocks"])),
            _count(max(remarks["clocks"])),
        )
        if _num(limits.get("clock_max_graphics_mhz")):
            clocks += " (maximum %s MHz)" % _count(limits["clock_max_graphics_mhz"])
        text = clocks
        if remarks["capped"]:
            text += "; throttle flags were set under load in %d of %d timed arms" % (
                remarks["capped"],
                remarks["arms"],
            )
        if remarks["clock_ratios"]:
            text += "; ON / OFF clock ratio per run %s to %s" % (
                _fmt(min(remarks["clock_ratios"])),
                _fmt(max(remarks["clock_ratios"])),
            )
        # 只有数据里的 GPU 名字说它是笔记本 GPU、并且确实读到了降频标志时，才写明这是笔记本 GPU；
        # 否则只陈述时钟读数。
        # That the GPU is a laptop GPU is said only when the GPU name in the data says laptop
        # and throttle flags were really read; otherwise the clock readings alone are stated.
        laptop = "laptop" in str(_dig(data, "environment", "gpu", "name") or "").lower()
        if laptop and remarks["capped"]:
            text += (
                ". The GPU of this run is a laptop GPU; its clocks and throttle flags are shown "
                "here and are not among the data-quality flags"
            )
        else:
            text += ". Clocks are shown here; they are not one of the data-quality flags"
        notes.append(text + ".")
    if systems:
        notes.append(
            "Throughput rows: the bold number is the speedup ON / OFF (ratio of the medians of "
            "the pooled timed blocks). Envelope: lower bound of ON over upper bound of OFF, and "
            "the reverse (opposite bounds, not a confidence interval). Repeats: the range of the "
            "ratios of the individual repeats. Hollow small dots: timed blocks of a disturbed "
            "repeat."
        )
    box = (
        "Dashed box in the scaling panel: the largest speedup per GPU that NVIDIA published for "
        "six systems of 24k to 409k atoms (NPT, mixed precision) on seven GPUs, between %sx and "
        "%sx; neutral context, not a target." % (_fmt(PUBLISHED["low"]), _fmt(PUBLISHED["high"]))
    )
    name = str(_dig(data, "environment", "gpu", "name") or "")
    if name and not any(tag in name.upper().split() for tag in PUBLISHED_GPUS):
        box += " The GPU of this run is not one of the seven."
    notes.append(box)
    agreement = (
        "Agreement panels: Prolate (the plugin's default) and stock PME are two splittings of "
        "the same Coulomb sum, each with its own truncation error, so the Prolate difference "
        "measures the gap between two errors, not a defect of either. Dashed lines: the typical "
        "values quoted in the plugin's own tests, not pass marks."
    )
    if reference:
        agreement += (
            " The reference panel measures each engine against one converged calculation: the "
            "bold number is the force error of ON (Prolate) over that of OFF."
        )
    else:
        why = _clip(_md_reference_error(data) or "no accuracy.reference block in this result", 120)
        agreement += " No converged-reference panel: %s." % why
    notes.append(agreement)
    return notes


def _md_reference_error(data: Json) -> str:
    """accuracy.reference 缺失时 JSON 里记下的原因（第一个有记录的体系）；没有记录返回 ""。
    The reason the JSON records for a missing accuracy.reference (the first system that has one);
    "" when nothing was recorded."""
    for system in _list(data.get("systems")):
        reason = _dig(system, "accuracy", "reference_error")
        if reason:
            return str(reason)
    return ""


def _md_headline(data: Json, systems: Sequence[Json], simulated: bool) -> str:
    """demo2 图的标题：用数据里干净的加速比写一句结论，从不写死数字。
    The title of the demo2 figure: the finding in words, from the clean speedups in the data,
    never hard-coded.

    规则：文件带 "incomplete" 时不给结论；被标记的运行不进结论的范围，但标题会说有几个、是多少；
    一个干净的都没有时，标题直说"没有干净的对比"。
    Rules: no finding at all when the file carries "incomplete"; a flagged run stays out of the
    range of the finding, but the title says how many there are and what they gave; without a
    single clean run the title says that there is no clean comparison."""
    if simulated:
        return SIMULATED_HEADLINE
    if data.get("incomplete"):
        last = _clip(_dig(data, "incomplete", "last_step") or "not recorded", 60)
        return (
            "Run not finished (last completed step: %s): no headline, the panels show what was "
            "on disk" % last
        )
    if not systems:
        return "No MD timing in this result: nothing was measured"
    every = [(s, ens, run) for s in systems for ens, run in s["runs"].items()]
    every = [item for item in every if item[2]["speedup"]]
    if not every:
        return "No ON / OFF speedup in this result: no system has valid timings from both arms"
    # 标题说的是哪些运行：有分组时是第一个非参照组（例如 JACS / FEP+ benchmark set），否则是全部。
    # 那一组里没有任何加速比时也退回全部。其余的组在标题末尾只报干净和被标记的个数。
    # Which runs the title speaks about: with groups, those of the first group that is not the
    # reference group (the JACS / FEP+ benchmark set, say), otherwise all of them; all of them as
    # well when that group has no speedup at all. The other groups appear at the end of the
    # title with their counts of clean and flagged runs only.
    primary = _md_primary_group(systems)
    pairs = [item for item in every if item[0]["group"] == primary] if primary else every
    if not pairs:
        primary, pairs = "", every
    # 标题说的那些体系里没有加速比的运行（缺一条路径，或者末态能量不是有限数）：它们不进范围，
    # 但标题要说有几个，这样"几个里的几个"和图里的行数对得上。其余各组按运行数报干净和被标记的个数。
    # The runs of the systems the title speaks about that have no speedup (an arm is missing, or
    # a final energy is not finite): they stay out of the range, but the title says how many
    # there are, so that its counts add up to the rows of the figure. The other groups are
    # reported by their numbers of clean and flagged runs.
    scope = [s for s in systems if not primary or s["group"] == primary]
    unpaired = sum(1 for s in scope for run in s["runs"].values() if not run["speedup"])
    rest = [(s, run) for s in systems if s not in scope for run in s["runs"].values()]
    clean = [item for item in pairs if not item[2]["flagged"]]
    flagged = [item for item in pairs if item[2]["flagged"]]
    budget = (
        "; the quiet-GPU wait budget ran out" if data.get("quiet_wait_budget_exhausted") else ""
    )
    ensembles = sorted({ens.upper() for _, ens, _ in pairs})
    under = " (%s)" % ", ".join(ensembles) if ensembles else ""

    def runs(count: int) -> str:
        """ "1 run" 或 "3 runs"。 / "1 run" or "3 runs"."""
        return "%d %s" % (count, "run" if count == 1 else "runs")

    def span(items: Sequence[tuple[Json, str, Json]]) -> str:
        """这些运行的加速比范围，写成一个数或"低 to 高"（格式："<数>x"，或 "<低>x to <高>x"，数由
        _times 写出）。
        The range of the speedups of these runs, as one number or as "low to high" (the format:
        "<number>x", or "<low>x to <high>x", the numbers as _times writes them)."""
        low, high = (f([run["speedup"] for _, _, run in items]) for f in (min, max))
        return (
            _times(low) if _times(low) == _times(high) else "%s to %s" % (_times(low), _times(high))
        )

    # 其余各组：只报个数，被标记的个数后面总跟着 flagged 这个词。
    # The other groups: counts only, and a count of flagged runs always carries the word flagged.
    tail = "; %s without an ON / OFF speedup" % runs(unpaired) if unpaired else ""
    if rest:
        n_clean = sum(1 for _, run in rest if not run["flagged"])
        kinds = {system["group"] or "other systems" for system, _ in rest}
        label = next(iter(kinds)) if len(kinds) == 1 else "other"
        label = "reference systems" if label.lower() == REFERENCE_GROUP else label
        tail += "; %s: %d clean, %d flagged" % (_clip(label, 40), n_clean, len(rest) - n_clean)
    names = {item[0]["name"] for item in pairs}
    if primary:
        where = "on the %s" % _clip(primary, 48)
    elif len(names) == 1:
        where = "for %s" % _clip(next(iter(names)), 32)
    else:
        where = "across %d systems" % len(names)
    if not clean:
        return (
            "No clean ON / OFF comparison %s%s: all %s are flagged (flagged speedups %s; see the "
            "rows and the notes)%s%s"
            % (where, under, runs(len(flagged)), span(flagged), tail, budget)
        )
    low, high = (f([run["speedup"] for _, _, run in clean]) for f in (min, max))
    # 干净的范围和被标记的范围用同一种写法（_times），两个范围的数才能直接比。
    # The clean range and the flagged range are written alike (_times), so that the numbers of
    # the two ranges compare directly.
    if low >= 1.05:
        same = _times(low) == _times(high)
        rate = "%s faster than" % (
            _times(low) if same else "%s to %s" % (_times(low), _times(high))
        )
    elif high <= 0.95:
        least, most = _times(1.0 / high), _times(1.0 / low)
        rate = "%s slower than" % (most if least == most else "%s to %s" % (least, most))
    else:
        rate = "at %s to %s the speed of" % (_times(low), _times(high))
    text = "cuPotential ON runs %s stock OpenMM %s%s" % (rate, where, under)
    if flagged:
        text += ": %s of %d; the %s gave %s" % (
            runs(len(clean)).replace(" run", " clean run"),
            len(pairs),
            runs(len(flagged)).replace(" run", " flagged run"),
            span(flagged),
        )
    else:
        text += ": all %s clean" % runs(len(pairs))
    return text + tail + budget


def md_headline(data: Json | str) -> str:
    """plot_md 会写在图顶的那句标题（由数据算出）；给测试和网页用。
    The title that plot_md writes at the top of the figure (computed from the data); for tests
    and for the demo page."""
    source = _as_data(data)
    systems, _ = _md_systems(source)
    return _md_headline(source, systems, bool(_dig(source, "environment", "simulated")))


def _md_subtitle(data: Json, systems: Sequence[Json]) -> str:
    """demo2 图的副标题：体系和方法（都来自 JSON 的 settings）。
    The sub-title of the demo2 figure: systems and method (all from the settings of the JSON)."""
    st = _dict(data.get("settings"))
    parts = ["OpenMM molecular dynamics"]
    counts = [s["n_atoms"] for s in systems if s["n_atoms"]]
    if len(systems) == 1:
        parts.append(systems[0]["name"] + (", %s atoms" % _count(counts[0]) if counts else ""))
    elif systems:
        sizes = ", %s to %s atoms" % (_count(min(counts)), _count(max(counts))) if counts else ""
        tally = Counter(s["group"] for s in systems if s["group"])
        if tally and sum(tally.values()) == len(systems):
            # "8 × JACS / FEP+ benchmark set + 3 × reference"
            named = " + ".join("%d × %s" % (n, _clip(group, 40)) for group, n in tally.items())
            parts.append("%d systems (%s)%s" % (len(systems), named, sizes))
        else:
            parts.append("%d systems%s" % (len(systems), sizes))
    tolerance = _pos(st.get("ewald_tolerance"))
    method = [
        "%g fs time step" % st["timestep_fs"] if _num(st.get("timestep_fs")) else None,
        "%g nm cutoff" % st["cutoff_nm"] if _num(st.get("cutoff_nm")) else None,
        "Ewald tolerance %s in both arms" % _sci(tolerance) if tolerance else None,
        "H mass %g amu" % st["hydrogen_mass_amu"] if _num(st.get("hydrogen_mass_amu")) else None,
        "%g K" % st["temperature_k"] if _num(st.get("temperature_k")) else None,
    ]
    blocks = _num(st.get("n_blocks")) or _num(st.get("min_blocks"))
    floor = _pos(st.get("min_block_seconds"))
    timing = [
        "%d repeats per arm" % st["repeats"] if _num(st.get("repeats")) else None,
        "run order %s" % st["order"] if st.get("order") else None,
        ("%d timed blocks per repeat" if _num(st.get("n_blocks")) else "at least %d timed blocks")
        % blocks
        if blocks
        else None,
        "each at least %g s" % floor if floor else None,
    ]
    for group in (method, timing):
        if any(group):
            parts.append(", ".join(item for item in group if item))
    return "  ·  ".join(parts)


def _throughput_rows(systems: Sequence[Json], ensemble: str) -> list[Json]:
    """速度子图的每一行：OFF 和 ON 的点、右侧的加速比和它的两个范围、被标记时的一行标记。
    The rows of a throughput panel: the OFF and the ON point, the speedup with its two ranges on
    the right, and the line of flags of a flagged run."""
    rows: list[Json] = []
    for system in systems:
        run = _dict(system["runs"].get(ensemble))
        row: Json = {"off": run.get("off"), "on": run.get("on"), "label": "", "sub": ""}
        row.update(quiet=False, flag=run.get("flag_line", ""), hollow=run.get("hollow", []))
        row["note"] = run.get("note_line", "")
        if run.get("void"):  # 不是有效的模拟：不写加速比 / not a valid simulation: no speedup
            row["quiet"], row["label"] = True, "invalid: non-finite energy"
        elif run.get("speedup"):
            row["label"] = _times(run["speedup"])
            # 被标记的加速比不用粗体，并且紧跟着 flagged 这个词：它不是结论的一部分。
            # A flagged speedup is not set in bold and is followed by the word flagged: it is not
            # part of the finding.
            row["quiet"] = bool(run.get("flagged"))
            if row["quiet"]:
                row["label"] += "  flagged"
            # 第二行从两个中位数写起：ns/day 是这个子图的量，不该只能从对数轴上估读。
            # The second line opens with the two medians: ns/day is the quantity of this panel
            # and should not have to be read off a log axis.
            ranges = ["%s → %s ns/day" % (_count(run["off"]["mid"]), _count(run["on"]["mid"]))]
            if run.get("low") and run.get("high"):
                ranges.append("envelope %s–%s" % (_fmt(run["low"]), _fmt(run["high"])))
            if run.get("rep_min") and run.get("rep_max"):
                ranges.append("repeats %s–%s" % (_fmt(run["rep_min"]), _fmt(run["rep_max"])))
            row["sub"] = " · ".join(ranges)
        else:
            row["quiet"] = True
            row["label"] = (run.get("why_no_on") or "OFF not run") if run else "not measured"
        rows.append(row)
    return rows


def _efficiency_rows(systems: Sequence[Json], ensemble: str) -> list[Json]:
    """每瓦速度子图的每一行；没有功耗数据的体系标成 no power data。
    The rows of the efficiency panel; a system without power data is labelled as such.

    数值取 ns_per_day_per_gpu_board_watt（各次重复的"速度 / 整卡功耗"的中位数）；旧格式的文件里它叫
    ns_per_day_per_watt。功耗后面写两条路径的 GPU 时钟（clock_mhz_p50），读图的人可以把自己这次
    运行里两条路径的功耗和时钟对照着看。
    The value is ns_per_day_per_gpu_board_watt (the median over repeats of throughput over board
    power); the older format calls it ns_per_day_per_watt. Next to the power the GPU clocks of
    both arms (clock_mhz_p50) are written, so that the reader can set power and clock of the two
    arms of their own run side by side."""
    rows: list[Json] = []
    for system in systems:
        run = _dict(system["runs"].get(ensemble))
        raw = _dict(run.get("raw"))
        row: Json = {"label": "no power data", "sub": "", "quiet": True, "flag": ""}
        row["hollow"] = run.get("hollow", [])
        for key in ARMS:
            arm = _dict(raw.get(key))
            value = _pos(arm.get("ns_per_day_per_gpu_board_watt"))
            row[key] = _bare_point(value or _pos(arm.get("ns_per_day_per_watt")))
        if run.get("void"):
            row["label"] = "invalid: non-finite energy"
        elif row["off"] and row["on"]:
            row["label"] = _times(row["on"]["mid"] / row["off"]["mid"])
            row["quiet"] = bool(run.get("flagged"))
            if row["quiet"]:
                row["label"] += "  flagged"
            watts = [_arm_gpu(raw.get(key), "power_w_p50") for key in ARMS]
            clocks = [_arm_gpu(raw.get(key), "clock_mhz_p50") for key in ARMS]
            parts = []
            if watts[0] and watts[1]:
                parts.append("%.0f → %.0f W" % (watts[0], watts[1]))
            if clocks[0] and clocks[1]:
                parts.append("%s → %s MHz" % (_count(clocks[0]), _count(clocks[1])))
            row["sub"] = " · ".join(parts)
        elif row["off"] or row["on"]:
            row["label"] = "one arm only"
        rows.append(row)
    return rows


def _startup_rows(systems: Sequence[Json], ensemble: str) -> tuple[list[Json], bool]:
    """启动时间子图的每一行：每条路径"建 Context + 首次使用"的秒数（各次重复的中位数）。
    The rows of the start-up panel: Context creation plus first use in seconds for each arm
    (medians over the repeats). The second return value is True when a first-use time exists.

    插件把设备上的准备工作推迟到首次使用（上游测试
    upstream/plugins/openmm/tests/test_compact_policy.py 的注释："Device setup (and backend
    selection) is deferred to first use"），所以只看建 Context 的时间会漏掉它；first_use_seconds
    量的是第一步加一次取能量。旧格式的文件只有 setup_seconds（建 Context），那时只画这一项。
    The plugin defers its device set-up to the first use (a comment in
    upstream/plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend selection)
    is deferred to first use"), so the time to build the Context alone would miss it;
    first_use_seconds is the first step plus one energy read-out. The older format has
    setup_seconds only (Context creation), and then that alone is drawn."""
    rows: list[Json] = []
    timed = False
    for system in systems:
        run = _dict(system["runs"].get(ensemble))
        raw = _dict(run.get("raw"))
        row: Json = {"label": "not recorded", "sub": "", "quiet": True, "flag": "", "hollow": []}
        first: dict[str, float | None] = {}
        for key in ARMS:
            arm = _dict(raw.get(key))
            context = _num(arm.get("context_seconds"))
            if context is None:
                context = _num(arm.get("setup_seconds"))
            first[key] = _num(arm.get("first_use_seconds"))
            known = [v for v in (context, first[key]) if v is not None]
            row[key] = _bare_point(_pos(sum(known))) if known else None
            timed = timed or first[key] is not None
        if row["off"] and row["on"]:
            row["label"] = _seconds(row["on"]["mid"] - row["off"]["mid"]).replace("-", "−")
            if row["on"]["mid"] >= row["off"]["mid"]:
                row["label"] = "+" + row["label"]
            row["quiet"] = False
            if first["off"] is not None and first["on"] is not None:
                row["sub"] = "first use %s → %s" % (_seconds(first["off"]), _seconds(first["on"]))
        elif row["off"] or row["on"]:
            row["label"] = "one arm only"
        rows.append(row)
    return rows, timed


def _remark_lines(fig: Figure, row: Json, width_in: float) -> list[str]:
    """一行下面写的标记和说明，排成一行或两行：放得下就 "flagged: ... · note: ..." 一行；放不下时
    标记一行、说明一行（各自再放不下才截断）。没有标记也没有说明时返回 []。
    The flags and notes written below a row, laid out in one line or two: "flagged: ... · note:
    ..." on one line where it fits; otherwise the flags on one line and the notes on the next
    (each cut only when it does not fit on its own). [] without flags and notes."""
    flag, note = str(row.get("flag") or ""), str(row.get("note") or "")
    both = " · ".join(text for text in (flag, note) if text)
    if not both:
        return []
    if not (flag and note) or _text_width(fig, both, F_NOTE) <= width_in:
        return [_fit(fig, both, F_NOTE, width_in)]
    return [_fit(fig, flag, F_NOTE, width_in), _fit(fig, note, F_NOTE, width_in)]


def _row_marks(row: Json) -> list[float]:
    """一行里画出来的所有横坐标（中位数、上界、每个计时块）。
    Every x position drawn in one row (medians, upper bounds and each timed block)."""
    points = [row[key] for key in ARMS if row.get(key)]
    return [v for p in points for v in (p["mid"], p["hi"], *p["blocks"], *p["shaky"]) if v]


def _dumbbell_limits(
    cv: _Canvas, panels: Sequence[tuple[Axes, Sequence[Json]]]
) -> tuple[float, float] | None:
    """几个并排的哑铃图共用的对数坐标范围；右边按标签的实际宽度留出位置，标签不会被裁掉。
    The log range shared by dumbbell panels that sit side by side; room is left on the right for
    the measured width of the labels, so that no label is cut off."""
    points = [row[key] for _, rows in panels for row in rows for key in ARMS if row.get(key)]
    values = [v for p in points for v in (p["mid"], p["lo"], p["hi"], *p["blocks"], *p["shaky"])]
    values = [v for v in values if v]
    if not values:
        return None
    # 轴的下端在"不大于最小值的那个整刻度"再往下一点：每个点的两侧都有带标签的刻度。
    # The axis starts a little below the tidy tick that is not above the smallest value, so that
    # every point lies between two labelled ticks.
    fine = math.log10(max(values) / min(values)) < 0.8
    log_low = math.log10(_tick_below(min(values), fine) / LOW_PAD)
    span = math.log10(max(values) * 1.10) - log_low
    for ax, rows in panels:
        width_pt = _axes_size_pt(ax)[0]
        for row in rows:
            marks = _row_marks(row)
            if not marks:
                continue
            widest = max(
                _text_width(cv.fig, row["label"], 10.5, "bold"),
                _text_width(cv.fig, row["sub"], F_NOTE),
            )
            # 标签占的宽度份额 / the share of the width taken by the label
            share = min(0.55, (72.0 * widest + 20.0) / width_pt)
            span = max(span, (math.log10(max(marks)) - log_low) / (1.0 - share))
    return 10.0**log_low, 10.0 ** (log_low + span)


def _draw_dumbbell(
    ax: Axes,
    t: Theme,
    rows: Sequence[Json],
    limits: tuple[float, float] | None,
    xlabel: str,
    labels: Sequence[tuple[str, str]] | None,
    sub: str,
    layout: Json | None = None,
) -> str:
    """哑铃图：每个体系一行，对数横轴；大点 = 中位数，粗线 = 上下界，下面一排小点 = 每个计时块。
    A dumbbell panel: one row per system on a log axis; large dot = median, bar = the bounds, the
    strip of small dots below = every timed block. layout: the positions of the rows (_row_layout;
    by default one row after the other without groups).

    为什么用对数轴上的点而不是柱子：各行的数值相差很大时，线性轴上数值小的那些行的柱子只剩一条线，
    对数轴上每一行不论数值大小都看得清；对数轴上"OFF 到 ON 的距离"就是加速比，各行之间可以直接
    比较。被标记的路径画成空心，标记和说明写在这一行的第三行（标记在前；说明不是标记，不改变点的
    画法）。
    Why dots on a log axis and not columns: where the values of the rows differ widely, the
    columns of the rows with small values shrink to slivers on a linear axis, while a log axis
    shows every row equally well whatever its value; on a log axis the distance from OFF to ON
    is the speedup itself and is comparable between rows. A flagged arm is drawn hollow; flags
    and notes are written on the third line of the row (flags first; a note is not a flag and
    leaves the markers as they are)."""
    if limits is None or not rows:
        _blank(ax, t, "No value to draw in this panel.")
        return sub
    layout = layout or _row_layout([""] * len(rows))
    _style(ax, t, grid="x", spine="bottom")
    # 刻度只画到数据为止：轴的右段是留给标签的，那里的刻度会让人以为数据到了那么远。
    # Ticks stop where the data stop: the right part of the axis is room for the labels, and
    # ticks there would suggest that the data reach that far.
    reach = min(limits[1], 1.35 * max(v for row in rows for v in _row_marks(row) or [limits[0]]))
    ticks = _log_ticks(limits[0], reach) if reach > limits[0] else []
    ticks = ticks if len(ticks) > 1 else _log_ticks(*limits)
    # 轴的下端是按"最小值下方的整刻度"定的（_dumbbell_limits）：这个刻度一定要画出来。
    # The lower end of the axis was set from the tidy tick under the smallest value
    # (_dumbbell_limits): that tick has to be drawn.
    floor = float("%.6g" % (limits[0] * LOW_PAD))
    _log_axis(ax, limits, sorted({*ticks, floor}), _plain)
    _rows_axis(ax, t, layout, labels)
    ax.set_xlabel(xlabel, fontsize=F_SMALL, labelpad=5)
    width_in = _axes_size_pt(ax)[0] / 72.0
    # 一行里三条线（点、计时块、标记）的间距按 pt 定，行很高时（只有一两个体系）不会被拉开。
    # The spacing of the three lines of a row (dots, timed blocks, flags) is set in points, so
    # that a tall row (one or two systems only) does not pull them apart.
    unit = _row_unit(ax, layout)
    remarks = [_remark_lines(ax.figure, row, width_in - 0.15) for row in rows]
    # 有的行的标记和说明要占两行时，每一行的内容整体上移一点，第二行才不会越过行间的细线。
    # When some row needs two lines for its flags and notes, the content of every row moves up a
    # little, so that the second line does not cross the hairline between the rows.
    lift = 0.11 * unit * (max((len(lines) for lines in remarks), default=1) - 1)
    for i, row, lines in zip(layout["ys"], rows, remarks, strict=False):
        i -= max(0.0, lift)
        y_dot, y_strip, y_flag = i - 0.22 * unit, i + 0.08 * unit, i + 0.35 * unit
        if row["off"] and row["on"]:
            ends = [row["off"]["mid"], row["on"]["mid"]]
            ax.plot(
                ends, [y_dot, y_dot], color=t["muted"], lw=1.2, solid_capstyle="round", zorder=2
            )
        for key in ARMS:
            point = row[key]
            if not point:
                continue
            if point["lo"] and point["hi"]:
                ax.plot([point["lo"], point["hi"]], [y_dot, y_dot], color=t[key], lw=2.6, zorder=3)
            # 计时块沿竖直方向错开一点（确定性的，不是随机数），重叠的点才看得出有多少个。
            # The blocks are spread a little vertically (deterministic, not random), so that
            # coincident dots still show how many there are.
            for values, hollow in ((point["blocks"], False), (point["shaky"], True)):
                jitter = [((j * 0.618034) % 1.0 - 0.5) * 0.15 * unit for j in range(len(values))]
                spread = [y_strip + shift for shift in jitter]
                look = dict(s=11, alpha=0.5, linewidths=0, color=t[key])
                if hollow:
                    look = dict(s=12, facecolors="none", edgecolors=t[key], linewidths=0.8)
                ax.scatter(values, spread, zorder=3, **look)
            hollow = key in row["hollow"]
            ax.plot([point["mid"]], [y_dot], zorder=5, **_marker(t, t[key], hollow=hollow))
        # 标签写在这一行最右边的标记右侧；一个点都没有的行，说明写在行首。
        # The label goes right of the right-most mark of the row; a row without any point has its
        # remark at the start of the row.
        marks = _row_marks(row)
        anchor, shift = (max(marks), 10) if marks else (limits[0], 8)
        # 行里的字都垫一块背景色：竖的网格线在字的后面断开，不从字中间穿过去。用色块而不用描边：
        # 描边会让 SVG 里的每个字都变成单独的轮廓，文件大出好几倍。
        # Every text of a row lies on a patch in the surface colour: a vertical grid line breaks
        # behind the words instead of running through them. A patch and not a stroke around the
        # glyphs: a stroke turns every character of the SVG into an outline of its own and makes
        # the file several times larger.
        knockout = dict(facecolor=t["surface"], edgecolor="none", pad=0.6)
        place = dict(ha="left", va="center", bbox=knockout)
        if row["quiet"]:
            _note(ax, row["label"], (anchor, y_dot), (shift, 0), color=t["text2"], **place)
        else:
            look = dict(fontsize=10.5, fontweight="bold", color=t["text"])
            _note(ax, row["label"], (anchor, y_dot), (shift, 0), **look, **place)
        if row["sub"]:
            look = dict(fontsize=F_NOTE, color=t["text2"])
            _note(ax, row["sub"], (anchor, y_strip), (shift, 0), **look, **place)
        for k, text in enumerate(lines):
            spot = dict(xycoords=("axes fraction", "data"), fontsize=F_NOTE, color=t["text2"])
            _note(ax, text, (0.0, y_flag + 0.25 * unit * k), (6, 0), **spot, **place)
    return sub


def _best_spot(
    ax: Axes,
    text: str,
    spots: Sequence[tuple[tuple[float, float], tuple[float, float], str, str]],
    obstacles: Sequence[tuple[float, float]],
    **look: Any,
) -> Text:
    """把一个标签放在候选位置里压到的障碍点最少的那个（候选按优先顺序给出），返回这个标签。
    Put a label at the candidate position that covers the fewest obstacle points (candidates come
    in order of preference) and return it.

    spots: (数据坐标的锚点, 偏移 pt, ha, va)；obstacles: 显示坐标（像素）里的点，例如每个标记的
    中心和线上的采样点。伸出坐标系的候选算作最差。位置由数据决定，所以不能写死。
    spots: (anchor in data coordinates, offset in pt, ha, va); obstacles: points in display
    coordinates (pixels), for example the centre of every marker and samples along the lines. A
    candidate that reaches outside the axes counts as the worst. The position depends on the data,
    which is why it cannot be fixed in the code."""
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    pad = 5.0 * ax.figure.dpi / 72.0
    best: tuple[int, Text] | None = None
    for xy, offset, ha, va in spots:
        label = _note(ax, text, xy, offset, ha=ha, va=va, **look)
        box = label.get_window_extent(renderer)
        hits = sum(
            1
            for px, py in obstacles
            if box.x0 - pad <= px <= box.x1 + pad and box.y0 - pad <= py <= box.y1 + pad
        )
        if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1:
            hits += 1000
        if best is None or hits < best[0]:
            if best is not None:
                best[1].remove()
            best = (hits, label)
        else:
            label.remove()
        if best[0] == 0:
            break
    assert best is not None  # spots 不为空 / spots is never empty
    return best[1]


def _box_obstacles(box: Any, nx: int = 8, ny: int = 3) -> list[tuple[float, float]]:
    """一个文字框（显示坐标）变成一组障碍点：后放的标签要避开它。
    A text box (display coordinates) as a set of obstacle points, for the labels placed after it
    to avoid."""
    xs, ys = np.linspace(box.x0, box.x1, nx), np.linspace(box.y0, box.y1, ny)
    return [(float(x), float(y)) for x in xs for y in ys]


def _segment_obstacles(
    ax: Axes, start: tuple[float, float], end: tuple[float, float]
) -> list[tuple[float, float]]:
    """一条线段（两端是数据坐标）变成一串障碍点（显示坐标），大约每 3 pt 一个：后放的标签要避开它。
    A line segment (its ends in data coordinates) as a row of obstacle points (display
    coordinates), about one every 3 pt, for the labels placed after it to avoid."""
    (x0, y0), (x1, y1) = (ax.transData.transform(point) for point in (start, end))
    count = max(2, int(math.hypot(x1 - x0, y1 - y0) / (3.0 * ax.figure.dpi / 72.0)) + 1)
    xs, ys = np.linspace(x0, x1, count), np.linspace(y0, y1, count)
    return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]


# 点旁边的名字离点多远（pt）：先试紧挨着的一圈，放不下再一圈一圈往外，外圈的名字用一条细线引回它
# 的点。
# How far from its point (pt) a name may be written: the ring next to the point first, then one
# ring after the other further out; a name on an outer ring is tied to its point by a hairline.
NAME_RINGS = (8.0, 16.0, 24.0, 34.0, 46.0)
# 不在线上的点（参照体系）的标记大小（pt）：比线上的点小一号。
# The marker size (pt) of a point off the line (a reference system): a size below the points on
# the line.
OFF_LINE_PT = 7.0
# 紧挨着点、不用引线的名字：别的标记到名字的距离至少是自己的点的这么多倍，名字才算"明显是它的"。
# A name next to its point, without a leader line: every other marker has to be at least this many
# times as far from the name as the point's own marker for the name to be plainly its own.
NAME_MARGIN = 1.3
# 一条引线最多有几个采样点（每 1 pt 一个）可以贴着范围线：横穿一条范围线只占两三个，沿着它走则占
# 一长串，那样的引线和范围线分不开。
# How many samples of a leader line (one per pt) may lie on a range line: crossing one takes two
# or three, running along it takes a long row, and such a leader cannot be told from the range.
LEADER_ON_RANGE = 4
# 两个标记的中心离得比这（pt）还近时共用一个名字：大约半个标记，一个的中心落在另一个的圆里。
# Two markers whose centres are closer than this (pt) share one name: about half a marker, the
# centre of one lying inside the disc of the other.
NAME_JOIN_PT = 4.5


def _name_point(
    ax: Axes,
    t: Theme,
    text: str,
    anchor: tuple[float, float],
    obstacles: Sequence[tuple[float, float]],
    barriers: Sequence[tuple[float, float]],
    markers: Sequence[tuple[float, float]],
    own: Sequence[int],
    always: bool,
    ranges: Sequence[tuple[float, float]] = (),
    boxes: Sequence[Any] = (),
    wires: list[tuple[float, float]] | None = None,
    **look: Any,
) -> tuple[Text, list[tuple[float, float]]] | None:
    """把一个点的名字写在它旁边，返回 (标签, 后放的标签要避开的障碍点)；always 为假而且哪个位置都不行
    时不写，返回 None；always 为真时退而取压到的障碍最少的位置。
    Write the name of a point next to it; returns (the label, the obstacle points the labels
    placed after it have to avoid). Without always nothing is written when no position qualifies
    and None is returned; with always the position that covers the fewest obstacles is taken
    instead.

    候选位置一圈一圈往外试（NAME_RINGS）。每个候选都不许压任何障碍点、不许伸出坐标系。紧挨着点的
    名字（不用引线）还要求"离它最近的标记就是自己的点"：点挤在一起时，一个名字可以完全不压东西、却比
    离自己的点更靠近别的点，读的人会把它安到别的点上。离得远的名字用一条 0.6 pt 的引线连回自己的点，
    归属由引线说明，所以改成要求引线不碰别的标记、不穿过连线（barriers）。
    The candidate positions are tried ring after ring outwards (NAME_RINGS). No candidate may
    cover an obstacle or reach outside the axes. A name next to its point (which needs no leader
    line) must also have the point's own marker as its nearest one: among crowded points a name
    can cover nothing at all and still lie closer to another point than to its own, and a reader
    would attach it to that one. A name further out is tied to its point by a 0.6 pt leader
    line, which settles whose name it is; what is required there instead is that the leader
    touches no other marker and does not cross the connecting line (barriers).

    "最近的标记是自己的点"先按严格的标准试（别的标记至少远 NAME_MARGIN 倍），所有位置都不行再按
    宽松的标准（自己的点不比别的远）试一遍：挤在一起的点宁可用引线，也不要一个两头都挨着的名字。
    引线还不许穿过已经写好的名字（boxes），不许沿着一条范围线走（ranges），不许和先画的引线相交
    （wires，这里画的引线也加进去）。
    "Its own marker is the nearest" is tried strictly first (every other marker at least
    NAME_MARGIN times as far) and, when no position passes, once more leniently (the own marker
    no further than any other): among crowded points a leader line is better than a name that
    sits between two points. A leader also must not run through a name that is written already
    (boxes), along a range line (ranges) or across a leader drawn before (wires, to which the
    leader drawn here is added).

    obstacles, barriers, markers, ranges: 显示坐标（像素）；boxes: 已经写好的文字的框；own: 这个名字
    的点在 markers 里的序号（几个标记几乎重合、共用一个名字时不止一个，anchor 是它们的中心）。
    obstacles, barriers, markers, ranges: display coordinates (pixels); boxes: the boxes of the
    texts written already; own: the indices in markers of the points this name belongs to (more
    than one where markers all but coincide and share one name, anchor being their centre)."""
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    scale = ax.figure.dpi / 72.0
    pad = 2.5 * scale
    cloud = np.array(obstacles, dtype=float).reshape(-1, 2)
    walls = np.array(barriers, dtype=float).reshape(-1, 2)
    rails = np.array(ranges, dtype=float).reshape(-1, 2)
    drawn = np.array(wires or [], dtype=float).reshape(-1, 2)
    marks = np.array(markers, dtype=float).reshape(-1, 2)
    own = list(own)
    others = np.delete(marks, own, axis=0)
    mx, my = marks[own].mean(axis=0)
    best: tuple[float, tuple[tuple[float, float], str, str]] | None = None

    def write(spot: tuple[tuple[float, float], str, str]) -> Any:
        """在一个候选位置写出名字，返回 (标签, 它的框)。
        Write the name at one candidate position; returns (the label, its box)."""
        offset, ha, va = spot
        label = _note(ax, text, anchor, offset, ha=ha, va=va, **look)
        return label, label.get_window_extent(renderer)

    def leader(box: Any) -> np.ndarray | None:
        """从点到名字的框上最近一点的引线的两端（像素）；名字紧挨着点、不用引线时是 None。引线从标记的
        边上起，到离名字 1.5 pt 处止。
        The two ends (pixels) of the leader line from the point to the nearest point of the
        name's box; None for a name next to its point, which needs no leader. The leader starts
        at the rim of the marker and stops 1.5 pt short of the name."""
        near = (min(max(mx, box.x0), box.x1), min(max(my, box.y0), box.y1))
        length = math.hypot(near[0] - mx, near[1] - my)
        if length < 13.0 * scale:
            return None
        ux, uy = (near[0] - mx) / length, (near[1] - my) / length
        first = (mx + 5.0 * scale * ux, my + 5.0 * scale * uy)
        last = (near[0] - 1.5 * scale * ux, near[1] - 1.5 * scale * uy)
        return np.array([first, last])

    def clear(ends: np.ndarray) -> bool:
        """这条引线是不是不碰别的标记（5 pt 以内算碰）、不穿过连线（1.5 pt 以内算穿过）、不穿过已经
        写好的名字、不沿着一条范围线走。
        Whether this leader touches no other marker (within 5 pt counts as touching), does not
        cross the connecting line (within 1.5 pt counts as crossing), does not run through a name
        written already and does not run along a range line."""
        count = max(2, int(float(np.hypot(*(ends[1] - ends[0]))) / scale) + 1)
        along = ends[0] + np.linspace(0.0, 1.0, count)[:, None] * (ends[1] - ends[0])

        def gaps(points: np.ndarray) -> np.ndarray:
            """引线上每个采样点到一组点的最近距离。
            The distance of every sample of the leader from the nearest of a set of points."""
            both = np.hypot(
                along[:, None, 0] - points[None, :, 0], along[:, None, 1] - points[None, :, 1]
            )
            return both.min(axis=1)

        for points, limit in ((others, 5.0 * scale), (walls, 1.5 * scale), (drawn, 2.0 * scale)):
            if len(points) and float(gaps(points).min()) < limit:
                return False
        if len(rails) and int((gaps(rails) < 1.5 * scale).sum()) > LEADER_ON_RANGE:
            return False
        for box in boxes:
            inside = (along[:, 0] >= box.x0 - scale) & (along[:, 0] <= box.x1 + scale)
            inside &= (along[:, 1] >= box.y0 - scale) & (along[:, 1] <= box.y1 + scale)
            if bool(inside.any()):
                return False
        return True

    def finish(label: Text, box: Any) -> tuple[Text, list[tuple[float, float]]]:
        """画出引线（需要时），返回 (标签, 它和引线的障碍点)。
        Draw the leader (when one is needed); returns (the label, the obstacle points of the
        label and of its leader)."""
        found = _box_obstacles(box)
        ends = leader(box)
        if ends is not None:
            data = ax.transData.inverted().transform(ends)
            ax.plot(data[:, 0], data[:, 1], color=t["text2"], lw=0.6, zorder=4.6)
            wire = _segment_obstacles(ax, tuple(data[0]), tuple(data[1]))
            found += wire
            if wires is not None:
                wires.extend(wire)
        return label, found

    for margin in (NAME_MARGIN, 1.0):
        for reach in NAME_RINGS:
            spots = [
                ((reach, reach), "left", "bottom"),
                ((-reach, -reach), "right", "top"),
                ((reach, -reach), "left", "top"),
                ((-reach, reach), "right", "bottom"),
                ((0.0, 1.6 * reach), "center", "bottom"),
                ((0.0, -1.6 * reach), "center", "top"),
                ((1.5 * reach, 0.0), "left", "center"),
                ((-1.5 * reach, 0.0), "right", "center"),
            ]
            if reach > NAME_RINGS[0]:
                # 外圈（带引线）再加八个斜的方向：挤在一起的点才各有一条不相交的引线。
                # The outer rings (with a leader line) get eight more oblique directions, so that
                # crowded points can each have a leader that crosses no other.
                for flat, steep in ((1.4, 0.6), (0.6, 1.4)):
                    for sx, ha in ((1.0, "left"), (-1.0, "right")):
                        for sy, va in ((1.0, "bottom"), (-1.0, "top")):
                            spots.append(((sx * flat * reach, sy * steep * reach), ha, va))
            for spot in spots:
                label, box = write(spot)
                inside = frame.x0 <= box.x0 and box.x1 <= frame.x1
                inside = inside and frame.y0 <= box.y0 and box.y1 <= frame.y1
                hits = 0
                if len(cloud):
                    within = (cloud[:, 0] >= box.x0 - pad) & (cloud[:, 0] <= box.x1 + pad)
                    within &= (cloud[:, 1] >= box.y0 - pad) & (cloud[:, 1] <= box.y1 + pad)
                    hits = int(within.sum())
                ends = leader(box)
                if ends is None:
                    # 每个标记到这个框的距离（标记在框里时是 0）；自己的点必须是最近的，而且别的
                    # 标记至少远 margin 倍。
                    # The distance of every marker from this box (zero for a marker inside it);
                    # the point's own marker has to be the nearest one, every other marker being
                    # at least margin times as far.
                    dx = np.maximum(np.maximum(box.x0 - marks[:, 0], marks[:, 0] - box.x1), 0.0)
                    dy = np.maximum(np.maximum(box.y0 - marks[:, 1], marks[:, 1] - box.y1), 0.0)
                    apart = np.hypot(dx, dy)
                    rest = np.delete(apart, own)
                    mine = not len(rest) or bool(apart[own].min() * margin <= rest.min() + 1e-6)
                else:
                    mine = clear(ends)
                if inside and mine and hits == 0:
                    return finish(label, box)
                label.remove()
                score = hits + (0.0 if inside else 1e6) + (0.0 if mine else 1e3)
                if best is None or score < best[0]:
                    best = (score, spot)
    if not always or best is None:
        return None
    return finish(*write(best[1]))


def _draw_scaling(ax: Axes, t: Theme, systems: Sequence[Json], ensembles: Sequence[str]) -> str:
    """加速比随原子数的变化（对数横轴）：每个系综一条线；每个点上粗短线 = 各次重复的比值范围，
    细线 = 包络；虚线框是 NVIDIA 公布的范围。
    Speedup against the number of atoms (log x-axis): one line per ensemble; at every point the
    thick short bar is the range of the per-repeat ratios and the thin line the envelope; the
    dashed box is the range NVIDIA published.

    线和标记用文字色、靠线型和标记形状区分：加速比是 ON/OFF 的导出量，既不是蓝也不是绿。有分组时
    线只连标题说的那一组（例如 JACS / FEP+ benchmark set）；其余体系（参照体系）是不连线的点，
    旁边写名字。纵轴的范围由中位数和各次重复的范围决定；包络比它宽得多时在顶边截断并写出它到
    哪里，这样很宽的包络不会把中位数压成一条线。
    Lines and markers wear text ink and differ by dash pattern and marker shape: the speedup is
    derived from ON and OFF and is neither blue nor green. With groups the line connects the
    group the title speaks about (the JACS / FEP+ benchmark set, say) and nothing else; the other
    systems (the reference systems) are points without a line, with their names next to them. The
    y-range follows the medians and the per-repeat ranges; an envelope much wider than that is
    cut at the top edge with its end written out, so that a very wide envelope cannot squeeze the
    medians into a line."""
    ink = t["text"]
    looks = {"npt": ("-", "o", 8.5), "nvt": (DASH, "s", 8.0)}
    primary = _md_primary_group(systems)
    series: dict[str, list[Json]] = {}
    for ens in ensembles:
        points = []
        for system in systems:
            run = _dict(system["runs"].get(ens))
            if system["n_atoms"] > 0 and run.get("speedup"):
                point = {"x": float(system["n_atoms"]), "y": run["speedup"]}
                point.update(
                    lo=run["low"], hi=run["high"], rmin=run["rep_min"], rmax=run["rep_max"]
                )
                point.update(name=system["name"], flagged=run["flagged"])
                points.append(dict(point, line=not primary or system["group"] == primary))
        if points:
            series[ens] = sorted(points, key=lambda p: p["x"])
    if not series:
        _blank(
            ax,
            t,
            "No speedup to draw: it needs both arms of at least one system with a known atom "
            "count and finite energies.",
        )
        return ""
    _style(ax, t, grid="y", spine="bottom")
    every = [p for points in series.values() for p in points]
    # 纵轴的范围由所有的中位数和"干净的运行"的范围决定；被标记的运行的范围可以很宽（一次受干扰的
    # 重复就够了），超出的部分在边上截断并写明它到哪里。
    # The y-range is set by all medians and by the ranges of the clean runs; the ranges of a
    # flagged run can be very wide (one disturbed repeat is enough), and whatever exceeds the axis
    # is cut at the edge with its end written out.
    core = [p["y"] for p in every]
    core += [v for p in every if not p["flagged"] for v in (p["rmin"], p["rmax"]) if v]
    wide = [v for p in every if not p["flagged"] for v in (p["lo"], p["hi"]) if v]
    x_low = min(min(p["x"] for p in every), PUBLISHED["atoms_low"]) / 1.7
    x_high = max(max(p["x"] for p in every), PUBLISHED["atoms_high"]) * 1.7
    # 纵轴的下端：加速比是比值，1x（"一样快"）是它的基线，数据离 1x 不远时就从 1x 起。数据都远在 1x
    # 之上时，从数据下方最近的半整数起（不低于 1x），这样点和它们的范围占满子图而不是挤在上半边；
    # 点的位置编码的是数值而不是长度，所以轴不必从基线起，但副标题会写明它从哪里起。某个体系变慢了
    # （< 1x）时从 0 起，1x 画成一条横线。
    # The lower end of the y-axis: a speedup is a ratio whose baseline is 1x ("same speed"), and
    # the axis starts there as long as the data lie near it. With all data far above 1x it starts
    # at the half-integer next below the data (never below 1x), so that the points and their
    # ranges fill the panel instead of crowding its upper half; a dot encodes a value by position
    # and not by length, so the axis need not start at the baseline, but the sub-title then says
    # where it starts. When some system got slower (< 1x) the axis starts at 0 and 1x is a line.
    floor = min(core + wide + [PUBLISHED["low"]])
    y_low = 0.0 if min(core) < 1.0 else max(1.0, math.floor(2.0 * (floor - 0.3)) / 2.0)
    ceiling = max(max(core), PUBLISHED["high"])
    reach = max(wide) if wide else ceiling
    y_top = (max(ceiling, reach) if reach <= 1.35 * ceiling else ceiling) * 1.16
    ticks = [v for v in (1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7) if x_low <= v <= x_high]
    _log_axis(
        ax,
        (x_low, x_high),
        ticks,
        lambda v, _p: "%gk" % (v / 1e3) if v < 1e6 else "%gM" % (v / 1e6),
    )
    ax.set_ylim(y_low, y_top)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: "%gx" % round(v, 2)))
    ax.set_xlabel("atoms (log scale)", fontsize=F_SMALL, labelpad=5)
    # "1x = 一样快"写在纵轴标题里（轴上有 1x 时）：它在哪种数据下都不会和别的标签相撞。
    # "1x = same speed" is part of the y-axis label (when 1x is on the axis): there it cannot
    # collide with another label whatever the data are.
    baseline = "  (1x = same speed)" if y_low <= 1.0 else ""
    ax.set_ylabel("speedup ON / OFF" + baseline, fontsize=F_SMALL, labelpad=6)
    if y_low < 1.0:
        ax.axhline(1.0, color=t["muted"], lw=1.0, zorder=1.5)

    # 公布的范围画成虚线框（虚线 = 来自别处的参照值，和一致性子图里的虚线同一个意思）。
    # The published range is a dashed box (dashed = a reference from elsewhere, the same meaning
    # as the dashed line of the agreement panels).
    corner = (PUBLISHED["atoms_low"], PUBLISHED["low"])
    size = (PUBLISHED["atoms_high"] - corner[0], PUBLISHED["high"] - corner[1])
    ax.add_patch(Rectangle(corner, *size, fc=t["muted"], ec="none", alpha=0.10, zorder=1))
    ax.add_patch(
        Rectangle(corner, *size, fill=False, ec=t["muted"], lw=1.2, ls=REF_DASH, zorder=1.2)
    )

    handles: list[Any] = []
    obstacles: list[tuple[float, float]] = []
    named: list[tuple[float, Json]] = []
    to_px = ax.transData.transform
    # rails：范围线（包络）上的采样点，名字的引线不许沿着它走；written：已经写好的文字的框，引线不许
    # 从它们上面穿过去。
    # rails: the samples along the range lines (the envelopes), along which the leader line of a
    # name must not run; written: the boxes of the texts written already, through which a leader
    # must not pass.
    rails: list[tuple[float, float]] = []
    written: list[Any] = []
    wires: list[tuple[float, float]] = []
    # barriers：连线上的采样点。名字要避开它，名字的引线也不许从它上面穿过去。
    # barriers: the samples along the connecting line. A name keeps clear of it, and the leader
    # line of a name must not cross it either.
    barriers: list[tuple[float, float]] = []
    inset = 4.0 * (y_top - y_low) / _axes_size_pt(ax)[1]  # 4 pt，换算成纵轴的单位 / in y units

    def clipped(low: float, high: float) -> list[float]:
        """一个范围画到哪里：超出纵轴的一端停在截断三角形的位置。
        Where a range is drawn to: an end beyond the axis stops at the cut triangle."""
        return [low if low >= y_low else y_low + inset, high if high <= y_top else y_top - inset]

    for index, (ens, points) in enumerate(series.items()):
        dash, shape, size_pt = looks.get(ens, looks["npt"])
        # 两个系综在同一个原子数上横向错开约 6 %，范围线才不会叠在一起。
        # The ensembles are set about 6 % apart sideways at one atom count, so that their range
        # bars do not lie on top of each other.
        shift = 1.06 ** (index - (len(series) - 1) / 2.0)
        joined = [p for p in points if p["line"]]
        xs, ys = [p["x"] * shift for p in joined], [p["y"] for p in joined]
        ax.plot(xs, ys, color=ink, lw=2.0, ls=dash, zorder=4)
        for k in range(len(xs) - 1):  # 线上的采样点 / samples along the line
            barriers += _segment_obstacles(ax, (xs[k], ys[k]), (xs[k + 1], ys[k + 1]))
        for point in points:
            x = point["x"] * shift
            if point["lo"] and point["hi"]:
                ends = clipped(point["lo"], point["hi"])
                ax.plot([x, x], ends, color=t["muted"], lw=1.0, solid_capstyle="butt", zorder=2.5)
                rails += _segment_obstacles(ax, (x, ends[0]), (x, ends[1]))
            if point["rmin"] and point["rmax"]:
                ends = clipped(point["rmin"], point["rmax"])
                look = dict(color=ink, alpha=0.45, lw=3.6, solid_capstyle="butt", zorder=3)
                ax.plot([x, x], ends, **look)
            # 截断处画一个小三角，并写出这个范围实际到哪里。
            # Where a range is cut a small triangle is drawn and the real end is written out.
            beyond = [v for v in (point["hi"], point["rmax"]) if v and v > y_top]
            cut = dict(ms=5, color=t["text2"], clip_on=False, zorder=6, ls="none")
            if beyond:
                # 三角形整个画在坐标系里面（顶边往下 4 pt）：它不碰上面的图例。
                # The triangle lies wholly inside the axes (4 pt below the top edge), clear of
                # the legend above.
                ax.plot([x], [y_top - inset], marker="^", **cut)
                look = dict(fontsize=F_NOTE, color=t["text2"], ha="left", va="top")
                tip = _note(ax, "to %s" % _times(max(beyond)), (x, y_top), (6, -2), **look)
                written.append(tip.get_window_extent(ax.figure.canvas.get_renderer()))
                obstacles += _box_obstacles(written[-1])
            if any(v and v < y_low for v in (point["lo"], point["rmin"])):
                ax.plot([x], [y_low + inset], marker="v", **cut)
            # 不在线上的点（参照体系）用次要的颜色、小一号：它们不会被看成线上的顶点。
            # A point off the line (a reference system) wears secondary ink and is a size
            # smaller, so that it cannot pass for a vertex of the line.
            tone, size = (ink, size_pt) if point["line"] else (t["text2"], OFF_LINE_PT)
            marker = _marker(t, tone, size, hollow=point["flagged"], shape=shape)
            ax.plot([x], [point["y"]], ls="none", zorder=5, **marker)
            obstacles.append(tuple(to_px((x, point["y"]))))
            named.append((x, point))
        key = _marker(t, ink, size_pt, shape=shape)
        label = ens.upper() + (", " + _clip(primary, 40) if primary else "")
        handles.append(Line2D([], [], color=ink, lw=2.0, ls=dash, label=label, **key))
    obstacles += rails
    if any(not p["line"] for p in every):
        look = _marker(t, t["text2"], OFF_LINE_PT)
        handles.append(Line2D([], [], ls="none", label="other systems", **look))
    if any(p["rmin"] and p["rmax"] for p in every):
        look = dict(color=ink, alpha=0.45, lw=3.6, solid_capstyle="butt")
        handles.append(Line2D([], [], label="per-repeat range", **look))
    if any(p["lo"] and p["hi"] for p in every):
        handles.append(Line2D([], [], color=t["muted"], lw=1.0, label="envelope"))
    if any(p["flagged"] for p in every):
        hollow = _marker(t, ink, 8.5, hollow=True)
        handles.append(Line2D([], [], ls="none", label="flagged", **hollow))
    _panel_legend(ax, t, handles)

    # 框的标签：框里、框外共六个候选位置，取不压数据的第一个。
    # The label of the box: six candidate positions inside and outside the box, of which the
    # first that covers no data is taken.
    right, left = PUBLISHED["atoms_high"], PUBLISHED["atoms_low"]
    top, bottom = PUBLISHED["high"], PUBLISHED["low"]
    spots = [
        ((right, top), (-5, -4), "right", "top"),
        ((right, bottom), (-5, 4), "right", "bottom"),
        ((left, top), (5, -4), "left", "top"),
        ((left, bottom), (5, 4), "left", "bottom"),
        ((right, top), (0, 4), "right", "bottom"),
        ((right, bottom), (0, -4), "right", "top"),
    ]
    look = dict(fontsize=F_NOTE, color=t["text2"], zorder=6)
    renderer = ax.figure.canvas.get_renderer()
    text = "NVIDIA's published range, other GPUs"
    boxed = _best_spot(ax, text, spots, obstacles + barriers, **look)
    written.append(boxed.get_window_extent(renderer))
    obstacles += _box_obstacles(written[-1], 16, 3)
    # 名字还要避开框的四条边和横的网格线（框的标签已经放好了，所以这些点不影响它的位置）。
    # The names also have to keep clear of the four edges of the box and of the horizontal grid
    # lines (the label of the box is placed already, so these points do not move it).
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    for k, corner in enumerate(corners):
        obstacles += _segment_obstacles(ax, corner, corners[(k + 1) % 4])
    for tick in ax.get_yticks():
        if y_low <= tick <= y_top:
            obstacles += _segment_obstacles(ax, (x_low, tick), (x_high, tick))

    # 体系名：不连线的点（参照体系）先写，而且一定写（实在没有空位时取压到东西最少的位置，用引线连回
    # 它的点）；然后是线上的点，只有找得到完全不压东西的位置才写：先试紧挨着的一圈，再试外面的几圈
    # （带引线）。名字和数值在上面的每一行里也有。
    # The names of the systems: the points without a line (the reference systems) first, and
    # always (when no position is free the one that covers least is taken, with a leader line
    # back to the point); then the points on the line, each only where a position is found that
    # covers nothing: the ring next to the point first, then the rings further out (with a
    # leader line). Name and value are in the rows of the panels above as well.
    look = dict(fontsize=F_NOTE, color=t["text2"], zorder=7, path_effects=_halo(t))
    if len(series) == 1:
        markers = [tuple(to_px((x, point["y"]))) for x, point in named]
        spread = np.array(markers, dtype=float).reshape(-1, 2)
        # 标记几乎重合的点（一个的中心落在另一个的圆里）没法分别指出来，共用一个名字，写成
        # "名字1, 名字2"；线上的点和参照体系不合在一起。
        # Points whose markers all but coincide (the centre of one inside the disc of the other)
        # cannot be pointed at one by one and share a name of the form "name1, name2"; a point
        # on the line and a reference system are never joined.
        reach = NAME_JOIN_PT * ax.figure.dpi / 72.0
        clusters: list[list[int]] = []
        for k in sorted(range(len(named)), key=lambda k: named[k][0]):
            home = None
            for cluster in clusters:
                same = named[cluster[0]][1]["line"] == named[k][1]["line"]
                gaps = [float(np.hypot(*(spread[k] - spread[j]))) for j in cluster]
                if same and min(gaps) < reach:
                    home = cluster
                    break
            if home is None:
                clusters.append([k])
            else:
                home.append(k)
        centres = np.array([spread[cluster].mean(axis=0) for cluster in clusters])
        # 线上的点里，最不挤的先写（离别的标记最远的）：它们的名字紧挨着点、不用引线；挤在一起的点
        # 后写，用引线伸到剩下的空处。同样挤时按原子数。
        # Among the points on the line the least crowded one (the one furthest from any other
        # marker) is named first: its name goes next to it and needs no leader line; the crowded
        # points come last and reach into the space that is left with a leader. Ties go by atom
        # count.
        apart = np.hypot(
            centres[:, None, 0] - centres[None, :, 0], centres[:, None, 1] - centres[None, :, 1]
        )
        np.fill_diagonal(apart, np.inf)
        alone = [float(row.min()) if len(row) > 1 else 0.0 for row in apart]

        def turn(c: int) -> tuple[bool, float, float]:
            """写名字的顺序。 / The order in which the names are written."""
            first = named[clusters[c][0]]
            return (first[1]["line"], -round(alone[c]), first[0])

        for c in sorted(range(len(clusters)), key=turn):
            members = clusters[c]
            text = ", ".join(_clip(_ascii(named[k][1]["name"]), 18) for k in members)
            spot = tuple(ax.transData.inverted().transform(centres[c]))
            placed = _name_point(
                ax,
                t,
                text,
                spot,
                obstacles + barriers,
                barriers,
                markers,
                members,
                not named[members[0]][1]["line"],
                ranges=rails,
                boxes=written,
                wires=wires,
                **look,
            )
            if placed is not None:
                written.append(placed[0].get_window_extent(renderer))
                obstacles += placed[1]
    start = " (axis from %gx)" % y_low if y_low > 1.0 else ""
    return "ratio of the pooled block medians%s; dashed box = neutral context, not a target" % start


def _agreement_columns(
    systems: Sequence[Json], key: str
) -> tuple[list[float | None], list[float | None]]:
    """每个体系的一个 accuracy 量（Prolate 一列、PME 一列）；缺失或画不到对数轴上的是 None。
    One accuracy quantity per system (a Prolate and a PME column); None where it is missing or
    cannot be placed on a log axis.

    能量差有正负，取绝对值；RMSE 不可能是负数，负数当作缺失而不是取绝对值。
    The energy difference is signed, so its magnitude is taken; an RMSE cannot be negative, and a
    negative one counts as missing instead of being flipped."""

    def column(method: str) -> list[float | None]:
        """一种分裂方式下每个体系的值。 / The value of every system for one splitting."""
        values = [_num(_dig(s["accuracy"], method, key)) for s in systems]
        if key == "rel_energy_diff":
            values = [abs(v) if v is not None else None for v in values]
        return [_pos(v) for v in values]

    return column("prolate"), column("pme")


def _decade_axis(ax: Axes, values: Sequence[float], xlabel: str) -> None:
    """把横轴设成覆盖 values 的整十倍对数轴（两边各留出一倍的空），并写上轴标题。
    Make the x-axis a log axis of whole decades that covers values (a factor of two of room at
    both ends) and write its label."""
    low = math.floor(math.log10(min(values) / 2.0))
    high = math.ceil(math.log10(max(values) * 2.0))
    decades = list(range(low, high + 1))[:: 2 if high - low > 6 else 1]
    _log_axis(
        ax,
        (10.0**low, 10.0**high),
        [10.0**d for d in decades],
        lambda v, _p: "$10^{%d}$" % round(math.log10(v)),
    )
    ax.set_xlabel(xlabel, fontsize=F_SMALL, labelpad=5)


def _draw_agreement(
    ax: Axes,
    t: Theme,
    systems: Sequence[Json],
    key: str,
    labels: Sequence[tuple[str, str]] | None,
    with_legend: bool,
    layout: Json | None = None,
) -> str:
    """单点一致性：每个体系一行，对数横轴上是 ON 相对 OFF 的差（圆 = Prolate，菱形 = PME 分裂）。
    Single-point agreement: one row per system; the difference of ON against OFF on a log axis
    (circle = Prolate, diamond = PME splitting). layout: the positions of the rows (_row_layout).

    两个标记用同一种绿色：它们都是 ON，只是库仑求和的分裂方式不同，所以靠形状区分
    （空心在这些图里只表示"被标记"）。
    Both markers are the same green: both are ON and differ only in how the Coulomb sum is split,
    hence two shapes (hollow means flagged, and nothing else, in these figures)."""
    reference = TEST_SUITE_TYPICAL[key]
    prolate, pme = _agreement_columns(systems, key)
    found = [v for v in prolate + pme if v]
    if not found:
        what = "energy difference" if key == "rel_energy_diff" else "force RMSE"
        _blank(ax, t, "Not recorded in this result: the single-point %s of ON against OFF." % what)
        return ""
    layout = layout or _row_layout([""] * len(systems))
    _style(ax, t, grid="x", spine="bottom")
    _decade_axis(ax, found + [reference], "relative difference, ON against OFF (log scale)")
    _rows_axis(ax, t, layout, labels)
    ax.axvline(reference, color=t["muted"], lw=1.3, ls=REF_DASH, zorder=2)
    circle, diamond = _marker(t, t["on"]), _marker(t, t["on"], 9.0, shape="D")
    for i, y in enumerate(layout["ys"]):
        if prolate[i]:
            ax.plot([prolate[i]], [y], ls="none", zorder=4, **circle)
        if pme[i]:
            ax.plot([pme[i]], [y], ls="none", zorder=5, **diamond)
        if not prolate[i] and not pme[i]:
            place = dict(xycoords=("axes fraction", "data"), va="center")
            _placeholder(ax, t, "not recorded", (0.0, y), (8, 0), **place)
    if with_legend:
        handles = [
            Line2D([], [], ls="none", label="Prolate (default)", **circle),
            Line2D([], [], ls="none", label="PME splitting", **diamond),
            Line2D([], [], color=t["muted"], lw=1.3, ls=REF_DASH, label="typical, plugin tests"),
        ]
        _panel_legend(ax, t, handles)
    # 虚线不是限值：在子图里就说清楚（不只在图下的说明里），否则越过它的点会被读成超标。按子图的
    # 宽度取放得下的最长的写法。
    # The dashed line is no limit, and the panel itself says so (not only the notes below the
    # figure): otherwise a point beyond it would read as a breach. The longest wording that fits
    # the width of the panel is used.
    what = "relative |ΔE|" if key == "rel_energy_diff" else "relative RMSE"
    value = _sci(reference)
    wordings = [
        "%s at one geometry; dashed = typical value in the plugin's tests (not a limit), %s"
        % (what, value),
        "dashed = typical value in the plugin's tests (not a limit), %s" % value,
        "dashed = typical in the plugin's tests (not a limit), %s" % value,
        "dashed = typical, not a limit: %s" % value,
    ]
    room = ax.get_position().width * ax.figure.get_figwidth() + 0.15
    return _first_fit(ax.figure, wordings, F_SMALL, room)


REFERENCE_KEYS = (
    ("off", "off_rel_force_rmse", "OFF"),
    ("prolate", "on_prolate_rel_force_rmse", "ON Prolate"),
    ("pme", "on_pme_rel_force_rmse", "ON PME"),
)


def _has_reference(systems: Sequence[Json]) -> bool:
    """有没有任何一个体系带"相对收敛参考"的力误差（accuracy.reference）。
    Whether any system carries a force error against the converged reference
    (accuracy.reference)."""
    blocks = [_dig(s["accuracy"], "reference") for s in systems]
    return any(_pos(_dig(block, key)) for block in blocks for _, key, _ in REFERENCE_KEYS)


def _draw_reference(
    ax: Axes,
    t: Theme,
    systems: Sequence[Json],
    labels: Sequence[tuple[str, str]] | None,
    tolerance: float | None,
    layout: Json | None = None,
) -> str:
    """相对"收敛参考"的力误差：每个体系一行，OFF、ON-Prolate、ON-PME 三个点，对数横轴。
    The force error against a converged reference: one row per system with three points (OFF,
    ON-Prolate, ON-PME) on a log axis. layout: the positions of the rows (_row_layout).

    参考 = 原版 PME、Ewald 容差 1e-6、双精度（JSON 的 accuracy.reference.description）。前两个一致性
    子图只说 ON 和 OFF 相差多少；这个子图说各自离"正确答案"多远，读者才能把每条路径的速度和它的
    力误差放在一起看。右侧粗体 = ON(Prolate) 的误差 / OFF 的误差。
    The reference is stock PME with an Ewald tolerance of 1e-6 in double precision (the
    description in accuracy.reference of the JSON). The two agreement panels say how far ON is
    from OFF; this one says how far each is from the converged answer, which is what lets a
    reader set the speed of each arm beside its force error. Bold on the right: the error of ON
    (Prolate) over the error of OFF."""
    columns = {
        name: [_pos(_dig(s["accuracy"], "reference", key)) for s in systems]
        for name, key, _ in REFERENCE_KEYS
    }
    found = [v for values in columns.values() for v in values if v]
    if not found:
        _blank(ax, t, "Not recorded in this result: the force error against a converged reference.")
        return ""
    layout = layout or _row_layout([""] * len(systems))
    _style(ax, t, grid="x", spine="bottom")
    marks = found + ([tolerance] if tolerance else [])
    # 横轴只取数据所在的那一段（不是整十倍）：要比较的是同一行里的三个误差，整十倍的轴会把宽度留给
    # 没有数据的区间。下端取最小值下方的整刻度，右边按文字的实际宽度给每行的比值留出位置。
    # The x-axis covers the stretch the data lie in and not whole decades: what is compared is the
    # three errors of one row, and an axis of whole decades would spend its width on stretches
    # without data. Its lower end is the tidy tick under the smallest value, and room is kept on
    # the right for the measured width of the ratio written in every row.
    fig = ax.figure
    tail = " of OFF"
    width_pt = _axes_size_pt(ax)[0]
    label_pt = 72.0 * (_text_width(fig, "0.00x", 10.5, "bold") + _text_width(fig, tail, F_NOTE))
    share = min(0.5, (label_pt + 24.0) / width_pt)
    floor = _tick_below(min(marks), fine=True)
    log_low = math.log10(floor / LOW_PAD)
    log_high = log_low + (math.log10(max(marks) * 1.08) - log_low) / (1.0 - share)

    def short(value: float, _position: Any = None) -> str:
        """刻度标签：5e−4 这样的短写法。 / A tick label in the short form 5e−4."""
        exponent = math.floor(math.log10(value) + 1e-9)
        return ("%ge%d" % (round(value / 10.0**exponent, 2), exponent)).replace("-", "−")

    ticks = _log_ticks(floor, max(marks) * 1.3)
    _log_axis(ax, (10.0**log_low, 10.0**log_high), sorted({*ticks, floor}), short)
    ax.set_xlabel(
        "relative force RMSE (log scale); bold = ON Prolate ÷ OFF",
        fontsize=F_SMALL,
        labelpad=5,
    )
    _rows_axis(ax, t, layout, labels)
    if tolerance:
        ax.axvline(tolerance, color=t["muted"], lw=1.3, ls=REF_DASH, zorder=2)
    looks = {
        "off": _marker(t, t["off"]),
        "prolate": _marker(t, t["on"]),
        "pme": _marker(t, t["on"], 9.0, shape="D"),
    }
    for i, y in enumerate(layout["ys"]):
        row = {name: columns[name][i] for name in columns}
        # 每一行里 OFF 在上、ON 的两个点在下：OFF 的点和 ON 的点画在同一条线上的话，数值相近时
        # 会互相盖住；ON 的两个点形状不同（圆和菱形），共用一条线。
        # Within a row OFF sits above and the two ON points below: on one line a point of OFF and
        # a point of ON of nearly the same value would cover each other; the two ON points differ
        # in shape (circle and diamond) and share a line.
        lift = 0.25 * _row_unit(ax, layout)
        for z, (name, sign) in enumerate((("off", -1.0), ("prolate", 1.0), ("pme", 1.0))):
            if row[name]:
                ax.plot([row[name]], [y + sign * lift], ls="none", zorder=4 + z, **looks[name])
        if not any(row.values()):
            place = dict(xycoords=("axes fraction", "data"), va="center")
            _placeholder(ax, t, "not recorded", (0.0, y), (8, 0), **place)
        elif row["off"] and row["prolate"]:
            # 粗体的比值后面跟着 "of OFF"：这里比的是误差，小于 1 表示 ON 离参考更近，大于 1 表示
            # 更远，它不是别处那种"越大越好"的加速比。
            # The bold ratio is followed by "of OFF": what is compared here is an error, and a
            # value below 1 means that ON is closer to the reference and a value above 1 that it
            # is further from it; it is not one of the speedups of the other panels, where more
            # is better.
            look = dict(ha="left", va="center", bbox=_knockout(t))
            ratio = _times(row["prolate"] / row["off"])
            spot = (max(v for v in row.values() if v), y)
            bold = dict(fontsize=10.5, fontweight="bold", color=t["text"])
            _note(ax, ratio, spot, (11, 0), **bold, **look)
            shift = 11.0 + 72.0 * _text_width(fig, ratio, 10.5, "bold")
            _note(ax, tail, spot, (shift, 0), fontsize=F_NOTE, color=t["text2"], **look)
    handles = [
        Line2D([], [], ls="none", label=label, **looks[name]) for name, _, label in REFERENCE_KEYS
    ]
    if tolerance:
        key = dict(color=t["muted"], lw=1.3, ls=REF_DASH)
        handles.append(Line2D([], [], label="tol. %s" % _sci(tolerance), **key))
    _panel_legend(ax, t, handles)
    described = [_dig(s["accuracy"], "reference", "description") for s in systems]
    what = next((str(d) for d in described if d), "a converged calculation")
    return "against %s" % what


def _md_table(
    systems: Sequence[Json], ensembles: Sequence[str], simulated: bool, incomplete: bool
) -> list[list[Any]]:
    """demo2 图的表格视图（写成同名 .csv）：每个体系、每个系综一行。
    The table view of the demo2 figure (written as the .csv of the same name): one row per system
    and ensemble."""
    header = (
        "system group atoms ensemble off_ns_per_day off_ns_per_day_low off_ns_per_day_high "
        "off_bounds_kind off_timed_blocks on_ns_per_day on_ns_per_day_low on_ns_per_day_high "
        "on_bounds_kind on_timed_blocks speedup_on_over_off speedup_envelope_low "
        "speedup_envelope_high speedup_per_repeat_min speedup_per_repeat_max clean flags_off "
        "flags_on flags_run notes flags_derived_by_figure off_ns_per_day_per_gpu_board_watt "
        "on_ns_per_day_per_gpu_board_watt off_power_w_p50 on_power_w_p50 off_clock_mhz_p50 "
        "on_clock_mhz_p50 clock_ratio_on_over_off off_context_seconds on_context_seconds "
        "off_first_use_seconds on_first_use_seconds on_plugin_convolution finite_energies "
        "on_missing_because prolate_rel_energy_diff prolate_rel_force_rmse pme_rel_energy_diff "
        "pme_rel_force_rmse reference_off_rel_force_rmse reference_on_prolate_rel_force_rmse "
        "reference_on_pme_rel_force_rmse reference_off_rel_energy_diff "
        "reference_on_prolate_rel_energy_diff reference_on_pme_rel_energy_diff simulated "
        "run_incomplete"
    )
    table: list[list[Any]] = [header.split()]
    for system in systems:
        for ens in ensembles:
            run = _dict(system["runs"].get(ens))
            if not run:
                continue
            raw, points = run["raw"], [run[key] or {} for key in ARMS]
            arms = [_dict(raw.get(key)) for key in ARMS]
            row: list[Any] = [system["name"], system["group"] or None]
            row += [system["n_atoms"] or None, ens]
            for point in points:
                row += [point.get(k) for k in ("mid", "lo", "hi")]
                row += [point.get("kind") or None, point.get("n") or None]
            row += [run[k] for k in ("speedup", "low", "high", "rep_min", "rep_max")]
            row += [run["clean"]] + [" ".join(run["flags"][k]) for k in ("off", "on", "run")]
            row += [" ".join(run["notes"]) or None, run["derived"]]
            for name in ("ns_per_day_per_gpu_board_watt", "ns_per_day_per_watt"):
                values = [_num(arm.get(name)) for arm in arms]
                if any(v is not None for v in values) or name == "ns_per_day_per_watt":
                    row += values
                    break
            row += [_arm_gpu(arm, "power_w_p50") for arm in arms]
            row += [_arm_gpu(arm, "clock_mhz_p50") for arm in arms]
            row += [_num(raw.get("clock_ratio_on_over_off"))]
            for name in ("context_seconds", "first_use_seconds"):
                legacy = "setup_seconds" if name == "context_seconds" else ""
                row += [
                    _num(arm.get(name))
                    if _num(arm.get(name)) is not None
                    else _num(arm.get(legacy))
                    for arm in arms
                ]
            row += [_convolution_word(arms[1].get("plugin_convolution")) or None]
            row += [not run["void"], run["why_no_on"] or None]
            row += [
                _num(_dig(system["accuracy"], m, k))
                for m in ("prolate", "pme")
                for k in TEST_SUITE_TYPICAL
            ]
            for quantity in ("rel_force_rmse", "rel_energy_diff"):
                row += [
                    _num(_dig(system["accuracy"], "reference", "%s_%s" % (engine, quantity)))
                    for engine in ("off", "on_prolate", "on_pme")
                ]
            table.append(row + [simulated, incomplete])
    return table


def plot_md(data: Json | str, out_png: str, theme: str = "light") -> str:
    """画 demo2 的图（契约 B 的 JSON）并返回 PNG 的路径；同时写出同名的 .svg 和 .csv。
    Draw the demo2 figure (the JSON of contract B) and return the path of the PNG; an .svg and a
    .csv of the same name are written next to it.

    体系按组排（systems[i].group：先是 JACS / FEP+ benchmark set，然后是参照体系），组内按原子数排；
    每组上面一条组名。第一排：文件里有的每个系综一个速度子图（缺省只有 NPT）和每瓦速度；第二排：每个
    Context 的启动时间、加速比随体系大小的变化；第三排：单点能量、力的一致性，以及三种算法相对收敛
    参考的力误差（没有就不画这一个）。缺什么就在对应的子图里说明什么（只有 OFF、没有功耗、没有
    accuracy、只有一个体系……），不抛异常。
    The systems are ordered by group (systems[i].group: the JACS / FEP+ benchmark set first, the
    reference systems after it) and by atom count inside a group, with the name of the group
    above its rows. Row 1: one throughput panel for every ensemble the file holds (NPT only by
    default) and the throughput per watt; row 2: the start-up time per Context and the speedup
    against system size; row 3: single-point agreement of energy and forces, and the force error
    of the three engines against a converged reference (left out when the result has none).
    Whatever is missing (OFF only, no power, no accuracy block, a single system, ...) is stated
    in the panel concerned; nothing raises."""
    t = _theme(theme)
    source = _as_data(data)
    with plt.rc_context(RC):
        env = _dict(source.get("environment"))
        st = _dict(source.get("settings"))
        simulated = bool(env.get("simulated"))
        systems, remarks = _md_systems(source)
        ensembles = [e for e in ("nvt", "npt") if any(e in s["runs"] for s in systems)]
        ensembles += sorted({e for s in systems for e in s["runs"]} - {"nvt", "npt"})

        def has_power(ens: str) -> bool:
            """这个系综下有没有任何一条路径带每瓦速度。
            Whether any arm under this ensemble carries a throughput per watt."""
            rows = _efficiency_rows(systems, ens)
            return any(row[key] for row in rows for key in ARMS)

        # 每瓦速度和启动时间用 NPT 的数据（NVIDIA 公布的数字也是 NPT）；没有 NPT 时用第一个有数据的
        # 系综。
        # The efficiency and the start-up panel use NPT (NVIDIA's published numbers are NPT as
        # well), or the first ensemble with data when there is no NPT.
        order = [e for e in ["npt", *ensembles] if e in ensembles]
        power_ens = next((e for e in order if has_power(e)), None)
        start_ens = next(
            (e for e in order if any(r[k] for r in _startup_rows(systems, e)[0] for k in ARMS)),
            None,
        )
        kinds = [("throughput", e) for e in ensembles] + (
            [("efficiency", power_ens)] if power_ens else []
        )
        reference = _has_reference(systems)
        notes = _md_notes(source, systems, remarks, reference)
        if systems and not power_ens:
            notes.append(
                "No throughput per watt in this result (no usable GPU power reading was "
                "recorded): the efficiency panel is omitted."
            )

        cv = _Canvas(t, 15.0)
        left, right, gap = 1.95, 0.45, 0.50
        layout = _row_layout([s["group"] for s in systems])
        span = max(1.0, layout["span"])
        # 第一排各子图的宽度：速度子图比每瓦速度的宽（它每行下面还要写标记和说明）。
        # The widths of the panels of row 1: a throughput panel is wider than the efficiency panel
        # (it also carries the flags and notes below every row).
        weights = [
            (2.0 if len(ensembles) == 1 else 1.25) if kind == "throughput" else 1.0
            for kind, _ in kinds
        ]
        usable = cv.width - left - right - (len(kinds) - 1) * gap
        widths = [usable * weight / sum(weights) for weight in weights] if kinds else []
        through_rows = {e: _throughput_rows(systems, e) for e in ensembles}
        # 行高由每行下面要写几行标记和说明决定（0、1 或 2 行）。
        # The row pitch follows the number of lines of flags and notes below a row (0, 1 or 2).
        lines = [
            len(_remark_lines(cv.fig, row, width - 0.15))
            for width, (kind, e) in zip(widths, kinds, strict=False)
            if kind == "throughput"
            for row in through_rows[e]
        ]
        pitch = (0.52, 0.60, 0.74)[min(2, max(lines, default=0))]
        row_a = max(1.9, pitch * span + 0.2)
        row_b = max(2.6, 0.42 * span + 0.2)
        row_c = max(1.9, 0.36 * span + 0.2)
        body_h = HEAD_COMPACT + row_a + 2.0 * (XBAND + 0.10 + HEAD) + row_b + row_c + XBAND + 0.10
        headline, subtitle = _md_headline(source, systems, simulated), _md_subtitle(source, systems)
        drawn = [
            key for key in ARMS if any(run[key] for s in systems for run in s["runs"].values())
        ]
        # 一致性子图里的标记也是 ON 的绿色：只要有 accuracy 数据，图例里就要有 ON。
        # The markers of the agreement panels are ON green as well: with any accuracy data the
        # legend has to carry ON.
        if "on" not in drawn and any(
            _num(_dig(s["accuracy"], m, k))
            for s in systems
            for m in ("prolate", "pme")
            for k in TEST_SUITE_TYPICAL
        ):
            drawn.append("on")
        if reference and "off" not in drawn:
            drawn.insert(0, "off")
        top = _frame(
            cv, headline, subtitle, notes, env, body_h, drawn, str(st.get("reproduce") or "")
        )
        labels = [
            (s["name"], "%s atoms" % _count(s["n_atoms"]) if s["n_atoms"] else "") for s in systems
        ]
        letters = iter("abcdefghijklmnopqrstuvwxyz")

        def lettered(title: str) -> str:
            """给子图标题加上字母：a、b、c ……（按画的顺序）。
            The panel title with its letter in front: a, b, c, ... (in drawing order)."""
            return "%s   %s" % (next(letters), title)

        if not systems:
            ax = cv.axes(left, top + HEAD, cv.width - left - right, body_h - HEAD - XBAND)
            _panel(
                ax,
                t,
                "Nothing to draw",
                lambda a, th: _blank(
                    a,
                    th,
                    "This result holds no system with a timing. Run demo2 first, or see the "
                    "notes below.",
                ),
            )
        else:
            # ---- 第一排：速度和每瓦速度 / row 1: throughput and throughput per watt ----
            y_top = top + HEAD_COMPACT
            starts = [left + sum(widths[:i]) + i * gap for i in range(len(kinds))]
            axes_top = [
                cv.axes(x, y_top, width, row_a) for x, width in zip(starts, widths, strict=False)
            ]
            through = [
                (ax, through_rows[e])
                for ax, (kind, e) in zip(axes_top, kinds, strict=False)
                if kind == "throughput"
            ]
            limits = _dumbbell_limits(cv, through)
            points = [row[key] for _, rows in through for row in rows for key in ARMS if row[key]]
            bounds = _bounds_text(points)
            marks_key = "dot = median (hollow = flagged)" + (
                "; bar = %s" % bounds if bounds else ""
            )
            marks_key += "; small dots = the timed blocks"
            for i, (ax, (kind, ens)) in enumerate(zip(axes_top, kinds, strict=False)):
                names = labels if i == 0 else None
                if kind == "throughput":
                    rows, xlabel = through_rows[ens], "ns/day (log scale), higher is faster"
                    title = lettered("Throughput, %s (ns/day)" % ens.upper())
                    args = (rows, limits, xlabel, names, marks_key, layout)
                else:
                    rows = _efficiency_rows(systems, ens)
                    xlabel = "ns/day per watt of GPU board power (log scale)"
                    title = lettered("Energy efficiency, %s (ns/day per watt)" % ens.upper())
                    ratio = "bold = ON / OFF"
                    if source.get("incomplete"):
                        ratio = "ON / OFF (not in bold: unfinished run)"
                    sub = "%s; below: board power and GPU clock, p50" % ratio
                    args = (rows, _dumbbell_limits(cv, [(ax, rows)]), xlabel, names, sub, layout)
                if source.get("incomplete"):
                    # 没跑完的文件里，任何比值都不用粗体：它们可能只来自一部分重复。
                    # In an unfinished file no ratio is set in bold: it may rest on a part of
                    # the repeats only.
                    for row in rows:
                        row["quiet"] = True
                _panel(ax, t, title, _draw_dumbbell, *args, compact=True)

            # ---- 第二排：启动时间、加速比随体系大小 / row 2: start-up and scaling ----
            y_mid = y_top + row_a + XBAND + 0.10 + HEAD
            third = (cv.width - left - right - 2 * gap) / 3.0
            ax_start = cv.axes(left, y_mid, third, row_b)
            if start_ens:
                rows, timed = _startup_rows(systems, start_ens)
                what = "Context creation + first use" if timed else "Context creation only"
                sub = "%s; bold = ON − OFF" % what
                args = (rows, _dumbbell_limits(cv, [(ax_start, rows)]))
                args += ("seconds, median of the repeats (log scale)", labels, sub, layout)
                title = lettered("Start-up per Context, %s (seconds)" % start_ens.upper())
                _panel(ax_start, t, title, _draw_dumbbell, *args)
            else:
                _panel(
                    ax_start,
                    t,
                    lettered("Start-up per Context (seconds)"),
                    lambda a, th: _blank(
                        a, th, "Not recorded in this result: Context creation and first-use time."
                    ),
                )
            # 这个子图有自己的纵轴刻度和轴标题，所以左边多留 0.75 英寸。
            # This panel has y tick labels and an axis label of its own, hence 0.75 inch more on
            # its left.
            x_scale = left + third + gap + 0.75
            ax_scale = cv.axes(x_scale, y_mid, cv.width - right - x_scale, row_b)
            title = lettered("Speedup against system size (ON / OFF)")
            _panel(ax_scale, t, title, _draw_scaling, systems, ensembles)

            # ---- 第三排：准确度 / row 3: accuracy ----
            y_low = y_mid + row_b + XBAND + 0.10 + HEAD
            agreement = [
                ("ON against OFF: potential energy", "rel_energy_diff"),
                ("ON against OFF: forces (relative RMSE)", "rel_force_rmse"),
            ]
            # 有数据的那个排在左边：体系名和图例写在左边的子图上，它不能是一个空子图。
            # The one with data goes on the left: the system names and the legend are written on
            # the left panel, which therefore must not be an empty one.
            agreement.sort(key=lambda item: not any(sum(_agreement_columns(systems, item[1]), [])))
            n_low = 3 if reference else 2
            width = (cv.width - left - right - (n_low - 1) * gap) / n_low
            for i, (title, key) in enumerate(agreement):
                ax = cv.axes(left + i * (width + gap), y_low, width, row_c)
                args = (systems, key, labels if i == 0 else None, i == 0, layout)
                _panel(ax, t, lettered(title), _draw_agreement, *args)
            if reference:
                ax = cv.axes(left + 2 * (width + gap), y_low, width, row_c)
                title = lettered("Forces against a converged reference")
                tolerance = _pos(st.get("ewald_tolerance"))
                _panel(ax, t, title, _draw_reference, systems, None, tolerance, layout)

        png_path = _save(cv, out_png)
    table = _md_table(systems, ensembles, simulated, bool(source.get("incomplete")))
    _write_csv(_csv_path(png_path, theme), table)
    return png_path


# ==============================================================================================
# 5. demo3：FEP 的 ON / OFF 对比 / demo3: FEP, ON against OFF
# ==============================================================================================


BREAK_EVEN_REASONS = ("crossover", "on_always_ahead", "on_never_ahead", "reverse_crossover")


def _fep_arms(data: Json) -> Json:
    """两条路径各自的结果。engines 里没有的路径，用运行中途写下的进度代替并标上 partial：
    engines_partial（采样期间两条路径的进度）或 on_partial（ON 中途失败时已经采完的窗口）。
    The results of both arms. An arm that is not in engines is taken from the progress written in
    the middle of a run and marked partial: engines_partial (the progress of both arms during
    sampling) or on_partial (the windows ON had finished when it failed)."""
    given = _dict(data.get("engines"))
    engines = {k: given[k] for k in ARMS if isinstance(given.get(k), dict)}
    progress = _dict(data.get("engines_partial"))
    for key in ARMS:
        if key in engines:
            continue
        source = progress.get(key)
        if not isinstance(source, dict) and key == "on":
            source = data.get("on_partial")
        if isinstance(source, dict) and _list(source.get("windows")):
            engines[key] = dict(source, partial=True)
    return engines


def _windows(engine: Any) -> list[Json]:
    """一条路径的窗口记录（只留 dict）。 / The window records of one arm (dicts only)."""
    return [w for w in _list(_dig(engine, "windows")) if isinstance(w, dict)]


def _window_ok(window: Json) -> bool:
    """这个窗口能不能进计时对比：没有被记为受干扰，约化势也都是有限数。
    Whether a window may enter the timing comparison: not recorded as disturbed, and all its
    reduced potentials finite."""
    return window.get("disturbed") is not True and window.get("finite") is not False


def _context_use(data: Json, engines: Json) -> str:
    """这次运行怎么用 Context，用数据里记下的话说出来；没有记录时返回 ""。
    How this run used its Contexts, in words, from what the data record; "" when nothing is
    recorded.

    依次看：engines[arm]["contexts"]、comparison.time_to_solution.contexts、settings.contexts
    （"shared" / "per-window"），最后是 comparison.setup_conditions 的 contexts_per_arm（和窗口数
    相比）。盈亏平衡、启动时间这些结论都依赖它，所以图里从不默认它是哪一种。
    Read in this order: engines[arm]["contexts"], comparison.time_to_solution.contexts and
    settings.contexts ("shared" / "per-window"), and last contexts_per_arm of
    comparison.setup_conditions (against the number of windows). The break-even and the set-up
    figures depend on it, which is why a figure never assumes which of the two it was."""
    stated = [_dig(engines, key, "contexts") for key in ("on", "off")]
    stated += [_dig(data, "comparison", "time_to_solution", "contexts")]
    stated += [_dig(data, "settings", "contexts"), data.get("contexts")]
    mode = next((str(v).lower() for v in stated if isinstance(v, str) and v), "")
    per_arm = _num(_dig(data, "comparison", "setup_conditions", "contexts_per_arm"))
    windows = max((len(_windows(engines.get(key))) for key in ARMS), default=0)
    windows = int(_num(data.get("n_windows")) or windows)
    if mode == "shared" or (not mode and per_arm == 1 and windows > 1):
        return "one shared Context per arm"
    if mode == "per-window" or (per_arm and windows and per_arm >= windows):
        return "one Context per window"
    return "%d Contexts per arm" % per_arm if per_arm else ""


def _one_off(engine: Any) -> float | None:
    """一条路径"只付一次"、不在各窗口 setup_s 里的开销（秒）；没有这样的开销时返回 None。
    The cost an arm pays once and that is not inside the setup_s of its windows (seconds); None
    when there is no such cost.

    一个 Context 服务全部窗口时（engines[arm]["contexts"] == "shared"），建 Context、首次使用这些开销
    不在每个窗口里，而在 engines[arm]["one_off_s"] 里。每个窗口一个 Context 时这一项也存在，但那是
    各窗口的平均值，已经含在窗口自己的 setup_s 里，所以这里返回 None。one_off_s 可以是一个数，也可以
    是各段的 dict（这时取 "total_s"，没有就把以 _s 结尾的数加起来）。
    When one Context serves every window (engines[arm]["contexts"] == "shared"), Context creation
    and first use are not paid by each window but are recorded in engines[arm]["one_off_s"]. With
    one Context per window the entry exists as well, but there it is the mean over the windows
    and already inside their own setup_s, hence None. one_off_s may be a number or a dict of
    parts (then "total_s" is taken, or else the numbers whose keys end in _s are summed)."""
    if str(_dig(engine, "contexts") or "shared").lower() != "shared":
        return None
    value = _dig(engine, "one_off_s")
    if isinstance(value, dict):
        total = _num(value.get("total_s"))
        if total is None:
            parts = [_num(v) for k, v in value.items() if str(k).endswith("_s")]
            known = [p for p in parts if p is not None]
            total = sum(known) if known else None
        return _pos(total)
    return _pos(value)


def _tts_model(given: Json) -> Json | None:
    """comparison.time_to_solution 整理成画图用的线性模型；没有这一块、它作废或记录不全时返回 None。
    comparison.time_to_solution as the linear model the panels draw; None when the block is
    absent, void or incomplete.

    demo3 的模型（L 是窗口长度 ps，n 是用到的窗口数）：
        wall(L) = one_off x (shared 时 1，否则 n) + n x (overhead + L x rate)
    所以摊到每个窗口上是一条直线：截距 = one_off x share + overhead（share 在 shared 时是 1/n，否则
    是 1），斜率 = rate。返回 mode（"shared" / "per-window"）, n, share, length, one_off, overhead,
    rate（各有 off / on）, parts（一次性开销的三段）, measured（实测的总时间和它们的比）, 以及
    break_even / reason / reverse（各有 own = 这次运行的用法，other = 另一种用法）。
    The model of demo3 (L is the window length in ps, n the number of windows used):
        wall(L) = one_off x (1 with shared, otherwise n) + n x (overhead + L x rate)
    Per window that is a straight line: intercept = one_off x share + overhead (share is 1/n with
    shared and 1 otherwise), slope = rate. Returns mode ("shared" / "per-window"), n, share,
    length, one_off, overhead and rate (each for off / on), parts (the three parts of the one-off
    cost), measured (the measured totals and their ratio), and break_even / reason / reverse
    (each with own = the mode of this run and other = the other mode)."""
    tts = _dict(given.get("time_to_solution"))
    mode = str(tts.get("contexts") or "").lower()
    n = _pos(tts.get("n_windows"))
    if tts.get("void_reason") or mode not in ("shared", "per-window") or not n:
        return None
    model: Json = {"mode": mode, "n": int(n), "share": 1.0 / n if mode == "shared" else 1.0}
    model["length"] = _pos(tts.get("production_ps_actual"))
    keys = (("one_off", "one_off_s_"), ("overhead", "per_window_overhead_s_"))
    for name, key in (*keys, ("rate", "sampling_s_per_ps_")):
        model[name] = {arm: _num(tts.get(key + arm)) for arm in ARMS}
        if None in model[name].values() or min(model[name].values()) < 0.0:
            return None
    if min(model["rate"].values()) <= 0.0:
        return None
    names = ("context_s", "first_use_s", "first_sweep_s")
    model["parts"] = {
        arm: {name: _num(_dig(tts, "one_off_parts_" + arm, name)) for name in names} for arm in ARMS
    }
    model["measured"] = {k: _pos(_dig(tts, "measured", k)) for k in ("off_s", "on_s", "speedup")}
    own, other = ("shared", "per_window") if mode == "shared" else ("per_window", "shared")
    for name, key in (("break_even", "break_even_ps_per_window"), ("reverse", "reverse_crossover_ps_per_window")):  # fmt: skip
        model[name] = {"own": _pos(_dig(tts, key, own)), "other": _pos(_dig(tts, key, other))}
    reasons = {"own": _dig(tts, "break_even_reason", own), "other": _dig(tts, "break_even_reason", other)}  # fmt: skip
    model["reason"] = {k: v if v in BREAK_EVEN_REASONS else "" for k, v in reasons.items()}
    model["includes"] = str(tts.get("includes") or "")
    model["excludes"] = str(tts.get("excludes") or "")
    return model


def _line_crossing(a: Json, b: Json) -> tuple[float | None, str]:
    """两条直线 T(L) = a + b x L（a、b 各有 off / on）在哪里相交、属于哪种情况：(长度或 None, 原因)。
    Where the two lines T(L) = a + b x L (a and b each for off / on) cross and which case that is:
    (length or None, reason).

    四种情况和 demo3 的 break_even 一样："crossover"（ON 每 ps 更便宜、启动更贵：窗口比交点长时
    ON 才划算）、"on_always_ahead"、"on_never_ahead"、"reverse_crossover"（ON 只在窗口比交点短时
    领先）。四个数缺任何一个时返回 (None, "")。
    The four cases are those of break_even in demo3: "crossover" (ON is cheaper per ps and dearer
    to start: it pays off for windows longer than the crossing), "on_always_ahead",
    "on_never_ahead" and "reverse_crossover" (ON is ahead only for windows shorter than the
    crossing). (None, "") when any of the four numbers is missing."""
    if None in (a.get("off"), a.get("on"), b.get("off"), b.get("on")):
        return None, ""
    if b["off"] > b["on"] and a["on"] > a["off"]:
        return (a["on"] - a["off"]) / (b["off"] - b["on"]), "crossover"
    if a["on"] <= a["off"] and b["on"] <= b["off"]:
        return None, "on_always_ahead"
    if a["on"] >= a["off"] and b["on"] >= b["off"]:
        return None, "on_never_ahead"
    return _pos((a["on"] - a["off"]) / (b["off"] - b["on"])), "reverse_crossover"


def _fep_pairs(data: Json, engines: Json) -> Json:
    """哪些窗口对（按序号配对）进入计时对比：used, excluded {序号: 原因}, n_pairs, derived。
    Which window pairs (paired by index) enter the timing comparison: used, excluded {index:
    reason}, n_pairs, derived.

    契约 D 的 comparison 自己写明了 n_windows_used 和 windows_excluded，原样使用。旧格式的文件没有
    这两项（它的比值把受干扰的窗口也算了进去），图自己按"两条路径都干净、都是有限数"筛一遍
    （derived 为 True）。
    The comparison block of contract D states n_windows_used and windows_excluded itself, and
    they are used as they are. The older format has neither (its ratios include disturbed
    windows), and the figure selects the pairs that are clean and finite in both arms itself
    (derived is True)."""
    off, on = _windows(engines.get("off")), _windows(engines.get("on"))
    n_pairs = min(len(off), len(on))
    given = _dict(data.get("comparison"))
    excluded: dict[int, str] = {}
    derived = not (
        isinstance(given.get("windows_excluded"), list)
        or isinstance(given.get("windows_used"), list)
        or _num(given.get("n_windows_used")) is not None
    )
    if derived:
        for i in range(n_pairs):
            reasons = []
            for label, window in (("off", off[i]), ("on", on[i])):
                if window.get("disturbed") is True:
                    reasons.append(label + ": disturbed")
                if window.get("finite") is False:
                    reasons.append(label + ": non-finite")
            if reasons:
                excluded[i] = "; ".join(reasons)
    else:
        for item in _list(given.get("windows_excluded")):
            index = _num(_dig(item, "index"))
            if index is not None:
                excluded[int(index)] = str(_dig(item, "reason") or "no reason recorded")
    used = [i for i in range(n_pairs) if i not in excluded]
    if isinstance(given.get("windows_used"), list):  # 文件自己列出了用到的序号 / listed by the file
        listed = [_num(i) for i in given["windows_used"]]
        used = sorted({int(i) for i in listed if i is not None and 0 <= i < n_pairs})
    # legacy：文件里有 comparison 块，但它没说用了哪些窗口（旧格式）。没有 comparison 块（比如 ON
    # 中途失败、运行没结束）不算旧格式。
    # legacy: the file has a comparison block that does not say which windows it used (the older
    # format). A file without a comparison block (ON failed on the way, an unfinished run) is not
    # an older format for that reason.
    legacy = derived and isinstance(data.get("comparison"), dict)
    pairs = {"used": used, "excluded": excluded, "n_pairs": n_pairs, "derived": derived}
    return dict(pairs, legacy=legacy)


def _fep_parts(engines: Json, pairs: Json) -> Json:
    """每条路径"每个窗口的平均墙钟时间"，按阶段拆开；没有窗口的路径是 None。
    The mean wall time per window of each arm, split by phase; None for an arm without windows.

    返回 context, first_use, rest（启动里余下的部分：预热和第一次能量扫描；setup_s 把热身也算进去的
    文件里还包括热身）, setup, thermal_outside（热身不在启动里时它的秒数，否则 None）, thermal（热身
    的平均秒数，不管它算在哪里）, thermal_inside（这里是 None；按 time_to_solution 的模型画时由
    _fep_comparison 填上）, one_off 和 one_off_total（见下）, dynamics, energy, n（取平均的窗口数）,
    split（首次使用有没有单独计时）, flagged（平均里含受干扰的窗口）。
    取平均的窗口：两条路径都干净的窗口对；一对都没有时用这条路径的全部窗口（flagged）。
    Returns context, first_use, rest (what is left of the set-up: the warm-up steps and the first
    energy sweep, and the thermal warm-up too in a file whose setup_s includes it), setup,
    thermal_outside (the seconds of the thermal warm-up when it is not part of the set-up,
    otherwise None), thermal (its mean seconds wherever it is counted), thermal_inside (None
    here; _fep_comparison sets it when the bars follow the model of time_to_solution), one_off
    and one_off_total (see below), dynamics, energy, n (the number of windows averaged), split
    (whether the first use was timed on its own) and flagged (the mean includes disturbed
    windows). The windows averaged are the pairs clean in both arms; without a single such pair,
    all windows of the arm (flagged)."""
    out: Json = {}
    for key in ARMS:
        windows = _windows(engines.get(key))
        if pairs["used"]:
            chosen = [windows[i] for i in pairs["used"] if i < len(windows)]
        elif pairs["n_pairs"]:
            chosen = windows
        else:  # 只有一条路径：用它自己干净的窗口 / one arm only: its own clean windows
            chosen = [w for w in windows if _window_ok(w)] or windows
        if not chosen:
            out[key] = None
            continue
        context = _mean([w.get("context_s") for w in chosen])
        first = _mean([w.get("first_use_s") for w in chosen])
        split = first is not None
        if context is None:  # 旧格式：建 Context 的时间在 make_sim 的 notes 里 / older format
            context = _mean([_dig(w, "notes", "setup_seconds") for w in chosen])
        setup = _mean([w.get("setup_s") for w in chosen])
        small = sum(_mean([w.get(n) for w in chosen]) or 0.0 for n in ("warmup_s", "first_sweep_s"))
        named = (context or 0.0) + (first or 0.0) + small
        if setup is None and split:
            setup = named
        rest = None if setup is None else max(0.0, setup - (context or 0.0) - (first or 0.0))
        # 热身（两条路径同样长的一段不计时的动力学）算不算在 setup_s 里，看数据：setup_s 更接近
        # "不含热身的各段之和"时，热身在启动之外，单独记下来写进说明。
        # Whether the thermal warm-up (an untimed stretch of dynamics of equal length in both
        # arms) is part of setup_s is read off the data: when setup_s is closer to the sum of
        # the parts without it, the warm-up lies outside the set-up and is kept for the notes.
        thermal = _mean([w.get("thermal_warmup_s") for w in chosen])
        outside = thermal is not None and setup is not None
        outside = outside and abs(setup - named) <= abs(setup - named - thermal)
        part = {"context": context, "first_use": first, "rest": rest, "setup": setup}
        part["thermal_outside"] = thermal if outside else None
        # thermal：热身的平均秒数（不管它算不算在启动里）；thermal_inside：它在条里自成一段时的秒数，
        # 只有按 time_to_solution 的模型画时才有（见 _fep_comparison）。
        # thermal: the mean seconds of the thermal warm-up, inside the set-up or not;
        # thermal_inside: its seconds when it is a segment of its own in the bar, which happens
        # only when the bars follow the model of time_to_solution (see _fep_comparison).
        part.update(thermal=thermal, thermal_inside=None)
        # 这条路径只付一次的开销（一个 Context 服务全部窗口时）：总数，以及摊到每个窗口上的份额。
        # The cost this arm pays once (when one Context serves every window): the total, and its
        # share per window.
        once = _one_off(engines.get(key))
        part["one_off_total"] = once
        part["one_off"] = once / len(windows) if once and windows else None
        part.update(dynamics=_mean([w.get("dynamics_s") for w in chosen]))
        part.update(energy=_mean([w.get("energy_s") for w in chosen]))
        part.update(n=len(chosen), split=split)
        out[key] = dict(part, flagged=any(not _window_ok(w) for w in chosen))
    return out


def _fep_comparison(data: Json, engines: Json | None = None) -> Json:
    """计时对比和自由能之差，整理成画图用的一份：比值、每个窗口的启动时间和每 ps 的成本、盈亏平衡点、
    每个窗口的加速比、用了哪些窗口。
    The timing comparison and the free-energy difference in the form the panels use: the ratios,
    the set-up per window and the cost per ps, the break-even length, the speedup per window and
    which windows were used.

    数字优先取 JSON 的 comparison（契约 D：只用两条路径都干净的窗口算出）。两种情况下图自己从窗口
    记录算：JSON 里没有这个数；或者文件是旧格式而且含受干扰的窗口（那里的比值把它们算了进去）。
    一对干净的窗口都没有时（tainted），比值从全部窗口算出并且处处标成 flagged。
    The numbers come from the comparison block of the JSON first (contract D: built from the
    windows that are clean in both arms). The figure computes them from the window records itself
    in two cases: the JSON does not hold the number, or the file is in the older format and
    contains disturbed windows (its ratios include them). Without a single clean pair (tainted)
    the ratios are computed from all windows and are marked as flagged wherever they appear."""
    engines = _fep_arms(data) if engines is None else engines
    given = _dict(data.get("comparison"))
    pairs = _fep_pairs(data, engines)
    parts = _fep_parts(engines, pairs)
    off, on = _windows(engines.get("off")), _windows(engines.get("on"))
    both = bool(parts.get("off")) and bool(parts.get("on"))
    tainted = both and not pairs["used"]
    trust = not tainted and not (pairs["derived"] and pairs["excluded"])
    length = _pos(data.get("production_ps_actual")) or _pos(data.get("production_ps"))

    def part(key: str, *names: str) -> float | None:
        """一条路径若干个阶段的平均时间之和；缺任何一项时返回 None。
        The sum of the mean times of some phases of one arm; None when any of them is missing."""
        values = [_num(_dict(parts.get(key)).get(name)) for name in names]
        return None if None in values else sum(values)

    def pick(name: str, fallback: float | None) -> float | None:
        """comparison 里名为 name 的数（可信时），否则 fallback。
        The number called name in comparison (when it can be trusted), otherwise fallback."""
        value = _pos(given.get(name)) if trust else None
        return value if value is not None else fallback

    c: Json = {"parts": parts, "tainted": tainted, "length": length, "derived": pairs["derived"]}
    c.update(used=pairs["used"], excluded=pairs["excluded"], n_pairs=pairs["n_pairs"])
    c["legacy"] = pairs["legacy"]
    # 运行没结束、或者某条路径中途停下时，这些数只是"到目前为止"：照样画，但不用粗体，并且写明原因
    # （unfinished 是那句原因，正常结束时是 ""）。
    # In an unfinished run, or when an arm stopped on the way, the numbers are those "so far":
    # they are still drawn, but not in bold and with the reason stated (unfinished is that
    # reason, "" for a run that ended normally).
    stopped = [ARM_SHORT[k] for k in ARMS if _dig(engines, k, "partial")]
    c["unfinished"] = "%s stopped early" % " and ".join(stopped) if stopped else ""
    if _unfinished_stage(data):
        c["unfinished"] = "run not finished"
    c["void"] = str(given.get("void_reason") or "")
    if tainted and not c["void"]:
        c["void"] = "each has a disturbed or non-finite window"
    # 只付一次的开销（一个 Context 服务全部窗口时）：这时文件里的 setup_s_per_window_* 包不包括它，图
    # 无从知道（demo3 把它换算成"每个窗口一个 Context"的读法），所以每个窗口的启动取窗口记录自己的平均值。
    # The cost paid once (when one Context serves every window): whether setup_s_per_window_* of
    # the file includes it is something the figure cannot know (demo3 converts that entry to the
    # reading "one Context per window"), so the set-up per window is then the mean of the window
    # records themselves.
    once = {k: _num(_dict(parts.get(k)).get("one_off")) or 0.0 for k in ARMS}
    shared = any(once.values())
    c["setup"] = {
        k: part(k, "setup") if shared else pick("setup_s_per_window_" + k, part(k, "setup"))
        for k in ARMS
    }
    c["rate"] = {k: pick("sampling_s_per_ps_" + k, None) for k in ARMS}
    for key in ARMS:
        sampling = part(key, "dynamics", "energy")
        if c["rate"][key] is None and sampling and length:
            c["rate"][key] = sampling / length
    c["dynamics"] = pick(
        "dynamics_speedup", _ratio(part("off", "dynamics"), part("on", "dynamics"))
    )
    energy = _ratio(part("off", "energy"), part("on", "energy"))
    c["energy"] = pick("energy_sweep_ratio_off_over_on", energy)
    sampling = _ratio(part("off", "dynamics", "energy"), part("on", "dynamics", "energy"))
    c["total"] = pick("total_speedup", sampling)
    whole = _ratio(
        part("off", "setup", "dynamics", "energy"), part("on", "setup", "dynamics", "energy")
    )
    c["with_setup"] = pick("sampling_plus_setup_speedup", None) or pick(
        "total_speedup_including_setup", whole
    )
    # 只付一次的开销摊到每个窗口上，加进直线的截距。这时"连启动一起算"的比值和盈亏平衡点也由图自己
    # 从这些数算出（原因同上）。
    # The share per window of the cost paid once is added to the intercept of the lines. The
    # ratio with the set-up included and the break-even are then computed by the figure from
    # these numbers as well (for the reason given above).
    c["one_off"] = {k: _num(_dict(parts.get(k)).get("one_off_total")) for k in ARMS}
    lead = {k: None if c["setup"][k] is None else c["setup"][k] + once[k] for k in ARMS}
    c["intercept"] = lead
    if shared:
        sums = {k: part(k, "dynamics", "energy") for k in ARMS}
        if None not in (lead["off"], lead["on"], sums["off"], sums["on"]):
            c["with_setup"] = _ratio(lead["off"] + sums["off"], lead["on"] + sums["on"])
    c["setup_ratio"] = _ratio(lead["off"], lead["on"])

    # 盈亏平衡：T(L) = 启动 + 每 ps 的成本 x L 两条直线的交点。
    # The break-even: where the two lines T(L) = set-up + cost per ps x L cross.
    crossing, derived_reason = _line_crossing(lead, c["rate"])
    c["break_even"], c["reason"] = (None if shared else pick("break_even_ps_per_window", None)), ""
    stated = str(given.get("break_even_reason") or "")
    if trust and not shared and stated in BREAK_EVEN_REASONS:
        c["reason"] = stated
    else:
        c["reason"] = derived_reason
    if c["reason"] == "crossover":
        c["break_even"] = c["break_even"] or crossing
    else:
        c["break_even"] = None
    # 第四种情况：ON 启动更便宜而每 ps 更贵。两条线也相交，但 ON 只在窗口比交点短时领先，所以它
    # 不是"盈亏平衡点"，单独记成 reverse。
    # The fourth case: ON is cheaper to start and dearer per ps. The lines cross as well, but ON
    # is ahead only for windows shorter than the crossing, so that it is no break-even length and
    # is kept apart as reverse.
    c["reverse"] = None
    if c["reason"] == "reverse_crossover":
        own = crossing if derived_reason == "reverse_crossover" else None
        c["reverse"] = own if shared else pick("reverse_crossover_ps_per_window", own)
    c["break_even_total"] = pick("break_even_ps_total_one_context", c["break_even"])
    conditions = _dict(given.get("setup_conditions"))
    cache = conditions.get("cuda_cache_disabled")
    if not isinstance(cache, bool):
        cache = _dig(data, "environment", "cuda_cache_disabled")
    c["cache_disabled"] = cache if isinstance(cache, bool) else None
    c["contexts"] = _num(conditions.get("contexts_per_arm"))
    c["context_use"] = _context_use(data, engines)

    # 文件里有 time_to_solution 的线性模型时，它说了算：每个窗口的固定开销 = 一次性开销摊下来的那一份
    # + 窗口自己的开销（含热身），合计正好是实测的总时间除以窗口数。墙钟时间的条、盈亏平衡的两条线、
    # 标题里的数都取自它。条里的灰色段：建 Context 和首次使用（一次性开销摊下来的份额）、热身（两路
    # 一样长，自成一段）、其余（第一遍能量重算、预热，shared 时还有换窗口和窗口自己的那一遍重算）。
    # When the file carries the linear model of time_to_solution, the model decides: the fixed
    # cost per window = its share of the one-off cost + the window's own overhead (thermal
    # warm-up included), and the total is exactly the measured total over the number of windows.
    # The wall-time bars, the two lines of the break-even panel and the numbers of the title all
    # come from it. The gray segments of a bar: Context creation and first use (the share of the
    # one-off cost), the thermal warm-up (equal in both arms, a segment of its own) and the rest
    # (the first energy sweep and the warm-up; with shared also the state switch and the window's
    # own untimed sweep).
    model = _tts_model(given) if trust and both else None
    c["model"] = model
    if model:
        share = model["share"]
        c["intercept"] = {k: model["one_off"][k] * share + model["overhead"][k] for k in ARMS}
        for key in ARMS:
            pieces = model["parts"][key]
            context, first = (
                None if pieces[name] is None else pieces[name] * share
                for name in ("context_s", "first_use_s")
            )
            room = max(0.0, c["intercept"][key] - (context or 0.0) - (first or 0.0))
            thermal = _num(parts[key].get("thermal"))
            # 热身只有在记录下来、而且放得进"窗口自己的开销"里时才单独画一段。
            # The thermal warm-up is a segment of its own only when it is on record and fits
            # into the overhead of the window.
            inside = thermal if thermal and thermal <= model["overhead"][key] + 1e-9 else None
            rest = max(0.0, room - (inside or 0.0))
            parts[key].update(context=context, first_use=first, rest=rest, split=first is not None)
            parts[key].update(setup=c["intercept"][key], thermal_outside=None, one_off=None)
            parts[key].update(thermal_inside=inside, first_use_once=pieces["first_use_s"])
            parts[key]["rest_name"] = "sweep + warm-up"
        c["rate"], c["one_off"] = dict(model["rate"]), dict(model["one_off"])
        c["length"] = model["length"] or c["length"]
        c["setup_ratio"] = _ratio(c["intercept"]["off"], c["intercept"]["on"])
        sums = {k: part(k, "dynamics", "energy") for k in ARMS}
        if None not in sums.values():
            whole = _ratio(c["intercept"]["off"] + sums["off"], c["intercept"]["on"] + sums["on"])
        c["with_setup"] = model["measured"]["speedup"] or whole
        crossing, derived_reason = _line_crossing(c["intercept"], c["rate"])
        c["reason"] = model["reason"]["own"] or derived_reason
        agrees = c["reason"] == derived_reason
        c["break_even"] = c["reverse"] = None
        if c["reason"] == "crossover":
            c["break_even"] = model["break_even"]["own"] or (crossing if agrees else None)
        elif c["reason"] == "reverse_crossover":
            c["reverse"] = model["reverse"]["own"] or (crossing if agrees else None)
        c["break_even_total"] = None

    # 每个窗口的加速比：动力学时间之比（两条路径的步数相同）。
    # The speedup of each window: the ratio of the dynamics times (both arms run the same steps).
    ratios: dict[int, float | None] = {}
    for i in range(pairs["n_pairs"]):
        ratio = _ratio(off[i].get("dynamics_s"), on[i].get("dynamics_s"))
        ratios[i] = ratio or _ratio(on[i].get("ns_per_day"), off[i].get("ns_per_day"))
    chosen = pairs["used"] or list(range(pairs["n_pairs"]))
    listed = [_pos(x) for x in _list(given.get("dynamics_speedup_per_window"))]
    if trust and len(listed) == len(chosen) and None not in listed:
        per = dict(zip(chosen, listed, strict=False))
    else:
        per = {i: ratios[i] for i in chosen if ratios[i]}
    c["per_window"] = per
    c["excluded_ratios"] = {i: ratios[i] for i in pairs["excluded"] if ratios.get(i)}
    values = list(per.values())
    for name, fallback in (("median", _median(values)), ("min", min(values, default=None)),
                           ("max", max(values, default=None))):  # fmt: skip
        stored = pick("dynamics_speedup_per_window_" + name, None)
        c[name] = stored or pick("dynamics_speedup_" + name, fallback)

    complete = _dict(data.get("engines"))
    c["difference"] = _num(given.get("dg_difference_kcal_mol"))
    c["sigma"] = _pos(given.get("dg_combined_sigma_kcal_mol"))
    dg_off, dg_on = (_num(_dig(complete, k, "dg_kcal_mol")) for k in ARMS)
    if c["difference"] is None and dg_off is not None and dg_on is not None:
        c["difference"] = dg_on - dg_off
    s_off, s_on = (_pos(_dig(complete, k, "ddg_kcal_mol")) for k in ARMS)
    if c["sigma"] is None and s_off and s_on:
        c["sigma"] = math.hypot(s_off, s_on)
    return c


def _unfinished_stage(data: Json) -> str:
    """JSON 是在运行中途写下的就返回当时的阶段名，否则返回 ""。
    The stage name when the JSON was written in the middle of a run, otherwise "".

    demo3 每到一个阶段就把 JSON 存一次（stage: setup、equilibration、hamiltonian_check、sampling、
    analysis、openfe_protocol，最后是 complete），所以磁盘上的文件可能还不是最终结果。没有 stage
    字段的 JSON（旧文件）按最终结果处理。
    demo3 saves the JSON at every stage (stage: setup, equilibration, hamiltonian_check, sampling,
    analysis, openfe_protocol and finally complete), so a file on disk may not be a final result
    yet. A JSON without a stage field (an older file) is taken as final."""
    stage = data.get("stage")
    return stage if isinstance(stage, str) and stage != "complete" else ""


def _fep_headline(data: Json, simulated: bool) -> str:
    """demo3 图的标题：一个结论和它的限定，全部由数据算出；运行没结束时不给结论。
    The title of the demo3 figure: one finding with its qualifier, all computed from the data; an
    unfinished run gets no finding."""
    return _fep_sentences(data, simulated)[0]


def _fep_sentences(data: Json, simulated: bool) -> tuple[str, str]:
    """demo3 图的 (标题, 导语)。标题：哪一支、窗口多长、连启动一起算 OFF 与 ON 的时间之比、ΔG 是否
    一致；导语：次要的数（采样的同一个比值、一个 Context 的一次性开销、盈亏平衡点），
    也都由数据算出。
    (title, lead) of the demo3 figure. The title: which leg, how long its windows are, the ratio
    of the OFF time to the ON time for set-up plus sampling, and whether ΔG agrees; the lead:
    the secondary numbers (the same ratio for the sampling alone, the one-off cost of a Context,
    the break-even), computed from the data as well."""
    if simulated:
        return SIMULATED_HEADLINE, ""
    stage = _unfinished_stage(data)
    engines = _fep_arms(data)
    if stage:
        done = ["%d %s" % (len(_windows(engines[k])), ARM_SHORT[k]) for k in ARMS if k in engines]
        if not done:
            text = "FEP run not finished: this file was written during the %s stage and holds "
            return text % stage + "no result", ""
        text = (
            "FEP run not finished (stage: %s): %s windows on disk; no headline, the panels show "
            "what was sampled so far" % (stage, " and ".join(done))
        )
        return text, ""
    budget = (
        "; the quiet-GPU wait budget ran out" if data.get("quiet_wait_budget_exhausted") else ""
    )
    title, lead = _fep_finding(data, engines)
    return title + budget, lead


def _fep_scope(data: Json) -> str:
    """标题开头：哪一支、窗口多长，例如 "Complex leg, 20 ps windows"（例子里的数是编出来的）；文件里
    没有支的名字时是 "FEP"。
    The opening of the title: which leg and how long its windows are, "Complex leg, 20 ps
    windows" for example (the number of the example is invented); "FEP" when the file does not
    name a leg."""
    leg = data.get("leg")
    name = "%s leg" % _clip(leg, 20).capitalize() if isinstance(leg, str) and leg else "FEP"
    ps = _pos(data.get("production_ps_actual")) or _pos(data.get("production_ps"))
    return name + (", %g ps windows" % round(ps, 1) if ps else "")


def _timing_parts(c: Json) -> tuple[str, str]:
    """关于时间的两段话：(标题里的分句, 导语)。分句只有一个数：连启动一起算，OFF 的时间与 ON 的时间
    之比（没有启动记录时只算采样），由 _faster 写成 faster、slower 或 as fast。导语是次要的数：
    采样的同一个比值、一个 Context 在第一次采样之前要付多少、这次运行怎么用 Context、盈亏平衡点
    （写明是线性外推）。
    The two pieces about time: (the clause of the title, the lead). The clause holds one number:
    the ratio of the OFF time to the ON time with the set-up included (of the sampling alone
    when there is no set-up record), worded by _faster as faster, slower or as fast. The lead
    holds the secondary numbers: the same ratio for the sampling, what a Context costs before
    its first sample, how this run used its Contexts, and the break-even (called a linear
    extrapolation)."""
    if c["tainted"]:
        clause = "No clean ON / OFF timing: all %d window pairs are flagged (%s)" % (
            c["n_pairs"],
            _clip(c["void"], 70),
        )
        return clause, "The timing panels show the flagged numbers."
    if not c["dynamics"]:
        if c["total"]:
            return "sampling finishes %s with cuPotential ON" % _faster(c["total"]), ""
        return "no wall-time comparison available", ""
    sampling = "cuPotential ON samples %s" % _faster(c["dynamics"])
    a, total, model = c["setup"], c["with_setup"], c["model"]
    if model and total:
        # 有 time_to_solution 的模型：标题说实测的总时间之比；导语说一个 Context 的一次性开销和这次
        # 运行怎么用 Context。
        # With the model of time_to_solution: the title gives the ratio of the measured totals;
        # the lead gives what one Context costs once and how this run used its Contexts.
        once = model["one_off"]
        link = "but" if c["dynamics"] >= 1.05 and once["on"] > 1.2 * once["off"] else "and"
        lead = "%s, %s an ON Context costs %s before its first sample (OFF %s)" % (
            sampling,
            link,
            _seconds(once["on"]),
            _seconds(once["off"]),
        )
        how = (
            "one shared Context per arm" if model["mode"] == "shared" else "one Context per window"
        )
        lead += "; with %s" % how
        clause = "set-up plus sampling finishes %s with cuPotential ON" % _faster(total)
    elif a["off"] is None or a["on"] is None or not total:
        return sampling + " (no set-up record, so no total)", ""
    else:
        # "but" 只用在真有取舍的时候：采样更快，启动却更贵。
        # "but" is kept for a real trade-off: faster sampling against a dearer set-up.
        link = "but pays" if c["dynamics"] >= 1.05 and a["on"] > 1.2 * a["off"] else "and pays"
        cost = (link, _seconds(a["on"]), _seconds(a["off"]))
        lead = sampling + " %s %s of set-up per window (OFF %s)" % cost
        if c["one_off"]["on"]:  # 一个 Context 服务全部窗口：只付一次的那笔 / paid once per arm
            once = (_seconds(c["one_off"]["on"]), _seconds(c["one_off"]["off"], "nothing"))
            lead += " plus %s once per arm (OFF %s)" % once
        clause = "sampling plus set-up finishes %s with cuPotential ON" % _faster(total)
    verdict = ""
    if c["reason"] == "crossover" and c["break_even"]:
        verdict = "break-even at %s ps per window" % _count(c["break_even"])
    elif c["reason"] == "on_always_ahead":
        verdict = "ON is ahead at any window length"
    elif c["reason"] == "on_never_ahead":
        verdict = "ON is never ahead at any window length"
    elif c["reason"] == "reverse_crossover" and c["reverse"]:
        verdict = "ON is ahead only for windows shorter than %s ps" % _count(c["reverse"])
    if verdict:
        lead += ", %s (a linear extrapolation from this run)" % verdict
    if c["excluded"]:
        clause += " (%d of %d window pairs; %d excluded)" % (
            len(c["used"]),
            c["n_pairs"],
            len(c["excluded"]),
        )
    return clause, lead + "."


def _fep_finding(data: Json, engines: Json) -> tuple[str, str]:
    """demo3 的结论，(标题, 导语)：一条路径缺失时说明原因，否则是计时的结论加上自由能的比较。
    The finding of demo3 as (title, lead): why an arm is missing, or else the timing finding
    followed by the comparison of the free energies."""
    complete = _dict(data.get("engines"))
    if "off" not in complete and "on" not in complete:
        return "No FEP result in this file: neither arm finished", ""
    if "on" not in complete or "off" not in complete:
        if data.get("on_refused"):
            why = "cuPotential refused this system"
        elif data.get("on_failed"):
            why = "the ON arm failed at %s" % _clip(
                _dig(data, "on_failed", "stage") or "an unknown stage", 40
            )
        else:
            why = "the %s arm was not run" % ("ON" if "on" not in complete else "OFF")
        only = "stock OpenMM (OFF)" if "off" in complete else "cuPotential ON"
        return "FEP on %s only: %s" % (only, why), ""
    c = _fep_comparison(data, engines)
    clause, lead = _timing_parts(c)
    # 没有干净的计时对比时，标题从这句话写起（不加"哪一支"的开头：一个标题里不要两个冒号）。
    # Without a clean timing comparison the title opens with that statement (and without the
    # leg: one title should not carry two colons).
    head = clause if c["tainted"] else "%s: %s" % (_fep_scope(data), clause)
    # 哈密顿量检查没过时 ON 的自由能不可信：标题不能再说"ΔG 一致"，哪怕两个数碰巧在 2σ 以内。
    # With a failed Hamiltonian check the ON free energy is not to be trusted: the title must
    # not say that ΔG agrees, even if the two numbers happen to lie within 2σ.
    if data.get("hamiltonian_check_ok") is False:
        return head + "; the Hamiltonian check FAILED, so the ON ΔG is not to be trusted", lead
    if c["difference"] is None:
        return head + "; no ΔG comparison (an MBAR estimate is missing)", lead
    if not c["sigma"]:
        text = "; ΔG differs by %s kcal/mol (no σ available)" % _fmt(abs(c["difference"]))
        return head + text, lead
    z = abs(c["difference"]) / c["sigma"]
    verdict = "agrees within 2σ" if z <= 2.0 else "differs by more than 2σ"
    return head + "; ΔG %s (%.1fσ)" % (verdict, z), lead


def fep_headline(data: Json | str) -> str:
    """plot_fep 会写在图顶的那句标题（由数据算出）；给测试和网页用。
    The title that plot_fep writes at the top of the figure (computed from the data); for tests
    and for the demo page."""
    source = _as_data(data)
    return _fep_headline(source, bool(_dig(source, "environment", "simulated")))


def fep_lead(data: Json | str) -> str:
    """plot_fep 写在标题下面的那句导语（次要的数，由数据算出）；没有时是 ""。
    The lead that plot_fep writes below the title (the secondary numbers, computed from the
    data); "" when there is none."""
    source = _as_data(data)
    return _fep_sentences(source, bool(_dig(source, "environment", "simulated")))[1]


def _fep_subtitle(data: Json) -> str:
    """demo3 图的副标题：变换、体系大小、窗口数和时长、温度压强步长、ON 的分裂方式。
    The sub-title of the demo3 figure: the transformation, system size, windows and their length,
    temperature, pressure, time step and the splitting used by ON."""
    parts = ["OpenFE hybrid-topology relative free energy"]
    # 一条边的每一支（complex / solvent）各有一个 JSON：支的名字写进副标题，两张图才分得开。
    # Every leg of an edge (complex / solvent) has a JSON of its own: the name of the leg goes
    # into the sub-title, so that the two figures can be told apart.
    edge = _arrow(_clip(data["edge"], 60)) if data.get("edge") else ""
    leg = data.get("leg")
    if isinstance(leg, str) and leg and leg.lower() not in edge.lower():
        edge = "%s (%s leg)" % (edge, _clip(leg, 20)) if edge else "%s leg" % _clip(leg, 20)
    if edge:
        parts.append(edge)
    if _num(data.get("n_atoms")):
        parts.append("%s atoms" % _count(data["n_atoms"]))
    if _num(data.get("n_windows")):
        ps = _pos(data.get("production_ps_actual")) or _pos(data.get("production_ps"))
        length = " × %g ps" % round(ps, 1) if ps else ""
        use = _context_use(data, _fep_arms(data))
        parts.append("%d λ windows%s%s" % (data["n_windows"], length, ", " + use if use else ""))
    state = [
        "%g K" % data["temperature_k"] if _num(data.get("temperature_k")) else None,
        "%g bar" % data["pressure_bar"] if _num(data.get("pressure_bar")) else None,
        "%g fs" % data["timestep_fs"] if _num(data.get("timestep_fs")) else None,
    ]
    if any(state):
        parts.append(", ".join(s for s in state if s))
    if data.get("on_method"):
        parts.append("ON samples with the %s splitting" % data["on_method"])
    return "  ·  ".join(parts)


def _hamiltonian_note(data: Json) -> str | None:
    """哈密顿量一致性检查的一句话总结（只看采样用的那种分裂）；JSON 里没有这项检查时返回 None。
    One sentence on the Hamiltonian check (the sampled splitting only); None when the JSON holds
    no such check."""
    check = _list(data.get("hamiltonian_check"))
    verdict = data.get("hamiltonian_check_ok")
    if not check and verdict is None:
        return None
    method = str(data.get("hamiltonian_check_method") or data.get("on_method") or "prolate")
    word = _either(verdict, "passed", "FAILED", "not judged")
    text = "Hamiltonian check (%s splitting, single point at %d λ states): %s" % (
        method,
        len(check),
        word,
    )
    energies = [
        abs(v)
        for v in (_num(_dig(row, method, "rel_energy_diff")) for row in check)
        if v is not None
    ]
    forces = [
        v for v in (_num(_dig(row, method, "rel_force_rmse")) for row in check) if v is not None
    ]
    if energies and forces:
        text += "; largest relative energy difference %s, largest relative force RMSE %s" % (
            _sci(max(energies)),
            _sci(max(forces)),
        )
    outside = [
        _fmt(_dig(row, "lambda"), "g")
        for row in check
        if _dig(row, method, "within_limits") is False
    ]
    if outside:
        text += "; outside the limits at λ = " + ", ".join(outside[:6])
    if verdict is False:
        text += ". The ON timings stand, but the ON free energy is not to be trusted"
    return text + "."


def _convergence_view(data: Json) -> Json:
    """收敛子图要画的东西：curves（每条路径的五条序列）, finals（最终的 dG 和 σ）, ylim, clipped。
    What the convergence panel draws: curves (the five series of each arm), finals (the final dG
    and σ), ylim and clipped.

    纵轴范围是"稳健"的：以最终估计为中心，半宽取 0.25 kcal/mol、6σ、以及各点偏离最终值的第 75
    百分位的 1.6 倍这三者里最大的；数据本身不比它宽出 3 倍时就用数据的范围。早期只用很少样本的估计
    可能离最终值非常远，按它们定范围的话后面的收敛过程就成了一条直线。落在范围外的点画在边上
    （三角形），并列在 clipped 里写进说明，不会被藏起来。
    The y-range is robust: centred on the final estimates, with a half-width that is the largest
    of 0.25 kcal/mol, 6σ, and 1.6 times the 75th percentile of the distances of the points from
    the final value; the range of the data is used as long as it is not more than three times as
    wide. An early estimate from very few samples can lie very far from the final value, and a
    range set by it would flatten the rest of the convergence into a line. A point outside the
    range is drawn at the edge (a triangle) and is listed in clipped for the notes: it is never
    hidden."""
    engines = _dict(data.get("engines"))
    names = ("fraction", "forward_dg", "forward_ddg", "reverse_dg", "reverse_ddg")
    curves: dict[str, dict[str, list[float]]] = {}
    finals: dict[str, tuple[float | None, float]] = {}
    spread: list[float] = []
    distances: list[float] = []
    estimates: list[float] = []
    for key in ARMS:
        conv = _dict(_dig(engines, key, "convergence"))
        curve = {name: [_nan(v) for v in _list(conv.get(name))] for name in names}
        final = _num(_dig(engines, key, "dg_kcal_mol"))
        finals[key] = (final, _pos(_dig(engines, key, "ddg_kcal_mol")) or 0.0)
        values = curve["forward_dg"] + curve["reverse_dg"]
        if len({len(v) for v in curve.values()}) != 1 or not any(math.isfinite(v) for v in values):
            continue
        curves[key] = curve
        errors = curve["forward_ddg"] + curve["reverse_ddg"]
        for value, error in zip(values, errors, strict=False):
            if math.isfinite(value):
                margin = error if math.isfinite(error) and error > 0.0 else 0.0
                spread += [value - margin, value + margin]
                estimates.append(value)
                if final is not None:
                    distances.append(abs(value - final))
        if final is not None:
            band = [final - finals[key][1], final + finals[key][1]]
            spread += band
            estimates += band
    view: Json = {"curves": curves, "finals": finals, "ylim": None, "clipped": []}
    if not curves:
        return view
    anchors = [finals[key][0] for key in curves if finals[key][0] is not None]
    if not anchors:  # 没有最终估计：以所有估计的中位数为中心 / no final estimate: the median
        anchors = [_median(estimates) or 0.0]
        distances = [abs(v - anchors[0]) for v in estimates]
    distances.sort()
    typical = distances[int(0.75 * (len(distances) - 1))] if distances else 0.0
    half = max(0.25, 6.0 * max(finals[key][1] for key in curves), 1.6 * typical)
    robust = (min(anchors) - half, max(anchors) + half)
    # 三个候选范围，从宽到窄：带误差棒的全部数据；只看点本身；稳健范围。前两个只要不比稳健范围宽
    # 出 3 倍就用它，这样一条正常的收敛曲线不会有任何点被画到边上。
    # Three candidate ranges, widest first: all data with their error bars; the points alone;
    # the robust range. One of the first two is used as long as it is not more than three times
    # as wide as the robust range, so that an ordinary convergence curve has no point at the edge.
    for candidate in (spread, estimates):
        width = max(candidate) - min(candidate)
        if width <= 3.0 * (robust[1] - robust[0]):
            break
    else:
        # 有离得很远的点：范围取稳健范围，再向外放宽到两个半宽以内的点，这样只有真正离群的点
        # 才被画到边上，稳健范围边缘上的普通点不受牵连。
        # Some point is far off: the range is the robust one, widened to the points within two
        # half-widths of it, so that only real outliers go to the edge and an ordinary point
        # just outside the robust range is not dragged along.
        candidate = [v for v in estimates if robust[0] - 2.0 * half <= v <= robust[1] + 2.0 * half]
        width = max(candidate) - min(candidate)
    pad = 0.08 * (width or 1.0)
    low, high = min(candidate) - pad, max(candidate) + pad
    # 纵轴的下端不落在刻度上：否则最下面那条网格线正好压在横轴的轴线上，看起来像一条加粗的轴线。
    # The lower end of the y-axis does not fall on a tick: the lowest grid line would otherwise
    # lie on the axis line and read as a doubled axis.
    for _ in range(3):
        ticks = MaxNLocator(nbins=6).tick_values(low, high)
        if not any(abs(tick - low) < 0.03 * (high - low) for tick in ticks):
            break
        low -= 0.05 * (high - low)
    view["ylim"] = (low, high)
    for key, curve in curves.items():
        for kind in ("forward", "reverse"):
            series = zip(curve["fraction"], curve[kind + "_dg"], curve[kind + "_ddg"], strict=False)
            for fraction, value, error in series:
                if math.isfinite(value) and not low <= value <= high:
                    text = "%s %s %.0f %%: %s" % (
                        ARM_SHORT[key],
                        kind,
                        100.0 * fraction,
                        _fmt(value),
                    )
                    if math.isfinite(error):
                        text += " ± %s" % _fmt(error)
                    view["clipped"].append(text)
    return view


def _fep_notes(data: Json, engines: Json, c: Json, view: Json) -> list[str]:
    """demo3 图下方的说明，数据质量的在前：没跑完、ON 为什么缺、用了哪些窗口、等待预算、哈密顿量
    检查、MBAR 的备注、收敛图里画在边上的点；然后是结论的依据（启动时间在哪里、time_to_solution 的
    模型、盈亏平衡成立的条件），最后是参照和定义。
    The notes below the demo3 figure, data quality first: an unfinished run, why ON is missing,
    which windows were used, the wait budget, the Hamiltonian check, remarks from MBAR and the
    points drawn at the edge of the convergence panel; then what the finding rests on (where the
    set-up time goes, the model of time_to_solution, the conditions under which the break-even
    holds); and last the references and definitions."""
    notes: list[str] = []
    stage = _unfinished_stage(data)
    if stage:
        notes.append(
            "This JSON was written while the run was at the %s stage: it is not a final result. "
            "No headline is given; the timing panels show the windows sampled so far, and "
            "free-energy panels without data are left out or say so." % stage
        )
    if data.get("on_refused"):
        notes.append("ON arm refused by the pre-check: %s" % _clip(data["on_refused"], 200))
    if data.get("on_failed"):
        failed_at = _dig(data, "on_failed", "stage") or "an unknown stage"
        error = _clip(_dig(data, "on_failed", "error") or "no message", 200)
        notes.append("ON arm failed at %s: %s" % (failed_at, error))
    # demo3 自己列出的问题（recorded_problems，非空时进程以状态 3 结束）：前面两条已经说过的不重复。
    # The problems demo3 lists itself (recorded_problems; a non-empty list ends the process with
    # status 3): those the two notes above already state are not repeated.
    told = ("the ON arm was refused", "the ON arm failed")
    problems = [
        _clip(item, 170)
        for item in _list(data.get("recorded_problems"))
        if isinstance(item, str) and item and not item.startswith(told)
    ]
    if problems:
        notes.append("Problems this run recorded about itself: %s." % _listed(problems, 3))
    if _dig(engines, "on", "partial") and not stage:
        done = len(_windows(engines["on"]))
        notes.append(
            "ON finished %d window(s) before it stopped; their timing is drawn, but there is no "
            "ON free energy." % done
        )
    lambdas = [_num(w.get("lambda")) for w in _windows(engines.get("off"))]
    if c["n_pairs"]:
        text = "Timing comparison: %d of %d window pairs (clean and finite in both arms)" % (
            len(c["used"]),
            c["n_pairs"],
        )
        if c["excluded"]:
            named = [
                "λ = %s (%s)" % (_fmt(lambdas[i] if i < len(lambdas) else None, "g", "?"), why)
                for i, why in sorted(c["excluded"].items())
            ]
            text += "; excluded and drawn hollow: %s" % _listed(named, 5)
        if c["tainted"]:
            text += ". With no clean pair, every ratio in this figure is computed from disturbed "
            text += "windows and is flagged"
        elif c["derived"] and c["excluded"] and not stage:
            text += ". The ratios stored in this file include those windows, so the figure "
            text += "recomputed them from the clean pairs"
        notes.append(text + ".")
        if c["legacy"]:
            notes.append(
                "This is an %s: it does not say which windows its comparison used, so the "
                "figure selected them (not disturbed, finite) itself." % OLDER_FORMAT
            )
        elif c["derived"]:
            notes.append(
                "This file holds no comparison block (%s), so the figure paired the windows and "
                "computed the ratios itself." % (c["unfinished"] or "an arm is missing")
            )
    if data.get("comparison_error"):
        notes.append(
            "The comparison block could not be built by demo3 (%s); the ratios were computed by "
            "the figure from the window records." % _clip(data["comparison_error"], 120)
        )
    if data.get("quiet_wait_budget_exhausted"):
        notes.append(
            "The quiet-GPU wait budget of this run was used up: a window disturbed after that "
            "point could not be repeated and is excluded from the comparison."
        )
    if data.get("resumed"):
        notes.append(
            "This run was resumed from a partial result on disk (finished windows were kept)."
        )
    # 这四条也是数据质量：排在前面，说明太多、末尾的被省略时它们还在。
    # These four are data quality as well: they come early, so that they stay when the notes are
    # many and the last ones are left out.
    check = _hamiltonian_note(data)
    if check:
        notes.append(check)
    spread = _convolution_spread(_windows(engines.get("on")))
    if spread:
        notes.append(
            "The plugin's convolution selection (potential/energy/both, parsed from its own log "
            "line) differed between ON windows: %s." % spread
        )
    for key in ARMS:
        if _dig(engines, key, "note"):
            notes.append("%s, MBAR: %s" % (ARM_SHORT[key], _clip(engines[key]["note"], 180)))
    if view["clipped"]:
        notes.append(
            "Convergence panel, estimates outside the plotted range and drawn at its edge as "
            "triangles: %s." % _listed(view["clipped"], 6)
        )
    on = _dict(c["parts"].get("on"))
    off = _dict(c["parts"].get("off"))
    model = c["model"]
    shared = bool(model) and model["mode"] == "shared"
    if on.get("split") and off.get("split"):
        replays = _num(_dig(data, "comparison", "whole_step_graph_replays_on"))
        text = "Set-up: first use takes %s per ON window against %s per OFF window (means)." % (
            _seconds(on["first_use"]),
            _seconds(off["first_use"]),
        )
        # 没有模型、但文件记下了一次性开销（一个 Context 服务全部窗口，例如运行没结束时）：窗口自己
        # 的 first_use_s 是 0，首次使用的时间在 engines[arm]["one_off_s"] 里。
        # Without the model but with a one-off cost on record (one Context serving every window,
        # in an unfinished run for instance): first_use_s of the windows themselves is zero, and
        # the time of the first use is in engines[arm]["one_off_s"].
        once = {k: _num(_dig(engines, k, "one_off_s", "first_use_s")) for k in ARMS}
        if shared:  # 一路只有一个 Context：首次使用只发生一次 / one Context per arm: one first use
            once = {"on": on.get("first_use_once"), "off": off.get("first_use_once")}
        if shared or (any(c["one_off"].values()) and None not in once.values()):
            text = (
                "Set-up: the first use of an arm's one Context takes %s with ON against %s with OFF."
                % (_seconds(once["on"]), _seconds(once["off"]))
            )
        if _jit_dominates(c["parts"]):
            # 机制只在这份数据满足 _jit_dominates 的两个阈值时才写；否则这句话不出现。
            # The mechanism is stated only when the data of this file meet the two thresholds of
            # _jit_dominates; otherwise the sentence is left out.
            text += (
                " The plugin defers its device set-up to the first use (upstream "
                "plugins/openmm/tests/test_compact_policy.py)."
            )
        if replays is not None:
            text += " Whole-step CUDA graph replays in the ON arm: %s." % _count(replays)
        notes.append(text)
    elif on.get("setup") is not None and not on.get("split"):
        notes.append(
            "Set-up (%s): the first use was not timed on its own, so the bars show Context "
            "creation and one block for first use plus warm-up." % OLDER_FORMAT
        )
    if model:
        # 按 time_to_solution 的模型画时：写出模型、它的三个数和实测的总时间，以及它不包括什么。
        # When the panels follow the model of time_to_solution: the model, its three numbers and
        # the measured totals, and what it leaves out.
        n = model["n"]
        paid = "once per arm" if shared else "by every window"
        own = "state switch, warm-up, the window's own untimed sweep and thermal warm-up"
        text = (
            "Time to solution (bars, model lines and ratio) follows time_to_solution of demo3: "
            "wall time = cost of a Context (creation, first use, first energy sweep; paid %s "
            "here) + %d windows × (overhead per window + length × cost per ps). Cost of a "
            "Context: OFF %s, ON %s; overhead per window (%s): OFF %s, ON %s."
        ) % (
            paid,
            n,
            _seconds(model["one_off"]["off"]),
            _seconds(model["one_off"]["on"]),
            own if shared else "warm-up and thermal warm-up",
            _seconds(model["overhead"]["off"]),
            _seconds(model["overhead"]["on"]),
        )
        notes.append(text)
        measured = model["measured"]
        warm = _tts_warmup(c, engines)
        if any(warm.values()):
            # benchmark 自己的热身：它是什么、为什么用户不付它，以及去掉它以后的总时间和比值（由
            # 数据算出）。标题和 "time to solution" 那个大数字仍然用结果文件的定义，包括它。
            # The benchmark's own warm-up: what it is, why a user does not pay it, and the
            # totals and their ratio without it (computed from the data). The title and the
            # large "time to solution" number keep the definition of the result file, which
            # includes it.
            each = max(value for value in warm.values() if value) / n
            text = (
                "Benchmark warm-up (the faint, outlined segment): about %s of untimed dynamics "
                "per window that this benchmark runs in both arms before the timed loop, so that "
                "both start it from a loaded GPU. A run of your own does not pay it. It is counted "
                "in the time to solution as the result file defines it, and in no dynamics ratio."
                % _seconds(each)
            )
            if all(warm.values()) and measured["off_s"] and measured["on_s"]:
                without = {key: measured[key + "_s"] - warm[key] for key in ARMS}
                if min(without.values()) > 0.0:
                    # 和标题、大数字同一种写法："N.NNx faster with ON"，小于 1 的比值写成倒数加
                    # slower。
                    # Worded like the title and the tiles: "N.NNx faster with ON", a ratio below
                    # 1 as its inverse with "slower".
                    number, word = _ratio_words(without["off"] / without["on"])
                    told = "%s %s with ON" % (number, word)
                    if word == "same":
                        told = "about the same with ON (%s)" % number
                    text += " Without that warm-up: OFF %s, ON %s, %s." % (
                        _duration(without["off"]),
                        _duration(without["on"]),
                        told,
                    )
            notes.append(text)
        if measured["off_s"] and measured["on_s"] and model["excludes"]:
            notes.append(
                "Time to solution (measured, the %d windows used: OFF %s, ON %s) leaves out: %s."
                % (
                    n,
                    _duration(measured["off_s"]),
                    _duration(measured["on_s"]),
                    _clip(model["excludes"], 190),
                )
            )
    elif any(c["one_off"].values()):
        notes.append(
            "One-off cost per arm (paid once, not by every window): OFF %s, ON %s. The bars and "
            "the lines spread it over the windows of this run; the total with the set-up "
            "included and the break-even were computed by the figure with it included."
            % (_seconds(c["one_off"]["off"], "none recorded"), _seconds(c["one_off"]["on"]))
        )
    warm = [part["thermal_outside"] for part in (off, on) if part.get("thermal_outside")]
    if warm:
        notes.append(
            "Before the timed loop every window also ran an untimed thermal warm-up of about %s "
            "of dynamics, so that both arms start it from a loaded GPU. It is not part of the "
            "set-up, of any bar or of any ratio here." % _seconds(max(warm))
        )
    unknown = _num(_dig(data, "comparison", "n_windows_quiet_check_unavailable"))
    if unknown:
        notes.append(
            "In %d of the windows used the quiet-GPU check could not answer (disturbed unknown); "
            "they are kept in the comparison." % unknown
        )
    if c["reason"]:
        cache = _either(
            c["cache_disabled"],
            " with the JIT disk cache disabled",
            " with the JIT disk cache enabled",
            " (whether the JIT disk cache was disabled is not recorded)",
        )
        text = (
            "Break-even: a linear extrapolation from this run (wall time per window = set-up + "
            "cost per ps × length, both taken as independent of the length), not a measurement. "
            "It holds for the way this run used its Contexts (%s)%s."
            % (c["context_use"] or "not recorded in this file", cache)
        )
        if model:
            # 有模型时两种用法都画了线：实线是这次运行的用法，虚线是没有跑过的另一种。
            # With the model both modes have their lines: solid for the mode of this run, dashed
            # for the other one, which was not run.
            text = (
                "Model panel: a linear extrapolation from this run, not a measurement (one-off "
                "cost, overhead and cost per ps taken as independent of the window length; "
                "straight lines look curved on log axes). Solid = this run's use of Contexts "
                "(%s)%s; dashed = the other mode."
                % (c["context_use"] or "not recorded in this file", cache)
            )
        per_window = c["context_use"] == "one Context per window"
        if c["reason"] == "crossover" and c["break_even_total"] and per_window:
            text += (
                " With one Context serving all windows the same quotient reads as %s ps of total "
                "sampling." % _count(c["break_even_total"])
            )
        other = _other_mode(model, " per window")
        if other:
            # 另一种用法没有跑过：同一组数换一种摊法算出来的，也是外推。
            # The other mode was not run: the same numbers shared out differently, an
            # extrapolation as well.
            text += " %s%s (the same numbers; that mode was not run)." % (
                other[0].upper(),
                other[1:],
            )
        notes.append(text)
    excludes = _dig(data, "comparison", "excludes")
    if c["with_setup"] and excludes and not model:
        notes.append('"Sampling + set-up" excludes: %s.' % _clip(excludes, 120))
    reference = _dict(_dig(data, "comparison", "plain_md_npt_speedup_reference"))
    rejected = _dig(data, "comparison", "plain_md_reference_rejected")
    if _pos(reference.get("speedup")):
        where = "%s, %s atoms" % (
            reference.get("system", "system not recorded"),
            _count(_num(reference.get("n_atoms")) or 0),
        )
        notes.append(
            "For scale: plain MD on this machine (demo2, NPT, %s) gave ON / OFF = %s."
            % (where, _times(reference["speedup"]))
        )
    elif rejected:
        notes.append("No plain-MD reference from demo2: %s." % _clip(rejected, 120))
    clocks = [_num(_dig(engines, key, "clock_mhz_p50_median")) for key in ARMS]
    if clocks[0] and clocks[1]:
        ratio = _pos(_dig(data, "comparison", "clock_ratio_on_over_off")) or clocks[1] / clocks[0]
        notes.append(
            "GPU clock p50, median over the windows: OFF %s MHz, ON %s MHz (ON / OFF %s)."
            % (_count(clocks[0]), _count(clocks[1]), _fmt(ratio))
        )
    notes.append(
        "Uncertainties are MBAR standard errors (1σ) from decorrelated samples. Convergence: "
        "forward uses the first share of every window's samples, reverse the last share; both "
        "meet at 100 %."
    )
    return notes


def _draw_dg(
    axes: Sequence[Axes],
    t: Theme,
    data: Json,
    reference: tuple[float, str] | None = None,
    hollow: Sequence[str] | None = None,
) -> str:
    """自由能：上面是 OFF、ON 的 dG ± 1σ，下面是差值（粗线 ±1σ，细线 ±2σ）；两个横轴的比例尺相同。
    The free energy: OFF and ON with ±1σ on top, their difference below (thick ±1σ, thin ±2σ);
    both x-axes have the same scale. reference: (value, label) of a reference value drawn as a
    dashed line in the upper axes, the experimental value in the binding figure; the x-range
    then includes it. hollow: the arms whose value is flagged; None reads it off the data (ON
    when the Hamiltonian check failed).

    被标记的值画成空心，数值用次要的颜色并跟着 flagged 这个词；只要有一条路径被标记，差值的点也是
    空心的。为什么分成两个坐标系：dG 和"ON 减 OFF"是两种量，差值要对着 0 和它自己的误差来读，所以
    单独占一根轴。两根轴每英寸表示的 kcal/mol 相同，所以误差棒的长度可以直接比较。
    A flagged value is drawn hollow, with its number in secondary ink followed by the word
    flagged; the dot of the difference is hollow as soon as one arm is flagged. Why two axes: dG
    and ON minus OFF are two kinds of quantity, and the difference is read against zero and its
    own error, so it gets an axis of its own. Both axes show the same kcal/mol per inch, so the
    lengths of the error bars compare directly."""
    ax, ax_diff = axes
    engines = _dict(data.get("engines"))
    c = _fep_comparison(data)
    # 哈密顿量检查没过时，副标题只说这一件事：单独截出这个子图也看得到。
    # With a failed Hamiltonian check the sub-title says that and nothing else, so that the
    # warning travels with this panel when it is cropped out of the figure.
    failed = data.get("hamiltonian_check_ok") is False
    distrust = "Hamiltonian check FAILED: do not trust the ON ΔG" if failed else ""
    suspect = set(hollow) if hollow is not None else ({"on"} if failed else set())
    d, d_sigma = c["difference"], c["sigma"] or 0.0
    values = {
        k: (_num(_dig(engines, k, "dg_kcal_mol")), _pos(_dig(engines, k, "ddg_kcal_mol")))
        for k in ARMS
    }
    edges = [
        x for dg, s in values.values() if dg is not None for x in (dg - (s or 0.0), dg + (s or 0.0))
    ]
    if not edges:  # 两条路径都没有 dG：不画空的坐标轴 / no dG from either arm: no empty axes
        ax_diff.set_axis_off()
        _blank(ax, t, "No free energy in this result: neither arm has an MBAR estimate.")
        return distrust
    if reference:  # 参照值也要落在横轴范围里 / the reference value has to lie inside the x-range
        edges.append(reference[0])
    diff_edges = [0.0] if d is None else [0.0, d - 2.0 * d_sigma, d + 2.0 * d_sigma]
    widest = max(max(edges) - min(edges) if edges else 0.0, max(diff_edges) - min(diff_edges), 0.3)
    half = 0.5 * 1.45 * widest
    centre = 0.5 * (max(edges) + min(edges)) if edges else 0.0
    centre_diff = 0.5 * (max(diff_edges) + min(diff_edges))
    label = dict(ha="center", va="bottom", fontsize=9.5, path_effects=_halo(t))
    quiet = dict(xycoords=("axes fraction", "data"), ha="center", va="center")

    def tone(flagged: bool) -> Json:
        """数值标签的颜色：被标记的用次要的颜色。 / The ink of a value label: secondary when
        flagged."""
        return dict(label, color=t["text2"] if flagged else t["text"])

    _style(ax, t, grid="x", spine="bottom")
    ax.set_xlim(centre - half, centre + half)
    ax.set_ylim(1.55, -0.6)
    ax.set_yticks([0, 1], ["OFF", "ON"], fontsize=9.5, color=t["text"])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for row, key in enumerate(ARMS):
        dg, sigma = values[key]
        if dg is None:
            word = "no MBAR estimate" if key in engines else "arm not available"
            _placeholder(ax, t, word, (0.5, row), (0, 0), **quiet)
            continue
        flagged = key in suspect
        if sigma:
            ax.plot([dg - sigma, dg + sigma], [row, row], color=t[key], lw=2.6, zorder=3)
        ax.plot([dg], [row], zorder=5, **_marker(t, t[key], 10.0, hollow=flagged))
        text = "%s ± %s" % (_fmt(dg), _fmt(sigma, ".2f", "σ n/a"))
        _note(ax, text + ("  flagged" if flagged else ""), (dg, row), (0, 8), **tone(flagged))
    if reference:
        # 参照值：一条虚线（不是网格），名字写在坐标系上沿的外面，那里没有别的东西。
        # The reference value: a dashed line (not a grid line), named just above the top of the
        # axes, where nothing else is.
        ax.plot([reference[0]] * 2, [1.55, -0.6], color=t["muted"], lw=1.3, ls=REF_DASH, zorder=2)
        look = dict(ha="center", va="bottom", fontsize=F_NOTE, color=t["text2"])
        _note(ax, reference[1], (reference[0], -0.6), (0, 2), **look)

    _style(ax_diff, t, grid="x", spine="bottom")
    ax_diff.set_xlim(centre_diff - half, centre_diff + half)
    ax_diff.set_ylim(0.6, -0.75)
    ax_diff.set_yticks([0], ["ON − OFF"], fontsize=9.5, color=t["text"])
    ax_diff.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_diff.set_xlabel("kcal/mol (both axes: same scale)", fontsize=F_SMALL, labelpad=5)
    # 零线只画到圆点的高度：再往上是数值标签的位置。
    # The zero line stops at the height of the dot: the value label sits above it.
    ax_diff.plot([0.0, 0.0], [0.6, -0.12], color=t["muted"], lw=1.0, zorder=2)
    if d is None:
        _placeholder(ax_diff, t, "needs both arms", (0.5, 0), (0, 0), **quiet)
        return distrust or "MBAR ± 1σ; no difference: it needs both arms"
    flagged = bool(suspect)
    tail = "  flagged" if flagged else ""
    if c["sigma"]:
        ax_diff.plot([d - 2 * d_sigma, d + 2 * d_sigma], [0, 0], color=t["text2"], lw=1.4, zorder=3)
        ax_diff.plot([d - d_sigma, d + d_sigma], [0, 0], color=t["text2"], lw=4.5, zorder=4)
    ax_diff.plot([d], [0], zorder=5, **_marker(t, t["text"], 10.0, hollow=flagged))
    if not c["sigma"]:
        _note(ax_diff, "%s  (σ n/a)%s" % (_fmt(d, "+.2f"), tail), (d, 0), (0, 9), **tone(flagged))
        return distrust or "MBAR ± 1σ; difference without σ (one is missing)"
    z = abs(d) / d_sigma
    text = "%s ± %s  (%.1fσ)%s" % (_fmt(d, "+.2f"), _fmt(d_sigma), z, tail)
    _note(ax_diff, text, (d, 0), (0, 9), **tone(flagged))
    verdict = "within" if z <= 2.0 else "OUTSIDE"
    text = "MBAR ± 1σ; difference %s 2σ (thick ±1σ, thin ±2σ)" % verdict
    return distrust or text


def _draw_profile(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """沿 lambda 的自由能曲线（从状态 0 累积到状态 k），带 ±1σ 的色带；下面一条窄的坐标系是每个 lambda
    上的 ON 减 OFF 和它的 ±1σ（两条路径的误差按平方和开根号合成）。
    The free-energy profile along lambda (cumulative from state 0 to state k) with a ±1σ band;
    the narrow axes below show ON minus OFF at every lambda with its ±1σ (the errors of the two
    arms added in quadrature).

    为什么要下面那一条：曲线和"ON 减 OFF"是两种量，差值要对着 0 和它自己的 ±1σ 来读；单独画，才
    看得出它有没有离开零、在哪个 lambda 上、离开多少个 σ。差值是导出量，用文字色。
    Why the strip: the profile and ON minus OFF are two kinds of quantity, and the difference is
    read against zero and its own ±1σ; drawn on its own, it shows whether it leaves zero, at
    which lambda and by how many σ. The difference is a derived quantity and wears text ink."""
    ax, ax_delta = axes
    engines = _dict(data.get("engines"))
    missing: list[str] = []
    curves: dict[str, tuple[list[float], list[float], list[float]]] = {}
    _style(ax, t, grid="y", spine="bottom")
    for key in ARMS:
        profile = [
            row for row in _list(_dig(engines, key, "free_energy_profile")) if isinstance(row, dict)
        ]
        xs, ys, es = (
            [_nan(row.get(name)) for row in profile]
            for name in ("lambda", "dg_kcal_mol", "ddg_kcal_mol")
        )
        if not any(math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys, strict=False)):
            if key in engines:
                missing.append(ARM_SHORT[key])
            continue
        curves[key] = (xs, ys, es)
        lower, upper = (
            [y - e for y, e in zip(ys, es, strict=False)],
            [y + e for y, e in zip(ys, es, strict=False)],
        )
        ax.fill_between(xs, lower, upper, color=t[key], alpha=0.17, lw=0, zorder=2)
        ax.plot(xs, ys, color=t[key], lw=2.0, zorder=3 + ARMS.index(key), **_marker(t, t[key], 6.5))
    if not curves:
        ax_delta.set_axis_off()
        _blank(
            ax,
            t,
            "No free-energy profile in this result (it needs an MBAR estimate with overlapping "
            "neighbouring windows).",
        )
        return ""
    ax.axhline(0.0, color=t["axis"], lw=0.9, zorder=1)
    ax.margins(x=0.04, y=0.12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    xlabel = "λ  (0 = state A, 1 = state B)"
    tail = "; no profile for " + " and ".join(missing) if missing else ""
    # 差值只有在两条路径的曲线取在同一组 lambda 上时才画。
    # The difference is drawn only when both arms have their profile at the same lambdas.
    same = len(curves) == 2 and len(curves["off"][0]) == len(curves["on"][0])
    same = same and all(
        math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-9
        for a, b in zip(curves["off"][0], curves["on"][0], strict=False)
    )
    if not same:
        _blank(ax_delta, t, "ON − OFF along λ needs the profile of both arms.")
        ax.set_xlabel(xlabel, fontsize=F_SMALL, labelpad=5)
        return "cumulative ΔG from λ = 0, band = ±1σ" + tail
    ax.tick_params(labelbottom=False)
    _style(ax_delta, t, grid="y", spine="bottom")
    (xs, off, off_e), (_, on, on_e) = curves["off"], curves["on"]
    diff = [b - a for a, b in zip(off, on, strict=False)]
    sigma = [
        math.hypot(a, b) if math.isfinite(a) and math.isfinite(b) else 0.0
        for a, b in zip(off_e, on_e, strict=False)
    ]
    lower = [d - s for d, s in zip(diff, sigma, strict=False)]
    upper = [d + s for d, s in zip(diff, sigma, strict=False)]
    ax_delta.axhline(0.0, color=t["muted"], lw=1.0, zorder=2)
    ax_delta.fill_between(xs, lower, upper, color=t["text2"], alpha=0.22, lw=0, zorder=2)
    ax_delta.plot(xs, diff, color=t["text"], lw=1.4, zorder=4, **_marker(t, t["text"], 5.5))
    finite = [v for v in (*lower, *upper, 0.0) if math.isfinite(v)]
    reach = max(max(finite) - min(finite), 0.02)
    ax_delta.set_ylim(min(finite) - 0.14 * reach, max(finite) + 0.14 * reach)
    ax_delta.set_xlim(ax.get_xlim())
    ax_delta.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax_delta.set_ylabel("ON − OFF", fontsize=F_SMALL, labelpad=4)
    ax_delta.set_xlabel(xlabel, fontsize=F_SMALL, labelpad=5)
    return "cumulative ΔG from λ = 0; below: ON − OFF; bands = ±1σ"


def _draw_windows(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """每个 lambda 窗口的动力学：上面是速度（ns/day，纵轴从 0 开始），下面是 ON / OFF 的比值。
    The dynamics of every lambda window: throughput on top (ns/day, the y-axis starts at zero)
    and the ratio ON / OFF below.

    上图：点 = 这个窗口的速度，细竖线 = 计时片段的 p05 到 p95，空心 = 受干扰或约化势不是有限数的
    窗口。下图：每个窗口对的加速比，横线 = 中位数，色带 = 最小到最大；空心 = 没进对比的窗口对。
    比值是导出量，用文字色。
    Top: dot = the throughput of the window, thin vertical line = p05 to p95 of its timed chunks,
    hollow = a window that was disturbed or whose reduced potentials are not finite. Bottom: the
    speedup of every window pair, with the median as a line and min to max as a band; hollow = a
    pair left out of the comparison. The ratio is a derived quantity and wears text ink."""
    ax, ax_ratio = axes
    engines = _fep_arms(data)
    c = _fep_comparison(data, engines)
    step_fs = _pos(data.get("timestep_fs"))
    medians: dict[str, float] = {}
    top, lowest, banded = 0.0, math.inf, False
    reaches: list[float] = []  # 每条细竖线从点伸出多远（ns/day） / how far each whisker reaches
    first_hollow: tuple[float, float] | None = None
    curves: list[tuple[list[float], list[float]]] = []
    lambdas: dict[int, float] = {}
    _style(ax, t, grid="y", spine="bottom")
    for key in ARMS:
        points = []
        for index, window in enumerate(_windows(engines.get(key))):
            x, y = _num(window.get("lambda")), _pos(window.get("ns_per_day"))
            y = y or _pos(window.get("ns_per_day_p50"))
            if x is None or y is None:
                continue
            lambdas[index] = x
            fast, slow = (
                _pos(window.get("dynamics_ms_per_step_" + name)) for name in ("p05", "p95")
            )
            # ns/day = 步长 (fs) x 86.4 / 每步毫秒数 / ns/day = time step (fs) x 86.4 / ms per step
            band = (
                (step_fs * 86.4 / slow, step_fs * 86.4 / fast)
                if step_fs and fast and slow
                else None
            )
            points.append((x, y, _window_ok(window), band))
        if not points:
            continue
        clean = [y for _, y, ok, _ in points if ok] or [y for _, y, _, _ in points]
        medians[key] = _median(clean) or 0.0
        top = max(top, max(max(y, band[1] if band else y) for _, y, _, band in points))
        lowest = min(lowest, min(min(y, band[0] if band else y) for _, y, _, band in points))
        banded = banded or any(band for _, _, _, band in points)
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        ax.plot(xs, ys, color=t[key], lw=2.0, zorder=3 + ARMS.index(key))
        for x, y, ok, band in points:
            if band:
                # 细竖线两端带小横帽：线比标记短时，至少横帽露在标记外面。
                # The thin vertical line ends in small caps: where it is shorter than the marker,
                # the caps at least show beside it.
                whisker = dict(color=t[key], lw=1.0, zorder=3, solid_capstyle="butt")
                ax.plot([x, x], band, marker="_", ms=5.0, mew=1.0, **whisker)
                reaches.append(max(band[1] - y, y - band[0]))
            ax.plot([x], [y], zorder=5 + ARMS.index(key), **_marker(t, t[key], 7.5, hollow=not ok))
            if not ok and first_hollow is None:
                first_hollow = (x, y)
        curves.append((xs, ys))
        if _dig(engines, key, "partial"):
            # 写在最后一个点的下方：点在右半边时往左写，这样不会伸出坐标系。
            # Written below the last point, towards the left when that point lies in the right
            # half, so that the words cannot reach out of the axes.
            every = [x for x in (_num(v) for v in _list(data.get("lambdas"))) if x is not None]
            middle = 0.5 * (min(every) + max(every)) if every else xs[-1] + 1.0
            side, shift = ("right", -8) if xs[-1] > middle else ("left", 8)
            word = "%s: %d windows so far" % (ARM_SHORT[key], len(points))
            _placeholder(ax, t, word, (xs[-1], ys[-1]), (shift, -8), ha=side, va="top")
    if not medians:
        ax_ratio.set_axis_off()
        _blank(ax, t, "No window timing in this result.")
        return ""
    ax.set_ylim(0.0, top * 1.14)
    span = [x for x in (_num(v) for v in _list(data.get("lambdas"))) if x is not None]
    span = span or list(lambdas.values())
    pad = 0.04 * (max(span) - min(span) or 1.0)
    for axis in (ax, ax_ratio):
        axis.set_xlim(min(span) - pad, max(span) + pad)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(_plain))
    ax.set_ylabel("ns/day", fontsize=F_SMALL, labelpad=4)
    if banded and lowest > 0.25 * top:
        # 细竖线是什么，写在零线上方的空处（两条线都远在它之上时才写，那里才是空的）。
        # What the thin vertical lines are is written in the free space above the zero line
        # (only while both lines lie far above it, which is what keeps that space free).
        look = dict(fontsize=F_NOTE, color=t["text2"], ha="left", va="bottom")
        # 所有的细竖线都比标记短时直说：读图的人不用去找看不见的线。
        # When every whisker is shorter than its marker the panel says so, and the reader need
        # not look for lines that cannot be seen.
        radius = 0.5 * 7.5 * (top * 1.14) / _axes_size_pt(ax)[1]
        text = "capped thin bars: p05 to p95 of the timed chunks"
        if reaches and max(reaches) <= radius:
            text = "p05 to p95 of the timed chunks: within the markers"
        _note(ax, text, (0.0, 0.0), (4, 4), xycoords="axes fraction", **look)
    parts = ", ".join("%s %s" % (ARM_SHORT[k], _count(v)) for k, v in medians.items())
    if first_hollow is not None:
        # 第一个空心点旁边写明空心的意思；六个候选位置里取不压两条线的那一个。
        # What hollow means is written next to the first hollow point, at whichever of six
        # candidate positions covers neither line.
        to_px = ax.transData.transform
        obstacles = []
        for xs, ys in curves:
            for k in range(len(xs) - 1):
                for f in np.linspace(0.0, 1.0, 16):
                    point = (xs[k] + f * (xs[k + 1] - xs[k]), ys[k] + f * (ys[k + 1] - ys[k]))
                    obstacles.append(tuple(to_px(point)))
        spots = [
            (first_hollow, (7, -6), "left", "top"),
            (first_hollow, (7, 6), "left", "bottom"),
            (first_hollow, (-7, -6), "right", "top"),
            (first_hollow, (-7, 6), "right", "bottom"),
            (first_hollow, (0, -16), "center", "top"),
            (first_hollow, (0, 16), "center", "bottom"),
        ]
        look = dict(fontsize=F_NOTE, color=t["text2"], path_effects=_halo(t), zorder=8)
        _best_spot(ax, "hollow = disturbed", spots, obstacles, **look)

    ratios = {**c["per_window"], **c["excluded_ratios"]}
    ratios = {i: r for i, r in ratios.items() if i in lambdas and r}
    if not ratios:
        _blank(ax_ratio, t, "ON / OFF per window needs both arms.")
        ax.set_xlabel("λ window", fontsize=F_SMALL, labelpad=5)
        return "median of the windows: %s ns/day" % parts
    ax.tick_params(labelbottom=False)
    _style(ax_ratio, t, grid="y", spine="bottom")
    ink = t["text"]
    if c["min"] and c["max"]:
        ax_ratio.axhspan(c["min"], c["max"], color=ink, alpha=0.10, lw=0, zorder=1)
    if c["median"]:
        ax_ratio.axhline(c["median"], color=ink, lw=1.2, zorder=2)
    # 纵轴的范围由进了对比的窗口对决定；被排除的窗口对如果落在外面，画成边上的空心三角形
    # （被排除的窗口对不参与对比，也就不该由它来定其余各点的纵轴范围）。
    # The y-range is set by the pairs that entered the comparison; an excluded pair that falls
    # outside is drawn as a hollow triangle at the edge (a pair that is left out of the
    # comparison should not set the y-range for the pairs that are in it).
    scale = list(c["per_window"].values()) or list(ratios.values())
    low, high = min(scale), max(scale)
    room = max(0.22 * (high - low), 0.03 * high)
    low, high = low - room, high + room
    for index, ratio in sorted(ratios.items()):
        flagged = index in c["excluded"] or c["tainted"]
        marker = _marker(t, ink, 7.5, hollow=flagged)
        if not low <= ratio <= high:
            marker.update(marker="^" if ratio > high else "v", clip_on=False)
            ratio = high if ratio > high else low
        ax_ratio.plot([lambdas[index]], [ratio], ls="none", zorder=4, **marker)
    ax_ratio.set_ylim(low, high)
    # 刻度取整齐的步长，所有标签的小数位数相同（由步长决定）：步长 0.5 时都写一位小数，步长 0.05 时
    # 都写两位。
    # Ticks at a tidy step, and every label with the same number of decimals (set by the step):
    # one decimal on every label for a step of 0.5, two for a step of 0.05.
    ticks = [v for v in MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(low, high)]
    ticks = [v for v in ticks if low <= v <= high]
    step = ticks[1] - ticks[0] if len(ticks) > 1 else high - low
    decimals = min(4, max(1, math.ceil(-math.log10(step) - 1e-9))) if step > 0.0 else 2
    if ticks:
        ax_ratio.yaxis.set_major_locator(FixedLocator(ticks))
    ax_ratio.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: "%.*fx" % (decimals, v)))
    ax_ratio.set_ylabel("ON / OFF", fontsize=F_SMALL, labelpad=4)
    ax_ratio.set_xlabel("λ window", fontsize=F_SMALL, labelpad=5)
    if not c["median"]:
        return "median of the windows: %s ns/day" % parts
    # 下图里的横线和色带是什么，写在数的后面。
    # What the line and the band of the lower axes are is written after their numbers.
    text = "median %s (line), %s–%s (band); %d of %d windows" % (
        _times(c["median"]),
        _times(c["min"]),
        _times(c["max"]),
        len(c["per_window"]),
        c["n_pairs"],
    )
    if c["unfinished"]:
        return text + " so far"
    return text + (", flagged" if c["tainted"] else "")


def _hbar(
    ax: Axes, x0: float, x1: float, y: float, height: float, colour: str, rounded: bool
) -> None:
    """一根横条：从 x0 到 x1；rounded 为真时数据端（右端）是 3 pt 的圆角，基线端始终是直角。
    One horizontal bar from x0 to x1; with rounded the data end (right) has 3 pt corners, the
    baseline end is always square."""
    if x1 <= x0:
        return
    low, high = y - height / 2.0, y + height / 2.0
    if not rounded:
        ax.add_patch(Rectangle((x0, low), x1 - x0, height, fc=colour, ec="none", zorder=3))
        return
    # 3 pt 换算成数据单位（线性坐标轴）。 / 3 pt expressed in data units (linear axes).
    (ox, oy), (px, py) = (ax.transData.inverted().transform(p) for p in ((0.0, 0.0), (1.0, 1.0)))
    scale = 3.0 * ax.figure.dpi / 72.0
    rx, ry = min(abs(px - ox) * scale, (x1 - x0) / 2.0), min(abs(py - oy) * scale, height / 2.0)
    corners = [
        (x1 - rx, low),
        (x1, low),
        (x1, low + ry),
        (x1, high - ry),
        (x1, high),
        (x1 - rx, high),
    ]
    curve = [Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3]
    path = Path(
        [(x0, low), *corners, (x0, high), (x0, low)],
        [Path.MOVETO, *curve, Path.LINETO, Path.CLOSEPOLY],
    )
    ax.add_patch(PathPatch(path, fc=colour, ec="none", zorder=3))


def _jit_dominates(parts: Json) -> bool:
    """ON 的首次使用是不是明显比 OFF 贵（至少 2 秒，并且至少是 OFF 的 5 倍；这两个阈值是本项目
    取的）。
    Whether the first use of ON is clearly dearer than that of OFF (at least 2 s and at least
    five times that of OFF; both thresholds are choices of this project).

    图例里的 "(JIT)" 和说明里关于即时编译的那句话都只在这时才写：一份数据里看不到这个差别的话，
    图不应该声称它。
    The "(JIT)" of the legend and the sentence about the just-in-time compilation in the notes
    are written in that case only: when the data of a file do not show the difference, the
    figure must not claim it."""
    first: dict[str, float | None] = {}
    for key in ARMS:
        part = _dict(parts.get(key))
        # 一个 Context 服务全部窗口时条里画的是摊下来的份额；判断用的是那一次首次使用本身。
        # With a Context shared by all windows the bar shows a share of it; the judgement uses
        # the one first use itself.
        once = _num(part.get("first_use_once"))
        first[key] = once if once is not None else _num(part.get("first_use"))
    if first["on"] is None or first["off"] is None:
        return False
    return first["on"] >= 2.0 and first["on"] >= 5.0 * first["off"]


def _wall_bars(t: Theme, parts: Json) -> dict[str, list[tuple[str, float, str]]]:
    """每条路径的堆叠条：[(阶段名, 秒, 颜色), ...]，按用户等待的先后排列；0 秒的阶段不出现。
    The stacked bar of each arm: [(phase, seconds, colour), ...] in the order the user waits for
    them; a phase of zero seconds does not appear.

    灰色的台阶 = 启动（建 Context、首次使用、预热；按 time_to_solution 的模型画时还有最淡的一段
    热身），路径自己的颜色 = 采样（深 = 动力学，浅 = 能量重算）。首次使用没有单独计时的旧文件里，它和
    预热合成一段。
    The steps of gray are the set-up (Context creation, first use, warm-up; and the thermal
    warm-up as the faintest segment when the bars follow the model of time_to_solution); the
    colour of the arm is the sampling (dark = dynamics, light = energy re-evaluation). In an older
    file without a first-use time of its own, first use and warm-up form one segment."""
    shades = t["setup"]
    bars: dict[str, list[tuple[str, float, str]]] = {}
    for key in ARMS:
        part = parts.get(key)
        if not part:
            continue
        segments: list[tuple[str, float | None, str]] = []
        segments.append(("one-off", part["one_off"], shades[2]))
        if part["setup"] is not None:
            segments.append(("Context creation", part["context"], shades[0]))
            if part["split"]:
                segments.append(("first use", part["first_use"], shades[2]))
                segments.append((part.get("rest_name") or "warm-up", part["rest"], shades[1]))
            else:
                segments.append(("first use + warm-up", part["rest"], shades[2]))
            segments.append(("thermal warm-up", part.get("thermal_inside"), t["setup_soft"]))
        segments.append(("dynamics", part["dynamics"], t[key]))
        segments.append(("re-evaluation", part["energy"], t[key + "_soft"]))
        bars[key] = [
            (name, value, colour) for name, value, colour in segments if value and value > 0.0
        ]
    return bars


def _ratio_tiles(
    ax: Axes, t: Theme, tiles: list[tuple[str, float | None, float]]
) -> list[tuple[str, float | None, float]]:
    """比值的那一排大数字：一个比值都算不出来时（只有一条路径）写一句话，返回空表，不画一排 n/a。
    The row of large ratios: when not one ratio can be formed (one arm only) a sentence is
    written and an empty list returned, instead of a row of n/a."""
    if any(value is not None for _, value, _ in tiles):
        return tiles
    look = dict(xycoords="axes fraction", ha="left", va="baseline", color=t["text2"])
    _note(ax, "No ON / OFF time ratio: a ratio needs both arms.", (0.0, 0.40), (0, 0), **look)
    return []


def _draw_wall(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """墙钟时间，按用户等待的顺序：每条路径一根堆叠横条（每个窗口的平均值），下面是各部分的比值。
    Wall time in the order the user waits for it: one stacked bar per arm (the mean per window)
    and below it the ratio of every part.

    一条路径的墙钟时间由两样东西组成：动力学，和每个窗口在它之前先付的启动时间（libcupo 的表达式
    编译器要用 CUDA 的运行时编译器 NVRTC：见 upstream/plugins/openmm/python/nv_openmm_plugin/
    _cufft_jit.py 开头的说明）。所以比值分两组给出：各个部分的，以及"只算采样"和"连启动一起算"的
    合计。
    The wall time of an arm is made of two things: the dynamics, and the set-up every window pays
    before them (libcupo's expression compiler needs NVRTC, the run-time compiler of CUDA: see
    the docstring of upstream/plugins/openmm/python/nv_openmm_plugin/_cufft_jit.py). Hence two
    groups of ratios: those of the parts, and the totals for sampling alone and with the set-up
    included."""
    ax, ax_tiles = axes
    engines = _fep_arms(data)
    c = _fep_comparison(data, engines)
    bars = _wall_bars(t, c["parts"])
    ax_tiles.set_axis_off()
    longest = max((sum(value for _, value, _ in bar) for bar in bars.values()), default=0.0)
    if longest <= 0.0:
        _blank(ax, t, "No wall-time record in this result.")
        return ""
    _style(ax, t, grid="x", spine="left")
    width_pt, height_pt = _axes_size_pt(ax)
    # 条末端的两行字：每个窗口的合计（粗体），以及这条路径所有窗口加起来用户等了多久。
    # The two lines at the end of a bar: the total per window (bold) and how long the user waited
    # for all windows of this arm.
    ends: dict[str, tuple[str, str]] = {}
    model = c["model"]
    for key, bar in bars.items():
        windows = _windows(engines.get(key))
        names = ("setup_s", "dynamics_s", "energy_s")
        waited = sum(_num(w.get(name)) or 0.0 for w in windows for name in names)
        waited += _one_off(engines.get(key)) or 0.0
        count = len(windows)
        # 有模型时用它实测的总时间（只算进入对比的窗口）：正好是这根条乘以窗口数。
        # With the model its measured total is used (the windows of the comparison only): it is
        # exactly this bar times the number of windows.
        if model and model["measured"][key + "_s"]:
            waited, count = model["measured"][key + "_s"], model["n"]
        so_far = " so far" if _dig(engines, key, "partial") else ""
        total = "%s per window" % _seconds(sum(value for _, value, _ in bar))
        ends[key] = (total, "%d windows%s: %s" % (count, so_far, _duration(waited)))
    widest = max(
        max(_text_width(ax.figure, a, 9.5, "bold"), _text_width(ax.figure, b, F_NOTE))
        for a, b in ends.values()
    )
    x_max = longest / (1.0 - min(0.45, (72.0 * widest + 18.0) / width_pt))
    x_max = _bar_axis(ax, longest, x_max, 6)
    ax.set_ylim(1.62, -0.62)
    ax.set_yticks([0, 1], ["OFF", "ON"], fontsize=9.5, color=t["text"])
    ax.set_xlabel("wall-clock seconds per λ window", fontsize=F_SMALL, labelpad=4)
    bar_h = 18.0 / height_pt * 2.24  # 条高 18 pt，不随子图高度变 / bars 18 pt thick
    gap = 1.5 / width_pt * x_max  # 相邻两段之间 1.5 pt 的背景色缝 / a 1.5 pt gap in the surface
    for row, key in enumerate(ARMS):
        bar = bars.get(key)
        if not bar:
            place = dict(xycoords=("axes fraction", "data"), va="center")
            _placeholder(ax, t, "arm not available", (0.0, row), (8, 0), **place)
            continue
        x0 = 0.0
        for i, (name, value, colour) in enumerate(bar):
            x1, last = x0 + value, i == len(bar) - 1
            left, right = x0 + (gap / 2.0 if i else 0.0), x1 - (0.0 if last else gap / 2.0)
            _hbar(ax, left, right, row, bar_h, colour, last)
            # 只有放得下（两边留出余量）才把字写在段里：先试"名字 + 数字"，再试只写数字；都放不下
            # 就不写，数值在 CSV 里，名字在图例里。
            # Text goes inside a segment only where it fits with padding on both sides: first the
            # name with the value, then the value alone; when neither fits nothing is written,
            # the value is in the CSV and the name in the legend.
            room = value / x_max * width_pt - 12.0
            for text in ("%s %s" % (name, _seconds(value)), _seconds(value)):
                if 72.0 * _text_width(ax.figure, text, F_NOTE) <= room:
                    look = dict(ha="center", va="center", fontsize=F_NOTE, color=_ink_on(colour))
                    ax.text(0.5 * (x0 + x1), row, text, zorder=5, **look)
                    break
            x0 = x1
        look = dict(ha="left", va="center", color=t["text"], bbox=_knockout(t))
        _note(ax, ends[key][0], (x0, row), (7, 6), fontsize=9.5, fontweight="bold", **look)
        _note(ax, ends[key][1], (x0, row), (7, -7), fontsize=F_NOTE, **dict(look, color=t["text2"]))

    # 图例：灰色的启动阶段各一个色块；动力学和能量重算各是一对色块（两条路径的颜色）。
    # The legend: one swatch per gray set-up phase; dynamics and energy re-evaluation are a pair
    # of swatches each (the colours of the two arms).
    present = {name for bar in bars.values() for name, _, _ in bar}
    shades = t["setup"]
    # 一个 Context 服务全部窗口时，建 Context 和首次使用画的是摊到每个窗口上的份额（副标题里写明）。
    # With a Context shared by all windows, Context creation and first use are drawn as their
    # share per window (the sub-title of the panel says so).
    shared = bool(model) and model["mode"] == "shared"
    jit = _jit_dominates(c["parts"])
    rest = ("state switch, sweeps, warm-up", "switch, sweeps, warm-up")
    if not shared:
        rest = ("first sweep, warm-up", "sweep, warm-up")
    # 每一项：(条里的名字, 图例里的写法, 放不下时用的短写法, 颜色)。
    # Each entry: (the name in the bars, its legend label, the short label for a legend that
    # does not fit, colour).
    entries = [
        ("one-off", "one-off cost of the arm ÷ its windows", "one-off ÷ windows", shades[2]),
        ("Context creation", "Context creation", "Context creation", shades[0]),
        (
            "first use",
            "first use (ON: JIT)" if jit else "first use",
            "first use (JIT)" if jit else "first use",
            shades[2],
        ),
        ("first use + warm-up", "first use + warm-up", "first use + warm-up", shades[2]),
        ("warm-up", "warm-up", "warm-up", shades[1]),
        ("sweep + warm-up", *rest, shades[1]),
        ("thermal warm-up", "thermal warm-up", "thermal warm-up", t["setup_soft"]),
    ]
    handles: list[Any] = [
        Patch(fc=colour, ec="none") for name, _, _, colour in entries if name in present
    ]
    labels = [(long, short) for name, long, short, _ in entries if name in present]
    for name, long, short, suffix in (
        ("dynamics", "dynamics", "dynamics", ""),
        ("re-evaluation", "energy re-evaluation", "re-evaluation", "_soft"),
    ):
        if name in present:
            handles.append(tuple(Patch(fc=t[key + suffix], ec="none") for key in bars))
            labels.append((long, short))
    # 图例最多比这个子图宽 0.3 英寸（右边隔 1.3 英寸就是盈亏平衡的子图和它的纵轴标签）。依次试：
    # 正常的写法、收紧间距、短写法、小一号的字、最后排成两行；用第一个放得下的。
    # The legend may be at most 0.3 in wider than this panel (1.3 in to the right the break-even
    # panel begins, with its y-axis label in between). Tried in turn: the normal labels, tighter
    # spacing, the short labels, a smaller font and at last two rows; the first that fits is used.
    renderer = ax.figure.canvas.get_renderer()
    limit = ax.get_window_extent(renderer).width + 0.30 * ax.figure.dpi
    loose = dict(handlelength=1.9, handletextpad=0.5, columnspacing=1.3)
    tight = dict(handlelength=1.3, handletextpad=0.4, columnspacing=0.9)
    one_row = len(handles)
    layouts = [
        (0, F_SMALL, loose, one_row),
        (0, F_SMALL, tight, one_row),
        (1, F_SMALL, tight, one_row),
        (1, F_NOTE, tight, one_row),
        (1, F_NOTE, tight, (one_row + 1) // 2),
    ]
    for which, size, spacing, columns in layouts:
        legend = ax.legend(
            handles, [label[which] for label in labels],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)}, loc="lower left",
            bbox_to_anchor=(0.0, 1.0), ncol=columns, frameon=False, fontsize=size,
            labelcolor=t["text2"], borderaxespad=3.0 / size, borderpad=0.0, labelspacing=0.25,
            **spacing,
        )  # fmt: skip
        if legend.get_window_extent(renderer).width <= limit:
            break

    # 比值：三个部分 | 两个合计。被标记的比值不用粗体。
    # The ratios: the three parts | the two totals. A flagged ratio is not set in bold.
    tiles = [
        ("set-up", c["setup_ratio"], 0.0),
        ("dynamics", c["dynamics"], 0.185),
        ("re-evaluation", c["energy"], 0.37),
        ("sampling alone", c["total"], 0.60),
        ("set-up + sampling" if c["model"] else "sampling + set-up", c["with_setup"], 0.80),
    ]
    place = dict(xycoords="axes fraction", ha="left")
    if c["n_pairs"]:
        caption = "ON against OFF, time ratio of each part (%d of %d window pairs)" % (
            len(c["used"]) or c["n_pairs"],
            c["n_pairs"],
        )
        if c["tainted"]:
            caption = "ON against OFF, time ratio of each part: flagged, all %d window pairs are "
            caption = caption % c["n_pairs"] + "disturbed or not finite"
        elif c["unfinished"]:
            caption = "ON against OFF, time ratio of each part: %s, %d window %s so far"
            plural = "pair" if c["n_pairs"] == 1 else "pairs"
            caption = caption % (c["unfinished"], c["n_pairs"], plural)
        text = _fit(ax.figure, caption, F_SMALL, width_pt / 72.0)
        _note(ax_tiles, text, (0.0, 0.80), (0, 0), va="baseline", color=t["text2"], **place)
        rule = dict(color=t["axis"], lw=0.8, transform=ax_tiles.transAxes, clip_on=False)
        ax_tiles.plot([0.565, 0.565], [0.04, 0.62], **rule)
    tiles = _ratio_tiles(ax_tiles, t, tiles)
    for name, value, x in tiles:
        number, word = _ratio_words(value)
        # 算不出比值时写一个小号的 n/a，不让"没有数"看起来像一个大数字。
        # Without a ratio a small n/a is written, so that "no number" does not look like a headline.
        look = dict(fontsize=17, fontweight="bold", color=t["text"])
        if value is None:
            look = dict(fontsize=12, color=t["text2"])
        elif c["tainted"] or c["unfinished"]:
            look = dict(fontsize=17, color=t["text2"])
        _note(ax_tiles, number, (x, 0.40), (0, 0), va="baseline", **look, **place)
        if word:
            shift = 72.0 * _text_width(
                ax.figure, number, look["fontsize"], look.get("fontweight", "normal")
            )
            _note(
                ax_tiles, word, (x, 0.40), (shift + 4, 0), va="baseline", color=t["text2"], **place
            )
        _note(ax_tiles, name, (x, 0.08), (0, 0), va="baseline", color=t["text2"], **place)
    n = max((part["n"] for part in c["parts"].values() if part), default=0)
    if not c["n_pairs"]:
        return (
            "mean of %d windows; gray = set-up, colour = sampling; no ratio without both arms" % n
        )
    if model:
        # 条的长度乘以窗口数就是实测的总时间；用的是哪种 Context 用法也写在这里。
        # The length of a bar times the number of windows is the measured total; how the run
        # used its Contexts is stated here as well.
        how = "one Context per window"
        if shared:
            how = "the cost of the one shared Context ÷ %d" % model["n"]
        return "mean of %d windows per arm, %s; gray = set-up, colour = sampling" % (
            model["n"],
            how,
        )
    return "mean of %d windows per arm; gray = set-up, colour = sampling" % n


def _other_mode(model: Json | None, unit: str = "") -> str:
    """同一组实测数在另一种 Context 用法下给出的结论，一句话；模型没有给出时返回 ""。unit 写在以 ps
    计的长度后面（说明里是 " per window"；图里不写，横轴已经说明了）。
    What the same measured numbers give for the other way of using Contexts, in one phrase; ""
    when the model does not say. unit is written after a length in ps (" per window" in the
    notes; nothing in the panel, whose x-axis says so already).

    那种用法这次没有跑过：demo3 只是把一次性开销换一种摊法（shared 摊到 n 个窗口上，per-window 每个
    窗口付一次），所以它和盈亏平衡点一样是外推，图里和说明里都这样标明。
    That mode was not run: demo3 only shares the one-off cost out differently (over the n windows
    with shared, once per window with per-window), so that it is an extrapolation like the
    break-even itself and is labelled as such in the panel and in the notes."""
    if not model:
        return ""
    how = "one Context per window" if model["mode"] == "shared" else "one shared Context per arm"
    reason = model["reason"]["other"]
    if reason == "crossover" and model["break_even"]["other"]:
        verdict = "break-even at %s ps%s" % (_count(model["break_even"]["other"]), unit)
    elif reason == "on_always_ahead":
        verdict = "ON always ahead"
    elif reason == "on_never_ahead":
        verdict = "ON never ahead"
    elif reason == "reverse_crossover" and model["reverse"]["other"]:
        verdict = "ON ahead only below %s ps%s" % (_count(model["reverse"]["other"]), unit)
    else:
        return ""
    return "with %s instead: %s" % (how, verdict)


def _draw_break_even(ax: Axes, t: Theme, data: Json) -> str:
    """盈亏平衡：每个窗口的墙钟时间随窗口长度的变化，每条路径一条直线（启动时间 + 每 ps 的成本 x
    长度），本次运行标在两条线上，交点处标出盈亏平衡的窗口长度。
    The break-even: wall time per window against the length of a window, one straight line per arm
    (set-up + cost per ps x length), with this run marked on both lines and the break-even length
    marked where they cross.

    直线是由本次运行的四个实测数做的线性外推，不是测量：它假设启动时间和每 ps 的成本都不随窗口长度
    变化，并且只在这次运行用 Context 的方式（每个窗口一个，或者每条路径共用一个）和 JIT 磁盘缓存的
    状态下成立；这两个条件取自数据，写在副标题和说明里。一条路径只付一次的开销（共用 Context 时）
    摊到它的窗口上、加进截距。没有交点时写明是 ON 始终领先还是始终落后。
    The lines are a linear extrapolation from the four numbers this run measured, not a
    measurement: set-up and cost per ps are taken as independent of the window length, and the
    result holds only for the way this run used its Contexts (one per window, or one shared by an
    arm) and for its state of the JIT disk cache; both conditions come from the data and are
    stated in the sub-title and in the notes. A cost an arm pays once (with a shared Context) is
    spread over its windows and added to the intercept. Without a crossing the panel says whether
    ON is always or never ahead."""
    engines = _fep_arms(data)
    c = _fep_comparison(data, engines)
    a, b, length = c["intercept"], c["rate"], c["length"]
    lines = {k: (a[k], b[k]) for k in ARMS if a[k] is not None and b[k]}
    if not lines:
        why = "it needs the set-up time and the sampling cost per ps of an arm"
        _blank(ax, t, "No break-even line in this result: %s." % why)
        return ""
    cross = (c["break_even"] or c["reverse"]) if len(lines) == 2 else None
    reach = [1.3 * length] if length else []
    if cross:
        reach.append(1.6 * cross)
    x_max = max(reach) if reach else 1000.0
    top = max(a0 + b0 * x_max for a0, b0 in lines.values())
    # 结论下面再加一行：同一组数在另一种 Context 用法下的结论。放不下一行就折成两行，两行也放不下
    # 就不写在图里（说明里总有）。
    # One more line below the verdict: what the same numbers give for the other way of using
    # Contexts. When it does not fit on one line it is broken into two, and when that does not
    # fit either it stays out of the panel (the notes always carry it).
    other = _other_mode(c["model"]) if len(lines) == 2 and not c["tainted"] else ""
    width_pt = _axes_size_pt(ax)[0]
    room = width_pt - 12.0
    if cross and cross <= x_max:
        share = cross / x_max
        room = (share if share > 0.45 else 1.0 - share) * width_pt - 12.0

    def fits(text: str) -> bool:
        """每一行都放得进 room 吗。 / Whether every line fits into room."""
        return all(72.0 * _text_width(ax.figure, row, F_SMALL) <= room for row in text.split("\n"))

    if other and not fits(other):
        other = other.replace(" instead: ", " instead:\n", 1)
        other = other if fits(other) else ""
    # 上面留给结论的标签：两三行时高出三分之一，四行时再高一些。
    # Room above for the verdict label: a third for two or three lines, more for four.
    y_max = top * (1.48 if "\n" in other else 1.34)
    _style(ax, t, grid="y", spine="bottom")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, y_max)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(_plain))
    ax.set_xlabel("production length per λ window (ps)", fontsize=F_SMALL, labelpad=5)
    ax.set_ylabel("wall-clock seconds per window", fontsize=F_SMALL, labelpad=6)
    ends = {k: a0 + b0 * x_max for k, (a0, b0) in lines.items()}
    upper = max(ends, key=lambda k: ends[k])
    to_px = ax.transData.transform
    obstacles: list[tuple[float, float]] = []
    # 两条线的右端离得太近时，把两个名字上下各挪开一点。
    # When the right ends of the two lines lie too close, the two names are moved apart a little.
    apart = abs(to_px((x_max, max(ends.values())))[1] - to_px((x_max, min(ends.values())))[1])
    nudge = 6.0 if len(lines) == 2 and apart * 72.0 / ax.figure.dpi < 11.0 else 0.0
    for key, (a0, b0) in lines.items():
        ax.plot([0.0, x_max], [a0, ends[key]], color=t[key], lw=2.0, zorder=3 + ARMS.index(key))
        obstacles += [tuple(to_px((x, a0 + b0 * x))) for x in np.linspace(0.0, x_max, 60)]
        # 线的名字写在右端、坐标系外面：那里没有别的东西，哪种数据下都不会压到线。
        # The name of a line goes at its right end, outside the axes: nothing else is there, so
        # that it cannot cover a line whatever the data are.
        look = dict(ha="left", va="center", fontsize=F_SMALL, color=t["text2"])
        _note(
            ax, ARM_SHORT[key], (x_max, ends[key]), (5, nudge if key == upper else -nudge), **look
        )
    if cross and cross <= x_max:  # 盈亏平衡的竖线也是障碍 / the break-even line is an obstacle too
        obstacles += [tuple(to_px((cross, y))) for y in np.linspace(0.0, y_max, 60)]
    if length and length <= x_max:
        heights = {k: a0 + b0 * length for k, (a0, b0) in lines.items()}
        ax.plot(
            [length, length],
            [min(heights.values()), max(heights.values())],
            color=t["muted"],
            lw=1.0,
            zorder=2,
        )
        for key, height in heights.items():
            marker = _marker(t, t[key], 9.5, hollow=c["tainted"])
            look = dict(ls="none", zorder=6 + ARMS.index(key), clip_on=False)
            ax.plot([length], [height], **look, **marker)
        # 两条线都随长度上升，所以较低那个点的右下方、较高那个点的左上方都没有线；哪一个不压
        # 盈亏平衡的竖线就用哪一个。
        # Both lines rise with the length, so no line runs right of and below the lower point nor
        # left of and above the upper one; whichever does not cover the vertical break-even line
        # is used.
        low, high = min(heights.values()), max(heights.values())
        spots = [
            ((length, low), (8, -7), "left", "top"),
            ((length, 0.5 * (low + high)), (9, 0), "left", "center"),
            ((length, high), (-8, 7), "right", "bottom"),
        ]
        # 再不行就写在较高那个点的右上方，一级一级抬高，直到越过那条上升的线。
        # Failing those, right of and above the upper point, lifted step by step until the label
        # clears the rising line.
        spots += [((length, high), (9, lift), "left", "bottom") for lift in (12, 20, 28, 38, 50)]
        look = dict(fontsize=F_NOTE, color=t["text2"], path_effects=_halo(t), zorder=7)
        text = "this run: %g ps" % round(length, 1)
        box = _best_spot(ax, text, spots, obstacles, **look).get_window_extent(
            ax.figure.canvas.get_renderer()
        )
        obstacles += [(x, y) for x in np.linspace(box.x0, box.x1, 6) for y in (box.y0, box.y1)]
    # 结论写在最上面一条：那里永远没有线（纵轴比线的最高点高出三分之一）。第一段是这次运行的结论
    # （主色），下面一段是另一种 Context 用法下的结论（次要的颜色：它没有跑过）。
    # The verdict goes into the top band: no line ever reaches it (the y-axis extends a third
    # above the highest point of the lines). First the verdict of this run (primary ink), below
    # it the one for the other way of using Contexts (secondary ink: that mode was not run).
    look = dict(va="top", fontsize=F_SMALL, color=t["text"], bbox=_knockout(t, 1.0), zorder=8)
    flagged = (
        " (flagged)" if c["tainted"] else (" (%s)" % c["unfinished"] if c["unfinished"] else "")
    )
    anchor, shift, side = (0.0, y_max), (6.0, -3.0), "left"
    if cross and cross <= x_max:
        height = lines["off"][0] + lines["off"][1] * cross
        ax.plot([cross, cross], [0.0, y_max], color=t["muted"], lw=1.3, ls=REF_DASH, zorder=2)
        ax.plot([cross], [height], ls="none", zorder=8, **_marker(t, t["text"], 8.5, shape="D"))
        text = "break-even%s: %s ps per window\nshorter: OFF ahead · longer: ON ahead"
        if c["reverse"]:  # ON 只在交点之前领先 / ON leads before the crossing only
            text = "lines cross%s at %s ps per window\nshorter: ON ahead · longer: OFF ahead"
        text = text % (flagged, _count(cross))
        side = "right" if cross > 0.45 * x_max else "left"
        anchor, shift = (cross, y_max), ((-6.0, -3.0) if side == "right" else (6.0, -3.0))
    elif len(lines) == 2:
        always = "No crossover: ON is always ahead%s\n"
        always += "(its set-up is not larger and its sampling not slower)"
        never = "No crossover: ON is never ahead%s\n"
        never += "(its set-up is not smaller and its sampling not faster)"
        words = {"on_always_ahead": always, "on_never_ahead": never}
        text = words.get(c["reason"], "No crossover inside this range%s") % flagged
    else:
        text = "%s only: a break-even needs both arms" % ARM_SHORT[next(iter(lines))]
    renderer = ax.figure.canvas.get_renderer()
    to_pt = 72.0 / ax.figure.dpi
    verdict = [_note(ax, text, anchor, shift, ha=side, linespacing=1.35, **look)]
    frame, box = ax.get_window_extent(renderer), verdict[0].get_window_extent(renderer)
    if box.x0 < frame.x0 or box.x1 > frame.x1:
        # 结论比竖线那一侧的空位宽，会伸到坐标系外面、盖住刻度：改从左边起写（底色把竖线断开）。
        # The verdict is wider than the room on that side of the vertical line and would reach
        # outside the axes, onto the tick labels: it starts at the left edge instead (its patch
        # breaks the vertical line).
        verdict[0].remove()
        anchor, shift, side = (0.0, y_max), (6.0, -3.0), "left"
        verdict = [_note(ax, text, anchor, shift, ha=side, linespacing=1.35, **look)]
    drop = 3.0 + verdict[0].get_window_extent(renderer).height * to_pt
    if other:
        below = (shift[0], -(drop + 2.5))
        second = dict(look, color=t["text2"])
        verdict.append(_note(ax, other, anchor, below, ha=side, linespacing=1.35, **second))
        drop += 2.5 + verdict[1].get_window_extent(renderer).height * to_pt
    for label in verdict:  # 结论也是公式要避开的障碍 / the verdict is an obstacle for the formula
        box = label.get_window_extent(renderer)
        obstacles += [
            (x, y) for x in np.linspace(box.x0, box.x1, 8) for y in np.linspace(box.y0, box.y1, 4)
        ]
    # 每条线的公式（启动时间 + 每 ps 的成本）放在四个角里不压线、也不压结论的那一个；上面两个角从
    # 结论的下沿往下排。
    # The formula of each line (set-up + cost per ps) goes into whichever of four corners covers
    # neither a line nor the verdict; the two upper corners start below the verdict.
    formula = "\n".join(
        "%s:  %s + %s s per ps" % (ARM_SHORT[k], _seconds(a0), _fmt(b0, ".3f"))
        for k, (a0, b0) in lines.items()
    )
    spots = [
        ((x_max, 0.0), (-6, 7), "right", "bottom"),
        ((0.0, y_max), (6, -(drop + 9.0)), "left", "top"),
        ((0.0, 0.0), (6, 7), "left", "bottom"),
        ((x_max, y_max), (-6, -(drop + 9.0)), "right", "top"),
    ]
    look = dict(fontsize=F_NOTE, color=t["text2"], linespacing=1.4, zorder=7)
    look["bbox"] = _knockout(t, 1.0)
    _best_spot(ax, formula, spots, obstacles, **look)
    disabled, enabled = ", JIT disk cache disabled", ", JIT disk cache enabled"
    cache = _either(c["cache_disabled"], disabled, enabled, "")
    use = "; " + c["context_use"] if c["context_use"] else ""
    return "linear extrapolation" + use + cache


def _span_text(seconds: float, minutes: bool = False) -> str:
    """条里写的时间。横轴是秒时：2 分钟以内用秒，更长的用 _duration 的写法。横轴是分钟时
    （minutes）：一分钟以上的都用分钟，和轴的单位一致。
    A time as written inside a bar. On an axis in seconds: seconds below two minutes, the form of
    _duration above. On an axis in minutes (minutes): minutes from one minute up, the unit of the
    axis."""
    if minutes and seconds >= 60.0:
        return "%.1f min" % (seconds / 60.0)
    return _seconds(seconds) if seconds < 120.0 else _duration(seconds)


# 条里只有轮廓、填充很淡的那一段的名字：benchmark 自己加的热身。
# The name of the segment that is drawn with a hairline outline and a very faint fill: the
# thermal warm-up the benchmark adds itself.
WARMUP_SEGMENT = "benchmark warm-up"


def _tts_warmup(c: Json, engines: Json) -> dict[str, float | None]:
    """每条路径"到拿到结果的总时间"里，benchmark 自己加的那段热身一共多少秒；没有记录、或者它放不进
    窗口的开销里时是 None。只有 c["model"] 存在时才能调用。
    The seconds of the benchmark's own thermal warm-up inside the time to solution of each arm;
    None when it is not on record or does not fit into the overhead of the windows. To be called
    only when c["model"] exists.

    取进入对比的那些窗口的 thermal_warmup_s 之和；窗口记录里没有这一项、而全部窗口都进了对比时，用
    engines[arm]["wall_thermal_warmup_s"]。为什么单独拿出来：这段不计时的动力学两路一样长，是
    benchmark 为了让两路都从"热"的 GPU 起跑而加的，用户自己跑的时候不付它；把它和别的开销画成一段，
    "采样之前占了百分之几"读起来就像是引擎的属性。
    The sum of thermal_warmup_s over the windows of the comparison; when the window records do
    not hold it and every window entered the comparison, engines[arm]["wall_thermal_warmup_s"].
    Why it is taken apart: this untimed dynamics is of equal length in both arms and is added by
    the benchmark so that both start from a loaded GPU; a user's own run does not pay it, and
    drawn as one segment with the rest of the overhead it would make the share "before
    sampling" read as a property of the engine."""
    model = c["model"]
    out: dict[str, float | None] = {}
    for key in ARMS:
        windows = _windows(engines.get(key))
        chosen = [windows[i] for i in c["used"] if i < len(windows)]
        values = [_num(w.get("thermal_warmup_s")) for w in chosen]
        warm = sum(v for v in values if v is not None) if chosen and None not in values else None
        if warm is None and windows and len(chosen) == len(windows):
            warm = _num(_dig(engines, key, "wall_thermal_warmup_s"))
        room = model["overhead"][key] * model["n"]
        fits = warm is not None and 0.0 < warm <= room * (1.0 + 1e-9) + 1e-9
        out[key] = warm if fits else None
    return out


def _tts_bars(t: Theme, c: Json, engines: Json) -> dict[str, list[tuple[str, float, str]]]:
    """按 time_to_solution 的模型，每条路径"到拿到结果"的总时间拆成的各段：[(名字, 秒, 颜色), ...]，
    按用户等待的先后排列；0 秒的段不出现。只有 c["model"] 存在时才能调用。
    The total time to solution of each arm split into its segments after the model of
    time_to_solution: [(name, seconds, colour), ...] in the order the user waits for them; a
    segment of zero seconds does not appear. To be called only when c["model"] exists.

    各段：一次性开销的三部分（建 Context、首次使用、第一遍能量重算；shared 时付一次，否则每个窗口付
    一次）、每个窗口的开销乘以窗口数、动力学、能量重算。窗口的开销里记着 benchmark 自己的热身时
    （_tts_warmup），它分成两段："overhead"（换窗口、预热、窗口自己那一遍不计时的重算）和
    "benchmark warm-up"；没有记录时是一段 "per-window overhead"。合计等于
    comparison.time_to_solution.measured 里这条路径实测的总时间。动力学和能量重算按进入对比的窗口里
    两者的比例分配模型给出的采样时间。
    The segments: the three parts of the one-off cost (Context creation, first use, first energy
    sweep; paid once with shared and once per window otherwise), the overhead of a window times
    the number of windows, the dynamics and the energy re-evaluation. When the benchmark's own
    thermal warm-up is on record inside the overhead (_tts_warmup), the overhead is two segments:
    "overhead" (state switch, warm-up steps and the window's own untimed sweep) and "benchmark
    warm-up"; without that record it is one segment, "per-window overhead". Their sum is the
    measured total of the arm in comparison.time_to_solution.measured. Dynamics and energy
    re-evaluation share the sampling time of the model in the proportion the windows of the
    comparison show."""
    model = c["model"]
    shades = t["setup"]
    n = model["n"]
    times = 1 if model["mode"] == "shared" else n
    warmup = _tts_warmup(c, engines)
    bars: dict[str, list[tuple[str, float, str]]] = {}
    for key in ARMS:
        once = model["one_off"][key]
        pieces = [
            model["parts"][key][name] for name in ("context_s", "first_use_s", "first_sweep_s")
        ]
        segments: list[tuple[str, float, str]] = []
        # 三部分加起来和一次性开销对得上（差不到 2 %）才分开画，否则画成一段。
        # The three parts are drawn apart only when they add up to the one-off cost (within
        # 2 %); otherwise the cost is one segment.
        if None not in pieces and abs(sum(pieces) - once) <= 0.02 * once + 1e-6:
            segments += [
                ("Context creation", pieces[0] * times, shades[0]),
                ("first use", pieces[1] * times, shades[2]),
                ("first sweep", pieces[2] * times, shades[1]),
            ]
        else:
            segments.append(("one-off cost", once * times, shades[2]))
        overhead = model["overhead"][key] * n
        if warmup[key]:
            segments.append(("overhead", max(0.0, overhead - warmup[key]), t["setup_soft"]))
            segments.append((WARMUP_SEGMENT, warmup[key], t["grid"]))
        else:
            segments.append(("per-window overhead", overhead, t["setup_soft"]))
        windows = _windows(engines.get(key))
        chosen = [windows[i] for i in c["used"] if i < len(windows)]
        dynamics = sum(_num(w.get("dynamics_s")) or 0.0 for w in chosen)
        energy = sum(_num(w.get("energy_s")) or 0.0 for w in chosen)
        sampling = dynamics + energy
        if model["length"]:
            sampling = model["rate"][key] * model["length"] * n
        if dynamics + energy > 0.0:
            share = dynamics / (dynamics + energy)
            dynamics, energy = sampling * share, sampling * (1.0 - share)
        else:
            dynamics, energy = sampling, 0.0
        segments += [("dynamics", dynamics, t[key]), ("re-evaluation", energy, t[key + "_soft"])]
        bars[key] = [(name, value, colour) for name, value, colour in segments if value > 0.0]
    return bars


def _segment_legend(
    ax: Axes, t: Theme, handles: Sequence[Any], labels: Sequence[tuple[str, str]], extra_in: float
) -> None:
    """堆叠条上方的图例。labels 的每一项是（正常的写法，放不下时的短写法）；图例最多比子图宽 extra_in
    英寸。依次试：正常的写法、收紧间距、短写法、小一号的字、最后排成两行；用第一个放得下的。
    The legend above stacked bars. Each entry of labels is (the normal label, the short label for
    a legend that does not fit); the legend may be at most extra_in inches wider than the panel.
    Tried in turn: the normal labels, tighter spacing, the short labels, a smaller font and at
    last two rows; the first that fits is used."""
    renderer = ax.figure.canvas.get_renderer()
    limit = ax.get_window_extent(renderer).width + extra_in * ax.figure.dpi
    loose = dict(handlelength=1.9, handletextpad=0.5, columnspacing=1.3)
    tight = dict(handlelength=1.3, handletextpad=0.4, columnspacing=0.9)
    one_row = len(handles)
    layouts = [
        (0, F_SMALL, loose, one_row),
        (0, F_SMALL, tight, one_row),
        (1, F_SMALL, tight, one_row),
        (1, F_NOTE, tight, one_row),
        (1, F_NOTE, tight, (one_row + 1) // 2),
    ]
    for which, size, spacing, columns in layouts:
        legend = ax.legend(
            list(handles), [label[which] for label in labels],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)}, loc="lower left",
            bbox_to_anchor=(0.0, 1.0), ncol=columns, frameon=False, fontsize=size,
            labelcolor=t["text2"], borderaxespad=3.0 / size, borderpad=0.0, labelspacing=0.25,
            **spacing,
        )  # fmt: skip
        if legend.get_window_extent(renderer).width <= limit:
            break


def _draw_tts(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """到拿到结果要等多久（time to solution）：每条路径一根堆叠横条，是这一支实测的总时间，按用户等待
    的顺序拆成一次性开销（建 Context、首次使用、第一遍能量重算）、每个窗口的开销、benchmark 自己的
    热身、动力学和能量重算；条末端写出实测的总时间和"采样之前占多少、其中多少是热身"，下面是各部分的
    比值和总时间之比。
    Time to solution: one stacked bar per arm, the measured total of this leg, split in the order
    the user waits for it into the one-off cost (Context creation, first use, first energy sweep),
    the per-window overhead, the benchmark's own thermal warm-up, the dynamics and the energy
    re-evaluation; at the end of the bar the measured total and the share before sampling with
    the part of it that is the warm-up, and below the ratios of the parts and of the totals.

    一条路径的动力学，和它的 Context 在第一次采样之前付的一次性开销，在这里分开画：读者才看得出
    总时间之比是由哪一部分决定的。
    文件里没有 time_to_solution 的模型时（旧格式、只有一条路径、没有干净的窗口对），退回到"每个窗口的
    平均墙钟时间"的画法（_draw_wall）。
    The dynamics of an arm and the one-off cost its Context pays before the first sample are
    drawn apart here, so that a reader sees which part decides the ratio of the totals. Without
    the model of time_to_solution in the file (an older format, one arm only, no clean window
    pair) the panel falls back to the mean wall time per window (_draw_wall)."""
    ax, ax_tiles = axes
    engines = _fep_arms(data)
    c = _fep_comparison(data, engines)
    model = c["model"]
    if not model:
        return _draw_wall(axes, t, data)
    bars = _tts_bars(t, c, engines)
    ax_tiles.set_axis_off()
    totals = {key: sum(value for _, value, _ in bar) for key, bar in bars.items()}
    longest = max(totals.values(), default=0.0)
    if longest <= 0.0:
        _blank(ax, t, "No wall-time record in this result.")
        return ""
    scale, unit = (60.0, "minutes") if longest >= 600.0 else (1.0, "seconds")
    _style(ax, t, grid="x", spine="left")
    width_pt, height_pt = _axes_size_pt(ax)
    sampling = ("dynamics", "re-evaluation")
    ends: dict[str, tuple[str, list[str]]] = {}
    for key, bar in bars.items():
        measured = model["measured"][key + "_s"]
        before = sum(value for name, value, _ in bar if name not in sampling)
        warm = sum(value for name, value, _ in bar if name == WARMUP_SEGMENT)
        lines = ["%.0f %% of it before sampling" % (100.0 * before / totals[key])]
        if warm and before:
            # 采样之前的这一份里，多少是 benchmark 自己的热身（用户不付的那一段）。
            # How much of the share before sampling is the benchmark's own warm-up, which a
            # user does not pay.
            lines = [
                "%.0f %% before sampling," % (100.0 * before / totals[key]),
                "%.0f %% of that the benchmark's GPU warm-up" % (100.0 * warm / before),
            ]
        # 条的长度应当就是实测的总时间；对不上（差 2 % 以上）时两个数都写出来。
        # The length of the bar should be the measured total; when the two differ (by more than
        # 2 %) both numbers are written.
        if measured and abs(measured - totals[key]) > 0.02 * measured:
            lines = ["segments add up to %s" % _duration(totals[key])]
        ends[key] = (_duration(measured or totals[key]), lines)
    widest = max(
        max(
            _text_width(ax.figure, bold, 9.5, "bold"),
            *[_text_width(ax.figure, line, F_NOTE) for line in lines],
        )
        for bold, lines in ends.values()
    )
    ticks = _bar_ticks(longest / scale, 6)
    x_max = max(
        longest / scale / (1.0 - min(0.45, (72.0 * widest + 18.0) / width_pt)), ticks[-1] * 1.02
    )
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(1.62, -0.62)
    ax.set_yticks([0, 1], ["OFF", "ON"], fontsize=9.5, color=t["text"])
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    ax.set_xlabel("wall-clock %s of this leg, per arm" % unit, fontsize=F_SMALL, labelpad=4)
    bar_h = 18.0 / height_pt * 2.24  # 条高 18 pt，不随子图高度变 / bars 18 pt thick
    gap = 1.5 / width_pt * x_max  # 相邻两段之间 1.5 pt 的背景色缝 / a 1.5 pt gap in the surface
    for row, key in enumerate(ARMS):
        bar = bars.get(key)
        if not bar:
            place = dict(xycoords=("axes fraction", "data"), va="center")
            _placeholder(ax, t, "arm not available", (0.0, row), (8, 0), **place)
            continue
        x0 = 0.0
        for i, (name, value, colour) in enumerate(bar):
            x1, last = x0 + value / scale, i == len(bar) - 1
            left, right = x0 + (gap / 2.0 if i else 0.0), x1 - (0.0 if last else gap / 2.0)
            _hbar(ax, left, right, row, bar_h, colour, last)
            if name == WARMUP_SEGMENT and right > left:
                # 很淡的填充加一圈细线：这一段是 benchmark 自己加的，不是引擎的开销。
                # A very faint fill inside a hairline outline: this segment is added by the
                # benchmark and is no cost of the engine.
                edge = dict(fill=False, ec=t["muted"], lw=0.7, zorder=3.2)
                ax.add_patch(Rectangle((left, row - bar_h / 2.0), right - left, bar_h, **edge))
            # 只有放得下（两边留出余量）才把字写在段里：先试"名字 + 数字"，再试只写数字；都放不下
            # 就不写，数值在 CSV 里，名字在图例里。
            # Text goes inside a segment only where it fits with padding on both sides: first the
            # name with the value, then the value alone; when neither fits nothing is written,
            # the value is in the CSV and the name in the legend.
            room = (x1 - x0) / x_max * width_pt - 12.0
            amount = _span_text(value, scale > 1.0)
            for text in ("%s %s" % (name, amount), amount):
                if 72.0 * _text_width(ax.figure, text, F_NOTE) <= room:
                    look = dict(ha="center", va="center", fontsize=F_NOTE, color=_ink_on(colour))
                    ax.text(0.5 * (x0 + x1), row, text, zorder=5, **look)
                    break
            x0 = x1
        # 条末端的字垫一块背景色：越过条末端的那条网格线在字的后面断开。
        # The words at the end of a bar lie on a patch in the surface colour: the grid line
        # beyond the end of the bar breaks behind them.
        bold, lines = ends[key]
        look = dict(ha="left", va="center", color=t["text"], bbox=_knockout(t))
        rise = 6.0 if len(lines) == 1 else 11.0
        _note(ax, bold, (x0, row), (7, rise), fontsize=9.5, fontweight="bold", **look)
        for k, line in enumerate(lines):
            drop = (-7.0 if len(lines) == 1 else 0.0) - 11.0 * k
            _note(ax, line, (x0, row), (7, drop), fontsize=F_NOTE, **dict(look, color=t["text2"]))

    # 图例：灰色的各段各一个色块；动力学和能量重算各是一对色块（两条路径的颜色）。
    # The legend: one swatch per gray segment; dynamics and energy re-evaluation are a pair of
    # swatches each (the colours of the two arms).
    present = {name for bar in bars.values() for name, _, _ in bar}
    shades = t["setup"]
    jit = _jit_dominates(c["parts"])
    entries = [
        ("Context creation", "Context creation", "Context", shades[0]),
        (
            "first use",
            "first use (ON: JIT)" if jit else "first use",
            "first use (JIT)" if jit else "first use",
            shades[2],
        ),
        ("first sweep", "first energy sweep", "first sweep", shades[1]),
        ("one-off cost", "one-off cost of the Context", "one-off cost", shades[2]),
        ("per-window overhead", "per-window overhead", "overhead", t["setup_soft"]),
        ("overhead", "overhead", "overhead", t["setup_soft"]),
        (WARMUP_SEGMENT, "benchmark warm-up (both arms)", "benchmark warm-up", t["grid"]),
    ]
    handles: list[Any] = [
        Patch(fc=colour, ec=t["muted"] if name == WARMUP_SEGMENT else "none", lw=0.7)
        for name, _, _, colour in entries
        if name in present
    ]
    labels = [(long, short) for name, long, short, _ in entries if name in present]
    for name, long, short, suffix in (
        ("dynamics", "dynamics", "dynamics", ""),
        ("re-evaluation", "energy re-evaluation", "re-evaluation", "_soft"),
    ):
        if name in present:
            handles.append(tuple(Patch(fc=t[key + suffix], ec="none") for key in bars))
            labels.append((long, short))
    _segment_legend(ax, t, handles, labels, 0.30)

    # 比值：四个部分 | 两个合计。运行没结束时不用粗体。"overhead" 的比值取条里画的那一段：分出热身时
    # 是去掉热身以后的开销，没有分出来时是模型的每窗口开销。
    # The ratios: the four parts | the two totals. Not in bold for an unfinished run. The ratio
    # called overhead is that of the segment the bars draw: the overhead without the warm-up
    # when the warm-up is drawn apart, the per-window overhead of the model otherwise.
    overall = model["measured"]["speedup"] or _ratio(totals.get("off"), totals.get("on"))
    drawn = {key: dict((name, value) for name, value, _ in bar) for key, bar in bars.items()}
    overhead = _ratio(model["overhead"]["off"], model["overhead"]["on"])
    if all(WARMUP_SEGMENT in drawn.get(key, {}) for key in ARMS):
        overhead = _ratio(drawn["off"].get("overhead"), drawn["on"].get("overhead"))
    tiles = [
        ("one-off cost", _ratio(model["one_off"]["off"], model["one_off"]["on"]), 0.0),
        ("overhead", overhead, 0.165),
        ("dynamics", c["dynamics"], 0.33),
        ("re-evaluation", c["energy"], 0.495),
        ("sampling alone", c["total"], 0.685),
        ("time to solution", overall, 0.845),
    ]
    place = dict(xycoords="axes fraction", ha="left")
    caption = "ON against OFF, time ratio of each part (%d of %d window pairs)" % (
        len(c["used"]),
        c["n_pairs"],
    )
    if c["unfinished"]:
        caption = "ON against OFF, time ratio of each part: %s" % c["unfinished"]
    tiles = _ratio_tiles(ax_tiles, t, tiles)
    if tiles:
        text = _fit(ax.figure, caption, F_SMALL, width_pt / 72.0)
        _note(ax_tiles, text, (0.0, 0.84), (0, 0), va="baseline", color=t["text2"], **place)
        rule = dict(color=t["axis"], lw=0.8, transform=ax_tiles.transAxes, clip_on=False)
        ax_tiles.plot([0.655, 0.655], [0.04, 0.70], **rule)
    for name, value, x in tiles:
        number, word = _ratio_words(value)
        # 算不出比值时写一个小号的 n/a，不让"没有数"看起来像一个大数字。
        # Without a ratio a small n/a is written, so that "no number" does not look like a headline.
        look = dict(fontsize=15, fontweight="bold", color=t["text"])
        if value is None:
            look = dict(fontsize=12, color=t["text2"])
        elif c["unfinished"]:
            look = dict(fontsize=15, color=t["text2"])
        _note(ax_tiles, number, (x, 0.50), (0, 0), va="baseline", **look, **place)
        _note(ax_tiles, word, (x, 0.30), (0, 0), va="baseline", color=t["text2"], **place)
        _note(ax_tiles, name, (x, 0.08), (0, 0), va="baseline", color=t["text"], **place)
    how = "one shared Context per arm" if model["mode"] == "shared" else "one Context per window"
    length = " × %g ps" % round(model["length"], 1) if model["length"] else ""
    return "measured: %d windows%s, %s; gray = before sampling, colour = sampling" % (
        model["n"],
        length,
        how,
    )


DURATION_TICKS = (
    1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0, 7200.0,
    4 * 3600.0, 8 * 3600.0, 86400.0, 2 * 86400.0, 5 * 86400.0, 10 * 86400.0, 30 * 86400.0,
)  # fmt: skip


def _tick_duration(value: float, _position: Any = None) -> str:
    """时间轴的刻度标签：30 s、2 min、1 h、2 d。 / A tick label of a time axis: 30 s, 2 min, 1 h,
    2 d."""
    if value < 60.0:
        return "%g s" % value
    if value < 3600.0:
        return "%g min" % (value / 60.0)
    return "%g h" % (value / 3600.0) if value < 86400.0 else "%g d" % (value / 86400.0)


def _mode_verdict(model: Json, which: str) -> str:
    """模型在一种 Context 用法下的结论（which: "own" = 这次运行的用法，"other" = 另一种），写成短语。
    The verdict of the model for one way of using Contexts (which: "own" = the mode of this run,
    "other" = the other one) as a phrase."""
    reason = model["reason"][which]
    if reason == "crossover" and model["break_even"][which]:
        return "break-even at %s ps per window" % _count(model["break_even"][which])
    if reason == "reverse_crossover" and model["reverse"][which]:
        return "ON ahead only below %s ps per window" % _count(model["reverse"][which])
    words = {"on_always_ahead": "ON ahead at any length", "on_never_ahead": "ON never ahead"}
    return words.get(reason, "no verdict on record")


def _draw_model(ax: Axes, t: Theme, data: Json) -> str:
    """time_to_solution 的模型：每条路径这一支的总时间随窗口长度的变化，两种 Context 用法各一对线
    （实线 = 这次运行的用法，虚线 = 另一种），两个盈亏平衡点都标出来，本次运行标在实线上。双对数坐标。
    The model of time_to_solution: the total time of this leg per arm against the window length,
    a pair of lines for each way of using Contexts (solid = the mode of this run, dashed = the
    other one), with both break-evens marked and this run marked on the solid lines. Log-log axes.

    模型（L 是窗口长度 ps，n 是窗口数）：
        wall(L) = one_off x (shared 时 1，否则 n) + n x (overhead + L x rate)
    这些线是由本次运行的几个实测数做的线性外推，不是测量；另一种用法这次根本没有跑。为什么用对数轴：
    两个盈亏平衡点之间差着"一次性开销摊到 n 个窗口上还是付 n 次"，一次运行的窗口长度也不必和它们在
    同一个量级上，线性轴上三者未必放得进同一张图。
    文件里没有这个模型时退回到旧的每个窗口的盈亏平衡图（_draw_break_even）。
    The model (L is the window length in ps, n the number of windows):
        wall(L) = one_off x (1 with shared, otherwise n) + n x (overhead + L x rate)
    The lines are a linear extrapolation from the few numbers this run measured, not a
    measurement; the other mode was not run at all. Why log axes: the two break-evens differ by
    whether a one-off cost is shared by n windows or paid n times, and neither has to be of the
    order of the window length of a run, so that the three may fail to fit on one linear axis.
    Without the model in the file the panel falls back to the older per-window break-even panel
    (_draw_break_even)."""
    engines = _fep_arms(data)
    c = _fep_comparison(data, engines)
    model = c["model"]
    if not model:
        return _draw_break_even(ax, t, data)
    n, length = model["n"], model["length"]
    modes = {"own": model["mode"]}
    modes["other"] = "per-window" if model["mode"] == "shared" else "shared"

    def total(arm: str, mode: str, window_ps: float) -> float:
        """模型给出的这一支的总时间（秒）。 / The total time of the leg after the model (s)."""
        times = 1 if mode == "shared" else n
        per_window = model["overhead"][arm] + window_ps * model["rate"][arm]
        return model["one_off"][arm] * times + n * per_window

    crossings = {
        which: model["break_even"][which] or model["reverse"][which] for which in ("own", "other")
    }
    marks = [value for value in (length, *crossings.values()) if value]
    x_low, x_high = min(marks, default=10.0) / 5.0, max(marks, default=1000.0) * 5.0
    if x_high / x_low < 100.0:  # 至少两个数量级 / two decades at least
        stretch = math.sqrt(100.0 / (x_high / x_low))
        x_low, x_high = x_low / stretch, x_high * stretch
    ends = [total(arm, mode, x) for arm in ARMS for mode in modes.values() for x in (x_low, x_high)]
    y_low, y_max = min(ends) / 1.6, max(ends) * 1.15
    # 上面留出四分之一的高度给图例（两种用法各一行结论）：线永远到不了那里。
    # The top quarter of the height is kept for the legend (one line of verdict for each mode):
    # no line ever reaches it.
    y_high = 10.0 ** (math.log10(y_max) + 0.26 / 0.74 * math.log10(y_max / y_low))
    _style(ax, t, grid="both", spine="bottom")
    _log_axis(ax, (x_low, x_high), _log_ticks(x_low, x_high), _plain)
    ax.set_yscale("log")
    ax.set_ylim(y_low, y_high)
    ticks = [value for value in DURATION_TICKS if y_low <= value <= y_max]
    while len(ticks) > 6:
        ticks = ticks[::2]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(_tick_duration))
    ax.set_xlabel("production length per λ window (ps, log scale)", fontsize=F_SMALL, labelpad=5)
    ax.set_ylabel("wall time of this leg, per arm (log scale)", fontsize=F_SMALL, labelpad=6)

    grid = np.geomspace(x_low, x_high, 90)
    to_px = ax.transData.transform
    obstacles: list[tuple[float, float]] = []
    looks = {"own": dict(lw=2.0, ls="-"), "other": dict(lw=1.5, ls=DASH)}
    for which in ("other", "own"):
        for arm in ARMS:
            ys = [total(arm, modes[which], x) for x in grid]
            order = 3 + ARMS.index(arm) + (2 if which == "own" else 0)
            ax.plot(grid, ys, color=t[arm], zorder=order, **looks[which])
            obstacles += [tuple(to_px(point)) for point in zip(grid, ys, strict=False)]
    # 线的名字写在实线的右端、坐标系外面；两端离得太近时上下各挪开一点。
    # The names of the lines go at the right ends of the solid lines, outside the axes; when the
    # two ends lie too close they are moved apart a little.
    right = {arm: total(arm, modes["own"], x_high) for arm in ARMS}
    upper = max(right, key=lambda arm: right[arm])
    apart = abs(to_px((x_high, right["off"]))[1] - to_px((x_high, right["on"]))[1])
    nudge = 6.0 if apart * 72.0 / ax.figure.dpi < 11.0 else 0.0
    for arm in ARMS:
        look = dict(ha="left", va="center", fontsize=F_SMALL, color=t["text2"])
        shift = (5, nudge if arm == upper else -nudge)
        _note(ax, ARM_SHORT[arm], (x_high, right[arm]), shift, **look)

    renderer = ax.figure.canvas.get_renderer()
    look = dict(fontsize=F_NOTE, color=t["text2"], path_effects=_halo(t), zorder=9)
    # 两个盈亏平衡点：菱形标在交点上，一条细虚线引到横轴，旁边写出窗口长度。
    # The two break-evens: a diamond at the crossing, a thin dashed line down to the x-axis, and
    # the window length written next to it.
    for which in ("own", "other"):
        cross = crossings[which]
        if not cross or not x_low <= cross <= x_high:
            continue
        height = total("off", modes[which], cross)
        ax.plot([cross, cross], [y_low, height], color=t["muted"], lw=1.1, ls=REF_DASH, zorder=2)
        ink = t["text"] if which == "own" else t["text2"]
        size = 8.5 if which == "own" else 7.0
        ax.plot([cross], [height], ls="none", zorder=8, **_marker(t, ink, size, shape="D"))
        obstacles += [tuple(to_px((cross, y))) for y in np.geomspace(y_low, height, 24)]
        obstacles.append(tuple(to_px((cross, height))))
    for which in ("own", "other"):
        cross = crossings[which]
        if not cross or not x_low <= cross <= x_high:
            continue
        anchor = (cross, total("off", modes[which], cross))
        spots = [
            (anchor, (8, -9), "left", "top"),
            (anchor, (-8, 9), "right", "bottom"),
            (anchor, (10, 0), "left", "center"),
            (anchor, (-10, 0), "right", "center"),
            (anchor, (0, -14), "center", "top"),
            (anchor, (0, 14), "center", "bottom"),
        ]
        text = "%s ps" % _count(cross)
        box = _best_spot(ax, text, spots, obstacles, **look).get_window_extent(renderer)
        obstacles += _box_obstacles(box)
    if length and x_low <= length <= x_high:
        heights = {arm: total(arm, modes["own"], length) for arm in ARMS}
        low, high = min(heights.values()), max(heights.values())
        # 本次运行的窗口长度：一条细实线从横轴引到两个点（实线 = 测到的，虚线 = 外推出来的交点）。
        # The window length of this run: a thin solid line from the x-axis up to the two points
        # (solid = measured, dashed = a crossing that is extrapolated).
        ax.plot([length, length], [y_low, high], color=t["muted"], lw=1.0, zorder=2)
        obstacles += [tuple(to_px((length, y))) for y in np.geomspace(y_low, high, 40)]
        for arm, height in heights.items():
            marker = _marker(t, t[arm], 9.5)
            ax.plot([length], [height], ls="none", zorder=10 + ARMS.index(arm), **marker)
            obstacles.append(tuple(to_px((length, height))))
        # 候选位置：先是两个点旁边的，再是这条线在横轴上的落脚处两侧的。曲线或盈亏平衡点的引线可能
        # 正好从点旁边的位置穿过，而落脚处的左侧或右侧总有一边是空的。
        # The candidate positions: next to the two points first, then on either side of the foot
        # of this line on the x-axis. A curve or the drop line of a break-even may run through
        # the positions next to the points, whereas one side of the foot is always free.
        middle = math.sqrt(low * high)
        spots = [
            ((length, low), (9, -9), "left", "top"),
            ((length, low), (-9, -9), "right", "top"),
            ((length, high), (-9, 9), "right", "bottom"),
            ((length, middle), (11, 0), "left", "center"),
            ((length, middle), (-11, 0), "right", "center"),
            ((length, y_low), (-7, 5), "right", "bottom"),
            ((length, y_low), (7, 5), "left", "bottom"),
        ]
        text = "this run: %g ps" % round(length, 1)
        _best_spot(ax, text, spots, obstacles, **look)

    # 图例放在上面留出的那一条里：线型的意思和这种用法下的结论写在一起。放不下时用短的写法。
    # The legend goes into the band kept free at the top: what a dash pattern means and the
    # verdict for that mode in one line. Shorter wordings are used when a line does not fit.
    names = {"shared": "one shared Context per arm", "per-window": "one Context per window"}
    short = {"shared": "shared Context", "per-window": "Context per window"}
    tags = {"own": "as run", "other": "not run"}
    wordings = [
        {k: "%s (%s): %s" % (names[modes[k]], tags[k], _mode_verdict(model, k)) for k in tags},
        {k: "%s, %s: %s" % (short[modes[k]], tags[k], _mode_verdict(model, k)) for k in tags},
        {
            k: "%s, %s: %s"
            % (short[modes[k]], tags[k], _mode_verdict(model, k).replace(" per window", ""))
            for k in tags
        },
    ]
    limit = ax.get_window_extent(renderer).width - 0.10 * ax.figure.dpi
    for wording in wordings:
        handles = [
            Line2D([], [], color=t["text2"], label=wording[which], **looks[which])
            for which in ("own", "other")
        ]
        legend = ax.legend(
            handles=handles, loc="upper left", frameon=False, fontsize=F_NOTE,
            labelcolor=t["text"], handlelength=2.4, handletextpad=0.6, borderaxespad=0.35,
            borderpad=0.0, labelspacing=0.35,
        )  # fmt: skip
        if legend.get_window_extent(renderer).width <= limit:
            break
    return "linear extrapolation from this one run, not a measurement"


HAMILTONIAN_QUANTITIES = (
    ("rel_energy_diff", "potential energy: |ΔE| / |E|"),
    ("rel_force_rmse", "forces: relative RMSE"),
    ("rel_force_diff_alchemical", "forces on the alchemical atoms: relative difference"),
)
SPLITTING_NAME = {"prolate": "Prolate", "pme": "PME"}


def _hamiltonian_series(data: Json, key: str) -> dict[str, list[tuple[float, float, bool]]]:
    """哈密顿量检查里一个量在每个 lambda 状态上的值：{分裂方式: [(lambda, 值, 是否在限值以内), ...]}。
    The values of one quantity of the Hamiltonian check at every lambda state: {splitting:
    [(lambda, value, whether it is within its limit), ...]}.

    限值取自 hamiltonian_check_limits[分裂方式][量]；文件里没有这个限值时，用那一行自己的
    within_limits（它是三个量合在一起的结论）。能量差有正负，取绝对值。
    The limit is hamiltonian_check_limits[splitting][quantity]; when the file does not hold it,
    within_limits of the row is used (which is the verdict over the three quantities together).
    The energy difference is signed, so its magnitude is taken."""
    limits = _dict(data.get("hamiltonian_check_limits"))
    series: dict[str, list[tuple[float, float, bool]]] = {}
    for method in SPLITTING_NAME:
        limit = _pos(_dig(limits, method, key))
        points = []
        for row in _list(data.get("hamiltonian_check")):
            x, value = _num(_dig(row, "lambda")), _num(_dig(row, method, key))
            value = _pos(abs(value)) if value is not None else None
            if x is None or value is None:
                continue
            inside = value <= limit if limit else _dig(row, method, "within_limits") is not False
            points.append((x, value, inside))
        if points:
            series[method] = points
    return series


def _draw_hamiltonian(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """哈密顿量检查：同一组坐标下，每个 lambda 状态上 ON 相对 OFF 的能量差、力的 RMSE、炼金原子上的力
    之差，各一个小图（对数纵轴），和各自的限值（虚线）画在一起。
    The Hamiltonian check: at one set of coordinates, the difference of ON against OFF in the
    energy, in the forces (RMSE) and in the forces on the alchemical atoms at every lambda state,
    one small panel each (log y-axis), drawn against their limits (dashed lines).

    圆 = Prolate，菱形 = PME 分裂（和 demo2 的一致性子图同一套形状，都是 ON 的绿色）；空心 = 超出限值。
    这项检查回答的是"ON 采样的是不是同一个哈密顿量"，自由能能不能信先看它。
    Circle = Prolate, diamond = PME splitting (the shapes of the agreement panels of demo2, both in
    the green of ON); hollow = outside its limit. The check answers whether ON samples the same
    Hamiltonian, which is what the free energy has to be judged by first."""
    limits = _dict(data.get("hamiltonian_check_limits"))
    sampled = str(data.get("hamiltonian_check_method") or data.get("on_method") or "").lower()
    found = False
    outside = False
    for ax, (key, name) in zip(axes, HAMILTONIAN_QUANTITIES, strict=False):
        series = _hamiltonian_series(data, key)
        place = dict(xycoords="axes fraction", ha="left", va="baseline")
        if not series:
            _blank(ax, t, "not recorded")
            _note(ax, name, (0.0, 1.0), (0, 6), color=t["text2"], **place)
            continue
        found = True
        _style(ax, t, grid="", spine="bottom")
        bounds = {m: _pos(_dig(limits, m, key)) for m in series}
        values = [v for points in series.values() for _, v, _ in points]
        values += [v for v in bounds.values() if v]
        low = math.floor(math.log10(min(values) / 2.0))
        high = math.ceil(math.log10(max(values) * 2.0))
        decades = list(range(low, high + 1))[:: 2 if high - low > 6 else 1]
        ax.set_yscale("log")
        ax.set_ylim(10.0**low, 10.0**high)
        ax.yaxis.set_major_locator(FixedLocator([10.0**d for d in decades]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _p: "$10^{%d}$" % round(math.log10(v)))
        )
        # 网格线自己画：离某条限值不到 5 % 的那条整十倍的线不画，否则它和限值的虚线叠在一起，分不清
        # 哪条是限值。
        # The grid lines are drawn here: a decade line within 5 % of a limit is left out, because
        # it would lie on the dashed line of that limit and the two could not be told apart.
        for decade in decades:
            near = any(
                abs(bound / 10.0**decade - 1.0) <= 0.05 for bound in bounds.values() if bound
            )
            if not near:
                ax.axhline(10.0**decade, color=t["grid"], linewidth=0.8, zorder=0.5)
        xs = [x for points in series.values() for x, _, _ in points]
        reach = max(xs) - min(xs) or 1.0
        # 每条限值的标签："这个量最大到多少 of 限值"，前面是这一种分裂的标记（圆 = Prolate，菱形 =
        # PME）。右边按最宽的标签留出位置：那里没有数据点。
        # The label of every limit: the largest value of the quantity "of" its limit, preceded by
        # the marker of its splitting (circle = Prolate, diamond = PME). Room is kept on the right
        # for the widest label: no data point lies there.
        texts = {
            method: "max %s of %s" % (_sci(max(v for _, v, _ in points)), _sci(bounds[method]))
            for method, points in series.items()
            if bounds[method]
        }
        widths = {m: 72.0 * _text_width(ax.figure, text, F_NOTE) for m, text in texts.items()}
        share = min(0.6, (max(widths.values(), default=0.0) + 22.0) / _axes_size_pt(ax)[0])
        x_right = max(xs) + max(0.30 * reach, 1.05 * reach * share / (1.0 - share))
        ax.set_xlim(min(xs) - 0.05 * reach, x_right)
        ticks = MaxNLocator(nbins=5).tick_values(min(xs), max(xs))
        ax.xaxis.set_major_locator(FixedLocator([v for v in ticks if min(xs) <= v <= max(xs)]))
        ax.set_xlabel("λ state", fontsize=F_SMALL, labelpad=5)
        for method, points in series.items():
            shape, size = ("o", 7.0) if method == "prolate" else ("D", 6.5)
            order = 5 if method == sampled else 4
            line = dict(color=t["on"], lw=1.2, alpha=0.55, zorder=order - 1)
            ax.plot([p[0] for p in points], [p[1] for p in points], **line)
            for x, value, inside in points:
                marker = _marker(t, t["on"], size, hollow=not inside, shape=shape)
                ax.plot([x], [value], ls="none", zorder=order, **marker)
                outside = outside or not inside
            bound = bounds[method]
            if bound:
                ax.plot(
                    [min(xs) - 0.05 * reach, x_right],
                    [bound, bound],
                    color=t["muted"],
                    lw=1.2,
                    ls=REF_DASH,
                    zorder=2,
                )
                look = dict(ha="right", va="bottom", fontsize=F_NOTE, color=t["text2"])
                spot = dict(xycoords=("axes fraction", "data"))
                _note(ax, texts[method], (1.0, bound), (-2, 2.5), **look, **spot)
                glyph = "●" if method == "prolate" else "◆"
                key_look = dict(ha="right", va="bottom", fontsize=7.5, color=t["on"])
                _note(ax, glyph, (1.0, bound), (-6.0 - widths[method], 3.0), **key_look, **spot)
        _note(ax, name, (0.0, 1.0), (0, 6), color=t["text2"], **place)
    if not found:
        for ax in list(axes)[1:]:
            ax.clear()
            ax.set_axis_off()
        _blank(axes[0], t, "No Hamiltonian check in this result.")
        return ""
    where = _num(_dig(data, "hamiltonian_check_coordinates", "lambda"))
    at = " (the coordinates of λ = %s)" % _fmt(where, "g") if where is not None else ""
    names = [
        "%s = %s%s"
        % (
            "circle" if method == "prolate" else "diamond",
            SPLITTING_NAME[method],
            ", the splitting sampled" if method == sampled else "",
        )
        for method in SPLITTING_NAME
        if any(method in _hamiltonian_series(data, key) for key, _ in HAMILTONIAN_QUANTITIES)
    ]
    text = "ON against OFF at one geometry%s; %s; dashed = limit, labelled with the largest value"
    text = text % (at, ", ".join(names)) + " of that limit"
    return text + ("; hollow = outside its limit" if outside else "")


def _draw_overlap(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """MBAR 重叠矩阵：OFF、ON 各一个小热图，共用一条单色渐变和一个色标。
    The MBAR overlap matrices: one small heatmap each for OFF and ON on one shared single-hue
    ramp with one colour bar."""
    ax_off, ax_on, ax_bar = axes
    engines = _dict(data.get("engines"))
    matrices: dict[str, np.ndarray] = {}
    for key in ARMS:
        rows = [
            [_nan(v) for v in _list(row)] for row in _list(_dig(engines, key, "overlap_matrix"))
        ]
        square = bool(rows) and all(len(row) == len(rows) for row in rows)
        if square and any(math.isfinite(v) for row in rows for v in row):
            matrices[key] = np.array(rows, dtype=float)
    if not matrices:
        ax_on.set_axis_off()
        ax_bar.set_axis_off()
        _blank(ax_off, t, "No overlap matrix in this result (MBAR gave none).")
        return ""
    # 色标的上限向上取到 0.05 的倍数，两个矩阵共用。
    # The top of the colour scale is rounded up to a multiple of 0.05 and shared by both matrices.
    top = max(float(np.nanmax(m)) for m in matrices.values())
    v_max = max(0.05, math.ceil(top * 20.0 - 1e-9) / 20.0)
    ramp = LinearSegmentedColormap.from_list("cupo_neutral", list(t["ramp"]))
    cmap = ramp.with_extremes(bad=t["surface"])
    lambdas = [x for x in (_num(v) for v in _list(data.get("lambdas"))) if x is not None]
    mesh = None
    written = False  # 有没有把相邻重叠的数写进格子里 / whether neighbour values were written
    smallest: list[str] = []
    for ax, key in zip((ax_off, ax_on), ARMS, strict=False):
        if key not in matrices:
            _blank(ax, t, "no overlap matrix" if key in engines else "arm not available")
            _arm_tag(ax, t, key)
            continue
        m = matrices[key]
        n = m.shape[0]
        edges = np.arange(n + 1) - 0.5
        _style(ax, t, grid="", spine="")
        # 格子之间留一条背景色的细缝，不给格子描边。
        # A hairline gap in the surface colour between cells; no outline around them.
        look = dict(cmap=cmap, vmin=0.0, vmax=v_max, edgecolors=t["surface"], linewidth=0.7)
        mesh = ax.pcolormesh(edges, edges, np.ma.masked_invalid(m), **look)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_aspect("equal")
        ticks = sorted({0, (n - 1) // 2, n - 1})
        names = ["%g" % lambdas[i] if len(lambdas) == n else str(i) for i in ticks]
        ax.set_xticks(ticks, names)
        left_most = key == "off" or "off" not in matrices
        ax.set_yticks(ticks, names if left_most else [])
        ax.tick_params(labelsize=F_NOTE, pad=3)
        ax.set_xlabel("λ state", fontsize=F_NOTE, labelpad=2)
        if left_most:
            ax.set_ylabel("λ state", fontsize=F_NOTE, labelpad=2)
        _arm_tag(ax, t, key)
        neighbours = [float(m[i, i + 1]) for i in range(n - 1) if math.isfinite(m[i, i + 1])]
        if neighbours:
            smallest.append("%s %.2f" % (ARM_SHORT[key], min(neighbours)))
        # 相邻状态的重叠（对角线上方的那一排）是读这张图的人要找的数：格子放得下时把它写在格子里，
        # 字的颜色按格子的深浅取白或近黑。
        # The overlap of neighbouring states (the row of cells above the diagonal) is what a
        # reader of this panel looks for: where a cell is wide enough the value is written in
        # it, in white or near-black after the shade of the cell.
        cell_pt = _axes_size_pt(ax)[0] / n
        if 72.0 * _text_width(ax.figure, ".00", 7.0) + 1.0 <= cell_pt:
            for i in range(n - 1):
                value = float(m[i, i + 1])
                if not math.isfinite(value):
                    continue
                shade = cmap(min(1.0, max(0.0, value / v_max)))
                fill = "#%02x%02x%02x" % tuple(int(round(255.0 * channel)) for channel in shade[:3])
                text = ("%.2f" % value).lstrip("0") if value < 1.0 else "1.0"
                look = dict(ha="center", va="center", fontsize=7.0, color=_ink_on(fill), zorder=4)
                ax.text(i + 1, i, text, **look)
                written = True
    bar = ax_bar.figure.colorbar(mesh, cax=ax_bar, orientation="horizontal")
    bar.outline.set_visible(False)
    steps = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, v_max)
    bar.set_ticks([v for v in steps if 0.0 <= v <= v_max * 1.001])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "%g" % round(v, 4)))
    ax_bar.tick_params(colors=t["text2"], length=0, labelsize=F_NOTE, pad=3)
    place = dict(xycoords="axes fraction", ha="right", va="center")
    _note(ax_bar, "overlap", (0.0, 0.5), (-7, 0), fontsize=F_NOTE, color=t["text2"], **place)
    if not smallest:
        return "rows and columns: λ states"
    if written:
        return "numbers = neighbour overlaps; smallest: " + ", ".join(smallest)
    return "smallest neighbour overlap: " + ", ".join(smallest)


def _draw_convergence(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """收敛曲线：OFF、ON 各一个小图；实线圆点 = 正向，虚线菱形 = 反向，色带 = 最终的 dG ± 1σ。
    Convergence: one small panel each for OFF and ON; solid line with circles = forward, dashed
    line with diamonds = reverse, band = the final dG ± 1σ.

    纵轴范围见 _convergence_view：稳健范围之外的点画在上下边上的三角形，并列在图下的说明里。
    The y-range comes from _convergence_view: a point outside the robust range is drawn as a
    triangle at the top or bottom edge and is listed in the notes below the figure."""
    engines = _dict(data.get("engines"))
    view = _convergence_view(data)
    curves, finals = view["curves"], view["finals"]
    if not curves:
        axes[1].set_axis_off()
        _blank(axes[0], t, "No convergence record in this result (it needs an MBAR estimate).")
        return ""
    low, high = view["ylim"]
    outside = False
    for ax, key in zip(axes, ARMS, strict=False):
        if key not in curves:
            _blank(ax, t, "no convergence record" if key in engines else "arm not available")
            _arm_tag(ax, t, key)
            continue
        _style(ax, t, grid="y", spine="bottom")
        curve, (final, sigma) = curves[key], finals[key]
        if final is not None:
            ax.axhspan(final - sigma, final + sigma, color=t[key], alpha=0.15, lw=0, zorder=1)
            ax.axhline(final, color=t[key], lw=1.0, zorder=2)
        bars = dict(color=t[key], ecolor=t[key], elinewidth=1.0, capsize=0)
        reverse = dict(ls=DASH, lw=1.6, zorder=3, **_marker(t, t[key], 7.0, shape="D"))
        forward = dict(ls="-", lw=2.0, zorder=4, **_marker(t, t[key], 6.5))
        for kind, look in (("reverse", reverse), ("forward", forward)):
            values = curve[kind + "_dg"]
            # 画在边上的点不带误差棒（它的误差可能比整个纵轴范围还大，那样会变成一条贯穿全图的竖线）；
            # 数值和误差写在图下的说明里。
            # A point drawn at the edge carries no error bar (its error can be larger than the
            # whole y-range and would then become a line through the whole panel); value and
            # error are in the notes.
            errors = [
                e if math.isfinite(v) and low <= v <= high and e >= 0.0 else float("nan")
                for v, e in zip(values, curve[kind + "_ddg"], strict=False)
            ]
            ax.errorbar(curve["fraction"], values, yerr=errors, **bars, **look)
            for x, value in zip(curve["fraction"], values, strict=False):
                if math.isfinite(value) and not low <= value <= high:
                    up = value > high
                    edge = dict(marker="^" if up else "v", ms=7.5, color=t[key], clip_on=False)
                    edge.update(markeredgecolor=t["surface"], markeredgewidth=1.0, zorder=6)
                    ax.plot([x], [high if up else low], ls="none", **edge)
                    outside = True
        ax.set_ylim(low, high)
        ax.set_xlim(0.04, 1.06)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0], ["25", "50", "75", "100"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlabel("% of samples used", fontsize=F_SMALL, labelpad=5)
        if key == "on" and "off" in curves:
            ax.set_yticklabels([])
        _arm_tag(ax, t, key)
    ink = t["text2"]
    handles: list[Any] = [
        Line2D([], [], color=ink, lw=2.0, label="forward", **_marker(t, ink, 6.5)),
        Line2D(
            [], [], color=ink, lw=1.6, ls=DASH, label="reverse", **_marker(t, ink, 7.0, shape="D")
        ),
        Patch(fc=ink, alpha=0.22, ec="none", label="final ΔG ± 1σ"),
    ]
    if outside:
        edge = dict(marker="^", ms=7.5, color=ink, markeredgecolor=t["surface"])
        handles.append(Line2D([], [], ls="none", label="outside the range (see notes)", **edge))
    # 这个子图没有副标题：图例放在副标题的位置，下面一行留给 OFF / ON 的小标签。
    # This panel has no sub-title: the legend takes its place and the line below it is left to
    # the OFF / ON tags.
    _panel_legend(axes[0], t, handles, raise_pt=17.0)
    return ""


def _fep_table(data: Json, engines: Json, c: Json, simulated: bool) -> list[list[Any]]:
    """demo3 图的表格视图：每个窗口一行，然后是汇总、每个窗口的平均时间、比值和盈亏平衡、自由能
    曲线和收敛曲线。
    The table view of the demo3 figure: one row per window, then the summary, the mean times per
    window, the ratios with the break-even, the free-energy profile and the convergence curves."""
    window_keys = (
        "lambda ns_per_day ns_per_day_p50 dynamics_ms_per_step_p05 dynamics_ms_per_step_p50 "
        "dynamics_ms_per_step_p95 context_s first_use_s warmup_s thermal_warmup_s first_sweep_s "
        "setup_s dynamics_s energy_s energy_ms_per_sweep n_samples n_chunks attempts"
    ).split()
    extra = [
        "disturbed",
        "finite",
        "used_in_comparison",
        "speedup_on_over_off",
        "plugin_convolution",
    ]
    table: list[list[Any]] = [["engine", "window", *window_keys, *extra, "simulated"]]
    for key in ARMS:
        for index, window in enumerate(_windows(engines.get(key))):
            row: list[Any] = [key, index, *[_num(window.get(name)) for name in window_keys]]
            for column in range(len(row) - 3, len(row)):  # 三个计数写成整数 / three counts as int
                row[column] = int(row[column]) if row[column] is not None else None
            row += [window.get("disturbed"), window.get("finite"), index in c["used"]]
            row += [c["per_window"].get(index) or c["excluded_ratios"].get(index)]
            row += [_convolution_word(window.get("plugin_convolution")) or None]
            table.append(row + [simulated])
    summary_keys = (
        "dg_kcal_mol ddg_kcal_mol wall_setup_s wall_dynamics_s wall_energy_s wall_total_s "
        "wall_total_with_setup_s ns_per_day_median min_neighbour_overlap disturbed_windows "
        "clock_mhz_p50_median temperature_c_p50_median"
    ).split()
    table += [[], ["engine", *summary_keys, "complete", "simulated"]]
    for key in ARMS:
        if key in engines:
            numbers_ = [_num(engines[key].get(name)) for name in summary_keys]
            table.append([key, *numbers_, not engines[key].get("partial"), simulated])
    # 条里的各段（每个窗口的平均值；按 time_to_solution 的模型画时，建 Context 和首次使用是一次性开销
    # 摊下来的份额，热身自成一段）。
    # The segments of the bars (means per window; when the bars follow the model of
    # time_to_solution, Context creation and first use are the shares of the one-off cost and the
    # thermal warm-up is a segment of its own).
    part_keys = ("context", "first_use", "rest", "thermal_inside", "setup", "dynamics", "energy")
    names = (
        "bar_context_s bar_first_use_s bar_warmup_and_rest_s bar_thermal_warmup_s "
        "bar_before_sampling_s bar_dynamics_s bar_energy_s windows_averaged "
        "includes_disturbed_windows follows_time_to_solution"
    ).split()
    table += [[], ["engine", *names]]
    for key in ARMS:
        part = c["parts"].get(key)
        if part:
            row = [key, *[part.get(name) for name in part_keys], part.get("n")]
            table.append([*row, part.get("flagged"), bool(c["model"])])
    # time_to_solution：demo3 的线性模型和它实测的总时间，原样抄下来（两种 Context 用法各一个平衡点）。
    # time_to_solution: the linear model of demo3 and its measured totals, copied as they are (one
    # break-even for each way of using Contexts).
    solution = _dict(_dig(data, "comparison", "time_to_solution"))
    if solution:
        names = (
            "contexts n_windows production_ps_actual one_off_s_off one_off_s_on "
            "per_window_overhead_s_off per_window_overhead_s_on sampling_s_per_ps_off "
            "sampling_s_per_ps_on"
        ).split()
        nested = (
            ("measured", ("off_s", "on_s", "speedup")),
            ("break_even_ps_per_window", ("shared", "per_window")),
            ("break_even_reason", ("shared", "per_window")),
            ("reverse_crossover_ps_per_window", ("shared", "per_window")),
        )
        header = ["time_to_solution_" + name for name in names]
        header += ["time_to_solution_%s_%s" % (a, b) for a, group in nested for b in group]
        row = [solution.get(name) for name in names]
        row += [_dig(solution, a, b) for a, group in nested for b in group]
        row.append(solution.get("void_reason"))
        scalar = (str, int, float, bool, type(None))
        table += [[], [*header, "time_to_solution_void_reason"]]
        table.append([value if isinstance(value, scalar) else str(value) for value in row])
    if c["model"]:
        # 第一排左边那两根条的各段（每条路径实测的总时间，按用户等待的顺序）。
        # The segments of the two bars of the first panel (the measured total of each arm in the
        # order the user waits for it).
        table += [[], ["engine", "time_to_solution_segment", "seconds"]]
        for key, bar in _tts_bars(THEMES["light"], c, engines).items():
            table += [[key, name, seconds] for name, seconds, _ in bar]
    ratio_names = (
        "setup_ratio_off_over_on dynamics_speedup energy_reevaluation_ratio_off_over_on "
        "sampling_speedup setup_plus_sampling_speedup setup_s_per_window_off "
        "setup_s_per_window_on sampling_s_per_ps_off sampling_s_per_ps_on production_ps_per_window "
        "break_even_ps_per_window break_even_reason on_ahead_only_below_ps_per_window "
        "break_even_ps_total_one_context context_use "
        "dynamics_speedup_per_window_median dynamics_speedup_per_window_min "
        "dynamics_speedup_per_window_max windows_used window_pairs ratios_flagged "
        "dg_on_minus_off_kcal_mol combined_sigma_kcal_mol stage simulated"
    ).split()
    table += [[], ratio_names]
    row = [c["setup_ratio"], c["dynamics"], c["energy"], c["total"], c["with_setup"]]
    # 每个窗口的启动时间：两条直线的截距，也就是条里灰色部分的合计（图里画的那个数）。
    # The set-up per window: the intercepts of the two lines, which are the gray totals of the
    # bars (the numbers the figure draws).
    lead = c["intercept"]
    row += [lead["off"], lead["on"], c["rate"]["off"], c["rate"]["on"], c["length"]]
    row += [c["break_even"], c["reason"] or None, c["reverse"], c["break_even_total"]]
    row += [c["context_use"] or None]
    row += [c["median"], c["min"], c["max"], len(c["used"]), c["n_pairs"], c["tainted"]]
    row += [c["difference"], c["sigma"], data.get("stage"), simulated]
    table.append(row)
    profile_keys = ("lambda", "dg_kcal_mol", "ddg_kcal_mol")
    table += [[], ["engine", "lambda", "profile_dg_kcal_mol", "profile_ddg_kcal_mol"]]
    for key in ARMS:
        for item in _list(_dig(engines, key, "free_energy_profile")):
            table.append([key, *[_num(_dig(item, name)) for name in profile_keys]])
    curve_keys = ("fraction", "forward_dg", "forward_ddg", "reverse_dg", "reverse_ddg")
    table += [[], ["engine", *curve_keys]]
    for key in ARMS:
        conv = _dict(_dig(engines, key, "convergence"))
        for i in range(len(_list(conv.get("fraction")))):
            table.append([key, *[_num(_dig(conv, name, i)) for name in curve_keys]])
    return table


def plot_fep(data: Json | str, out_png: str, theme: str = "light") -> str:
    """画 demo3 一支的图（契约 D 的 JSON）并返回 PNG 的路径；同时写出同名的 .svg 和 .csv。
    Draw the figure of one leg of demo3 (the JSON of contract D) and return the path of the PNG;
    an .svg and a .csv of the same name are written next to it.

    第一排（结论）：到拿到结果要等多久（每条路径实测的总时间，拆成一次性开销、每个窗口的开销、动力学、
    能量重算，以及各部分的比值），和 time_to_solution 的模型（两种 Context 用法、两个盈亏平衡点，
    线性外推）；第二排：每个窗口的速度和加速比、自由能及其差值、沿 lambda 的自由能曲线；第三排：两个
    重叠矩阵、正向/反向收敛曲线；第四排：哈密顿量检查（每个 lambda 状态上的能量和力，对着限值）。
    只有 OFF、某个窗口失败、sigma 缺失、运行没结束时，对应的子图会写明原因；文件里没有
    time_to_solution 时第一排退回到每个窗口的墙钟时间和盈亏平衡图。
    Row 1 (the finding): the time to solution (the measured total of each arm split into the
    one-off cost, the per-window overhead, the dynamics and the energy re-evaluation, with the
    ratio of every part) and the model of time_to_solution (both ways of using Contexts with
    their break-evens, a linear extrapolation); row 2: throughput and speedup per window, the free
    energy and its difference, the profile along lambda; row 3: the two overlap matrices and the
    forward / reverse convergence curves; row 4: the Hamiltonian check (energy and forces at
    every lambda state against their limits). With OFF only, a failed window, a missing sigma or
    an unfinished run the panel concerned says why; without time_to_solution in the file row 1
    falls back to the wall time per window and the per-window break-even panel."""
    t = _theme(theme)
    source = _as_data(data)
    with plt.rc_context(RC):
        env = _dict(source.get("environment"))
        simulated = bool(env.get("simulated"))
        engines = _fep_arms(source)
        comparison = _fep_comparison(source, engines)
        cv = _Canvas(t, 15.0)
        row_1, row_h, row_4 = 2.72, 2.62, 1.80
        # 两条路径都没有任何 MBAR 的结果时（运行没结束、空文件），四个自由能子图合并成一句说明，
        # 图只有两排：不留下大半张空白。
        # When neither arm has any MBAR result (an unfinished run, an empty file), the four
        # free-energy panels become one sentence and the figure has two rows: no half-empty page.
        complete = _dict(source.get("engines"))
        names = ("dg_kcal_mol", "overlap_matrix", "free_energy_profile", "convergence")
        has_mbar = any(_dig(complete, key, name) for key in ARMS for name in names)
        has_check = any(_hamiltonian_series(source, key) for key, _ in HAMILTONIAN_QUANTITIES)
        body_h = HEAD + row_1 + HEAD_COMPACT + row_h + 2.0 * (XBAND + 0.10)
        body_h += HEAD + row_h + XBAND + 0.10 if has_mbar else 0.0
        body_h += HEAD + row_4 + XBAND + 0.10 if has_check else 0.0
        notes = _fep_notes(source, engines, comparison, _convergence_view(source))
        (headline, lead), subtitle = _fep_sentences(source, simulated), _fep_subtitle(source)
        reproduce = str(_dig(source, "settings", "reproduce") or "")
        # engines 里有哪条路径就画哪条（中途停下的路径，它采完的窗口仍然画在计时的子图里）。
        # Whichever arm is in engines is drawn (the windows that an arm finished before it stopped
        # still appear in the timing panels).
        top = _frame(cv, headline, subtitle, notes, env, body_h, list(engines), reproduce, lead)
        left, right, gap = 1.05, 0.45, 0.88
        width = (cv.width - left - right - 2 * gap) / 3.0
        x1, x2, x3 = (left + i * (width + gap) for i in range(3))
        letters = iter("abcdefghijklmnopqrstuvwxyz")

        def lettered(title: str) -> str:
            """给子图标题加上字母：a、b、c ……（按画的顺序）。
            The panel title with its letter in front: a, b, c, ... (in drawing order)."""
            return "%s   %s" % (next(letters), title)

        # ---- 第一排：到拿到结果要等多久、它的模型 / row 1: time to solution and its model ----
        y = top + HEAD
        wall_w = 7.25
        ax_wall = cv.axes(x1, y, wall_w, 1.12)
        ax_tiles = cv.axes(x1, y + 1.12 + XBAND + 0.10, wall_w, row_1 - 1.12 - XBAND - 0.10 + XBAND)
        modelled = bool(comparison["model"])
        title = "Wall time per λ window, in the order the user waits for it (seconds)"
        if modelled:
            title = "Time to solution of this leg, in the order the user waits for it"
        _panel([ax_wall, ax_tiles], t, lettered(title), _draw_tts, source)
        x_even = x1 + wall_w + 1.38
        ax_even = cv.axes(x_even, y, cv.width - right - x_even, row_1)
        title = "Break-even: wall time per window against its length"
        if modelled:
            title = "Model: time to solution against window length"
        _panel(ax_even, t, lettered(title), _draw_model, source)

        # ---- 第二排：每个窗口的动力学、自由能 / row 2: dynamics per window, free energy ----
        y += row_1 + XBAND + 0.10 + HEAD_COMPACT
        ax_speed = cv.axes(x1, y, width, 1.48)
        ax_ratio = cv.axes(x1, y + 1.70, width, row_h - 1.70)
        title = lettered("Dynamics per λ window: ns/day and ON / OFF")
        _panel([ax_speed, ax_ratio], t, title, _draw_windows, source, compact=True)
        if has_mbar:
            ax_dg = cv.axes(x2, y, width, 1.36)
            ax_diff = cv.axes(x2, y + 1.98, width, row_h - 1.98)
            title = lettered("Free energy ΔG (kcal/mol)")
            _panel([ax_dg, ax_diff], t, title, _draw_dg, source, compact=True)
            ax_profile = cv.axes(x3, y, width, 1.48)
            ax_delta = cv.axes(x3, y + 1.70, width, row_h - 1.70)
            title = lettered("Free-energy profile along λ (kcal/mol)")
            _panel([ax_profile, ax_delta], t, title, _draw_profile, source, compact=True)

            # ---- 第三排：重叠矩阵、收敛 / row 3: overlap and convergence ----
            y += row_h + XBAND + 0.10 + HEAD
            side = min((width - 0.30) / 2.0, row_h - 0.70)
            ax_off, ax_on = cv.axes(x1, y, side, side), cv.axes(x1 + side + 0.30, y, side, side)
            ax_bar = cv.axes(x1 + 0.75, y + side + 0.52, 2.0 * side - 1.05, 0.10)
            title = lettered("MBAR overlap between λ states")
            _panel([ax_off, ax_on, ax_bar], t, title, _draw_overlap, source)
            half = (cv.width - right - x2 - 0.30) / 2.0
            ax_c_off = cv.axes(x2, y, half, row_h)
            ax_c_on = cv.axes(x2 + half + 0.30, y, half, row_h)
            title = lettered("Convergence of ΔG with the share of samples used (kcal/mol)")
            _panel([ax_c_off, ax_c_on], t, title, _draw_convergence, source)
        else:
            stage = _unfinished_stage(source)
            why = "the run stopped at the %s stage" % stage if stage else "no arm has an estimate"
            message = (
                "No MBAR result in this file (%s): the free energy, its profile along λ, the "
                "overlap matrices and the convergence curves are not drawn." % why
            )
            ax_none = cv.axes(x2, y, cv.width - right - x2, row_h)
            title = lettered("Free energy: nothing to draw")
            _panel(ax_none, t, title, lambda a, th: _blank(a, th, message), compact=True)

        # ---- 第四排：哈密顿量检查 / row 4: the Hamiltonian check ----
        if has_check:
            y += row_h + XBAND + 0.10 + HEAD
            between = 0.80
            third = (cv.width - left - right - 2 * between) / 3.0
            group = [cv.axes(left + i * (third + between), y, third, row_4) for i in range(3)]
            verdict = _either(source.get("hamiltonian_check_ok"), "passed", "FAILED", "not judged")
            title = "Hamiltonian check at every λ state (relative differences, log scale): %s"
            _panel(group, t, lettered(title % verdict), _draw_hamiltonian, source)

        png_path = _save(cv, out_png)
    table = _fep_table(source, engines, comparison, simulated)
    _write_csv(_csv_path(png_path, theme), table)
    return png_path


# ==============================================================================================
# 5b. demo3 的汇总：相对结合自由能 / the summary of demo3: the relative binding free energy
# ==============================================================================================
# 热力学循环的两支；汇总里的键（legs、windows、reproduce）都用这两个名字。
# The two legs of the thermodynamic cycle; the summary uses these names as keys (legs, windows,
# reproduce).


LEGS = ("complex", "solvent")
# 一个引擎在汇总里的六个数：(行名, dG 的键, sigma 的键)，最后一行是循环的结果。
# The six numbers of one engine in the summary: (row name, key of dG, key of sigma); the last row
# is the result of the cycle.
BINDING_ROWS = (
    ("complex leg", "dg_complex_kcal_mol", "dg_complex_sigma"),
    ("solvent leg", "dg_solvent_kcal_mol", "dg_solvent_sigma"),
    ("ΔΔG(bind)", "ddg_bind_kcal_mol", "ddg_bind_sigma"),
)


def _binding_engines(data: Json) -> Json:
    """汇总里有 ddG_bind 的引擎，各自的六个数（缺的是 None）。
    The engines of the summary that have a ddG_bind, each with its six numbers (None where one is
    missing)."""
    out: Json = {}
    for key in ARMS:
        record = _dict(_dig(data, "engines", key))
        values = {name: _num(record.get(name)) for row in BINDING_ROWS for name in row[1:]}
        if values["ddg_bind_kcal_mol"] is not None:
            out[key] = values
    return out


def _binding_legs(data: Json, results_dir: str | None) -> dict[str, Json]:
    """两支各自的结果 JSON（汇总的 legs 给出文件名，文件在 results_dir 里）；读不到的那一支是 {}。
    The result JSON of each leg (legs of the summary names the files, which lie in results_dir);
    {} for a leg that cannot be read."""
    out: dict[str, Json] = {}
    for leg in LEGS:
        out[leg] = {}
        name = _dig(data, "legs", leg)
        if not (results_dir and isinstance(name, str) and name):
            continue
        try:
            out[leg] = _as_data(os.path.join(results_dir, os.path.basename(name)))
        except (OSError, ValueError):
            continue
    return out


def _binding_flags(data: Json, legs: dict[str, Json]) -> list[tuple[str, str]]:
    """让这个结合自由能不能当作干净结论的事，每条是 (标题里的短写法, 说明里的整句)；没有时返回 []。
    What keeps this binding free energy from being a clean finding, each as (the short form for
    the title, the sentence for the notes); [] when there is nothing.

    三种：两支的设置不一样（汇总的 legs_differ_in）；某一支的哈密顿量检查没过（那一支 ON 的自由能不
    可信）；某一支的 JSON 还停在中途。受干扰的窗口不在其中：它们影响的是计时，计时的比值本来就只用
    干净的窗口。
    Three kinds: the legs were run with different settings (legs_differ_in of the summary); the
    Hamiltonian check of a leg failed (the ON free energy of that leg is not to be trusted); the
    JSON of a leg stopped on the way. Disturbed windows are not among them: they affect the
    timing, and the timing ratio uses clean windows only anyway."""
    flags: list[tuple[str, str]] = []
    differ = [_clip(item, 40) for item in _list(data.get("legs_differ_in"))]
    if differ:
        long = "the two legs were run with different settings (%s)" % _listed(differ, 4, ", ")
        flags.append(("the legs differ in settings", long))
    for leg in LEGS:
        record = _dict(legs.get(leg))
        if record.get("hamiltonian_check_ok") is False:
            long = "the Hamiltonian check of the %s leg FAILED, so its ON ΔG is suspect" % leg
            flags.append(("%s leg: Hamiltonian check FAILED" % leg, long))
        stage = _unfinished_stage(record)
        if stage:
            long = "the %s leg is not finished (stage: %s)" % (leg, _clip(stage, 30))
            flags.append(("%s leg not finished" % leg, long))
    return flags


# 汇总里每一行的键：两支和循环的结果（BINDING_ROWS 的顺序）。
# The key of every row of the summary: the two legs and the result of the cycle (in the order of
# BINDING_ROWS).
BINDING_KEYS = ("complex", "solvent", "cycle")


def _binding_suspect(data: Json, legs: dict[str, Json]) -> dict[str, dict[str, bool]]:
    """哪些数被标记：{引擎: {"complex": bool, "solvent": bool, "cycle": bool}}。被标记的数画成空心，
    数值后面跟着 flagged 这个词。
    Which numbers are flagged: {engine: {"complex": bool, "solvent": bool, "cycle": bool}}. A
    flagged number is drawn hollow and its value is followed by the word flagged.

    和 _binding_flags 同样的三件事，落到具体的数上：两支的设置不一样 → 两个引擎的循环结果（每一支
    自己的 ΔG 不受影响）；某一支的哈密顿量检查没过 → 那一支 ON 的 ΔG 和 ON 的循环结果；某一支没
    跑完 → 那一支两个引擎的 ΔG 和两个循环结果。
    The three things of _binding_flags, brought down to the numbers they touch: legs run with
    different settings → the cycle result of both engines (the ΔG of each leg stands on its
    own); a failed Hamiltonian check in a leg → the ON ΔG of that leg and the ON cycle result;
    an unfinished leg → the ΔG of both engines in that leg and both cycle results."""
    suspect = {key: dict.fromkeys(BINDING_KEYS, False) for key in ARMS}
    if _list(data.get("legs_differ_in")):
        for key in ARMS:
            suspect[key]["cycle"] = True
    for leg in LEGS:
        record = _dict(legs.get(leg))
        if record.get("hamiltonian_check_ok") is False:
            suspect["on"][leg] = suspect["on"]["cycle"] = True
        if _unfinished_stage(record):
            for key in ARMS:
                suspect[key][leg] = suspect[key]["cycle"] = True
    return suspect


def _binding_comparison(data: Json, engines: Json, legs: dict[str, Json] | None = None) -> Json:
    """画图用的对比：每一行（两支和循环）的 ON 减 OFF 及其合成误差、实验值、每个引擎离实验值多远
    （以它自己的标准误为单位）、墙钟时间（两支各自的和合计的）和它的比值。
    The comparison in the form the panels use: ON minus OFF with its combined error for every row
    (the two legs and the cycle), the experimental value, the distance of each engine from it in
    units of the engine's own standard error, the wall times (of each leg and in all) and their
    ratio. legs: the result JSON of each leg (_binding_legs), read for the wall time per leg.

    循环那一行优先取汇总的 comparison；两支的两行汇总里没有，由图从 engines 算（两个引擎是各自独立的
    模拟，误差按平方和开根号合成）。
    The row of the cycle comes from comparison of the summary first; the rows of the two legs are
    not in the summary and are computed by the figure from engines (the two engines are
    independent simulations, so their errors add in quadrature)."""
    given = _dict(data.get("comparison"))
    off, on = _dict(engines.get("off")), _dict(engines.get("on"))
    rows: list[Json] = []
    for key, (name, value, sigma) in zip(BINDING_KEYS, BINDING_ROWS, strict=True):
        row: Json = {"name": name, "key": key, "difference": None, "sigma": None}
        row.update(off=off.get(value), on=on.get(value))
        row.update(off_sigma=off.get(sigma), on_sigma=on.get(sigma))
        if row["off"] is not None and row["on"] is not None:
            row["difference"] = row["on"] - row["off"]
            if _pos(row["off_sigma"]) and _pos(row["on_sigma"]):
                row["sigma"] = math.hypot(row["off_sigma"], row["on_sigma"])
        rows.append(row)
    cycle = rows[-1]
    if engines.get("off") and engines.get("on"):
        stored = _num(given.get("on_minus_off_kcal_mol"))
        cycle["difference"] = cycle["difference"] if stored is None else stored
        cycle["sigma"] = _pos(given.get("on_minus_off_combined_sigma_kcal_mol")) or cycle["sigma"]
    c: Json = {"rows": rows, "difference": cycle["difference"], "sigma": cycle["sigma"]}
    c["experiment"] = _num(_dig(data, "experiment", "ddg_bind_kcal_mol"))
    # 每个引擎离实验值多远：差值，以及差值除以这个引擎自己的标准误（实验值的误差文件里没有）。
    # How far each engine is from experiment: the difference, and the difference over the
    # engine's own standard error (the error of the experimental value is not in the file).
    c["gap"] = {}
    for key in ARMS:
        if key not in engines or c["experiment"] is None:
            continue
        diff = _num(given.get(key + "_minus_experiment_kcal_mol"))
        if diff is None:
            diff = engines[key]["ddg_bind_kcal_mol"] - c["experiment"]
        z, sigma = (
            _num(given.get(key + "_minus_experiment_sigma")),
            _pos(engines[key]["ddg_bind_sigma"]),
        )
        if z is None and sigma:
            z = diff / sigma
        c["gap"][key] = {"diff": diff, "z": z, "sigma": sigma}
    c["wall"] = {key: _pos(given.get("wall_s_" + key)) for key in ARMS}
    c["leg_wall"] = {
        leg: {
            key: _pos(_dig(_dict(legs).get(leg), "engines", key, "wall_time_to_solution_s"))
            for key in ARMS
        }
        for leg in LEGS
    }
    c["speedup"] = _pos(given.get("time_to_solution_speedup"))
    c["windows"] = {leg: _dict(_dig(given, "time_to_solution_windows", leg)) for leg in LEGS}
    return c


def _binding_name(data: Json) -> str:
    """这条边的名字：靶点和两个配体，例如 "TARGET lig_a → lig_b"；没有记录的部分略去。
    The name of the edge: the target and the two ligands, "TARGET lig_a → lig_b" for example;
    whatever is not on record is left out."""
    target = _dig(data, "edge", "target")
    names = [_dig(data, "edge", key, "name") for key in ("ligand_a", "ligand_b")]
    parts = [_clip(target, 24)] if isinstance(target, str) and target else []
    if all(isinstance(name, str) and name for name in names):
        parts.append("%s → %s" % (_clip(names[0], 24), _clip(names[1], 24)))
    return " ".join(parts)


# 每个窗口不到这么长（ps）时，图里把窗口叫做"短窗口"。1 ns 是这里取的一个惯例值：实际使用的 FEP 方案
# 每个窗口采样若干纳秒。
# Below this length per window (ps) the figure calls the windows short. 1 ns is a convention
# chosen here: FEP protocols in production use sample several nanoseconds per window.
SHORT_WINDOW_PS = 1000.0


def _binding_scope(data: Json) -> tuple[str, str]:
    """这个结果的范围，两种写法：(标题里的短语, 图里的整句)。全部由汇总的 windows 块算出。
    The scope of this result in two forms: (the phrase for the title, the sentence for the figure).
    All of it is computed from the windows block of the summary.

    整句总是说明这是一条边、每一支有几个窗口、每个窗口多长，并且说它是两个引擎的比较和对实验值的
    合理性检查，不是收敛的预测。窗口短于 SHORT_WINDOW_PS 时写明"短窗口"。
    The sentence always says that this is one edge, how many windows each leg has and how long
    they are, and that it is a comparison of two engines and a plausibility check against
    experiment, not a converged prediction. Windows shorter than SHORT_WINDOW_PS are called short."""
    records = {leg: _dict(_dig(data, "windows", leg)) for leg in LEGS}
    sizes = {
        leg: (_num(record.get("n_windows")), _pos(record.get("production_ps_actual")))
        for leg, record in records.items()
    }
    known = {leg: size for leg, size in sizes.items() if size[0] and size[1]}
    purpose = (
        "a comparison of two engines and a plausibility check against experiment, not a "
        "converged prediction"
    )
    if not known:
        return "one edge", "One edge: %s" % purpose
    lengths = sorted({size[1] for size in known.values()})
    short = "short windows" if lengths[-1] < SHORT_WINDOW_PS else "windows"
    if len({size for size in known.values()}) == 1:
        n, ps = next(iter(known.values()))
        detail = "%d λ windows × %g ps per leg" % (n, round(ps, 1))
        phrase = "one edge with %g ps windows" % round(ps, 1)
    else:
        detail = ", ".join(
            "%s leg %d × %g ps" % (leg, size[0], round(size[1], 1)) for leg, size in known.items()
        )
        phrase = "one edge with %g to %g ps windows" % (round(lengths[0], 1), round(lengths[-1], 1))
    return phrase, "One edge with %s (%s): %s" % (short, detail, purpose)


def _binding_headline(data: Json, engines: Json, c: Json, flags: Sequence[tuple[str, str]]) -> str:
    """结合自由能图的标题（见 _binding_sentences）。
    The title of the binding figure (see _binding_sentences)."""
    return _binding_sentences(data, engines, c, flags)[0]


def _binding_sentences(
    data: Json, engines: Json, c: Json, flags: Sequence[tuple[str, str]]
) -> tuple[str, str]:
    """结合自由能图的 (标题, 导语)，全部由数据算出；有标记时写在标题最前面。
    (title, lead) of the binding figure, all computed from the data; flags open the title.

    标题：这是一条边、窗口多长；两个引擎的 ddG_bind 以及它们是否在 2σ 以内；实验值，以及每个引擎离它
    多少 kcal/mol（不下结论）。导语：ON 减 OFF 的数值；离实验值的距离换成"这个引擎自己的 MBAR 标准误"
    是几倍，并写明这个误差只管统计；两支合计的时间之比。为什么 kcal/mol 在前、σ 在后：窗口采得越长，
    MBAR 的误差越小，同样的距离换成 σ 反而更大，只报 σ 时窗口长度不同的两次运行没法直接比较。
    The title: that this is one edge and how long its windows are; ddG_bind of both engines and
    whether they lie within 2σ of each other; the experimental value and how many kcal/mol each
    engine lies from it (without a verdict). The lead: ON minus OFF as a number; the distance
    from experiment in units of each engine's own MBAR standard error, with the remark that this
    error covers statistics only; the ratio of the time of both legs. Why kcal/mol comes first
    and σ second: the longer the windows, the smaller the MBAR error, so that the same distance
    grows when expressed in σ, and σ alone cannot be compared between runs with windows of
    different length."""
    if bool(_dig(data, "environment", "simulated")):
        return SIMULATED_HEADLINE, ""
    if not engines:
        return "No binding free energy in this file: no engine has a free energy in both legs", ""

    def value(key: str) -> str:
        """一个引擎的 ddG_bind ± sigma。 / ddG_bind ± sigma of one engine."""
        record = engines[key]
        return "%s ± %s" % (
            _fmt(record["ddg_bind_kcal_mol"]),
            _fmt(record["ddg_bind_sigma"], ".2f", "σ n/a"),
        )

    name = _binding_name(data)
    # 标记写在最前面：标题太长被截断时，丢掉的是后半句，不是标记。
    # The flags come first: when a long title is cut, the tail is lost and not the flags.
    head = "Flagged (%s): " % _clip("; ".join(short for short, _ in flags), 110) if flags else ""
    scope = _binding_scope(data)[0]
    head += (name + ", " + scope if name else scope[0].upper() + scope[1:]) + ": ΔΔG(bind) is "
    leads: list[str] = []
    if len(engines) == 1:
        key = next(iter(engines))
        only = "stock OpenMM (OFF)" if key == "off" else "cuPotential ON"
        head += "%s kcal/mol from %s only (the other engine did not finish both legs)" % (
            value(key),
            only,
        )
    else:
        head += "%s kcal/mol with cuPotential ON and %s with OFF" % (value("on"), value("off"))
        if c["difference"] is not None and c["sigma"]:
            z = abs(c["difference"]) / c["sigma"]
            head += ", within 2σ of each other" if z <= 2.0 else ", more than 2σ apart"
            leads.append(
                "ON − OFF = %s ± %s kcal/mol (%.1fσ)"
                % (_fmt(c["difference"], "+.2f"), _fmt(c["sigma"]), z)
            )
        else:
            head += ", no σ for their difference"
    if c["experiment"] is not None:
        # 离实验值多远：标题里报 kcal/mol，不说"符合"或"不符合"；换成 σ 的写法在导语里，并写明是
        # 哪一个 σ。
        # The distance from experiment: the title gives it in kcal/mol, without "agrees" or
        # "disagrees"; the same in σ is in the lead, which names the σ it is.
        gaps = [key for key in ("on", "off") if key in c["gap"]]
        head += "; experiment %s" % _fmt(c["experiment"])
        if gaps:
            head += ": %s kcal/mol away" % ", ".join(
                "%s %s" % (ARM_SHORT[key], _fmt(c["gap"][key]["diff"], "+.2f")) for key in gaps
            )
        away = [
            "%s %sσ" % (ARM_SHORT[key], _fmt(abs(c["gap"][key]["z"]), ".1f"))
            for key in gaps
            if c["gap"][key]["z"] is not None
        ]
        if away:
            leads.append(
                "from experiment in units of the MBAR error alone: %s (that error covers "
                "statistics only)" % ", ".join(away)
            )
    if c["speedup"] and len(engines) == 2:
        leads.append("both legs together finish %s with ON" % _faster(c["speedup"]))
    lead = "; ".join(leads)
    return head, (lead[0].upper() + lead[1:] + ".") if lead else ""


def _binding_subtitle(data: Json) -> str:
    """结合自由能图的副标题：先说这个结果的范围（一条边、短窗口、不是收敛的预测），然后是方法和每一支
    Context 的用法。
    The sub-title of the binding figure: first the scope of the result (one edge, short windows,
    not a converged prediction), then the method and the way each leg used its Contexts."""
    parts = [_binding_scope(data)[1], "ΔΔG(bind) = ΔG(complex leg) − ΔG(solvent leg)"]
    modes = {leg: _dig(data, "windows", leg, "contexts") for leg in LEGS}
    words = {"shared": "one shared Context per arm", "per-window": "one Context per window"}
    # 只认字符串：JSON 里这个字段要是别的类型（比如 dict），拿它查表会抛 TypeError。
    # Strings only: a field of another type in the JSON (a dict, say) would raise TypeError when
    # it is looked up.
    stated = {
        leg: words[mode] for leg, mode in modes.items() if isinstance(mode, str) and mode in words
    }
    if len(set(stated.values())) == 1 and len(stated) == len(LEGS):
        parts.append("%s in both legs" % next(iter(stated.values())))
    else:
        parts += ["%s leg: %s" % (leg, text) for leg, text in stated.items()]
    return "  ·  ".join(parts)


def _binding_notes(
    data: Json,
    engines: Json,
    c: Json,
    flags: Sequence[tuple[str, str]],
    legs: dict[str, Json] | None = None,
    results_dir: str | None = None,
    figure_suffix: str = "",
) -> list[str]:
    """结合自由能图下方的说明：标记在前，然后是这个数该怎么读、循环和误差的定义、实验值、时间。
    The notes below the binding figure: flags first, then how to read the number, the definition
    of the cycle and of the errors, the experimental value and the timing. legs, results_dir: the
    result JSON of each leg and the folder they were looked for in; a leg whose file could not be
    read is named, because its flags are then unknown. figure_suffix: what the name of this
    figure carries between the name of its JSON and ".png" ("_dark" for a dark redraw), used to
    name the figures of the legs."""
    notes = ["Flagged: %s." % long for _, long in flags]
    for leg in LEGS:
        name = _dig(data, "legs", leg)
        if results_dir and isinstance(name, str) and name and not _dict(legs).get(leg):
            notes.append(
                "The result file of the %s leg (%s) could not be read next to this summary: "
                "whether its Hamiltonian check passed and whether it finished is not known here, "
                "and its share of the wall time is not drawn." % (leg, _clip(name, 60))
            )
    # 汇总自己的那句"怎么读"：副标题总是写着同一个范围（一条边、不是收敛的预测），所以只有它说了
    # 别的话才抄进说明里，不把同一句话写两遍。
    # The summary's own sentence on how to read it: the sub-title always states the same scope
    # (one edge, not a converged prediction), so the sentence is copied into the notes only when
    # it says something else, and the same words are not written twice.
    stated = data.get("note")
    if isinstance(stated, str) and stated and "not a converged prediction" not in stated.lower():
        notes.append("How to read this (from the summary): %s." % _clip(stated, 220))
    if engines:
        notes.append(
            "ΔΔG(bind) = ΔG(complex) − ΔG(solvent), both legs transforming ligand A into ligand B. "
            "Errors are MBAR standard errors (1σ); the legs are independent simulations, and so "
            "are the two engines, hence every combined error is a root sum of squares. Every "
            "value is rounded on its own, so the rounded legs need not add up to the rounded "
            "ΔΔG(bind) in the last digit."
        )
    if c["experiment"] is not None:
        text = "Experiment: ΔΔG(bind) = %s kcal/mol" % _fmt(c["experiment"])
        source = _dig(data, "experiment", "source")
        text += " (%s)." % _clip(source, 300) if isinstance(source, str) and source else "."
        notes.append(text)
        gaps = [
            "%s %s" % (ARM_SHORT[key], _fmt(c["gap"][key]["diff"], "+.2f"))
            for key in ARMS
            if key in c["gap"]
        ]
        if gaps:
            # "窗口短"只在数据说它短时才写（_binding_scope）。
            # That the windows are short is said only when the data say so (_binding_scope).
            short = " (the windows are short)" if "short windows" in _binding_scope(data)[1] else ""
            notes.append(
                "Computed minus experiment (panel e): %s kcal/mol. The bars and the σ next to "
                "each value are the MBAR standard error of that engine alone: the error of the "
                "experimental value is not on record here, and an MBAR error does not cover what "
                "was not sampled%s, so the distance is a plausibility check and not a test. A "
                "longer run shrinks that error, and with it the same distance counts for more σ."
                % (", ".join(gaps), short)
            )
    walls = [key for key in ARMS if c["wall"][key]]
    if walls:
        text = (
            "Time to solution (panel f): that of both legs summed, i.e. set-up, per-window "
            "overhead and sampling of every window."
        )
        if c["speedup"]:
            used = [
                "%s %s used, %s excluded"
                % (
                    leg,
                    _fmt(c["windows"][leg].get("used"), ".0f"),
                    _fmt(c["windows"][leg].get("excluded"), ".0f"),
                )
                for leg in LEGS
                if c["windows"][leg]
            ]
            text += " The ratio in the title and in panel f compares only the windows that are "
            text += "clean in both arms of each leg"
            text += " (%s)." % "; ".join(used) if used else "."
        notes.append(text)
    change = _edge_change(data)
    if change["drawn"]:
        counts = change["counts"]
        how = (
            "both ligands in the pose of the input files, projected onto the plane of largest "
            "extent of their heavy atoms (not a 2D depiction, so a ring that is twisted out of "
            "that plane looks narrow)"
        )
        if change["depicted"]:
            how = "the 2D depiction of both ligands stored in the result file, redrawn"
        notes.append(
            "Panel a: %s. The atoms that differ are set in bold on a gray disc: %d of %s, %d of "
            "%s; hydrogens on carbon are not drawn otherwise."
            % (
                how,
                counts[0],
                _clip(_ascii(change["names"][0] or "ligand A"), 24),
                counts[1],
                _clip(_ascii(change["names"][1] or "ligand B"), 24),
            )
        )
    # 每一支自己的那张图：写图的文件名（和这张图同一个主题后缀），不是 JSON 的。
    # The figure of each leg: named by its picture file (with the theme suffix of this figure),
    # not by its JSON.
    files = [_dig(data, "legs", leg) for leg in LEGS]
    files = [
        _clip(os.path.splitext(os.path.basename(name))[0] + figure_suffix + ".png", 60)
        for name in files
        if isinstance(name, str) and name
    ]
    if files:
        notes.append(
            "Each leg has a figure of its own with time to solution, overlap, convergence and "
            "the Hamiltonian check: %s." % ", ".join(files)
        )
    return notes


def _formula(elements: Sequence[str]) -> str:
    """一组原子的化学式（Hill 顺序：C、H，其余按字母），下标用 mathtext 写；没有原子时返回 ""。
    The formula of a set of atoms (Hill order: C, H, then alphabetical) with mathtext subscripts;
    "" without atoms."""
    tally = Counter(str(e) for e in elements if isinstance(e, str) and e)
    order = [e for e in ("C", "H") if e in tally] + sorted(e for e in tally if e not in ("C", "H"))
    return "".join(e + ("$_{%d}$" % tally[e] if tally[e] > 1 else "") for e in order)


# 这条边改的那个基团叫什么：键是（宿主碳上的氢的个数, 接在它上面的 unique 重原子连同各自的氢），
# 值是（一般的名字, 宿主碳接在羰基碳上时的名字）。认不出来的基团不起名字，只写化学式。
# What the group that the edge changes is called: the key is (the number of hydrogens on the
# host carbon, the unique heavy atoms on it with their hydrogens), the value (the plain name, the
# name when the host carbon sits on a carbonyl carbon). A group that is not listed gets no name
# and is written as a formula only.
GROUP_NAMES = {
    (3, ()): ("methyl", "acetyl"),
    (2, (("C", 3),)): ("ethyl", "propionyl"),
}


def _edge_groups(ligands: Sequence[Json]) -> tuple[str, str] | None:
    """这条边改的那个基团在两个配体里各叫什么，例如 ("acetyl", "propionyl")；认不出来时是 None。
    What the group the edge changes is called in each ligand, ("acetyl", "propionyl") for
    example; None when it is not recognised.

    认法：每个配体里 unique 的原子都接在同一个共有的碳上（宿主）；数宿主上的氢和 unique 的重原子，在
    GROUP_NAMES 里查。宿主的另一个重原子邻居是羰基碳（带一条到氧的双键）时用酰基的名字。全部取自
    JSON 里的原子和键，所以换一条边，名字跟着变，或者不写。
    How it is recognised: in each ligand the unique atoms sit on one carbon both ligands share
    (the host); the hydrogens and the unique heavy atoms on the host are counted and looked up in
    GROUP_NAMES. When the other heavy neighbour of the host is a carbonyl carbon (one with a
    double bond to an oxygen) the name of the acyl group is used. All of it comes from the atoms
    and bonds in the JSON, so that with another edge the names follow, or are left out."""
    names = [_group_name(ligand) for ligand in ligands]
    return (names[0], names[1]) if len(names) == 2 and None not in names else None


def _group_name(ligand: Json) -> str | None:
    """一个配体里这条边改的那个基团的名字（见 _edge_groups）；认不出来时是 None。
    The name of the group the edge changes in one ligand (see _edge_groups); None when it is not
    recognised."""
    atoms = [atom for atom in _list(ligand.get("atoms")) if isinstance(atom, dict)]
    near: dict[int, list[tuple[int, float]]] = {index: [] for index in range(len(atoms))}
    for bond in _list(ligand.get("bonds")):
        ends = [_num(v) for v in _list(bond)[:2]]
        if len(ends) != 2 or None in ends or not all(0 <= end < len(atoms) for end in ends):
            continue
        order = (_num(_list(bond)[2]) if len(_list(bond)) > 2 else None) or 1.0
        near[int(ends[0])].append((int(ends[1]), order))
        near[int(ends[1])].append((int(ends[0]), order))
    element = [str(atom.get("element") or "") for atom in atoms]
    unique = [atom.get("role") == "unique" for atom in atoms]
    hydrogens = [sum(1 for other, _ in near[index] if element[other] == "H") for index in near]
    hosts = {
        other
        for index in range(len(atoms))
        if unique[index]
        for other, _ in near[index]
        if not unique[other]
    }
    if len(hosts) != 1:
        return None
    host = next(iter(hosts))
    if element[host] != "C":
        return None
    grown = tuple(
        sorted(
            (element[other], hydrogens[other])
            for other, _ in near[host]
            if unique[other] and element[other] != "H"
        )
    )
    found = GROUP_NAMES.get((hydrogens[host], grown))
    if found is None:
        return None
    rest = [other for other, _ in near[host] if not unique[other] and element[other] != "H"]
    carbonyl = len(rest) == 1 and any(
        element[other] == "O" and abs(order - 2.0) < 0.01 for other, order in near[rest[0]]
    )
    return found[1] if carbonyl else found[0]


def _edge_change(data: Json) -> Json:
    """这条边改了什么，由两个配体里 role 为 unique 的原子算出：names（两个配体的名字）, gone 和 new
    （A 独有、B 独有的原子的化学式）, counts（各有几个）, mapped（映射上的原子数）, text（一句话），
    groups（改的那个基团在两个配体里的名字，认不出来时是 None）, drawn（两个配体是不是都有能画的
    坐标）, depicted（两个配体是不是都带着能用的二维画法）。
    What the edge changes, computed from the atoms whose role is unique in the two ligands: names
    (of both ligands), gone and new (the formulas of the atoms only A and only B has), counts
    (how many each), mapped (the number of mapped atoms), text (one phrase), groups (what the
    group that changes is called in each ligand; None when it is not recognised), drawn (whether
    both ligands have coordinates that can be drawn) and depicted (whether both ligands carry a
    2D depiction that can be used)."""
    ligands = [_dict(_dig(data, "edge", key)) for key in ("ligand_a", "ligand_b")]
    names = [str(lig.get("name") or "") for lig in ligands]
    unique = [
        [
            str(_dig(atom, "element") or "")
            for atom in _list(lig.get("atoms"))
            if _dig(atom, "role") == "unique"
        ]
        for lig in ligands
    ]
    gone, new = _formula(unique[0]), _formula(unique[1])
    mapped = _num(_dig(data, "edge", "n_mapped"))
    change: Json = {"names": names, "gone": gone, "new": new, "mapped": mapped}
    change["counts"] = (len(unique[0]), len(unique[1]))
    if gone and new:
        text = "%s becomes %s" % (gone, new)
    elif new:
        text = "%s is added" % new
    elif gone:
        text = "%s is removed" % gone
    else:
        text = ""
    change["text"] = text
    change["groups"] = _edge_groups(ligands) if text else None
    parsed = [_ligand_points(lig) for lig in ligands]
    change["drawn"] = all(item is not None for item in parsed)
    change["depicted"] = change["drawn"] and all(
        _depiction(lig, item[1], item[2]) is not None
        for lig, item in zip(ligands, parsed, strict=False)
        if item is not None
    )
    return change


def _ligand_points(
    ligand: Json,
) -> tuple[np.ndarray, list[Json], list[tuple[int, int, float]]] | None:
    """一个配体里要画的原子：全部重原子，加上"接在共有的重原子上、自己是 unique"的氢。返回
    (坐标 nm, 原子记录, 键)，键的下标指返回的原子；每条原子记录多两项：label（写在图里的字）和 host
    （单独画的氢接在哪个返回的原子上，其余是 None）。坐标不全或不到两个重原子时返回 None。
    The atoms of a ligand that are drawn: every heavy atom, and the hydrogens that are unique
    themselves and sit on a heavy atom both ligands share. Returns (coordinates in nm, atom
    records, bonds) with bond indices into the returned atoms; every atom record gains two
    entries: label (the text written in the figure) and host (the returned atom a hydrogen drawn
    on its own sits on; None for the others). None when coordinates are incomplete or there are
    fewer than two heavy atoms.

    label：共有的碳不写字；共有的杂原子写元素符号，连同它上面没有单独画出来的氢（NH、OH、NH2），
    骨架式里杂原子上的氢是要写的；unique 的重原子连同它上面的氢写成一个基团（CH3、NH2、OH），这些氢
    不再单独画；单独画的氢写 H。
    The label: nothing for a shared carbon; a shared hetero atom carries its element symbol with
    the hydrogens on it that are not drawn on their own (NH, OH, NH2), as a skeletal formula
    shows the hydrogens of hetero atoms; a unique heavy atom is written as a group together with
    its hydrogens (CH3, NH2, OH), which are then not drawn on their own; a hydrogen drawn on its
    own is written H."""
    atoms = [atom for atom in _list(ligand.get("atoms")) if isinstance(atom, dict)]
    pairs = []
    for bond in _list(ligand.get("bonds")):
        ends = [_num(v) for v in _list(bond)[:2]]
        if len(ends) == 2 and None not in ends and all(0 <= end < len(atoms) for end in ends):
            order = _num(_list(bond)[2]) if len(_list(bond)) > 2 else None
            pairs.append((int(ends[0]), int(ends[1]), order or 1.0))
    heavy = {index for index, atom in enumerate(atoms) if atom.get("element") != "H"}
    partner: dict[int, int] = {}  # 氢 -> 它接的重原子 / hydrogen -> the heavy atom it sits on
    for i, j, _ in pairs:
        for a, b in ((i, j), (j, i)):
            if a not in heavy and b in heavy:
                partner[a] = b

    def alone(index: int) -> bool:
        """这个氢是不是单独画出来：它自己是 unique，而它接的重原子是共有的。
        Whether this hydrogen is drawn on its own: it is unique and the heavy atom it sits on is
        shared."""
        host = partner.get(index)
        lone = atoms[index].get("role") == "unique"
        return lone and not (host is not None and atoms[host].get("role") == "unique")

    # 重原子 -> 它上面"不单独画"的氢的个数 / heavy atom -> its hydrogens that are not drawn alone
    folded: Counter[int] = Counter(host for index, host in partner.items() if not alone(index))

    def group(element: str, count: int) -> str:
        """元素符号加上它的氢：N、NH、NH2（下标用 mathtext）。
        An element symbol with its hydrogens: N, NH, NH2 (the subscript in mathtext)."""
        return element + ("H" + ("$_{%d}$" % count if count > 1 else "") if count else "")

    keep: dict[int, int] = {}
    points: list[list[float]] = []
    shown: list[Json] = []
    hosts: list[int | None] = []
    for index, atom in enumerate(atoms):
        xyz = [_num(v) for v in _list(atom.get("xyz_nm"))]
        if len(xyz) != 3 or None in xyz:
            return None
        element, unique = str(atom.get("element") or "?"), atom.get("role") == "unique"
        if index not in heavy:
            if not alone(index):
                continue
            label = "H"
        elif unique or element != "C":
            label = group(element, folded[index])
        else:
            label = ""
        keep[index] = len(points)
        points.append([float(v) for v in xyz])
        shown.append(dict(atom, label=label))
        hosts.append(partner.get(index) if index not in heavy else None)
    if sum(1 for atom in shown if atom.get("element") != "H") < 2:
        return None
    for record, host in zip(shown, hosts, strict=True):
        record["host"] = keep.get(host) if host is not None else None
    bonds = [(keep[i], keep[j], order) for i, j, order in pairs if i in keep and j in keep]
    return np.array(points, dtype=float), shown, bonds


SVG_TAG = re.compile(r"<(path|ellipse)\b([^>]*)>")
SVG_BOND = re.compile(r"class=['\"]bond-\d+ atom-(\d+) atom-(\d+)['\"]")
SVG_LINE = re.compile(r"\bd=['\"]M\s*([-\d.]+)[ ,]+([-\d.]+)\s*L\s*([-\d.]+)[ ,]+([-\d.]+)\s*['\"]")
SVG_ATOM = re.compile(r"class=['\"]atom-(\d+)['\"]")
SVG_CENTRE = re.compile(r"\bcx=['\"]([-\d.]+)['\"][^>]*\bcy=['\"]([-\d.]+)['\"]")


def _depiction(ligand: Json, atoms: Sequence[Json], bonds: Sequence[Any]) -> np.ndarray | None:
    """结果文件里这个配体的二维画法（edge.ligand_*.svg，RDKit 画的）里，每个要画的原子的平面坐标
    （原子数 x 2，SVG 的像素，纵轴已经翻成朝上）；没有 SVG、读不懂、或者它的键和要画的键对不上时
    返回 None，那时改用三维坐标的投影。任何情况下都不抛异常。
    The planar coordinates of every atom to draw, taken from the 2D depiction of this ligand in
    the result file (edge.ligand_*.svg, drawn by RDKit): atoms x 2, in the pixels of the SVG with
    the y-axis turned upwards. None when there is no SVG, when it cannot be read or when its
    bonds are not the bonds to draw; the projection of the 3D coordinates is used then. Nothing
    raises in any case.

    怎么取：SVG 里每条键是 class='bond-k atom-i atom-j' 的一条或几条线段，i、j 是"画出来的原子"的
    序号，和 atoms 的顺序一样（用两边的键的集合相同来确认）。没有标签的原子（碳），几条键的端点正好
    重合在它的位置上；带标签的原子那一端线段缩短了，它的位置从已知的邻居沿键的方向量一个键长（这种
    画法里键长都一样）；被高亮的原子另有一个 ellipse，圆心就是它的位置。
    How: every bond of the SVG is one or several line segments with class='bond-k atom-i atom-j',
    where i and j number the atoms that are drawn, in the order of atoms (confirmed by the two
    sets of bonds being equal). At an atom without a label (a carbon) the ends of its bonds
    coincide at its position; at a labelled atom the segments stop short, and its position is
    one bond length from a known neighbour along the bond (all bonds of such a depiction have
    one length); a highlighted atom has an ellipse of its own, whose centre is its position."""
    svg = ligand.get("svg")
    if not isinstance(svg, str) or not svg or len(atoms) < 2:
        return None
    try:
        found = _depiction_points(svg, len(atoms), bonds)
    except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError):
        return None
    return found


def _depiction_points(svg: str, n_atoms: int, bonds: Sequence[Any]) -> np.ndarray | None:
    """_depiction 的实际工作（它负责兜住异常）。
    The work of _depiction (which catches whatever this raises)."""
    chains: dict[tuple[int, int], list[list[tuple[float, float]]]] = {}
    known: dict[int, np.ndarray] = {}
    for kind, body in SVG_TAG.findall(svg):
        if kind == "ellipse":
            atom, centre = SVG_ATOM.search(body), SVG_CENTRE.search(body)
            if atom and centre:
                known[int(atom.group(1))] = np.array([float(v) for v in centre.groups()])
            continue
        bond, line = SVG_BOND.search(body), SVG_LINE.search(body)
        if not (bond and line):
            continue
        x0, y0, x1, y1 = (float(v) for v in line.groups())
        lines = chains.setdefault((int(bond.group(1)), int(bond.group(2))), [])
        # 颜色不同的两段首尾相接：接成一条从 i 到 j 的折线。
        # Two segments of different colours that meet end to end form one line from i to j.
        if lines and math.hypot(lines[-1][-1][0] - x0, lines[-1][-1][1] - y0) < 0.2:
            lines[-1].append((x1, y1))
        else:
            lines.append([(x0, y0), (x1, y1)])
    drawn = {(min(i, j), max(i, j)) for i, j in chains}
    wanted = {(min(i, j), max(i, j)) for i, j, _ in bonds}
    if not chains or drawn != wanted or max(max(pair) for pair in drawn) >= n_atoms:
        return None
    # 没有标签的原子：它的两条以上的键的端点重合在同一点。
    # An atom without a label: the ends of two or more of its bonds coincide in one point.
    ends: dict[int, list[tuple[int, np.ndarray]]] = {}
    for number, ((i, j), lines) in enumerate(chains.items()):
        for line in lines:
            ends.setdefault(i, []).append((number, np.array(line[0])))
            ends.setdefault(j, []).append((number, np.array(line[-1])))
    for atom, points in ends.items():
        if atom in known:
            continue
        for number, point in points:
            if any(n != number and np.hypot(*(point - other)) < 0.2 for n, other in points):
                known[atom] = point
                break
    lengths = [
        float(np.hypot(*(known[i] - known[j]))) for i, j in chains if i in known and j in known
    ]
    if not lengths:
        return None
    length = float(np.median(lengths))
    # 其余的原子：从已知的邻居沿键的方向量一个键长；一轮一轮做，直到都有了位置或者不再有进展。
    # The other atoms: one bond length from a known neighbour along the bond; round after round
    # until every atom has a position or no progress is made.
    for _ in range(n_atoms):
        guesses: dict[int, list[np.ndarray]] = {}
        for (i, j), lines in chains.items():
            along = np.array(lines[0][-1]) - np.array(lines[0][0])
            along = along / float(np.hypot(*along))
            if i in known and j not in known:
                guesses.setdefault(j, []).append(known[i] + length * along)
            elif j in known and i not in known:
                guesses.setdefault(i, []).append(known[j] - length * along)
        if not guesses:
            break
        for atom, points in guesses.items():
            known[atom] = np.mean(points, axis=0)
    if len(known) != n_atoms or set(known) != set(range(n_atoms)):
        return None
    flat = np.array([known[index] for index in range(n_atoms)], dtype=float)
    # 合理性检查：每条键的长度都在一个键长的一半到两倍之间。
    # A sanity check: every bond is between half and twice the bond length.
    for i, j in chains:
        if not 0.5 * length <= float(np.hypot(*(flat[i] - flat[j]))) <= 2.0 * length:
            return None
    if not np.all(np.isfinite(flat)):
        return None
    return flat * np.array([1.0, -1.0])


def _draw_ligand(
    ax: Axes, t: Theme, flat: np.ndarray, atoms: Sequence[Json], bonds: Sequence[Any]
) -> None:
    """按给定的平面坐标画一个配体的骨架：键是线（双键两条，芳香键一实一虚，虚线在环内一侧），杂原子
    写元素符号（它的氢写在没有键的一侧：NH 或 HN），碳不写；role 为 unique 的原子（或基团）写成粗体，
    下面垫一个灰色圆片。
    Draw the skeleton of one ligand at the given planar coordinates: bonds are lines (two for a
    double bond; one solid and one dashed for an aromatic bond, the dashed one on the inside of
    the ring), hetero atoms carry their element symbol (with their hydrogens written on the side
    that has no bond: NH or HN) and carbons none; an atom (or group) whose role is unique is set
    in bold on a gray disc."""
    ink = t["text"]
    to_px = ax.transData.transform
    px = to_px(flat)
    step = 2.6 * ax.figure.dpi / 72.0  # 平行线之间 2.6 pt / 2.6 pt between parallel lines
    neighbours: dict[int, set[int]] = {i: set() for i in range(len(atoms))}
    bonded: dict[int, list[int]] = {i: [] for i in range(len(atoms))}
    for i, j, order in bonds:
        bonded[i].append(j)
        bonded[j].append(i)
        if abs(order - 1.5) < 0.01:
            neighbours[i].add(j)
            neighbours[j].add(i)
    back = ax.transData.inverted().transform
    for i, j, order in bonds:
        a, b = px[i], px[j]
        ends = list(zip(flat[i], flat[j], strict=False))
        ax.plot(*ends, color=ink, lw=1.5, zorder=3, solid_capstyle="round")
        if order < 1.4:
            continue
        along = b - a
        normal = np.array([-along[1], along[0]]) / (np.hypot(*along) or 1.0)
        aromatic = abs(order - 1.5) < 0.01
        if aromatic:
            # 环内一侧：这条键两端沿芳香键两步以内的原子的重心所在的那一侧。
            # The inside of the ring: the side of the centroid of the atoms within two aromatic
            # bonds of either end.
            near = {i, j}
            for _ in range(2):
                near |= {k for n in list(near) for k in neighbours[n]}
            centre = px[sorted(near)].mean(axis=0)
            if np.dot(centre - 0.5 * (a + b), normal) < 0.0:
                normal = -normal
        second = [back(a + 0.14 * along + step * normal), back(b - 0.14 * along + step * normal)]
        look = dict(color=ink, lw=1.1, zorder=3)
        if aromatic:
            look.update(ls=(0, (2.2, 1.6)))
        ax.plot(*zip(*second, strict=False), **look)
    for index, ((x, y), atom) in enumerate(zip(flat, atoms, strict=False)):
        label = str(atom.get("label") or "")
        unique = atom.get("role") == "unique"
        if not label and not unique:
            continue
        element = str(atom.get("element") or "")
        look = dict(ha="center", va="center", color=ink, zorder=5)
        if unique:
            # unique 的原子（或基团）：字下面垫一个背景色的圆片把键线断开，上面再垫一个灰色圆片。
            # A unique atom (or group): a disc in the surface colour under the text breaks the
            # bond lines, and a gray disc lies on top of it.
            plain = label.replace("$_{", "").replace("}$", "")
            area = 110.0 + 75.0 * max(0, len(plain) - 1)
            if label:
                ax.scatter([x], [y], s=area, color=t["surface"], linewidths=0, zorder=4)
            halo = LONE_H_DISC if plain == "H" else area + 230.0
            ax.scatter([x], [y], s=halo, color=t["muted"], alpha=0.33, linewidths=0, zorder=4.5)
            size = 8.5 if plain == "H" else 9.5
            if label:
                ax.text(x, y, label, fontsize=size, fontweight="bold", **look)
            continue
        # 共有的杂原子：元素符号正好写在顶点上，它的氢写在旁边，哪一侧没有键就写在哪一侧。
        # A shared hetero atom: the element symbol sits exactly on the vertex and its hydrogens
        # next to it, on whichever side has no bond.
        ax.scatter([x], [y], s=110.0, color=t["surface"], linewidths=0, zorder=4)
        ax.text(x, y, element, fontsize=9.5, **look)
        tail = label[len(element) :]
        if tail:
            lean = sum(float(px[other][0] - px[index][0]) for other in bonded[index])
            side = -1.0 if lean > 0.0 else 1.0
            half = 36.0 * _text_width(ax.figure, element, 9.5)
            where = dict(textcoords="offset points", annotation_clip=False)
            patch = dict(facecolor=t["surface"], edgecolor="none", pad=0.4)
            beside = dict(look, ha="left" if side > 0.0 else "right", fontsize=9.5, bbox=patch)
            ax.annotate(tail, (x, y), xytext=(side * (half + 0.3), 0), **where, **beside)


# 单独画的那个氢下面的灰色圆片的面积（pt²）。
# The area (pt²) of the gray disc under a hydrogen that is drawn on its own.
LONE_H_DISC = 210.0


def _clear_lone_hydrogens(
    flat: np.ndarray, atoms: Sequence[Json], bonds: Sequence[Any], pt_per_unit: float
) -> np.ndarray:
    """把单独画的氢沿着它的键往外挪，直到它离它所在的重原子至少一个键长、并且至少两个圆片半径：圆片
    不能盖住那个重原子的顶点，否则读图的人看不出氢接在哪个原子上。返回新的坐标。
    Move a hydrogen that is drawn on its own outwards along its bond until it lies at least one
    bond length, and at least two disc radii, from the heavy atom it sits on: the disc must not
    cover the vertex of that atom, or a reader cannot tell which atom the hydrogen is on.
    Returns the new coordinates.

    pt_per_unit: 坐标的一个单位在图上是多少 pt。键在这个平面里的长度几乎为零时（三维的键差不多垂直于
    投影平面），方向取"背离宿主的其余邻居"的方向。
    pt_per_unit: how many points of the figure one unit of the coordinates is. When the bond has
    almost no length in this plane (in 3D it is nearly perpendicular to the plane of projection),
    the direction is the one that points away from the other neighbours of the host."""
    moved = np.array(flat, dtype=float)
    heavy_bonds = [
        float(np.hypot(*(flat[i] - flat[j])))
        for i, j, _ in bonds
        if atoms[i].get("element") != "H" and atoms[j].get("element") != "H"
    ]
    if not heavy_bonds:
        return moved
    length = float(np.median(heavy_bonds))
    radius = math.sqrt(LONE_H_DISC / math.pi)
    reach = max(length, 2.0 * radius / max(pt_per_unit, 1e-12))
    for index, atom in enumerate(atoms):
        host = atom.get("host")
        if host is None:
            continue
        along = flat[index] - flat[host]
        size = float(np.hypot(*along))
        if size < 0.25 * length:
            others = [j if i == host else i for i, j, _ in bonds if host in (i, j)]
            others = [k for k in others if k != index]
            if others:
                along = flat[host] - flat[others].mean(axis=0)
                size = float(np.hypot(*along))
        if size <= 1e-12:
            along, size = np.array([1.0, 0.0]), 1.0
        if float(np.hypot(*(flat[index] - flat[host]))) < reach:
            moved[index] = flat[host] + along / size * reach
    return moved


def _draw_edge(axes: Sequence[Axes], t: Theme, data: Json) -> str:
    """这条边：两个配体并排（同一套坐标、同一个比例尺），不同的原子标出来；下面写名字和实验的结合
    自由能，中间一个箭头。
    The edge: the two ligands side by side (one set of coordinates, one scale) with the atoms
    that differ marked; below each its name and its experimental binding free energy, and an
    arrow between.

    平面坐标：结果文件里两个配体都带着能用的二维画法时用它（_depiction），和演示网页上的图一致；否则
    把两个配体的重原子合在一起做主成分分析，取最大的两个方向（两个配体本来就在同一个坐标系里，即
    蛋白的坐标系，所以相同的原子画在相同的位置）。没有坐标时只写名字。
    The planar coordinates: the 2D depiction stored with both ligands in the result file when it
    can be used (_depiction), which is the picture the demo page shows; otherwise a
    principal-component analysis over the heavy atoms of both ligands together, of which the two
    largest directions are kept (the ligands share one frame to begin with, that of the protein,
    so that atoms common to both are drawn at the same place). Without coordinates the names
    alone are written."""
    ligands = [_dict(_dig(data, "edge", key)) for key in ("ligand_a", "ligand_b")]
    change = _edge_change(data)
    parsed = [_ligand_points(ligand) for ligand in ligands]
    for ax in axes:
        _style(ax, t, grid="", spine="")
        ax.set_xticks([])
        ax.set_yticks([])
    place = dict(xycoords="axes fraction", ha="center", va="top")
    for ax, ligand, letter in zip(axes, ligands, "AB", strict=False):
        name = _clip(_ascii(ligand.get("name") or "ligand %s (no name on record)" % letter), 28)
        _note(
            ax,
            name,
            (0.5, 0.0),
            (0, -4),
            fontsize=10.0,
            fontweight="bold",
            color=t["text"],
            **place,
        )
        measured = _num(ligand.get("exp_dg_kcal_mol"))
        if measured is not None:
            text = "experimental ΔG(bind) %s kcal/mol" % _fmt(measured)
            _note(ax, text, (0.5, 0.0), (0, -19), fontsize=F_NOTE, color=t["text2"], **place)
    # 两个坐标系之间的箭头，从左边那个的右沿指向右边那个的左沿。
    # The arrow between the two axes, from the right edge of the left one to the left edge of the
    # right one.
    gap = axes[1].get_position().x0 - axes[0].get_position().x1
    width = axes[0].get_position().width
    arrow = dict(
        arrowstyle="-|>", color=t["text2"], lw=1.4, shrinkA=0, shrinkB=0, mutation_scale=13
    )
    axes[0].annotate(
        "", (1.0 + 0.88 * gap / width, 0.5), (1.0 + 0.12 * gap / width, 0.5),
        xycoords="axes fraction", textcoords="axes fraction", arrowprops=arrow, annotation_clip=False,
    )  # fmt: skip
    if None in parsed:
        for ax, item in zip(axes, parsed, strict=False):
            if item is None:
                look = dict(ha="center", va="center", fontsize=F_SMALL, color=t["text2"])
                ax.text(0.5, 0.5, "no coordinates\non record", transform=ax.transAxes, **look)
    drawable = [item for item in parsed if item is not None]
    depicted = False
    if drawable:
        flats = [
            _depiction(ligand, item[1], item[2])
            for ligand, item in zip(ligands, parsed, strict=False)
            if item is not None
        ]
        depicted = all(flat is not None for flat in flats)
        if not depicted:
            heavy = np.vstack(
                [
                    item[0][[k for k, atom in enumerate(item[1]) if atom.get("element") != "H"]]
                    for item in drawable
                ]
            )
            centre = heavy.mean(axis=0)
            _, _, basis = np.linalg.svd(heavy - centre, full_matrices=False)
            flats = [(item[0] - centre) @ basis[:2].T for item in drawable]
        # 让改变的那一端朝右，读图的方向和箭头一致：转半圈（不是镜像，镜像会把分子画成它的对映体）。
        # The end that changes points to the right, the direction of the arrow: by half a turn
        # (not by a reflection, which would draw the mirror image of the molecule).
        marked = [
            flat[[k for k, atom in enumerate(item[1]) if atom.get("role") == "unique"]]
            for flat, item in zip(flats, drawable, strict=False)
        ]
        marked = [points for points in marked if len(points)]
        every = np.vstack(flats)
        middle = 0.5 * (every.min(axis=0) + every.max(axis=0))
        if marked and np.vstack(marked)[:, 0].mean() < middle[0]:
            flats = [2.0 * middle - flat for flat in flats]
        width_pt, height_pt = _axes_size_pt(axes[0])

        def frame(points: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
            """两个坐标系共用的范围：（中心, 每 pt 多少个坐标单位）；四周留出 14 pt 给元素符号和圆片。
            The range both axes share: (its centre, coordinate units per point), with 14 pt of
            room all round for the element symbols and the discs."""
            stacked = np.vstack(points)
            low, high = stacked.min(axis=0), stacked.max(axis=0)
            extent = high - low
            size = max(extent[0] / (width_pt - 28.0), extent[1] / (height_pt - 28.0), 1e-9)
            return 0.5 * (low + high), size

        # 单独画的氢按图上的尺寸挪到位，然后重新定范围（挪动会让范围稍微变大一点）。
        # A hydrogen drawn on its own is moved into place by the scale of the figure, and the
        # range is fixed again after that (the move enlarges it a little).
        _, scale = frame(flats)
        flats = [
            _clear_lone_hydrogens(flat, item[1], item[2], 1.0 / scale)
            for flat, item in zip(flats, drawable, strict=False)
        ]
        middle, scale = frame(flats)
        half = 0.5 * scale * np.array([width_pt, height_pt])
        index = 0
        for ax, item in zip(axes, parsed, strict=False):
            if item is None:
                continue
            ax.set_xlim(middle[0] - half[0], middle[0] + half[0])
            ax.set_ylim(middle[1] - half[1], middle[1] + half[1])
            _draw_ligand(ax, t, flats[index], item[1], item[2])
            index += 1
    if not change["text"]:
        return "the atoms that differ are not on record"
    # 副标题：改的那个基团的名字（认得出来时）、哪些原子变了、映射上多少个原子；放不下时从后往前省。
    # The sub-title: the name of the group that changes (when it is recognised), which atoms
    # change and how many atoms are mapped; what does not fit is left out from the end.
    text = change["text"] + (" (gray discs)" if drawable else "")
    if change["groups"]:
        text = "%s → %s: %s" % (*change["groups"], text)
    mapped = "; %d atoms mapped" % change["mapped"] if change["mapped"] else ""
    how = ""
    if drawable:
        how = "; 2D depiction of the result file" if depicted else "; pose of the input, projected"
    span = axes[-1].get_position().x1 - axes[0].get_position().x0
    room = span * axes[0].figure.get_figwidth() + 0.15
    return _first_fit(axes[0].figure, [text + mapped + how, text + mapped, text], F_SMALL, room)


def _draw_binding_dg(
    axes: Sequence[Axes],
    t: Theme,
    engines: Json,
    c: Json,
    distrust: str = "",
    suspect: dict[str, dict[str, bool]] | None = None,
) -> str:
    """两个引擎的 ddG_bind ± 1σ、它们的差，以及实验值（虚线）；画法和 demo3 的自由能子图相同。
    ddG_bind ± 1σ of both engines, their difference, and the experimental value (dashed line);
    drawn exactly like the free-energy panel of demo3. distrust: when given, the sub-title says
    that and nothing else (a failed Hamiltonian check in a leg), so that the warning travels
    with the panel when it is cropped out of the figure. suspect: which numbers are flagged
    (_binding_suspect); a flagged cycle result is drawn hollow."""
    shim: Json = {
        "engines": {
            key: {
                "dg_kcal_mol": record["ddg_bind_kcal_mol"],
                "ddg_kcal_mol": record["ddg_bind_sigma"],
            }
            for key, record in engines.items()
        },
        "comparison": {
            "dg_difference_kcal_mol": c["difference"],
            "dg_combined_sigma_kcal_mol": c["sigma"],
        },
    }
    reference = None
    if c["experiment"] is not None:
        reference = (c["experiment"], "experiment %s" % _fmt(c["experiment"]))
    hollow = [key for key in ARMS if _dict(_dict(suspect).get(key)).get("cycle")]
    stated = _draw_dg(axes, t, shim, reference, hollow)
    # 副标题比 demo3 那个子图的短一些（这一栏窄），并说明虚线是什么。
    # The sub-title is shorter than that of the demo3 panel (this column is narrow) and says
    # what the dashed line is.
    if not engines:
        return stated
    if distrust:
        return distrust
    dashed = "; dashed = experiment" if reference else ""
    if c["difference"] is None or not c["sigma"]:
        return "MBAR ± 1σ" + dashed
    verdict = "within" if abs(c["difference"]) <= 2.0 * c["sigma"] else "OUTSIDE"
    wordings = [
        "±1σ%s; ON − OFF %s 2σ (thick ±1σ, thin ±2σ)" % (dashed, verdict),
        "±1σ%s; ON − OFF: thick ±1σ, thin ±2σ" % dashed,
        "±1σ%s; ON − OFF %s 2σ" % (dashed, verdict),
    ]
    room = axes[0].get_position().width * axes[0].figure.get_figwidth() + 0.15
    return _first_fit(axes[0].figure, wordings, F_SMALL, room)


def _draw_binding_legs(
    axes: Sequence[Axes], t: Theme, c: Json, suspect: dict[str, dict[str, bool]] | None = None
) -> str:
    """每一支的 ΔG，每个引擎一个点（± 1σ）：两支各一个小坐标系，比例尺相同、各自以自己的数为中心。
    The ΔG of each leg with one dot per engine (± 1σ): a small axes for each leg, on one scale
    and each centred on its own values. suspect: which numbers are flagged (_binding_suspect); a
    flagged ΔG is drawn hollow, with its value in secondary ink followed by the word flagged.

    为什么分成两个坐标系：一根轴得同时容下两支的 ΔG，两支之间的距离只要比它们的误差大得多，误差棒就
    缩得看不见了。两根轴每英寸表示的 kcal/mol 相同，所以误差棒的长度可以直接比较。
    Why two axes: a single axis would have to span the ΔG of both legs, and wherever the legs
    lie much further apart than their errors are wide, the error bars would shrink out of sight.
    Both axes show the same kcal/mol per inch, so the lengths of the error bars compare directly."""
    rows = c["rows"][:2]
    spans = []
    for row in rows:
        edges = [
            v
            for key in ARMS
            if row[key] is not None
            for v in (
                row[key] - (row[key + "_sigma"] or 0.0),
                row[key] + (row[key + "_sigma"] or 0.0),
            )
        ]
        spans.append((min(edges), max(edges)) if edges else None)
    if not any(spans):
        for ax in list(axes)[1:]:
            ax.set_axis_off()
        _blank(axes[0], t, "No free energy of a leg in this summary.")
        return ""
    half = 0.5 * 1.7 * max(max(high - low for low, high in (s for s in spans if s)), 0.3)
    label = dict(ha="center", va="bottom", fontsize=9.5, path_effects=_halo(t))
    place = dict(xycoords="axes fraction", ha="left", va="baseline")
    for ax, row, span in zip(axes, rows, spans, strict=False):
        _note(ax, row["name"], (0.0, 1.0), (0, 6), color=t["text2"], **place)
        if span is None:
            _blank(ax, t, "no free energy")
            continue
        _style(ax, t, grid="x", spine="bottom")
        centre = 0.5 * (span[0] + span[1])
        ax.set_xlim(centre - half, centre + half)
        ax.set_ylim(1.55, -0.75)
        ax.set_yticks([0, 1], ["OFF", "ON"], fontsize=9.5, color=t["text"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for index, key in enumerate(ARMS):
            value, sigma = row[key], _pos(row[key + "_sigma"])
            if value is None:
                spot = dict(xycoords=("axes fraction", "data"), ha="center", va="center")
                _placeholder(ax, t, "not available", (0.5, index), (0, 0), **spot)
                continue
            flagged = bool(_dict(_dict(suspect).get(key)).get(row["key"]))
            if sigma:
                ax.plot(
                    [value - sigma, value + sigma], [index, index], color=t[key], lw=2.6, zorder=3
                )
            ax.plot([value], [index], zorder=5, **_marker(t, t[key], 9.5, hollow=flagged))
            text = "%s ± %s" % (_fmt(value), _fmt(sigma, ".2f", "σ n/a"))
            ink = t["text2"] if flagged else t["text"]
            _note(
                ax,
                text + ("  flagged" if flagged else ""),
                (value, index),
                (0, 7),
                color=ink,
                **label,
            )
    axes[-1].set_xlabel("kcal/mol (both axes: same scale)", fontsize=F_SMALL, labelpad=5)
    return "MBAR ± 1σ; one axis per leg"


def _binding_sigma_rows(c: Json, suspect: dict[str, dict[str, bool]] | None = None) -> list[Json]:
    """ON 减 OFF，以合成标准误为单位：两支和循环各一行（_draw_sigma 要的格式）。一行里只要有一个
    引擎的数被标记，这一行就被标记。
    ON minus OFF in units of the combined standard error: a row for each leg and one for the
    cycle (in the form _draw_sigma takes). A row is flagged as soon as the number of one engine
    in it is flagged."""
    rows = []
    for row in c["rows"]:
        if row["difference"] is None:
            continue
        z = row["difference"] / row["sigma"] if row["sigma"] else None
        flagged = any(_dict(_dict(suspect).get(key)).get(row["key"]) for key in ARMS)
        rows.append(
            {
                "name": row["name"],
                "unit": "kcal/mol",
                "digits": 2,
                "diff": row["difference"],
                "z": z,
                "flagged": flagged,
            }
        )
    return rows


def _binding_gap_rows(
    t: Theme, c: Json, suspect: dict[str, dict[str, bool]] | None = None
) -> list[Json]:
    """计算值减实验值：每个引擎一行，带这个引擎自己的标准误（_draw_gap 要的格式）。
    Computed minus experiment: a row per engine with the engine's own standard error (in the
    form _draw_gap takes)."""
    rows = []
    for key in ARMS:
        gap = _dict(c["gap"].get(key))
        if gap.get("diff") is None:
            continue
        row = {"name": "%s − experiment" % ARM_SHORT[key], "colour": t[key]}
        row["flagged"] = bool(_dict(_dict(suspect).get(key)).get("cycle"))
        rows.append(dict(row, diff=gap["diff"], z=gap["z"], sigma=gap.get("sigma")))
    return rows


def _draw_gap(ax: Axes, t: Theme, rows: Sequence[Json], experiment: float | None) -> str:
    """离实验值多远，横轴是 kcal/mol：每个引擎一行，点 = 计算值减实验值，粗线 = 这个引擎自己的 MBAR
    标准误的 ±1σ，细线 = ±2σ；虚线 = 实验值（零点）。每一行的名字下面写这个距离，后面是它换成 σ 是
    多少。
    The distance from experiment on an axis in kcal/mol: one row per engine, dot = computed minus
    experiment, thick bar = ±1σ of the engine's own MBAR standard error, thin bar = ±2σ; the
    dashed line is the experimental value (the zero). Below the name of every row the distance is
    written, followed by what it amounts to in σ.

    为什么横轴不用 σ：σ 只是 MBAR 的统计误差，采样越长它越小，同样的距离换成 σ 就越大；kcal/mol 才
    是做药物设计的人判断一个预测用的单位。这里不画"几个 σ 以内"的底色，也不下结论：实验值的误差不在
    文件里。
    Why the axis is not in σ: σ is the statistical error of MBAR alone and shrinks as the
    sampling grows, so that one and the same distance counts for more σ; kcal/mol is the unit in
    which a prediction is judged in drug discovery. No band "within so many σ" is drawn and no
    verdict is given: the error of the experimental value is not in the file."""
    usable = [row for row in rows if _num(row.get("diff")) is not None]
    if not usable:
        _blank(
            ax,
            t,
            "No distance from experiment: it needs an experimental value and a computed one.",
        )
        return ""
    _style(ax, t, grid="x", spine="bottom")
    edges = [0.0]
    for row in usable:
        reach = 2.0 * (_pos(row.get("sigma")) or 0.0)
        edges += [row["diff"] - reach, row["diff"] + reach]
    span = max(max(edges) - min(edges), 0.3)
    ax.set_xlim(min(edges) - 0.16 * span, max(edges) + 0.16 * span)
    ax.set_ylim(len(usable) - 0.5, -0.5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "0" if v == 0 else _fmt(v, "+g")))
    ax.set_xlabel("computed − experiment (kcal/mol)", fontsize=F_SMALL, labelpad=5)
    # 实验值：一条虚线（和上面那个子图里的实验值同一种画法），名字写在坐标系上沿的外面。
    # The experimental value: a dashed line (drawn like the experimental value of the panel
    # above), named just above the top of the axes.
    ax.axvline(0.0, color=t["muted"], lw=1.3, ls=REF_DASH, zorder=2)
    name = "experiment" + (" %s" % _fmt(experiment) if experiment is not None else "")
    look = dict(ha="center", va="bottom", fontsize=F_NOTE, color=t["text2"])
    _note(ax, name, (0.0, 1.0), (0, 2), xycoords=("data", "axes fraction"), **look)
    for i, row in enumerate(usable):
        diff, sigma = row["diff"], _pos(row.get("sigma"))
        flagged = bool(row.get("flagged"))
        if sigma:
            ax.plot([diff - 2.0 * sigma, diff + 2.0 * sigma], [i, i], color=t["text2"], lw=1.4)
            bar = dict(color=t["text2"], lw=4.5, zorder=3, solid_capstyle="butt")
            ax.plot([diff - sigma, diff + sigma], [i, i], **bar)
        colour = row.get("colour") or t["text"]
        ax.plot([diff], [i], ls="none", zorder=5, **_marker(t, colour, 9.5, hollow=flagged))
        text = "%s kcal/mol" % _diff_text(diff, sigma)
        if row.get("z") is not None:
            text += " = %sσ" % _fmt(abs(row["z"]), ".1f")
        if flagged:
            text += "  flagged"
        place = dict(xycoords=("axes fraction", "data"), ha="right", va="center")
        _note(ax, row["name"], (0.0, i), (-10, 6), fontsize=9.5, color=t["text"], **place)
        _note(ax, text, (0.0, i), (-10, -7), fontsize=F_NOTE, color=t["text2"], **place)
    wordings = [
        "bars = each engine's MBAR error alone (thick ±1σ, thin ±2σ); no verdict is drawn",
        "MBAR error alone: thick ±1σ, thin ±2σ; no verdict is drawn",
        "thick ±1σ, thin ±2σ (MBAR alone); no verdict",
        "σ = MBAR error alone; no verdict",
    ]
    room = ax.get_position().width * ax.figure.get_figwidth() + 0.45
    return _first_fit(ax.figure, wordings, F_SMALL, room)


def _draw_binding_wall(axes: Sequence[Axes], t: Theme, c: Json, flagged: bool) -> str:
    """两支合计的"到拿到结果的时间"：每个引擎一根横条（读得到两支各自的时间时按支分成两段），末端
    写出时间；下面一个大数字是只用干净窗口算出的比值（有标记时不用粗体）。
    The time to solution of both legs together: one bar per engine (in two segments, one per leg,
    when the time of each leg can be read) with the time written at its end; the large number
    below is the ratio computed from the clean windows only (not in bold when the summary is
    flagged)."""
    ax, ax_tile = axes
    ax_tile.set_axis_off()
    walls = {key: c["wall"][key] for key in ARMS if c["wall"][key]}
    if not walls:
        _blank(ax, t, "No wall time of both legs in this summary.")
        return ""
    longest = max(walls.values())
    scale, unit = (60.0, "minutes") if longest >= 120.0 else (1.0, "seconds")
    _style(ax, t, grid="x", spine="left")
    width_pt, height_pt = _axes_size_pt(ax)
    ends = {key: _duration(value) for key, value in walls.items()}
    widest = max(_text_width(ax.figure, text, 9.5, "bold") for text in ends.values())
    # 刻度一直画到越过最长那根条的第一个刻度：每根条的末端两侧都有带标签的刻度。
    # The ticks run to the first one beyond the longest bar, so that the end of every bar lies
    # between two labelled ticks.
    ticks = _bar_ticks(longest / scale, 5)
    x_max = max(
        longest / scale / (1.0 - min(0.45, (72.0 * widest + 16.0) / width_pt)), ticks[-1] * 1.02
    )
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(1.62, -0.62)
    ax.set_yticks([0, 1], ["OFF", "ON"], fontsize=9.5, color=t["text"])
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    ax.set_xlabel("wall-clock %s (set-up + sampling)" % unit, fontsize=F_SMALL, labelpad=4)
    bar_h = 18.0 / height_pt * 2.24  # 条高 18 pt / bars 18 pt thick
    gap = 1.5 / width_pt * x_max
    look = dict(ha="left", va="center", fontsize=9.5, fontweight="bold", color=t["text"])
    look["bbox"] = _knockout(t)
    place = dict(xycoords=("axes fraction", "data"), va="center")
    split = False
    for row, key in enumerate(ARMS):
        if key not in walls:
            _placeholder(ax, t, "no wall time on record", (0.0, row), (8, 0), **place)
            continue
        parts = [c["leg_wall"][leg][key] for leg in LEGS]
        # 两支的时间加起来和合计对得上（差不到 2 %）才分成两段。
        # Two segments only when the times of the legs add up to the total (within 2 %).
        if None not in parts and abs(sum(parts) - walls[key]) <= 0.02 * walls[key]:
            first = parts[0] / scale
            _hbar(ax, 0.0, first - gap / 2.0, row, bar_h, t[key], False)
            _hbar(ax, first + gap / 2.0, walls[key] / scale, row, bar_h, t[key + "_soft"], True)
            split = True
        else:
            _hbar(ax, 0.0, walls[key] / scale, row, bar_h, t[key], True)
        _note(ax, ends[key], (walls[key] / scale, row), (7, 0), **look)
    if split:
        shown = [key for key in ARMS if key in walls]
        handles = [
            tuple(Patch(fc=t[key + suffix], ec="none") for key in shown) for suffix in ("", "_soft")
        ]
        labels = [("complex leg", "complex"), ("solvent leg", "solvent")]
        _segment_legend(ax, t, handles, labels, 0.25)
    # 比值：和 demo3 图里的那一排大数字同一种写法；有标记时不用粗体。
    # The ratio: written like the row of large numbers in the demo3 figure; not in bold when the
    # summary is flagged.
    spot = dict(xycoords="axes fraction", ha="left", va="baseline")
    if c["speedup"] and len(walls) == 2:
        number, word = _ratio_words(c["speedup"])
        big = (
            dict(fontsize=15, color=t["text2"]) if flagged else dict(fontsize=15, fontweight="bold")
        )
        big.setdefault("color", t["text"])
        _note(ax_tile, number, (0.0, 0.60), (0, 0), **big, **spot)
        shift = 72.0 * _text_width(ax.figure, number, 15, big.get("fontweight", "normal"))
        _note(ax_tile, word + " with ON", (0.0, 0.60), (shift + 4, 0), color=t["text2"], **spot)
        caption = "time to solution, clean windows only"
        _note(ax_tile, caption, (0.0, 0.30), (0, 0), color=t["text2"], **spot)
        if flagged:
            _note(ax_tile, "flagged: see the title", (0.0, 0.02), (0, 0), color=t["text2"], **spot)
    else:
        _note(ax_tile, "no ON / OFF ratio on record", (0.0, 0.60), (0, 0), color=t["text2"], **spot)
    return "every window of both legs"


def _binding_table(
    engines: Json, c: Json, flags: Sequence[tuple[str, str]], simulated: bool, change: Json
) -> list[list[Any]]:
    """结合自由能图的表格视图：每个引擎一行，然后是每一行的 ON 减 OFF、每个引擎离实验值多远，最后是
    实验值、时间、标记和这条边改了什么。
    The table view of the binding figure: one row per engine, then ON minus OFF for every row and
    the distance of each engine from experiment, and last the experimental value, the timing, the
    flags and what the edge changes."""
    names = [name for row in BINDING_ROWS for name in row[1:]]
    header = ["engine", *names, "wall_s_both_legs"]
    header += ["wall_s_%s_leg" % leg for leg in LEGS] + ["simulated"]
    table: list[list[Any]] = [header]
    for key in ARMS:
        if key in engines:
            values = [engines[key][name] for name in names]
            legs = [c["leg_wall"][leg][key] for leg in LEGS]
            table.append([key, *values, c["wall"][key], *legs, simulated])
    header = [
        "quantity",
        "on_minus_off_kcal_mol",
        "combined_sigma_kcal_mol",
        "on_minus_off_in_sigma",
    ]
    table += [[], header]
    for row in c["rows"]:
        z = (
            row["difference"] / row["sigma"]
            if row["difference"] is not None and row["sigma"]
            else None
        )
        table.append([row["name"], row["difference"], row["sigma"], z])
    header = ["engine", "computed_minus_experiment_kcal_mol", "in_own_standard_errors"]
    table += [[], header]
    for key in ARMS:
        if key in c["gap"]:
            table.append([key, c["gap"][key]["diff"], c["gap"][key]["z"]])
    header = ["experiment_ddg_bind_kcal_mol", "time_to_solution_speedup_off_over_on", "flags"]
    stated = "; ".join(long for _, long in flags) or None
    table += [[], header, [c["experiment"], c["speedup"], stated]]
    header = ["ligand_a", "ligand_b", "atoms_only_in_a", "atoms_only_in_b", "atoms_mapped"]
    plain = [text.replace("$_{", "").replace("}$", "") for text in (change["gone"], change["new"])]
    table += [[], header, [*change["names"], *[text or None for text in plain], change["mapped"]]]
    return table


def binding_headline(data: Json | str, results_dir: str | None = None) -> str:
    """plot_binding 会写在图顶的那句标题（由数据算出）；给测试和网页用。
    The title that plot_binding writes at the top of the figure (computed from the data); for
    tests and for the demo page."""
    source = _as_data(data)
    engines = _binding_engines(source)
    legs = _binding_legs(source, results_dir)
    flags = _binding_flags(source, legs)
    return _binding_headline(source, engines, _binding_comparison(source, engines, legs), flags)


def binding_lead(data: Json | str, results_dir: str | None = None) -> str:
    """plot_binding 写在标题下面的那句导语（次要的数，由数据算出）；没有时是 ""。
    The lead that plot_binding writes below the title (the secondary numbers, computed from the
    data); "" when there is none."""
    source = _as_data(data)
    engines = _binding_engines(source)
    legs = _binding_legs(source, results_dir)
    comparison = _binding_comparison(source, engines, legs)
    return _binding_sentences(source, engines, comparison, _binding_flags(source, legs))[1]


def plot_binding(
    json_path_or_data: Json | str, results_dir: str | None, out_png: str, theme: str = "light"
) -> str:
    """画 demo3 的结合自由能汇总（demo3_fep_binding.json）并返回 PNG 的路径；同时写出同名的 .svg 和
    .csv。
    Draw the binding summary of demo3 (demo3_fep_binding.json) and return the path of the PNG; an
    .svg and a .csv of the same name are written next to it.

    results_dir  两支各自的结果 JSON 所在的目录（汇总的 legs 给出文件名）；用来读标记（哈密顿量检查、
                 是否跑完）和每一支的墙钟时间，读不到就没有这些。None 表示不读。
                 the folder that holds the result JSON of each leg (legs of the summary names the
                 files); read for the flags (Hamiltonian check, unfinished leg) and for the wall
                 time of each leg, which are not available without the files. None reads nothing.

    第一排：这条边（两个配体和改变的原子）、两个引擎的 ddG_bind 和实验值、每一支的 ΔG；第二排：ON 减
    OFF（以合成标准误为单位，两支各一行，循环一行）、每个引擎离实验值多远（横轴是 kcal/mol，旁边写出
    它是这个引擎自己的 MBAR 标准误的几倍，不下结论）、两支合计的"到拿到结果的时间"和它的比值。被
    标记的数画成空心、后面跟着 flagged。副标题总是写明：这是一条边、窗口有多长、不是收敛的预测。
    Row 1: the edge (the two ligands and the atoms that change), ddG_bind of both engines with
    the experimental value, and the ΔG of each leg; row 2: ON minus OFF (in combined standard
    errors, a row per leg and one for the cycle), the distance of each engine from experiment
    (on an axis in kcal/mol, with its size in the engine's own MBAR standard errors written next
    to it and without a verdict), and the time to solution of both legs with its ratio. A
    flagged number is drawn hollow and followed by the word flagged. The sub-title always states
    that this is one edge, how long its windows are, and that it is not a converged prediction."""
    t = _theme(theme)
    source = _as_data(json_path_or_data)
    with plt.rc_context(RC):
        env = _dict(source.get("environment"))
        simulated = bool(env.get("simulated"))
        engines = _binding_engines(source)
        legs = _binding_legs(source, results_dir)
        c = _binding_comparison(source, engines, legs)
        flags = _binding_flags(source, legs)
        suspect = _binding_suspect(source, legs)
        change = _edge_change(source)
        cv = _Canvas(t, 15.0)
        row_1, row_2 = 2.62, 1.55
        body_h = HEAD + row_1 + XBAND + 0.10 + HEAD + row_2 + XBAND + 0.10
        # 这张图的名字在 JSON 的名字后面带着什么（重画深色主题时是 "_dark"）：两支的图带同一个后缀。
        # What the name of this figure carries after the name of its JSON ("_dark" for a dark
        # redraw): the figures of the legs carry the same suffix.
        stem = os.path.splitext(os.path.basename(os.fspath(out_png)))[0]
        suffix = "_" + theme if theme != "light" and stem.endswith("_" + theme) else ""
        notes = _binding_notes(source, engines, c, flags, legs, results_dir, suffix)
        headline, lead = _binding_sentences(source, engines, c, flags)
        commands = [_dig(source, "reproduce", leg) for leg in LEGS]
        commands = [text for text in commands if isinstance(text, str) and text]
        reproduce = commands[0] if commands else ""
        subtitle = _binding_subtitle(source)
        top = _frame(cv, headline, subtitle, notes, env, body_h, list(engines), reproduce, lead)
        right = 0.45
        # ---- 第一排：这条边、结合自由能、每一支的 ΔG / row 1: the edge, binding, the legs ----
        y = top + HEAD
        edge_w, arrow_w = 2.25, 0.60
        x_a = MARGIN + 0.05
        ax_a, ax_b = (
            cv.axes(x_a, y, edge_w, row_1 - 0.45),
            cv.axes(x_a + edge_w + arrow_w, y, edge_w, row_1 - 0.45),
        )
        name = _binding_name(source)
        title = "a   The edge" + (": " + name if name else "")
        _panel([ax_a, ax_b], t, title, _draw_edge, source)
        x_b = x_a + 2.0 * edge_w + arrow_w + 1.30
        width_b = 3.90
        ax_dg = cv.axes(x_b, y, width_b, 1.36)
        ax_diff = cv.axes(x_b, y + 1.98, width_b, row_1 - 1.98)
        title = "b   ΔΔG(bind) against experiment (kcal/mol)"
        failed = any("Hamiltonian" in short for short, _ in flags)
        distrust = "Hamiltonian check FAILED in a leg: ON is suspect" if failed else ""
        _panel([ax_dg, ax_diff], t, title, _draw_binding_dg, engines, c, distrust, suspect)
        x_c = x_b + width_b + 0.95
        width_c = cv.width - right - x_c
        small = (row_1 - 0.66) / 2.0
        ax_complex = cv.axes(x_c, y, width_c, small)
        ax_solvent = cv.axes(x_c, y + small + 0.66, width_c, small)
        title = "c   ΔG of each leg (kcal/mol)"
        _panel([ax_complex, ax_solvent], t, title, _draw_binding_legs, c, suspect)

        # ---- 第二排：以 σ 为单位的差、离实验值多远、时间 / row 2: σ, experiment, time ----
        y += row_1 + XBAND + 0.10 + HEAD
        # 这两个子图左边各留一栏给行名和它下面的数值（_draw_sigma、_draw_gap 把它们写在坐标系外面）。
        # Both panels keep a column on their left for the row names with the values below them
        # (_draw_sigma and _draw_gap write them outside the axes).
        x_d, width_d = MARGIN + 1.80, 2.85
        ax_sigma = cv.axes(x_d, y, width_d, row_2)
        title = "d   ON − OFF, in standard errors"
        rows = _binding_sigma_rows(c, suspect)
        args = (rows, "ON − OFF, in standard errors of the difference")
        args += ("it needs a free energy with its error from both engines",)
        _panel(ax_sigma, t, title, _draw_sigma, *args)
        x_e, width_e = x_d + width_d + 2.20, 3.20
        ax_gap = cv.axes(x_e, y, width_e, row_2)
        title = "e   Distance from experiment"
        _panel(ax_gap, t, title, _draw_gap, _binding_gap_rows(t, c, suspect), c["experiment"])
        x_f = x_e + width_e + 1.10
        width_f = cv.width - right - x_f
        ax_wall = cv.axes(x_f, y, width_f, 0.92)
        ax_tile = cv.axes(x_f, y + 0.92 + XBAND, width_f, row_2 - 0.92 - XBAND + XBAND)
        title = "f   Time to solution, both legs"
        _panel([ax_wall, ax_tile], t, title, _draw_binding_wall, c, bool(flags))
        png_path = _save(cv, out_png)
    table = _binding_table(engines, c, flags, simulated, change)
    _write_csv(_csv_path(png_path, theme), table)
    return png_path


# ==============================================================================================
# 6. demo1：同一个物理吗 / demo1: the same physics?
# ==============================================================================================


def _read_series(path: str) -> dict[str, list[float]]:
    """读 demo1 的 CSV，返回 {列名: 数值列表}（读不出来的格子是 NaN）；文件不存在时返回 {}。
    Read a demo1 CSV into {column: values} (NaN for a cell that does not parse); {} when the file
    does not exist."""
    if not os.path.isfile(path):
        return {}
    columns: dict[str, list[float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for name, cell in row.items():
                try:
                    value = float(cell)
                except (TypeError, ValueError):
                    value = float("nan")
                columns.setdefault(str(name), []).append(
                    value if math.isfinite(value) else float("nan")
                )
    return columns


def _validation_runs(data: Json, results_dir: str) -> dict[str, Json]:
    """两条路径的时间序列和 JSON 里的统计量；CSV 文件名取 JSON 的 csv 字段，否则是 demo1_<arm>.csv。
    The time series of both arms with the statistics stored in the JSON; the CSV name comes from
    the csv field of the JSON, or is demo1_<arm>.csv without it."""
    runs: dict[str, Json] = {}
    for key in ARMS:
        result = _dict(_dig(data, "results", key))
        name = os.path.basename(str(result.get("csv") or "demo1_%s.csv" % key))
        series = _read_series(os.path.join(results_dir, name))
        if result or series:
            runs[key] = {"result": result, "series": series, "csv": name}
    return runs


def _second_half(values: Sequence[float]) -> list[float]:
    """后半段的有限值（demo1 自己也是用后半段算平均：前半段当作平衡）。
    The finite values of the second half (demo1 itself averages over the second half and treats
    the first as equilibration)."""
    return [v for v in list(values)[len(values) // 2 :] if math.isfinite(v)]


# 块标准误用的块数（契约 C：后半段分成 5 块，取 5 个块平均值的标准误）。
# The number of blocks behind a block standard error (contract C: the second half is cut into 5
# blocks and the standard error of the 5 block means is taken).
N_BLOCKS = 5
# 画进图里的三个观测量：(名字, CSV 列 / JSON 键, 单位, 平均值的小数位数, comparison 里差值的键,
# comparison 里"差值 / 合并标准误"的键)。契约 C 的 comparison 只有温度和密度；势能的两项由图自己算。
# The three observables of the figure: (name, CSV column / JSON key, unit, decimals of the mean,
# the key of the difference in comparison, the key of the difference over the combined error in
# comparison). The comparison block of contract C holds temperature and density only; for the
# potential energy the figure computes both itself.
OBSERVABLES = (
    ("Temperature", "temperature_k", "K", 1, "temperature_diff_k", "temperature_diff_sigma"),
    ("Density", "density_g_ml", "g/mL", 4, "density_diff_g_ml", "density_diff_sigma"),
    (
        "Potential energy",
        "potential_kj_mol",
        "kJ/mol",
        0,
        "potential_diff_kj_mol",
        "potential_diff_sigma",
    ),
)


def _block_means(values: Sequence[float]) -> list[tuple[int, int, float]]:
    """后半段切成 N_BLOCKS 个等长的连续块：[(起点下标, 终点下标, 块平均值), ...]（下标指原序列）。
    The second half cut into N_BLOCKS contiguous blocks of equal length: [(first index, last
    index, block mean), ...] with indices into the whole series.

    和 demo1 的定义一样：每块 len(后半段) // N_BLOCKS 个样本，除不尽时丢掉最前面多出来的样本，让块
    覆盖到序列末尾。每块不足 2 个样本、或者用到的样本里有非有限的数时返回 []。
    The definition is that of demo1: len(second half) // N_BLOCKS samples per block, and when the
    division leaves a remainder the surplus samples at the beginning are dropped, so that the
    blocks reach the end of the series. [] with fewer than 2 samples per block or when a sample
    that is used is not finite."""
    size = (len(values) - len(values) // 2) // N_BLOCKS
    first = len(values) - N_BLOCKS * size
    used = list(values[first:])
    if size < 2 or not all(math.isfinite(v) for v in used):
        return []
    blocks = []
    for k in range(N_BLOCKS):
        mean = sum(used[k * size : (k + 1) * size]) / size
        blocks.append((first + k * size, first + (k + 1) * size - 1, mean))
    return blocks


def _run_mean(run: Json, column: str) -> tuple[float | None, float | None, str]:
    """后半段的平均值、它的标准误、以及这个标准误是哪一种。
    The mean over the second half, its standard error, and which kind of error that is.

    种类："block" = JSON 里的 sem_block（契约 C）；"block*" = JSON 里没有，图自己用同一个定义从 CSV
    算的（5 个块平均值的标准误）；"naive" = 只有把样本当作相互独立的朴素标准误（偏小，不用来下结论）；
    "" = 没有误差。
    Kinds: "block" = sem_block of the JSON (contract C); "block*" = not in the JSON and computed
    by the figure from the CSV with the same definition (the standard error of 5 block means);
    "naive" = only the naive standard error that treats the samples as independent (too small,
    and not used for any verdict); "" = no error at all."""
    stored = _dict(_dig(run, "result", column))
    series = _list(_dig(run, "series", column))
    half = _second_half(series)
    mean = _num(stored.get("mean"))
    if mean is None and half:
        mean = sum(half) / len(half)
    sem = _pos(stored.get("sem_block"))
    if sem is not None:
        return mean, sem, "block"
    blocks = [b[2] for b in _block_means(series)]
    if blocks:
        spread = float(np.std(blocks, ddof=1)) / math.sqrt(len(blocks))
        if spread > 0.0:
            return mean, spread, "block*"
    naive = _pos(stored.get("sem_naive"))
    if naive is None and len(half) > 1 and mean is not None:
        naive = math.sqrt(sum((v - mean) ** 2 for v in half) / (len(half) - 1) / len(half)) or None
    return mean, naive, "naive" if naive else ""


def _pair_digits(sems: Sequence[float | None], digits: int) -> int:
    """一句话里并排写的几个 "平均值 ± 标准误" 共用的小数位数：让其中最大的那个标准误写出两位有效
    数字（不少于 digits 位，不多于 digits + 2 位）。两条路径的数因此小数位数相同，可以直接比。
    The number of decimals shared by the "mean ± standard error" values of one sentence: enough
    for the largest of the standard errors to show two significant digits (at least digits and
    at most digits + 2). The numbers of the two arms then carry the same decimals and compare
    directly."""
    known = [sem for sem in sems if sem]
    return _decimals_of(max(known), digits, digits + 2) if known else digits


def _plus_minus(mean: float, sem: float | None, digits: int) -> str:
    """把 "平均值 ± 标准误" 写出来，两个数都是 digits 位小数（_pair_digits 给出的位数）。
    "mean ± standard error" as text, both numbers with digits decimals (the number _pair_digits
    gives)."""
    spec = ".%df" % digits
    return _fmt(mean, spec) + (" ± %s" % _fmt(sem, spec) if sem else "")


def _validation_differences(data: Json, runs: dict[str, Json]) -> list[Json]:
    """两条路径之差，每个观测量一行：name, unit, digits, diff, z（差值 / 合并块标准误）, kinds。
    The difference between the arms, one row per observable: name, unit, digits, diff, z (the
    difference over the combined block standard error) and kinds.

    JSON 的 comparison 里有的数原样使用；没有的由图自己算：z 只在两条路径都有块标准误时才算，
    朴素标准误偏小，用它得出的"几倍 sigma"会误导。
    A number that the comparison block of the JSON holds is used as it is; the others are computed
    here. z is formed only when both arms have a block standard error: the naive one is too small,
    and a number of sigmas built on it would mislead."""
    given = _dict(data.get("comparison"))
    rows: list[Json] = []
    for name, column, unit, digits, diff_key, z_key in OBSERVABLES:
        stats = {key: _run_mean(runs[key], column) for key in ARMS if key in runs}
        if len(stats) < 2:
            continue
        (mean_off, sem_off, kind_off), (mean_on, sem_on, kind_on) = stats["off"], stats["on"]
        diff, z = _num(given.get(diff_key)), _num(given.get(z_key))
        if diff is None and mean_off is not None and mean_on is not None:
            diff = mean_on - mean_off
        blocks = kind_off.startswith("block") and kind_on.startswith("block")
        if z is None and diff is not None and blocks and sem_off and sem_on:
            z = diff / math.hypot(sem_off, sem_on)
        if diff is not None:
            row = {"name": name, "unit": unit, "digits": digits, "diff": diff, "z": z}
            rows.append(dict(row, kinds=(kind_off, kind_on)))
    return rows


def _difference_text(row: Json) -> str:
    """一行差值（name, digits, diff, z）在它自己的单位里的写法：舍入到它的标准误的两位有效数字
    （标准误 = 差值 / z）；没有 z 时用这个量平常的小数位数。
    A difference row (name, digits, diff, z) as text in its own unit: rounded to the two
    significant digits of its standard error (which is the difference over z); the usual
    decimals of the quantity when there is no z."""
    z = _num(row.get("z"))
    sigma = abs(row["diff"] / z) if z else None
    digits = row["digits"] + 1 if row["digits"] < 2 else row["digits"]
    return _diff_text(row["diff"], sigma, digits)


# 少于这么多样本就不画核密度曲线，改画一个个样本：样本太少时，平滑曲线的形状主要来自带宽的选择，
# 会显得比数据实际支持的更确定。30 是这里取的一个惯例值，不是测出来的阈值。
# Below this many samples no kernel density is drawn and the individual samples are shown instead:
# with too few samples the shape of a smooth curve comes mostly from the choice of bandwidth and
# looks more certain than the data are. 30 is a convention chosen here, not a measured threshold.
MIN_DENSITY_SAMPLES = 30


def _bandwidth(samples: Sequence[float]) -> float:
    """高斯核密度估计的带宽（Silverman 的经验公式）；样本少于 2 个或没有离散度时返回 0。
    The bandwidth of a Gaussian kernel density estimate (Silverman's rule of thumb); 0 with fewer
    than two samples or without any spread."""
    data = np.asarray(samples, dtype=float)
    sigma = float(data.std(ddof=1)) if data.size > 1 else 0.0
    return 1.06 * sigma * data.size ** (-0.2) if sigma > 0.0 else 0.0


def _density_curve(samples: Sequence[float], grid: np.ndarray, width: float) -> np.ndarray:
    """样本在 grid 上的高斯核密度估计，带宽为 width（> 0）。
    The Gaussian kernel density estimate of samples on grid with bandwidth width (> 0)."""
    data = np.asarray(samples, dtype=float)
    z = (grid[:, None] - data[None, :]) / width
    return np.exp(-0.5 * z * z).sum(axis=1) / (data.size * width * math.sqrt(2.0 * math.pi))


def _draw_trace(
    axes: Sequence[Axes],
    t: Theme,
    runs: dict[str, Json],
    column: str,
    unit: str,
    digits: int,
    missing: str,
    difference: Json | None,
    setpoint: float | None = None,
) -> str:
    """左：一个量随时间的变化（细线）、后半段的平均值（一条线加上 ±1 个标准误的色带）和 5 个块平均值
    （方点）；右：后半段的分布，和左图共用纵轴，平均值是基线上的一小段。
    Left: one quantity against time (thin line) with the mean of the second half (a line inside
    a band of ±1 standard error) and the 5 block means (squares); right: the distribution over
    the second half on the same y-axis, with each mean as a short tick on the baseline.

    为什么平均值画成线加色带：两条路径的平均值相距不到一条线宽时，粗线会互相盖住，这个子图要比的
    那件事反而看不见；两条色带重叠多少，就是"差多少个 σ"的直接画法。右图只有在每条路径的后半段都有
    至少 MIN_DENSITY_SAMPLES 个样本时才画核密度曲线，否则画样本本身；样本数总是写在副标题里。
    difference: _validation_differences 里这个量的那一行（没有时是 None）。setpoint: 恒温器的设定值
    （文件里有记录时），画成一条虚线。
    Why the mean is a line inside a band: where the means of the two arms lie closer together
    than a thick line is wide, thick lines would cover each other and hide the one comparison
    the panel exists for; how far the two bands overlap shows the difference in σ directly. The
    right panel draws kernel densities only when the second half of every arm holds at least
    MIN_DENSITY_SAMPLES samples; otherwise it draws the samples themselves. The sample count is
    always stated in the sub-title. difference: the row of this quantity from
    _validation_differences (None when there is none). setpoint: the set-point of the thermostat
    (when the file records it), drawn as a dashed line."""
    ax, ax_dist = axes
    series: dict[str, tuple[list[float], list[float]]] = {}
    for key, run in runs.items():
        xs, ys = _list(_dig(run, "series", "time_ps")), _list(_dig(run, "series", column))
        if len(xs) == len(ys) and any(math.isfinite(y) for y in ys):
            series[key] = (xs, ys)
    if not series:
        ax_dist.set_axis_off()
        _blank(ax, t, missing)
        return ""
    _style(ax, t, grid="y", spine="bottom")
    _style(ax_dist, t, grid="y", spine="bottom")
    every = [y for _, ys in series.values() for y in ys if math.isfinite(y)]
    halves = {key: _second_half(ys) for key, (_, ys) in series.items()}
    widths = {key: _bandwidth(half) for key, half in halves.items()}
    smooth = all(len(halves[key]) >= MIN_DENSITY_SAMPLES and widths[key] > 0.0 for key in halves)
    counts = sorted({len(half) for half in halves.values()})
    n_text = "n = " + " / ".join(str(len(halves[key])) for key in ARMS if key in halves)
    if len(counts) == 1:
        n_text = "n = %d%s" % (counts[0], " per arm" if len(halves) > 1 else "")
    # 上下留白：至少 8%；画核密度曲线时再保证三个带宽，曲线的尾巴才不会被坐标轴截断。
    # Room at both ends: at least 8 %, and three bandwidths when kernel densities are drawn, so
    # that the tails of the curves are not cut off by the axis.
    pad = 0.08 * (max(every) - min(every) or 1.0)
    if smooth:
        pad = max(pad, 3.0 * max(widths.values()))
    y_low, y_high = min(every) - pad, max(every) + pad
    grid = np.linspace(y_low, y_high, 240)
    end = max(x for xs, _ in series.values() for x in xs if math.isfinite(x))
    start = min(xs[len(xs) // 2] for xs, _ in series.values())
    # 浅色底标出"用来算平均值的后半段"；前半段是平衡，只看不算。
    # A light wash marks the second half that the means are taken over; the first half is
    # equilibration and is shown but not averaged.
    ax.axvspan(start, end, color=t["grid"], alpha=0.5, lw=0, zorder=0)
    means: dict[str, tuple[float | None, float | None, str]] = {}
    blocked, banded, peak = False, False, 0.0
    for key in ARMS:
        if key not in series:
            continue
        xs, ys = series[key]
        ax.plot(xs, ys, color=t[key], lw=1.0, alpha=0.75, zorder=3 + ARMS.index(key))
        mean, sem, _ = means[key] = _run_mean(runs[key], column)
        # 平均值：一条细线，外面是 ±1 个标准误的色带；ON 画在 OFF 上面。
        # The mean: a thin line inside a band of ±1 standard error; ON is drawn on top of OFF.
        look = dict(color=t[key], lw=1.2, zorder=6 + ARMS.index(key))
        if mean is not None:
            if sem:
                band = dict(color=t[key], alpha=0.18, lw=0, zorder=5 + ARMS.index(key))
                ax.fill_between([start, end], [mean - sem] * 2, [mean + sem] * 2, **band)
                banded = True
            ax.plot([start, end], [mean, mean], solid_capstyle="butt", **look)
        # 5 个块平均值：块标准误就是由它们的离散度算出来的。
        # The 5 block means: their scatter is what the block standard error is computed from.
        for first, last, value in _block_means(ys):
            centre = 0.5 * (xs[first] + xs[last])
            marker = _marker(t, t[key], 7.5, shape="s")
            ax.plot([centre], [value], ls="none", zorder=9 + ARMS.index(key), **marker)
            blocked = True
        half = halves[key]
        if smooth:
            curve = _density_curve(half, grid, widths[key])
            ax_dist.fill_betweenx(grid, 0.0, curve, color=t[key], alpha=0.16, lw=0, zorder=2)
            ax_dist.plot(curve, grid, color=t[key], lw=2.0, zorder=3 + ARMS.index(key))
            peak = max(peak, float(curve.max()))
        else:
            # 每条路径占一列，每个点是一个样本（横向错开只是为了不重叠，没有含义）。
            # One column per arm, one dot per sample (the sideways spread only keeps the dots
            # apart and carries no meaning).
            centre = 0.3 + 0.4 * ARMS.index(key)
            spread = [centre + ((j * 0.618034) % 1.0 - 0.5) * 0.2 for j in range(len(half))]
            ax_dist.scatter(spread, half, s=20, color=t[key], alpha=0.7, linewidths=0, zorder=3)
            if mean is not None:
                ax_dist.plot([centre - 0.17, centre + 0.17], [mean, mean], **dict(look, lw=1.8))
    if smooth and peak > 0.0:
        # 分布图里的平均值：基线（密度为 0 的那一边）上的一小段，不横穿整条曲线。
        # The means of the distribution panel: short ticks on the baseline (the side of zero
        # density) that do not run across the curves.
        for key, (mean, _, _) in means.items():
            if mean is not None:
                tick = dict(color=t[key], lw=2.4, zorder=6 + ARMS.index(key), solid_capstyle="butt")
                ax_dist.plot([0.0, 0.09 * peak], [mean, mean], **tick)
    place = dict(xycoords=("data", "axes fraction"), ha="left", va="bottom")
    word = "second half: " + ("line and band = mean ± 1 SEM" if banded else "line = mean")
    word += "; squares = the %d block means" % N_BLOCKS if blocked else ""
    _note(ax, word, (start, 1.0), (0, 4), fontsize=F_NOTE, color=t["text2"], **place)
    if setpoint is not None and y_low < setpoint < y_high:
        # 恒温器的设定值：来自别处的参照值，所以是虚线；名字写在坐标系左上方的空处。
        # The set-point of the thermostat: a reference from elsewhere, hence dashed; it is named
        # in the free space above the left half of the axes.
        ax.axhline(setpoint, color=t["muted"], lw=1.2, ls=REF_DASH, zorder=2)
        text = "dashed = thermostat set-point, %g %s" % (setpoint, unit)
        look = dict(xycoords="axes fraction", ha="left", va="bottom")
        _note(ax, text, (0.0, 1.0), (0, 4), fontsize=F_NOTE, color=t["text2"], **look)
    ax.set_ylim(y_low, y_high)
    ax.set_xlim(0.0, end * 1.005)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_dist.set_ylim(y_low, y_high)
    ax_dist.set_yticklabels([])
    if smooth:
        ax_dist.set_xlim(left=0.0)
        ax_dist.set_xticks([])
        ax_dist.set_xlabel("probability density", fontsize=F_SMALL, labelpad=5)
        _panel_header(ax_dist, t, "Distribution, second half", "kernel density, %s" % n_text)
    else:
        ax_dist.set_xlim(0.0, 1.0)
        ax_dist.set_xticks(
            [0.3 + 0.4 * ARMS.index(key) for key in halves], [ARM_SHORT[key] for key in halves]
        )
        ax_dist.set_xlabel("one dot = one sample; line = mean", fontsize=F_SMALL, labelpad=5)
        _panel_header(
            ax_dist, t, "Samples of the second half", "%s: too few for a density curve" % n_text
        )

    parts = []
    shared = _pair_digits([sem for _, sem, _ in means.values()], digits)
    for key, (mean, sem, _) in means.items():
        if mean is not None:
            parts.append("%s %s %s" % (ARM_SHORT[key], _plus_minus(mean, sem, shared), unit))
    kinds = {kind for _, _, kind in means.values() if kind}
    if kinds and kinds <= {"block", "block*"}:
        error = "block standard error"
    else:
        error = "naive standard error" if kinds == {"naive"} else "standard error"
    text = "second-half mean ± %s: %s" % (error, ",  ".join(parts))
    if difference:
        text += ";  ON − OFF = %s %s" % (_difference_text(difference), unit)
        if difference["z"] is not None:
            text += " (%sσ)" % _fmt(difference["z"], "+.1f")
    lacking = [ARM_SHORT[key] for key in ARMS if key not in series]
    return text + ("   (%s: no samples)" % ", ".join(lacking) if lacking else "")


def _draw_sigma(
    ax: Axes,
    t: Theme,
    rows: Sequence[Json],
    xlabel: str = "ON − OFF, in combined block standard errors",
    needs: str = "it needs a block standard error from both arms",
    band: bool = True,
) -> str:
    """以标准误为单位的差值：每一行一个量，点 = 差值，粗线 = ±1σ，底色 = ±2σ 以内（band 为真时）。
    Differences in units of a standard error: one row per quantity, dot = the difference, thick
    bar = ±1σ, wash = within ±2σ (with band).

    rows 的每一项：name, unit, digits, diff（原单位的差）, z（差 / 标准误）, 可选的 colour（点的
    颜色；缺省是文字色，因为差值是导出量）和 flagged（被标记的行：点画成空心，数值后面跟着
    flagged）。xlabel: 横轴标题，说明用的是哪一个标准误；needs: 一行都画不出来时写的原因；band: 画不画
    ±2σ 的底色。demo1 里三个量的单位不同（K、g/mL、kJ/mol），换成 σ 才能画在同一根轴上；每一行旁边
    写出原单位的差值。
    Each entry of rows: name, unit, digits, diff (the difference in its own unit), z (difference
    over standard error) and optionally colour (of the dot; text ink by default, a difference
    being a derived quantity) and flagged (a flagged row: its dot is hollow and its value is
    followed by the word flagged). xlabel: the x-axis label, which says whose standard error it
    is; needs: the reason written when no row can be drawn; band: whether the ±2σ wash is drawn.
    In demo1 the three quantities have different units (K, g/mL, kJ/mol), and only in units of σ
    do they share an axis; the difference in its own unit is written next to every row."""
    usable = [row for row in rows if row["z"] is not None]
    if not usable:
        _blank(ax, t, "No difference in units of a standard error: %s." % needs)
        return ""
    _style(ax, t, grid="x", spine="bottom")
    reach = max(3.4, max(abs(row["z"]) for row in usable) + 1.6)
    ax.set_xlim(-reach, reach)
    ax.set_ylim(len(usable) - 0.5, -0.5)
    ax.set_yticks([])
    if band:
        ax.axvspan(-2.0, 2.0, color=t["muted"], alpha=0.13, lw=0, zorder=1)
    ax.axvline(0.0, color=t["muted"], lw=1.0, zorder=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    signed = FuncFormatter(lambda v, _p: "0" if v == 0 else ("%+gσ" % v).replace("-", "−"))
    ax.xaxis.set_major_formatter(signed)
    ax.set_xlabel(xlabel, fontsize=F_SMALL, labelpad=5)
    for i, row in enumerate(usable):
        z = row["z"]
        flagged = bool(row.get("flagged"))
        ax.plot(
            [z - 1.0, z + 1.0], [i, i], color=t["text2"], lw=4.5, zorder=3, solid_capstyle="butt"
        )
        marker = _marker(t, row.get("colour") or t["text"], 9.5, hollow=flagged)
        ax.plot([z], [i], ls="none", zorder=5, **marker)
        text = "%s %s = %sσ" % (_difference_text(row), row["unit"], _fmt(z, "+.1f"))
        text += "  flagged" if flagged else ""
        # 行名和它的数值写在坐标系左边，两行：名字，下面是"原单位的差 = 几个 σ"。数值不写在坐标系
        # 里面：那里它在某些数据下会压到零线、网格线或者别的行的线段，而左边这一栏在任何数据下都是空的。
        # The name of the row and its value go left of the axes, on two lines: the name, and below
        # it the difference in its own unit with its size in σ. The value is not written inside
        # the axes: there it would cross the zero line, a grid line or the bar of another row for
        # some data, whereas the column on the left is free whatever the data are.
        place = dict(xycoords=("axes fraction", "data"), ha="right", va="center")
        _note(ax, row["name"], (0.0, i), (-10, 6), fontsize=9.5, color=t["text"], **place)
        _note(ax, text, (0.0, i), (-10, -7), fontsize=F_NOTE, color=t["text2"], **place)
    if not band:
        return "dot = difference, bar = ±1σ"
    wordings = [
        "dot = difference, bar = ±1σ, shaded = within ±2σ",
        "bar = ±1σ, shaded = within ±2σ",
        "bar ±1σ, shaded ±2σ",
    ]
    room = ax.get_position().width * ax.figure.get_figwidth() + 0.15
    return _first_fit(ax.figure, wordings, F_SMALL, room)


def _speed_rows(data: Json, runs: dict[str, Json]) -> dict[str, Json]:
    """每条路径含输出的速度：mid（p50；旧格式里是整段的平均）, lo, hi（p05、p95）, intervals
    （每个输出间隔的 ns/day）, legacy, disturbed。
    The throughput of each arm, reporting included: mid (p50; the whole-run average in the older
    format), lo, hi (p05, p95), intervals (ns/day of every report interval), legacy and
    disturbed."""
    step_fs = _pos(_dig(data, "settings", "timestep_fs"))
    rows: dict[str, Json] = {}
    for key in ARMS:
        result = _dict(_dig(runs, key, "result"))
        mid = _pos(result.get("ns_per_day_p50"))
        legacy = mid is None
        mid = mid or _pos(result.get("ns_per_day_including_reporting"))
        if mid is None:
            continue
        # ns/day = 步长 (fs) x 86.4 / 每步毫秒数 / ns/day = time step (fs) x 86.4 / ms per step
        steps = [v for v in (_pos(x) for x in _list(result.get("interval_ms_per_step"))) if v]
        intervals = [step_fs * 86.4 / v for v in steps] if step_fs else []
        row = {"mid": mid, "lo": _pos(result.get("ns_per_day_p05")), "legacy": legacy}
        row.update(hi=_pos(result.get("ns_per_day_p95")), intervals=intervals)
        rows[key] = dict(row, disturbed=result.get("disturbed"))
    return rows


def _draw_speed(ax: Axes, t: Theme, data: Json, runs: dict[str, Json]) -> str:
    """含输出的速度：每条路径一行，点 = p50，粗线 = p05 到 p95，小点 = 每个输出间隔（线性横轴，从 0
    起）。每条路径只跑了一次，所以这里的比值只是一个读数，基准测试是 demo2。
    Throughput including reporting: one row per arm, dot = p50, bar = p05 to p95, small dots =
    every report interval (a linear x-axis that starts at zero). Each arm ran once, so the ratio
    here is a reading and no more; the benchmark is demo2."""
    rows = _speed_rows(data, runs)
    if not rows:
        _blank(ax, t, "No throughput record in this result.")
        return ""
    _style(ax, t, grid="x", spine="left")
    ratio = _pos(_dig(data, "comparison", "speed_ratio"))
    if ratio is None and len(rows) == 2:
        ratio = rows["on"]["mid"] / rows["off"]["mid"]
    labels = {}
    for key, row in rows.items():
        text = "%s ns/day" % _count(row["mid"])
        if key == "on" and ratio:
            text += "  (%s OFF)" % _times(ratio)
        if row["disturbed"] is True:
            text += "  disturbed"
        labels[key] = text
    width_pt = _axes_size_pt(ax)[0]
    widest = max(_text_width(ax.figure, text, 9.5, "bold") for text in labels.values())
    marks = [v for row in rows.values() for v in (row["mid"], row["hi"], *row["intervals"]) if v]
    x_max = max(marks) / (1.0 - min(0.5, (72.0 * widest + 22.0) / width_pt))
    _bar_axis(ax, max(marks), x_max, 5)
    ax.set_ylim(1.5, -0.5)
    ax.set_yticks([0, 1], ["OFF", "ON"], fontsize=9.5, color=t["text"])
    ax.set_xlabel(
        "ns/day, energy read-out of every report interval included", fontsize=F_SMALL, labelpad=5
    )
    for index, key in enumerate(ARMS):
        row = rows.get(key)
        if not row:
            place = dict(xycoords=("axes fraction", "data"), va="center")
            _placeholder(ax, t, "arm not available", (0.0, index), (8, 0), **place)
            continue
        y_dot, y_strip = index - 0.14, index + 0.24
        if row["lo"] and row["hi"]:
            ax.plot([row["lo"], row["hi"]], [y_dot, y_dot], color=t[key], lw=2.6, zorder=3)
        spread = [
            y_strip + ((j * 0.618034) % 1.0 - 0.5) * 0.20 for j in range(len(row["intervals"]))
        ]
        ax.scatter(row["intervals"], spread, s=9, color=t[key], alpha=0.45, linewidths=0, zorder=3)
        hollow = row["disturbed"] is True
        ax.plot([row["mid"]], [y_dot], ls="none", zorder=5, **_marker(t, t[key], hollow=hollow))
        right = max(v for v in (row["mid"], row["hi"], *row["intervals"]) if v)
        look = dict(ha="left", va="center", fontsize=9.5, color=t["text"], bbox=_knockout(t))
        look["fontweight"] = "normal" if hollow else "bold"
        _note(ax, labels[key], (right, y_dot), (10, 0), **look)
    counts = sorted({len(row["intervals"]) for row in rows.values() if row["intervals"]})
    if all(row["legacy"] for row in rows.values()):
        return "whole-run average, no percentiles (older file format); one run per arm"
    of = " of %s report intervals" % "/".join(str(n) for n in counts) if counts else ""
    return "dot = p50, bar = p05 to p95%s; one run per arm" % of


# demo1 存下来的帧（给演示网页用的那个文件），结构子图也从它算。
# The frames demo1 stores (the file written for the demo page); the structural panels are computed
# from it as well.
FRAMES_FILE = "demo1_frames.json"
# 轨迹短于这么长（ps）时，说明里写明它只采到局部的涨落。100 ns 是这里取的一个惯例值。
# Below this trajectory length (ps) the notes say that only local fluctuations are sampled. 100 ns
# is a convention chosen here.
SHORT_TRAJECTORY_PS = 100_000.0


def _decode_frames(record: Any, n_atoms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """把帧文件里一条路径的记录解码成 (时间 ps, 盒子 nm (帧, 3), 坐标 nm (帧, 原子, 3))；记录不完整或
    对不上时返回 None，不抛异常。
    Decode the record of one arm of the frames file into (times in ps, box in nm (frames, 3),
    coordinates in nm (frames, atoms, 3)); None, never an exception, when the record is
    incomplete or inconsistent.

    编码（demo1 写的）：int16 小端，base64；坐标 = 数值 / 32767 x 盒子边长。
    The encoding (as demo1 writes it): int16 little-endian in base64; coordinate = value / 32767 x
    box length."""
    times = [_num(v) for v in _list(_dig(record, "time_ps"))]
    boxes = [[_pos(v) for v in _list(row)] for row in _list(_dig(record, "box_nm"))]
    packed = _dig(record, "xyz")
    if not times or None in times or not isinstance(packed, str) or len(boxes) != len(times):
        return None
    if any(len(row) != 3 or None in row for row in boxes):
        return None
    try:
        raw = np.frombuffer(base64.b64decode(packed, validate=True), dtype="<i2")
    except (binascii.Error, ValueError):
        return None
    if n_atoms < 1 or raw.size != len(times) * n_atoms * 3:
        return None
    box = np.array(boxes, dtype=float)
    xyz = raw.reshape(len(times), n_atoms, 3).astype(float) / 32767.0 * box[:, None, :]
    return np.array(times, dtype=float), box, xyz


def _superpose(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """把 mobile（N x 3）用最优的刚体平移加旋转叠到 reference 上（Kabsch 算法），返回叠好的坐标。
    Superpose mobile (N x 3) on reference by the optimal rigid translation and rotation (the
    Kabsch algorithm) and return the superposed coordinates. O(N)."""
    centre_m, centre_r = mobile.mean(axis=0), reference.mean(axis=0)
    a, b = mobile - centre_m, reference - centre_r
    u, _, vt = np.linalg.svd(a.T @ b)
    # 行列式为负时翻转最后一个方向：只允许旋转，不允许镜像。
    # With a negative determinant the last direction is flipped: a rotation, never a reflection.
    sign = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    return a @ rotation + centre_r


def _rmsd_rmsf(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """一组原子的轨迹（帧, 原子, 3；nm）的两个量，单位 Å：每一帧叠到第一帧之后的 RMSD，和每个原子
    绕平均结构的 RMSF。
    Two quantities of a trajectory of some atoms (frames, atoms, 3; nm), both in Å: the RMSD of
    every frame after superposition on the first frame, and the RMSF of every atom about the mean
    structure.

    RMSF：先把每一帧叠到第一帧上求平均结构，再把每一帧叠到这个平均结构上、重新求平均（一次迭代），
    然后取每个原子到平均位置的距离的均方根。
    RMSF: every frame is superposed on the first one and the mean structure taken; every frame is
    then superposed on that mean and the mean taken again (one iteration); the root mean square
    of each atom's distance from its mean position follows."""
    first = xyz[0]
    onto_first = np.array([_superpose(frame, first) for frame in xyz])
    rmsd = np.sqrt(((onto_first - first) ** 2).sum(axis=2).mean(axis=1))
    mean = onto_first.mean(axis=0)
    onto_mean = np.array([_superpose(frame, mean) for frame in xyz])
    mean = onto_mean.mean(axis=0)
    rmsf = np.sqrt(((onto_mean - mean) ** 2).sum(axis=2).mean(axis=0))
    return 10.0 * rmsd, 10.0 * rmsf


def _structure(results_dir: str | None) -> Json:
    """从 results_dir 里的 demo1_frames.json 算出结构子图要画的东西；任何一步不成都不抛异常，原因
    写在 reason 里。
    What the structural panels draw, computed from demo1_frames.json in results_dir; no step
    raises, and the reason for a missing result is kept in reason.

    返回 arms（每条路径：time_ps, rmsd, rmsf，单位 ps 和 Å）, resid（每个 C-alpha 的残基号）,
    chain, n_ca, selection（文件自己对选了哪些原子的说明）, reason（画不出来的原因，画得出来时
    是 ""）。每条路径各自以它存下来的第一帧为参照。
    Returns arms (for each arm: time_ps, rmsd and rmsf, in ps and Å), resid (the residue number of
    every C-alpha), chain, n_ca, selection (what the file itself says about the atoms it holds)
    and reason (why nothing can be drawn; "" when something can). Each arm is referred to its own
    first stored frame."""
    out: Json = {"arms": {}, "resid": [], "chain": [], "n_ca": 0, "selection": "", "reason": ""}
    if not results_dir:
        out["reason"] = "no results folder was given, so %s was not looked for" % FRAMES_FILE
        return out
    path = os.path.join(results_dir, FRAMES_FILE)
    if not os.path.isfile(path):
        out["reason"] = "%s is not next to the JSON" % FRAMES_FILE
        return out
    try:
        frames = _as_data(path)
    except (OSError, ValueError) as err:
        out["reason"] = "%s could not be read (%s)" % (FRAMES_FILE, type(err).__name__)
        return out
    out["selection"] = _clip(frames.get("selection") or "", 60)
    names = _list(_dig(frames, "atoms", "name"))
    n_atoms = len(_list(_dig(frames, "atoms", "element")))
    picked = [index for index, name in enumerate(names) if name == "CA"]
    if len(picked) < 4:
        what = " (its selection: %s)" % out["selection"] if out["selection"] else ""
        out["reason"] = "%s holds fewer than four C-alpha atoms%s" % (FRAMES_FILE, what)
        return out
    resid, chain = _list(_dig(frames, "atoms", "resid")), _list(_dig(frames, "atoms", "chain"))
    out["resid"] = [resid[i] if i < len(resid) else None for i in picked]
    out["chain"] = [str(chain[i]) if i < len(chain) else "" for i in picked]
    out["n_ca"] = len(picked)
    for key in ARMS:
        decoded = _decode_frames(_dig(frames, "arms", key), n_atoms)
        if decoded is None or len(decoded[0]) < 2:
            continue
        times, box, xyz = decoded
        ca = xyz[:, picked, :]
        # 沿着链把相邻的 C-alpha 用最小镜像接起来：就算文件里的分子被周期性边界切开，也是完整的。
        # Neighbouring C-alpha atoms are joined along the chain by the minimum image, so that
        # the molecule is whole even if the file holds it cut by the periodic boundary.
        steps = np.diff(ca, axis=1)
        steps -= box[:, None, :] * np.round(steps / box[:, None, :])
        ca = np.concatenate([ca[:, :1], ca[:, :1] + np.cumsum(steps, axis=1)], axis=1)
        rmsd, rmsf = _rmsd_rmsf(ca)
        if not (np.all(np.isfinite(rmsd)) and np.all(np.isfinite(rmsf))):
            continue
        out["arms"][key] = {"time_ps": times.tolist(), "rmsd": rmsd.tolist(), "rmsf": rmsf.tolist()}
    if not out["arms"]:
        out["reason"] = "%s holds no arm with at least two decodable frames" % FRAMES_FILE
    return out


def _structure_span(structure: Json) -> tuple[float, int] | None:
    """结构子图覆盖的轨迹：（最后一帧的时间 ps, 每条路径的帧数里最小的那个）；没有数据时是 None。
    The trajectory the structural panels cover: (the time of the last frame in ps, the smallest
    number of frames of an arm); None without data."""
    arms = _dict(structure.get("arms"))
    if not arms:
        return None
    return max(arm["time_ps"][-1] for arm in arms.values()), min(
        len(arm["rmsd"]) for arm in arms.values()
    )


def _draw_rmsd(ax: Axes, t: Theme, structure: Json) -> str:
    """C-alpha 的 RMSD 随时间的变化：每一帧先最优叠合到这条路径存下来的第一帧上；两条路径各一条线，
    纵轴从 0 起。
    The C-alpha RMSD against time: every frame is first superposed optimally on the first stored
    frame of its arm; one line per arm, and the y-axis starts at zero."""
    arms = _dict(structure.get("arms"))
    if not arms:
        _blank(ax, t, "No structural panel: %s." % (structure.get("reason") or "no frames"))
        return ""
    _style(ax, t, grid="y", spine="bottom")
    top, end = 0.0, 0.0
    for key in ARMS:
        arm = arms.get(key)
        if not arm:
            continue
        look = dict(color=t[key], lw=2.0, zorder=3 + ARMS.index(key))
        ax.plot(arm["time_ps"], arm["rmsd"], **look)
        top, end = max(top, max(arm["rmsd"])), max(end, arm["time_ps"][-1])
    ax.set_xlim(0.0, end * 1.005)
    ax.set_ylim(0.0, max(top, 0.1) * 1.22)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("time (ps)", fontsize=F_SMALL, labelpad=5)
    # 每条线末端的数值写在右边、坐标系外面；两个数离得太近时上下各挪开一点。
    # The last value of each line is written at its right end, outside the axes; when the two
    # lie too close they are moved apart a little.
    last = {key: arm["rmsd"][-1] for key, arm in arms.items()}
    to_px = ax.transData.transform
    upper = max(last, key=lambda key: last[key])
    nudge = 0.0
    if len(last) == 2:
        apart = abs(to_px((end, last["off"]))[1] - to_px((end, last["on"]))[1])
        nudge = 6.0 if apart * 72.0 / ax.figure.dpi < 11.0 else 0.0
    for key, value in last.items():
        look = dict(ha="left", va="center", fontsize=F_NOTE, color=t["text2"])
        shift = (5, nudge if key == upper else -nudge)
        _note(ax, "%s %s Å" % (ARM_SHORT[key], _fmt(value)), (end, value), shift, **look)
    first = min(arm["time_ps"][0] for arm in arms.values())
    # 线末端的数是最后一帧的值，不是最大值：副标题里写明它是哪一帧。按子图的宽度取放得下的最长写法。
    # The number at the end of a line is the value of the last frame and not the maximum: the
    # sub-title says which frame that is. The longest wording that fits the panel is used.
    ends = sorted({arm["time_ps"][-1] for arm in arms.values()})
    when = " (%g ps)" % ends[0] if len(ends) == 1 else ""
    wordings = [
        "after optimal superposition on the first stored frame of each arm (t = %g ps); "
        "end labels = last frame%s" % (first, when),
        "superposed on each arm's first stored frame (%g ps); end labels = last frame%s"
        % (first, when),
        "superposed on each arm's first frame (%g ps); labels = last frame%s" % (first, when),
        "superposed on each arm's first frame; labels = last frame%s" % when,
    ]
    room = ax.get_position().width * ax.figure.get_figwidth() + 0.15
    return _first_fit(ax.figure, wordings, F_SMALL, room)


def _draw_rmsf(ax: Axes, t: Theme, structure: Json) -> str:
    """每个残基的 C-alpha RMSF：两条路径画在同一根轴上（OFF 宽线在下，ON 窄线在上，重合时两种颜色都
    看得见），纵轴从 0 起。
    The C-alpha RMSF of every residue: both arms on one axis (OFF as a wide line below and ON as a
    narrow one on top, so that both colours stay visible where they coincide), and the y-axis
    starts at zero."""
    arms = _dict(structure.get("arms"))
    if not arms:
        _blank(ax, t, "No structural panel: %s." % (structure.get("reason") or "no frames"))
        return ""
    _style(ax, t, grid="y", spine="bottom")
    resid = [_num(v) for v in structure["resid"]]
    chains = structure["chain"]
    # 只有一条链、残基号又是递增的时候，横轴就是残基号；否则用文件里的顺序号。
    # With a single chain and increasing residue numbers the x-axis is the residue number;
    # otherwise it is the position in the file.
    numbered = (
        None not in resid
        and len(set(chains)) <= 1
        and all(b > a for a, b in zip(resid, resid[1:], strict=False))
    )
    xs = resid if numbered else list(range(1, len(resid) + 1))
    top = 0.0
    for key in ARMS:
        arm = arms.get(key)
        if not arm:
            continue
        look = dict(color=t[key], zorder=3 + ARMS.index(key), solid_joinstyle="round")
        ax.plot(xs, arm["rmsf"], lw=3.0 if key == "off" else 1.4, **look)
        top = max(top, max(arm["rmsf"]))
    if not numbered:  # 链与链之间画一条细线 / a hairline between two chains
        for k in range(1, len(chains)):
            if chains[k] != chains[k - 1]:
                ax.axvline(xs[k] - 0.5, color=t["axis"], lw=0.9, zorder=1)
    reach = max(xs) - min(xs) or 1.0
    ax.set_xlim(min(xs) - 0.01 * reach, max(xs) + 0.01 * reach)
    ax.set_ylim(0.0, max(top, 0.1) * 1.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    label = "residue number" if numbered else "C-alpha atom, in file order (lines: chain breaks)"
    ax.set_xlabel(label, fontsize=F_SMALL, labelpad=5)
    text = "fluctuation about the mean structure of each arm"
    if len(arms) == 2:
        off, on = np.array(arms["off"]["rmsf"]), np.array(arms["on"]["rmsf"])
        if off.std() > 0.0 and on.std() > 0.0:
            text += "; correlation between the arms r = %s" % _fmt(np.corrcoef(off, on)[0, 1])
    return text


def _validation_headline(
    data: Json,
    runs: dict[str, Json],
    simulated: bool,
    errors: Json,
    structure: Json | None = None,
) -> str:
    """demo1 图的标题（见 _validation_sentences）。
    The title of the demo1 figure (see _validation_sentences)."""
    return _validation_sentences(data, runs, simulated, errors, structure)[0]


def _validation_sentences(
    data: Json,
    runs: dict[str, Json],
    simulated: bool,
    errors: Json,
    structure: Json | None = None,
) -> tuple[str, str]:
    """demo1 图的 (标题, 导语)。标题：两条路径后半段的平均温度、平均密度是否在 2σ 以内，各差几倍 σ
    （σ 是合并块标准误）。导语：差值本身（带单位）、样本数，有帧文件时再加一句骨架离起始结构多远。
    (title, lead) of the demo1 figure. The title: whether the mean temperature and the mean
    density of the two arms agree within 2σ over the second half and by how many σ each differs
    (σ being the combined block standard error). The lead: the differences themselves with their
    units, the number of samples and, with a frames file, how far the backbone moved from its
    starting structure.

    有块标准误时，标题说差值是几倍 σ、是否都在 2σ 以内；只有朴素标准误时（旧文件、样本太少）只陈述
    差值，不下结论，因为朴素标准误偏小。速度不进标题：每条路径只跑了一次。errors: JSON 的 errors 块；
    structure: _structure 的结果。
    With block standard errors the title says how many σ the differences are and whether all lie
    within 2σ; with naive errors only (an older file, too few samples) it states the differences
    and no verdict, because the naive error is too small. Speed stays out of the title: each arm
    ran once. errors: the errors block of the JSON; structure: what _structure returns."""
    if simulated:
        return SIMULATED_HEADLINE, ""
    if not runs:
        return "No demo1 trajectory data found: nothing was measured", ""
    # 结构：只报数（每条路径的 RMSD 最大到多少、轨迹多长），不说"稳定"或"一样"。
    # The structure: numbers only (the largest RMSD of each arm and the length of the
    # trajectory), without calling anything stable or equal.
    moved = ""
    arms = _dict(_dict(structure).get("arms"))
    span = _structure_span(_dict(structure))
    if arms and span:
        peaks = " and ".join(
            "%s Å (%s)" % (_fmt(max(arms[key]["rmsd"]), ".1f"), ARM_SHORT[key])
            for key in ARMS
            if key in arms
        )
        moved = "Cα RMSD from the first frame reaches at most %s over %g ps" % (peaks, span[0])
    if len(runs) < 2:
        only, other = ("stock OpenMM (OFF)", "on") if "off" in runs else ("cuPotential ON", "off")
        why = "failed (see the note below)" if errors.get(other) else "has no data in this result"
        title = "Trajectory of %s only: the %s arm %s" % (only, ARM_SHORT[other], why)
        return title, moved + "." if moved else ""
    rows = [row for row in _validation_differences(data, runs) if row["name"] != "Potential energy"]
    if not rows:
        return "ON against OFF: no common observable in this result", moved + "." if moved else ""
    counts = [len(_second_half(_list(_dig(runs[key], "series", "temperature_k")))) for key in ARMS]
    if not all(counts):
        size = ""
    elif counts[0] == counts[1]:
        size = " (%d samples per arm)" % counts[0]
    else:
        size = " (%d and %d samples)" % (counts[0], counts[1])
    judged = [row for row in rows if row["z"] is not None]
    if len(judged) == len(rows):
        facts = ["%s by %sσ" % (row["name"].lower(), _fmt(abs(row["z"]), ".1f")) for row in rows]
        within = all(abs(row["z"]) <= 2.0 for row in rows)
        verdict = (
            "ON and OFF agree within 2σ over the second half"
            if within
            else "ON and OFF differ by more than 2σ over the second half"
        )
        told = "mean %s" % ", mean ".join(facts)
        title = "%s: %s (σ = combined block standard error)" % (
            verdict,
            told.replace(" by ", " differs by ", 1),
        )
        values = ", ".join(
            "%s %s %s" % (row["name"].lower(), _difference_text(row), row["unit"]) for row in rows
        )
        lead = "ON − OFF: %s%s" % (values, size)
        return title, "; ".join(part for part in (lead, moved) if part) + "."
    facts = []
    for row in rows:
        mean_off = _run_mean(runs["off"], "density_g_ml")[0]
        if row["name"] == "Density" and mean_off:
            facts.append("mean density by %s%%" % _fmt(100.0 * abs(row["diff"]) / mean_off))
        else:
            facts.append(
                "mean %s by %s %s"
                % (row["name"].lower(), _fmt(abs(row["diff"]), ".1f"), row["unit"])
            )
    told = " and ".join(facts).replace(" by ", " differs by ", 1)
    title = "ON against OFF over the second half%s: %s; no block errors, so no verdict" % (
        size,
        told,
    )
    return title, moved + "." if moved else ""


def _validation_inputs(
    json_path_or_data: Json | str, results_dir: str | None
) -> tuple[Json, dict[str, Json], Json]:
    """validation_headline 和 validation_lead 共用的准备工作：读 JSON、时间序列和帧文件。
    The preparation validation_headline and validation_lead share: the JSON, the time series and
    the frames file are read."""
    source = _as_data(json_path_or_data)
    given_dir = results_dir
    if results_dir is None:
        given_path = not isinstance(json_path_or_data, dict)
        results_dir = (
            os.path.dirname(os.path.abspath(os.fspath(json_path_or_data)))
            if given_path
            else DEFAULT_RESULTS
        )
        given_dir = results_dir if given_path else None
    return source, _validation_runs(source, results_dir), _structure(given_dir)


def validation_headline(json_path_or_data: Json | str, results_dir: str | None = None) -> str:
    """plot_validation 会写在图顶的那句标题（由数据算出）；给测试和网页用。
    The title that plot_validation writes at the top of the figure (computed from the data); for
    tests and for the demo page."""
    source, runs, structure = _validation_inputs(json_path_or_data, results_dir)
    simulated = bool(_dig(source, "environment", "simulated"))
    return _validation_headline(source, runs, simulated, _dict(source.get("errors")), structure)


def validation_lead(json_path_or_data: Json | str, results_dir: str | None = None) -> str:
    """plot_validation 写在标题下面的那句导语（次要的数，由数据算出）；没有时是 ""。
    The lead that plot_validation writes below the title (the secondary numbers, computed from
    the data); "" when there is none."""
    source, runs, structure = _validation_inputs(json_path_or_data, results_dir)
    simulated = bool(_dig(source, "environment", "simulated"))
    errors = _dict(source.get("errors"))
    return _validation_sentences(source, runs, simulated, errors, structure)[1]


def _validation_subtitle(data: Json, runs: dict[str, Json]) -> str:
    """demo1 图的副标题：有哪几条路径、体系、系综、时长和步长、输出间隔。
    The sub-title of the demo1 figure: which arms there are, the system, the ensemble, the length,
    the time step and the report interval."""
    st = _dict(data.get("settings"))
    # 第一句按实际有的路径写：只有一条路径时不说"两个引擎"。
    # The opening follows the arms that are there: with one arm it does not say two engines.
    if len(runs) >= 2:
        parts = ["Same start, same settings, two engines, one run each"]
    elif runs:
        only = "Stock OpenMM (OFF)" if "off" in runs else "cuPotential ON"
        parts = ["%s only, one run" % only]
    else:
        parts = ["No run on record"]
    if data.get("system"):
        parts.append(_clip(data["system"], 70))
    if _num(data.get("n_atoms")):
        parts.append("%s atoms" % _count(data["n_atoms"]))
    run = [
        str(data["ensemble"]).upper() if data.get("ensemble") else None,
        "%g ps per arm" % st["ps"] if _num(st.get("ps")) else None,
        "%g fs time step" % st["timestep_fs"] if _num(st.get("timestep_fs")) else None,
        "a sample every %g ps" % st["report_ps"] if _num(st.get("report_ps")) else None,
    ]
    if any(run):
        parts.append(", ".join(r for r in run if r))
    return "  ·  ".join(parts)


def _validation_notes(
    data: Json, runs: dict[str, Json], rows: Sequence[Json], structure: Json | None = None
) -> list[str]:
    """demo1 图下方的说明：哪条路径失败或缺时间序列、哪条受了干扰、误差是什么、结构子图说明了什么又
    没说明什么、速度怎么读。
    The notes below the demo1 figure: an arm that failed or lacks its time series, an arm that
    was disturbed, what the errors are, what the structural panels do and do not show, and how
    the speed is to be read. structure: what _structure returns."""
    notes: list[str] = []
    for key in ARMS:
        error = _dig(data, "errors", key)
        if error:
            notes.append("%s arm failed: %s" % (ARM_SHORT[key], _clip(error, 200)))
        elif key in runs and not runs[key]["series"]:
            notes.append(
                "%s: the time series %s was not found next to the JSON, so only the stored "
                "means could be used." % (ARM_SHORT[key], runs[key]["csv"])
            )
    disturbed = [ARM_SHORT[k] for k in ARMS if _dig(runs, k, "result", "disturbed") is True]
    if disturbed:
        notes.append(
            "Another load was seen on the GPU before or after the %s run (disturbed): its "
            "throughput is drawn hollow and is not a clean reading. Temperature and density do "
            "not depend on how fast the run went." % " and the ".join(disturbed)
        )
    kinds = {kind for row in rows for kind in row["kinds"] if kind}
    if kinds and kinds <= {"block", "block*"}:
        text = (
            "± values are block standard errors: the second half is cut into %d blocks and the "
            "standard error of the %d block means is taken, which allows for correlation "
            "between successive samples. With %d blocks the error itself is known to about "
            "35 %% only." % (N_BLOCKS, N_BLOCKS, N_BLOCKS)
        )
        if "block*" in kinds:
            text += (
                " This file stores no sem_block (%s); the figure computed it from the CSV."
                % OLDER_FORMAT
            )
        notes.append(text)
    elif kinds:
        notes.append(
            "± values are naive standard errors (samples treated as independent): they understate "
            "the true uncertainty, so no difference is expressed in σ and no verdict is drawn."
        )
    notes.append(
        "The two arms use different random streams and are not expected to match sample by "
        "sample; what is compared is the mean and the distribution over the second half."
    )
    record = _dict(structure)
    span = _structure_span(record)
    if span:
        length, frames = span
        text = (
            "Structural panels (from %s): %d C-alpha atoms, %d stored frames per arm over %g ps, "
            "each arm referred to its own first stored frame. They show how far the backbone "
            "moved from that frame and which residues move most over this length."
            % (FRAMES_FILE, record["n_ca"], frames, length)
        )
        if len(record["arms"]) == 2:
            # 这个比较说明了什么、没说明什么：两条曲线相近不等于两个引擎采到同一个系综。
            # What the comparison does and does not show: curves that lie close together are not
            # the same thing as two engines sampling one ensemble.
            text += (
                " They do not show that the two engines sample the same ensemble: the arms "
                "diverge from the first steps on (different random streams), and two "
                "trajectories of one engine would differ in the same way."
            )
        else:
            text += " Only one arm has frames, so there is nothing to compare it with."
        if length < SHORT_TRAJECTORY_PS:
            text += (
                " A trajectory of %g ps samples local fluctuations only; slower conformational "
                "changes are outside its reach." % length
            )
        missing = [ARM_SHORT[key] for key in ARMS if key in runs and key not in record["arms"]]
        if missing:
            text += " No frames could be decoded for %s." % " and ".join(missing)
        notes.append(text)
    elif runs and record.get("reason"):
        notes.append("No structural panels (C-alpha RMSD and RMSF): %s." % record["reason"])
    if any(
        _dig(runs, key, "result", "ns_per_day_p50")
        or _dig(runs, key, "result", "ns_per_day_including_reporting")
        for key in ARMS
    ):
        note = (
            _dig(data, "comparison", "speed_ratio_note")
            or "one run per arm; demo2 is the benchmark"
        )
        notes.append(
            "Throughput here includes one energy read-out per report interval and is a single "
            "reading, not a benchmark: %s." % _clip(note, 80)
        )
    return notes


def _validation_table(
    data: Json,
    runs: dict[str, Json],
    rows: Sequence[Json],
    simulated: bool,
    structure: Json | None = None,
) -> list[list[Any]]:
    """demo1 图的表格视图：每条路径一行，然后是两条路径之差、每一帧的 RMSD、每个残基的 RMSF。
    The table view of the demo1 figure: one row per arm, then the differences between the arms,
    the RMSD of every frame and the RMSF of every residue."""
    header = (
        "engine samples_second_half temperature_mean_k temperature_sem_k temperature_sem_kind "
        "density_mean_g_ml density_sem_g_ml density_sem_kind potential_mean_kj_mol "
        "potential_sem_kj_mol potential_sem_kind ns_per_day_p50 ns_per_day_p05 ns_per_day_p95 "
        "ns_per_day_including_reporting report_intervals disturbed time_series_csv simulated"
    )
    table: list[list[Any]] = [header.split()]
    speeds = _speed_rows(data, runs)
    for key, run in runs.items():
        counted = len(_second_half(_list(_dig(run, "series", "temperature_k"))))
        row: list[Any] = [key, int(_num(_dig(run, "result", "samples")) or counted) or None]
        for _, column, _, _, _, _ in OBSERVABLES:
            row += [*_run_mean(run, column)]
        result = _dict(run["result"])
        row += [
            _num(result.get(name))
            for name in ("ns_per_day_p50", "ns_per_day_p05", "ns_per_day_p95")
        ]
        row += [_num(result.get("ns_per_day_including_reporting"))]
        row += [len(_dict(speeds.get(key)).get("intervals", [])) or None, result.get("disturbed")]
        table.append(row + [run["csv"] if run["series"] else None, simulated])
    table += [
        [],
        [
            "observable",
            "unit",
            "on_minus_off",
            "on_minus_off_in_combined_block_sem",
            "sem_kind_off",
            "sem_kind_on",
        ],
    ]
    for item in rows:
        table.append([item["name"], item["unit"], item["diff"], item["z"], *item["kinds"]])
    ratio = _num(_dig(data, "comparison", "speed_ratio"))
    table += [
        [],
        ["speed_ratio_on_over_off", "note"],
        [ratio, _dig(data, "comparison", "speed_ratio_note")],
    ]
    arms = _dict(_dict(structure).get("arms"))
    if arms:
        table += [[], ["engine", "time_ps", "ca_rmsd_from_first_frame_angstrom"]]
        for key, arm in arms.items():
            table += [[key, x, y] for x, y in zip(arm["time_ps"], arm["rmsd"], strict=False)]
        table += [[], ["engine", "chain", "residue", "ca_rmsf_angstrom"]]
        places = list(zip(structure["chain"], structure["resid"], strict=False))
        for key, arm in arms.items():
            table += [[key, *place, y] for place, y in zip(places, arm["rmsf"], strict=False)]
    return table


def plot_validation(
    json_path_or_data: Json | str,
    results_dir: str | None = None,
    out_png: str | None = None,
    theme: str = "light",
) -> str:
    """画 demo1 的"同一个物理"图并返回 PNG 的路径；同时写出同名的 .svg 和 .csv。
    Draw the "same physics" figure of demo1 and return the path of the PNG; an .svg and a .csv of
    the same name are written next to it.

    json_path_or_data: demo1_simple_md.json 的路径或它的内容；results_dir: demo1_off.csv /
    demo1_on.csv 和 demo1_frames.json 所在目录（缺省：JSON 所在目录）；out_png: 输出文件（缺省：
    results_dir/demo1_simple_md.png）。
    json_path_or_data: the path of demo1_simple_md.json or its content; results_dir: the folder
    holding demo1_off.csv / demo1_on.csv and demo1_frames.json (default: the folder of the JSON);
    out_png: the output file (default: results_dir/demo1_simple_md.png).

    上两排：温度、密度随时间的变化和后半段的分布；第三排：两条路径之差（以合并块标准误为单位）和
    含输出的速度（p50，p05 到 p95）；第四排（有 demo1_frames.json 而且里面有 C-alpha 时）：C-alpha
    的 RMSD 随时间的变化、每个残基的 RMSF。
    Rows 1 and 2: temperature and density against time with their distributions over the second
    half; row 3: the difference between the arms in units of the combined block standard error,
    and the throughput including reporting (p50, p05 to p95); row 4 (with a demo1_frames.json
    that holds C-alpha atoms): the C-alpha RMSD against time and the RMSF of every residue."""
    t = _theme(theme)
    source = _as_data(json_path_or_data)
    frames_dir = results_dir
    if results_dir is None:
        given_path = not isinstance(json_path_or_data, dict)
        results_dir = (
            os.path.dirname(os.path.abspath(os.fspath(json_path_or_data)))
            if given_path
            else DEFAULT_RESULTS
        )
        # 只给了数据、没给目录时不去默认目录里找帧文件：那里的帧不一定属于这份数据。
        # With data and no folder the frames file is not looked for in the default folder: the
        # frames there need not belong to these data.
        frames_dir = results_dir if given_path else None
    if out_png is None:
        out_png = os.path.join(results_dir, "demo1_simple_md.png")
    with plt.rc_context(RC):
        env = _dict(source.get("environment"))
        simulated = bool(env.get("simulated"))
        runs = _validation_runs(source, results_dir)
        differences = _validation_differences(source, runs)
        structure = _structure(frames_dir) if runs else {"arms": {}, "reason": ""}
        structural = bool(structure["arms"])
        notes = _validation_notes(source, runs, differences, structure)
        cv = _Canvas(t, 13.5)
        row_h, row_3, row_4 = 2.35, 1.30, 2.05
        body_h = 2.0 * (HEAD + row_h) + 0.40 + XBAND + 0.10
        body_h += HEAD_COMPACT + row_3 + XBAND + 0.10
        body_h += HEAD_COMPACT + row_4 + XBAND + 0.10 if structural else 0.0
        errors = _dict(source.get("errors"))
        headline, lead = _validation_sentences(source, runs, simulated, errors, structure)
        subtitle = _validation_subtitle(source, runs)
        # 只有带时间序列的路径才画得出来；只有存下来的平均值的那条不进图例。
        # Only an arm with a time series can be drawn; one with stored means alone stays out of
        # the legend.
        drawn = [
            key
            for key in ARMS
            if key in runs and (runs[key]["series"] or key in _speed_rows(source, runs))
        ]
        reproduce = str(_dig(source, "settings", "reproduce") or "")
        top = _frame(cv, headline, subtitle, notes, env, body_h, drawn, reproduce, lead)
        left, right, gap, dist_w = 1.0, 0.45, 0.35, 2.7
        width = cv.width - left - right - gap - dist_w
        # 这两句只说文件里看得到的事实，不猜原因。
        # Both messages state only what the files show; they do not guess at a cause.
        nvt = str(source.get("ensemble") or "").lower() == "nvt"
        no_temperature = (
            "No temperature samples: no time series with finite temperatures was found next to "
            "the JSON."
        )
        no_density = "No finite density samples in the time series" + (
            " (the run is recorded as NVT)." if nvt else "."
        )
        missing = {"temperature_k": no_temperature, "density_g_ml": no_density}
        by_name = {row["name"]: row for row in differences}
        for i, (name, column, unit, digits, _, _) in enumerate(OBSERVABLES[:2]):
            y = top + HEAD + i * (row_h + 0.40 + HEAD)
            ax, ax_dist = (
                cv.axes(left, y, width, row_h),
                cv.axes(left + width + gap, y, dist_w, row_h),
            )
            title = "%s   %s (%s)" % ("ab"[i], name, unit)
            # 恒温器的设定值只有文件里记着才画（settings.temperature_k）；不在代码里写死一个温度。
            # The set-point of the thermostat is drawn only when the file records it
            # (settings.temperature_k); no temperature is written into the code.
            target = _num(_dig(source, "settings", "temperature_k"))
            setpoint = target if column == "temperature_k" else None
            args = (runs, column, unit, digits, missing[column], by_name.get(name), setpoint)
            _panel([ax, ax_dist], t, title, _draw_trace, *args)
            if ax.lines:
                ax.set_xlabel("time (ps)", fontsize=F_SMALL, labelpad=5)
        y = top + 2.0 * (HEAD + row_h) + 0.40 + XBAND + 0.10 + HEAD_COMPACT
        # 左边留出一栏给行名和它下面的数值（_draw_sigma 把它们写在坐标系外面）。
        # A column is kept on the left for the row names with the values below them (_draw_sigma
        # writes them outside the axes).
        ax_sigma = cv.axes(left + 1.5, y, 4.0, row_3)
        title = "c   ON − OFF, in block standard errors"
        _panel(ax_sigma, t, title, _draw_sigma, differences, compact=True)
        x_speed = left + 0.95 + 4.55 + 1.05
        ax_speed = cv.axes(x_speed, y, cv.width - right - x_speed, row_3)
        title = "d   Throughput including reporting (ns/day)"
        _panel(ax_speed, t, title, _draw_speed, source, runs, compact=True)
        if structural:
            # ---- 第四排：结构 / row 4: structure ----
            y += row_3 + XBAND + 0.10 + HEAD_COMPACT
            rmsd_w = 4.70
            ax_rmsd = cv.axes(left, y, rmsd_w, row_4)
            span = _structure_span(structure)
            over = " over %g ps" % span[0] if span else ""
            title = "e   Cα RMSD from the first frame%s (Å)" % over
            _panel(ax_rmsd, t, title, _draw_rmsd, structure, compact=True)
            x_rmsf = left + rmsd_w + 1.25
            ax_rmsf = cv.axes(x_rmsf, y, cv.width - right - x_rmsf, row_4)
            title = "f   Cα RMSF per residue%s (Å)" % over
            _panel(ax_rmsf, t, title, _draw_rmsf, structure, compact=True)
        png_path = _save(cv, out_png)
    table = _validation_table(source, runs, differences, simulated, structure)
    _write_csv(_csv_path(png_path, theme), table)
    return png_path


# ==============================================================================================
# 7. 命令行 / command line
# ==============================================================================================


def _kind(data: Json) -> str:
    """认出一个 JSON 是哪个 demo 的结果："md"、"fep"、"binding"、"validation"，认不出来返回 ""。
    Recognise which demo a JSON belongs to: "md", "fep", "binding" (the binding summary of demo3),
    "validation", or "" when it is none."""
    if data.get("kind") == "md_on_off":
        return "md"
    if data.get("kind") == "fep_on_off":
        return "fep"
    if data.get("kind") == "fep_binding":
        return "binding"
    if isinstance(data.get("results"), dict) and "ensemble" in data:
        return "validation"
    return ""


def redraw(target: str, theme: str = "light") -> list[str]:
    """重画 target（结果目录或单个 JSON 文件）对应的图，返回写出的 PNG 路径。
    Redraw the figures of target and return the PNG paths written: target is a results folder
    (every JSON in it that is recognised) or a single JSON file.

    深色主题的文件名加 _dark 后缀，两种主题的图可以并存。
    The dark theme adds _dark to the file name, so that the figures of both themes can coexist."""
    target = os.path.abspath(target)
    if os.path.isfile(target):
        paths = [target]
    else:
        paths = sorted(
            os.path.join(target, name) for name in os.listdir(target) if name.endswith(".json")
        )
    written: list[str] = []
    for path in paths:
        try:
            data = _as_data(path)
        except (OSError, ValueError) as err:
            print("skipped %s: %s: %s" % (path, type(err).__name__, err), file=sys.stderr)
            continue
        kind = _kind(data)
        out_png = os.path.splitext(path)[0] + ("" if theme == "light" else "_" + theme) + ".png"
        if kind == "md":
            written.append(plot_md(data, out_png, theme))
        elif kind == "fep":
            written.append(plot_fep(data, out_png, theme))
        elif kind == "binding":
            written.append(plot_binding(data, os.path.dirname(path), out_png, theme))
        elif kind == "validation":
            written.append(plot_validation(data, os.path.dirname(path), out_png, theme))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口；返回进程的退出码（0 = 至少画出了一张图）。
    The command-line entry point; returns the exit code of the process (0 = at least one figure
    was drawn)."""
    parser = argparse.ArgumentParser(
        description="Redraw the ON/OFF figures from the JSON files of demo1 / demo2 / demo3 "
        "(no GPU needed). "
        "/ 从 demo1 / demo2 / demo3 的 JSON 重新画图（不需要 GPU）。"
    )
    target_help = (
        "结果目录或单个 JSON 文件 / a results folder or a single JSON file (default: %(default)s)"
    )
    parser.add_argument("target", nargs="?", default=DEFAULT_RESULTS, help=target_help)
    theme_help = "浅色或深色背景 / light or dark surface"
    parser.add_argument("--theme", default="light", choices=sorted(THEMES), help=theme_help)
    args = parser.parse_args(argv)
    if not os.path.exists(args.target):
        print("[中] 找不到 %s：先运行 demo，或者把结果目录 / JSON 文件作为参数给出。" % args.target)
        print(
            "[EN] %s does not exist: run a demo first, or pass a results folder / JSON file."
            % args.target
        )
        return 1
    written = redraw(args.target, args.theme)
    for path in written:
        print("wrote %s (+ .svg, .csv)" % path)
    if not written:
        names = "demo1_simple_md.json, demo2_md_on_off.json, demo3_fep_<leg>.json"
        print("[中] %s 里没有认得的 demo JSON（%s）。" % (args.target, names))
        print("[EN] no demo JSON recognised in %s (%s)." % (args.target, names))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
