#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
report_results.py -- 把结果文件变成一份给人读的结果报告（Markdown，中英双语）
                     Turn the result files into a results report for people (Markdown, bilingual)
==============================================================================================

[中文]
用途
    三个 demo 把测到的东西写成 JSON（demo1_simple_md.json、demo2_md_on_off.json、
    demo3_fep_complex.json、demo3_fep_solvent.json、demo3_fep_binding.json）。图和网页把它们画
    出来；本脚本把它们写成一份从头读到尾的报告：先是结论（打开文件第一屏就是结果），然后是每个
    demo 的表、标记和说明是什么意思、什么时候在什么机器上测的、和另一次运行相比差多少、文件都在
    哪里。报告里的每个数都是从结果文件算出来的，带着它是什么和它的单位；文件里没有的数写成 n/a
    并说明原因，从不编造。

怎么用（在项目目录里；不需要 GPU，也不需要 conda 环境：只用标准库，Python 3.10 或更新）
    python report_results.py                              # 读 results/，写 results/REPORT.md
    python report_results.py results --compare results_archive/<某次运行> --also RESULTS.local.md
    bash in_env.sh python report_results.py DIR --out FILE --lang en --quiet

    RESULTS_DIR       结果目录，默认是项目的 results/
    --compare DIR     另一次运行的结果目录：加一节两次运行的对照
    --out FILE        报告写到哪里，默认是 RESULTS_DIR/REPORT.md
    --also FILE       再写一份一模一样的（项目根目录的 RESULTS.local.md 就是这样来的）
    --lang            zh、en 或 both（默认 both：每个标题和每句话都有中文和英文，表格只有一份）
    --quiet           不在控制台打印小结
    --allow-unignored 允许把报告写到 git 不忽略的位置（见下面"许可证"）

许可证：git 说目标位置没有被忽略时，默认什么都不写
    cuPotential 是预发布软件；许可证第 2.12 条规定，未经 NVIDIA 事先书面许可，不得向第三方分发或
    披露它的性能、基准、精度或功能数据。本脚本、它的测试和 git 跟踪的一切都不含任何测量值（测试里
    的数是编造的）；生成的报告全是测量值，所以
    只应该写到 git 忽略的位置：results/、RESULTS.local.md、results_archive/。写之前脚本先问
    git：git 说目标位置没有被忽略时，什么都不写，退出码是 1；确实要写到那里，加
    --allow-unignored（报告的横幅会写明这一点，控制台会警告）。git 答不上来（没有 git、不在仓库
    里）时照常写。

它不会覆盖什么
    报告只替换它自己以前写的报告。目标是结果文件的名字（demo*_*.json、demo1_frames.json），或者
    是一个已经存在而开头不是报告标题的文件时，拒绝写，退出码是 1：结果文件丢了，只能在 GPU 上把
    那个 demo 重跑一遍。

它怎么对待不完整的输入
    缺文件、缺块、null、非有限数、被中断的 demo2、没有自由能的一支、模拟运行、--quick 的运行：
    每一种都在报告里用文字说出来，不抛异常。结果文件里存下来的派生值（σ、加速比、差）和它旁边
    的数对不上时，报告照文件存的写，并在那张表下面和结论里指出来。

舍入
    恰好在正中间的值一律进位（四舍五入，不是"取偶"）；吞吐 1000 以上四位有效数字、以下三位，
    10000 以上整数部分写全；加速比和能量两位小数。

退出码
    0 = 写出了报告；3 = 结果目录里一个认得的结果文件都没有（什么都不写）；1 = 有结果但没有写
    报告（目标位置 git 不忽略、目标不是报告、或者写不了盘），控制台说明是哪一种。

它不做什么
    不测量，不画图，不改结果文件，不联网。它不判断结果"好不好"：只报数，以及数旁边的数据质量
    标记。

[English]
Purpose
    The three demos write what they measured as JSON (demo1_simple_md.json,
    demo2_md_on_off.json, demo3_fep_complex.json, demo3_fep_solvent.json,
    demo3_fep_binding.json). The figures and the page draw them; this script writes them up as a
    report to be read from top to bottom: the headline first (the first screen of the file is
    the results), then the tables of each demo, what the flags and notes mean, when and on which
    machine it was measured, how far another run is away, and where every file is. Every number
    of the report is computed from the result files and labelled with what it is and its unit; a
    value the files do not hold is written n/a with the reason and never invented.

How to use it (in the project folder; no GPU and no conda environment needed: standard library
only, Python 3.10 or newer)
    python report_results.py                              # reads results/, writes results/REPORT.md
    python report_results.py results --compare results_archive/<a run> --also RESULTS.local.md
    bash in_env.sh python report_results.py DIR --out FILE --lang en --quiet

    RESULTS_DIR       the results folder; the project's results/ by default
    --compare DIR     the results folder of another run: adds a run-to-run section
    --out FILE        where the report goes; RESULTS_DIR/REPORT.md by default
    --also FILE       a second, identical copy (this is how RESULTS.local.md in the project root
                      comes about)
    --lang            zh, en or both (the default: every heading and sentence in Chinese and in
                      English, the tables only once)
    --quiet           no summary on the console
    --allow-unignored allow the report to go to a place git does not ignore (see "Licence")

Licence: by default nothing is written where git says the target is not ignored
    cuPotential is pre-release software, and under section 2.12 of its licence its performance,
    benchmark, accuracy or functionality data must not be distributed or disclosed to third
    parties without NVIDIA's prior written permission. This script, its tests and everything
    else git tracks hold no measured value (the numbers in the tests are invented); the
    generated report consists of measured values and therefore belongs only in
    places git ignores: results/, RESULTS.local.md, results_archive/. The script asks git before
    it writes: when git says the target is not ignored, nothing is written and the exit status
    is 1; to write there all the same, pass --allow-unignored (the banner of the report then
    says so, and the console warns). When git cannot tell (no git, not inside a repository) the
    report is written as usual.

What it never overwrites
    The report replaces nothing but an earlier report of its own. A target with the name of a
    result file (demo*_*.json, demo1_frames.json), or one that exists and does not begin with
    the report's title, is refused with exit status 1: a result file cannot be had again without
    running its demo on the GPU again.

How incomplete input is treated
    A missing file, a missing block, null, a non-finite number, an interrupted demo2, a leg
    without free energies, a simulated run, a --quick run: each is said in words in the report,
    and none raises. When a derived value a result file stores (σ, speedup, difference) does
    not agree with the numbers next to it, the report prints what the file stores and points it
    out under that table and in the headline.

Rounding
    A value exactly half-way always rounds up (half-up, not half-even); throughput has four
    significant digits from 1000 on and three below, with the integer part in full from 10000
    on; speedups and energies have two decimals.

Exit status
    0 = a report was written; 3 = the results folder holds none of the known result files
    (nothing is written); 1 = there are results but no report was written (git does not ignore
    the target, the target is not a report, or the disk refused); the console says which.

What it does not do
    It does not measure, draw, change a result file or use the network. It does not judge
    whether a result is "good": it reports numbers, and the data-quality mark next to them.
"""

from __future__ import annotations

import argparse
import array
import base64
import datetime as dt
import hashlib
import json
import math
import numbers
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Callable, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, NamedTuple

# ---- 类型别名 / type aliases ----
# Json：一个 JSON 对象。Text：一句话的（中文, 英文）。Found：_look 的返回值，（有限的数, ""）或者
# （None, 为什么没有）。
# Json: a JSON object. Text: one sentence as (Chinese, English). Found: what _look returns,
# (finite number, "") or (None, why there is none).
Json = dict[str, Any]
Text = tuple[str, str]
Found = tuple[float | None, str]

HERE = os.path.dirname(os.path.realpath(__file__))
# 默认的结果目录和报告的文件名。results/ 被 git 忽略（见 .gitignore），所以默认的报告不会进 git。
# The default results folder and the file name of the report. results/ is ignored by git (see
# .gitignore), so the default report cannot end up in git.
DEFAULT_RESULTS = os.path.join(HERE, "results")
REPORT_NAME = "REPORT.md"

# 报告读的五个结果文件（键是本脚本内部的名字）和它们在环境表里的短名。
# The five result files the report reads (the keys are this script's own names) and their short
# labels in the environment table.
RESULT_FILES: dict[str, str] = {
    "demo1": "demo1_simple_md.json",
    "demo2": "demo2_md_on_off.json",
    "complex": "demo3_fep_complex.json",
    "solvent": "demo3_fep_solvent.json",
    "binding": "demo3_fep_binding.json",
}
FILE_LABEL: dict[str, str] = {
    "demo1": "demo1",
    "demo2": "demo2",
    "complex": "demo3 complex",
    "solvent": "demo3 solvent",
    "binding": "demo3 binding",
}
# demo1 存下来的帧（给网页用的文件）；有它时报告算 C-alpha 的 RMSD 和 RMSF。
# The frames demo1 stores (the file written for the page); with it the report computes the
# C-alpha RMSD and RMSF.
FRAMES_FILE = "demo1_frames.json"
# 报告的标题（中文, 英文）。每一份报告的第一行都以 "# " 加 TITLE_START 开头，脚本凭这一点认出
# 自己以前写的报告：只有那样的文件它才肯覆盖。
# The title of the report (Chinese, English). The first line of every report begins with "# "
# and TITLE_START; by this the script recognises a report it wrote earlier, the only kind of
# file it is willing to overwrite.
TITLE: tuple[str, str] = ("cuPotential ON / OFF 结果报告", "cuPotential ON / OFF results report")
TITLE_START = "cuPotential ON / OFF"
# 正文里会提到的几节的编号（build_report 按这个顺序写）。
# The numbers of the sections the text refers to (build_report writes them in this order).
SECTION: dict[str, int] = {"headline": 1, "demo2": 2, "demo1": 3, "demo3": 4, "measured": 5}

ARMS = ("off", "on")
ARM_NAME = {"off": "OFF", "on": "ON"}
# 组名等于它（不分大小写）的体系是参照体系，不进结论里的范围（和 plot_on_off.py 的约定相同）。
# A system whose group has this name (case-insensitive) is a reference system and stays out of
# the range of the headline (the convention of plot_on_off.py).
REFERENCE_GROUP = "reference"
# 结果文件里的体系名 -> 报告里写的名字。没列在这里的名字原样写出来。
# The system names of the result files -> the names written in the report. A name that is not
# listed is written as it is.
TARGET_NAMES = {
    "mcl1": "MCL1",
    "thrombin": "Thrombin",
    "tyk2": "TYK2",
    "ptp1b": "PTP1B",
    "jnk1": "JNK1",
    "p38": "P38",
    "bace": "BACE",
    "cdk2": "CDK2",
    "dhfr": "DHFR",
}

EXIT_OK = 0
EXIT_NOT_WRITTEN = 1
EXIT_NO_RESULTS = 3


# ==============================================================================================
# 1. 两种语言 / two languages
# ==============================================================================================
# 报告里和语言有关的每个词都先写成一个"双语记号"（W(中文, 英文)），到输出的时候才决定用哪一种：
# 中文的句子里取中文，英文的句子里取英文，两种语言共用的表格里两个都写（"中文 / English"）。这样
# 一个带着 n/a 原因或"干净 / 带标记"的数，可以原样放进句子，也可以原样放进表格。
# Every language-dependent word of the report is first written as a bilingual token
# (W(Chinese, English)); which one is used is decided on output: the Chinese one in a Chinese
# sentence, the English one in an English sentence, and both ("中文 / English") in a table the
# two languages share. A number that carries an n/a reason or "clean / flagged" can thus go
# into a sentence and into a table unchanged.
_TOKEN = re.compile("\x01(.*?)\x02(.*?)\x03", re.S)


def render(text: str, lang: str) -> str:
    """把 text 里的双语记号换成 lang（zh、en 或 both）要的文字。
    Replace the bilingual tokens in text by the words lang (zh, en or both) asks for."""

    def pick(match: re.Match[str]) -> str:
        zh, en = match.group(1), match.group(2)
        if lang == "zh":
            return zh
        if lang == "en" or zh == en:
            return en
        return "%s / %s" % (zh, en)

    return _TOKEN.sub(pick, text)


def W(zh: str, en: str) -> str:  # noqa: N802  (one capital letter keeps the many call sites short)
    """一个双语记号；zh 和 en 里已有的记号先各自按本语言展开，所以记号可以嵌套着拼。
    One bilingual token; tokens already inside zh and en are expanded in their own language
    first, so tokens can be built from tokens."""
    return "\x01%s\x02%s\x03" % (render(zh, "zh"), render(en, "en"))


# 一个数为什么没有：_look 给出键，这里是它的两种说法。
# Why a number is missing: _look gives the key, and these are its two wordings.
WHY: dict[str, Text] = {
    "missing": ("文件里没有", "not in the file"),
    "null": ("文件里是 null", "null in the file"),
    "non_finite": ("文件里不是有限的数", "not a finite number in the file"),
    "type": ("文件里不是数", "not a number in the file"),
    "overflow": ("算出来的数不是有限的", "the computed value is not finite"),
}
ARM_MISSING = W("文件里没有这条路径", "arm not in the file")


def na(why: str = "") -> str:
    """ "n/a（原因）"。why 是 WHY 的键，或者一段已经写好的（可以带记号的）原因。
    "n/a (reason)". why is a key of WHY or a reason that is already worded (tokens allowed)."""
    if why in WHY:
        why = W(*WHY[why])
    return "n/a (%s)" % why if why else "n/a"


# ==============================================================================================
# 2. 小工具：取值、格式 / small helpers: reading values and formatting
# ==============================================================================================
def _num(value: Any) -> float | None:
    """有限的实数返回 float，其余（None、NaN、inf、字符串、bool）返回 None。
    A finite real number as float; None for anything else (None, NaN, inf, strings, bool)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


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


def _look(obj: Any, *keys: Any) -> Found:
    """沿着 keys 取一个数：（有限的数, ""），或者（None, WHY 的一个键）说明为什么没有。
    Fetch a number along keys: (finite number, ""), or (None, a key of WHY) saying why there is
    none."""
    for key in keys:
        if isinstance(obj, dict) and key in obj:
            obj = obj[key]
        elif isinstance(obj, (list, tuple)) and isinstance(key, int) and 0 <= key < len(obj):
            obj = obj[key]
        else:
            return None, "missing"
    if obj is None:
        return None, "null"
    if isinstance(obj, bool) or not isinstance(obj, numbers.Real):
        return None, "type"
    number = float(obj)
    return (number, "") if math.isfinite(number) else (None, "non_finite")


def _dict(obj: Any) -> Json:
    """obj 是 dict 就原样返回，否则返回空 dict。 / obj itself when it is a dict, otherwise {}."""
    return obj if isinstance(obj, dict) else {}


def _list(obj: Any) -> list[Any]:
    """obj 是 list / tuple 就转成 list，否则返回空 list。
    obj as a list when it is a list or tuple, otherwise []."""
    return list(obj) if isinstance(obj, (list, tuple)) else []


def _s(value: Any) -> str:
    """value 是字符串就去掉首尾空白、把空白压成一个空格后返回，否则返回 ""。
    value with its white space collapsed when it is a string, otherwise ""."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def _strings(value: Any) -> list[str]:
    """value 是列表时，里面的非空字符串；否则是空列表。
    The non-empty strings of value when it is a list; otherwise an empty list."""
    return [text for text in (_s(item) for item in _list(value)) if text]


def _computed(value: float) -> Found:
    """本脚本算出来的一个数：有限就是（数, ""），溢出成 inf / nan 时是（None, "overflow"），这样它
    写成 n/a 而不是 "inf"。
    A number this script computed: (number, "") when finite, (None, "overflow") when it
    overflowed to inf / nan, so that it is written n/a instead of "inf"."""
    return (value, "") if math.isfinite(value) else (None, "overflow")


# 绝对值到这么大的数不再逐位写出来，改用科学计数法：文件里一个 1e308 不该在报告里占三百位。
# From this magnitude on a number is no longer written digit by digit but in e-notation: a
# 1e308 in a file should not take three hundred digits of the report.
HUGE = 1e15


def _fixed(value: float, decimals: int, signed: bool = False) -> str:
    """value 写成 decimals 位小数，带千位分隔符。恰好在正中间的值进位（四舍五入，不是"取偶"；按
    repr 给出的十进制数算，所以 6.35 写成 6.4）；舍入成 0 的负数写成 0，不写 -0；绝对值到 HUGE 的
    数用科学计数法；不是有限的数写成 n/a。
    value with decimals decimals and a thousands separator. A value exactly half-way rounds up
    (half-up, not half-even; taken on the decimal number repr gives, so 6.35 is written 6.4); a
    negative number that rounds to 0 is written 0, not -0; from HUGE on e-notation is used; a
    non-finite number is written n/a."""
    if not math.isfinite(value):
        return na("overflow")
    if abs(value) >= HUGE:
        return ("%+.3e" if signed else "%.3e") % value
    try:
        number = Decimal(repr(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    except InvalidOperation:  # 位数超出 Decimal 的精度 / more digits than Decimal's precision
        return ("%+.3e" if signed else "%.3e") % value
    if number.is_zero():
        number = abs(number)
    return format(number, "%s,.%df" % ("+" if signed else "", max(decimals, 0)))


def fmt_throughput(value: float) -> str:
    """吞吐一类的数：1000 以上四位有效数字，以下三位，带千位分隔符；10000 以上整数部分写全
    （12345.6 写成 12,346），1e-4 以下用科学计数法。
    A throughput-like number: four significant digits from 1000 on, three below, with a
    thousands separator; the integer part in full from 10000 on (12345.6 is written 12,346) and
    e-notation below 1e-4."""
    if value == 0.0:
        return "0"
    if abs(value) < 1e-4:
        return "%.2e" % value
    digits = 4 if abs(value) >= 1000.0 else 3
    return _fixed(value, max(digits - 1 - math.floor(math.log10(abs(value))), 0))


def fmt_ratio(value: float) -> str:
    """加速比：两位小数加乘号。 / A speedup: two decimals and a multiplication sign."""
    return _fixed(value, 2) + "×"


def fmt_energy(value: float) -> str:
    """能量（kcal/mol）：带正负号的两位小数。 / An energy (kcal/mol): two decimals with its sign."""
    return _fixed(value, 2, signed=True)


def fmt_sigma(value: float) -> str:
    """几个 sigma：带正负号的两位小数。 / A number of sigmas: two decimals with its sign."""
    return _fixed(value, 2, signed=True) + " σ"


def fmt_percent(value: float) -> str:
    """百分比的变化：带正负号的一位小数。 / A change in per cent: one decimal with its sign."""
    return _fixed(value, 1, signed=True) + " %"


def fmt_exp(value: float) -> str:
    """相对误差：两位有效数字的科学计数法（"2.3e-07"），正中间的值进位。
    A relative error: two significant digits in e-notation ("2.3e-07"), half-way values round
    up."""
    if value == 0.0 or not math.isfinite(value):
        return "%.1e" % value
    number = Decimal(repr(value))
    exponent = number.adjusted()
    tenth = Decimal("0.1")
    mantissa = number.scaleb(-exponent).quantize(tenth, rounding=ROUND_HALF_UP)
    if abs(mantissa) >= 10:
        mantissa, exponent = (mantissa / 10).quantize(tenth, rounding=ROUND_HALF_UP), exponent + 1
    return "%se%s%02d" % (mantissa, "-" if exponent < 0 else "+", abs(exponent))


def fmt_seconds(value: float) -> str:
    """一段时间：两分钟以内写秒，以上写秒和分钟。
    A duration: seconds below two minutes, seconds and minutes from there on."""
    if abs(value) >= 120.0:
        return "%s s (%s min)" % (_fixed(value, 0), _fixed(value / 60.0, 1))
    return _fixed(value, 1) + " s"


def fmt_cost(value: float) -> str:
    """一次性开销里的一项（秒）：1 s 以下三位小数，10 s 以下两位，以上一位，这样数值很小的一项不会
    只剩一位数字。
    One part of a one-off cost (seconds): three decimals below 1 s, two below 10 s and one from
    there on, so that a small part keeps more than one digit."""
    return _fixed(value, 3 if abs(value) < 1.0 else 2 if abs(value) < 10.0 else 1)


def adds_up(parts: Sequence[str], total: str) -> bool:
    """写出来的各项（fmt_cost 的输出）加起来，舍入到合计的小数位之后，是不是等于写出来的合计。
    判断不了时（科学计数法里的大数）当作是。
    Whether the parts as printed (output of fmt_cost) add up, rounded to the decimals of the
    total, to the total as printed. True when it cannot be told (huge numbers in e-notation)."""
    try:
        shown = Decimal(total.replace(",", ""))
        summed = sum((Decimal(part.replace(",", "")) for part in parts), Decimal(0))
        return summed.quantize(shown, rounding=ROUND_HALF_UP) == shown
    except (InvalidOperation, ValueError):
        return True


def fmt_plain(value: float) -> str:
    """一个设置值（ps、fs、K）：照原样写，不补零。 / A setting (ps, fs, K): written as it is."""
    return "%g" % value


def fmt_count(value: float) -> str:
    """一个整数，带千位分隔符。 / An integer with a thousands separator."""
    return _fixed(value, 0)


def fixed(decimals: int, signed: bool = False) -> Callable[[float], str]:
    """一个把数写成固定小数位（可以带正负号）的函数。
    A function that writes a number with a fixed number of decimals (optionally signed)."""
    return lambda value: _fixed(value, decimals, signed)


def show(found: Found, fmt: Callable[[float], str]) -> str:
    """found 有数就用 fmt 写出来，没有就写 n/a 和原因。
    The number of found written by fmt, or n/a with the reason when there is none."""
    value, why = found
    return na(why) if value is None else fmt(value)


def pm(mean: Found, sigma: Found, fmt: Callable[[float], str], err: Callable[[float], str]) -> str:
    """ "均值 ± 误差"；均值没有时整个是 n/a，只有误差没有时误差那一半是 n/a。
    "mean ± error"; n/a as a whole without the mean, and n/a for the error half when only the
    error is missing."""
    if mean[0] is None:
        return na(mean[1])
    return "%s ± %s" % (fmt(mean[0]), show(sigma, err))


def span(low: Found, high: Found, fmt: Callable[[float], str]) -> str:
    """表格里的一个范围 "下界–上界"；缺一头就是 n/a 和那一头的原因。
    A range "low–high" for a table cell; n/a with the reason of the missing end when one is
    missing."""
    for found in (low, high):
        if found[0] is None:
            return na(found[1])
    return "%s–%s" % (fmt(low[0]), fmt(high[0]))


def spread(values: Sequence[float], fmt: Callable[[float], str]) -> str:
    """句子里的一个范围："a 到 b / a to b"，两头写出来一样时只写一个。
    A range for a sentence: "a 到 b / a to b", or one value when both ends are written alike."""
    low, high = fmt(min(values)), fmt(max(values))
    return low if low == high else W("%s 到 %s" % (low, high), "%s to %s" % (low, high))


def yes_no(value: Any) -> str | None:
    """True / False 写成"是 / 否"，别的返回 None。 / True / False as yes / no, None otherwise."""
    if value is True:
        return W("是", "yes")
    if value is False:
        return W("否", "no")
    return None


def quoted(value: Any, limit: int = 600) -> str:
    """结果文件里的一段原话，过长时截断；不是字符串时写成 JSON。
    Words quoted from a result file, clipped when too long; JSON when the value is no string."""
    text = _s(value) if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def show_path(path: str) -> str:
    """一个路径在报告里的写法：在项目目录里就写相对路径，一律用正斜杠。
    How a path is written in the report: relative when inside the project folder, always with
    forward slashes."""
    full = os.path.abspath(path)
    try:
        relative = os.path.relpath(os.path.realpath(full), HERE)
    except ValueError:  # 不同的盘符 / another drive
        relative = ".."
    shown = full if relative.startswith("..") else relative
    return shown.replace(os.sep, "/")


# ==============================================================================================
# 3. 读文件 / reading the files
# ==============================================================================================
class Loaded(NamedTuple):
    """一个结果目录里读到的东西：data 是读得了的文件（键见 RESULT_FILES），problems 是其余每个文件
    为什么用不了。
    What was read from one results folder: data holds the files that could be read (keys as in
    RESULT_FILES), problems says for each of the others why it cannot be used."""

    folder: str
    data: dict[str, Json]
    problems: dict[str, str]


def read_json(path: str) -> tuple[Json | None, str]:
    """读一个 JSON 对象：（对象, ""），或者（None, 为什么读不了）。不抛异常。
    Read one JSON object: (object, ""), or (None, why it cannot be used). Never raises."""
    name = os.path.basename(path)
    if not os.path.isfile(path):
        return None, W("%s 不在这个目录里" % name, "%s is not in the folder" % name)
    try:
        # utf-8-sig：用 Windows 的编辑器另存过的文件开头可能有 BOM，照样读。
        # utf-8-sig: a file re-saved by a Windows editor may begin with a BOM and is read anyway.
        with open(path, encoding="utf-8-sig") as handle:
            parsed = json.load(handle)
    except (OSError, ValueError, RecursionError) as err:
        kind = type(err).__name__
        return None, W("%s 读不了（%s）" % (name, kind), "%s could not be read (%s)" % (name, kind))
    if not isinstance(parsed, dict):
        return None, W(
            "%s 读不了（不是一个 JSON 对象）" % name,
            "%s could not be read (not a JSON object)" % name,
        )
    return parsed, ""


def load_results(folder: str) -> Loaded:
    """读 folder 里的五个结果文件；O(文件大小)，不抛异常。
    Read the five result files of folder; O(file size), never raises."""
    data: dict[str, Json] = {}
    problems: dict[str, str] = {}
    for key, name in RESULT_FILES.items():
        parsed, problem = read_json(os.path.join(folder, name))
        if parsed is None:
            problems[key] = problem
        else:
            data[key] = parsed
    return Loaded(folder, data, problems)


def environments(loaded: Loaded) -> dict[str, Json]:
    """每个读到的文件的 environment 块，按 FILE_LABEL 的短名。
    The environment block of every file that was read, by its FILE_LABEL."""
    return {FILE_LABEL[key]: _dict(data.get("environment")) for key, data in loaded.data.items()}


def recorded(env: Json) -> str:
    """环境块里的时间（demo 开始的时刻），带 UTC 偏移；没有时是 n/a。
    The date of an environment block (the moment the demo started) with its UTC offset; n/a
    without one."""
    date, offset = _s(env.get("date")), _s(env.get("utc_offset"))
    if not date:
        return na("missing")
    return "%s %s" % (date, offset) if offset else date + W("（没有 UTC 偏移）", " (no UTC offset)")


def utc_offset(text: str) -> dt.timezone | None:
    """ "+0800"、"-0530"、"+08:00" 这样的 UTC 偏移；认不出来时是 None。
    A UTC offset such as "+0800", "-0530" or "+08:00"; None when it cannot be read."""
    match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", text.strip())
    if not match:
        return None
    minutes = int(match.group(2)) * 60 + int(match.group(3))
    if minutes >= 24 * 60:
        return None
    return dt.timezone(dt.timedelta(minutes=minutes if match.group(1) == "+" else -minutes))


def stamp(epoch: float, env: Json) -> str:
    """一个 Unix 时间写成 "年-月-日 时:分:秒 ±hhmm"，用 env 记下的 UTC 偏移（和 environment.date
    同一种写法）；env 没有认得出来的偏移时按 UTC 写。
    A Unix time as "YYYY-MM-DD HH:MM:SS ±hhmm" in the UTC offset env records (the notation of
    environment.date); in UTC when env has no offset that can be read."""
    zone = utc_offset(_s(env.get("utc_offset"))) or dt.timezone.utc
    try:
        return dt.datetime.fromtimestamp(epoch, zone).strftime("%Y-%m-%d %H:%M:%S %z")
    except (OverflowError, OSError, ValueError):
        return na(W("不是一个可用的时间", "not a usable time"))


def started_at(env: Json) -> float | None:
    """环境块里的开始时间（date 加 utc_offset）的 Unix 秒数；缺一样或者认不出来时是 None。
    The start recorded in an environment block (date with utc_offset) in Unix seconds; None
    when either is missing or cannot be read."""
    zone = utc_offset(_s(env.get("utc_offset")))
    try:
        moment = dt.datetime.strptime(_s(env.get("date")), "%Y-%m-%d %H:%M:%S")
        return moment.replace(tzinfo=zone).timestamp() if zone else None
    except (ValueError, OverflowError, OSError):
        return None


def last_timed_window(data: Any) -> float | None:
    """文件里所有 timed_window_unix（[开始, 结束]，Unix 秒）里最晚的结束时间；一个都没有时是 None。
    不递归，O(文件大小)。
    The latest end over all timed_window_unix entries of a file ([start, end] in Unix seconds);
    None when there is none. Not recursive, O(file size)."""
    latest: float | None = None
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if key == "timed_window_unix":
                    end = _num(_dig(value, 1))
                    if end is not None and (latest is None or end > latest):
                        latest = end
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(item, list):
            stack.extend(value for value in item if isinstance(value, (dict, list)))
    return latest


class When(NamedTuple):
    """一个结果文件的三个时间，各有写出来的样子：demo 开始、文件里最后一个计时窗口结束、文件的修改
    时间（写出时间）。start_at 和 written_at 是 Unix 秒数；修改时间早于开始或者早于最后一个计时
    窗口时，它不可能是写出的时间，written_at 是 None。
    The three times of one result file as written in the report: the start of the demo, the end
    of the last timed window in the file, and the file's modification time (when it was
    written). start_at and written_at are Unix seconds; a modification time before the start or
    before the last timed window cannot be when the file was written, and written_at is None."""

    started: str
    last_window: str
    written: str
    start_at: float | None
    written_at: float | None


def when(loaded: Loaded, key: str) -> When:
    """loaded 里一个读到的结果文件的三个时间（见 When）。不抛异常。
    The three times of one result file that was read into loaded (see When). Never raises."""
    data = loaded.data[key]
    env = _dict(data.get("environment"))
    start, window = started_at(env), last_timed_window(data)
    last = (
        stamp(window, env)
        if window is not None
        else na(W("文件里没有计时窗口", "no timed window in the file"))
    )
    try:
        modified: float | None = os.path.getmtime(os.path.join(loaded.folder, RESULT_FILES[key]))
    except OSError:
        modified = None
    if modified is None:
        return When(
            recorded(env), last, na(W("读不到修改时间", "no modification time")), start, None
        )
    written = stamp(modified, env)
    earliest = max((value for value in (start, window) if value is not None), default=None)
    if earliest is not None and modified < earliest - 1.0:
        written += W(
            "（早于这次运行：不是写出的时间）", " (before the run: not when it was written)"
        )
        return When(recorded(env), last, written, start, None)
    return When(recorded(env), last, written, start, modified)


def caveats(data: Json, name: str) -> list[Text]:
    """这个文件的运行是模拟运行或 --quick 运行时，各一句说明。
    One sentence each when the run of this file is a simulated run or a --quick run."""
    out: list[Text] = []
    if _dig(data, "environment", "simulated") is True:
        out.append(
            (
                "模拟运行：%s 的 ON 是插件 API 后面的原版 OpenMM（cupo_sim.py），它的 ON ÷ OFF "
                "不代表 cuPotential。" % name,
                "SIMULATED run: the ON arm of %s is stock OpenMM behind the plugin's API "
                "(cupo_sim.py); its ON ÷ OFF ratios say nothing about cuPotential." % name,
            )
        )
    if _dig(data, "settings", "quick") is True:
        out.append(
            (
                "%s 来自一次 --quick 运行：只检查流程，不是测量。" % name,
                "%s comes from a --quick run: a control-flow check, not a measurement." % name,
            )
        )
    return out


# ---- 文件自己对不对得上 / whether a file agrees with itself ----
# 结果文件把派生值（σ、加速比、差、合计）和算出它们的数存在一起。报告写的是文件存的值；Doubts 把
# 两者对不上的地方收集起来，每处一句话，写在那张表下面，结论里也提一句。
# A result file stores derived values (σ, speedup, difference, total) next to the numbers they
# follow from. The report prints what the file stores; Doubts collects the places where the two
# disagree, one sentence each, to be written under that table and mentioned in the headline.
def differs(stored: float, computed: float) -> bool:
    """存下来的数和重新算出来的数是否相差超过舍入（相对 1e-6）。
    Whether a stored number and its recomputation differ by more than rounding (1e-6 relative)."""
    return abs(stored - computed) > 1e-6 * max(abs(stored), abs(computed)) + 1e-12


class Doubts:
    """一个结果文件里自己对不上的地方：items 是每处一句话（中文, 英文）。
    The places where one result file does not agree with itself: items holds one sentence
    (Chinese, English) per place."""

    def __init__(self) -> None:
        self.items: list[Text] = []

    @staticmethod
    def _pair(stored: float, other: float, fmt: Callable[[float], str]) -> tuple[str, str]:
        """两个数按 fmt 写出来；写出来一样时改用九位有效数字，让差别看得见。
        The two numbers written by fmt; with nine significant digits when fmt writes them alike,
        so that the difference shows."""
        shown = fmt(stored), fmt(other)
        return shown if shown[0] != shown[1] else ("%.9g" % stored, "%.9g" % other)

    def check(
        self,
        name: str,
        stored: Found,
        parts: Sequence[Found],
        compute: Callable[..., float],
        fmt: Callable[[float], str],
        lone: bool = False,
    ) -> None:
        """name 是这个派生值在文件里的名字，stored 是文件存的值，parts 是算出它的那些数，compute
        由 parts 的值算出它。两者相差超过舍入时记一句。parts 不全时：lone 为 True 就记一句"核对
        不了"，否则不记。文件没有存这个值时什么都不记。
        name is what the file calls this derived value, stored the value the file holds, parts
        the numbers it follows from and compute the function that derives it from them. One
        sentence is recorded when the two differ by more than rounding. With parts missing: a
        "cannot be checked" sentence when lone is True, nothing otherwise. Nothing when the file
        does not store the value."""
        if stored[0] is None:
            return
        if any(part[0] is None for part in parts):
            if lone:
                shown = fmt(stored[0])
                self.items.append(
                    (
                        "%s：文件里存的是 %s，但算出它的数不在文件里，核对不了" % (name, shown),
                        "%s: the file stores %s, but the numbers it follows from are not in the "
                        "file, so it cannot be checked" % (name, shown),
                    )
                )
            return
        try:
            computed = float(compute(*(part[0] for part in parts)))
        except (ArithmeticError, ValueError):
            return
        if math.isfinite(computed) and differs(stored[0], computed):
            shown_pair = (name, *self._pair(stored[0], computed, fmt))
            self.items.append(
                (
                    "%s：文件里存的是 %s，由它旁边的数重新算出来是 %s" % shown_pair,
                    "%s: the file stores %s; recomputed from the numbers next to it, it is %s"
                    % shown_pair,
                )
            )

    def against(
        self, name: str, stored: Found, other: Found, source: str, fmt: Callable[[float], str]
    ) -> None:
        """同一个量在另一个结果文件（source）里的值 other 和本文件存的 stored 对不上时记一句。
        Record one sentence when other, the value of the same quantity in another result file
        (source), does not agree with stored, the value of this file."""
        if stored[0] is None or other[0] is None or not differs(stored[0], other[0]):
            return
        shown = (name, *self._pair(stored[0], other[0], fmt))
        self.items.append(
            (
                "%s：文件里存的是 %s，而 %s 里是 %s" % (shown[0], shown[1], source, shown[2]),
                "%s: the file stores %s, while %s has %s" % (shown[0], shown[1], source, shown[2]),
            )
        )


def doubt_note(doubts: Sequence[Text], key: str) -> Text:
    """结论里的一句：这个文件有几处自己对不上、见哪一节；一处都没有时是两个空串。
    The sentence for the headline: in how many places the file does not agree with itself and
    which section shows them; two empty strings when there is none."""
    if not doubts:
        return "", ""
    count, number = len(doubts), SECTION[key]
    return (
        "注意：这个文件有 %d 处自己对不上，见第 %d 节。" % (count, number),
        " Note: the file does not agree with itself in %d place%s; see section %d."
        % (count, "" if count == 1 else "s", number),
    )


# ==============================================================================================
# 4. 页面 / the page
# ==============================================================================================
class Page:
    """一份 Markdown 报告的各行。lang 是 zh、en 或 both；标题和句子按语言各写一遍，表格只写一份。
    The lines of one Markdown report. lang is zh, en or both; headings and sentences are written
    once per language, tables only once."""

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.lines: list[str] = []
        self.sections = 0

    def _both(self, zh: str, en: str, joint: str) -> str:
        """按本页的语言给出 zh、en，或者用 joint 连起来的两者（两者一样时只给一个）。
        zh, en, or the two joined by joint, according to the language of the page (one of them
        when they are alike)."""
        zh, en = render(zh, "zh"), render(en, "en")
        if self.lang == "zh":
            return zh
        if self.lang == "en" or zh == en:
            return en
        return zh + joint + en

    def title(self, zh: str, en: str) -> None:
        """一级标题。 / The level-one heading."""
        self.lines += ["# " + self._both(zh, en, " / "), ""]

    def section(self, zh: str, en: str) -> None:
        """编了号的二级标题。 / A numbered level-two heading."""
        self.sections += 1
        self.lines += ["## %d. %s" % (self.sections, self._both(zh, en, " / ")), ""]

    def sub(self, zh: str, en: str) -> None:
        """三级标题。 / A level-three heading."""
        self.lines += ["### " + self._both(zh, en, " / "), ""]

    def say(self, zh: str, en: str) -> None:
        """一段话：两种语言各一段。 / One paragraph per language."""
        self.lines += [self._both(zh, en, "\n\n"), ""]

    def bullets(self, items: Sequence[Text]) -> None:
        """一个列表；每一项的英文跟在中文下面。
        A list; the English of every item follows its Chinese."""
        if items:
            self.lines += ["- " + self._both(zh, en, "\n  ") for zh, en in items] + [""]

    def quote(self, items: Sequence[Text]) -> None:
        """一个引用块（横幅用）。 / A block quote (used for the banner)."""
        block: list[str] = []
        for zh, en in items:
            block += [">"] if block else []
            block += ["> " + line for line in self._both(zh, en, "\n\n").split("\n")]
        self.lines += [line.rstrip() for line in block] + [""]

    def doubts(self, items: Sequence[Text]) -> None:
        """一个文件自己对不上的地方（Doubts.items）：一句加粗的话和一个列表；一处都没有时什么都
        不写。
        The places where a file does not agree with itself (Doubts.items): one bold sentence and
        a list; nothing at all when there is none."""
        if items:
            self.say(
                "**这个文件自己对不上的地方**（报告里写的是文件存下来的数）：",
                "**Where this file does not agree with itself** (the report prints the values "
                "the file stores):",
            )
            self.bullets(items)

    def table(self, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        """一张表（两种语言共用）；没有行时不写。
        One table (shared by the two languages); nothing is written without rows."""
        if not rows:
            return

        def cell(text: str) -> str:
            return render(str(text), self.lang).replace("|", "\\|").replace("\n", " ") or "-"

        self.lines.append("| " + " | ".join(cell(text) for text in header) + " |")
        self.lines.append("|" + "|".join(" --- " for _ in header) + "|")
        self.lines += ["| " + " | ".join(cell(text) for text in row) + " |" for row in rows]
        self.lines.append("")

    def text(self) -> str:
        """整份报告（以一个换行结尾）。 / The whole report (ending in one newline)."""
        return "\n".join(self.lines).rstrip("\n") + "\n"


# ==============================================================================================
# 5. 横幅和环境 / banner and environment
# ==============================================================================================
def _env_gpu(env: Json) -> str | None:
    """GPU 的名字和显存；没有名字时是 None。 / GPU name and memory; None without a name."""
    name, memory = _s(_dig(env, "gpu", "name")), _num(_dig(env, "gpu", "memory_total_mib"))
    return (name + (", %s MiB" % fmt_count(memory) if memory else "")) if name else None


def _env_pairs(block: Any, joint: str = " ") -> str | None:
    """一个 {名字: 值} 块写成 "名字 值, ..."；空的时候是 None。
    A {name: value} block as "name value, ..."; None when it is empty."""
    pairs = ["%s%s%s" % (key, joint, value) for key, value in _dict(block).items() if _s(value)]
    return ", ".join(pairs) or None


def _env_openmm(env: Json) -> str | None:
    """OpenMM 的版本和 git 版本号的前 12 位。 / OpenMM version and the first 12 digits of its revision."""
    version, revision = _s(env.get("openmm")), _s(env.get("openmm_git_revision"))
    return (version + (" (%s)" % revision[:12] if revision else "")) if version else None


def _env_platform(env: Json) -> str | None:
    """平台和精度，例如 "CUDA, mixed"。 / Platform and precision, "CUDA, mixed" for instance."""
    return (
        ", ".join(part for part in (_s(env.get("platform")), _s(env.get("precision"))) if part)
        or None
    )


def _env_python(env: Json) -> str | None:
    """Python 的版本和环境块里记下的包。 / Python version and the packages the block records."""
    python, packages = _s(env.get("python")), _env_pairs(env.get("packages"))
    return (
        "; ".join(part for part in ("Python " + python if python else "", packages or "") if part)
        or None
    )


def _env_limits(env: Json) -> str | None:
    """nvidia-smi 报的功耗上限和图形时钟上限；没有这个块时是 None。
    The power limit and the highest graphics clock nvidia-smi reports; None without the block."""
    limits = env.get("gpu_limits")
    if not isinstance(limits, dict):
        return None
    watt = show(_look(limits, "power_limit_w"), lambda value: fmt_count(value) + " W")
    clock = show(_look(limits, "clock_max_graphics_mhz"), lambda value: fmt_count(value) + " MHz")
    return W(
        "功耗上限 %s；图形时钟上限 %s" % (watt, clock),
        "power limit %s; graphics clock at most %s" % (watt, clock),
    )


# 环境表的各行：（中文名, 英文名, 从一个环境块里取值的函数）。
# The rows of the environment table: (Chinese label, English label, the function that reads the
# value from one environment block).
ENV_ROWS: list[tuple[str, str, Callable[[Json], str | None]]] = [
    ("GPU", "GPU", _env_gpu),
    ("驱动", "driver", lambda env: _s(_dig(env, "gpu", "driver")) or None),
    ("CUDA 运行库", "CUDA runtime", lambda env: _env_pairs(env.get("cuda_runtime"))),
    ("OpenMM", "OpenMM", _env_openmm),
    ("插件", "plugin", lambda env: _s(env.get("plugin")) or None),
    ("平台和精度", "platform, precision", _env_platform),
    ("WSL", "WSL", lambda env: yes_no(env.get("wsl"))),
    ("操作系统", "operating system", lambda env: _s(env.get("os")) or None),
    ("CPU", "CPU", lambda env: _s(env.get("cpu")) or None),
    ("Python 和相关的包", "Python and packages", _env_python),
    ("环境变量", "environment variables", lambda env: _env_pairs(env.get("env_vars"), "=")),
    ("GPU 时钟是否锁定", "GPU clocks locked", lambda env: yes_no(env.get("gpu_clocks_locked"))),
    ("GPU 的上限", "GPU limits", _env_limits),
]


def merged(envs: dict[str, Json], pick: Callable[[Json], str | None]) -> str | None:
    """各个环境块里的同一项：都一样就写一个值，不一样就把每个值和它出自哪些文件都写出来；哪个块里
    都没有时返回 None。
    One item over the environment blocks: a single value when they agree, otherwise every value
    with the files it comes from; None when no block has it."""
    groups: dict[str, list[str]] = {}
    for label, env in envs.items():
        value = pick(env)
        if value:
            groups.setdefault(value, []).append(label)
    if len(groups) <= 1:
        return next(iter(groups), None)
    return "; ".join("%s (%s)" % (value, ", ".join(labels)) for value, labels in groups.items())


def fingerprint(path: str) -> str | None:
    """文件内容的 sha256 的前 16 个十六进制数字（cupo_common.code_fingerprints 的定义）；读不了时
    是 None。
    The first 16 hex digits of the sha256 of a file's content (the definition of
    cupo_common.code_fingerprints); None when the file cannot be read."""
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()[:16]
    except OSError:
        return None


def code_table(envs: dict[str, Json]) -> list[list[str]]:
    """代码指纹表的各行：文件、记下的指纹、是哪些结果文件记的、和项目目录里现在的文件比怎么样。
    The rows of the fingerprint table: file, recorded fingerprint, the result files that
    recorded it, and how it compares with the file in the project folder now."""
    seen: dict[tuple[str, str], list[str]] = {}
    for label, env in envs.items():
        for name, value in _dict(env.get("code")).items():
            if _s(value):
                seen.setdefault((str(name), _s(value)), []).append(label)
    rows = []
    for (name, value), labels in seen.items():
        now = fingerprint(os.path.join(HERE, os.path.basename(name)))
        state = (
            W("找不到这个文件", "file not found")
            if now is None
            else (W("相同", "same") if now == value else W("不同", "differs"))
        )
        rows.append(["`%s`" % name, "`%s`" % value, ", ".join(labels), state])
    return rows


def measured_span(loaded: Loaded) -> Text:
    """横幅下面说"从什么时候到什么时候、在什么机器上测的"的那一句：最早的开始时间、最晚的写出时间
    （修改时间靠不住的文件不算）、GPU、驱动和插件。
    The sentence under the banner saying from when to when and on which machine it was
    measured: the earliest start, the latest time of writing (files whose modification time
    cannot be trusted do not count), the GPU, the driver and the plugin."""
    times = [when(loaded, key) for key in loaded.data]
    starts = [(item.start_at, item.started) for item in times if item.start_at is not None]
    ends = [(item.written_at, item.written) for item in times if item.written_at is not None]
    first = min(starts)[1] if starts else na(W("没有文件记下开始时间", "no file records its start"))
    last = max(ends)[1] if ends else na(W("没有可用的修改时间", "no usable modification time"))
    envs = environments(loaded)
    missing = na(W("环境块里没有", "not in the environment blocks"))
    machine = (
        merged(envs, _env_gpu) or missing,
        merged(envs, lambda env: _s(_dig(env, "gpu", "driver")) or None) or missing,
        merged(envs, lambda env: _s(env.get("plugin")) or None) or missing,
    )
    facts = (first, last, *machine, SECTION["measured"])
    return (
        "测量从 %s（第一个 demo 开始）到 %s（最后一个结果文件写出）；%s，驱动 %s，%s。时间、环境、"
        "命令和代码指纹见第 %d 节。" % facts,
        "Measured from %s (first demo started) to %s (last result file written) on %s, driver %s, "
        "%s. Dates, environment, commands and code fingerprints: section %d." % facts,
    )


def banner(page: Page, loaded: Loaded, exposed: Sequence[str] = ()) -> None:
    """标题、"仅限本机"的横幅、和一段说明报告出自哪里、什么时候在什么机器上测的话；模拟运行在这里就
    说出来。exposed 是这份报告要写到的、git 不忽略的位置（加了 --allow-unignored 才会有）。
    The title, the "local only" banner and one paragraph saying where the report comes from and
    when and on which machine it was measured; a simulated run is announced right here. exposed
    lists the places this report goes to that git does not ignore (only with
    --allow-unignored)."""
    page.title(*TITLE)
    items: list[Text] = [
        (
            "**仅限本机。** cuPotential 是预发布软件，其许可证第 2.12 条：未经 NVIDIA "
            "事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。"
            "本报告全是实测值：只把它放在 "
            "git 忽略的位置（`results/`、`RESULTS.local.md`、`results_archive/`），不要提交，不要贴进"
            "邮件或聊天，不要转发。",
            "**LOCAL ONLY.** cuPotential is pre-release software, and under section "
            "2.12 of its licence its performance, benchmark, accuracy or functionality data must "
            "not be distributed or disclosed to third parties without NVIDIA's prior written "
            "permission. This report consists of measured "
            "values: keep it only in places git ignores (`results/`, `RESULTS.local.md`, "
            "`results_archive/`), do not commit it, do not paste it into a mail or a chat, do not "
            "forward it.",
        )
    ]
    if exposed:
        places = ", ".join("`%s`" % show_path(path) for path in exposed)
        items.append(
            (
                "**这一份是加了 `--allow-unignored` 写到 git 不忽略的位置的（%s）：未经 NVIDIA "
                "事先书面许可，不要提交它。**" % places,
                "**This copy was written with `--allow-unignored` to a place git does not ignore "
                "(%s): do not commit it without NVIDIA's prior written permission.**" % places,
            )
        )
    for key, data in loaded.data.items():
        items += [item for item in caveats(data, RESULT_FILES[key]) if "SIMULATED" in item[1]]
    page.quote(items)
    where = show_path(loaded.folder)
    span_zh, span_en = measured_span(loaded)
    page.say(
        "由 `report_results.py` 根据 `%s/` 里的结果文件生成：每个数都是从这些文件算出来的，文件里"
        "没有的数写成 n/a 并说明原因；差、比值和 σ 用的是文件里没有舍入的数，所以和拿这里写出来的"
        "（舍入过的）数去算相比，末位可能不同；文中的路径相对于项目目录。%s" % (where, span_zh),
        "Generated by `report_results.py` from the result files in `%s/`: every number is computed "
        "from those files, and a value they do not hold is written n/a with the reason; "
        "differences, ratios and σ use the unrounded numbers of the files, so their last digit can "
        "differ from what the rounded numbers printed here give; paths are relative to the project "
        "folder. %s" % (where, span_en),
    )


def section_measured(page: Page, loaded: Loaded) -> None:
    """ "测量的时间和环境"一节：每个文件的开始时间、最后一个计时窗口、写出时间和命令，环境表，每个
    demo 的完整命令，代码指纹（除了文件的修改时间，全部取自各文件自己的内容）。
    The section "when and where it was measured": per file the start, the last timed window,
    the time of writing and the command; the environment table; the complete command of each
    demo; the code fingerprints (all of it from the content of the files, except the files'
    modification times)."""
    page.section("测量的时间和环境", "When and where it was measured")
    rows = []
    for key, name in RESULT_FILES.items():
        if key in loaded.data:
            command = _s(_dig(loaded.data[key], "environment", "command"))
            times = when(loaded, key)
            rows.append(
                [
                    "`%s`" % name,
                    times.started,
                    times.last_window,
                    times.written,
                    "`%s`" % command if command else na("missing"),
                ]
            )
        else:
            rows.append(["`%s`" % name, na(loaded.problems[key]), "-", "-", "-"])
    page.table(
        [
            W("结果文件", "result file"),
            W("开始时间", "run started"),
            W("最后一个计时窗口结束", "last timed window ended"),
            W("写出时间", "file written"),
            W("输入的命令", "command as typed"),
        ],
        rows,
    )
    page.say(
        "三栏时间都是当地时间加 UTC 偏移。“开始时间”是 demo 启动时记下的 `environment.date`，不是结果"
        "写出的时刻。“最后一个计时窗口结束”取自文件里的 `timed_window_unix`"
        "（`demo3_fep_binding.json` 是由两支的结果算出来的，自己没有计时窗口）。“写出时间”是文件在"
        "磁盘上的修改时间：复制文件而不保留时间戳会改变它。",
        'The three dates are local time with the UTC offset. "run started" is the '
        "`environment.date` a demo records when it starts, not the moment its result was written. "
        '"last timed window ended" comes from the `timed_window_unix` entries inside the file '
        "(`demo3_fep_binding.json` is computed from the two legs and has no timed window of its "
        'own). "file written" is the modification time of the file on disk: a copy that does not '
        "keep time stamps changes it.",
    )
    envs = environments(loaded)
    missing = na(W("环境块里没有", "not in the environment blocks"))
    page.table(
        [W("项目", "item"), W("环境块里的值", "value in the environment blocks")],
        [[W(zh, en), merged(envs, pick) or missing] for zh, en, pick in ENV_ROWS],
    )
    commands: dict[str, list[str]] = {}
    for key, data in loaded.data.items():
        found = [_s(_dig(data, "settings", "reproduce"))]
        if key == "binding":
            found = [_s(value) for value in _dict(data.get("reproduce")).values()]
        for command in found:
            if command and FILE_LABEL[key] not in commands.setdefault(command, []):
                commands[command].append(FILE_LABEL[key])
    if commands:
        page.say(
            "每个 demo 的完整命令（结果文件自己记下的 `reproduce`，所有选项都写明）：",
            "The complete command of each demo (the `reproduce` entry the result files record, "
            "with every option spelt out):",
        )
        page.bullets(
            [
                ("%s: `%s`" % (", ".join(labels), command),) * 2
                for command, labels in commands.items()
            ]
        )
    else:
        page.say(
            "没有一个结果文件记下完整的命令（`settings.reproduce`）。",
            "No result file records its complete command (`settings.reproduce`).",
        )
    code = code_table(envs)
    if code:
        page.say(
            "代码指纹（文件内容 sha256 的前 16 位，由各个 demo 在运行开始时记下）。最后一栏拿它和项目"
            "目录里现在的文件比：",
            "Code fingerprints (the first 16 hex digits of the sha256 of the file, recorded by "
            "each demo when it started). The last column compares them with the files in the "
            "project folder now:",
        )
        page.table(
            [
                W("文件", "file"),
                W("记下的指纹", "recorded fingerprint"),
                W("记录它的结果文件", "recorded by"),
                W("和现在的文件相比", "against the file on disk now"),
            ],
            code,
        )
        page.say(
            "“不同”表示磁盘上现在的这个文件不是测量时的那个版本：报告里的数出自记下指纹的那个版本。",
            '"differs" means that the file on disk now is not the version that was measured: the '
            "numbers of this report come from the version whose fingerprint was recorded.",
        )
    else:
        page.say(
            "结果文件没有记下代码指纹（`environment.code`）。",
            "The result files record no code fingerprints (`environment.code`).",
        )


# ==============================================================================================
# 6. demo2：MD 吞吐 / demo2: MD throughput
# ==============================================================================================
def is_reference(group: str) -> bool:
    """这个组名是不是参照体系的组。 / Whether this group name is the group of reference systems."""
    return group.strip().lower() == REFERENCE_GROUP


def demo2_rows(data: Json) -> list[Json]:
    """demo2 的每个结果（一个体系的一个系综）一行，按报告的顺序：非参照的组在前（按文件里出现的
    顺序），参照体系在后；组内按原子数。O(n log n)。
    One row per result of demo2 (one ensemble of one system) in the order of the report: the
    groups that are not the reference group first (in their order in the file), the reference
    systems last; by atom count inside a group. O(n log n)."""
    rows: list[Json] = []
    for system in _list(data.get("systems")):
        if not isinstance(system, dict):
            continue
        name = _s(system.get("name")) or _s(system.get("spec")) or "?"
        base = {
            "name": name,
            "group": _s(system.get("group")),
            "atoms": _look(system, "n_atoms"),
            "system": system,
        }
        runs = {
            str(key): run for key, run in _dict(system.get("runs")).items() if isinstance(run, dict)
        }
        for ensemble, run in runs.items() or [("", {})]:
            flags_block = run.get("flags")
            flags = {key: _strings(_dict(flags_block).get(key)) for key in ("off", "on", "run")}
            clean = run.get("clean") if isinstance(run.get("clean"), bool) else None
            if clean is None and isinstance(flags_block, dict):
                clean = not any(flags.values())
            rows.append(
                dict(
                    base,
                    ensemble=ensemble,
                    run=run,
                    flags=flags,
                    notes=_strings(run.get("notes")),
                    clean=clean if run else None,
                    speedup=_look(run, "speedup"),
                )
            )
    several = len({row["ensemble"] for row in rows if row["ensemble"]}) > 1
    groups: list[str] = []
    for row in rows:
        shown = TARGET_NAMES.get(row["name"].lower(), row["name"])
        row["display"] = "%s (%s)" % (shown, row["ensemble"].upper()) if several else shown
        if row["group"] not in groups:
            groups.append(row["group"])
    groups.sort(
        key=is_reference
    )  # 稳定排序：参照组挪到最后 / a stable sort: the reference group goes last
    rows.sort(
        key=lambda row: (
            groups.index(row["group"]),
            row["atoms"][0] is None,
            row["atoms"][0] or 0.0,
        )
    )
    return rows


def focus_rows(rows: list[Json]) -> tuple[list[Json], str]:
    """结论说的那些结果和它们的名字：第一个非参照的组；没有这样的组时是全部结果。
    The results the headline speaks about, and their name: the first group that is not the
    reference group; all results when there is no such group."""
    for row in rows:
        if row["group"] and not is_reference(row["group"]):
            return [other for other in rows if other["group"] == row["group"]], row["group"]
    if any(row["group"] for row in rows):
        return rows, W("全部体系", "all systems")
    return rows, W("全部体系（文件里没有分组）", "all systems (the file has no groups)")


def arm_number(run: Json, arm: str, *keys: Any) -> Found:
    """run 的一条路径里的一个数；这条路径不在文件里时，原因写的是这一点。
    A number of one arm of run; when the arm is not in the file the reason says so."""
    if not isinstance(run.get(arm), dict):
        return None, ARM_MISSING
    return _look(run[arm], *keys)


def verdict(row: Json) -> str:
    """一个结果的判定：干净，或者带标记（每条路径的标记都写出来），或者没有判定的原因。
    The verdict of one result: clean, or flagged with the flags of each arm, or the reason why
    there is none."""
    if not row["run"]:
        return W("没有运行", "no run recorded")
    if row["clean"] is None:
        return na(W("文件里没有 flags 也没有 clean", "the file has neither flags nor clean"))
    if row["clean"]:
        return W("干净", "clean")
    labels = {"off": "OFF", "on": "ON", "run": W("整体", "run")}
    parts = [
        "%s: %s" % (labels[key], ", ".join(row["flags"][key]))
        for key in labels
        if row["flags"][key]
    ]
    listed = "; ".join(parts) or W("文件没有列出标记", "the file lists no flag")
    return W("带标记", "flagged") + " - " + listed


# 每个标记和说明的一句话解释：（中文, 英文, settings.flag_thresholds 里的键, 换算因子, 单位）。句子里
# 的 %s 是文件记下的阈值。键的顺序就是表里的顺序。
# One sentence per flag and note: (Chinese, English, the key in settings.flag_thresholds, the
# scale, the unit). %s in a sentence is the threshold the file records. The order of the keys is
# the order in the table.
MARK_MEANING: dict[str, tuple[str, str, str, float, str]] = {
    "disturbed": (
        "有一次重复测量的前后，GPU 上有别的任务在计算",
        "another job was computing on the GPU before or after a repeat",
        "",
        1.0,
        "",
    ),
    "quiet_check_unavailable": (
        "有一次重复的安静检查给不出结论（nvidia-smi 没有回答）",
        "the quiet check of a repeat could not tell (no answer from nvidia-smi)",
        "",
        1.0,
        "",
    ),
    "unstable": (
        "有一次重复的最后两个计时块相差超过 %s",
        "the last two timed blocks of a repeat differ by more than %s",
        "unstable_block_tolerance",
        100.0,
        " %",
    ),
    "repeats_disagree": (
        "各次重复的中位数相差超过 %s（(最大 - 最小) / 中位数）",
        "the medians of the repeats differ by more than %s ((max - min) / median)",
        "repeats_disagree_pct",
        1.0,
        " %",
    ),
    "noisy": (
        "有一次重复内部各计时块相差超过 %s（(最大 - 最小) / 中位数）",
        "the timed blocks inside a repeat differ by more than %s ((max - min) / median)",
        "noisy_spread_pct",
        1.0,
        " %",
    ),
    "cpu_contention": (
        "有一次重复开始时，主机 CPU 的 canary 用时超过本进程到那时为止最快一次的 %s 倍",
        "at the start of a repeat the host's CPU canary took more than %s times as long as the "
        "fastest one of the process up to then",
        "cpu_contention_ratio",
        1.0,
        "",
    ),
    "non_finite": (
        "有一次重复结束时势能不是有限值，或者有一个计时块不是有限值",
        "a repeat ended with a non-finite potential energy, or a timed block is not finite",
        "",
        1.0,
        "",
    ),
    "clock_mismatch": (
        "ON 和 OFF 的 GPU 时钟中位数相差超过 %s",
        "the median GPU clocks of ON and OFF differ by more than %s",
        "clock_mismatch_tolerance",
        100.0,
        " %",
    ),
    "missing_arm": (
        "两条路径只有一条有数据，没有加速比",
        "only one of the two arms has data; there is no speedup",
        "",
        1.0,
        "",
    ),
}


def mark_meaning(data: Json, mark: str) -> str:
    """一个标记或说明的意思：结果文件自己带着定义就用它的，否则用 MARK_MEANING，阈值取自文件。
    What a flag or note means: the result file's own definition when it carries one, otherwise
    MARK_MEANING with the threshold taken from the file."""
    for block in (
        data.get("flag_meaning"),
        _dig(data, "settings", "flag_meaning"),
        data.get("flag_definitions"),
    ):
        own = _dict(block).get(mark)
        pair = (
            _strings(own)
            if isinstance(own, list)
            else [_s(_dict(own).get("zh")), _s(_dict(own).get("en"))]
        )
        if _s(own):
            return _s(own)
        if len(pair) == 2 and all(pair):
            return W(pair[0], pair[1])
    if mark not in MARK_MEANING:
        return W(
            "本脚本不认识这个名字，照文件里的写法列出",
            "a name this script does not know, listed as the file writes it",
        )
    zh, en, key, scale, unit = MARK_MEANING[mark]
    if not key:
        return W(zh, en)
    threshold = _num(_dig(data, "settings", "flag_thresholds", key))
    if threshold is None:
        return W(zh % "阈值（文件里没有记录）", en % "the threshold (not recorded in the file)")
    value = "%g%s" % (scale * threshold, unit)
    return W(zh % value, en % value)


def marks_table(data: Json, rows: list[Json]) -> list[list[str]]:
    """出现过的每个标记和说明一行：名字、是标记还是说明、出现在哪条路径的哪些体系上、意思。
    One row per flag and note that occurs: its name, whether it is a flag or a note, on which
    arm of which systems it occurs, and what it means."""
    places: dict[tuple[str, str], dict[str, list[str]]] = {}
    for row in rows:
        for key in ("off", "on", "run"):
            for flag in row["flags"][key]:
                places.setdefault(("flag", flag), {}).setdefault(key, []).append(row["display"])
        for note in row["notes"]:
            places.setdefault(("note", note), {}).setdefault("run", []).append(row["display"])
    known = list(MARK_MEANING)
    order = sorted(
        places,
        key=lambda item: (
            item[0] != "flag",
            known.index(item[1]) if item[1] in known else len(known),
            item[1],
        ),
    )
    labels = {"off": "OFF: ", "on": "ON: ", "run": ""}
    table = []
    for kind, mark in order:
        where = "; ".join(
            labels[key] + ", ".join(names) for key, names in places[(kind, mark)].items()
        )
        word = W("标记", "flag") if kind == "flag" else W("说明", "note")
        table.append(["`%s`" % mark, word, where, mark_meaning(data, mark)])
    return table


def doubts_demo2(rows: list[Json]) -> list[Text]:
    """demo2 每个结果里存下来的加速比、包络和各次重复的范围，和同一个结果里的中位数、上下界、各次
    重复的加速比对不上的地方（见 Doubts）。只有一条路径而文件仍然存着加速比时，说明它核对不了。
    Where the speedup, the envelope and the per-repeat range a result of demo2 stores do not
    agree with the medians, the bounds and the per-repeat speedups of the same result (see
    Doubts). A speedup stored for a result with one arm only is said to be uncheckable."""
    doubts = Doubts()
    for row in rows:
        run = row["run"]
        median, low, high = (
            [arm_number(run, arm, key) for arm in ARMS]
            for key in ("ns_per_day", "ns_per_day_low", "ns_per_day_high")
        )
        name = row["display"] + ": `%s`"
        doubts.check(
            name % "speedup", row["speedup"], median, lambda off, on: on / off, fmt_ratio, lone=True
        )
        doubts.check(
            name % "speedup_low",
            _look(run, "speedup_low"),
            [high[0], low[1]],
            lambda off, on: on / off,
            fmt_ratio,
        )
        doubts.check(
            name % "speedup_high",
            _look(run, "speedup_high"),
            [low[0], high[1]],
            lambda off, on: on / off,
            fmt_ratio,
        )
        repeats = [_num(value) for value in _list(run.get("speedup_per_repeat"))]
        if repeats and None not in repeats:
            for key, pick in (("speedup_per_repeat_min", min), ("speedup_per_repeat_max", max)):
                doubts.check(
                    name % key,
                    _look(run, key),
                    [(pick(repeats), "")],
                    lambda value: value,
                    fmt_ratio,
                )
    return doubts.items


def headline_demo2(loaded: Loaded) -> Text:
    """结论里 demo2 的那一句：基准集里干净的和带标记的运行各自的个数和加速比范围。
    The demo2 sentence of the headline: count and speedup range of the clean and of the flagged
    runs of the benchmark set."""
    if "demo2" not in loaded.data:
        return (
            "demo2：%s。" % na(loaded.problems["demo2"]),
            "demo2: %s." % na(loaded.problems["demo2"]),
        )
    data = loaded.data["demo2"]
    rows = demo2_rows(data)
    focus, group = focus_rows(rows)
    if not focus:
        why = na(W("文件里没有体系", "the file holds no system"))
        return ("demo2：%s。" % why, "demo2: %s." % why)
    kinds: dict[Any, list[float]] = {True: [], False: [], None: []}
    for row in focus:
        if row["speedup"][0] is not None:
            kinds[row["clean"]].append(row["speedup"][0])
    without = len(focus) - sum(len(values) for values in kinds.values())

    def part(values: list[float], zh: str, en: str, lead: Text) -> Text:
        if not values:
            return "没有%s的运行" % zh, "no %s run" % en
        many = "s" if len(values) > 1 else ""
        text = spread(values, fmt_ratio)
        return (
            "%d 个%s的运行，%s%s" % (len(values), zh, lead[0], text),
            "%d %s run%s, %s%s" % (len(values), en, many, lead[1], text),
        )

    clean = part(kinds[True], "干净", "clean", ("ON ÷ OFF 为 ", "ON ÷ OFF "))
    flagged = part(kinds[False], "带标记", "flagged", ("", ""))
    word = (
        ("体系", "systems") if len({row["ensemble"] for row in rows}) <= 1 else ("结果", "results")
    )
    zh = "demo2，MD 吞吐，%s（%d 个%s）：%s；%s" % (
        group,
        len(focus),
        word[0],
        *clean[:1],
        flagged[0],
    )
    en = "demo2, MD throughput, %s (%d %s): %s; %s" % (
        group,
        len(focus),
        word[1],
        clean[1],
        flagged[1],
    )
    if kinds[False]:
        zh += "（标记见第 %d 节的表）" % SECTION["demo2"]
        en += " (their flags are in the table of section %d)" % SECTION["demo2"]
    if kinds[None]:
        text = spread(kinds[None], fmt_ratio)
        zh += "；%d 个运行在文件里没有判定，%s" % (len(kinds[None]), text)
        en += "; %d run(s) without a verdict in the file, %s" % (len(kinds[None]), text)
    if without:
        zh += "；另有 %d 个没有加速比" % without
        en += "; %d more without a speedup" % without
    n_clean = sum(1 for row in rows if row["clean"] is True)
    n_flagged = sum(1 for row in rows if row["clean"] is False)
    zh += "。文件里全部 %d 个%s：%d 个干净，%d 个带标记" % (len(rows), word[0], n_clean, n_flagged)
    en += ". All %d %s of the file: %d clean, %d flagged" % (len(rows), word[1], n_clean, n_flagged)
    if len(rows) - n_clean - n_flagged:
        zh += "，%d 个没有判定" % (len(rows) - n_clean - n_flagged)
        en += ", %d without a verdict" % (len(rows) - n_clean - n_flagged)
    zh, en = zh + "。", en + "."
    if "incomplete" in data:
        zh += "这次运行被中断了（文件里还留着 incomplete），以上只是已经写进文件的部分。"
        en += ' The run was interrupted (the file still carries "incomplete"): the above covers only what had been written.'
    for extra in caveats(data, RESULT_FILES["demo2"]):
        zh, en = zh + extra[0], en + " " + extra[1]
    note = doubt_note(doubts_demo2(rows), "demo2")
    return zh + note[0], en + note[1]


def headline_tables(page: Page, loaded: Loaded) -> None:
    """结论下面的两张小表：基准集（demo2 的第一个非参照的组）每个体系一行，和 ddG、离实验值的距离、
    到拿到结果的时间。它们是第 2 节和第 4 节的表的摘录，放在这里是为了打开报告的第一屏就是结果。
    The two small tables under the headline: one row per system of the benchmark set (the first
    group of demo2 that is not the reference group), and ddG, its distance from experiment and
    the time to solution. They are extracts of the tables of sections 2 and 4, placed here so
    that the first screen of the report is the results."""
    if "demo2" in loaded.data:
        focus, group = focus_rows(demo2_rows(loaded.data["demo2"]))
        table = [
            [
                row["display"],
                show(row["atoms"], fmt_count),
                show(arm_number(row["run"], "off", "ns_per_day"), fmt_throughput),
                show(arm_number(row["run"], "on", "ns_per_day"), fmt_throughput),
                show(row["speedup"], fmt_ratio)
                + (" †" if row["clean"] is False and row["speedup"][0] is not None else ""),
                span(
                    _look(row["run"], "speedup_per_repeat_min"),
                    _look(row["run"], "speedup_per_repeat_max"),
                    fmt_ratio,
                ),
                W("干净", "clean")
                if row["clean"]
                else (W("带标记", "flagged") if row["clean"] is False else "-"),
            ]
            for row in focus
        ]
        if table:
            facts = (group, SECTION["demo2"])
            page.say(
                "demo2，%s：ns/day 是中位数；† = 带标记的运行，标记本身、包络、每瓦的吞吐和精度见"
                "第 %d 节。" % facts,
                "demo2, %s: ns/day are medians; † = a flagged run; the flags themselves, the "
                "envelope, the throughput per watt and the accuracy are in section %d." % facts,
            )
            page.table(
                [
                    W("体系", "system"),
                    W("原子数", "atoms"),
                    "OFF (ns/day)",
                    "ON (ns/day)",
                    W("加速比 ON ÷ OFF", "speedup ON ÷ OFF"),
                    W("各次重复的加速比", "per-repeat speedups"),
                    W("判定", "verdict"),
                ],
                table,
            )
    if "binding" in loaded.data:
        numbers_ = binding_numbers(loaded.data["binding"])
        facts3 = (show(numbers_["experiment"], fmt_energy), SECTION["demo3"])
        page.say(
            "demo3：± 是 MBAR 的标准误；实验值 %s kcal/mol；每一支的表在第 %d 节。" % facts3,
            "demo3: ± is the standard error of MBAR; experiment %s kcal/mol; the tables of each "
            "leg are in section %d." % facts3,
        )
        page.table(
            [W("量", "quantity"), "OFF", "ON"],
            [
                ["ΔΔG_bind (kcal/mol)"]
                + [
                    pm(numbers_[arm]["ddg"], numbers_[arm]["sigma"], fmt_energy, fixed(2))
                    for arm in ARMS
                ],
                [W("计算值 - 实验值 (kcal/mol)", "computed - experiment (kcal/mol)")]
                + [show(numbers_[arm]["away"], fmt_energy) for arm in ARMS],
                [W("到拿到结果的时间（两支合计）", "time to solution (both legs)")]
                + [show(numbers_[arm]["wall"], fmt_seconds) for arm in ARMS],
            ],
        )


def section_demo2(page: Page, loaded: Loaded) -> None:
    """demo2 一节：状态和测法，然后是总表、文件自己对不上的地方、每条路径的明细、精度表、标记和说明
    （各一个函数）。
    The demo2 section: its status and how it was measured, then the main tables, where the file
    does not agree with itself, the details of each arm, the accuracy tables and the flags and
    notes (one function each)."""
    page.section("demo2：MD 吞吐", "demo2: MD throughput")
    if "demo2" not in loaded.data:
        page.say(na(loaded.problems["demo2"]) + "。", na(loaded.problems["demo2"]) + ".")
        return
    data = loaded.data["demo2"]
    settings = _dict(data.get("settings"))
    rows = demo2_rows(data)
    for zh, en in caveats(data, RESULT_FILES["demo2"]):
        page.say(zh, en)
    if "incomplete" in data:
        step = (
            quoted(_dig(data, "incomplete", "last_step"))
            if _dig(data, "incomplete", "last_step")
            else na("missing")
        )
        page.say(
            "**这次运行被中断了**：文件里还留着 `incomplete`，最后完成的一步是“%s”。下面只是已经写进文件的"
            "部分。" % step,
            "**The run was interrupted**: the file still carries `incomplete`, and the last "
            'completed step is "%s". What follows covers only what had been written.' % step,
        )
    if data.get("quiet_wait_budget_exhausted") is True:
        page.say(
            "等待 GPU 安静下来的预算在这次运行里用完了（`quiet_wait_budget_exhausted`）。",
            "The budget for waiting for a quiet GPU ran out during this run "
            "(`quiet_wait_budget_exhausted`).",
        )
    summary = data.get("summary")
    count = lambda key: show(_look(summary, key), fmt_count)  # noqa: E731
    if isinstance(summary, dict):
        page.say(
            "文件自己的小结：要求的 %s 个结果里有 %s 个，其中 %s 个干净，%s 个带标记。"
            % (count("n_requested"), count("n_runs"), count("n_clean"), count("n_flagged")),
            "The file's own summary: it holds %s of the %s requested results, %s clean and %s "
            "flagged."
            % (count("n_runs"), count("n_requested"), count("n_clean"), count("n_flagged")),
        )
    design = (
        show(_look(settings, "repeats"), fmt_count),
        quoted(settings.get("order")) if _s(settings.get("order")) else na("missing"),
        show(_look(settings, "n_blocks"), fmt_count),
        show(_look(settings, "timestep_fs"), fmt_plain),
        ", ".join(text.upper() for text in _strings(settings.get("ensembles"))) or na("missing"),
    )
    page.say(
        "测法：每个体系每条路径重复 %s 次（顺序 %s），每次 %s 个计时块，时间步长 %s fs，系综 %s。"
        "ns/day 是一条路径全部计时块的中位数。" % design,
        "How it was measured: %s repeats per arm of every system (order %s), %s timed blocks per "
        "repeat, a %s fs time step, ensemble %s. ns/day is the median over all timed blocks of an "
        "arm." % design,
    )
    if _s(settings.get("statistic")):
        page.say(
            "文件自己对统计量的定义（原话）：“%s”。" % quoted(settings.get("statistic")),
            'The file\'s own definition of the statistic (quoted): "%s".'
            % quoted(settings.get("statistic")),
        )
    if not rows:
        page.say(
            na(W("文件里没有体系", "the file holds no system")) + "。",
            na(W("文件里没有体系", "the file holds no system")) + ".",
        )
        return
    demo2_main_tables(page, rows)
    page.doubts(doubts_demo2(rows))
    demo2_arm_details(page, rows)
    demo2_accuracy(page, rows)
    demo2_marks(page, data, rows)


def demo2_main_tables(page: Page, rows: list[Json]) -> None:
    """demo2 的总表，每个组一张：两条路径的中位数、加速比（带标记的有 †）、包络、各次重复的范围、
    判定和说明；然后是文件记下的跳过、错误和拒绝。
    The main tables of demo2, one per group: the medians of the two arms, the speedup (with † when
    flagged), the envelope, the per-repeat range, the verdict and the notes; then the skips,
    errors and refusals the file records."""
    header = [
        W("体系", "system"),
        W("原子数", "atoms"),
        "OFF (ns/day)",
        "ON (ns/day)",
        W("加速比 ON ÷ OFF", "speedup ON ÷ OFF"),
        W("包络", "envelope"),
        W("各次重复的加速比", "per-repeat speedups"),
        W("判定", "verdict"),
        W("说明", "notes"),
    ]
    groups: list[str] = []
    for row in rows:
        if row["group"] not in groups:
            groups.append(row["group"])
    for group in groups:
        if is_reference(group):
            page.sub("参照体系", "Reference systems")
        else:
            page.sub(group or "（文件里没有分组）", group or "(no group in the file)")
        table = []
        for row in (row for row in rows if row["group"] == group):
            run = row["run"]
            mark = " †" if row["clean"] is False and row["speedup"][0] is not None else ""
            table.append(
                [
                    row["display"],
                    show(row["atoms"], fmt_count),
                    show(arm_number(run, "off", "ns_per_day"), fmt_throughput),
                    show(arm_number(run, "on", "ns_per_day"), fmt_throughput),
                    show(row["speedup"], fmt_ratio) + mark,
                    span(_look(run, "speedup_low"), _look(run, "speedup_high"), fmt_ratio),
                    span(
                        _look(run, "speedup_per_repeat_min"),
                        _look(run, "speedup_per_repeat_max"),
                        fmt_ratio,
                    ),
                    verdict(row),
                    ", ".join(row["notes"]) or "-",
                ]
            )
        page.table(header, table)
    page.say(
        "† = 带标记的运行，它的标记写在“判定”一栏。“说明”不是标记，不改变判定。包络是两条路径相反的"
        "上下界之比，不是置信区间；“各次重复的加速比”是第 i 次 ON 除以第 i 次 OFF 的最小值和最大值。",
        "† = a flagged run; its flags are in the verdict column. A note is not a flag and does not "
        "change the verdict. The envelope is the ratio of opposite bounds of the two arms, not a "
        "confidence interval; the per-repeat speedups are the smallest and the largest of repeat "
        "i of ON over repeat i of OFF.",
    )
    problems: list[Text] = []
    seen: set[str] = set()
    for row in rows:
        system = row["system"]
        if row["name"] in seen:
            continue
        seen.add(row["name"])
        if system.get("skipped"):
            text = quoted(system.get("skipped"))
            problems.append(
                (
                    "%s：被跳过（%s）" % (row["display"], text),
                    "%s: skipped (%s)" % (row["display"], text),
                )
            )
        for key, zh, en in (("errors", "错误", "error"), ("refusals", "拒绝", "refusal")):
            for ensemble, text in _dict(system.get(key)).items():
                item = (row["display"], ensemble, quoted(text))
                problems.append(
                    (
                        "%s（%s）：%s：%s" % (item[0], item[1], zh, item[2]),
                        "%s (%s): %s: %s" % (item[0], item[1], en, item[2]),
                    )
                )
    if problems:
        page.say(
            "文件记下的跳过、错误和拒绝（原话）：",
            "Skips, errors and refusals the file records (quoted):",
        )
        page.bullets(problems)


def demo2_arm_details(page: Page, rows: list[Json]) -> None:
    """demo2 每条路径一行的明细：上下界（按 bounds_kind 命名）、每瓦的吞吐、负载下的时钟、功耗、温度。
    One row per arm of demo2: the bounds (named by bounds_kind), throughput per watt, and clock,
    power and temperature under load."""
    page.sub("每条路径的明细", "Each arm in detail")
    page.say(
        "上下界的名字（min-max 或 p05-p95）是文件自己写的。时钟、功耗和温度是负载下各次重复的 p50 的"
        "中位数；“每瓦”是每次重复的 ns/day 除以该次重复的整卡功耗 p50，再取中位数。",
        "The name of the bounds (min-max or p05-p95) is the file's own. Clock, power and "
        'temperature are the median over the repeats of each repeat\'s p50 under load; "per watt" '
        "is the median over the repeats of a repeat's ns/day over its board power p50.",
    )
    detail = []
    for row in rows:
        for arm in ARMS:
            record = row["run"].get(arm)
            if not isinstance(record, dict):
                detail.append([row["display"], ARM_NAME[arm], na(ARM_MISSING)] + ["-"] * 7)
                continue

            def typical(key: str, record: Json = record) -> Found:
                found = _look(record, key + "_median")
                return found if found[0] is not None else _look(record, "gpu", key)

            kind = _s(record.get("bounds_kind")) or W(
                "文件没有写明是哪一种", "kind not named in the file"
            )
            bounds = span(
                _look(record, "ns_per_day_low"), _look(record, "ns_per_day_high"), fmt_throughput
            )
            ratio = (
                show(_look(row["run"], "clock_ratio_on_over_off"), fixed(2)) if arm == "on" else "-"
            )
            detail.append(
                [
                    row["display"],
                    ARM_NAME[arm],
                    show(_look(record, "ns_per_day"), fmt_throughput),
                    "%s (%s)" % (bounds, kind),
                    "%s (%s)"
                    % (
                        show(_look(record, "n_blocks"), fmt_count),
                        show(_look(record, "n_repeats"), fmt_count),
                    ),
                    show(_look(record, "ns_per_day_per_gpu_board_watt"), fmt_throughput),
                    show(typical("clock_mhz_p50"), fmt_count),
                    show(typical("power_w_p50"), fixed(1)),
                    show(typical("temperature_c_p50"), fixed(1)),
                    ratio,
                ]
            )
    page.table(
        [
            W("体系", "system"),
            W("路径", "arm"),
            W("中位数 (ns/day)", "median (ns/day)"),
            W("上下界 (ns/day)", "bounds (ns/day)"),
            W("计时块数（重复次数）", "timed blocks (repeats)"),
            W("每瓦 (ns/day/W)", "per GPU board watt (ns/day/W)"),
            W("GPU 时钟 (MHz)", "GPU clock (MHz)"),
            W("整卡功耗 (W)", "board power (W)"),
            W("温度 (°C)", "temperature (°C)"),
            W("时钟之比 ON ÷ OFF", "clock ratio ON ÷ OFF"),
        ],
        detail,
    )


def demo2_accuracy(page: Page, rows: list[Json]) -> None:
    """demo2 的两张精度表：ON 对 OFF（Prolate 分裂和 PME 分裂），以及每个引擎对收敛的参照。
    The two accuracy tables of demo2: ON against OFF (Prolate and PME splitting), and each engine
    against the converged reference."""
    page.sub("精度", "Accuracy")
    forces = sorted({_s(_dig(row["run"], "on", "notes", "force")) for row in rows} - {""})
    used = "；计时的 ON 用的是 %s" % ", ".join(forces) if forces else ""
    used_en = "; the timed ON arm used %s" % ", ".join(forces) if forces else ""
    page.say(
        "ON 对 OFF，同一组坐标上的单点：能量的相对差和力的相对 RMSE，Prolate 分裂和 PME 分裂各一组%s。"
        % used,
        "ON against OFF, single points at identical coordinates: relative energy difference and "
        "relative force RMSE, once for the Prolate splitting and once for the PME splitting%s."
        % used_en,
    )
    systems: list[Json] = []
    for row in rows:
        if row["name"] not in [other["name"] for other in systems]:
            systems.append(row)
    acc = lambda row, *keys: show(_look(row["system"], "accuracy", *keys), fmt_exp)  # noqa: E731
    name = lambda row: TARGET_NAMES.get(row["name"].lower(), row["name"])  # noqa: E731
    page.table(
        [
            W("体系", "system"),
            W("Prolate：能量相对差", "Prolate: rel. energy difference"),
            W("Prolate：力的相对 RMSE", "Prolate: rel. force RMSE"),
            W("PME 分裂：能量相对差", "PME splitting: rel. energy difference"),
            W("PME 分裂：力的相对 RMSE", "PME splitting: rel. force RMSE"),
        ],
        [
            [
                name(row),
                acc(row, "prolate", "rel_energy_diff"),
                acc(row, "prolate", "rel_force_rmse"),
                acc(row, "pme", "rel_energy_diff"),
                acc(row, "pme", "rel_force_rmse"),
            ]
            for row in systems
        ],
    )
    described = sorted(
        {_s(_dig(row["system"], "accuracy", "reference", "description")) for row in systems} - {""}
    )
    reference = "; ".join(described) or na("missing")
    page.say(
        "每个引擎对同一个收敛的参照（文件的原话：%s）：力的相对 RMSE 和能量的相对差。和上面吞吐的表"
        "对照着看，可以知道各个引擎在速度上的差别有没有伴随力的误差上的差别。" % reference,
        "Each engine against one converged reference (in the file's words: %s): relative force "
        "RMSE and relative energy difference. Read next to the throughput tables above, this "
        "table tells whether a difference in speed between the engines goes with a difference "
        "in force error." % reference,
    )
    page.table(
        [
            W("体系", "system"),
            W("力：OFF", "force: OFF"),
            W("力：ON Prolate", "force: ON Prolate"),
            W("力：ON PME 分裂", "force: ON PME splitting"),
            W("能量：OFF", "energy: OFF"),
            W("能量：ON Prolate", "energy: ON Prolate"),
            W("能量：ON PME 分裂", "energy: ON PME splitting"),
        ],
        [
            [name(row)]
            + [
                acc(row, "reference", "%s_rel_%s" % (engine, what))
                for what in ("force_rmse", "energy_diff")
                for engine in ("off", "on_prolate", "on_pme")
            ]
            for row in systems
        ],
    )
    errors = [
        (name(row), quoted(_dig(row["system"], "accuracy", "reference_error")))
        for row in systems
        if _dig(row["system"], "accuracy", "reference_error")
    ]
    if errors:
        page.say(
            "参照单点没有算出来的体系（原话）：",
            "Systems whose reference single point failed (quoted):",
        )
        page.bullets([("%s：%s" % item, "%s: %s" % item) for item in errors])


def demo2_marks(page: Page, data: Json, rows: list[Json]) -> None:
    """demo2 里出现过的标记和说明的表（名字、种类、出现在哪里、意思），和每条路径上各出现几次。
    The table of the flags and notes that occur in demo2 (name, kind, where, meaning), and how
    often each occurs per arm."""
    page.sub("标记和说明", "Flags and notes")
    marks = marks_table(data, rows)
    if not marks:
        page.say("这个文件里没有出现任何标记或说明。", "No flag and no note occurs in this file.")
        return
    page.say(
        "下面是这个文件里出现过的标记和说明。标记让一个结果不再“干净”；说明只是记录一个情况，不改变判定。"
        "阈值取自文件的 `settings.flag_thresholds`。",
        'The flags and notes that occur in this file. A flag makes a result no longer "clean"; a '
        "note records a circumstance and does not change the verdict. The thresholds come from the "
        "file's `settings.flag_thresholds`.",
    )
    page.table(
        [
            W("名字", "name"),
            W("种类", "kind"),
            W("出现在", "where it occurs"),
            W("意思", "meaning"),
        ],
        marks,
    )
    tally = []
    for key, label in (("off", "OFF"), ("on", "ON"), ("run", W("整体", "run"))):
        counts: dict[str, int] = {}
        for row in rows:
            for flag in row["flags"][key]:
                counts[flag] = counts.get(flag, 0) + 1
        listed = ", ".join("%s × %d" % item for item in counts.items()) or W("无", "none")
        tally.append("%s: %s" % (label, listed))
    page.say(
        "各条路径上标记出现的次数（全部 %d 个结果）：%s。" % (len(rows), "；".join(tally)),
        "How often each flag occurs per arm (over all %d results): %s."
        % (len(rows), "; ".join(tally)),
    )


# ==============================================================================================
# 7. demo1：同样的物理 / demo1: same physics
# ==============================================================================================
def _jacobi_largest(matrix: list[list[float]]) -> list[float]:
    """对称 4 x 4 矩阵最大本征值对应的单位本征向量（循环 Jacobi 旋转；O(1)）。
    The unit eigenvector of the largest eigenvalue of a symmetric 4 x 4 matrix (cyclic Jacobi
    rotations; O(1))."""
    n = 4
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    total = sum(value * value for row in a for value in row)
    for _ in range(64):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        if off <= 1e-26 * total:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if a[p][q] == 0.0:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.hypot(theta, 1.0))
                c = 1.0 / math.hypot(t, 1.0)
                s = t * c
                for k in range(n):
                    a[k][p], a[k][q] = c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]
                for k in range(n):
                    a[p][k], a[q][k] = c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]
                for k in range(n):
                    v[k][p], v[k][q] = c * v[k][p] - s * v[k][q], s * v[k][p] + c * v[k][q]
    best = max(range(n), key=lambda i: a[i][i])
    return [v[k][best] for k in range(n)]


def superpose(
    mobile: Sequence[Sequence[float]], reference: Sequence[Sequence[float]]
) -> list[list[float]]:
    """把 mobile（N x 3）用最优的刚体平移加旋转叠到 reference 上，返回叠好的坐标。只允许旋转，不允许
    镜像（Horn 的四元数解法，和 plot_on_off.py 的 Kabsch 叠合给出同一个结果）。O(N)。
    Superpose mobile (N x 3) on reference by the optimal rigid translation and rotation and
    return the superposed coordinates. A rotation, never a reflection (Horn's quaternion
    solution; the same result as the Kabsch superposition of plot_on_off.py). O(N)."""
    count = len(mobile)
    centre_m = [sum(point[k] for point in mobile) / count for k in range(3)]
    centre_r = [sum(point[k] for point in reference) / count for k in range(3)]
    a = [[point[k] - centre_m[k] for k in range(3)] for point in mobile]
    b = [[point[k] - centre_r[k] for k in range(3)] for point in reference]
    s = [[sum(p[i] * q[j] for p, q in zip(a, b, strict=True)) for j in range(3)] for i in range(3)]
    quaternion = _jacobi_largest(
        [
            [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
            [s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
            [s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
            [s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]],
        ]
    )
    w, x, y, z = quaternion
    rotation = [
        [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (y * x + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
        [2.0 * (z * x - w * y), 2.0 * (z * y + w * x), w * w - x * x - y * y + z * z],
    ]
    return [
        [sum(rotation[i][k] * point[k] for k in range(3)) + centre_r[i] for i in range(3)]
        for point in a
    ]


def _decode_ca(
    record: Any, n_atoms: int, picked: list[int]
) -> tuple[list[float], list[list[list[float]]]] | None:
    """把帧文件里一条路径的记录解码成（时间 ps, 每一帧里选中原子的坐标 nm）；记录不完整或对不上时
    返回 None。编码是 demo1 写的：int16 小端，base64；坐标 = 数值 / 32767 x 盒子边长。相邻的原子用
    最小镜像接起来，所以被周期性边界切开的链也是完整的。
    Decode the record of one arm of the frames file into (times in ps, the coordinates in nm of
    the picked atoms in every frame); None when the record is incomplete or inconsistent. The
    encoding is demo1's: int16 little-endian in base64, coordinate = value / 32767 x box length.
    Neighbouring atoms are joined by the minimum image, so a chain cut by the periodic boundary
    is whole."""
    times = [_num(value) for value in _list(_dig(record, "time_ps"))]
    boxes = [[_num(value) for value in _list(row)] for row in _list(_dig(record, "box_nm"))]
    packed = _dig(record, "xyz")
    if not times or None in times or not isinstance(packed, str) or len(boxes) != len(times):
        return None
    if any(len(row) != 3 or any(value is None or value <= 0.0 for value in row) for row in boxes):
        return None
    values = array.array("h")
    try:
        raw = base64.b64decode(packed, validate=True)
        if values.itemsize != 2 or len(raw) != len(times) * n_atoms * 6:
            return None
        values.frombytes(raw)
    except ValueError:
        return None
    if sys.byteorder != "little":
        values.byteswap()
    frames = []
    for index, box in enumerate(boxes):
        chain: list[list[float]] = []
        previous: list[float] = []
        for atom in picked:
            start = (index * n_atoms + atom) * 3
            point = [values[start + k] / 32767.0 * box[k] for k in range(3)]
            if chain:
                step = [point[k] - previous[k] for k in range(3)]
                step = [step[k] - box[k] * round(step[k] / box[k]) for k in range(3)]
                chain.append([chain[-1][k] + step[k] for k in range(3)])
            else:
                chain.append(point)
            previous = point
        frames.append(chain)
    return [float(value) for value in times], frames


def _rmsd_rmsf(frames: list[list[list[float]]]) -> tuple[list[float], list[float]]:
    """一组原子的轨迹的两个量，单位 Å：每一帧叠到第一帧之后的 RMSD，和每个原子绕平均结构的 RMSF
    （定义和 plot_on_off._rmsd_rmsf 相同：先叠到第一帧求平均，再叠到平均结构上重新求平均）。
    Two quantities of a trajectory of some atoms, both in Å: the RMSD of every frame after
    superposition on the first frame, and the RMSF of every atom about the mean structure (the
    definition of plot_on_off._rmsd_rmsf: superpose on the first frame and average, superpose
    on that mean and average again)."""
    n_frames, n_atoms = len(frames), len(frames[0])

    def distance2(p: Sequence[float], q: Sequence[float]) -> float:
        return sum((p[k] - q[k]) ** 2 for k in range(3))

    def mean_of(stack: list[list[list[float]]]) -> list[list[float]]:
        return [
            [sum(frame[i][k] for frame in stack) / n_frames for k in range(3)]
            for i in range(n_atoms)
        ]

    first = frames[0]
    onto_first = [superpose(frame, first) for frame in frames]
    rmsd = [
        math.sqrt(sum(distance2(p, q) for p, q in zip(frame, first, strict=True)) / n_atoms)
        for frame in onto_first
    ]
    onto_mean = [superpose(frame, mean_of(onto_first)) for frame in frames]
    mean = mean_of(onto_mean)
    rmsf = [
        math.sqrt(sum(distance2(frame[i], mean[i]) for frame in onto_mean) / n_frames)
        for i in range(n_atoms)
    ]
    return [10.0 * value for value in rmsd], [10.0 * value for value in rmsf]


def ca_structure(frames: Any) -> Json:
    """从 demo1_frames.json 的内容算每条路径 C-alpha 的结构数字（Å）：最后一帧的 RMSD、各帧里最大
    的 RMSD、最大的 RMSF 和它所在的残基。不抛异常；算不出来的原因在 reason 里（算得出来时是 ""）。
    The structural numbers (Å) of the C-alpha atoms of each arm, from the content of
    demo1_frames.json: the RMSD of the last frame, the largest RMSD over the frames, the largest
    RMSF and its residue. Never raises; reason says why nothing could be computed ("" when
    something could). O(frames x atoms)."""
    out: Json = {"arms": {}, "n_ca": 0, "reason": ""}
    names = _list(_dig(frames, "atoms", "name"))
    n_atoms = len(_list(_dig(frames, "atoms", "element"))) or len(names)
    picked = [index for index, name in enumerate(names) if name == "CA"]
    if len(picked) < 4:
        out["reason"] = W(
            "%s 里的 C-alpha 原子不到四个" % FRAMES_FILE,
            "%s holds fewer than four C-alpha atoms" % FRAMES_FILE,
        )
        return out
    resid, chain = _list(_dig(frames, "atoms", "resid")), _list(_dig(frames, "atoms", "chain"))
    out["n_ca"] = len(picked)
    for arm in ARMS:
        decoded = _decode_ca(_dig(frames, "arms", arm), n_atoms, picked)
        if decoded is None or len(decoded[0]) < 2:
            continue
        rmsd, rmsf = _rmsd_rmsf(decoded[1])
        if not all(math.isfinite(value) for value in rmsd + rmsf):
            continue
        worst = max(range(len(rmsf)), key=rmsf.__getitem__)
        atom = picked[worst]
        out["arms"][arm] = {
            "n_frames": len(rmsd),
            "time_end_ps": decoded[0][-1],
            "rmsd_end": rmsd[-1],
            "rmsd_max": max(rmsd),
            "rmsf_max": rmsf[worst],
            "rmsf_max_at": (
                str(chain[atom]) if atom < len(chain) else "",
                resid[atom] if atom < len(resid) else None,
            ),
        }
    if not out["arms"]:
        out["reason"] = W(
            "%s 里没有一条路径有至少两帧解得出来的坐标" % FRAMES_FILE,
            "%s holds no arm with at least two decodable frames" % FRAMES_FILE,
        )
    return out


# demo1 报告的三个量：（results 里的键, comparison 里的短名, comparison 里差的单位后缀, 中文名,
# 英文名）。
# The three quantities demo1 reports: (key in results, short name in comparison, unit suffix of
# the difference in comparison, Chinese label, English label).
DEMO1_QUANTITIES: tuple[tuple[str, str, str, str, str], ...] = (
    ("temperature_k", "temperature", "k", "温度 (K)", "temperature (K)"),
    ("density_g_ml", "density", "g_ml", "密度 (g/mL)", "density (g/mL)"),
    ("potential_kj_mol", "potential", "kj_mol", "势能 (kJ/mol)", "potential energy (kJ/mol)"),
)


def demo1_sigmas(data: Json) -> dict[str, Found]:
    """demo1 三个量的 ON 减 OFF 是合并块标准误的多少倍：文件里有就用文件的，没有就从均值和块标准误
    算（算出来不是有限的数时是 n/a）。
    ON minus OFF of the three quantities of demo1 in combined block standard errors: the file's
    own value when it has one, otherwise computed from the means and block standard errors (n/a
    when the result is not finite)."""
    out: dict[str, Found] = {}
    for key, short, _unit, _zh, _en in DEMO1_QUANTITIES:
        found = _look(data, "comparison", short + "_diff_sigma")
        if found[0] is None:
            parts = [
                _look(data, "results", arm, key, item)
                for arm in ARMS
                for item in ("mean", "sem_block")
            ]
            if all(part[0] is not None for part in parts):
                sigma = math.hypot(parts[1][0], parts[3][0])
                if sigma > 0.0:
                    found = _computed((parts[2][0] - parts[0][0]) / sigma)
        out[short] = found
    return out


def doubts_demo1(data: Json) -> list[Text]:
    """demo1 的 comparison 块里存下来的差、σ 和 p50 之比，和 results 块里的均值、块标准误、p50
    对不上的地方（见 Doubts）。
    Where the differences, the σ and the p50 ratio stored in the comparison block of demo1 do
    not agree with the means, block standard errors and p50 of its results block (see
    Doubts)."""
    doubts = Doubts()
    for key, short, unit, _zh, _en in DEMO1_QUANTITIES:
        means = [_look(data, "results", arm, key, "mean") for arm in ARMS]
        errors = [_look(data, "results", arm, key, "sem_block") for arm in ARMS]
        doubts.check(
            "`comparison.%s_diff_%s`" % (short, unit),
            _look(data, "comparison", "%s_diff_%s" % (short, unit)),
            means,
            lambda off, on: on - off,
            lambda value: "%+.6g" % value,
        )
        doubts.check(
            "`comparison.%s_diff_sigma`" % short,
            _look(data, "comparison", short + "_diff_sigma"),
            means + errors,
            lambda off, on, sem_off, sem_on: (on - off) / math.hypot(sem_off, sem_on),
            fmt_sigma,
        )
    doubts.check(
        "`comparison.speed_ratio`",
        _look(data, "comparison", "speed_ratio"),
        [_look(data, "results", arm, "ns_per_day_p50") for arm in ARMS],
        lambda off, on: on / off,
        fmt_ratio,
    )
    return doubts.items


def headline_demo1(loaded: Loaded) -> Text:
    """结论里 demo1 的那一句：三个量的 ON 减 OFF 各是几个 sigma。
    The demo1 sentence of the headline: ON minus OFF of the three quantities in sigma."""
    if "demo1" not in loaded.data:
        return (
            "demo1：%s。" % na(loaded.problems["demo1"]),
            "demo1: %s." % na(loaded.problems["demo1"]),
        )
    data = loaded.data["demo1"]
    sigmas = demo1_sigmas(data)
    values = [show(sigmas[key], fmt_sigma) for key in ("temperature", "density", "potential")]
    known = [abs(found[0]) for found in sigmas.values() if found[0] is not None]
    what = (
        _s(data.get("system")) or na("missing"),
        show(_look(data, "n_atoms"), fmt_count),
        show(_look(data, "settings", "ps"), fmt_plain),
        *values,
    )
    zh = (
        "demo1，同样的物理：%s；%s 个原子；每条路径 %s ps。轨迹后半段的均值，ON 减 OFF 在温度上是 %s，"
        "密度上是 %s，势能上是 %s（σ = 两条路径块标准误的合并）" % what
    )
    en = (
        "demo1, same physics: %s; %s atoms; %s ps per arm. Of the means over the second half of "
        "the trajectory, ON - OFF is %s in temperature, %s in density and %s in potential energy "
        "(σ = the combined block standard error of the two arms)" % what
    )
    if known:
        largest = _fixed(max(known), 2) + " σ"
        zh, en = (
            zh + "；绝对值最大的是 %s" % largest,
            en + "; the largest magnitude is %s" % largest,
        )
    zh, en = zh + "。", en + "."
    for extra in caveats(data, RESULT_FILES["demo1"]):
        zh, en = zh + extra[0], en + " " + extra[1]
    note = doubt_note(doubts_demo1(data), "demo1")
    return zh + note[0], en + note[1]


def section_demo1(page: Page, loaded: Loaded) -> None:
    """demo1 一节：每条路径的后半段均值和块标准误、两条路径之差、吞吐、文件自己对不上的地方，以及有
    帧文件时的结构数字。
    The demo1 section: per arm the second-half means with block standard errors, the difference
    of the arms, the throughput, where the file does not agree with itself, and the structural
    numbers when the frames file is there."""
    page.section("demo1：同样的物理", "demo1: same physics")
    if "demo1" not in loaded.data:
        page.say(na(loaded.problems["demo1"]) + "。", na(loaded.problems["demo1"]) + ".")
        return
    data = loaded.data["demo1"]
    results = _dict(data.get("results"))
    for zh, en in caveats(data, RESULT_FILES["demo1"]):
        page.say(zh, en)
    blocks = [_look(results, arm, "temperature_k", "n_blocks") for arm in ARMS]
    facts = (
        _s(data.get("system")) or na("missing"),
        show(_look(data, "n_atoms"), fmt_count),
        _s(data.get("ensemble")).upper() or na("missing"),
        show(_look(data, "settings", "ps"), fmt_plain),
        show(_look(data, "settings", "timestep_fs"), fmt_plain),
        show(_look(data, "settings", "report_ps"), fmt_plain),
        show(blocks[0] if blocks[0][0] is not None else blocks[1], fmt_count),
    )
    page.say(
        "体系：%s，%s 个原子，%s。每条路径一条 %s ps 的轨迹（时间步长 %s fs，每 %s ps 记录一次）。下表是"
        "轨迹后半段的均值；± 后面是 %s 个块均值给出的标准误；σ 是两条路径块标准误的合并（平方和开方）。"
        % facts,
        "System: %s, %s atoms, %s. One trajectory of %s ps per arm (a %s fs time step, one record "
        "every %s ps). The table gives the means over the second half of the trajectory; ± is the "
        "standard error from %s block means; σ is the combined block standard error of the two "
        "arms (in quadrature)." % facts,
    )
    sigmas = demo1_sigmas(data)
    table = []
    for key, short, unit, zh, en in DEMO1_QUANTITIES:
        means = [_look(results, arm, key, "mean") for arm in ARMS]
        errors = [_look(results, arm, key, "sem_block") for arm in ARMS]
        # 小数位数由较小的那个标准误定：写到它的第二位有效数字。
        # The decimals follow the smaller standard error: down to its second significant digit.
        positive = [found[0] for found in errors if found[0] is not None and found[0] > 0.0]
        decimals = min(8, max(0, 1 - math.floor(math.log10(min(positive))))) if positive else 2
        diff = _look(data, "comparison", "%s_diff_%s" % (short, unit))
        if diff[0] is None and means[0][0] is not None and means[1][0] is not None:
            diff = _computed(means[1][0] - means[0][0])
        table.append(
            [W(zh, en)]
            + [pm(means[i], errors[i], fixed(decimals), fixed(decimals)) for i in range(2)]
            + [show(diff, fixed(decimals, signed=True)), show(sigmas[short], fmt_sigma)]
        )
    page.table([W("量", "quantity"), "OFF", "ON", "ON - OFF", W("是几个 σ", "in σ")], table)

    def arm_cells(fmt: Callable[[Json], str]) -> list[str]:
        return [
            fmt(_dict(results.get(arm))) if isinstance(results.get(arm), dict) else na(ARM_MISSING)
            for arm in ARMS
        ]

    def speed(arm: Json) -> str:
        bounds = span(_look(arm, "ns_per_day_p05"), _look(arm, "ns_per_day_p95"), fmt_throughput)
        return "%s (p05–p95: %s)" % (show(_look(arm, "ns_per_day_p50"), fmt_throughput), bounds)

    def disturbed(arm: Json) -> str:
        return yes_no(arm.get("disturbed")) or W("判断不了", "could not tell")

    def throttled(arm: Json) -> str:
        return yes_no(_dig(arm, "gpu", "throttled")) or na("missing")

    second = [
        [W("吞吐，p50 (ns/day)", "throughput, p50 (ns/day)")] + arm_cells(speed),
        [W("各记录间隔的个数", "report intervals")]
        + arm_cells(lambda arm: show(_look(arm, "n_intervals"), fmt_count)),
        [W("含记录开销的吞吐 (ns/day)", "throughput including reporting (ns/day)")]
        + arm_cells(lambda arm: show(_look(arm, "ns_per_day_including_reporting"), fmt_throughput)),
        [W("测量前后 GPU 上有别的任务", "another job on the GPU before or after")]
        + arm_cells(disturbed),
        [W("GPU 时钟 p50 (MHz)", "GPU clock p50 (MHz)")]
        + arm_cells(lambda arm: show(_look(arm, "gpu", "clock_mhz_p50"), fmt_count)),
        [W("整卡功耗 p50 (W)", "board power p50 (W)")]
        + arm_cells(lambda arm: show(_look(arm, "gpu", "power_w_p50"), fixed(1))),
        [W("负载下被降频", "throttled under load")] + arm_cells(throttled),
    ]
    frames, problem = read_json(os.path.join(loaded.folder, FRAMES_FILE))
    structure = (
        ca_structure(frames) if frames is not None else {"arms": {}, "n_ca": 0, "reason": problem}
    )
    if structure["arms"]:

        def structural(fmt: Callable[[Json], str]) -> list[str]:
            why = na(W("这条路径的帧解不出来", "the frames of this arm cannot be decoded"))
            return [
                fmt(structure["arms"][arm]) if arm in structure["arms"] else why for arm in ARMS
            ]

        def rmsf(arm: Json) -> str:
            # 帧文件里没有残基号（null）时写 "?"。 / "?" when the frames file has no residue number.
            chain, residue = arm["rmsf_max_at"]
            place = ("%s %s" % (chain, "?" if residue is None else residue)).strip()
            return "%s (%s)" % (_fixed(arm["rmsf_max"], 2), place)

        second += [
            [W("最后一帧的 Cα RMSD (Å)", "Cα RMSD of the last frame (Å)")]
            + structural(lambda arm: _fixed(arm["rmsd_end"], 2)),
            [W("各帧里最大的 Cα RMSD (Å)", "largest Cα RMSD over the frames (Å)")]
            + structural(lambda arm: _fixed(arm["rmsd_max"], 2)),
            [W("最大的 Cα RMSF (Å)", "largest Cα RMSF (Å)")] + structural(rmsf),
        ]
    page.table([W("量", "quantity"), "OFF", "ON"], second)
    ratio = show(_look(data, "comparison", "speed_ratio"), fmt_ratio)
    note = _s(_dig(data, "comparison", "speed_ratio_note"))
    page.say(
        "两条路径 p50 之比 ON ÷ OFF：%s%s。" % (ratio, "（文件的原话：%s）" % note if note else ""),
        "ON ÷ OFF of the p50 of the two arms: %s%s."
        % (ratio, " (in the file's words: %s)" % note if note else ""),
    )
    page.doubts(doubts_demo1(data))
    if structure["arms"]:
        some = next(iter(structure["arms"].values()))
        facts2 = (structure["n_ca"], some["n_frames"], fmt_plain(some["time_end_ps"]))
        page.say(
            "结构数字由 `%s` 算出：%d 个 C-alpha，每条路径 %d 帧，到 %s ps 为止。RMSD 是每一帧最优叠合到"
            "该路径存下来的第一帧之后的值；RMSF 是每个 C-alpha 绕平均结构的涨落，表里是最大的那个和它的"
            "链、残基号。算法和 `plot_on_off.py` 的图相同。" % ((FRAMES_FILE,) + facts2),
            "The structural numbers are computed from `%s`: %d C-alpha atoms, %d frames per arm, up "
            "to %s ps. The RMSD is taken after optimal superposition on the first stored frame of "
            "the arm; the RMSF is the fluctuation of each C-alpha about the mean structure, and "
            "the table gives the largest one with its chain and residue number. The method is "
            "that of the figure of `plot_on_off.py`." % ((FRAMES_FILE,) + facts2),
        )
    else:
        page.say(
            "这里没有结构数字（C-alpha 的 RMSD 和 RMSF）：%s。" % structure["reason"],
            "No structural numbers (C-alpha RMSD and RMSF) are given here: %s."
            % structure["reason"],
        )


# ==============================================================================================
# 8. demo3：相对结合自由能 / demo3: relative binding free energy
# ==============================================================================================
def leg_status(data: Json, name: str) -> list[Text]:
    """一支没有正常跑完、或者文件记下了问题时，各一句说明（原话照引）。
    One sentence each when a leg did not finish normally or the file records a problem (the
    file's words are quoted)."""
    out = caveats(data, name)
    stage = _s(data.get("stage"))
    if stage and stage != "complete":
        out.append(
            (
                "**这一支没有跑完**：文件里的阶段是“%s”。" % stage,
                '**This leg is not complete**: the stage in the file is "%s".' % stage,
            )
        )
    elif not stage:
        out.append(
            (
                "文件没有写明这一支跑到了哪个阶段（`stage`）。",
                "The file does not name the stage this leg reached (`stage`).",
            )
        )
    failed = data.get("on_failed")
    if failed:
        item = (quoted(_dig(failed, "stage")), quoted(_dig(failed, "error")))
        out.append(
            (
                "ON 失败了：阶段“%s”，原话：%s。" % item,
                'The ON arm failed at "%s"; in the file\'s words: %s.' % item,
            )
        )
    for key, zh, en in (
        (
            "on_refused",
            "ON 被拒绝了，原话：%s。",
            "The ON arm was refused; in the file's words: %s.",
        ),
        (
            "comparison_error",
            "对比没有算出来，原话：%s。",
            "The comparison could not be computed; in the file's words: %s.",
        ),
        (
            "resume_refused",
            "续跑被拒绝，原话：%s。",
            "Resuming was refused; in the file's words: %s.",
        ),
        ("resumed", "这一支是续跑的：%s。", "This leg was resumed: %s."),
    ):
        if data.get(key):
            out.append((zh % quoted(data[key]), en % quoted(data[key])))
    void = _dig(data, "comparison", "void_reason")
    if void:
        out.append(
            (
                "速度的对比作废，原话：%s。" % quoted(void),
                "The speed comparison is void; in the file's words: %s." % quoted(void),
            )
        )
    if data.get("quiet_wait_budget_exhausted") is True:
        out.append(
            (
                "等待 GPU 安静下来的预算在这一支里用完了。",
                "The budget for waiting for a quiet GPU ran out during this leg.",
            )
        )
    for problem in _list(data.get("recorded_problems")):
        out.append(
            (
                "文件记下的问题（原话）：%s。" % quoted(problem),
                "A problem the file records (quoted): %s." % quoted(problem),
            )
        )
    return out


def break_even(solution: Json, mode: str) -> str:
    """一种 Context 用法下的盈亏平衡点，用文字说：从多长的窗口起 ON 领先、始终领先、或者永不领先。
    The break-even of one way of using Contexts, in words: from which window length on ON is
    ahead, always ahead, or never ahead."""
    reason = _s(_dig(solution, "break_even_reason", mode))
    if reason == "on_always_ahead":
        return W("任何窗口长度下 ON 都领先", "ON is ahead at every window length")
    if reason == "on_never_ahead":
        return W("ON 在任何窗口长度下都不领先", "ON is never ahead")
    found = _look(solution, "break_even_ps_per_window", mode)
    if found[0] is None:
        return na(found[1])
    length = fmt_throughput(found[0]) + " ps"
    return W("每窗口 %s 起 ON 领先" % length, "ON is ahead from %s per window" % length)


def hamiltonian_rows(data: Json) -> list[list[str]]:
    """哈密顿量检查的表：每种分裂一行，三个量各取所有 lambda 里最大的值，括号里是限值，最后是判定。
    The table of the Hamiltonian check: one row per splitting, for each of the three quantities
    the largest value over the lambdas with its limit in brackets, and the verdict."""
    checks = [_dict(row) for row in _list(data.get("hamiltonian_check"))]
    limits = _dict(data.get("hamiltonian_check_limits"))
    used = _s(data.get("hamiltonian_check_method")) or _s(data.get("on_method"))
    methods = [key for key in limits if isinstance(limits[key], dict)]
    for row in checks:
        methods += [
            key for key, value in row.items() if isinstance(value, dict) and key not in methods
        ]
    methods.sort(key=lambda method: method != used)
    table = []
    for method in methods:
        cells, states = [], []
        for quantity in ("rel_energy_diff", "rel_force_rmse", "rel_force_diff_alchemical"):
            values = [
                value
                for value in (_num(_dig(row, method, quantity)) for row in checks)
                if value is not None
            ]
            limit = _look(limits, method, quantity)
            largest: Found = (max(values), "") if values else (None, "missing")
            cells.append("%s (%s)" % (show(largest, fmt_exp), show(limit, fmt_exp)))
            states.append(
                None if largest[0] is None or limit[0] is None else largest[0] <= limit[0]
            )
        if False in states:
            state = W("超出限值", "OUTSIDE")
        elif None in states:
            state = na(W("缺少数值或限值", "a value or a limit is missing"))
        else:
            state = W("在限值内", "within")
        label = method
        if method == used:
            label = W(method + "（本次运行用的分裂）", method + " (the splitting of this run)")
        table.append([label] + cells + [state])
    return table


# 一次性开销的三项，按它们在表里的顺序（合计是 total_s）。
# The three parts of the one-off cost in the order of the table (their total is total_s).
ONE_OFF_PARTS = ("context_s", "first_use_s", "first_sweep_s")


def doubts_leg(data: Json) -> list[Text]:
    """demo3 一支的文件里存下来的 dG 之差、合并的 σ、实测时间之比和一次性开销的合计，和同一个文件
    里的 dG、σ、两条路径的时间、开销的各项对不上的地方（见 Doubts）。
    Where the dG difference, the combined σ, the ratio of the measured times and the total of
    the one-off cost stored in the file of one leg of demo3 do not agree with the dG, the σ, the
    times of the two arms and the parts of the cost in the same file (see Doubts)."""
    doubts = Doubts()
    engines, comparison = _dict(data.get("engines")), _dict(data.get("comparison"))
    doubts.check(
        "`comparison.dg_difference_kcal_mol`",
        _look(comparison, "dg_difference_kcal_mol"),
        [_look(engines, arm, "dg_kcal_mol") for arm in ARMS],
        lambda off, on: on - off,
        fmt_energy,
    )
    doubts.check(
        "`comparison.dg_combined_sigma_kcal_mol`",
        _look(comparison, "dg_combined_sigma_kcal_mol"),
        [_look(engines, arm, "ddg_kcal_mol") for arm in ARMS],
        math.hypot,
        fixed(3),
    )
    measured = _dict(_dig(comparison, "time_to_solution", "measured"))
    doubts.check(
        "`comparison.time_to_solution.measured.speedup`",
        _look(measured, "speedup"),
        [_look(measured, "off_s"), _look(measured, "on_s")],
        lambda off, on: off / on,
        fmt_ratio,
    )
    for arm in ARMS:
        doubts.check(
            "`engines.%s.one_off_s.total_s`" % arm,
            _look(engines, arm, "one_off_s", "total_s"),
            [_look(engines, arm, "one_off_s", item) for item in ONE_OFF_PARTS],
            lambda context, first_use, first_sweep: context + first_use + first_sweep,
            fmt_cost,
        )
    return doubts.items


def leg_block(page: Page, data: Json, name: str, said: set[tuple[str, str]]) -> None:
    """demo3 一支的全部内容：体系、状态、主表、到拿到结果的时间、盈亏平衡点、哈密顿量检查。said 记着
    前一支已经引过的原话，同样的话不引第二遍。
    Everything about one leg of demo3: the system, its status, the main table, the time to
    solution, the break-evens and the Hamiltonian check. said remembers what was already quoted
    for the other leg, so that the same words are not quoted twice."""
    engines = _dict(data.get("engines"))
    comparison = _dict(data.get("comparison"))
    solution = _dict(comparison.get("time_to_solution"))
    length = _look(data, "production_ps_actual")
    if length[0] is None:
        length = _look(data, "production_ps")
    facts = (
        _s(data.get("edge")) or na("missing"),
        show(_look(data, "n_atoms"), fmt_count),
        show(_look(data, "n_windows"), fmt_count),
        show(length, fmt_plain),
        show(_look(data, "sample_ps"), fmt_plain),
        show(_look(data, "equilibration_ps"), fmt_plain),
        show(_look(data, "temperature_k"), fmt_plain),
        show(_look(data, "timestep_fs"), fmt_plain),
        _s(data.get("contexts")) or na("missing"),
        _s(data.get("system_source")) or na("missing"),
    )
    page.say(
        "体系：%s，%s 个原子。%s 个窗口，每个 %s ps（每 %s ps 采一次样，之前平衡 %s ps），%s K，时间步长 "
        "%s fs，Context 的用法：%s。体系的来源（文件的原话）：%s。" % facts,
        "System: %s, %s atoms. %s windows of %s ps each (one sample every %s ps, after %s ps of "
        "equilibration), %s K, a %s fs time step, Contexts: %s. Source of the system (in the "
        "file's words): %s." % facts,
    )
    page.bullets(leg_status(data, name))

    def arm(key: str, *keys: Any) -> Found:
        return (
            _look(engines[key], *keys)
            if isinstance(engines.get(key), dict)
            else (None, ARM_MISSING)
        )

    def both(fmt: Callable[[str], str]) -> list[str]:
        return [fmt(key) for key in ARMS]

    dg = {key: arm(key, "dg_kcal_mol") for key in ARMS}
    sigma = {key: arm(key, "ddg_kcal_mol") for key in ARMS}
    diff, combined = (
        _look(comparison, "dg_difference_kcal_mol"),
        _look(comparison, "dg_combined_sigma_kcal_mol"),
    )
    if diff[0] is None and dg["off"][0] is not None and dg["on"][0] is not None:
        diff = _computed(dg["on"][0] - dg["off"][0])
    if combined[0] is None and sigma["off"][0] is not None and sigma["on"][0] is not None:
        combined = _computed(math.hypot(sigma["off"][0], sigma["on"][0]))
    missing = next((dg[key] for key in ARMS if dg[key][0] is None), diff)
    if missing[0] is None:
        difference = na(missing[1])
    else:
        in_sigma: Found = (
            _computed(diff[0] / combined[0]) if combined[0] else (None, combined[1] or "missing")
        )
        difference = "ON - OFF = %s (%s)" % (
            pm(diff, combined, fmt_energy, fixed(2)),
            show(in_sigma, fmt_sigma),
        )

    def throughput(key: str) -> str:
        bounds = span(arm(key, "ns_per_day_min"), arm(key, "ns_per_day_max"), fmt_throughput)
        median = arm(key, "ns_per_day_median")
        return (
            na(median[1]) if median[0] is None else "%s (%s)" % (fmt_throughput(median[0]), bounds)
        )

    def one_off(key: str) -> str:
        if not isinstance(engines.get(key), dict):
            return na(ARM_MISSING)
        parts = [show(arm(key, "one_off_s", item), fmt_cost) for item in ONE_OFF_PARTS]
        total = show(arm(key, "one_off_s", "total_s"), fmt_cost)
        text = "%s = %s" % (" + ".join(parts), total)
        # 各项和合计各自舍入；写出来加不起来时说明，免得看上去像算错了。
        # Parts and total are rounded separately; say so when they do not add up as printed, so
        # that it does not look like a mistake.
        if "n/a" not in text and not adds_up(parts, total):
            text += W("（各项分别舍入）", " (parts rounded separately)")
        return text

    per_window = span(
        _look(comparison, "dynamics_speedup_per_window_min"),
        _look(comparison, "dynamics_speedup_per_window_max"),
        fmt_ratio,
    )
    ratios = (
        show(_look(comparison, "dynamics_speedup"), fmt_ratio),
        per_window,
        show(_look(comparison, "dynamics_speedup_per_window_median"), fmt_ratio),
    )
    dynamics = W(
        "动力学总时间之比 %s；各窗口 %s（中位数 %s）" % ratios,
        "summed dynamics time %s; per window %s (median %s)" % ratios,
    )
    used, total = _look(comparison, "n_windows_used"), _look(data, "n_windows")
    if used[0] is None or total[0] is None:
        windows = na(used[1] or total[1])
    else:
        excluded = []
        for item in _list(comparison.get("windows_excluded")):
            index = show(_look(item, "index"), fmt_count)
            reason = quoted(_dig(item, "reason")) if _dig(item, "reason") else na("missing")
            excluded.append(
                W("窗口 %s（%s）" % (index, reason), "window %s (%s)" % (index, reason))
            )
        counts = (total[0], used[0])
        if excluded:
            windows = W(
                "%d 个里用了 %d 个；剔除：%s" % (counts + ("，".join(excluded),)),
                "%d of %d; excluded: %s" % (counts[::-1] + (", ".join(excluded),)),
            )
        else:
            windows = W(
                "%d 个里用了 %d 个，没有剔除的" % counts, "%d of %d, none excluded" % counts[::-1]
            )
    rows = [
        ["ΔG (kcal/mol)"]
        + both(lambda key: pm(dg[key], sigma[key], fmt_energy, fixed(2)))
        + [difference],
        [W("最小的相邻窗口重叠", "smallest neighbour overlap")]
        + both(lambda key: show(arm(key, "min_neighbour_overlap"), fixed(3)))
        + ["-"],
        [
            W(
                "动力学吞吐，各窗口的中位数 (ns/day)",
                "dynamics throughput, median over windows (ns/day)",
            )
        ]
        + both(throughput)
        + [dynamics],
        [
            W(
                "一次性开销 (s)：Context + 第一次使用 + 第一次扫描 = 合计",
                "one-off cost (s): Context + first use + first sweep = total",
            )
        ]
        + both(one_off)
        + ["-"],
        [W("到拿到结果的时间，实测", "time to solution, measured")]
        + both(lambda key: show(_look(solution, "measured", key + "_s"), fmt_seconds))
        + ["OFF ÷ ON = %s" % show(_look(solution, "measured", "speedup"), fmt_ratio)],
        [W("GPU 时钟 p50，各窗口的中位数 (MHz)", "GPU clock p50, median over windows (MHz)")]
        + both(lambda key: show(arm(key, "clock_mhz_p50_median"), fmt_count))
        + ["ON ÷ OFF = %s" % show(_look(comparison, "clock_ratio_on_over_off"), fixed(2))],
        [W("被 GPU 上别的任务干扰的窗口数", "windows disturbed by another job on the GPU")]
        + both(lambda key: show(arm(key, "disturbed_windows"), fmt_count))
        + ["-"],
        [W("对比用到的窗口", "windows used by the comparison"), "-", "-", windows],
    ]
    page.table([W("量", "quantity"), "OFF", "ON", W("ON 对 OFF", "ON against OFF")], rows)
    page.doubts(doubts_leg(data))
    for key, zh, en in (("includes", "包括", "includes"), ("excludes", "不包括", "excludes")):
        words = quoted(solution.get(key))
        # 两支的原话一样时只引一次。 / Quoted once when both legs word it alike.
        if _s(solution.get(key)) and (key, words) not in said:
            said.add((key, words))
            page.say(
                "“到拿到结果的时间”%s（文件的原话）：%s。" % (zh, words),
                "The time to solution %s (in the file's words): %s." % (en, words),
            )
    window = show(length, fmt_plain)
    page.say(
        "盈亏平衡点（外推值：由这一次运行做的线性外推，不是测量值）：每条路径共用一个 Context 时，"
        "%s；每个窗口一个 Context 时，%s。本次运行每个窗口 %s ps。"
        % (break_even(solution, "shared"), break_even(solution, "per_window"), window),
        "Break-even window length (extrapolated: a linear extrapolation from this one run, not "
        "a measurement): with one shared Context per arm, %s; with one Context per window, %s. "
        "The windows of this run are %s ps long."
        % (break_even(solution, "shared"), break_even(solution, "per_window"), window),
    )
    check = hamiltonian_rows(data)
    ok = data.get("hamiltonian_check_ok")
    own = "hamiltonian_check_ok = %s" % (json.dumps(ok) if isinstance(ok, bool) else na("missing"))
    if check:
        place = show(_look(data, "hamiltonian_check_coordinates", "window"), fmt_count)
        count = len(_list(data.get("hamiltonian_check")))
        page.say(
            "哈密顿量检查：在同一组坐标（窗口 %s 的坐标）上，对 %d 个 lambda 逐个比较 ON 和 OFF 的能量和力。"
            "下表是各个 lambda 里最大的差，括号里是限值。文件自己的判定：`%s`。"
            % (place, count, own),
            "Hamiltonian check: at identical coordinates (those of window %s) the energy and the "
            "forces of ON and OFF are compared at each of the %d lambda values. The table gives the "
            "largest difference over the lambdas with its limit in brackets. The file's own "
            "verdict: `%s`." % (place, count, own),
        )
        page.table(
            [
                W("库仑分裂", "Coulomb splitting"),
                W("能量相对差", "rel. energy difference"),
                W("力的相对 RMSE", "rel. force RMSE"),
                W("炼金原子上力的相对差", "rel. force difference on the alchemical atoms"),
                W("判定", "verdict"),
            ],
            check,
        )
    else:
        page.say(
            "文件里没有哈密顿量检查的记录（`%s`）。" % own,
            "The file holds no record of the Hamiltonian check (`%s`)." % own,
        )


def binding_numbers(binding: Json) -> Json:
    """结合自由能小结里的数：每条路径的 ddG 和误差、ON 减 OFF、离实验值的距离、时间。文件里有就用
    文件的，没有而又能从文件里别的数算出来的就算。
    The numbers of the binding summary: ddG with error per arm, ON minus OFF, the distance from
    experiment and the times. The file's own value where it has one; computed where the file
    lacks it but holds what is needed."""
    comparison = _dict(binding.get("comparison"))
    out: Json = {"experiment": _look(binding, "experiment", "ddg_bind_kcal_mol")}
    for arm in ARMS:
        ddg = _look(binding, "engines", arm, "ddg_bind_kcal_mol")
        sigma = _look(binding, "engines", arm, "ddg_bind_sigma")
        away = _look(comparison, arm + "_minus_experiment_kcal_mol")
        if away[0] is None and ddg[0] is not None and out["experiment"][0] is not None:
            away = _computed(ddg[0] - out["experiment"][0])
        in_sigma = _look(comparison, arm + "_minus_experiment_sigma")
        if in_sigma[0] is None and away[0] is not None and sigma[0]:
            in_sigma = _computed(away[0] / sigma[0])
        out[arm] = {
            "ddg": ddg,
            "sigma": sigma,
            "away": away,
            "away_sigma": in_sigma,
            "wall": _look(comparison, "wall_s_" + arm),
        }
    diff = _look(comparison, "on_minus_off_kcal_mol")
    if diff[0] is None and out["on"]["ddg"][0] is not None and out["off"]["ddg"][0] is not None:
        diff = _computed(out["on"]["ddg"][0] - out["off"]["ddg"][0])
    combined = _look(comparison, "on_minus_off_combined_sigma_kcal_mol")
    if (
        combined[0] is None
        and out["on"]["sigma"][0] is not None
        and out["off"]["sigma"][0] is not None
    ):
        combined = _computed(math.hypot(out["on"]["sigma"][0], out["off"]["sigma"][0]))
    in_sigma = _look(comparison, "on_minus_off_sigma")
    if in_sigma[0] is None and diff[0] is not None and combined[0]:
        in_sigma = _computed(diff[0] / combined[0])
    out.update(
        diff=diff,
        combined=combined,
        diff_sigma=in_sigma,
        speedup=_look(comparison, "time_to_solution_speedup"),
    )
    return out


def doubts_binding(loaded: Loaded) -> list[Text]:
    """demo3_fep_binding.json 里存下来的派生值（每条路径的 ddG 和 σ、ON 减 OFF、离实验值的距离、
    时间之比）和同一个文件里的数对不上的地方；两支的结果文件也在时，再核对它抄下来的每一支的 dG、σ
    和时间是不是那两个文件里的数（见 Doubts）。
    Where the derived values demo3_fep_binding.json stores (ddG and σ per arm, ON minus OFF, the
    distance from experiment, the ratio of the times) do not agree with the numbers of the same
    file; with the result files of the two legs present, also whether the dG, σ and times it
    copied from each leg are the numbers of those files (see Doubts)."""
    binding = loaded.data["binding"]
    comparison = _dict(binding.get("comparison"))
    experiment = _look(binding, "experiment", "ddg_bind_kcal_mol")
    doubts = Doubts()
    ddg: dict[str, Found] = {}
    sigma: dict[str, Found] = {}
    legs = [which for which in ("complex", "solvent") if which in loaded.data]
    for arm in ARMS:
        engine = _dict(_dig(binding, "engines", arm))
        dg = [_look(engine, "dg_%s_kcal_mol" % which) for which in ("complex", "solvent")]
        err = [_look(engine, "dg_%s_sigma" % which) for which in ("complex", "solvent")]
        ddg[arm], sigma[arm] = _look(engine, "ddg_bind_kcal_mol"), _look(engine, "ddg_bind_sigma")
        name = "`engines.%s.%%s`" % arm
        doubts.check(
            name % "ddg_bind_kcal_mol", ddg[arm], dg, lambda cplx, solv: cplx - solv, fmt_energy
        )
        doubts.check(name % "ddg_bind_sigma", sigma[arm], err, math.hypot, fixed(3))
        doubts.check(
            "`comparison.%s_minus_experiment_kcal_mol`" % arm,
            _look(comparison, arm + "_minus_experiment_kcal_mol"),
            [ddg[arm], experiment],
            lambda value, measured: value - measured,
            fmt_energy,
        )
        doubts.check(
            "`comparison.%s_minus_experiment_sigma`" % arm,
            _look(comparison, arm + "_minus_experiment_sigma"),
            [ddg[arm], experiment, sigma[arm]],
            lambda value, measured, error: (value - measured) / error,
            fixed(2),
        )
        for which in legs:
            source = "`%s`" % RESULT_FILES[which]
            leg = _dict(_dig(loaded.data[which], "engines", arm))
            doubts.against(
                name % ("dg_%s_kcal_mol" % which),
                _look(engine, "dg_%s_kcal_mol" % which),
                _look(leg, "dg_kcal_mol"),
                source,
                fmt_energy,
            )
            doubts.against(
                name % ("dg_%s_sigma" % which),
                _look(engine, "dg_%s_sigma" % which),
                _look(leg, "ddg_kcal_mol"),
                source,
                fixed(3),
            )
    both = [ddg["off"], ddg["on"]]
    errors = [sigma["off"], sigma["on"]]
    doubts.check(
        "`comparison.on_minus_off_kcal_mol`",
        _look(comparison, "on_minus_off_kcal_mol"),
        both,
        lambda off, on: on - off,
        fmt_energy,
    )
    doubts.check(
        "`comparison.on_minus_off_combined_sigma_kcal_mol`",
        _look(comparison, "on_minus_off_combined_sigma_kcal_mol"),
        errors,
        math.hypot,
        fixed(3),
    )
    doubts.check(
        "`comparison.on_minus_off_sigma`",
        _look(comparison, "on_minus_off_sigma"),
        both + errors,
        lambda off, on, err_off, err_on: (on - off) / math.hypot(err_off, err_on),
        fmt_sigma,
    )
    walls = [_look(comparison, "wall_s_" + arm) for arm in ARMS]
    doubts.check(
        "`comparison.time_to_solution_speedup`",
        _look(comparison, "time_to_solution_speedup"),
        walls,
        lambda off, on: off / on,
        fmt_ratio,
    )
    if len(legs) == 2:
        source = " + ".join("`%s`" % RESULT_FILES[which] for which in legs)
        for arm, wall in zip(ARMS, walls, strict=True):
            parts = [
                _look(loaded.data[which], "comparison", "time_to_solution", "measured", arm + "_s")
                for which in legs
            ]
            if all(part[0] is not None for part in parts):
                total = _computed(parts[0][0] + parts[1][0])
                doubts.against("`comparison.wall_s_%s`" % arm, wall, total, source, fmt_seconds)
    return doubts.items


def headline_demo3(loaded: Loaded) -> list[Text]:
    """结论里 demo3 的两句：ddG 和它离实验值的距离（只报数，不下结论），以及到拿到结果的时间。
    The two demo3 sentences of the headline: ddG with its distance from experiment (numbers
    only, no verdict), and the time to solution."""
    if "binding" not in loaded.data:
        why = na(loaded.problems["binding"])
        legs = [RESULT_FILES[key] for key in ("complex", "solvent") if key in loaded.data]
        number = SECTION["demo3"]
        more = (
            (
                "；%s 见第 %d 节" % ("、".join(legs), number),
                "; %s: see section %d" % (", ".join(legs), number),
            )
            if legs
            else ("", "")
        )
        return [("demo3：%s%s。" % (why, more[0]), "demo3: %s%s." % (why, more[1]))]
    binding = loaded.data["binding"]
    numbers_ = binding_numbers(binding)
    edge = (
        _s(_dig(binding, "edge", "ligand_a", "name")) or "?",
        _s(_dig(binding, "edge", "ligand_b", "name")) or "?",
        _s(_dig(binding, "edge", "target")) or "?",
    )
    ddg = {
        arm: pm(numbers_[arm]["ddg"], numbers_[arm]["sigma"], fmt_energy, fixed(2)) for arm in ARMS
    }
    values = (
        *edge,
        ddg["off"],
        ddg["on"],
        pm(numbers_["diff"], numbers_["combined"], fmt_energy, fixed(2)),
        show(numbers_["diff_sigma"], fmt_sigma),
        show(numbers_["experiment"], fmt_energy),
        show(numbers_["off"]["away"], fmt_energy),
        show(numbers_["on"]["away"], fmt_energy),
        show(numbers_["off"]["away_sigma"], fixed(1)),
        show(numbers_["on"]["away_sigma"], fixed(1)),
    )
    first = (
        "demo3，相对结合自由能（%s → %s，%s）：ΔΔG_bind 用 OFF 算是 %s kcal/mol，用 ON 算是 %s kcal/mol；"
        "ON - OFF = %s kcal/mol，即 %s（± 是 MBAR 的标准误，两支按平方和合并；σ 是两条路径标准误的"
        "合并）。实验值 %s kcal/mol；计算值减实验值，OFF 是 %s kcal/mol，ON 是 %s kcal/mol，分别是该"
        "路径自身标准误的 %s 倍和 %s 倍。这是一条边、短窗口的计算：是合理性检查，不是收敛的预测。"
        % values,
        "demo3, relative binding free energy (%s → %s on %s): ΔΔG_bind is %s kcal/mol with OFF and "
        "%s kcal/mol with ON; ON - OFF = %s kcal/mol, i.e. %s (± = MBAR standard error, the two "
        "legs in quadrature; σ = the combined standard error of the two arms). Experiment: %s "
        "kcal/mol; computed - experiment is %s kcal/mol for OFF and %s kcal/mol for ON, which is "
        "%s and %s times the arm's own standard error. This is one edge with short windows: a "
        "plausibility check, not a converged prediction." % values,
    )
    for extra in caveats(binding, RESULT_FILES["binding"]):
        first = (first[0] + extra[0], first[1] + " " + extra[1])
    note = doubt_note(doubts_binding(loaded), "demo3")
    first = (first[0] + note[0], first[1] + note[1])
    times = (
        show(numbers_["off"]["wall"], fmt_seconds),
        show(numbers_["on"]["wall"], fmt_seconds),
        show(numbers_["speedup"], fmt_ratio),
    )
    second = (
        "demo3，到拿到结果的时间（两支合计，实测）：OFF %s，ON %s；OFF ÷ ON = %s。" % times,
        "demo3, time to solution (both legs together, measured): OFF %s, ON %s; OFF ÷ ON = %s."
        % times,
    )
    return [first, second]


def binding_block(page: Page, loaded: Loaded) -> None:
    """结合自由能的小结：每一支每条路径的 dG、ddG、ON 减 OFF、实验值、离实验值的距离、总时间。
    The binding summary: dG of each leg per arm, ddG, ON minus OFF, experiment, the distance
    from experiment and the total wall time."""
    if "binding" not in loaded.data:
        why = na(loaded.problems["binding"])
        page.say(
            "%s。这个文件由 demo3 在两支都跑完之后写出；没有它，这里不给 ΔΔG_bind，也不自己拼一个。"
            % why,
            "%s. demo3 writes this file once both legs have finished; without it no ΔΔG_bind is "
            "given here, and none is pieced together." % why,
        )
        return
    binding = loaded.data["binding"]
    numbers_ = binding_numbers(binding)
    for zh, en in caveats(binding, RESULT_FILES["binding"]):
        page.say(zh, en)

    def ligand(key: str) -> tuple[str, str]:
        name = _s(_dig(binding, "edge", key, "name")) or "?"
        return name, show(_look(binding, "edge", key, "exp_dg_kcal_mol"), fmt_energy)

    (name_a, dg_a), (name_b, dg_b) = ligand("ligand_a"), ligand("ligand_b")
    facts = (
        _s(_dig(binding, "edge", "target")) or na("missing"),
        name_a,
        name_b,
        show(numbers_["experiment"], fmt_energy),
        name_a,
        dg_a,
        name_b,
        dg_b,
        quoted(_dig(binding, "experiment", "source"))
        if _dig(binding, "experiment", "source")
        else na("missing"),
    )
    page.say(
        "靶点 %s，%s → %s。实验的 ΔΔG_bind = %s kcal/mol（实验 ΔG：%s %s，%s %s kcal/mol）；出处（文件的"
        "原话）：%s。" % facts,
        "Target %s, %s → %s. Experimental ΔΔG_bind = %s kcal/mol (experimental ΔG: %s %s, %s %s "
        "kcal/mol); source (in the file's words): %s." % facts,
    )

    def leg(arm: str, which: str) -> str:
        mean = _look(binding, "engines", arm, "dg_%s_kcal_mol" % which)
        return pm(mean, _look(binding, "engines", arm, "dg_%s_sigma" % which), fmt_energy, fixed(2))

    rows = [
        [W("ΔG，复合物一支 (kcal/mol)", "ΔG, complex leg (kcal/mol)")]
        + [leg(arm, "complex") for arm in ARMS],
        [W("ΔG，溶剂一支 (kcal/mol)", "ΔG, solvent leg (kcal/mol)")]
        + [leg(arm, "solvent") for arm in ARMS],
        [W("ΔΔG_bind = 复合物 - 溶剂 (kcal/mol)", "ΔΔG_bind = complex - solvent (kcal/mol)")]
        + [pm(numbers_[arm]["ddg"], numbers_[arm]["sigma"], fmt_energy, fixed(2)) for arm in ARMS],
        [W("计算值 - 实验值 (kcal/mol)", "computed - experiment (kcal/mol)")]
        + [show(numbers_[arm]["away"], fmt_energy) for arm in ARMS],
        [W("同上，以该路径自身的标准误为单位", "the same in the arm's own standard errors")]
        + [show(numbers_[arm]["away_sigma"], fixed(1)) for arm in ARMS],
        [W("两支合计的时间", "wall time, both legs")]
        + [show(numbers_[arm]["wall"], fmt_seconds) for arm in ARMS],
    ]
    page.table([W("量", "quantity"), "OFF", "ON"], rows)
    values = (
        pm(numbers_["diff"], numbers_["combined"], fmt_energy, fixed(2)),
        show(numbers_["diff_sigma"], fmt_sigma),
        show(numbers_["speedup"], fmt_ratio),
    )
    page.say(
        "两个引擎的 ΔΔG_bind 之差：ON - OFF = %s kcal/mol，即 %s（σ 是两条路径标准误的合并）。到拿到结果的"
        "时间之比 OFF ÷ ON = %s。± 是 MBAR 的标准误，两支按平方和合并。" % values,
        "Difference of ΔΔG_bind between the engines: ON - OFF = %s kcal/mol, i.e. %s (σ is the "
        "combined standard error of the two arms). Ratio of the times to solution OFF ÷ ON = %s. "
        "± is the standard error of MBAR, the two legs combined in quadrature." % values,
    )
    page.doubts(doubts_binding(loaded))
    used = []
    for key, counts in _dict(_dig(binding, "comparison", "time_to_solution_windows")).items():
        item = (
            key,
            show(_look(counts, "used"), fmt_count),
            show(_look(counts, "excluded"), fmt_count),
        )
        used.append(
            W("%s：用了 %s 个窗口，剔除 %s 个" % item, "%s: %s windows used, %s excluded" % item)
        )
    if used:
        page.say(
            "时间的统计范围：%s。" % "；".join(used), "What the times cover: %s." % "; ".join(used)
        )
    if _list(binding.get("legs_differ_in")):
        text = quoted(binding.get("legs_differ_in"))
        page.say(
            "两支的设置在这些地方不一样：%s。" % text,
            "The settings of the two legs differ in: %s." % text,
        )
    # 文件自己的说明和下面这句话说的是同一件事时，不重复引用。
    # The file's own note is not quoted when it says what the sentence below says anyway.
    reading = (
        "one edge with short windows: a comparison of ON with OFF and a plausibility check against "
        "experiment, not a converged prediction"
    )
    note = _s(binding.get("note"))
    note = "" if note.lower().rstrip(".") == reading.lower() else note
    page.say(
        "**怎么读这个数**：这是一条边、短窗口的计算，是 ON 和 OFF 的对比，也是对实验值的合理性检查，不是收敛"
        "的预测。%s" % ("文件自己的说明（原话）：%s。" % note if note else ""),
        "**How to read this number**: this is %s.%s"
        % (reading, " The file's own note (quoted): %s." % note if note else ""),
    )


def section_demo3(page: Page, loaded: Loaded) -> None:
    """demo3 一节：两支各一小节，然后是结合自由能的小结。
    The demo3 section: one subsection per leg, then the binding summary."""
    page.section("demo3：相对结合自由能", "demo3: relative binding free energy")
    page.say(
        "怎么读下面的表：ΔG 后面的 ± 是 MBAR 给出的标准误；ON - OFF 后面的 ± 和 σ 用两条路径标准误的合并"
        "（平方和开方）。吞吐后面的括号里是各窗口的最小值到最大值。",
        "How to read the tables below: ± after ΔG is the standard error MBAR reports; ± and σ after "
        "ON - OFF use the combined standard error of the two arms (in quadrature). The brackets "
        "after a throughput give the smallest to the largest window.",
    )
    said: set[tuple[str, str]] = set()
    for key, zh, en in (
        ("complex", "复合物一支", "Complex leg"),
        ("solvent", "溶剂一支", "Solvent leg"),
    ):
        page.sub(zh, en)
        if key in loaded.data:
            leg_block(page, loaded.data[key], RESULT_FILES[key], said)
        else:
            page.say(na(loaded.problems[key]) + "。", na(loaded.problems[key]) + ".")
    page.sub("结合自由能小结", "Binding summary")
    binding_block(page, loaded)


# ==============================================================================================
# 9. 两次运行的对照 / run to run
# ==============================================================================================
def percent_change(here: Found, there: Found) -> Found:
    """这次相对另一次变了百分之几：100 x (这次 / 另一次 - 1)。
    The change of this run against the other in per cent: 100 x (here / there - 1)."""
    for found in (here, there):
        if found[0] is None:
            return found
    if there[0] == 0.0:
        return None, W("另一次是 0", "the other run has 0")
    return _computed(100.0 * (here[0] / there[0] - 1.0))


def lacking(here: Loaded, there: Loaded, key: str) -> Text | None:
    """这个结果文件哪一次运行没有：一句话；两次都有时是 None。
    One sentence naming the run(s) that lack this result file; None when both have it."""
    sides = ((here, "这次运行", "this run"), (there, "另一次运行", "the other run"))
    absent = [(zh, en, na(side.problems[key])) for side, zh, en in sides if key not in side.data]
    if not absent:
        return None
    english = "; ".join("%s: %s" % (en, why) for _, en, why in absent) + "."
    return (
        "；".join("%s：%s" % (zh, why) for zh, _, why in absent) + "。",
        english[0].upper() + english[1:],
    )


def compare_demo2(page: Page, here: Loaded, there: Loaded) -> None:
    """两次运行的 demo2：逐个体系的加速比和两条路径的中位数、变化的百分比，再加一句算出来的话
    （两次相差多少、哪条路径动得更多）。
    demo2 of the two runs: per system the speedup and the medians of the two arms with their
    change in per cent, and one computed sentence (how far the runs are apart and which arm
    moved more)."""
    page.sub("demo2", "demo2")
    missing = lacking(here, there, "demo2")
    if missing:
        page.say(*missing)
        return
    mine = demo2_rows(here.data["demo2"])
    theirs = {(row["name"], row["ensemble"]): row for row in demo2_rows(there.data["demo2"])}
    pairs = [
        (row, theirs[(row["name"], row["ensemble"])])
        for row in mine
        if (row["name"], row["ensemble"]) in theirs
    ]

    def marked(item: Json) -> str:
        flagged = item["clean"] is False and item["speedup"][0] is not None
        return show(item["speedup"], fmt_ratio) + (" †" if flagged else "")

    table = []
    for row, old in pairs:
        cells = [
            row["display"],
            marked(row),
            marked(old),
            show(percent_change(row["speedup"], old["speedup"]), fmt_percent),
        ]
        for arm in ARMS:
            mine_arm = arm_number(row["run"], arm, "ns_per_day")
            their_arm = arm_number(old["run"], arm, "ns_per_day")
            cells += [
                show(mine_arm, fmt_throughput),
                show(their_arm, fmt_throughput),
                show(percent_change(mine_arm, their_arm), fmt_percent),
            ]
        table.append(cells)
    change = W("变化", "change")
    page.table(
        [
            W("体系", "system"),
            W("加速比：这次", "speedup: this run"),
            W("另一次", "other run"),
            change,
            W("OFF (ns/day)：这次", "OFF (ns/day): this run"),
            W("另一次", "other run"),
            change,
            W("ON (ns/day)：这次", "ON (ns/day): this run"),
            W("另一次", "other run"),
            change,
        ],
        table,
    )
    page.say(
        "“变化”是这次相对另一次的百分比：100 × (这次 ÷ 另一次 - 1)。† = 那一次运行里这个结果带标记"
        "（这次的标记见第 %d 节）。ns/day 是中位数。" % SECTION["demo2"],
        '"change" is this run against the other in per cent: 100 × (this run ÷ other run - 1). '
        "† = the result is flagged in that run (for the flags of this run see section %d). "
        "ns/day are medians." % SECTION["demo2"],
    )
    only = [
        (
            side,
            ", ".join(
                sorted(row["display"] for row in rows if (row["name"], row["ensemble"]) not in keys)
            ),
        )
        for side, rows, keys in (
            (("只在这次里", "only in this run"), mine, theirs),
            (
                ("只在另一次里", "only in the other run"),
                list(theirs.values()),
                {(row["name"], row["ensemble"]) for row in mine},
            ),
        )
    ]
    for side, names in only:
        if names:
            page.say("%s：%s。" % (side[0], names), "%s: %s." % (side[1], names))
    focus, group = focus_rows(mine)
    chosen = [(row, old) for row, old in pairs if row in focus]
    changes = [percent_change(row["speedup"], old["speedup"])[0] for row, old in chosen]
    changes = [value for value in changes if value is not None]
    if changes:
        arms = {}
        for arm in ARMS:
            moved = [
                percent_change(
                    arm_number(row["run"], arm, "ns_per_day"),
                    arm_number(old["run"], arm, "ns_per_day"),
                )[0]
                for row, old in chosen
            ]
            moved = [value for value in moved if value is not None]
            arms[arm] = statistics.median(moved) if moved else None
        lower, higher = (
            sum(1 for value in changes if value < 0.0),
            sum(1 for value in changes if value > 0.0),
        )
        size = spread([abs(value) for value in changes], lambda value: _fixed(value, 1) + " %")
        # 这句话说的是哪些体系、其中几个两次都有加速比，都写明：读的人不该以为这个组只有这么几个。
        # Which systems the sentence is about, and how many of them have a speedup in both runs,
        # is spelt out: the reader should not take the set to be only that large.
        covered = (
            ("两次都测了", "all measured in both runs")
            if len(changes) == len(focus)
            else (
                "其中 %d 个两次都有加速比" % len(changes),
                "%d of them have a speedup in both runs" % len(changes),
            )
        )
        grouped = any(row["group"] and not is_reference(row["group"]) for row in mine)
        whom = (
            (
                "%s 的 %d 个体系" % (group, len(focus)),
                "the %d systems of the %s" % (len(focus), group),
            )
            if grouped
            else ("全部 %d 个体系" % len(focus), "all %d systems" % len(focus))
        )
        zh = (
            "%s（%s）：这次的加速比和另一次相差 %s（绝对值）；这次更低的有 %d 个，更高的有 %d 个。"
            % (
                whom[0],
                covered[0],
                size,
                lower,
                higher,
            )
        )
        en = (
            "Over %s (%s), the speedup of this run is %s away from the other run's (in "
            "magnitude): lower here in %d, higher here in %d."
            % (whom[1], covered[1], size, lower, higher)
        )
        if arms["off"] is not None and arms["on"] is not None:
            shown = (fmt_percent(arms["off"]), fmt_percent(arms["on"]))
            gap = abs(arms["off"]) - abs(arms["on"])
            if abs(gap) < 0.05:
                which = ("两条路径动得差不多", "the two arms moved about equally")
            else:
                arm = "OFF" if gap > 0.0 else "ON"
                which = ("动得更多的是 %s 这一路" % arm, "the arm that moved more is %s" % arm)
            zh += "OFF 的中位数变了 %s（这些体系的中位数），ON 变了 %s：%s。" % (
                shown + (which[0],)
            )
            en += (
                " The OFF medians changed by %s (median over these systems) and the ON medians by %s: %s."
                % (shown + (which[1],))
            )
        # 表里其余的体系（参照体系）也说一句，这样这句话说到的是整张表，而不只是开头的那个组。
        # The remaining systems of the table (the reference systems) get a clause too, so that
        # the sentence covers the whole table and not only the group it starts with.
        others = [(row, old) for row, old in pairs if row not in focus]
        rest = [percent_change(row["speedup"], old["speedup"])[0] for row, old in others]
        rest = [value for value in rest if value is not None]
        if rest:
            reference = all(is_reference(row["group"]) for row, _ in others)
            text = spread(rest, fmt_percent)
            zh += "其余 %d 个体系%s的加速比变化：%s。" % (
                len(rest),
                "（参照体系）" if reference else "",
                text,
            )
            en += " The other %d system%s%s: %s." % (
                len(rest),
                "" if len(rest) == 1 else "s",
                " (reference systems)" if reference else "",
                text,
            )
        page.say(zh, en)
    else:
        why = na(
            W(
                "两次运行没有共同的、都有加速比的体系",
                "the two runs share no system with a speedup in both",
            )
        )
        page.say(why + "。", why + ".")
    tally = []
    for rows in (mine, list(theirs.values())):
        tally += [sum(1 for row in rows if row["clean"] is True), len(rows)]
    page.say(
        "干净的结果：这次 %d 个（共 %d 个），另一次 %d 个（共 %d 个）。" % tuple(tally),
        "Clean results: %d of %d in this run, %d of %d in the other run." % tuple(tally),
    )


def compare_demo1(page: Page, here: Loaded, there: Loaded) -> None:
    """两次运行的 demo1：两条路径两次的 p50 和变化、p50 之比、两次各自的三个 σ。
    demo1 of the two runs: the p50 of each arm in both runs with its change, the p50 ratio, and
    the three σ of each run."""
    page.sub("demo1", "demo1")
    missing = lacking(here, there, "demo1")
    if missing:
        page.say(*missing)
        return
    both = (here.data["demo1"], there.data["demo1"])
    table = []
    for arm in ARMS:
        speed = [_look(data, "results", arm, "ns_per_day_p50") for data in both]
        table.append(
            [
                W(
                    "%s 吞吐，p50 (ns/day)" % ARM_NAME[arm],
                    "%s throughput, p50 (ns/day)" % ARM_NAME[arm],
                ),
                show(speed[0], fmt_throughput),
                show(speed[1], fmt_throughput),
                show(percent_change(speed[0], speed[1]), fmt_percent),
            ]
        )
    ratio = [_look(data, "comparison", "speed_ratio") for data in both]
    table.append(
        [
            W("p50 之比 ON ÷ OFF", "p50 ratio ON ÷ OFF"),
            show(ratio[0], fmt_ratio),
            show(ratio[1], fmt_ratio),
            show(percent_change(ratio[0], ratio[1]), fmt_percent),
        ]
    )
    sigmas = [demo1_sigmas(data) for data in both]
    for _key, short, _unit, zh, en in DEMO1_QUANTITIES:
        # 表头里的单位（"温度 (K)"）在这里用不上：这几行的单位是 σ。
        # The unit of the label ("temperature (K)") does not apply here: these rows are in σ.
        zh, en = zh.split(" (")[0], en.split(" (")[0]
        table.append(
            [
                W("ON - OFF，%s（σ）" % zh, "ON - OFF, %s (in σ)" % en),
                show(sigmas[0][short], fmt_sigma),
                show(sigmas[1][short], fmt_sigma),
                "-",
            ]
        )
    page.table(
        [W("量", "quantity"), W("这次", "this run"), W("另一次", "other run"), W("变化", "change")],
        table,
    )
    page.say(
        "demo1 每条路径只有一条轨迹，它的吞吐不是基准（基准是 demo2），这里只是并排列出来。每个 σ "
        "说的是那一次运行里两条路径的后半段均值相差多少；两次运行的 σ 之间不能相减。",
        "demo1 is one trajectory per arm, so its throughput is not the benchmark (demo2 is) and is "
        "only set side by side here. Each σ says how far the second-half means of the two arms "
        "are apart within that run; the σ of the two runs cannot be subtracted from each other.",
    )


def compare_demo3(page: Page, here: Loaded, there: Loaded) -> None:
    """两次运行的 demo3：每条路径两次的 ΔΔG_bind、它们的差和这个差是几个 sigma。
    demo3 of the two runs: per arm ΔΔG_bind of both runs, their difference and that difference
    in sigma."""
    page.sub("demo3", "demo3")
    missing = lacking(here, there, "binding")
    if missing:
        page.say(*missing)
        return
    mine3, theirs3 = binding_numbers(here.data["binding"]), binding_numbers(there.data["binding"])
    table = []
    for arm in ARMS:
        a, b = mine3[arm], theirs3[arm]
        diff: Found = (
            _computed(a["ddg"][0] - b["ddg"][0])
            if a["ddg"][0] is not None and b["ddg"][0] is not None
            else (None, a["ddg"][1] or b["ddg"][1])
        )
        combined: Found = (
            _computed(math.hypot(a["sigma"][0], b["sigma"][0]))
            if a["sigma"][0] is not None and b["sigma"][0] is not None
            else (None, a["sigma"][1] or b["sigma"][1])
        )
        in_sigma: Found = (
            _computed(diff[0] / combined[0])
            if diff[0] is not None and combined[0]
            else (None, diff[1] or combined[1] or "missing")
        )
        table.append(
            [
                ARM_NAME[arm],
                pm(a["ddg"], a["sigma"], fmt_energy, fixed(2)),
                pm(b["ddg"], b["sigma"], fmt_energy, fixed(2)),
                pm(diff, combined, fmt_energy, fixed(2)),
                show(in_sigma, fmt_sigma),
            ]
        )
    page.table(
        [
            W("路径", "arm"),
            W("ΔΔG_bind：这次 (kcal/mol)", "ΔΔG_bind: this run (kcal/mol)"),
            W("另一次 (kcal/mol)", "other run (kcal/mol)"),
            W("这次 - 另一次 (kcal/mol)", "this run - other run (kcal/mol)"),
            W("是几个 σ", "in σ"),
        ],
        table,
    )
    page.say(
        "± 是 MBAR 的标准误；差的 ± 和 σ 用两次运行标准误的合并。",
        "± is the standard error of MBAR; ± and σ of the difference use the combined standard error of the two runs.",
    )


def section_compare(page: Page, here: Loaded, there: Loaded) -> None:
    """ "两次运行的对照"一节（只在 --compare 时有）：两次运行的开始和写出时间、环境和代码哪里不同，
    demo2 逐个体系的对照和一句算出来的话，demo1 两次的吞吐和 σ，demo3 两次的 ddG。
    The section "run to run" (only with --compare): when the two runs started and were written,
    where their environment and code differ, demo2 system by system with one computed sentence,
    throughput and σ of demo1 in both, and ddG of demo3 in both."""
    page.section("两次运行的对照", "Run to run")
    other = show_path(there.folder)
    page.say(
        "“这次”是本报告的结果目录，“另一次”是 `%s`。" % other,
        '"This run" is the results folder of this report, "the other run" is `%s`.' % other,
    )
    if not there.data:
        names = ", ".join(RESULT_FILES.values())
        page.say(
            "%s：那个目录里一个认得的结果文件都没有（找的是 %s）。" % (na(), names),
            "%s: that folder holds none of the known result files (looked for %s)." % (na(), names),
        )
        return
    dates = []
    for key, name in RESULT_FILES.items():
        cells = []
        for side in (here, there):
            if key in side.data:
                times = when(side, key)
                cells += [times.started, times.written]
            else:
                cells += [na(side.problems[key]), "-"]
        dates.append(["`%s`" % name] + cells)
    page.table(
        [
            W("结果文件", "result file"),
            W("这次：开始", "this run: started"),
            W("这次：写出", "this run: written"),
            W("另一次：开始", "other run: started"),
            W("另一次：写出", "other run: written"),
        ],
        dates,
    )
    page.say(
        "“开始”是 demo 启动时记下的时间，“写出”是结果文件的修改时间（见第 %d 节的说明）。"
        % SECTION["measured"],
        '"started" is the time a demo records when it starts, "written" the modification time of '
        "the result file (see the explanation in section %d)." % SECTION["measured"],
    )
    env_here, env_there = environments(here), environments(there)
    differing = []
    for zh, en, pick in ENV_ROWS:
        values = merged(env_here, pick), merged(env_there, pick)
        if values[0] != values[1]:
            shown = tuple(value or na("missing") for value in values)
            differing.append(
                (
                    W(zh, en) + "：这次 %s；另一次 %s" % shown,
                    W(zh, en) + ": this run %s; the other run %s" % shown,
                )
            )
    code_here = {row[0]: row[1] for row in code_table(env_here)}
    code_there = {row[0]: row[1] for row in code_table(env_there)}
    common = sorted(set(code_here) & set(code_there))
    changed = [name for name in common if code_here[name] != code_there[name]]
    one_sided = sorted(set(code_here) ^ set(code_there))
    if changed:
        differing.append(
            (
                "代码指纹不同的文件：%s" % ", ".join(changed),
                "files whose code fingerprints differ: %s" % ", ".join(changed),
            )
        )
    if one_sided:
        differing.append(
            (
                "只有一次运行记了指纹的文件：%s" % ", ".join(one_sided),
                "files only one of the runs recorded a fingerprint of: %s" % ", ".join(one_sided),
            )
        )
    if differing:
        page.say(
            "两次运行的环境块在这些地方不一样：",
            "The environment blocks of the two runs differ in:",
        )
        page.bullets(differing)
    else:
        page.say(
            "两次运行的环境块（GPU、驱动、版本、代码指纹）没有不同。",
            "The environment blocks of the two runs (GPU, driver, versions, code fingerprints) do not differ.",
        )
    compare_demo2(page, here, there)
    compare_demo1(page, here, there)
    compare_demo3(page, here, there)


# ==============================================================================================
# 10. 文件都在哪里 / where everything is
# ==============================================================================================
def inventory(folder: str) -> list[tuple[str, list[str]]]:
    """结果目录里 demo 写的文件：（不带扩展名的名字, 它有哪些扩展名）。读不了目录时是空列表。
    The files the demos wrote into the results folder: (name without extension, its
    extensions). An empty list when the folder cannot be listed."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    found: dict[str, list[str]] = {}
    for name in names:
        stem, extension = os.path.splitext(name)
        if stem.startswith("demo") and extension and os.path.isfile(os.path.join(folder, name)):
            found.setdefault(stem, []).append(extension)
    return list(found.items())


def section_where(page: Page, loaded: Loaded, written: Sequence[str], other: Loaded | None) -> None:
    """最后一节：结果文件和图在哪里，怎么重画、怎么建网页、怎么重新生成本报告。
    The last section: where the result files and figures are, and how to redraw, build the page
    and regenerate this report."""
    page.section("文件都在哪里", "Where everything is")
    folder = show_path(loaded.folder)
    files = inventory(loaded.folder)
    if files:
        page.say(
            "`%s/` 里 demo 写的文件（`.json` 是数据，`.csv` 是图的表格视图，`.png` / `.svg` 是图，`.npy` 是"
            "约化势能，`.pdb` 是最后一帧）：" % folder,
            "The files the demos wrote into `%s/` (`.json` is the data, `.csv` the table view of a "
            "figure, `.png` / `.svg` the figure, `.npy` the reduced potentials, `.pdb` the last "
            "frame):" % folder,
        )
        page.table(
            [W("文件名（不带扩展名）", "file name (without extension)"), W("扩展名", "extensions")],
            [["`%s`" % stem, " ".join(extensions)] for stem, extensions in files],
        )
    reports = ", ".join("`%s`" % show_path(path) for path in written)
    command = "python report_results.py %s" % folder
    if other is not None:
        command += " --compare %s" % show_path(other.folder)
    default = os.path.join(loaded.folder, REPORT_NAME)
    if written and os.path.abspath(written[0]) != os.path.abspath(default):
        command += " --out %s" % show_path(written[0])
    for path in written[1:]:
        command += " --also %s" % show_path(path)
    items: list[Text] = [
        (
            "本报告：%s。重新生成：`%s`（只用标准库，不需要 GPU）。" % (reports, command),
            "This report: %s. To regenerate it: `%s` (standard library only, no GPU needed)."
            % (reports, command),
        ),
        (
            "重画图：`bash in_env.sh python plot_on_off.py %s`（每个 JSON 旁边写出同名的 `.png`、`.svg`、"
            "`.csv`；加 `--theme dark` 另写一套深色的）。" % folder,
            "To redraw the figures: `bash in_env.sh python plot_on_off.py %s` (writes `.png`, `.svg` "
            "and `.csv` of the same name next to every JSON; `--theme dark` adds a dark set)."
            % folder,
        ),
        (
            "网页：`bash viz/on_off_dashboard/build.sh --results %s`（在项目根目录执行），然后双击打开 "
            "`viz/on_off_dashboard/bundle.html`（不需要服务器和网络）。" % folder,
            "The page: `bash viz/on_off_dashboard/build.sh --results %s` (from the project root), then open "
            "`viz/on_off_dashboard/bundle.html` by double-click (no server, no network)." % folder,
        ),
    ]
    # 只在项目目录里真有 results_archive/ 时才提它；它是不是被 git 忽略，这里不替 git 说。
    # results_archive/ is mentioned only when the project folder really has it; whether git
    # ignores it is not stated here on git's behalf.
    if os.path.isdir(os.path.join(HERE, "results_archive")):
        items.append(
            (
                "以前的运行留在 `results_archive/`（每次一个子目录，带一个说明它是什么的 README.txt）。"
                "那里也全是实测值，本报告开头横幅里的话对它们同样适用。",
                "Earlier runs are kept under `results_archive/` (one folder per run, each with a "
                "README.txt saying what it is). They hold measured values as well, and what the "
                "banner at the top of this report says holds for them too.",
            )
        )
    page.bullets(items)


# ==============================================================================================
# 11. 报告 / the report
# ==============================================================================================
def headline(loaded: Loaded) -> list[Text]:
    """结论的几句话（报告的第 1 节，也是控制台上的小结）。
    The sentences of the headline (section 1 of the report, and the summary on the console)."""
    return [headline_demo2(loaded), headline_demo1(loaded), *headline_demo3(loaded)]


def build_report(
    loaded: Loaded,
    other: Loaded | None,
    lang: str,
    written: Sequence[str],
    exposed: Sequence[str] = (),
) -> str:
    """整份报告的 Markdown 文本。loaded 是要报告的结果，other 是 --compare 的另一次运行（可以是
    None），written 是报告要写到的路径（只用来在最后一节里写明），exposed 是其中 git 不忽略的那些
    （写进横幅）。各节的顺序就是 SECTION 的顺序：结论在最前面，打开文件的第一屏就是结果。不抛异常。
    The Markdown text of the whole report. loaded holds the results to report, other the run of
    --compare (may be None), written the paths the report goes to (only named in the last
    section) and exposed those of them git does not ignore (named in the banner). The sections
    come in the order of SECTION: the headline first, so that the first screen of the file is
    the results. Never raises."""
    page = Page(lang)
    banner(page, loaded, exposed)
    page.section("结论", "Headline")
    page.bullets(headline(loaded))
    headline_tables(page, loaded)
    section_demo2(page, loaded)
    section_demo1(page, loaded)
    section_demo3(page, loaded)
    section_measured(page, loaded)
    if other is not None:
        section_compare(page, loaded, other)
    section_where(page, loaded, written, other)
    return page.text()


def git_ignores(path: str) -> bool | None:
    """git 是否忽略 path：True / False；判断不了（没有 git、不在仓库里）时是 None。path 和它所在的
    目录都可以还不存在（报告是在写之前检查的）。只读，不改任何东西。
    Whether git ignores path: True / False; None when it cannot tell (no git, not inside a
    repository). Neither path nor its folder has to exist yet (the report is checked before it
    is written). Read-only: nothing is changed."""
    target = os.path.abspath(path)
    base = os.path.dirname(target)
    while not os.path.isdir(base):  # 最近的、已经存在的上级目录 / the nearest folder that exists
        parent = os.path.dirname(base)
        if parent == base:
            return None
        base = parent
    try:
        done = subprocess.run(
            ["git", "check-ignore", "-q", "--", os.path.relpath(target, base)],
            cwd=base,
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return {0: True, 1: False}.get(done.returncode)


# 报告不会写到这些名字上，不管那里现在有没有文件：它们是 demo 的结果文件。
# The report is never written to these names, whether or not a file is there now: they are the
# result files of the demos.
PROTECTED_NAMES = frozenset(name.lower() for name in (*RESULT_FILES.values(), FRAMES_FILE))


def refusal(path: str) -> Text | None:
    """报告为什么不能写到 path（一句话）；可以写时是 None。报告只替换它自己以前写的报告（开头是报告
    的标题）和空文件：结果文件的名字、目录、已经存在的别的文件，一律不碰。只读。
    Why the report may not be written to path (one sentence); None when it may. The report
    replaces nothing but an earlier report of its own (one that begins with the report's title)
    and an empty file: the name of a result file, a folder and any other existing file are left
    alone. Read-only."""
    shown = show_path(path)
    if os.path.basename(path).lower() in PROTECTED_NAMES:
        return (
            "%s 是结果文件的名字：报告不写到那里，请换一个文件名" % shown,
            "%s is the name of a result file: the report is not written there, pick another "
            "file name" % shown,
        )
    if os.path.isdir(path):
        return ("%s 是一个目录" % shown, "%s is a folder" % shown)
    if not os.path.lexists(path):
        return None
    try:
        with open(path, "rb") as handle:
            head = handle.read(len(TITLE_START) + 16)
    except OSError:
        head = b"?"
    start = head.decode("utf-8", "replace").lstrip("﻿")
    if not head or start.startswith("# " + TITLE_START):
        return None
    return (
        "%s 已经存在，而它不是本脚本写的报告（开头不是报告的标题）：不覆盖它" % shown,
        "%s exists and is not a report of this script (it does not begin with the report's "
        "title): it is not overwritten" % shown,
    )


def ensure_utf8_console() -> None:
    """把 sys.stdout 和 sys.stderr 改成按 UTF-8 输出、编码不了的字符用替代符；任何失败都忽略
    （和 cupo_common.ensure_utf8_console 相同：Windows 的控制台打印不了中文时不能让脚本崩溃）。
    Switch sys.stdout and sys.stderr to UTF-8 output with a replacement for characters that
    cannot be encoded; every failure is ignored (the same as cupo_common.ensure_utf8_console: a
    Windows console that cannot print Chinese must not crash the script)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001  (None, closed or replaced stream: leave it alone)
            pass


def tell(zh: str, en: str, lang: str, stream: Any = None) -> None:
    """按 lang 把一条消息打印成 "[中] ..." 和 / 或 "[EN] ..."，并立即刷新。
    Print one message as "[中] ..." and / or "[EN] ..." according to lang, and flush at once."""
    stream = stream or sys.stdout
    if lang != "en":
        print("[中] " + render(zh, "zh"), file=stream)
    if lang != "zh":
        print("[EN] " + render(en, "en"), file=stream)
    stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口；返回进程的退出码（0 = 写出了报告，3 = 没有结果文件，1 = 有结果但没有写报告：
    目标位置 git 不忽略、目标不是报告、或者写不了盘）。写之前先检查所有的目标，所以要么全写，要么
    一份都不写（磁盘中途出错除外）。
    The command-line entry point; returns the exit status of the process (0 = a report was
    written, 3 = no result file, 1 = results but no report: git does not ignore the target, the
    target is not a report, or the disk refused). Every target is checked before anything is
    written, so either all copies are written or none is (short of a disk error half-way)."""
    ensure_utf8_console()
    parser = argparse.ArgumentParser(
        description="Turn the result files of demo1 / demo2 / demo3 into a Markdown report "
        "(standard library only, no GPU). The report holds measured values: keep it in places "
        "git ignores. / 把 demo1 / demo2 / demo3 的结果文件写成一份 Markdown 报告（只用标准库，"
        "不需要 GPU）。报告里是实测值：只放在 git 忽略的位置。"
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=DEFAULT_RESULTS,
        metavar="RESULTS_DIR",
        help="结果目录 / the results folder (default: %(default)s)",
    )
    parser.add_argument(
        "--compare",
        metavar="OTHER_DIR",
        help="另一次运行的结果目录：加一节两次运行的对照 / the results folder of another run: "
        "adds a run-to-run section",
    )
    parser.add_argument(
        "--out",
        metavar="FILE",
        help="报告写到哪里 / where the report goes (default: RESULTS_DIR/%s)" % REPORT_NAME,
    )
    parser.add_argument(
        "--also",
        metavar="FILE",
        help="再写一份一模一样的 / a second, identical copy (for RESULTS.local.md in the project root)",
    )
    parser.add_argument(
        "--lang",
        default="both",
        choices=("zh", "en", "both"),
        help="报告的语言 / the language of the report (default: %(default)s)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="不在控制台打印小结 / no summary on the console",
    )
    parser.add_argument(
        "--allow-unignored",
        action="store_true",
        help="允许把报告写到 git 不忽略的位置（默认拒绝：报告里全是实测值） / allow the report "
        "to go to a place git does not ignore (refused by default: the report consists of "
        "measured values)",
    )
    args = parser.parse_args(argv)

    loaded = load_results(args.results_dir)
    if not loaded.data:
        if not args.quiet:
            names = ", ".join(RESULT_FILES.values())
            problems = "; ".join(dict.fromkeys(loaded.problems.values()))
            tell(
                "%s 里没有读得了的结果文件（找的是 %s），没有写报告。%s。"
                % (args.results_dir, names, problems),
                "no readable result file in %s (looked for %s); no report was written. %s."
                % (args.results_dir, names, problems),
                args.lang,
            )
        return EXIT_NO_RESULTS
    other = load_results(args.compare) if args.compare else None
    written = [args.out or os.path.join(args.results_dir, REPORT_NAME)]
    if args.also:
        written.append(args.also)
    # 先检查每一个目标，再写任何东西。第一关：报告只替换它自己以前写的报告，绝不替换结果文件。
    # Every target is checked before anything is written. First gate: the report replaces
    # nothing but an earlier report of its own, and never a result file.
    for path in written:
        reason = refusal(path)
        if reason:
            tell(
                "没有写报告：%s。" % reason[0],
                "no report was written: %s." % reason[1],
                args.lang,
                sys.stderr,
            )
            return EXIT_NOT_WRITTEN
    # 第二关：报告里全是实测值，git 说目标没有被忽略时不写，除非加了 --allow-unignored。git 答不
    # 上来（没有 git、不在仓库里）时照常写。
    # Second gate: the report consists of measured values and is not written where git says the
    # target is not ignored, unless --allow-unignored is given. When git cannot tell (no git, not
    # inside a repository) it is written as usual.
    exposed = [path for path in written if git_ignores(path) is False]
    if exposed and not args.allow_unignored:
        places = ", ".join(exposed)
        tell(
            "没有写报告：git 没有忽略 %s。报告里全是实测值（许可证第 2.12 条），只应该写到 git 忽略的"
            "位置（results/、RESULTS.local.md、results_archive/）。确实要写到那里，加 "
            "--allow-unignored。" % places,
            "no report was written: git does not ignore %s. The report consists of measured values "
            "(section 2.12 of the licence) and belongs only in places git ignores (results/, "
            "RESULTS.local.md, results_archive/). To write there all the same, pass "
            "--allow-unignored." % places,
            args.lang,
            sys.stderr,
        )
        return EXIT_NOT_WRITTEN
    text = build_report(loaded, other, args.lang, written, exposed)
    for path in written:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        except OSError as err:
            kind = "%s: %s" % (type(err).__name__, err)
            tell(
                "报告写不到 %s（%s）。" % (path, kind),
                "the report could not be written to %s (%s)." % (path, kind),
                args.lang,
                sys.stderr,
            )
            return EXIT_NOT_WRITTEN
    for path in exposed:
        tell(
            "警告：%s 里全是实测值，而 git 没有忽略它：未经 NVIDIA 事先书面许可，不要提交它"
            "（许可证第 2.12 条）。" % path,
            "WARNING: %s holds measured values and git does not ignore it: do not commit it "
            "without NVIDIA's prior written permission (section 2.12 of the licence)." % path,
            args.lang,
            sys.stderr,
        )
    if not args.quiet:
        for path in written:
            tell("报告已写到 %s" % path, "report written to %s" % path, args.lang)
        for zh, en in headline(loaded):
            tell(zh, en, args.lang)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
