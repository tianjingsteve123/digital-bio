#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_cupo_common.py -- cupo_common.py 的测量规则的单元测试（不需要 GPU，也不需要插件）
                             Unit tests of the measurement rules in cupo_common.py (needs
                             neither a GPU nor the plugin)
==============================================================================================

[中文]
为什么有这个测试
    2026-11-26 的基准审计发现：计时的核心没有问题，出问题的是它周围的规则 —— 受干扰的、不稳定的
    测量照样能进主结果，统计量名不副实，降频标志的规则前后两版都不对，等待没有上限。这些规则都是
    纯逻辑，用合成的输入就能逐条钉死，不需要 GPU。本文件钉的就是它们；任何一条被改坏，这里先报错，
    而不是等到一次很长的测量跑完之后。

它测什么（每一条对应 cupo_common.py 里的一条规则）
    percentile                      和 numpy.percentile 的默认方法一致
    GpuSampler.summary / strip_trace  区间规则去掉区间里的第一个样本；降频按原样判断并报告成比例；
                                    高得不可能的功耗读数被丢弃并计数；曲线最多 TRACE_POINTS 个点
    parse_convolution_selection     读插件打印的两行；没有这样的行时是 None
    安静检查                        第一次读数不判，第二次至少隔 1 s 再读；之后有一次超过门槛就算
                                    负载（99 % 之后跟 10 % 也算）；nvidia-smi 查不到是"无法判断"，
                                    不是"安静"；等待的时间从进程的预算里扣，扣完就不再等
    disturbed_verdict               真值表
    host_snapshot                   比值以本进程最快的一次为基准
    write_json                      非有限的数写成 null
    capture_plugin_stderr           截到 os.write(2, ...) 写的字，原样写回，并恢复描述符；截获建立
                                    不起来时照常执行
    time_md                         顺序（第一次使用、预热、试跑、校准块、计时块）、返回的键、默认
                                    固定 8 块、校准块不进统计、块长按校准块调整
    environment_report 等           出处的键、重跑命令的引号、单点参考

它不测什么
    任何需要 CUDA Context 的东西：插件本身、GPU 上的速度、nvidia-smi 的真实读数。time_md 的测试
    用两种替身：一个假的 Sim（配一个假的时钟，所以每个数都能精确断言），以及 OpenMM 的 CPU 平台上
    一个 2 nm 的小水盒子（证明这套顺序在真正的 OpenMM 对象上走得通）。reference_single_point 只在
    Reference 平台上测过，它在 CUDA 上的行为这里证明不了。

怎么运行（本目录下）
    bash in_env.sh python -m pytest tests/test_cupo_common.py -q

[English]
Why this test exists
    The benchmark audit of 2026-11-26 found the timing core sound and the rules around it wanting:
    disturbed or unstable measurements could still reach a headline, statistics carried the wrong
    names, the throttle-flag rule was wrong in both of its versions, and waiting had no upper bound.
    All of these rules are pure logic that synthetic inputs can pin down one by one, without a
    GPU. This file pins them down; when one of them is broken, the failure shows up here and not
    after a long measurement has run to its end.

What it tests (each item is one rule of cupo_common.py)
    percentile                      agrees with the default method of numpy.percentile
    GpuSampler.summary / strip_trace  the window rule leaves out the first sample inside the
                                    window; throttling is judged at face value and reported as a
                                    fraction; an impossibly high power reading is dropped and
                                    counted; the trace has at most TRACE_POINTS points
    parse_convolution_selection     reads the two lines the plugin prints; None without them
    the quiet check                 the first reading is not judged and the second comes at least
                                    1 s later; one later reading above the limit is a load (99 %
                                    followed by 10 % included); an
                                    nvidia-smi that cannot answer means "cannot tell", not
                                    "quiet"; waiting is charged to the budget of the process, and
                                    with the budget used up there is no more waiting
    disturbed_verdict               its truth table
    host_snapshot                   the ratio refers to the fastest canary of the process
    write_json                      non-finite numbers become null
    capture_plugin_stderr           catches what os.write(2, ...) wrote, writes it back unchanged
                                    and restores the descriptor; runs the block as usual when the
                                    capture cannot be set up
    time_md                         the sequence (first use, warm-up, probe, calibration block,
                                    timed blocks), the returned keys, a fixed 8 blocks by default,
                                    the calibration block kept out of the statistics, the block
                                    length adjusted from the calibration block
    environment_report and others   the provenance keys, the quoting of the reproduce command,
                                    the single-point reference

What it does not test
    Anything that needs a CUDA Context: the plugin itself, speeds on the GPU, real nvidia-smi
    readings. The time_md tests use two stand-ins: a fake Sim (with a fake clock, so that every
    number can be asserted exactly) and a small 2 nm water box on OpenMM's CPU platform (which
    shows that the sequence works on real OpenMM objects). reference_single_point was tested on
    the Reference platform only; how it behaves on CUDA cannot be shown here.

How to run (in this directory)
    bash in_env.sh python -m pytest tests/test_cupo_common.py -q
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import io
import json
import math
import os
import shlex
import sys
import tempfile
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 缺少 OpenMM 时跳过整个文件（例如用错了解释器），而不是在收集阶段报 ImportError。
# Without OpenMM (the wrong interpreter, for instance) skip the whole file instead of failing with
# an ImportError during collection.
mm = pytest.importorskip("openmm")
unit = mm.unit

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import cupo_common as cc  # noqa: E402

# 插件在第一次使用时打印到 stderr 的两行：格式和插件打印的一样，里面的值是为测试编的（见
# cupo_common.parse_convolution_selection）。
# The two lines the plugin prints to stderr at first use, in the format the plugin prints; the
# values in them are made up for the test (see cupo_common.parse_convolution_selection).
MESH_LINE = "[nv-plugin cupo] convolution mesh=48,40,36 support=5,5,5 compact=1 mode=auto"
SELECTION_LINE = (
    "[nv-plugin cupo] convolution selection potential=cuFFT energy=compact both=compact "
    "compact_us=3.000,1.000,2.000 cufft_us=2.000,2.000,3.000 setup_ms=7.000"
)


# ==============================================================================================
# 替身 / stand-ins
# ==============================================================================================
class FakeClock:
    """一个只在被要求时才前进的时钟，用来代替 time.perf_counter / time.sleep / time.time。
    A clock that advances only when told to; stands in for time.perf_counter / time.sleep /
    time.time.

    有了它，等待和计时的测试既不真的等，结果也是精确的数，不随机器的快慢变化。
    With it the tests of waiting and timing neither really wait nor depend on the speed of the
    machine: their results are exact numbers.
    """

    def __init__(self) -> None:
        """从 0 秒开始。 / Starts at 0 seconds."""
        self.now = 0.0

    def perf_counter(self) -> float:
        """当前的假时间（秒）。 / The current fake time (seconds)."""
        return self.now

    def time(self) -> float:
        """假的 Unix 时间：一个固定的起点加上假时间。
        A fake Unix time: a fixed origin plus the fake time."""
        return 1_800_000_000.0 + self.now

    def sleep(self, seconds: float) -> None:
        """ "睡" seconds 秒：只把时钟往前拨。 / "Sleeps" for seconds: only moves the clock forward."""
        self.now += max(0.0, seconds)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeClock:
        """把 cupo_common 用到的三个时间函数换成这个时钟的；测试结束时 monkeypatch 自动还原。
        Replace the three time functions cupo_common uses by this clock's; monkeypatch restores
        them when the test ends."""
        monkeypatch.setattr(cc.time, "perf_counter", self.perf_counter)
        monkeypatch.setattr(cc.time, "sleep", self.sleep)
        monkeypatch.setattr(cc.time, "time", self.time)
        return self


def smi_stub(
    readings: Sequence[tuple[Any, Any] | None], calls: list[int] | None = None
) -> Callable[[Sequence[str]], list[list[str]] | None]:
    """造一个假的 cc.nvidia_smi：每调用一次给出 readings 里的下一项，用完之后一直重复最后一项。
    Build a fake cc.nvidia_smi: every call yields the next item of readings, and the last item
    is repeated once they are used up.

    readings 的一项是 (利用率, 显存)，或者 None（表示 nvidia-smi 查不到）。calls 给了的话，每次
    调用往里面追加一个 1，测试用它数调用次数。
    An item of readings is (utilisation, memory), or None for "nvidia-smi cannot answer". When
    calls is given, every call appends a 1 to it, which lets a test count the calls.
    """
    state = {"next": 0}

    def fake(fields: Sequence[str]) -> list[list[str]] | None:
        """按 gpu_foreign_load 查询的字段顺序（利用率、显存）返回一行。
        One row in the field order gpu_foreign_load queries (utilisation, memory)."""
        assert list(fields) == ["utilization.gpu", "memory.used"]
        if calls is not None:
            calls.append(1)
        item = readings[min(state["next"], len(readings) - 1)]
        state["next"] += 1
        return None if item is None else [[str(item[0]), str(item[1])]]

    return fake


@pytest.fixture
def quiet_ledger() -> Iterator[None]:
    """每个用到等待预算的测试前后，都把预算和"只说一次"的提示恢复成初始状态。
    Reset the wait budget and the once-per-process notices to their initial state before and
    after every test that uses them."""

    def reset() -> None:
        """预算回到默认值、已用时间清零、提示标记清零。
        Budget back to its default, time spent back to zero, notices unmarked."""
        cc.set_quiet_wait_budget(cc.QUIET_WAIT_BUDGET_S)
        for key in cc._quiet_announced:
            cc._quiet_announced[key] = False

    reset()
    yield
    reset()


SAMPLER_T0 = datetime.datetime(2026, 11, 26, 1, 0, 0)


def sample_epoch(t_s: float) -> float:
    """合成样本的时间轴上第 t_s 秒对应的 Unix 时间（和 GpuSampler._epochs 用同一种换算）。
    The Unix time of second t_s on the time axis of the synthetic samples (converted the way
    GpuSampler._epochs does it)."""
    return (SAMPLER_T0 + datetime.timedelta(seconds=t_s)).timestamp()


def sampler_with(
    samples: Sequence[dict[str, Any]], fields: Sequence[str] | None = None
) -> cc.GpuSampler:
    """造一个装着合成样本的 GpuSampler（不启动 nvidia-smi）。
    Build a GpuSampler that holds synthetic samples (nvidia-smi is not started).

    每个样本是一个字典：t（秒，必填）、memory、temp、power、util、clock、flags；没给的项用下面
    defaults 里的固定值（一个合成的空闲样本）。值可以是数，也可以是 "[N/A]" 这样的字符串。时间戳
    写成 nvidia-smi 的格式。
    Every sample is a dict: t (seconds, required), memory, temp, power, util, clock, flags; a
    missing item gets the fixed value from defaults below (a synthetic idle sample). A value may
    be a number or a string such as "[N/A]". Timestamps are written in nvidia-smi's format.
    """
    defaults = {"memory": 1500, "temp": 50, "power": 20.0, "util": 0, "clock": 800, "flags": "0x48"}
    column = {
        "memory.used": "memory",
        "temperature.gpu": "temp",
        "power.draw": "power",
        "utilization.gpu": "util",
        "clocks.gr": "clock",
        "clocks_event_reasons.active": "flags",
    }
    sampler = cc.GpuSampler()
    sampler.fields = list(fields or cc.GpuSampler.FULL)
    for sample in samples:
        row = []
        for name in sampler.fields:
            if name == "timestamp":
                stamp = sample.get("stamp")
                if stamp is None:
                    moment = SAMPLER_T0 + datetime.timedelta(seconds=sample["t"])
                    stamp = moment.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
                row.append(stamp)
            else:
                row.append(str(sample.get(column[name], defaults[column[name]])))
        sampler.rows.append(row)
    return sampler


def loaded_run(flags_under_load: Sequence[str]) -> list[dict[str, Any]]:
    """一次测量的合成样本，每秒一个：5 个空闲样本，然后 1 + len(flags_under_load) 个负载样本，再
    3 个空闲样本。
    The synthetic samples of one measurement, one per second: 5 idle samples, then
    1 + len(flags_under_load) samples under load, then 3 idle samples.

    负载段的第一个样本（t = 5）是"区间里的第一个"，故意给它一个很低的时钟 1000 MHz：它要是被算进
    统计，时钟的 p05 就会被拉到 1500 以下。其余负载样本的时钟从 1500 MHz 起每个加 10。
    The first sample under load (t = 5) is "the first one inside the window" and gets a
    deliberately low clock of 1000 MHz: if it were counted, the p05 of the clock would be pulled
    below 1500. The other samples under load have clocks from 1500 MHz upwards in steps of 10.
    """
    samples: list[dict[str, Any]] = [{"t": float(t)} for t in range(5)]
    samples.append({"t": 5.0, "util": 30, "clock": 1000, "power": 40.0, "temp": 60})
    for k, flags in enumerate(flags_under_load):
        samples.append(
            {
                "t": 6.0 + k,
                "util": 60,
                "clock": 1500 + 10 * k,
                "power": 90.0,
                "temp": 70,
                "flags": flags,
                "memory": 2500,
            }
        )
    end = 6.0 + len(flags_under_load)
    samples.extend({"t": end + k, "flags": "0x49"} for k in range(3))
    return samples


def loaded_window(n_under_load: int) -> tuple[float, float]:
    """loaded_run() 那些样本的计时区间：从 t = 4.5 到最后一个负载样本之后 0.5 s。
    The timed window of the samples of loaded_run(): from t = 4.5 to 0.5 s after the last sample
    under load."""
    return sample_epoch(4.5), sample_epoch(5.5 + n_under_load)


class FakeState:
    """假的 State：只会回答势能。 / A fake State that knows its potential energy only."""

    def __init__(self, energy_kj_mol: float) -> None:
        """记下要报告的势能 (kJ/mol)。 / Remember the potential energy to report (kJ/mol)."""
        self.energy_kj_mol = energy_kj_mol

    def getPotentialEnergy(self) -> Any:  # noqa: N802  (OpenMM's method name)
        """带单位的势能，和 OpenMM 的 State 一样。
        The potential energy with its unit, as an OpenMM State gives it."""
        return self.energy_kj_mol * unit.kilojoule_per_mole


class FakeContext:
    """假的 Context：getState 不花时间，返回固定的势能。
    A fake Context: getState takes no time and returns a fixed potential energy."""

    def __init__(self, energy_kj_mol: float = -1000.0) -> None:
        """energy_kj_mol 是每次 getState 报告的势能。 / energy_kj_mol is what every getState reports."""
        self.energy_kj_mol = energy_kj_mol
        self.energy_reads = 0

    def getState(self, getEnergy: bool = False) -> FakeState:  # noqa: N802, N803
        """数一次读能量，返回假的 State。 / Count one energy read-out and return the fake State."""
        assert getEnergy
        self.energy_reads += 1
        return FakeState(self.energy_kj_mol)


class FakeIntegrator:
    """假的积分器：step(n) 让假时钟前进 call_s + n x step_s 秒，并记下每次调用的步数。
    A fake integrator: step(n) advances the fake clock by call_s + n x step_s seconds and records
    the step count of every call.

    call_s 是每次 step(n) 调用的固定开销，step_s 是每步的时间；step_s 可以是一个列表，这时第 k 次
    调用用第 k 项（用完之后重复最后一项），用来造"块与块不一样快"的情形。first_step_text 给了的话，
    第一次调用时把它写到文件描述符 2，模仿插件在第一次使用时的打印。
    call_s is the fixed cost of a step(n) call and step_s the time per step; step_s may be a list,
    in which case call k uses item k (the last item is repeated once they are used up), which
    produces blocks of different speeds. When first_step_text is given, the first call writes it
    to file descriptor 2, as the plugin prints at first use.
    """

    def __init__(
        self,
        clock: FakeClock,
        call_s: float = 0.0,
        step_s: float | Sequence[float] = 0.001,
        first_step_text: str = "",
    ) -> None:
        """见类的说明。 / See the class docstring."""
        self.clock = clock
        self.call_s = call_s
        self.step_s = [step_s] if isinstance(step_s, float) else list(step_s)
        self.first_step_text = first_step_text
        self.calls: list[int] = []

    def step(self, n: int) -> None:
        """ "走" n 步。 / "Take" n steps."""
        if not self.calls and self.first_step_text:
            os.write(2, self.first_step_text.encode("utf-8"))
        per_step = self.step_s[min(len(self.calls), len(self.step_s) - 1)]
        self.calls.append(n)
        self.clock.now += self.call_s + n * per_step


def fake_sim(integrator: FakeIntegrator, energy_kj_mol: float = -1000.0) -> Any:
    """把假的积分器和假的 Context 装成 time_md 要的那种对象（它只用 .integrator 和 .context）。
    Wrap a fake integrator and a fake Context into what time_md needs (it only uses .integrator
    and .context)."""
    return types.SimpleNamespace(integrator=integrator, context=FakeContext(energy_kj_mol))


# ==============================================================================================
# percentile
# ==============================================================================================
@pytest.mark.parametrize("q", [0.0, 5.0, 37.5, 50.0, 95.0, 100.0])
def test_percentile_matches_numpy(q: float) -> None:
    """percentile 和 numpy.percentile 的默认方法（线性插值）给出同一个数。
    percentile gives the number numpy.percentile's default method (linear interpolation) gives."""
    values = [3.2, 1.0, 9.5, 4.4, 4.4, 7.1, 0.3, 8.8]
    assert cc.percentile(values, q) == pytest.approx(float(np.percentile(values, q)), rel=1e-12)


def test_percentile_edge_cases() -> None:
    """空序列是 nan；单个值就是它自己；q 出界时抛出 ValueError。
    An empty sequence gives nan; a single value gives itself; q out of range raises ValueError."""
    assert math.isnan(cc.percentile([], 50.0))
    assert cc.percentile([4.2], 95.0) == 4.2
    with pytest.raises(ValueError):
        cc.percentile([1.0, 2.0], 101.0)


def test_p95_of_eight_blocks_lies_between_the_two_slowest() -> None:
    """8 个值的 p95 落在最大的两个值之间、离最大的更近：time_md 的说明里就是这么写的。
    The p95 of 8 values lies between the two largest and closer to the largest, which is what the
    docstring of time_md says."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert cc.percentile(values, 95.0) == pytest.approx(7.65)


# ==============================================================================================
# GpuSampler.summary / strip_trace
# ==============================================================================================
def test_summary_window_rule_skips_the_first_sample_inside_the_window() -> None:
    """区间规则：区间里的第一个样本不算"负载下"，统计只用它后面的样本。
    The window rule: the first sample inside the window is not "under load"; the statistics use
    the samples after it only."""
    flags = ["0x0"] * 9
    summary = sampler_with(loaded_run(flags)).summary(window=loaded_window(9))
    assert summary["samples"] == 18
    assert summary["samples_under_load"] == 9  # 区间里有 10 个 / 10 lie inside the window
    assert summary["timed_window_s"] == [4.5, 14.5]
    clocks = [1500.0 + 10 * k for k in range(9)]
    assert summary["clock_mhz_p50"] == pytest.approx(float(np.percentile(clocks, 50)))
    assert summary["clock_mhz_p05"] == pytest.approx(float(np.percentile(clocks, 5)))
    assert summary["clock_mhz_p05"] >= 1500.0  # 1000 MHz 的那个样本没有算进来 / not counted
    assert summary["clock_mhz_max"] == 1580.0
    assert summary["utilization_pct_p50"] == 60.0
    assert summary["temperature_c_p50"] == 70.0
    assert summary["temperature_c_max"] == 70.0
    assert summary["memory_used_mib_max"] == 2500.0


def test_summary_throttle_is_judged_at_face_value_as_a_fraction() -> None:
    """降频按原样判断：负载下 9 个样本里 3 个带 0x8，比例 1/3，throttled 为 True；空闲时的 0x48 /
    0x49 不再被减掉。
    Throttling is judged at face value: 3 of the 9 samples under load carry 0x8, the fraction is
    1/3 and throttled is True; the 0x48 / 0x49 of the idle samples is no longer subtracted."""
    flags = ["0x8", "0x8", "0x8"] + ["0x0"] * 6
    summary = sampler_with(loaded_run(flags)).summary(window=loaded_window(9))
    assert summary["throttle_fraction_under_load"] == pytest.approx(3 / 9)
    assert summary["throttled"] is True
    assert summary["throttle_flags_under_load_hex"] == "0x8"
    assert summary["throttle_flags_idle_hex"] == "0x49"


def test_summary_throttle_bit_at_idle_and_under_load_is_reported() -> None:
    """旧规则的一个反例：负载下的标志字带着降频位，而空闲时的标志字里也有同一位（这个合成的例子用
    0x108 和 0x49）。旧规则减去空闲基线后得到 False；现在是 True，比例 1.0。
    A counter-example to the old rule: the flag word under load carries a throttle bit that the
    idle flag word carries as well (0x108 and 0x49 in this synthetic case). The old rule
    subtracted the idle baseline and said False; now it is True with a fraction of 1.0."""
    samples = loaded_run(["0x108"] * 6)
    for sample in samples:
        sample.setdefault("flags", "0x49")
        if sample.get("util") == 60:
            sample["clock"] = 1500
    summary = sampler_with(samples).summary(window=loaded_window(6))
    assert summary["throttle_flags_under_load_hex"] == "0x108"
    assert summary["throttle_flags_idle_hex"] == "0x49"
    assert summary["throttle_fraction_under_load"] == 1.0
    assert summary["throttled"] is True
    assert summary["clock_mhz_p50"] == 1500.0


def test_summary_a_single_stray_flag_does_not_make_a_measurement_throttled() -> None:
    """12 个负载样本里只有 1 个带降频标志：比例 1/12，低于 THROTTLE_FRACTION，throttled 为 False。
    One of 12 samples under load carries a throttle flag: the fraction is 1/12, below
    THROTTLE_FRACTION, and throttled is False."""
    flags = ["0x8"] + ["0x0"] * 11
    summary = sampler_with(loaded_run(flags)).summary(window=loaded_window(12))
    assert summary["throttle_fraction_under_load"] == pytest.approx(1 / 12)
    assert 1 / 12 < cc.GpuSampler.THROTTLE_FRACTION
    assert summary["throttled"] is False


def test_summary_bits_outside_the_mask_are_not_throttling() -> None:
    """0x1（idle）、0x2、0x10、0x100、0x400 都不在 THROTTLE_MASK 里：比例是 0，throttled 为 False。
    0x1 (idle), 0x2, 0x10, 0x100 and 0x400 are not in THROTTLE_MASK: the fraction is 0 and
    throttled is False."""
    summary = sampler_with(loaded_run(["0x513"] * 5)).summary(window=loaded_window(5))
    assert summary["throttle_fraction_under_load"] == 0.0
    assert summary["throttled"] is False
    assert summary["throttle_flags_under_load_hex"] == "0x513"


def test_summary_unreadable_flags_under_load_give_none() -> None:
    """负载下一个标志都读不出来：throttled 和比例都是 None（无法判断），不是 False。
    Not one flag can be read under load: throttled and the fraction are None (cannot tell), not
    False."""
    summary = sampler_with(loaded_run(["[N/A]"] * 5)).summary(window=loaded_window(5))
    assert summary["throttled"] is None
    assert summary["throttle_fraction_under_load"] is None
    assert summary["throttle_flags_under_load_hex"] == "0x0"


def test_summary_drops_implausible_power_readings() -> None:
    """高得不可能的功耗读数被丢弃并计数，不进功耗的百分位数，曲线里是 None。
    An impossibly high power reading is dropped and counted, stays out of the power percentiles
    and is None in the trace."""
    samples = loaded_run(["0x0"] * 9)
    samples[8]["power"] = 600.0  # 负载下的一个样本 / one of the samples under load
    samples[1]["power"] = 0.0  # 空闲时的一个 0 W 读数，同样不可信 / an idle 0 W, implausible too
    summary = sampler_with(samples).summary(window=loaded_window(9))
    assert summary["power_samples_dropped"] == 2
    assert summary["power_w_p50"] == 90.0
    assert summary["power_w_p95"] == 90.0
    assert summary["trace"]["power_w"][8] is None
    assert summary["trace"]["power_w"][1] is None
    assert summary["trace"]["power_w"][7] == 90.0


def test_summary_without_a_window_uses_the_utilisation_rule() -> None:
    """没有 window 时退回利用率规则：利用率 >= 50 % 的样本算负载下，不去掉第一个，也没有
    timed_window_s。
    Without a window the utilisation rule applies: the samples with a utilisation of at least
    50 % are under load, none is left out, and there is no timed_window_s."""
    summary = sampler_with(loaded_run(["0x8"] * 9)).summary()
    assert "timed_window_s" not in summary
    assert summary["samples_under_load"] == 9  # 利用率 30 % 的那个样本不够门槛 / the 30 % one fails
    assert summary["clock_mhz_max"] == 1580.0
    assert summary["throttle_fraction_under_load"] == 1.0
    assert summary["throttled"] is True


def test_summary_falls_back_when_a_timestamp_cannot_be_parsed() -> None:
    """给了 window 但有一个时间戳解析不了：整体退回利用率规则，而不是混用两种时间。
    A window is given but one timestamp cannot be parsed: the whole summary falls back to the
    utilisation rule instead of mixing two kinds of time."""
    samples = loaded_run(["0x0"] * 9)
    samples[3]["stamp"] = "not a timestamp"
    summary = sampler_with(samples).summary(window=loaded_window(9))
    assert "timed_window_s" not in summary
    assert summary["samples_under_load"] == 9


def test_summary_window_with_fewer_than_two_samples_gives_nan_not_a_number() -> None:
    """区间里只有一个样本：它被去掉，负载下一个样本也没有，统计量是 nan（write_json 写成 null）。
    Only one sample lies inside the window: it is left out, nothing is under load, and the
    statistics are nan (which write_json writes as null)."""
    summary = sampler_with(loaded_run(["0x0"] * 9)).summary(
        window=(sample_epoch(6.5), sample_epoch(7.5))
    )
    assert summary["samples_under_load"] == 0
    assert math.isnan(summary["clock_mhz_p50"])
    assert math.isnan(summary["clock_mhz_max"])
    assert summary["throttled"] is None


def test_summary_basic_fields_have_no_clock_or_throttle_keys() -> None:
    """驱动不认识时钟和标志这两个字段时（BASIC）：没有 clock_* 的键，throttled 是 None。
    When the driver does not know the clock and flag fields (BASIC): no clock_* keys, and
    throttled is None."""
    samples = loaded_run(["0x8"] * 9)
    summary = sampler_with(samples, fields=cc.GpuSampler.BASIC).summary(window=loaded_window(9))
    assert not [key for key in summary if key.startswith("clock_")]
    assert "throttle_fraction_under_load" not in summary
    assert summary["throttled"] is None
    assert summary["power_w_p50"] == 90.0


def test_summary_trace_is_thinned_to_trace_points() -> None:
    """样本多于 TRACE_POINTS 时曲线被均匀抽稀到正好 TRACE_POINTS 个点，首尾两个样本保留。
    With more samples than TRACE_POINTS the trace is thinned evenly to exactly TRACE_POINTS
    points, and the first and the last sample are kept."""
    samples = [{"t": 0.5 * k, "util": k % 100} for k in range(301)]
    trace = sampler_with(samples).summary()["trace"]
    assert set(trace) == {"t_s", "utilization_pct", "power_w", "temperature_c"}
    assert {len(values) for values in trace.values()} == {cc.GpuSampler.TRACE_POINTS}
    assert trace["t_s"][0] == 0.0
    assert trace["t_s"][-1] == 150.0
    assert trace["t_s"] == sorted(trace["t_s"])


def test_summary_of_an_empty_sampler_is_empty() -> None:
    """一个样本都没有（没有 nvidia-smi）：summary 是 {}。
    Not one sample (no nvidia-smi): the summary is {}."""
    assert cc.GpuSampler().summary() == {}
    assert cc.GpuSampler().summary(window=(0.0, 1.0)) == {}


def test_strip_trace_copies_and_leaves_the_original_alone() -> None:
    """strip_trace 返回不带 "trace" 的拷贝，传入的字典原样不动；{} 也能处理。
    strip_trace returns a copy without "trace" and leaves its argument untouched; {} works
    too."""
    summary = sampler_with(loaded_run(["0x0"] * 9)).summary(window=loaded_window(9))
    stripped = cc.strip_trace(summary)
    assert "trace" in summary
    assert "trace" not in stripped
    assert stripped == {key: value for key, value in summary.items() if key != "trace"}
    assert cc.strip_trace({}) == {}


# ==============================================================================================
# parse_convolution_selection
# ==============================================================================================
def test_parse_convolution_selection_reads_the_two_plugin_lines() -> None:
    """两行（格式和插件打印的一样，里面的值是为测试编的）原样读出来：三条路径的后端、setup_ms、
    插件自己的计时、网格、支撑、模式。
    The two lines (in the format the plugin prints; the values in them are made up for the test)
    are read as they are: the back end of the three paths, setup_ms, the plugin's own timings,
    mesh, support and mode."""
    text = "some other line\n%s\n%s\ntrailing line\n" % (MESH_LINE, SELECTION_LINE)
    assert cc.parse_convolution_selection(text) == {
        "potential": "cuFFT",
        "energy": "compact",
        "both": "compact",
        "setup_ms": 7.0,
        "compact_us": [3.0, 1.0, 2.0],
        "cufft_us": [2.0, 2.0, 3.0],
        "mesh": [48, 40, 36],
        "support": [5, 5, 5],
        "mode": "auto",
    }


@pytest.mark.parametrize(
    "text",
    ["", "no plugin line here\n", MESH_LINE + "\n", "[nv-plugin cupo] graph capture #1\n"],
)
def test_parse_convolution_selection_without_a_selection_line_is_none(text: str) -> None:
    """没有 "convolution selection" 行（包括只有 mesh 行的情况）时返回 None。
    None without a "convolution selection" line (a mesh line alone included)."""
    assert cc.parse_convolution_selection(text) is None


def test_parse_convolution_selection_takes_the_last_selection_and_its_mesh() -> None:
    """有两组时取最后一条 selection 行，以及它前面最近的那条 mesh 行。
    With two groups the last selection line is taken, together with the nearest mesh line before
    it."""
    first = SELECTION_LINE.replace("potential=cuFFT", "potential=compact")
    second_mesh = MESH_LINE.replace("mesh=48,40,36", "mesh=24,24,24")
    text = "\n".join(
        [MESH_LINE, first, second_mesh, SELECTION_LINE, MESH_LINE.replace("5,5,5", "9")]
    )
    parsed = cc.parse_convolution_selection(text)
    assert parsed is not None
    assert parsed["potential"] == "cuFFT"
    assert parsed["mesh"] == [24, 24, 24]
    assert parsed["support"] == [5, 5, 5]


def test_parse_convolution_selection_tolerates_missing_parts() -> None:
    """selection 行前面没有 mesh 行、或者行里缺项时，对应的值是 None，不抛异常。
    Without a mesh line before the selection line, or with items missing from the line, the
    values concerned are None and nothing is raised."""
    parsed = cc.parse_convolution_selection(
        "[nv-plugin cupo] convolution selection potential=compact both=cuFFT setup_ms=abc\n"
    )
    assert parsed == {
        "potential": "compact",
        "energy": None,
        "both": "cuFFT",
        "setup_ms": None,
        "compact_us": None,
        "cufft_us": None,
        "mesh": None,
        "support": None,
        "mode": None,
    }


# ==============================================================================================
# 安静检查 / the quiet check
# ==============================================================================================
def test_foreign_load_bursty_job_is_a_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """99 % 之后跟 10 %：旧规则判成安静，现在是负载；报告的是参与判断的读数里的最大值。
    99 % followed by 10 %: quiet by the old rule, a load now; the maxima of the judged readings
    are reported."""
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(5, 1000), (99, 3000), (10, 2800), (10, 2900)]))
    load = cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0)
    assert load == {
        "utilization_pct": 99.0,
        "memory_used_mib": 3000.0,
        "readings": [[5.0, 1000.0], [99.0, 3000.0], [10.0, 2800.0], [10.0, 2900.0]],
    }


def test_foreign_load_ignores_the_first_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """第一次读数不判：它可能是本进程刚释放的 Context 留下的尾巴。
    The first reading is not judged: it may be the tail of the Context this process has just
    released."""
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(99, 9000), (10, 1000), (3, 1000), (0, 1000)]))
    assert cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0) is None


def test_foreign_load_limit_is_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    """正好等于门槛不算负载，高出一点就算。
    A reading exactly at the limit is no load; one slightly above it is."""
    limit = cc.QUIET_GPU_UTILIZATION_PCT
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100), (limit, 100)]))
    assert cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0) is None
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100), (limit + 0.5, 100)]))
    assert cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0) is not None


@pytest.mark.parametrize(
    ("kwargs", "expected_times"),
    [
        ({}, [0.0, 1.0, 1.5, 2.0]),  # 默认：先隔 1.0 s，再各隔 0.5 s / defaults: 1.0 s, then 0.5 s
        ({"pause_s": 2.0}, [0.0, 2.0, 4.0, 6.0]),  # pause_s 比 settle_s 长时用 pause_s / the longer
        ({"settle_s": 0.0}, [0.0, 0.5, 1.0, 1.5]),
        ({"samples": 2}, [0.0, 1.0]),
    ],
)
def test_foreign_load_waits_before_the_first_judged_reading(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], expected_times: list[float]
) -> None:
    """第一次（不判的）读数之后至少隔 settle_s 才读第二次，之后各隔 pause_s：本进程刚释放的
    Context 留下的尾巴不能落进参与判断的读数。
    After the first (unjudged) reading at least settle_s pass before the second one, and pause_s
    between the later ones: the tail of the Context this process has just released must not fall
    into a judged reading."""
    clock = FakeClock().install(monkeypatch)
    times: list[float] = []

    def quiet(fields: Sequence[str]) -> list[list[str]]:
        """记下每次读数的时刻，回答"空闲"。 / Records when each reading is taken and answers "idle"."""
        times.append(clock.now)
        return [["0", "100"]]

    monkeypatch.setattr(cc, "nvidia_smi", quiet)
    assert cc.gpu_foreign_load(**kwargs) is None
    assert times == expected_times
    assert cc.QUIET_CHECK_SETTLE_S == 1.0


def test_foreign_load_takes_the_requested_number_of_readings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认读 QUIET_CHECK_SAMPLES 次；samples 小于 2 时按 2 次算，否则没有读数可判。
    QUIET_CHECK_SAMPLES readings by default; samples below 2 count as 2, otherwise no reading
    would be left to judge."""
    calls: list[int] = []
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100)], calls))
    assert cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0) is None
    assert len(calls) == cc.QUIET_CHECK_SAMPLES == 4
    calls.clear()
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100), (80, 100)], calls))
    assert cc.gpu_foreign_load(samples=1, pause_s=0.0, settle_s=0.0) is not None
    assert len(calls) == 2


@pytest.mark.parametrize(
    "readings",
    [[None], [(0, 100), None], [("[N/A]", 100)], [(0, 100), ("[N/A]", 100)], [("nan", 100)]],
)
def test_foreign_load_unavailable_is_not_quiet(
    monkeypatch: pytest.MonkeyPatch, readings: list[Any]
) -> None:
    """nvidia-smi 查不到、或者利用率读不出来：抛出 QuietCheckUnavailable，而不是返回 None（安静）。
    nvidia-smi cannot answer, or the utilisation cannot be read: QuietCheckUnavailable is raised
    instead of None (quiet) being returned."""
    FakeClock().install(monkeypatch)
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub(readings))
    with pytest.raises(cc.QuietCheckUnavailable):
        cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0)
    assert cc.gpu_quiet_state() == {"quiet": None, "foreign": None}


def test_foreign_load_a_load_already_seen_outranks_a_failed_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已经看到负载之后某一次读不出来：返回那个负载，而不是"无法判断"。
    A reading fails after a load was seen: that load is returned instead of "cannot tell"."""
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100), (70, 4000), None]))
    load = cc.gpu_foreign_load(pause_s=0.0, settle_s=0.0)
    assert load is not None
    assert load["utilization_pct"] == 70.0
    assert load["readings"] == [[0.0, 100.0], [70.0, 4000.0]]


def test_foreign_load_unreadable_memory_does_not_hide_a_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显存读不出来不影响判断：负载照报，显存是 None。
    Memory that cannot be read does not affect the verdict: the load is reported with a memory of
    None."""
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, "[N/A]"), (70, "[N/A]")]))
    load = cc.gpu_foreign_load(samples=2, pause_s=0.0, settle_s=0.0)
    assert load == {
        "utilization_pct": 70.0,
        "memory_used_mib": None,
        "readings": [[0.0, None], [70.0, None]],
    }


def test_gpu_quiet_state_reports_the_three_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    """安静、有负载、无法判断，三种结局各有各的值；出了意外的错也不抛异常。
    Quiet, load and cannot tell each have a value of their own; an unexpected error does not
    raise either."""
    FakeClock().install(monkeypatch)
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100)]))
    assert cc.gpu_quiet_state() == {"quiet": True, "foreign": None}
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(0, 100), (55, 2000), (0, 100), (0, 100)]))
    state = cc.gpu_quiet_state()
    assert state["quiet"] is False
    assert state["foreign"]["utilization_pct"] == 55.0

    def broken(fields: Sequence[str]) -> list[list[str]] | None:
        """一个会抛异常的 nvidia_smi。 / An nvidia_smi that raises."""
        raise OSError("nvidia-smi vanished")

    monkeypatch.setattr(cc, "nvidia_smi", broken)
    assert cc.gpu_quiet_state() == {"quiet": None, "foreign": None}


def test_wait_charges_the_time_waited_to_the_budget(
    monkeypatch: pytest.MonkeyPatch, quiet_ledger: None
) -> None:
    """GPU 忙到第 25 秒：等到它安静为止，等掉的时间从预算里扣；安静时的那次检查不扣。
    The GPU is busy until second 25: the function waits until it is quiet and charges the time
    waited to the budget; a check that finds the GPU quiet is not charged."""
    clock = FakeClock().install(monkeypatch)
    messages: list[tuple[str, str]] = []

    def busy_until_25(fields: Sequence[str]) -> list[list[str]]:
        """第 25 秒之前利用率 90 %，之后 0 %。 / 90 % utilisation before second 25, 0 % after."""
        return [["90" if clock.now < 25.0 else "0", "5000"]]

    monkeypatch.setattr(cc, "nvidia_smi", busy_until_25)
    cc.set_quiet_wait_budget(100.0)
    result = cc.wait_for_quiet_gpu(
        max_wait_s=60.0, poll_s=10.0, log=lambda zh, en: messages.append((zh, en))
    )
    assert result["quiet"] is True
    assert result["foreign"] is None
    # 一次检查用 2 s（1.0 + 0.5 + 0.5）。第一次检查在 2 s 结束；之后每轮睡 10 s 再检查 2 s。第二轮
    # 的检查从 24 s 开始：第一次读数（24 s，仍是 90 %）不判，后三次（25、25.5、26 s）都是 0 %，
    # 所以在 26 s 看到安静，一共等了 24 s。
    # One check takes 2 s (1.0 + 0.5 + 0.5). The first check ends at 2 s; every round then sleeps
    # 10 s and checks for 2 s. The check of the second round starts at 24 s: its first reading
    # (at 24 s, still 90 %) is not judged and the other three (at 25, 25.5 and 26 s) read 0 %, so
    # the GPU is found quiet at 26 s, after a wait of 24 s.
    assert result["waited_s"] == pytest.approx(24.0)
    assert result["budget_left_s"] == pytest.approx(76.0)
    assert cc.quiet_wait_budget_left() == pytest.approx(76.0)
    assert len(messages) == 1  # 开始等待时说一次 / one line when the wait begins
    assert "90" in messages[0][1] and "5000" in messages[0][1]

    quiet_again = cc.wait_for_quiet_gpu(max_wait_s=60.0, log=None)
    assert quiet_again["quiet"] is True
    assert quiet_again["waited_s"] == 0.0
    assert quiet_again["budget_left_s"] == pytest.approx(76.0)  # 没有再扣 / nothing more charged


def test_wait_stops_when_the_budget_is_used_up(
    monkeypatch: pytest.MonkeyPatch, quiet_ledger: None
) -> None:
    """GPU 一直忙：这一次最多等到预算用完；之后的调用只检查一次，不再等，并且只提示一次。
    The GPU stays busy: this call waits at most until the budget is used up; later calls check
    once without waiting, and say so once only."""
    clock = FakeClock().install(monkeypatch)
    calls: list[int] = []
    messages: list[str] = []
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(95, 7000)], calls))
    cc.set_quiet_wait_budget(40.0)

    first = cc.wait_for_quiet_gpu(
        max_wait_s=900.0, poll_s=10.0, log=lambda zh, en: messages.append(en)
    )
    assert first["quiet"] is False
    assert first["foreign"]["utilization_pct"] == 95.0
    assert first["waited_s"] >= 40.0  # 预算 40 s 全部用掉 / the whole budget of 40 s is spent
    assert first["waited_s"] < 40.0 + 10.0 + 2.0 + 1e-6  # 至多多出一轮 / one round over at most
    assert first["budget_left_s"] == 0.0
    assert cc.quiet_wait_budget_left() == 0.0

    calls.clear()
    before = clock.now
    second = cc.wait_for_quiet_gpu(
        max_wait_s=900.0, poll_s=10.0, log=lambda zh, en: messages.append(en)
    )
    assert second["quiet"] is False
    assert second["waited_s"] == 0.0
    assert second["budget_left_s"] == 0.0
    assert len(calls) == cc.QUIET_CHECK_SAMPLES  # 只检查了一次 / one check and no more
    assert clock.now - before == pytest.approx(2.0)

    cc.wait_for_quiet_gpu(max_wait_s=900.0, log=lambda zh, en: messages.append(en))
    assert len(messages) == 2  # 一条"开始等待"，一条"预算用完" / "waiting" and "budget used up"
    assert "used up" in messages[1]


def test_wait_with_zero_max_wait_checks_once(
    monkeypatch: pytest.MonkeyPatch, quiet_ledger: None
) -> None:
    """max_wait_s = 0（默认值）：检查一次就返回，不等，不扣预算，也不打印。
    max_wait_s = 0 (the default): one check, no waiting, nothing charged, nothing printed."""
    FakeClock().install(monkeypatch)
    calls: list[int] = []
    messages: list[str] = []
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([(95, 7000)], calls))
    result = cc.wait_for_quiet_gpu(log=lambda zh, en: messages.append(en))
    assert result["quiet"] is False
    assert result["waited_s"] == 0.0
    assert result["budget_left_s"] == cc.QUIET_WAIT_BUDGET_S
    assert len(calls) == cc.QUIET_CHECK_SAMPLES
    assert messages == []


def test_wait_does_not_wait_for_an_unavailable_check(
    monkeypatch: pytest.MonkeyPatch, quiet_ledger: None
) -> None:
    """nvidia-smi 查不到：等也没有用，立即返回 quiet=None，不扣预算；提示每个进程只打印一次。
    nvidia-smi cannot answer: waiting would not help, so quiet=None is returned at once and
    nothing is charged; the notice is printed once per process."""
    clock = FakeClock().install(monkeypatch)
    messages: list[str] = []
    monkeypatch.setattr(cc, "nvidia_smi", smi_stub([None]))
    for _ in range(3):
        result = cc.wait_for_quiet_gpu(max_wait_s=900.0, log=lambda zh, en: messages.append(en))
        assert result == {
            "quiet": None,
            "waited_s": 0.0,
            "foreign": None,
            "budget_left_s": cc.QUIET_WAIT_BUDGET_S,
        }
    assert clock.now == 0.0
    assert len(messages) == 1
    assert "not quiet" in messages[0]


def test_set_quiet_wait_budget_resets_and_clamps(quiet_ledger: None) -> None:
    """set_quiet_wait_budget 设定总预算并把已用时间清零；负数和 nan 按 0 算。
    set_quiet_wait_budget sets the total and resets the time spent; negative values and nan
    count as 0."""
    assert cc.quiet_wait_budget_left() == cc.QUIET_WAIT_BUDGET_S == 1800.0
    cc.set_quiet_wait_budget(12.5)
    assert cc.quiet_wait_budget_left() == 12.5
    cc._quiet_wait["spent_s"] = 20.0
    assert cc.quiet_wait_budget_left() == 0.0
    cc.set_quiet_wait_budget(7.0)
    assert cc.quiet_wait_budget_left() == 7.0
    for bad in (-3.0, float("nan")):
        cc.set_quiet_wait_budget(bad)
        assert cc.quiet_wait_budget_left() == 0.0


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (True, True, False),
        (False, True, True),
        (True, False, True),
        (False, False, True),
        (None, True, None),
        (True, None, None),
        (None, None, None),
        (
            False,
            None,
            True,
        ),  # 看到的负载压过"无法判断" / a load that was seen outranks "cannot tell"
        (None, False, True),
    ],
)
def test_disturbed_verdict_truth_table(
    before: bool | None, after: bool | None, expected: bool | None
) -> None:
    """disturbed_verdict 的全部九种组合。
    All nine combinations of disturbed_verdict."""
    verdict = cc.disturbed_verdict({"quiet": before, "waited_s": 0.0}, {"quiet": after})
    assert verdict is expected


def test_disturbed_verdict_treats_a_missing_check_as_cannot_tell() -> None:
    """没有做的检查（None，或者没有 quiet 键的字典）按"无法判断"算，绝不当成安静。
    A check that was not made (None, or a dict without the key quiet) counts as "cannot tell" and
    never as quiet."""
    assert cc.disturbed_verdict(None, {"quiet": True}) is None
    assert cc.disturbed_verdict({"quiet": True}, {}) is None
    assert cc.disturbed_verdict(None, {"quiet": False}) is True


# ==============================================================================================
# host_snapshot
# ==============================================================================================
def test_host_snapshot_ratio_refers_to_the_fastest_canary(monkeypatch: pytest.MonkeyPatch) -> None:
    """比值 = 这一次 / 本进程到目前为止最快的一次：第一次总是 1.0，变慢时大于 1，刷新最快记录时回到
    1.0。
    The ratio = this canary over the fastest of the process so far: 1.0 for the first, above 1
    when it gets slower, back to 1.0 when a new fastest is set."""
    durations = iter([30.0, 45.0, 20.0, 30.0])
    monkeypatch.setattr(cc, "_cpu_canary_ms", lambda: next(durations))
    monkeypatch.setitem(cc._host_state, "canary_min_ms", None)
    ratios = [cc.host_snapshot()["cpu_canary_ratio"] for _ in range(4)]
    assert ratios == [1.0, 1.5, 1.0, 1.5]
    assert ratios[1] > cc.CPU_CONTENTION_RATIO == 1.3


def test_cpu_canary_is_the_fastest_loop_of_a_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """一次读数 = 连续 CPU_CANARY_LOOPS 圈里最快的一圈：线程刚被唤醒时慢的头一两圈不算数，
    每一圈都慢（核真的被占着）才读出慢。
    One reading = the fastest of CPU_CANARY_LOOPS consecutive loops: the slow first loop or two
    of a thread that has just woken up do not count; the reading is slow only when every loop is
    (the core really is taken)."""
    assert cc.CPU_CANARY_LOOPS == 5
    woken = iter([41.0, 33.0, 28.5, 27.0, 27.2])
    monkeypatch.setattr(cc, "_cpu_canary_loop_ms", lambda: next(woken))
    assert cc._cpu_canary_ms() == 27.0
    assert next(woken, None) is None  # exactly CPU_CANARY_LOOPS loops were run
    contended = iter([39.5, 38.5, 40.1, 39.0, 38.9])
    monkeypatch.setattr(cc, "_cpu_canary_loop_ms", lambda: next(contended))
    assert cc._cpu_canary_ms() == 38.5


def test_host_snapshot_really_measures(monkeypatch: pytest.MonkeyPatch) -> None:
    """真的跑一遍循环：三个键都在，用时为正，比值不小于 1。
    One real run of the loop: the three keys are there, the duration is positive and the ratio is
    at least 1."""
    monkeypatch.setitem(cc._host_state, "canary_min_ms", None)
    snapshot = cc.host_snapshot()
    assert set(snapshot) == {"loadavg_1m", "cpu_canary_ms", "cpu_canary_ratio"}
    assert snapshot["cpu_canary_ms"] > 0.0
    assert snapshot["cpu_canary_ratio"] == 1.0
    assert cc.host_snapshot()["cpu_canary_ratio"] >= 1.0
    assert snapshot["loadavg_1m"] is None or snapshot["loadavg_1m"] >= 0.0


# ==============================================================================================
# write_json
# ==============================================================================================
def test_write_json_turns_non_finite_numbers_into_null(tmp_path: Path) -> None:
    """NaN 和 ±inf 写成 null（文件要给 JavaScript 读）；numpy 的数组和标量变成普通的 JSON 值；不留下
    .tmp 文件。
    NaN and +-inf are written as null (the file is read by JavaScript); numpy arrays and scalars
    become ordinary JSON values; no .tmp file is left behind."""
    path = tmp_path / "nested" / "result.json"
    cc.write_json(
        str(path),
        {
            "nan": float("nan"),
            "inf": float("inf"),
            "minus_inf": -math.inf,
            "array": np.array([1.0, np.nan, 3.0]),
            "scalar": np.float32(2.5),
            "count": np.int64(7),
            "flag": np.bool_(True),
            "nested": [{"value": float("nan")}, (1, 2)],
            "text": "中文 text",
        },
    )
    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    assert "中文" in raw  # 不转义非 ASCII 字符 / non-ASCII characters stay unescaped
    assert json.loads(raw) == {
        "nan": None,
        "inf": None,
        "minus_inf": None,
        "array": [1.0, None, 3.0],
        "scalar": 2.5,
        "count": 7,
        "flag": True,
        "nested": [{"value": None}, [1, 2]],
        "text": "中文 text",
    }
    assert not path.with_name(path.name + ".tmp").exists()


# ==============================================================================================
# capture_plugin_stderr
# ==============================================================================================
def leftover_capture_files() -> list[str]:
    """系统临时目录里本进程留下的截获文件；正常情况下应该一个都没有。
    The capture files this process left in the system's temporary directory; there should be
    none in the normal case."""
    pattern = os.path.join(tempfile.gettempdir(), "cupo_plugin_stderr_%d_*" % os.getpid())
    return glob.glob(pattern)


def test_capture_returns_text_written_to_fd_2_and_restores_it(capfd: pytest.CaptureFixture) -> None:
    """os.write(2, ...) 写的字（C 代码就是这样写 stderr 的）被截到；with 块结束后描述符 2 指回原处，
    文字原样回到 stderr，临时文件已经删除。
    Text written with os.write(2, ...) (the way C code writes to stderr) is captured; after the
    with block descriptor 2 points where it did before, the text is back on stderr unchanged,
    and the temporary file is gone."""
    before = os.fstat(2)
    with cc.capture_plugin_stderr() as captured:
        assert captured.active
        assert captured.text == ""  # 要等 with 块结束 / filled in when the block has ended
        inside = os.fstat(2)
        os.write(2, (MESH_LINE + "\n").encode("utf-8"))
        os.write(2, (SELECTION_LINE + "\n").encode("utf-8"))
        print("from python", file=sys.stderr)
    after = os.fstat(2)
    assert (inside.st_dev, inside.st_ino) != (before.st_dev, before.st_ino)
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
    assert captured.text.splitlines()[:2] == [MESH_LINE, SELECTION_LINE]
    assert cc.parse_convolution_selection(captured.text)["energy"] == "compact"
    written_back = capfd.readouterr().err
    assert MESH_LINE in written_back and SELECTION_LINE in written_back
    assert leftover_capture_files() == []


def test_capture_restores_the_descriptor_when_the_block_raises(
    capfd: pytest.CaptureFixture,
) -> None:
    """with 块里抛出异常：异常照常传出，描述符已经恢复，异常之前写的字也没有丢。
    The with block raises: the exception propagates as usual, the descriptor is restored, and
    what was written before the exception is not lost."""
    before = os.fstat(2)
    captured = None
    with pytest.raises(RuntimeError, match="boom"):
        with cc.capture_plugin_stderr() as captured:
            os.write(2, b"written before the failure\n")
            raise RuntimeError("boom")
    after = os.fstat(2)
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
    assert captured is not None
    assert captured.text == "written before the failure\n"
    assert "written before the failure" in capfd.readouterr().err
    assert leftover_capture_files() == []


def test_capture_falls_back_when_it_cannot_be_set_up(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    """截获建立不起来（这里让 os.dup 失败，就像描述符 2 已经关闭）：不抛异常，with 块照常执行，
    text 是 ""，输出直接到 stderr。
    The capture cannot be set up (os.dup is made to fail here, as it does when descriptor 2 is
    closed): nothing is raised, the with block runs as usual, text is "", and the output goes
    straight to stderr."""

    def no_dup(fd: int) -> int:
        """一个总是失败的 os.dup。 / An os.dup that always fails."""
        raise OSError(9, "Bad file descriptor")

    ran = []
    with monkeypatch.context() as patch:
        patch.setattr(cc.os, "dup", no_dup)
        with cc.capture_plugin_stderr() as captured:
            ran.append(True)
            os.write(2, b"straight to stderr\n")
    assert ran == [True]
    assert captured.active is False
    assert captured.text == ""
    assert "straight to stderr" in capfd.readouterr().err
    assert leftover_capture_files() == []


def test_capture_falls_back_when_no_temporary_file_can_be_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """建不了临时文件：同样退回"不截获"，已经复制出来的描述符被关掉，不泄漏。
    No temporary file can be created: the same fallback to "no capture", and the descriptor that
    was already duplicated is closed again and does not leak."""

    def no_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        """一个总是失败的 tempfile.mkstemp。 / A tempfile.mkstemp that always fails."""
        raise OSError(28, "No space left on device")

    before = os.fstat(2)
    open_before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    with monkeypatch.context() as patch:
        patch.setattr(cc.tempfile, "mkstemp", no_mkstemp)
        with cc.capture_plugin_stderr() as captured:
            pass
    after = os.fstat(2)
    assert captured.active is False and captured.text == ""
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
    if open_before is not None:
        assert len(os.listdir("/proc/self/fd")) == open_before


# ==============================================================================================
# time_md：假的 Sim，假的时钟 / time_md with a fake Sim and a fake clock
# ==============================================================================================
EXPECTED_TIME_MD_KEYS = {
    "blocks_ms_per_step",
    "blocks_ns_per_day",
    "ms_per_step",
    "ms_per_step_p95",
    "ns_per_day",
    "ns_per_day_last_block",
    "spread_pct",
    "stable",
    "finite",
    "block_steps",
    "n_blocks",
    "steps_timed",
    "timed_window_unix",
    "final_potential_kj_mol",
    "first_use_seconds",
    "warmup_seconds",
    "probe_ms_per_step",
    "calibration_block_seconds",
    "calibration_block_steps",
    "blocks_discarded",
    "plugin_convolution",
}


def test_time_md_sequence_and_keys(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    """默认设置下的完整顺序：第一步单独一次调用，然后预热、校准块、8 个计时块；键齐全，每个数都对。
    The whole sequence with the defaults: the first step as a call of its own, then the warm-up,
    the calibration block and 8 timed blocks; all keys present and every number right."""
    clock = FakeClock().install(monkeypatch)
    integrator = FakeIntegrator(
        clock, call_s=0.0, step_s=0.001, first_step_text=MESH_LINE + "\n" + SELECTION_LINE + "\n"
    )
    sim = fake_sim(integrator)
    timing = cc.time_md(sim, timestep_fs=4.0)
    assert set(timing) == EXPECTED_TIME_MD_KEYS
    # 第一步、499 步预热、3000 步校准块、8 个 3000 步的计时块；没有试跑。
    # The first step, 499 warm-up steps, a 3000-step calibration block and 8 timed blocks of 3000
    # steps; no probe.
    assert integrator.calls == [1, cc.WARMUP_STEPS - 1, 3000] + [3000] * 8
    assert sim.context.energy_reads == 2 + 1 + 8
    assert timing["n_blocks"] == cc.MIN_BLOCKS == cc.MAX_BLOCKS == 8
    assert timing["blocks_discarded"] == 1
    assert len(timing["blocks_ms_per_step"]) == len(timing["blocks_ns_per_day"]) == 8
    assert timing["block_steps"] == timing["calibration_block_steps"] == cc.BLOCK_STEPS == 3000
    assert timing["steps_timed"] == 24000
    assert timing["first_use_seconds"] == pytest.approx(0.001)
    assert timing["warmup_seconds"] == pytest.approx(0.499)
    assert timing["calibration_block_seconds"] == pytest.approx(3.0)
    assert timing["probe_ms_per_step"] is None
    assert timing["ms_per_step"] == pytest.approx(1.0)
    assert timing["ms_per_step_p95"] == pytest.approx(1.0)
    assert timing["ns_per_day"] == pytest.approx(345.6)  # 4 fs, 1 ms/step
    assert timing["ns_per_day_last_block"] == pytest.approx(345.6)
    assert timing["spread_pct"] == pytest.approx(0.0, abs=1e-9)
    assert timing["stable"] is True
    assert timing["finite"] is True
    assert timing["final_potential_kj_mol"] == -1000.0
    # 计时区间只包住 8 个计时块：24 s，从校准块结束（3.5 s）开始。
    # The timed window spans the 8 timed blocks only: 24 s, starting when the calibration block
    # has ended (at 3.5 s).
    start, end = timing["timed_window_unix"]
    assert end - start == pytest.approx(24.0)
    assert start - clock.time() + clock.now == pytest.approx(3.5)
    # 插件在第一步打印的两行被读了出来，并且原样回到了 stderr。
    # The two lines the plugin printed during the first step were parsed and are back on stderr.
    assert timing["plugin_convolution"]["potential"] == "cuFFT"
    assert timing["plugin_convolution"]["mesh"] == [48, 40, 36]
    assert SELECTION_LINE in capfd.readouterr().err


def test_time_md_rescales_the_block_from_the_calibration_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """每次调用有很大的固定开销时，试跑高估了每步耗时，定出的块太短；校准块发现了，把块再加长一次，
    而它自己不进统计。
    With a large fixed cost per call the probe overestimates the time per step and the block
    comes out too short; the calibration block notices, the block is lengthened once more, and
    the calibration block itself stays out of the statistics."""
    clock = FakeClock().install(monkeypatch)
    integrator = FakeIntegrator(clock, call_s=0.020, step_s=0.0001)
    timing = cc.time_md(
        fake_sim(integrator),
        warmup_steps=5,
        block_steps=10,
        min_blocks=2,
        max_blocks=2,
        min_block_seconds=0.1,
    )
    # 试跑 10 步用了 21 ms，即每步 2.1 ms，要 0.1 s 就得 48 步；48 步的校准块其实只用了 24.8 ms，
    # 所以块长改成 ceil(48 x 0.1 / 0.0248) = 194 步。
    # The 10-step probe took 21 ms, i.e. 2.1 ms per step, which asks for 48 steps to fill 0.1 s;
    # the 48-step calibration block really took 24.8 ms, so the block becomes
    # ceil(48 x 0.1 / 0.0248) = 194 steps.
    assert integrator.calls == [1, 4, 10, 48, 194, 194]
    assert timing["probe_ms_per_step"] == pytest.approx(2.1)
    assert timing["calibration_block_steps"] == 48
    assert timing["calibration_block_seconds"] == pytest.approx(0.0248)
    assert timing["block_steps"] == 194
    assert timing["n_blocks"] == 2
    assert timing["blocks_discarded"] == 1
    assert timing["steps_timed"] == 388
    assert timing["blocks_ms_per_step"] == pytest.approx([39.4 / 194] * 2)
    assert timing["first_use_seconds"] == pytest.approx(0.0201)
    assert timing["warmup_seconds"] == pytest.approx(0.0204)
    assert timing["plugin_convolution"] is None


def test_time_md_keeps_the_block_when_the_calibration_block_is_long_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """没有固定开销时试跑估得准，校准块够长，块长保持试跑定的值；块长只增不减。
    Without a fixed cost the probe is accurate, the calibration block is long enough and the
    block keeps the length the probe chose; a block is never shortened."""
    clock = FakeClock().install(monkeypatch)
    # 每步 1/1024 s：这个数在二进制里是精确的，假时钟上的加减法没有舍入误差，ceil 的结果因此确定。
    # 1/1024 s per step: exact in binary, so the sums on the fake clock have no rounding error
    # and the result of ceil is certain.
    step_s = 1.0 / 1024.0
    integrator = FakeIntegrator(clock, call_s=0.0, step_s=step_s)
    timing = cc.time_md(
        fake_sim(integrator),
        warmup_steps=2,
        block_steps=20,
        min_blocks=2,
        max_blocks=2,
        min_block_seconds=0.05,
    )
    # 试跑估出每步 1000/1024 ms，0.05 s 要 ceil(51.2) = 52 步；52 步的校准块用了 50.8 ms，够长。
    # The probe gives 1000/1024 ms per step, so 0.05 s need ceil(51.2) = 52 steps; the 52-step
    # calibration block took 50.8 ms, which is long enough.
    assert integrator.calls == [1, 1, 20, 52, 52, 52]
    assert timing["probe_ms_per_step"] == 1000.0 / 1024.0
    assert timing["block_steps"] == timing["calibration_block_steps"] == 52
    long_enough = cc.time_md(
        fake_sim(FakeIntegrator(clock, step_s=step_s)),
        warmup_steps=2,
        block_steps=400,
        min_blocks=2,
        max_blocks=2,
        min_block_seconds=0.05,
    )
    assert long_enough["block_steps"] == 400


def test_time_md_stopping_rule_is_still_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """传 min_blocks < max_blocks 时停止规则照旧：至少 min_blocks 块，最后两块一致就停。
    With min_blocks < max_blocks the stopping rule works as before: at least min_blocks blocks,
    stop once the last two agree."""
    clock = FakeClock().install(monkeypatch)
    # 调用顺序：第一步、预热、校准块，然后是计时块 1.0、1.2、1.21 ms/step（后两块相差不到 5 %）。
    # Call order: first step, warm-up, calibration block, then timed blocks at 1.0, 1.2 and
    # 1.21 ms per step (the last two differ by less than 5 %).
    speeds = [0.001, 0.001, 0.001, 0.0010, 0.0012, 0.00121, 0.0030]
    integrator = FakeIntegrator(clock, step_s=speeds)
    timing = cc.time_md(
        fake_sim(integrator), warmup_steps=3, block_steps=100, min_blocks=2, max_blocks=6
    )
    assert timing["n_blocks"] == 3
    assert timing["stable"] is True
    assert timing["blocks_ms_per_step"] == pytest.approx([1.0, 1.2, 1.21])
    assert timing["ms_per_step"] == pytest.approx(1.2)
    assert timing["ns_per_day_last_block"] == pytest.approx(cc.ns_per_day(1.21, cc.TIMESTEP_FS))


def test_time_md_reports_unstable_blocks_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    """块与块一直对不上：跑满 max_blocks 块，返回 stable=False，不抛异常；spread_pct 如实报告。
    The blocks never agree: max_blocks blocks are run and the result has stable=False without an
    exception; spread_pct reports the scatter as it is."""
    clock = FakeClock().install(monkeypatch)
    speeds = [0.001, 0.001, 0.001, 0.001, 0.002, 0.001, 0.002]
    timing = cc.time_md(
        fake_sim(FakeIntegrator(clock, step_s=speeds)),
        warmup_steps=3,
        block_steps=100,
        min_blocks=2,
        max_blocks=4,
    )
    assert timing["n_blocks"] == 4
    assert timing["stable"] is False
    assert timing["spread_pct"] == pytest.approx(100.0 * (2.0 - 1.0) / 1.5)


def test_time_md_without_warmup_has_no_first_use_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """warmup_steps = 0：没有单独计时的第一步（None），预热 0 秒；校准块和计时块照常。
    warmup_steps = 0: no separately timed first step (None) and a warm-up of 0 seconds; the
    calibration block and the timed blocks run as usual."""
    clock = FakeClock().install(monkeypatch)
    integrator = FakeIntegrator(clock, step_s=0.001)
    timing = cc.time_md(
        fake_sim(integrator), warmup_steps=0, block_steps=10, min_blocks=2, max_blocks=2
    )
    assert integrator.calls == [10, 10, 10]
    assert timing["first_use_seconds"] is None
    assert timing["warmup_seconds"] == 0.0
    assert timing["plugin_convolution"] is None


def test_time_md_flags_a_non_finite_energy_and_reads_the_graph_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """结束时势能不是有限值：finite 为 False。积分器有整步 graph 的计数器时，把它们读出来。
    A final potential energy that is not finite gives finite False. When the integrator has the
    whole-step graph counters they are read."""
    clock = FakeClock().install(monkeypatch)
    integrator = FakeIntegrator(clock, step_s=0.001)
    integrator.getWholeStepGraphCaptureCount = lambda: 11  # type: ignore[attr-defined]
    integrator.getWholeStepGraphReplayCount = lambda: 2990  # type: ignore[attr-defined]
    timing = cc.time_md(
        fake_sim(integrator, energy_kj_mol=float("nan")),
        warmup_steps=2,
        block_steps=5,
        min_blocks=2,
        max_blocks=2,
    )
    assert timing["finite"] is False
    assert timing["wholeStepGraphCaptureCount"] == 11
    assert timing["wholeStepGraphReplayCount"] == 2990


def test_time_md_rejects_invalid_arguments() -> None:
    """block_steps 或 max_blocks 小于 1 时抛出 ValueError，一步也不走。
    block_steps or max_blocks below 1 raises ValueError before a single step is taken."""
    integrator = FakeIntegrator(FakeClock())
    for kwargs in ({"block_steps": 0}, {"max_blocks": 0}):
        with pytest.raises(ValueError):
            cc.time_md(fake_sim(integrator), **kwargs)
    assert integrator.calls == []


@pytest.mark.parametrize(
    ("block_steps", "block_seconds", "min_block_seconds", "expected"),
    [
        (48, 0.0248, 0.1, 194),  # 太短：ceil(48 x 0.1 / 0.0248) / too short
        (3000, 0.25, 2.0, 24000),  # 短得多的块：ceil(3000 x 2.0 / 0.25) / a far shorter block
        (100, 0.899, 1.0, 112),  # 刚好低于 0.9 x 1 s / just below 0.9 x 1 s
        (100, 0.9, 1.0, 100),  # 正好 0.9 x：不调整 / exactly 0.9 x: no adjustment
        (100, 0.5, 0.1, 100),  # 够长：只增不减 / long enough: never lowered
        (100, 0.01, 0.0, 100),  # 没有要求 / no requirement
        (100, 0.0, 0.1, 100),  # 用时为 0：不调整 / a duration of 0: no adjustment
    ],
)
def test_rescaled_block_steps(
    block_steps: int, block_seconds: float, min_block_seconds: float, expected: int
) -> None:
    """rescaled_block_steps 的规则：不到 0.9 x min_block_seconds 才加长，按比例向上取整。
    The rule of rescaled_block_steps: lengthen only below 0.9 x min_block_seconds, in proportion
    and rounded up."""
    assert cc.rescaled_block_steps(block_steps, block_seconds, min_block_seconds) == expected


# ==============================================================================================
# 真正的 OpenMM 对象：CPU 平台上的小水盒子 / real OpenMM objects: a small water box on the CPU platform
# ==============================================================================================
def cpu_only_plat() -> cc.Plat:
    """一个不用 GPU 的 Plat：有 CPU 平台就用它，否则用 Reference。
    A Plat that does not use the GPU: the CPU platform when it exists, Reference otherwise."""
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    name = "CPU" if "CPU" in names else "Reference"
    return cc.Plat(mm.Platform.getPlatformByName(name), {}, name, "cpu-default")


@pytest.fixture(scope="module")
def water() -> tuple[cc.StartState, cc.Plat]:
    """一个 2 nm 的 TIP3P 水盒子的起点（约 800 个原子），在 CPU 平台上最小化并走 20 步；整个模块
    共用一份。
    The start of a 2 nm TIP3P water box (about 800 atoms), minimised and run for 20 steps on the
    CPU platform; shared by the whole module.

    2 nm 是 PME 在 0.9 nm 截断下能用的小盒子（至少 2 x 截断）；它比插件要求的 2.7 nm 小，但这里只
    用原版 OpenMM。
    2 nm is a small box PME can take with a 0.9 nm cutoff (at least 2 x cutoff); it is smaller
    than the 2.7 nm the plugin requires, but only stock OpenMM is used here.
    """
    plat = cpu_only_plat()
    built = cc.build_water_box(2.0)
    start = cc.prepare_start(
        built,
        built.positions,
        plat,
        ensemble="nvt",
        equil_steps=20,
        minimize_iterations=50,
        log=None,
    )
    return start, plat


def test_time_md_on_a_real_openmm_context(water: tuple[cc.StartState, cc.Plat]) -> None:
    """在真正的 OpenMM Context（CPU 平台）上走一遍：键齐全，默认固定 8 块，校准块不进统计，势能
    有限；make_sim 的 notes 里 context_seconds 和旧键 setup_seconds 是同一个值。
    One pass on a real OpenMM Context (CPU platform): all keys present, a fixed 8 blocks by
    default, the calibration block out of the statistics, a finite potential energy; in the notes
    of make_sim context_seconds and the old key setup_seconds hold the same value."""
    start, plat = water
    sim = cc.make_sim(start, "off", plat, log=None)
    try:
        assert sim.notes["context_seconds"] == sim.notes["setup_seconds"] >= 0.0
        timing = cc.time_md(sim, warmup_steps=3, block_steps=2)
    finally:
        sim.close()
    assert set(timing) == EXPECTED_TIME_MD_KEYS
    assert timing["n_blocks"] == 8
    assert len(timing["blocks_ms_per_step"]) == 8
    assert timing["blocks_discarded"] == 1
    assert timing["block_steps"] == timing["calibration_block_steps"] == 2
    assert timing["steps_timed"] == 16
    assert timing["first_use_seconds"] > 0.0
    assert timing["warmup_seconds"] > 0.0
    assert timing["calibration_block_seconds"] > 0.0
    assert timing["probe_ms_per_step"] is None
    assert (
        timing["plugin_convolution"] is None
    )  # 原版 OpenMM 不打印这一行 / stock OpenMM prints none
    assert timing["finite"] is True
    assert all(value > 0.0 for value in timing["blocks_ms_per_step"])
    assert timing["ms_per_step"] == pytest.approx(float(np.median(timing["blocks_ms_per_step"])))
    assert timing["timed_window_unix"][0] <= timing["timed_window_unix"][1]


def test_time_md_min_block_seconds_on_a_real_openmm_context(
    water: tuple[cc.StartState, cc.Plat],
) -> None:
    """要求每块至少 0.05 s：有试跑的结果，块被加长，实际跑出来的块不比要求短太多。
    Asking for at least 0.05 s per block: the probe has a result, the block is lengthened, and
    the blocks really run are not much shorter than asked for."""
    start, plat = water
    sim = cc.make_sim(start, "off", plat, log=None)
    try:
        timing = cc.time_md(
            sim, warmup_steps=2, block_steps=1, min_blocks=2, max_blocks=2, min_block_seconds=0.05
        )
    finally:
        sim.close()
    assert timing["probe_ms_per_step"] > 0.0
    assert timing["block_steps"] >= timing["calibration_block_steps"] > 1
    assert timing["n_blocks"] == 2
    # 宽松的界限：机器上同时有别的任务，单块的用时会抖动。
    # A loose bound: other jobs run on the machine, and the duration of a single block jitters.
    block_seconds = [ms * timing["block_steps"] / 1000.0 for ms in timing["blocks_ms_per_step"]]
    assert max(block_seconds) > 0.02


def test_reference_single_point_on_the_reference_platform(
    water: tuple[cc.StartState, cc.Plat],
) -> None:
    """参考单点（Ewald 容差 1e-6）在 Reference 平台上算得出来；容差 5e-4 的同一个体系和它的相对力
    RMSE 是一个小的正数；自己和自己比是 0。
    The reference single point (Ewald tolerance 1e-6) can be computed on the Reference platform;
    the same System at a tolerance of 5e-4 differs from it by a small positive relative force
    RMSE; compared with itself the result is 0."""
    start, _plat = water
    reference_plat = cc.Plat(
        mm.Platform.getPlatformByName("Reference"), {}, "Reference", "cpu-default"
    )
    reference = cc.reference_single_point(start, reference_plat)
    assert reference is not None
    energy_ref, forces_ref = reference
    assert math.isfinite(energy_ref)
    assert forces_ref.shape == (start.n_atoms, 3)
    sim = cc.make_sim(start, "off", reference_plat, log=None)
    try:
        energy_off, forces_off = cc.energy_and_forces(sim)
    finally:
        sim.close()
    rel = cc.force_rmse_rel(forces_off, forces_ref)
    assert 0.0 < rel < 1e-2
    assert abs(energy_off - energy_ref) / abs(energy_ref) < 1e-2
    assert cc.force_rmse_rel(forces_ref, forces_ref) == 0.0
    compared = cc.compare_energy_forces(energy_off, forces_off, energy_ref, forces_ref)
    assert compared["rel_force_rmse"] == rel


def test_reference_single_point_never_stops_a_run(
    water: tuple[cc.StartState, cc.Plat], capsys: pytest.CaptureFixture
) -> None:
    """参考算不成（这里给一份不是 XML 的 system_xml）：返回 None，打印一行中文和一行英文的原因，
    不抛异常。
    The reference cannot be computed (a system_xml that is not XML here): None is returned, one
    Chinese and one English line give the reason, and nothing is raised."""
    start, plat = water
    broken = cc.StartState(
        positions=start.positions,
        velocities=start.velocities,
        box=start.box,
        system_xml="this is not XML",
        n_atoms=start.n_atoms,
    )
    assert cc.reference_single_point(broken, plat) is None
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("[中] ") and lines[1].startswith("[EN] ")
    assert "1e-06" in lines[1]


def test_force_rmse_rel_definition() -> None:
    """force_rmse_rel 就是 sqrt(mean |f - f_ref|^2) / sqrt(mean |f_ref|^2)；参考力全为 0 时是 nan。
    force_rmse_rel is sqrt(mean |f - f_ref|^2) / sqrt(mean |f_ref|^2); nan for an all-zero
    reference."""
    f_ref = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    f = f_ref + np.array([[0.0, 0.3, 0.0], [0.0, 0.0, 0.4]])
    expected = math.sqrt((0.09 + 0.16) / 2.0) / math.sqrt((9.0 + 16.0) / 2.0)
    assert cc.force_rmse_rel(f, f_ref) == pytest.approx(expected)
    assert math.isnan(cc.force_rmse_rel(f, np.zeros_like(f_ref)))


# ==============================================================================================
# 出处：environment_report、reproduce_command、命令行选项
# provenance: environment_report, reproduce_command, command-line options
# ==============================================================================================
def test_reproduce_command_quotes_for_the_shell() -> None:
    """重跑命令经过 in_env.sh，带空格和特殊字符的参数加了引号：用 shlex.split 能原样拆回来。
    The reproduce command goes through in_env.sh, and arguments with blanks or special characters
    are quoted: shlex.split gives them back unchanged."""
    options = ["--repeats", "4", "--out", "my results/run 1", "--systems", "water:3.2", "it's"]
    command = cc.reproduce_command("demo2_md_on_off.py", options)
    assert command.startswith("bash in_env.sh python demo2_md_on_off.py --repeats 4 --out ")
    assert "'my results/run 1'" in command
    assert shlex.split(command) == ["bash", "in_env.sh", "python", "demo2_md_on_off.py", *options]
    # 不是字符串的项（数）先用 str() 转成文字。 / Items that are not strings (numbers) go through str().
    mixed: list[Any] = ["--seed", 2026, "--wait-quiet-s", 900.0]
    numbers = cc.reproduce_command("demo1_simple_md.py", mixed)
    assert numbers == "bash in_env.sh python demo1_simple_md.py --seed 2026 --wait-quiet-s 900.0"


def test_environment_report_records_provenance(
    monkeypatch: pytest.MonkeyPatch, quiet_ledger: None
) -> None:
    """环境报告里有出处的各项：带引号的命令行、源文件的指纹、时钟没有锁定、上限、OpenMM 的提交号、
    时区、负载和安静检查的参数；没有 nvidia-smi 时上限都是 None，不报错。
    The environment report carries the provenance items: the quoted command line, the
    fingerprints of the source files, the fact that the clocks are not locked, the limits, the
    commit of OpenMM, the UTC offset, the load and the parameters of the quiet check; without
    nvidia-smi the limits are all None and nothing fails."""
    monkeypatch.setattr(cc, "nvidia_smi", lambda fields: None)
    monkeypatch.setattr(sys, "argv", [str(PROJECT_DIR / "demo2_md_on_off.py"), "--out", "a b"])
    cc.set_quiet_wait_budget(600.0)
    report = cc.environment_report(
        types.SimpleNamespace(__version__="test"), cpu_only_plat(), False
    )
    assert report["command"] == shlex.join(sys.argv)
    assert shlex.split(report["command"])[-1] == "a b"
    code = report["code"]
    assert {"cupo_common.py", "cupo_alchemy.py", "plot_on_off.py", "demo2_md_on_off.py"} <= set(
        code
    )
    assert code["cupo_common.py"] == cc.file_fingerprint(str(PROJECT_DIR / "cupo_common.py"))
    for name in ("cupo_common.py", "demo2_md_on_off.py"):
        assert len(code[name]) == 16 and int(code[name], 16) >= 0
    assert report["gpu_clocks_locked"] is False
    assert report["gpu_limits"] == {
        "power_limit_w": None,
        "clock_max_graphics_mhz": None,
        "clock_max_memory_mhz": None,
    }
    assert report["gpu"] is None
    assert report["openmm_git_revision"] == mm.version.git_revision
    assert len(report["utc_offset"]) == 5 and report["utc_offset"][0] in "+-"
    assert report["loadavg_1m"] is None or report["loadavg_1m"] >= 0.0
    assert report["quiet_check"] == {
        "utilization_limit_pct": 15.0,
        "samples": 4,
        "pause_s": 0.5,
        "settle_s": 1.0,
        "wait_budget_s": 600.0,
    }
    json.dumps(report)  # 可以直接写进 JSON / fit for JSON as it is


def test_gpu_limits_reads_numbers_and_na(monkeypatch: pytest.MonkeyPatch) -> None:
    """gpu_limits 把数读成浮点数，"[N/A]" 和查询失败读成 None；三个字段各查一次。
    gpu_limits reads numbers as floats and "[N/A]" or a failed query as None; each of the three
    fields is queried on its own."""
    answers = {
        "power.limit": [["175.00"]],
        "clocks.max.graphics": [["[N/A]"]],
        "clocks.max.memory": None,
    }
    asked: list[list[str]] = []

    def fake(fields: Sequence[str]) -> list[list[str]] | None:
        """按字段名回答。 / Answers by field name."""
        asked.append(list(fields))
        return answers[fields[0]]

    monkeypatch.setattr(cc, "nvidia_smi", fake)
    assert cc.gpu_limits() == {
        "power_limit_w": 175.0,
        "clock_max_graphics_mhz": None,
        "clock_max_memory_mhz": None,
    }
    assert asked == [["power.limit"], ["clocks.max.graphics"], ["clocks.max.memory"]]


def test_file_fingerprint(tmp_path: Path) -> None:
    """指纹是 sha256 的前 16 个十六进制数字；内容变了指纹就变；读不了的文件是 None。
    The fingerprint is the first 16 hex digits of the sha256; it changes with the content; None
    for a file that cannot be read."""
    path = tmp_path / "code.py"
    path.write_bytes(b"print('a')\n")
    first = cc.file_fingerprint(str(path))
    # sha256(b"print('a')\n") 的前 16 位，用 hashlib 现算，不写死。
    # The first 16 digits of sha256(b"print('a')\n"), computed with hashlib rather than hard-coded.
    assert first == hashlib.sha256(b"print('a')\n").hexdigest()[:16]
    path.write_bytes(b"print('a')\r\n")  # 只是换行符不同 / only the line ending differs
    assert cc.file_fingerprint(str(path)) != first
    assert cc.file_fingerprint(str(tmp_path / "missing.py")) is None


def test_common_arguments_have_the_wait_options() -> None:
    """共用的命令行选项里有 --wait-quiet-s（默认 900）和 --max-total-wait-s（默认 1800）。
    The shared command-line options include --wait-quiet-s (900 by default) and
    --max-total-wait-s (1800 by default)."""
    parser = cc.add_common_arguments(argparse.ArgumentParser())
    defaults = parser.parse_args([])
    assert defaults.wait_quiet_s == 900.0
    assert defaults.max_total_wait_s == cc.QUIET_WAIT_BUDGET_S == 1800.0
    chosen = parser.parse_args(["--max-total-wait-s", "60", "--wait-quiet-s", "0"])
    assert chosen.max_total_wait_s == 60.0
    assert chosen.wait_quiet_s == 0.0


def test_ensure_utf8_console_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """流是 None、或者是没有 reconfigure 方法的对象时，ensure_utf8_console 什么也不做，不抛异常。
    With a stream that is None, or an object without a reconfigure method, ensure_utf8_console
    does nothing and does not raise."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", object())
    cc.ensure_utf8_console()


def test_ensure_utf8_console_reconfigures_real_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    """真正的文本流被改成 UTF-8、errors="replace"：按 cp1252 打开的流原本写不了中文，改过之后可以。
    A real text stream is switched to UTF-8 with errors="replace": a stream opened as cp1252
    cannot take Chinese text at first and can afterwards."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    with pytest.raises(UnicodeEncodeError):
        stream.write("中")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
    cc.ensure_utf8_console()
    assert sys.stdout.encoding.lower().replace("-", "") == "utf8"
    assert sys.stdout.errors == "replace"
    sys.stdout.write("中文 ok")
    sys.stdout.flush()
    assert raw.getvalue().decode("utf-8") == "中文 ok"


if __name__ == "__main__":
    # 直接运行本文件时，等同于在本目录下对它执行 pytest。
    # Running this file directly is the same as running pytest on it from this directory.
    raise SystemExit(pytest.main([__file__, "-q"]))
