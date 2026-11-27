#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_plot_on_off.py -- 四张图在各种形状的数据下都画得出来（不需要 GPU，不需要 OpenMM）
                             The four figures can be drawn from data of every shape (needs
                             neither a GPU nor OpenMM)
==============================================================================================

[中文]
为什么有这个测试
    出图是一次很长的 GPU 测量之后、没有人看着的最后一步。测量代码按数据契约 v2 / v3 写结果文件，
    plot_on_off.py 按同一份契约读。这个测试用"合成数据"把读的这一头单独检查一遍：数据是本文件里
    的几个函数按契约造出来的，不是测量结果。本文件里的每一个数（ns/day、秒、瓦、MHz、自由能、
    误差、坐标）都是编出来的，没有任何物理意义，也不是任何一次真实运行的结果或它的四舍五入
    （环境信息里写明了 SYNTHETIC）。

它检查什么
    1. 四个画图函数（plot_md / plot_fep / plot_binding / plot_validation）对一份小的合成数据：返回
       PNG 的路径，PNG、SVG、CSV 三个文件都在而且非空。
    2. 同样的检查，对：旧格式（v1）形状的数据、只有 OFF 的运行、带 "incomplete" 的 demo2 文件、
       stage 为 "sampling" 的 demo3 文件、缺一支或缺汇总的 demo3、空 dict。任何一种都不许抛异常。
    3. 标题是由数据算出来的：有运行不干净时标题里有 "flagged"；说明（notes，例如 clock_mismatch）
       不是标记，不让运行变成被标记的；带 "incomplete" 的文件标题里没有加速比；stage 不是 complete
       的 demo3 没有结论；分组时标题说的是基准集那一组。
    4. 盈亏平衡的四种情况都画得出来，标题跟着变；time_to_solution 的各段加起来等于实测的总时间。
    5. 结构子图：用已知 RMSD、RMSF 的合成帧检查最优叠合和周期性边界的处理。

它不检查什么
    图好不好看、标签有没有重叠：那要用眼睛看渲染出来的 PNG。

合成数据的生成函数（md_data / fep_data / binding_data / validation_files / frames_file）是带参数
的，别的脚本也可以导入它们来造更大的数据集（11 个体系、4 次重复 x 8 个计时块、11 个窗口）。为了
快，测试里把 plot_on_off.DPI 降到 50（只影响 PNG 的像素数，不影响排版的代码路径）。

[English]
Why this test exists
    The figure is the last step after a long GPU measurement, with nobody watching.
    The measurement code writes its result files to data contracts v2 / v3 and plot_on_off.py
    reads them to the same contracts. This test checks the reading end on its own with synthetic
    data: the data are built by the functions in this file to the contract and are not
    measurements. Every number in this file (ns/day, seconds, watts, MHz, free energies, errors,
    coordinates) is invented: it carries no physical meaning and is neither the result of any
    real run nor a rounded copy of one (the environment block says SYNTHETIC).

What it checks
    1. Each of the four figure functions (plot_md / plot_fep / plot_binding / plot_validation) on
       a small synthetic data set: the path of the PNG is returned, and the PNG, the SVG and the
       CSV exist and are not empty.
    2. The same for: data in the shape of the older format (v1), an OFF-only run, a demo2 file
       that carries "incomplete", a demo3 file whose stage is "sampling", a demo3 with a leg or
       the summary missing, and empty dicts. None of them may raise.
    3. The title is computed from the data: it contains "flagged" when a run is not clean; a note
       (notes, clock_mismatch for instance) is not a flag and does not turn a run into a flagged
       one; the title of a file with "incomplete" holds no speedup; a demo3 whose stage is not
       complete gets no finding; with groups the title speaks about the benchmark set.
    4. The four cases of the break-even can all be drawn, and the title follows; the segments of
       the time to solution add up to the measured total.
    5. The structural panels: optimal superposition and the handling of the periodic boundary
       are checked on synthetic frames of known RMSD and RMSF.

What it does not check
    Whether a figure looks right or labels overlap: that takes eyes on the rendered PNG.

The generators of the synthetic data (md_data / fep_data / binding_data / validation_files /
frames_file) take parameters, so that another script can import them and build a larger data
set (11 systems, 4 repeats of 8 timed blocks, 11 windows). For speed the tests lower
plot_on_off.DPI to 50 (that changes the pixel count of the PNG only, not the code path of the
layout).

运行 / run:
    bash in_env.sh python -m pytest tests/test_plot_on_off.py -q
"""

from __future__ import annotations

import base64
import copy
import csv
import json
import math
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so that
# the import works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import plot_on_off as po  # noqa: E402  (它在导入时选好 Agg 后端 / it selects the Agg backend)

Json = dict[str, Any]
TIMESTEP_FS = 4.0

# 名字, 说明, 原子数, OFF 的 ns/day (NVT, NPT), 加速比 (NVT, NPT)。这里的 ns/day 和加速比都是编出来的
# 整数，不是测量值，也不是任何测量值的四舍五入：它们只用来让图有东西可画。
# Name, description, atoms, OFF ns/day (NVT, NPT), speedup (NVT, NPT). The ns/day and the
# speedups here are invented round numbers: no measurement and no rounded copy of one. All they
# are for is giving the figures something to draw.
MD_SYSTEMS = (
    ("benzene_3.2nm", "benzene in TIP3P water, 3.2 nm box", 3183, (1000.0, 900.0), (3.00, 2.50)),
    ("water_4.5nm", "TIP3P water, 4.5 nm box", 8808, (800.0, 720.0), (2.80, 2.40)),
    ("dhfr", "DHFR in TIP3P water (JAC benchmark)", 23558, (600.0, 540.0), (2.60, 2.30)),
    ("water_6.5nm", "TIP3P water, 6.5 nm box", 26922, (500.0, 450.0), (2.40, 2.20)),
    ("water_9.0nm", "TIP3P water, 9.0 nm box", 72249, (300.0, 270.0), (2.20, 2.10)),
)
# 测试里用的两个组名：一个"基准集"和参照体系（契约 v3 的 systems[i].group）。
# The two group names of the tests: a benchmark set and the reference systems (systems[i].group
# of contract v3).
BENCHMARK_GROUP = "SYNTHETIC benchmark set"
REFERENCE_GROUP = "reference"
# 合成数据里每条路径的 GPU 时钟（MHz）：一个编出来的整数，不是任何 GPU 的读数。
# The GPU clock (MHz) of every arm in the synthetic data: an invented round number, not the
# reading of any GPU.
CLOCK_MHZ = 1000.0


# ==============================================================================================
# 1. 合成数据：环境 / synthetic data: the environment block
# ==============================================================================================
def synthetic_environment(script: str) -> Json:
    """契约 A6 的 environment 块，每个会写进图脚注的字段都标着 SYNTHETIC。
    The environment block of contract A6; every field that reaches the footer of a figure says
    SYNTHETIC."""
    return {
        "date": "2026-11-26 03:14:15",
        "utc_offset": "+0800",
        "python": "3.12.16",
        "os": "Linux 6.6.87.2-microsoft-standard-WSL2 (x86_64)",
        "openmm": "8.4.0",
        "openmm_git_revision": "5e1fabc0ffee5e1fabc0ffee5e1fabc0ffee0000",
        "plugin": "nv_openmm_plugin 0.3.5 [SYNTHETIC DATA]",
        "simulated": False,
        "platform": "CUDA",
        "precision": "mixed",
        "gpu": {
            "name": "SYNTHETIC TEST DATA (no GPU was used, not a measurement)",
            "driver": "000.00",
            "memory_total_mib": 12000.0,
            "memory_used_mib": 420.0,
            "temperature_c": 55.0,
        },
        "cpu": "synthetic CPU",
        "wsl": True,
        "cuda_runtime": {
            "cudart": "13.4.92",
            "cufft": "12.4.0.43",
            "nvJitLink": "13.5.37",
            "nvrtc": "13.4.92",
        },
        "packages": {"numpy": "2.5.5", "openfe": "1.13.0", "pymbar": "4.2.0"},
        "env_vars": {"CUDA_CACHE_DISABLE": "1"},
        "command": "%s --synthetic" % script,
        "cuda_cache_disabled": True,
        "code": {
            "cupo_common.py": "0123456789abcdef",
            "cupo_alchemy.py": "89abcdef01234567",
            "plot_on_off.py": "fedcba9876543210",
            script: "1357924680acebdf",
        },
        "gpu_clocks_locked": False,
        "gpu_limits": {
            "power_limit_w": 115.0,
            "clock_max_graphics_mhz": 2520.0,
            "clock_max_memory_mhz": 7000.0,
        },
        "loadavg_1m": 0.21,
        "quiet_check": {
            "utilization_limit_pct": 15.0,
            "samples": 4,
            "pause_s": 0.5,
            "wait_budget_s": 1800.0,
        },
    }


def gpu_summary(rng: np.random.Generator, power_w: float, clock_mhz: float, trace: bool) -> Json:
    """GpuSampler.summary(window) 的形状（契约 A2）；trace 为真时带采样轨迹。功耗、时钟、温度、显存
    都是编出来的整数，不是任何 GPU 的读数。
    The shape of GpuSampler.summary(window) (contract A2); with trace the sampled trace is
    included. Power, clock, temperature and memory are invented round numbers and not the
    readings of any GPU."""
    summary: Json = {
        "samples": 40,
        "samples_under_load": 36,
        "memory_used_mib_max": 1000.0,
        "temperature_c_max": 50.0,
        "temperature_c_p50": 48.0,
        "power_w_p50": power_w,
        "power_w_p95": power_w + 3.0,
        "power_samples_dropped": 0,
        "utilization_pct_p50": 75.0,
        "clock_mhz_p50": clock_mhz,
        "clock_mhz_p05": clock_mhz - 90.0,
        "clock_mhz_max": clock_mhz + 180.0,
        "throttled": True,
        "throttle_fraction_under_load": 0.9,
        "throttle_flags_under_load_hex": "0x8",
        "throttle_flags_idle_hex": "0x1",
    }
    if trace:
        t_s = [0.5 * i for i in range(12)]
        summary["trace"] = {
            "t_s": t_s,
            "utilization_pct": [float(min(100.0, 20.0 * i)) for i in range(12)],
            "power_w": [float(30.0 + min(power_w - 30.0, 12.0 * i)) for i in range(12)],
            "temperature_c": [float(40.0 + rng.uniform(0.0, 1.0) + i) for i in range(12)],
        }
    return summary


# ==============================================================================================
# 2. 合成数据：demo2（契约 B） / synthetic data: demo2 (contract B)
# ==============================================================================================
def md_repeat(
    rng: np.random.Generator, level: float, blocks: int, arm: str, position: int, first_use: float
) -> Json:
    """一次重复（契约 B 的 REPEAT）：blocks 个计时块围绕 level（ns/day）。
    One repeat (REPEAT of contract B): blocks timed blocks around level (ns/day)."""
    centre = level * (1.0 + rng.normal(0.0, 0.004))
    values = [float(centre * (1.0 + rng.normal(0.0, 0.003))) for _ in range(blocks)]
    middle = statistics.median(values)
    power = 100.0 + rng.normal(0.0, 1.0) if arm == "off" else 96.0 + rng.normal(0.0, 1.0)
    quiet = {"quiet": True, "waited_s": 0.0, "foreign": None, "budget_left_s": 1800.0}
    return {
        "order_position": position,
        "blocks_ns_per_day": values,
        "block_steps": 3000 if arm == "off" else 12000,
        "n_blocks": blocks,
        "ns_per_day": middle,
        "spread_pct": 100.0 * (max(values) - min(values)) / middle,
        "stable": True,
        "finite": True,
        "disturbed": False,
        "gpu_quiet_check": {"before": quiet, "after": {"quiet": True, "foreign": None}},
        "host": {"loadavg_1m": 0.2, "cpu_canary_ms": 30.5, "cpu_canary_ratio": 1.02},
        "context_seconds": float(0.5 + rng.normal(0.0, 0.03)),
        "first_use_seconds": float(first_use * (1.0 + rng.normal(0.0, 0.05))),
        "warmup_seconds": 0.21,
        "probe_ms_per_step": TIMESTEP_FS * 86.4 / middle * 1.02,
        "calibration_block_seconds": 2.1,
        "timed_window_unix": [1795000000.0 + 30.0 * position, 1795000016.0 + 30.0 * position],
        "gpu": gpu_summary(rng, float(power), CLOCK_MHZ + rng.normal(0.0, 8.0), trace=False),
        "plugin_convolution": None
        if arm == "off"
        else {
            "potential": "cuFFT",
            "energy": "compact",
            "both": "compact",
            "setup_ms": 412.0,
            "mesh": [48, 40, 36],
            "support": [5, 5, 5],
            "mode": "autotune",
        },
    }


def md_arm(repeats: list[Json], arm: str, ensemble: str) -> Json:
    """把若干次重复汇总成一条路径（契约 B 的 ARM）：所有计时块合在一起取中位数，上下界是 min / max
    （少于 40 块）或 p05 / p95。
    Pool some repeats into one arm (ARM of contract B): the median of all timed blocks together,
    with min / max as bounds (fewer than 40 blocks) or p05 / p95."""
    pooled = [value for repeat in repeats for value in repeat["blocks_ns_per_day"]]
    few = len(pooled) < 40
    low = min(pooled) if few else float(np.percentile(pooled, 5))
    high = max(pooled) if few else float(np.percentile(pooled, 95))
    middle = statistics.median(pooled)
    per_watt = [r["ns_per_day"] / r["gpu"]["power_w_p50"] for r in repeats]
    typical = repeats[len(repeats) // 2]
    rng = np.random.default_rng(7)
    out: Json = {
        "ns_per_day": middle,
        "ns_per_day_low": low,
        "ns_per_day_high": high,
        "bounds_kind": "min-max" if few else "p05-p95",
        "ms_per_step": TIMESTEP_FS * 86.4 / middle,
        "n_blocks": len(pooled),
        "n_repeats": len(repeats),
        "blocks_ns_per_day": pooled,
        "ns_per_day_per_repeat": [r["ns_per_day"] for r in repeats],
        "repeats": repeats,
        "steps_timed": sum(r["block_steps"] * r["n_blocks"] for r in repeats),
        "stable": all(r["stable"] for r in repeats),
        "finite": all(r["finite"] for r in repeats),
        "disturbed_repeats": sum(1 for r in repeats if r["disturbed"] is True),
        "throttled_any": any(r["gpu"]["throttled"] for r in repeats),
        "gpu": dict(
            typical["gpu"],
            trace=gpu_summary(rng, typical["gpu"]["power_w_p50"], CLOCK_MHZ, trace=True)["trace"],
        ),
        "ns_per_day_per_gpu_board_watt": statistics.median(per_watt),
        "context_seconds": statistics.median(r["context_seconds"] for r in repeats),
        "first_use_seconds": statistics.median(r["first_use_seconds"] for r in repeats),
        "notes": {
            "engine": arm,
            "ensemble": ensemble,
            "timestep_fs": TIMESTEP_FS,
            "force": "openmm.NonbondedForce (PME)"
            if arm == "off"
            else "nv.NonbondedForce (C2 Prolate splitting)",
            "precision": "mixed",
            "context_seconds": typical["context_seconds"],
            "setup_seconds": typical["context_seconds"],
        },
        "plugin_convolution": typical["plugin_convolution"],
    }
    if arm == "on":
        out["wholeStepGraphReplayCount"] = out["steps_timed"]
    return out


def md_arm_flags(arm: Json) -> list[str]:
    """一条路径的标记（契约 B 的定义和阈值）。
    The flags of one arm (definitions and thresholds of contract B)."""
    flags = []
    repeats = arm["repeats"]
    if any(r["disturbed"] is True for r in repeats):
        flags.append("disturbed")
    if any(r["disturbed"] is None for r in repeats):
        flags.append("quiet_check_unavailable")
    if not arm["stable"]:
        flags.append("unstable")
    per = arm["ns_per_day_per_repeat"]
    if 100.0 * (max(per) - min(per)) / statistics.median(per) > 10.0:
        flags.append("repeats_disagree")
    if any(r["spread_pct"] > 10.0 for r in repeats):
        flags.append("noisy")
    if any(r["host"]["cpu_canary_ratio"] > 1.3 for r in repeats):
        flags.append("cpu_contention")
    if not arm["finite"]:
        flags.append("non_finite")
    return flags


def md_run(off: Json | None, on: Json | None) -> Json:
    """一个系综的一次运行（契约 B 的 runs[ensemble]）：加速比、包络、各次重复的比值、标记、说明、
    clean。两条路径的 GPU 时钟相差超过 5 % 时记一条说明 clock_mismatch；说明不是标记，不影响 clean。
    One run of one ensemble (runs[ensemble] of contract B): the speedup, its envelope, the ratio
    of every repeat, the flags, the notes and clean. GPU clocks of the two arms more than 5 %
    apart give the note clock_mismatch; a note is not a flag and has no effect on clean."""
    run: Json = {"flags": {"off": [], "on": [], "run": []}, "notes": []}
    for key, arm in (("off", off), ("on", on)):
        if arm is not None:
            run[key] = arm
            run["flags"][key] = md_arm_flags(arm)
    if off is None or on is None:
        run["flags"]["run"].append("missing_arm")
    else:
        run["speedup"] = on["ns_per_day"] / off["ns_per_day"]
        run["speedup_low"] = on["ns_per_day_low"] / off["ns_per_day_high"]
        run["speedup_high"] = on["ns_per_day_high"] / off["ns_per_day_low"]
        pairs = zip(off["ns_per_day_per_repeat"], on["ns_per_day_per_repeat"], strict=True)
        run["speedup_per_repeat"] = [b / a for a, b in pairs]
        run["speedup_per_repeat_min"] = min(run["speedup_per_repeat"])
        run["speedup_per_repeat_max"] = max(run["speedup_per_repeat"])
        ratio = on["gpu"]["clock_mhz_p50"] / off["gpu"]["clock_mhz_p50"]
        run["clock_ratio_on_over_off"] = ratio
        if abs(ratio - 1.0) > 0.05:
            run["notes"].append("clock_mismatch")
    run["clean"] = not any(run["flags"].values())
    return run


def md_refresh(data: Json) -> Json:
    """改过某次重复以后重新汇总：每条路径、每次运行、顶层的 summary（原地修改并返回 data）。
    Aggregate again after a repeat was edited: every arm, every run and the top-level summary
    (data is changed in place and returned)."""
    counts = {"n_requested": 0, "n_runs": 0, "n_clean": 0, "n_flagged": 0}
    for system in data["systems"]:
        counts["n_requested"] += len(system["runs"])
        for ensemble, run in system["runs"].items():
            arms = {
                key: md_arm(run[key]["repeats"], key, ensemble) if key in run else None
                for key in ("off", "on")
            }
            system["runs"][ensemble] = md_run(arms["off"], arms["on"])
            counts["n_runs"] += 1
            counts["n_clean" if system["runs"][ensemble]["clean"] else "n_flagged"] += 1
    data["summary"] = counts
    return data


def md_data(
    n_systems: int = 2,
    repeats: int = 2,
    blocks: int = 3,
    seed: int = 0,
    ensembles: tuple[str, ...] = ("nvt", "npt"),
    groups: tuple[str, ...] | None = None,
) -> Json:
    """一份 demo2 的结果（契约 B）：n_systems 个体系，每个系综（缺省 NVT 和 NPT）每条路径 repeats 次
    重复 x blocks 个计时块。groups 给出每个体系的组名（契约 v3 的 systems[i].group）；None 表示文件里
    没有分组。全部是合成数据。
    One demo2 result (contract B): n_systems systems, and for every ensemble (NVT and NPT by
    default) repeats repeats of blocks timed blocks per arm. groups names the group of every
    system (systems[i].group of contract v3); None stands for a file without groups. All of it
    synthetic."""
    rng = np.random.default_rng(seed)
    systems = []
    for number, (name, description, atoms, off_levels, speedups) in enumerate(
        MD_SYSTEMS[:n_systems]
    ):
        runs = {}
        for index, ensemble in ((("nvt", "npt").index(e), e) for e in ensembles):
            # 平衡的运行顺序 off,on,on,off：位置 0、3 是 OFF，1、2 是 ON（每 4 个一组）。
            # The balanced run order off,on,on,off: positions 0 and 3 are OFF, 1 and 2 are ON
            # (in groups of four).
            arms = {}
            for arm, level, first_use in (
                ("off", off_levels[index], 0.5),
                ("on", off_levels[index] * speedups[index], 4.0),
            ):
                slots = [k for k in range(2 * repeats) if (k % 4 in (0, 3)) == (arm == "off")]
                records = [
                    md_repeat(rng, level, blocks, arm, slots[r], first_use) for r in range(repeats)
                ]
                arms[arm] = md_arm(records, arm, ensemble)
            runs[ensemble] = md_run(arms["off"], arms["on"])
        wobble = float(1.0 + rng.normal(0.0, 0.03))
        systems.append(
            {
                "spec": name,
                **({"group": groups[number]} if groups else {}),
                "name": name,
                "description": description + " [synthetic]",
                "n_atoms": atoms,
                "start": {"ensemble": "npt", "equil_steps": 10000, "prepare_seconds": 8.0},
                "accuracy": {
                    "prolate": {
                        "rel_energy_diff": 2.0e-5 * wobble,
                        "rel_force_rmse": 5.0e-4 * wobble,
                    },
                    "pme": {"rel_energy_diff": -1.0e-6 * wobble, "rel_force_rmse": 1.0e-5 * wobble},
                    "reference": {
                        "description": "stock PME, Ewald tolerance 1e-6, double precision",
                        "off_rel_force_rmse": 2.0e-4 * wobble,
                        "on_prolate_rel_force_rmse": 7.0e-4 * wobble,
                        "on_pme_rel_force_rmse": 2.0e-4 * wobble,
                        "off_rel_energy_diff": 2.0e-6,
                        "on_prolate_rel_energy_diff": 2.0e-5,
                        "on_pme_rel_energy_diff": 2.0e-6,
                    },
                },
                "runs": runs,
            }
        )
    reproduce = (
        "bash in_env.sh python demo2_md_on_off.py --systems benzene:3.2,water:4.5 --ensembles "
        "nvt,npt --repeats %d --min-blocks %d --min-block-s 2 --wait-quiet-s 900 "
        "--max-total-wait-s 1800 --seed 2026 --precision mixed" % (repeats, blocks)
    )
    data: Json = {
        "kind": "md_on_off",
        "environment": synthetic_environment("demo2_md_on_off.py"),
        "settings": {
            "timestep_fs": TIMESTEP_FS,
            "cutoff_nm": 0.9,
            "ewald_tolerance": 0.0005,
            "hydrogen_mass_amu": 1.5,
            "temperature_k": 300.0,
            "repeats": repeats,
            "order": "off,on,on,off",
            "n_blocks": blocks,
            "min_blocks": blocks,
            "max_blocks": blocks,
            "min_block_seconds": 2.0,
            "wait_quiet_s": 900.0,
            "max_total_wait_s": 1800.0,
            "disturbed_retries": 2,
            "flag_thresholds": {
                "repeats_disagree_pct": 10.0,
                "noisy_spread_pct": 10.0,
                "cpu_contention_ratio": 1.3,
                "clock_mismatch_tolerance": 0.05,
            },
            "ensembles": list(ensembles),
            "quick": False,
            "reproduce": reproduce,
        },
        "systems": systems,
    }
    return md_refresh(data)


def md_v1(data: Json) -> Json:
    """把一份契约 v2 的 demo2 数据改写成旧格式（v1）的形状：p05 / p95、setup_seconds、
    ns_per_day_per_watt，没有 flags / clean / repeats / reference。
    A contract v2 demo2 data set rewritten into the shape of the older format (v1): p05 / p95,
    setup_seconds, ns_per_day_per_watt, and no flags / clean / repeats / reference."""
    old = copy.deepcopy(data)
    for name in ("code", "gpu_clocks_locked", "gpu_limits", "utc_offset", "quiet_check"):
        old["environment"].pop(name, None)
    old.pop("summary", None)
    for system in old["systems"]:
        system["accuracy"].pop("reference", None)
        system.pop("group", None)
        for run in system["runs"].values():
            for name in (
                "flags",
                "notes",
                "clean",
                "speedup_per_repeat",
                "clock_ratio_on_over_off",
            ):
                run.pop(name, None)
            for name in ("speedup_per_repeat_min", "speedup_per_repeat_max"):
                run.pop(name, None)
            for key in ("off", "on"):
                arm = run.get(key)
                if arm is None:
                    continue
                arm["ns_per_day_p05"] = arm.pop("ns_per_day_low")
                arm["ns_per_day_p95"] = arm.pop("ns_per_day_high")
                arm["ns_per_day_per_watt"] = arm.pop("ns_per_day_per_gpu_board_watt")
                arm["setup_seconds"] = arm.pop("context_seconds")
                for name in ("bounds_kind", "repeats", "first_use_seconds", "plugin_convolution"):
                    arm.pop(name, None)
    return old


# ==============================================================================================
# 3. 合成数据：demo3（契约 D） / synthetic data: demo3 (contract D)
# ==============================================================================================
def fep_window(
    rng: np.random.Generator, lam: float, arm: str, production_ps: float, first_use: float
) -> Json:
    """一个 lambda 窗口（契约 D 的 windows[i]）。setup_s 是建 Context、首次使用、换窗口、预热、
    第一遍能量扫描这几段之和；两条路径同样长的热身（thermal_warmup_s）单独记，不在 setup_s 里
    （demo3 的做法）。
    One lambda window (windows[i] of contract D). setup_s is the sum of its parts: Context
    creation, first use, the state switch, warm-up and the first energy sweep; the thermal
    warm-up of equal length in both arms (thermal_warmup_s) is recorded on its own and is not
    part of setup_s (as demo3 does it)."""
    speed = (800.0 if arm == "off" else 1400.0) * (1.0 + rng.normal(0.0, 0.018))
    n_samples = max(2, int(round(production_ps)))
    actual_ps = float(n_samples)
    dynamics = actual_ps / 1000.0 / speed * 86400.0
    sweep_ms = (4.0 if arm == "off" else 5.0) * (1.0 + rng.normal(0.0, 0.02))
    middle = TIMESTEP_FS * 86.4 / speed
    setup = {
        "context_s": float(0.9 + rng.normal(0.0, 0.04)),
        "first_use_s": float(first_use * (1.0 + rng.normal(0.0, 0.05))),
        "state_switch_s": 0.0,
        "warmup_s": 0.24 if arm == "off" else 0.11,
        "first_sweep_s": sweep_ms / 1000.0,
    }
    window: Json = {"lambda": lam, **setup, "setup_s": sum(setup.values())}
    window["thermal_warmup_s"] = 10.0
    window["contexts"] = "per-window"
    window.update(
        {
            "dynamics_s": dynamics,
            "energy_s": n_samples * sweep_ms / 1000.0,
            "n_samples": n_samples,
            "ns_per_day": speed,
            "energy_ms_per_sweep": sweep_ms,
            "dynamics_ms_per_step_p05": middle * 0.985,
            "dynamics_ms_per_step_p50": middle,
            "dynamics_ms_per_step_p95": middle * 1.03,
            "ns_per_day_p50": speed,
            "n_chunks": n_samples,
            "timed_window_unix": [1795000000.0, 1795000000.0 + dynamics],
            "finite": True,
            "disturbed": False,
            "attempts": 1,
            "plugin_convolution": None
            if arm == "off"
            else {"potential": "cuFFT", "energy": "cuFFT", "both": "compact", "setup_ms": 380.0},
            "host": {"loadavg_1m": 0.3, "cpu_canary_ms": 30.2, "cpu_canary_ratio": 1.01},
            "gpu": gpu_summary(rng, 60.0, CLOCK_MHZ, trace=False),
        }
    )
    if arm == "on":
        window.update(wholeStepGraphCaptureCount=0, wholeStepGraphReplayCount=0)
    return window


ONE_OFF_PARTS = ("context_s", "first_use_s", "first_sweep_s")
SETUP_PARTS = ("context_s", "first_use_s", "state_switch_s", "warmup_s", "first_sweep_s")


def fep_arm_summary(
    windows: list[Json], contexts: str | None = None, one_off: Json | None = None
) -> Json:
    """一条路径的窗口汇总（demo3 的 _arm_summary，契约 D）。contexts: "shared" 或 "per-window"
    （缺省取第一个窗口记录里的值）；one_off: shared 时那个 Context 的一次性开销的记录。
    The summary of the windows of one arm (_arm_summary of demo3, contract D). contexts: "shared"
    or "per-window" (the value in the first window record by default); one_off: with shared, the
    record of the one-off cost of the arm's Context."""
    mode = contexts or (windows[0].get("contexts") if windows else None) or "per-window"
    total = {name: sum(w[name] for w in windows) for name in ("setup_s", "dynamics_s", "energy_s")}
    thermal = sum(w["thermal_warmup_s"] for w in windows)
    sampling = total["dynamics_s"] + total["energy_s"]
    if mode == "shared":
        record = dict(one_off) if one_off else None
        wall_one_off = record["total_s"] if record else 0.0
        n_contexts, wall_setup = (1 if record else 0), wall_one_off + total["setup_s"]
    else:
        record = {part: statistics.fmean(w[part] for w in windows) for part in ONE_OFF_PARTS}
        record["total_s"] = sum(record[part] for part in ONE_OFF_PARTS)
        record["n_contexts"] = len(windows)
        record["kind"] = "mean over the Contexts of this arm: one per window"
        wall_one_off = sum(w[part] for w in windows for part in ONE_OFF_PARTS)
        n_contexts, wall_setup = len(windows), total["setup_s"]
    return {
        "windows": windows,
        "contexts": mode,
        "n_contexts": n_contexts,
        "one_off_s": record,
        "one_off_repeats": [],
        "wall_one_off_s": wall_one_off,
        "wall_setup_s": wall_setup,
        "wall_thermal_warmup_s": thermal,
        "wall_dynamics_s": total["dynamics_s"],
        "wall_energy_s": total["energy_s"],
        "wall_total_s": sampling,
        "wall_total_with_setup_s": wall_setup + sampling,
        "wall_time_to_solution_s": wall_setup + sampling + thermal,
        "disturbed_windows": sum(1 for w in windows if w["disturbed"] is True),
        "quiet_check_unavailable_windows": sum(1 for w in windows if w["disturbed"] is None),
        "ns_per_day_median": statistics.median(w["ns_per_day"] for w in windows),
        "ns_per_day_min": min(w["ns_per_day"] for w in windows),
        "ns_per_day_max": max(w["ns_per_day"] for w in windows),
        "clock_mhz_p50_median": statistics.median(w["gpu"]["clock_mhz_p50"] for w in windows),
        "temperature_c_p50_median": statistics.median(
            w["gpu"]["temperature_c_p50"] for w in windows
        ),
    }


def fep_mbar(rng: np.random.Generator, lambdas: list[float], dg: float, sigma: float) -> Json:
    """一条路径的 MBAR 结果的形状：dG、重叠矩阵、自由能曲线、收敛曲线。
    The shape of the MBAR results of one arm: dG, overlap matrix, profile and convergence."""
    n = len(lambdas)
    kernel = np.array([[math.exp(-((i - j) ** 2) / 1.4) for j in range(n)] for i in range(n)])
    overlap = kernel / kernel.sum(axis=1, keepdims=True)
    fractions = [0.1 * k for k in range(1, 11)]
    forward = [dg + 0.9 * (1.0 - f) ** 2 + rng.normal(0.0, 0.03) for f in fractions]
    reverse = [dg - 0.7 * (1.0 - f) ** 2 + rng.normal(0.0, 0.03) for f in fractions]
    forward[-1] = reverse[-1] = dg
    errors = [sigma / math.sqrt(f) for f in fractions]
    return {
        "n_samples_per_window": [500] * n,
        "dg_kcal_mol": dg,
        "ddg_kcal_mol": sigma,
        "min_neighbour_overlap": float(min(overlap[i, i + 1] for i in range(n - 1))),
        "overlap_matrix": overlap.round(5).tolist(),
        "free_energy_profile": [
            {
                "state": i,
                "lambda": lam,
                "dg_kcal_mol": dg * (lam**1.4),
                "ddg_kcal_mol": sigma * math.sqrt(lam),
            }
            for i, lam in enumerate(lambdas)
        ],
        "convergence": {
            "fraction": fractions,
            "forward_dg": forward,
            "forward_ddg": list(errors),
            "reverse_dg": reverse,
            "reverse_ddg": list(errors),
        },
        "statistical_inefficiency": [1.2] * n,
        "integrators": ["LangevinMiddleIntegrator"],
        "gpu_throttled": False,
    }


def fep_break_even(
    setup_off: float, setup_on: float, rate_off: float, rate_on: float
) -> tuple[float | None, str]:
    """两条路径总耗时相等时的窗口长度（盈亏平衡点）：(长度 ps 或 None, 四种情况之一)，和 demo3 的
    break_even 一样。
    The window length at which the two arms take the same total time (the break-even): (length in
    ps or None, one of the four cases), as break_even of demo3."""
    if rate_off > rate_on and setup_on > setup_off:
        return (setup_on - setup_off) / (rate_off - rate_on), "crossover"
    if setup_on <= setup_off and rate_on <= rate_off:
        return None, "on_always_ahead"
    if setup_on >= setup_off and rate_on >= rate_off:
        return None, "on_never_ahead"
    return (setup_on - setup_off) / (rate_off - rate_on), "reverse_crossover"


def fep_time_to_solution(off: Json, on: Json, used: list[int], ps: float, contexts: str) -> Json:
    """ "到拿到结果要等多久"（demo3 的 time_to_solution）：实测的总时间、它的线性模型
    wall(L) = one_off x (1 或 n) + n x (overhead + L x rate)，以及两种 Context 用法下各自的平衡点。
    Time to solution (time_to_solution of demo3): the measured totals, their linear model
    wall(L) = one_off x (1 or n) + n x (overhead + L x rate), and the break-even for each way of
    using Contexts."""
    n = len(used)
    out: Json = {
        "contexts": contexts,
        "n_windows": n,
        "production_ps_actual": ps,
        "one_off_s_off": None,
        "one_off_s_on": None,
        "one_off_parts_off": None,
        "one_off_parts_on": None,
        "per_window_overhead_s_off": None,
        "per_window_overhead_s_on": None,
        "sampling_s_per_ps_off": None,
        "sampling_s_per_ps_on": None,
        "measured": {"off_s": None, "on_s": None, "speedup": None},
        "break_even_ps_per_window": {"shared": None, "per_window": None},
        "break_even_reason": {"shared": None, "per_window": None},
        "model": (
            "wall(L) = one_off_s x (1 if shared else n_windows) + n_windows x "
            "(per_window_overhead_s + L x sampling_s_per_ps)"
        ),
        "includes": (
            "the one-off cost of the Context(s), the per-window overhead (state switch, warm-up, "
            "thermal warm-up, the untimed sweep), the dynamics and the energy sweeps of the "
            "windows used"
        ),
        "excludes": (
            "building the System, the equilibration on stock OpenMM, the Hamiltonian check, "
            "waiting for a quiet GPU, attempts that were discarded, Contexts that were rebuilt, "
            "and MBAR"
        ),
        "note": (
            "measured: this run, the windows used by the comparison. The break-evens are linear "
            "extrapolations from this one run, not measurements."
        ),
    }
    if n == 0 or not ps > 0.0:
        out["void_reason"] = "no usable window, or a window length that is not positive"
        return out
    numbers: Json = {}
    for arm, record in (("off", off), ("on", on)):
        windows = [record["windows"][i] for i in used]
        if contexts == "shared":
            parts = {part: record["one_off_s"][part] for part in ONE_OFF_PARTS}
            one_off = record["one_off_s"]["total_s"]
            overheads = [w["setup_s"] + w["thermal_warmup_s"] for w in windows]
        else:
            parts = {part: statistics.fmean(w[part] for w in windows) for part in ONE_OFF_PARTS}
            costs = [sum(w[part] for part in ONE_OFF_PARTS) for w in windows]
            one_off = statistics.fmean(costs)
            overheads = [
                w["setup_s"] + w["thermal_warmup_s"] - cost
                for w, cost in zip(windows, costs, strict=True)
            ]
        sampling = sum(w["dynamics_s"] + w["energy_s"] for w in windows)
        numbers[arm] = {"one_off": one_off, "overhead": sum(overheads) / n}
        numbers[arm]["rate"] = sampling / (n * ps)
        paid = one_off * (1 if contexts == "shared" else n) + sum(overheads) + sampling
        out["one_off_s_" + arm] = one_off
        out["one_off_parts_" + arm] = parts
        out["per_window_overhead_s_" + arm] = numbers[arm]["overhead"]
        out["sampling_s_per_ps_" + arm] = numbers[arm]["rate"]
        out["measured"][arm + "_s"] = paid
    out["measured"]["speedup"] = out["measured"]["off_s"] / out["measured"]["on_s"]
    for mode, share in (("shared", 1.0 / n), ("per_window", 1.0)):
        length, reason = fep_break_even(
            numbers["off"]["one_off"] * share + numbers["off"]["overhead"],
            numbers["on"]["one_off"] * share + numbers["on"]["overhead"],
            numbers["off"]["rate"],
            numbers["on"]["rate"],
        )
        out["break_even_reason"][mode] = reason
        if reason == "crossover":
            out["break_even_ps_per_window"][mode] = length
        elif reason == "reverse_crossover":
            out.setdefault("reverse_crossover_ps_per_window", {})[mode] = length
    return out


def fep_compare(data: Json) -> Json:
    """按契约 D 重新算 comparison（和 demo3 的 build_comparison 同样的算法）：只用两条路径都没受干扰、
    约化势都是有限数的窗口，按序号配对（原地修改并返回 data）。
    Build the comparison block again as contract D defines it (the algorithm of build_comparison
    in demo3): only from windows that are undisturbed and finite in both arms, paired by index
    (data is changed in place and returned)."""
    engines = data["engines"]
    if "off" not in engines or "on" not in engines:
        data.pop("comparison", None)
        return data
    off, on = engines["off"]["windows"], engines["on"]["windows"]
    mode = engines["on"].get("contexts") or "per-window"
    used, excluded = [], []
    for index in range(max(len(off), len(on))):
        reasons = []
        for arm, windows in (("off", off), ("on", on)):
            if index >= len(windows):
                reasons.append("%s: no such window" % arm)
                continue
            if windows[index]["disturbed"] is True:
                reasons.append("%s: disturbed" % arm)
            if windows[index]["finite"] is not True:
                reasons.append("%s: non-finite" % arm)
        if reasons:
            excluded.append({"index": index, "reason": "; ".join(reasons)})
        else:
            used.append(index)
    unknown = sum(1 for i in used if off[i]["disturbed"] is None or on[i]["disturbed"] is None)
    per_arm = (engines["on"].get("n_contexts") or 1) if mode == "shared" else len(on)
    c: Json = {
        "n_windows_used": len(used),
        "windows_used": used,
        "windows_excluded": excluded,
        "n_windows_quiet_check_unavailable": unknown,
        "dynamics_speedup": None,
        "dynamics_speedup_per_window": [],
        "dynamics_speedup_per_window_median": None,
        "dynamics_speedup_per_window_min": None,
        "dynamics_speedup_per_window_max": None,
        "energy_sweep_ratio_off_over_on": None,
        "total_speedup": None,
        "time_to_solution": None,
        "per_window_reading": {
            "source": "one_off" if mode == "shared" else "windows",
            "note": (
                "computed from the one-off cost measured once per arm (this run used shared "
                "Contexts): what each window would pay with a Context of its own"
                if mode == "shared"
                else "measured: this run built a Context for every window"
            ),
        },
        "setup_parts": list(SETUP_PARTS),
        "setup_s_per_window_off": None,
        "setup_s_per_window_on": None,
        "sampling_plus_setup_speedup": None,
        "total_speedup_including_setup": None,
        "excludes": (
            "equilibration, the Hamiltonian check and MBAR; also the equal thermal warm-up of "
            "both arms"
        ),
        "sampling_s_per_ps_off": None,
        "sampling_s_per_ps_on": None,
        "break_even_ps_per_window": None,
        "break_even_reason": None,
        "break_even_ps_total_one_context": None,
        "setup_conditions": {"cuda_cache_disabled": True, "contexts_per_arm": per_arm},
        "clock_ratio_on_over_off": None,
        "whole_step_graph_replays_on": sum(w.get("wholeStepGraphReplayCount", 0) for w in on),
        "plain_md_npt_speedup_reference": None,
        "plain_md_reference_rejected": "no demo2 result in the output directory",
    }
    dg = [engines[k].get("dg_kcal_mol") for k in ("off", "on")]
    sigma = [engines[k].get("ddg_kcal_mol") for k in ("off", "on")]
    if None not in dg and None not in sigma:
        c["dg_difference_kcal_mol"] = dg[1] - dg[0]
        c["dg_combined_sigma_kcal_mol"] = math.hypot(*sigma)
    data["comparison"] = c
    if not used:
        c["void_reason"] = (
            "no window is clean (not disturbed) and finite in both arms: all %d excluded"
            % len(excluded)
        )
        return data

    def total(windows: list[Json], *keys: str) -> float:
        """用到的窗口在这几项上的合计。 / The sum of these entries over the used windows."""
        return sum(windows[i][key] for i in used for key in keys)

    per = [off[i]["dynamics_s"] / on[i]["dynamics_s"] for i in used]
    ps = data["production_ps_actual"]
    sampling = "dynamics_s", "energy_s"
    c.update(
        {
            "dynamics_speedup": total(off, "dynamics_s") / total(on, "dynamics_s"),
            "dynamics_speedup_per_window": per,
            "dynamics_speedup_per_window_median": statistics.median(per),
            "dynamics_speedup_per_window_min": min(per),
            "dynamics_speedup_per_window_max": max(per),
            "energy_sweep_ratio_off_over_on": total(off, "energy_s") / total(on, "energy_s"),
            "total_speedup": total(off, *sampling) / total(on, *sampling),
        }
    )
    c["time_to_solution"] = fep_time_to_solution(engines["off"], engines["on"], used, ps, mode)
    for part in (*SETUP_PARTS, "thermal_warmup_s"):
        for arm, windows in (("off", off), ("on", on)):
            c["%s_median_%s" % (part, arm)] = statistics.median(windows[i][part] for i in used)
    # "每个窗口一个 Context" 的读法：shared 时换算成每个窗口都新建一个 Context 要付的启动。
    # The per-window reading: with shared, converted to what each window would pay with a Context
    # of its own.
    setup = {}
    for arm, windows in (("off", off), ("on", on)):
        if mode == "shared":
            record = engines[arm]["one_off_s"]
            for part in ONE_OFF_PARTS:
                c["%s_median_%s" % (part, arm)] = record[part]
            setup[arm] = record["total_s"] + total(windows, "warmup_s") / len(used)
        else:
            setup[arm] = total(windows, "setup_s") / len(used)
    rate = {k: total(w, *sampling) / (len(used) * ps) for k, w in (("off", off), ("on", on))}
    c["setup_s_per_window_off"], c["setup_s_per_window_on"] = setup["off"], setup["on"]
    c["sampling_plus_setup_speedup"] = (len(used) * setup["off"] + total(off, *sampling)) / (
        len(used) * setup["on"] + total(on, *sampling)
    )
    c["total_speedup_including_setup"] = c["sampling_plus_setup_speedup"]
    c["sampling_s_per_ps_off"], c["sampling_s_per_ps_on"] = rate["off"], rate["on"]
    length, reason = fep_break_even(setup["off"], setup["on"], rate["off"], rate["on"])
    c["break_even_reason"] = reason
    if reason == "crossover":
        c["break_even_ps_per_window"] = c["break_even_ps_total_one_context"] = length
    elif reason == "reverse_crossover":
        c["reverse_crossover_ps_per_window"] = length
    for key in ("clock_mhz_p50", "temperature_c_p50"):
        for arm, windows in (("off", off), ("on", on)):
            c["%s_median_%s" % (key, arm)] = statistics.median(windows[i]["gpu"][key] for i in used)
    c["clock_ratio_on_over_off"] = c["clock_mhz_p50_median_on"] / c["clock_mhz_p50_median_off"]
    return data


def fep_share_context(data: Json, one_off: dict[str, Json]) -> Json:
    """把一份"每个窗口一个 Context"的结果改成"每条路径共用一个 Context"的形状：窗口自己不付建 Context
    和首次使用的时间，改付一段编出来的"换窗口"时间；一次性的开销记在 engines[arm]["one_off_s"] 里
    （原地修改并返回 data）。
    A result with one Context per window turned into the shape of a run with one shared Context
    per arm: the windows pay neither Context creation nor first use but an invented time for the
    state switch, and the one-off cost is recorded in engines[arm]["one_off_s"] (data is changed
    in place and returned)."""
    for arm in ("off", "on"):
        windows = data["engines"][arm]["windows"]
        for window in windows:
            window.update(context_s=0.0, first_use_s=0.0, state_switch_s=0.012, contexts="shared")
            window["setup_s"] = sum(window[part] for part in SETUP_PARTS)
        record = dict(one_off[arm], total_s=sum(one_off[arm][part] for part in ONE_OFF_PARTS))
        data["engines"][arm].update(fep_arm_summary(windows, "shared", record))
    data["contexts"] = data["settings"]["contexts"] = "shared"
    return fep_compare(data)


def fep_data(
    n_windows: int = 3, production_ps: float = 20.0, seed: int = 0, first_use_on: float = 30.0
) -> Json:
    """一份完整的 demo3 结果（契约 D）：n_windows 个窗口，每个窗口采样 production_ps。全部是合成数据。
    One complete demo3 result (contract D): n_windows windows of production_ps each. All of it
    synthetic."""
    rng = np.random.default_rng(seed)
    lambdas = [round(i / (n_windows - 1), 4) for i in range(n_windows)]
    engines = {}
    for arm, first_use, dg, sigma in (
        ("off", 0.31, -3.62, 0.20),
        ("on", first_use_on, -3.55, 0.25),
    ):
        windows = [fep_window(rng, lam, arm, production_ps, first_use) for lam in lambdas]
        engines[arm] = {**fep_mbar(rng, lambdas, dg, sigma), **fep_arm_summary(windows)}
    reproduce = (
        "bash in_env.sh python demo3_fep_on_off.py --windows %d --prod-ps %g --sample-ps 1 "
        "--thermal-warmup-s 10 --wait-quiet-s 900 --max-total-wait-s 1800 --seed 2026"
        % (n_windows, production_ps)
    )
    # 哈密顿量检查：每个 lambda 状态上两种分裂的三个量，和它们的限值（都是编出来的数）。
    # The Hamiltonian check: the three quantities of both splittings at every lambda state, and
    # their limits (all of them invented numbers).
    check = [
        {
            "lambda": lam,
            "prolate": {
                "rel_energy_diff": 5.0e-8,
                "rel_force_rmse": 8.0e-6,
                "rel_force_diff_alchemical": 6.0e-6,
                "within_limits": True,
            },
            "pme": {
                "rel_energy_diff": -1.0e-5,
                "rel_force_rmse": 2.0e-4,
                "rel_force_diff_alchemical": 1.5e-4,
                "within_limits": True,
            },
        }
        for lam in lambdas
    ]
    limits = {
        "prolate": {
            "rel_energy_diff": 2.0e-4,
            "rel_force_rmse": 3.0e-3,
            "rel_force_diff_alchemical": 3.0e-3,
        },
        "pme": {
            "rel_energy_diff": 2.0e-5,
            "rel_force_rmse": 3.0e-4,
            "rel_force_diff_alchemical": 3.0e-4,
        },
    }
    data: Json = {
        "kind": "fep_on_off",
        "stage": "complete",
        "environment": synthetic_environment("demo3_fep_on_off.py"),
        "edge_id": "benzene_toluene",
        "leg": "solvent",
        "contexts": "per-window",
        "edge": "benzene -> toluene [synthetic]",
        "n_atoms": 3739,
        "n_windows": n_windows,
        "temperature_k": 298.15,
        "pressure_bar": 1.0,
        "timestep_fs": TIMESTEP_FS,
        "production_ps": production_ps,
        "production_ps_actual": float(max(2, int(round(production_ps)))),
        "sample_ps": 1.0,
        "equilibration_ps": 20.0,
        "lambdas": lambdas,
        "on_method": "prolate",
        "engines": engines,
        "hamiltonian_check": check,
        "hamiltonian_check_method": "prolate",
        "hamiltonian_check_ok": True,
        "hamiltonian_check_limits": limits,
        "hamiltonian_check_coordinates": {"window": n_windows // 2, "lambda": 0.5},
        "settings": {
            "thermal_warmup_s": 10.0,
            "contexts": "per-window",
            "seed": 2026,
            "reproduce": reproduce,
        },
        "ligand": {
            "atoms": [{"element": "C", "role": "core", "xyz_nm": [0.0, 0.0, 0.0]}],
            "bonds": [],
        },
    }
    return fep_compare(data)


def ligand_record(name: str, exp_dg: float, grown: bool) -> Json:
    """一个编出来的小配体（契约 v3 的 LIG）：一个六元芳香环加一个氮。grown 为假时氮上有一个 unique
    的氢，为真时那里是一个 unique 的甲基（一个碳和三个氢），所以这条边是"H 变成 CH3"。坐标是随手取的，
    不是任何真实分子的结构。
    A small invented ligand (LIG of contract v3): a six-membered aromatic ring and a nitrogen.
    Without grown the nitrogen carries one unique hydrogen; with grown a unique methyl group (a
    carbon and three hydrogens) sits there, so that the edge is "H becomes CH3". The coordinates
    are made up and are not the structure of any real molecule."""
    ring = [
        [1.0 + 0.14 * math.cos(k * math.pi / 3.0), 1.0 + 0.14 * math.sin(k * math.pi / 3.0), 1.0]
        for k in range(6)
    ]
    atoms = [{"element": "C", "role": "core", "xyz_nm": xyz} for xyz in ring]
    atoms.append({"element": "N", "role": "core", "xyz_nm": [1.28, 1.0, 1.0]})
    bonds = [[k, (k + 1) % 6, 1.5] for k in range(6)] + [[0, 6, 1.0]]
    if grown:
        atoms.append({"element": "C", "role": "unique", "xyz_nm": [1.36, 1.11, 1.0]})
        bonds.append([6, 7, 1.0])
        for k, (dx, dy, dz) in enumerate(
            ((0.10, 0.02, 0.0), (-0.02, 0.10, 0.02), (0.0, 0.03, -0.1))
        ):
            xyz = [1.36 + dx, 1.11 + dy, 1.0 + dz]
            atoms.append({"element": "H", "role": "unique", "xyz_nm": xyz})
            bonds.append([7, 8 + k, 1.0])
    else:
        atoms.append({"element": "H", "role": "unique", "xyz_nm": [1.33, 1.08, 1.0]})
        bonds.append([6, 7, 1.0])
    record = {"name": name, "exp_dg_kcal_mol": exp_dg, "smiles": "synthetic", "svg": None}
    return dict(record, atoms=atoms, bonds=bonds)


def binding_data(legs: dict[str, Json], experiment: float = -0.42) -> Json:
    """demo3 的结合自由能汇总（binding_summary 的形状），由两支的结果算出；实验值是合成的。
    The binding summary of demo3 (the shape of binding_summary), computed from the results of the
    two legs; the experimental value is synthetic."""
    names = ("complex", "solvent")
    engines: Json = {}
    for arm in ("off", "on"):
        records = [legs[leg]["engines"].get(arm) or {} for leg in names]
        if any(record.get("dg_kcal_mol") is None for record in records):
            continue
        bound, free = records
        engines[arm] = {
            "dg_complex_kcal_mol": bound["dg_kcal_mol"],
            "dg_complex_sigma": bound["ddg_kcal_mol"],
            "dg_solvent_kcal_mol": free["dg_kcal_mol"],
            "dg_solvent_sigma": free["ddg_kcal_mol"],
            "ddg_bind_kcal_mol": bound["dg_kcal_mol"] - free["dg_kcal_mol"],
            "ddg_bind_sigma": math.hypot(bound["ddg_kcal_mol"], free["ddg_kcal_mol"]),
        }
    c: Json = {
        "on_minus_off_kcal_mol": None,
        "on_minus_off_combined_sigma_kcal_mol": None,
        "on_minus_off_sigma": None,
        "wall_s_off": None,
        "wall_s_on": None,
        "time_to_solution_speedup": None,
        "time_to_solution_windows": {},
    }
    if "off" in engines and "on" in engines:
        difference = engines["on"]["ddg_bind_kcal_mol"] - engines["off"]["ddg_bind_kcal_mol"]
        sigma = math.hypot(engines["on"]["ddg_bind_sigma"], engines["off"]["ddg_bind_sigma"])
        c["on_minus_off_kcal_mol"] = difference
        c["on_minus_off_combined_sigma_kcal_mol"] = sigma
        c["on_minus_off_sigma"] = difference / sigma
    for arm, result in engines.items():
        gap = result["ddg_bind_kcal_mol"] - experiment
        c["%s_minus_experiment_kcal_mol" % arm] = gap
        c["%s_minus_experiment_sigma" % arm] = gap / result["ddg_bind_sigma"]
        c["wall_s_" + arm] = sum(
            legs[leg]["engines"][arm]["wall_time_to_solution_s"] for leg in names
        )
    measured = [legs[leg]["comparison"]["time_to_solution"]["measured"] for leg in names]
    c["time_to_solution_speedup"] = sum(m["off_s"] for m in measured) / sum(
        m["on_s"] for m in measured
    )
    for leg in names:
        comparison = legs[leg]["comparison"]
        c["time_to_solution_windows"][leg] = {
            "used": comparison["n_windows_used"],
            "excluded": len(comparison["windows_excluded"]),
        }
    source = "synthetic test data, not an experimental value"
    return {
        "kind": "fep_binding",
        "environment": synthetic_environment("demo3_fep_on_off.py"),
        "edge": {
            "target": "TARGET",
            "ligand_a": ligand_record("lig_a", -9.0, grown=False),
            "ligand_b": ligand_record("lig_b", -9.0 + experiment, grown=True),
            "mapping": {str(k): k for k in range(7)},
            "n_mapped": 7,
            "source": source,
            "protein_pdb": None,
        },
        "legs": {leg: "demo3_fep_%s.json" % leg for leg in names},
        "engines": engines,
        "experiment": {"ddg_bind_kcal_mol": experiment, "source": source},
        "comparison": c,
        "legs_differ_in": [],
        "reproduce": {leg: legs[leg]["settings"]["reproduce"] for leg in names},
        "windows": {
            leg: {
                "n_windows": legs[leg]["n_windows"],
                "production_ps_actual": legs[leg]["production_ps_actual"],
                "contexts": legs[leg]["contexts"],
            }
            for leg in names
        },
        "note": (
            "one edge with short windows: a comparison of ON with OFF and a plausibility check "
            "against experiment, not a converged prediction"
        ),
    }


def fep_unfinished(data: Json, on_windows: int = 2) -> Json:
    """把一份完整的结果改成"采样中途写下的文件"：stage 为 sampling，engines 为空，进度在
    engines_partial 里（OFF 全部窗口，ON 只有前 on_windows 个）。
    A complete result turned into a file written in the middle of sampling: stage sampling, an
    empty engines block, and the progress in engines_partial (all OFF windows, the first
    on_windows of ON)."""
    partial = copy.deepcopy(data)
    done = {"off": partial["engines"]["off"]["windows"], "on": partial["engines"]["on"]["windows"]}
    partial["engines_partial"] = {
        "off": fep_arm_summary(done["off"]),
        "on": fep_arm_summary(done["on"][:on_windows]),
    }
    partial["engines"] = {}
    partial["stage"] = "sampling"
    partial.pop("comparison", None)
    return partial


def fep_v1(data: Json) -> Json:
    """把一份契约 v2 的 demo3 数据改写成旧格式（v1）的形状：窗口里只有 setup_s，comparison 只有旧的
    那几个键。
    A contract v2 demo3 data set rewritten into the shape of the older format (v1): windows carry
    setup_s only, and comparison holds the older keys only."""
    old = copy.deepcopy(data)
    for name in ("production_ps_actual", "settings", "ligand", "edge_id", "leg", "contexts"):
        old.pop(name, None)
    for name in ("code", "gpu_clocks_locked", "gpu_limits", "utc_offset", "quiet_check"):
        old["environment"].pop(name, None)
    drop = (
        "context_s first_use_s state_switch_s warmup_s thermal_warmup_s first_sweep_s contexts "
        "dynamics_ms_per_step_p05 "
        "dynamics_ms_per_step_p50 dynamics_ms_per_step_p95 ns_per_day_p50 n_chunks finite "
        "timed_window_unix plugin_convolution host"
    ).split()
    for engine in old["engines"].values():
        for window in engine["windows"]:
            window["notes"] = {"setup_seconds": window["context_s"]}
            for name in drop:
                window.pop(name, None)
        newer = (
            "clock_mhz_p50_median temperature_c_p50_median contexts n_contexts one_off_s "
            "one_off_repeats wall_one_off_s wall_thermal_warmup_s wall_time_to_solution_s"
        ).split()
        for name in newer:
            engine.pop(name, None)
    keep = (
        "dynamics_speedup energy_sweep_ratio_off_over_on total_speedup "
        "whole_step_graph_replays_on setup_s_per_window_off setup_s_per_window_on "
        "break_even_ps_per_window total_speedup_including_setup sampling_s_per_ps_on "
        "sampling_s_per_ps_off dg_difference_kcal_mol dg_combined_sigma_kcal_mol"
    ).split()
    old["comparison"] = {k: v for k, v in old.get("comparison", {}).items() if k in keep}
    return old


# ==============================================================================================
# 4. 合成数据：demo1（契约 C） / synthetic data: demo1 (contract C)
# ==============================================================================================
def block_sem(values: np.ndarray, blocks: int = 5) -> float:
    """后半段 blocks 个块平均值的标准误（契约 C 的 sem_block）。
    The standard error of blocks block means over the second half (sem_block of contract C)."""
    half = values[len(values) // 2 :]
    means = [float(np.mean(chunk)) for chunk in np.array_split(half, blocks)]
    return float(np.std(means, ddof=1) / math.sqrt(blocks))


def validation_files(
    directory: Path, n: int = 40, arms: tuple[str, ...] = ("off", "on"), seed: int = 0
) -> Path:
    """在 directory 里写出 demo1 的 JSON（契约 C）和每条路径的 CSV（n 行），返回 JSON 的路径。
    Write the demo1 JSON (contract C) and the CSV of every arm (n rows) into directory and
    return the path of the JSON."""
    rng = np.random.default_rng(seed)
    results: Json = {}
    for arm in arms:
        time_ps = np.arange(1, n + 1, dtype=float)
        noise = np.zeros(n)
        for i in range(1, n):  # 相邻样本相关的噪声 / noise correlated between successive samples
            noise[i] = 0.6 * noise[i - 1] + rng.normal(0.0, 1.0)
        temperature = 300.0 + 4.0 * rng.normal(0.0, 1.0, n) + 0.3 * noise
        density = 0.95 + 0.0035 * noise / 1.25 + (0.0006 if arm == "on" else 0.0)
        potential = -42150.0 + 150.0 * rng.normal(0.0, 1.0, n) - 40.0 * noise
        volume = 30.0 * 0.95 / density
        rows = zip(time_ps, temperature, potential, volume, density, strict=True)
        with open(directory / ("demo1_%s.csv" % arm), "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["time_ps", "temperature_k", "potential_kj_mol", "volume_nm3", "density_g_ml"]
            )
            for row in rows:
                writer.writerow(["%.6f" % value for value in row])
        speed = (1000.0 if arm == "off" else 3000.0) * (1.0 + 0.012 * rng.normal(0.0, 1.0, n))
        steps = (TIMESTEP_FS * 86.4 / speed).tolist()
        result: Json = {
            "steps": n * 250,
            "wall_seconds": float(sum(steps) * 250 / 1000.0),
            "ns_per_day_including_reporting": float(np.mean(speed)),
            "ns_per_day_p50": float(np.percentile(speed, 50)),
            "ns_per_day_p05": float(np.percentile(speed, 5)),
            "ns_per_day_p95": float(np.percentile(speed, 95)),
            "interval_ms_per_step": steps,
            "timed_window_unix": [1795000000.0, 1795000020.0],
            "disturbed": False,
            "samples": n // 2,
            "gpu": gpu_summary(rng, 70.0, CLOCK_MHZ, trace=False),
            "csv": "demo1_%s.csv" % arm,
        }
        for name, values in (
            ("temperature_k", temperature),
            ("density_g_ml", density),
            ("potential_kj_mol", potential),
        ):
            half = values[n // 2 :]
            result[name] = {
                "mean": float(np.mean(half)),
                "sem_naive": float(np.std(half, ddof=1) / math.sqrt(len(half))),
                "sem_block": block_sem(values),
                "n_blocks": 5,
            }
        results[arm] = result
    data: Json = {
        "environment": synthetic_environment("demo1_simple_md.py"),
        "system": "benzene (OpenFF 2.2.1, am1bcc charges) in TIP3P water, 3.2 nm box [synthetic]",
        "n_atoms": 3183,
        "ensemble": "npt",
        "settings": {
            "ps": float(n),
            "report_ps": 1.0,
            "timestep_fs": TIMESTEP_FS,
            "reproduce": "bash in_env.sh python demo1_simple_md.py --ps %d --seed 2026" % n,
        },
        "results": results,
    }
    if len(results) == 2:
        comparison: Json = {
            "speed_ratio": results["on"]["ns_per_day_p50"] / results["off"]["ns_per_day_p50"],
            "speed_ratio_note": "one run per arm; demo2 is the benchmark",
        }
        for name, key, unit in (
            ("temperature", "temperature_k", "k"),
            ("density", "density_g_ml", "g_ml"),
        ):
            off, on = results["off"][key], results["on"][key]
            diff = on["mean"] - off["mean"]
            comparison["%s_diff_%s" % (name, unit)] = diff
            comparison["%s_diff_sigma" % name] = diff / math.hypot(
                off["sem_block"], on["sem_block"]
            )
        data["comparison"] = comparison
    path = directory / "demo1_simple_md.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def validation_v1(json_path: Path) -> Json:
    """读回 demo1 的 JSON 并改写成旧格式（v1）的形状：只有 sem_naive 和整段的平均速度。
    Read the demo1 JSON back and rewrite it into the shape of the older format (v1): sem_naive
    and the whole-run average speed only."""
    old = json.loads(json_path.read_text(encoding="utf-8"))
    old.pop("comparison", None)
    old["settings"].pop("reproduce", None)
    for result in old["results"].values():
        for name in ("ns_per_day_p50", "ns_per_day_p05", "ns_per_day_p95"):
            result.pop(name, None)
        for name in ("interval_ms_per_step", "timed_window_unix", "disturbed"):
            result.pop(name, None)
        for name in ("temperature_k", "density_g_ml", "potential_kj_mol"):
            result[name] = {"mean": result[name]["mean"], "sem_naive": result[name]["sem_naive"]}
    return old


def frames_file(
    directory: Path,
    n_frames: int = 12,
    n_residues: int = 24,
    wrap: bool = True,
    arms: tuple[str, ...] = ("off", "on"),
    seed: int = 0,
) -> Json:
    """在 directory 里写出 demo1_frames.json（契约 v3 的 schema 2），返回每条路径"应该算出来"的
    RMSD 和 RMSF（Å）：{"rmsd": {arm: [...]}, "rmsf": {arm: [...]}}。
    Write demo1_frames.json (schema 2 of contract v3) into directory and return the RMSD and RMSF
    (Å) that have to come out for each arm: {"rmsd": {arm: [...]}, "rmsf": {arm: [...]}}.

    合成的"蛋白"：n_residues 个 C-alpha 排成一条螺旋线，每个残基再带一个 CB（坐标是编出来的，不是任何
    真实结构）。第 k 帧 = 参照结构绕 C-alpha 的重心放大 (1 + eps_k) 倍，再随机旋转、平移。这样两个量
    都有解析值：最优叠合之后 RMSD_k = eps_k x 回转半径，RMSF_i = 原子 i 到重心的距离 x eps 的标准差。
    wrap 为真时分子被放在盒子边界上、坐标逐个原子卷回盒子里：读的一方必须沿着链把它接回去。
    The synthetic protein: n_residues C-alpha atoms on a helical line, each residue with a CB as
    well (made-up coordinates, not any real structure). Frame k is the reference structure scaled
    about the centroid of its C-alpha atoms by (1 + eps_k), then rotated at random and shifted.
    Both quantities are then known in closed form: after optimal superposition RMSD_k = eps_k x
    radius of gyration, and RMSF_i = the distance of atom i from the centroid x the standard
    deviation of eps. With wrap the molecule is put across the box boundary and every atom is
    wrapped into the box on its own, which the reader has to undo along the chain."""
    rng = np.random.default_rng(seed)
    k = np.arange(n_residues, dtype=float)
    ca = np.stack([0.23 * np.cos(1.745 * k), 0.23 * np.sin(1.745 * k), 0.15 * k], axis=1)
    centred = ca - ca.mean(axis=0)
    radius = np.linalg.norm(centred, axis=1)
    gyration = float(np.sqrt((radius**2).mean()))
    side = np.array([0.10, 0.05, 0.0])
    names, resid = [], []
    for index in range(n_residues):
        names += ["CA", "CB"]
        resid += [index + 1, index + 1]
    n_atoms = 2 * n_residues
    expected: Json = {"rmsd": {}, "rmsf": {}}
    records: Json = {}
    for number, arm in enumerate(arms):
        # 两条路径的放大系数不同（都是编出来的）：OFF 线性增长，ON 增长得快一些再回落。
        # The two arms are scaled differently (both invented): OFF grows linearly, ON grows
        # faster and comes back.
        steps = np.arange(n_frames) / max(1, n_frames - 1)
        eps = 0.05 * steps if number == 0 else 0.08 * np.sin(2.4 * steps)
        boxes = 6.0 + 0.01 * np.arange(n_frames)
        packed = np.zeros((n_frames, n_atoms, 3), dtype="<i2")
        for frame in range(n_frames):
            scaled = (1.0 + eps[frame]) * centred
            both = np.empty((n_atoms, 3))
            both[0::2], both[1::2] = scaled, scaled + side
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(rotation) < 0.0:
                rotation[:, 0] = -rotation[:, 0]
            centre = np.array([0.2, 0.5, 0.5]) * boxes[frame] if wrap else 0.5 * boxes[frame]
            placed = both @ rotation.T + centre + rng.normal(0.0, 0.05, 3)
            if wrap:
                placed = placed - boxes[frame] * np.floor(placed / boxes[frame])
            packed[frame] = np.round(placed / boxes[frame] * 32767.0).astype("<i2")
        records[arm] = {
            "n_frames": n_frames,
            "n_atoms": n_atoms,
            "time_ps": [float(2 * frame + 1) for frame in range(n_frames)],
            "box_nm": [[float(box)] * 3 for box in boxes],
            "encoding": "int16le-base64; coordinate = value / 32767 x box length [synthetic]",
            "xyz": base64.b64encode(packed.tobytes()).decode("ascii"),
        }
        expected["rmsd"][arm] = (10.0 * np.abs(eps - eps[0]) * gyration).tolist()
        expected["rmsf"][arm] = (10.0 * radius * float(np.std(eps))).tolist()
    frames = {
        "schema": 2,
        "selection": "non-water, non-ion heavy atoms [synthetic]",
        "atoms": {
            "element": ["C"] * n_atoms,
            "solute": [True] * n_atoms,
            "name": names,
            "resname": ["ALA"] * n_atoms,
            "resid": resid,
            "chain": ["A"] * n_atoms,
        },
        "bonds_solute": [[2 * i, 2 * i + 1] for i in range(n_residues)],
        "arms": records,
    }
    (directory / "demo1_frames.json").write_text(json.dumps(frames), encoding="utf-8")
    return expected


# ==============================================================================================
# 5. 测试 / the tests
# ==============================================================================================
@pytest.fixture(autouse=True)
def _fast_and_strict(monkeypatch: pytest.MonkeyPatch) -> Any:
    """每个测试都生效的两件事：画得快，并且任何一个子图画不出来都算失败。
    Two things that hold for every test: figures are drawn fast, and a single panel that could
    not be drawn fails the test.

    快：PNG 降到 50 dpi，SVG 里的文字不转成轮廓。严：plot_on_off 的 _panel 在子图出错时只打印
    traceback、把子图换成一句说明（出图是无人值守的最后一步，不能因为一个子图丢掉整张图）；测试里
    要把这种"悄悄的失败"抓出来。
    Fast: the PNG is lowered to 50 dpi and text in the SVG is not turned into outlines. Strict:
    when a panel fails, _panel of plot_on_off only prints the traceback and replaces the panel by
    a sentence (the figure is the unattended last step and must not be lost because of one
    panel); in a test such a quiet failure has to be caught."""
    monkeypatch.setattr(po, "DPI", 50)
    monkeypatch.setitem(po.RC, "svg.fonttype", "none")
    failures: list[str] = []
    monkeypatch.setattr(po.traceback, "print_exc", lambda: failures.append(traceback.format_exc()))
    yield
    assert not failures, "a panel could not be drawn:\n" + failures[0]


def assert_figure(returned: str, out_png: Path, theme: str = "light") -> None:
    """画图函数返回的是 PNG 的路径，PNG、SVG、CSV 都写出来了而且非空。CSV 的名字由 po._csv_path 给出：
    名字以 "_<主题>" 结尾的深色图和浅色图共用一个 CSV。
    The figure function returned the path of the PNG, and the PNG, the SVG and the CSV were
    written and are not empty. The name of the CSV is what po._csv_path gives: a dark figure whose
    name ends in "_<theme>" shares the CSV of the light one."""
    assert Path(returned) == out_png.resolve()
    table = Path(po._csv_path(str(out_png), theme))
    for written in (out_png, out_png.with_suffix(".svg"), table):
        assert written.is_file(), "%s was not written" % written.name
        assert written.stat().st_size > 0, "%s is empty" % written.name
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def marker_faces(ax: Any) -> list[str]:
    """一个坐标系里每个"带标记的点"的填充色（小写的十六进制）：空心的点填的是背景色。
    The fill colour (lower-case hex) of every marker drawn in an axes: a hollow marker is filled
    with the surface colour."""
    faces = []
    for line in ax.lines:
        if line.get_marker() in ("o", "D", "s") and len(line.get_xdata()) == 1:
            faces.append(po.matplotlib.colors.to_hex(line.get_markerfacecolor()))
    return faces


def write_json(directory: Path, name: str, data: Json) -> Path:
    """把 data 写成 directory/name 并返回路径（测试用"从磁盘读回来的文件"画图，和 demo 一样）。
    Write data as directory/name and return the path (the tests draw from a file read back from
    disk, as the demos do)."""
    path = directory / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def disturb_one_repeat(data: Json) -> Json:
    """把第一个体系 NVT 的 OFF 的第二次重复改成"受干扰、只有 40 % 的速度"，并重新汇总。
    Turn the second OFF repeat of the first system under NVT into a disturbed one at 40 % of the
    speed, and aggregate again."""
    repeat = data["systems"][0]["runs"]["nvt"]["off"]["repeats"][1]
    repeat["disturbed"] = True
    repeat["blocks_ns_per_day"] = [0.4 * value for value in repeat["blocks_ns_per_day"]]
    repeat["ns_per_day"] = statistics.median(repeat["blocks_ns_per_day"])
    return md_refresh(data)


def test_md_figure_from_contract_v2(tmp_path: Path) -> None:
    """demo2 的图：契约 v2 的小数据集；标题由数据算出，CSV 带契约 v2 的列。
    The demo2 figure from a small contract v2 data set; the title is computed from the data and
    the CSV carries the columns of contract v2."""
    data = md_data()
    path = write_json(tmp_path, "demo2_md_on_off.json", data)
    out = tmp_path / "md.png"
    assert_figure(po.plot_md(str(path), str(out)), out)
    title = po.md_headline(str(path))
    speedups = [run["speedup"] for s in data["systems"] for run in s["runs"].values()]
    span = "%s to %s" % (po._times(min(speedups)), po._times(max(speedups)))
    assert "%s faster than stock OpenMM" % span in title
    # 没有分组的文件：标题说全部体系，并且说明几次运行都是干净的。
    # A file without groups: the title speaks about all systems and says that every run is clean.
    assert "across 2 systems (NPT, NVT): all 4 runs clean" in title
    assert "flagged" not in title
    rows = list(csv.DictReader(out.with_suffix(".csv").open(encoding="utf-8")))
    assert len(rows) == 4 and {row["off_bounds_kind"] for row in rows} == {"min-max"}
    assert {row["group"] for row in rows} == {""} and {row["notes"] for row in rows} == {""}
    for column in (
        "speedup_per_repeat_min",
        "reference_off_rel_force_rmse",
        "on_first_use_seconds",
    ):
        assert all(float(row[column]) > 0.0 for row in rows), column


def test_fep_figure_from_contract_v2(tmp_path: Path) -> None:
    """demo3 的图：契约 v2 的小数据集；标题里有结论，数字来自 comparison 块。
    The demo3 figure from a small contract v2 data set; the title carries the finding, with the
    numbers of the comparison block."""
    data = fep_data()
    path = write_json(tmp_path, "demo3_fep_on_off.json", data)
    out = tmp_path / "fep.png"
    assert_figure(po.plot_fep(str(path), str(out)), out)
    title, lead = po.fep_headline(str(path)), po.fep_lead(str(path))
    stored = data["comparison"]
    solution = stored["time_to_solution"]
    assert solution["break_even_reason"]["per_window"] == "crossover"
    # 标题只有一个结论和它的限定：哪一支、窗口多长、实测的总时间之比（和子图里的大数字同样的
    # 小数位数）、ΔG 是否一致。次要的数在导语里，盈亏平衡点在那里被叫作外推。
    # The title holds one finding with its qualifier: which leg, how long its windows are, the
    # ratio of the measured totals (with the decimals of the large number in the panel) and
    # whether ΔG agrees. The secondary numbers are in the lead, where the break-even is called
    # an extrapolation.
    ratio = po._faster(solution["measured"]["speedup"])
    head = (
        "Solvent leg, 20 ps windows: set-up plus sampling finishes %s with cuPotential ON" % ratio
    )
    assert title.startswith(head) and "; ΔG agrees within 2σ" in title
    assert ratio.endswith("x slower")  # 合成数据就是这样编的 / the synthetic data are built so
    assert "Context costs" not in title and "break-even" not in title
    assert "an ON Context costs" in lead and "with one Context per window" in lead
    assert "(solvent leg)" in po._fep_subtitle(data) and " → " in po._fep_subtitle(data)
    length = solution["break_even_ps_per_window"]["per_window"]
    assert "break-even at %s ps per window (a linear extrapolation" % po._count(length) in lead
    comparison = po._fep_comparison(data)
    assert comparison["dynamics"] == pytest.approx(stored["dynamics_speedup"])
    assert comparison["with_setup"] == pytest.approx(solution["measured"]["speedup"])
    assert not comparison["derived"] and not comparison["tainted"]
    # 条按 time_to_solution 的模型画：每根条是那一路实测的总时间，按用户等待的顺序拆成一次性开销
    # 的三段、每个窗口的开销、benchmark 自己的热身（单独一段）、动力学和能量重算。
    # The bars follow the model of time_to_solution: each bar is the measured total of its arm,
    # split in the order the user waits for it into the three parts of the one-off cost, the
    # per-window overhead, the benchmark's own thermal warm-up (a segment of its own), the
    # dynamics and the energy re-evaluation.
    bars = po._tts_bars(po.THEMES["light"], comparison, po._fep_arms(data))
    for arm in ("off", "on"):
        names = [name for name, _, _ in bars[arm]]
        assert names == [
            "Context creation",
            "first use",
            "first sweep",
            "overhead",
            po.WARMUP_SEGMENT,
            "dynamics",
            "re-evaluation",
        ]
        total = sum(seconds for _, seconds, _ in bars[arm])
        assert total == pytest.approx(solution["measured"][arm + "_s"])
        once = sum(seconds for name, seconds, _ in bars[arm] if name in names[:3])
        # 每个窗口一个 Context：一次性开销每个窗口付一次。
        # One Context per window: the one-off cost is paid by every window.
        assert once == pytest.approx(solution["one_off_s_" + arm] * solution["n_windows"])
    # 模型给两种 Context 用法各一个结论：这次运行的用法和没有跑过的另一种。
    # The model has a verdict for each way of using Contexts: the mode of this run and the
    # other one, which was not run.
    model = comparison["model"]
    assert po._mode_verdict(model, "own").startswith("break-even at ")
    assert po._mode_verdict(model, "other").startswith("break-even at ")
    assert model["break_even"]["other"] < model["break_even"]["own"]
    text = out.with_suffix(".csv").read_text(encoding="utf-8")
    assert "time_to_solution_measured_speedup" in text and "bar_thermal_warmup_s" in text
    assert "time_to_solution_segment" in text and po.WARMUP_SEGMENT in text
    # 没有 time_to_solution 的文件（契约 v2 原来的样子）：用 comparison 里"每个窗口"的那几个数。
    # A file without time_to_solution (contract v2 as it was written): the per-window numbers of
    # the comparison block are used.
    del data["comparison"]["time_to_solution"]
    assert "sampling plus set-up finishes" in po.fep_headline(data)
    assert "set-up per window" in po.fep_lead(data)
    comparison = po._fep_comparison(data)
    assert comparison["model"] is None
    assert comparison["with_setup"] == pytest.approx(stored["sampling_plus_setup_speedup"])
    assert comparison["break_even"] == pytest.approx(stored["break_even_ps_per_window"])


def test_validation_figure_from_contract_v2(tmp_path: Path) -> None:
    """demo1 的图：契约 v2 的 JSON 加两个 CSV；误差取 JSON 里的块标准误，标题用它的倍数说话。
    The demo1 figure from a contract v2 JSON and its two CSV files; the errors are the block
    standard errors of the JSON, and the title speaks in units of them."""
    path = validation_files(tmp_path)
    out = tmp_path / "validation.png"
    assert_figure(po.plot_validation(str(path), str(tmp_path), str(out)), out)
    assert "combined block standard error" in po.validation_headline(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = po._validation_runs(data, str(tmp_path))
    mean, sem, kind = po._run_mean(runs["off"], "density_g_ml")
    stored = data["results"]["off"]["density_g_ml"]
    assert kind == "block" and sem == stored["sem_block"] and mean == stored["mean"]
    rows = {row["name"]: row for row in po._validation_differences(data, runs)}
    assert rows["Density"]["z"] == pytest.approx(data["comparison"]["density_diff_sigma"])
    # 平均值画成一条细线加 ±1 个块标准误的色带（每条路径一条色带），分布图里是基线上的一小段；恒温器
    # 的设定值只有给了才画（这里的 300 K 是合成数据自己的设定，不是测量值）。
    # A mean is a thin line inside a band of ±1 block standard error (one band per arm) and a
    # short tick on the baseline of the distribution panel; the set-point of the thermostat is
    # drawn only when it is given (the 300 K here is the setting of the synthetic data itself,
    # not a measurement).
    theme = po.THEMES["light"]
    for setpoint in (None, 300.0):
        fig = po.plt.figure(figsize=(9.0, 3.0), dpi=50)
        pair = [fig.add_axes((0.08, 0.2, 0.6, 0.6)), fig.add_axes((0.72, 0.2, 0.25, 0.6))]
        args = (runs, "temperature_k", "K", 1, "no samples", rows["Temperature"], setpoint)
        sub = po._draw_trace(pair, theme, *args)
        assert "ON − OFF = " in sub and len(pair[0].collections) == 2
        words = [text.get_text() for text in pair[0].texts]
        assert "second half: line and band = mean ± 1 SEM; squares = the 5 block means" in words
        assert ("dashed = thermostat set-point, 300 K" in words) == (setpoint is not None)
        po.plt.close(fig)


def test_figures_from_the_older_format(tmp_path: Path) -> None:
    """旧格式（v1）形状的数据照样画得出来，说明里写明是旧格式。
    Data in the shape of the older format (v1) are still drawn, and the notes say that the
    format is an older one."""
    md_old = md_v1(md_data())
    out = tmp_path / "md_v1.png"
    assert_figure(po.plot_md(md_old, str(out)), out)
    systems, remarks = po._md_systems(md_old)
    assert remarks["legacy"] and all(run["derived"] for s in systems for run in s["runs"].values())
    notes = po._md_notes(md_old, systems, remarks, reference=False)
    assert any("older file format" in note for note in notes)

    fep_old = fep_v1(fep_data())
    out = tmp_path / "fep_v1.png"
    assert_figure(po.plot_fep(fep_old, str(out)), out)
    comparison = po._fep_comparison(fep_old)
    assert comparison["derived"] and comparison["reason"] == "crossover"
    engines = po._fep_arms(fep_old)
    notes = po._fep_notes(fep_old, engines, comparison, po._convergence_view(fep_old))
    assert any("older file format" in note for note in notes)

    json_path = validation_files(tmp_path)
    old = validation_v1(json_path)
    out = tmp_path / "validation_v1.png"
    assert_figure(po.plot_validation(old, str(tmp_path), str(out)), out)
    runs = po._validation_runs(old, str(tmp_path))
    assert po._run_mean(runs["on"], "temperature_k")[2] == "block*"


def test_figures_from_an_off_only_run(tmp_path: Path) -> None:
    """只有 OFF 的运行：三张图都画得出来，标题说明 ON 为什么没有。
    An OFF-only run: all three figures are drawn and the title says why there is no ON."""
    md_off = md_data()
    refusal = "a reason invented for this test"
    for system in md_off["systems"]:
        for run in system["runs"].values():
            del run["on"]
        system["refusals"] = {"nvt": refusal, "npt": refusal}
    md_refresh(md_off)
    out = tmp_path / "md_off.png"
    assert_figure(po.plot_md(md_off, str(out)), out)
    assert "No ON / OFF speedup" in po.md_headline(md_off)

    fep_off = fep_data()
    del fep_off["engines"]["on"]
    fep_off["on_refused"] = "a reason invented for this test"
    fep_compare(fep_off)
    out = tmp_path / "fep_off.png"
    assert_figure(po.plot_fep(fep_off, str(out)), out)
    assert po.fep_headline(fep_off).startswith("FEP on stock OpenMM (OFF) only")

    json_path = validation_files(tmp_path, arms=("off",))
    out = tmp_path / "validation_off.png"
    assert_figure(po.plot_validation(str(json_path), str(tmp_path), str(out)), out)
    assert "only" in po.validation_headline(str(json_path))


def test_md_file_with_incomplete_gets_no_headline(tmp_path: Path) -> None:
    """带 "incomplete" 的 demo2 文件（里面还有一次被标记的运行）：画得出来，标题里没有任何加速比，
    CSV 里记着哪次运行不干净。
    A demo2 file that carries "incomplete" (and holds a flagged run as well): it is drawn, its
    title holds no speedup at all, and the CSV records which run is not clean."""
    data = disturb_one_repeat(md_data())
    data["incomplete"] = {"last_step": "water_4.5nm NPT ON repeat 1 of 2", "note": "in progress"}
    out = tmp_path / "md_incomplete.png"
    assert_figure(po.plot_md(data, str(out)), out)
    title = po.md_headline(data)
    assert "not finished" in title and "no headline" in title
    assert "x faster" not in title and "x to" not in title
    rows = list(csv.DictReader(out.with_suffix(".csv").open(encoding="utf-8")))
    assert [row["clean"] for row in rows].count("False") == 1
    assert {row["run_incomplete"] for row in rows} == {"True"}
    assert [row["flags_off"] for row in rows if row["clean"] == "False"] == [
        "disturbed repeats_disagree"
    ]


def test_fep_file_written_during_sampling(tmp_path: Path) -> None:
    """stage 为 "sampling" 的 demo3 文件：画得出来（计时子图用 engines_partial），没有结论。
    A demo3 file whose stage is "sampling": it is drawn (the timing panels use engines_partial)
    and gets no finding."""
    data = fep_unfinished(fep_data())
    out = tmp_path / "fep_sampling.png"
    assert_figure(po.plot_fep(data, str(out)), out)
    title = po.fep_headline(data)
    assert "not finished (stage: sampling)" in title and "no headline" in title
    assert "faster" not in title and "break-even" not in title
    engines = po._fep_arms(data)
    assert engines["on"]["partial"] and len(engines["on"]["windows"]) == 2
    comparison = po._fep_comparison(data)
    assert comparison["unfinished"] == "run not finished" and not comparison["legacy"]


def test_empty_dicts_do_not_raise(tmp_path: Path) -> None:
    """空 dict：三个函数都不抛异常，照样写出三个文件。
    Empty dicts: none of the three functions raises, and the three files are still written."""
    out = tmp_path / "md_empty.png"
    assert_figure(po.plot_md({}, str(out)), out)
    out = tmp_path / "fep_empty.png"
    assert_figure(po.plot_fep({}, str(out)), out)
    out = tmp_path / "validation_empty.png"
    assert_figure(po.plot_validation({}, str(tmp_path / "nowhere"), str(out)), out)


def test_title_says_flagged_when_a_run_is_not_clean() -> None:
    """有运行不干净时：标题里有 "flagged"，被标记的加速比不在结论的范围里；模拟运行的标题不引用
    任何数字。
    When a run is not clean the title contains "flagged", and the flagged speedup is not part of
    the range of the finding; the title of a simulated run quotes no number."""
    data = disturb_one_repeat(md_data())
    run = data["systems"][0]["runs"]["nvt"]
    assert run["clean"] is False and "disturbed" in run["flags"]["off"]
    title = po.md_headline(data)
    assert "3 clean runs of 4" in title
    clean = [r["speedup"] for s in data["systems"] for r in s["runs"].values() if r["clean"]]
    # 干净的范围和被标记的数用同一种写法（两位小数），可以直接比。
    # The clean range and the flagged number are written alike (two decimals) and compare
    # directly.
    assert "%s to %s faster" % (po._times(min(clean)), po._times(max(clean))) in title
    # 被标记的数写出来，并且紧挨着 flagged 这个词。
    # The flagged number is written out, right next to the word flagged.
    assert "the 1 flagged run gave %s" % po._times(run["speedup"]) in title
    # 速度子图的那一行：被标记的加速比后面跟着 flagged，下面一行写出标记；第二行从两个中位数
    # （ns/day）写起。
    # The row of the throughput panel: the flagged speedup is followed by the word flagged, and
    # the line below it names the flags; the second line opens with the two medians in ns/day.
    systems, _ = po._md_systems(data)
    row = po._throughput_rows(systems, "nvt")[0]
    assert row["label"] == po._times(run["speedup"]) + "  flagged" and row["quiet"]
    assert row["flag"].startswith("flagged: OFF disturbed") and row["note"] == ""
    medians = (po._count(run["off"]["ns_per_day"]), po._count(run["on"]["ns_per_day"]))
    assert row["sub"].startswith("%s → %s ns/day · envelope " % medians)

    # 一个干净的都没有：标题直说没有干净的对比。 / Not a single clean run: the title says so.
    for system in data["systems"]:
        for each in system["runs"].values():
            each["on"]["repeats"][0]["host"]["cpu_canary_ratio"] = 1.6
    md_refresh(data)
    title = po.md_headline(data)
    assert title.startswith("No clean ON / OFF comparison") and "flagged" in title

    data["environment"]["simulated"] = True
    assert po.md_headline(data) == po.SIMULATED_HEADLINE


def test_break_even_cases(tmp_path: Path) -> None:
    """盈亏平衡的四种情况：标题跟着变，受干扰的窗口不进对比；没有交点和"反向交点"的两种各画一张图。
    The four cases of the break-even: the title follows and a disturbed window stays out of the
    comparison; the case without a crossing and the one with a reverse crossing are drawn."""
    cases = (
        (30.0, 1.0, "crossover", "break-even at"),
        (0.2, 1.0, "on_always_ahead", "ON is ahead at any window length"),
        (30.0, 3.0, "on_never_ahead", "ON is never ahead"),
        (0.2, 3.0, "reverse_crossover", "ON is ahead only for windows shorter than"),
    )
    for first_use_on, slow_down, reason, words in cases:
        data = fep_data(n_windows=4, first_use_on=first_use_on)
        for window in data["engines"]["on"]["windows"]:
            window["dynamics_s"] *= slow_down
            window["ns_per_day"] /= slow_down
        data["engines"]["off"]["windows"][1]["disturbed"] = True
        for arm in ("off", "on"):
            data["engines"][arm].update(fep_arm_summary(data["engines"][arm]["windows"]))
        fep_compare(data)
        comparison = po._fep_comparison(data)
        assert comparison["reason"] == reason == data["comparison"]["break_even_reason"]
        solution = data["comparison"]["time_to_solution"]
        assert solution["break_even_reason"]["per_window"] == reason and comparison["model"]
        assert comparison["used"] == [0, 2, 3] and 1 in comparison["excluded"]
        # 只有第一种情况有盈亏平衡点。 / Only the first case has a break-even length.
        assert (comparison["break_even"] is not None) == (reason == "crossover")
        # 标题说用了几对窗口；盈亏平衡的结论在导语里，并且被叫作线性外推。
        # The title says how many window pairs were used; the verdict on the break-even is in
        # the lead, where it is called a linear extrapolation.
        title, lead = po.fep_headline(data), po.fep_lead(data)
        assert "3 of 4 window pairs" in title and words not in title
        assert words in lead and "(a linear extrapolation from this run)" in lead
        if reason in ("on_never_ahead", "reverse_crossover"):
            out = tmp_path / ("fep_%s.png" % reason)
            assert_figure(po.plot_fep(data, str(out)), out)


def test_break_even_verdict_and_ratio_tiles_keep_inside_their_panels() -> None:
    """两个小地方（数是编出来的）。盈亏平衡子图（没有 time_to_solution 的文件用它）的结论右对齐在
    交点的竖线上；比竖线左边的空位宽时改从左边起写，不伸到坐标系外面、盖住纵轴的刻度。只有一条路径
    时比值那一排不画一排 n/a，写一句话。
    Two small places (the numbers are invented). The verdict of the break-even panel (used for a
    file without time_to_solution) is right-aligned on the vertical line of the crossing; when it
    is wider than the room left of that line it starts at the left edge instead of reaching
    outside the axes, onto the tick labels of the y-axis. And with one arm only the row of ratios
    is one sentence, not a row of n/a."""
    theme = po.THEMES["light"]
    data = fep_data(n_windows=4)
    del data["comparison"]["time_to_solution"]
    fig = po.plt.figure(figsize=(5.0, 4.0), dpi=100)
    ax = fig.add_axes((0.18, 0.15, 0.72, 0.70))
    po._draw_break_even(ax, theme, data)
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    verdict = next(text for text in ax.texts if text.get_text().startswith("break-even"))
    box = verdict.get_window_extent(renderer)
    # 交点在横轴的 62.5 % 处：结论比这一段宽，右对齐就会伸出去。
    # The crossing lies at 62.5 % of the x-axis: the verdict is wider than that stretch, so
    # right-aligned it would stick out.
    assert box.width > 0.625 * frame.width
    assert frame.x0 <= box.x0 and box.x1 <= frame.x1
    po.plt.close(fig)

    fig = po.plt.figure(figsize=(6.0, 2.0), dpi=100)
    ax = fig.add_axes((0.05, 0.05, 0.9, 0.9))
    assert po._ratio_tiles(ax, theme, [("dynamics", None, 0.0), ("sampling", None, 0.5)]) == []
    assert [text.get_text() for text in ax.texts] == [
        "No ON / OFF time ratio: a ratio needs both arms."
    ]
    tiles = [("dynamics", 2.0, 0.0), ("sampling", None, 0.5)]
    assert po._ratio_tiles(ax, theme, tiles) == tiles and len(ax.texts) == 1
    po.plt.close(fig)


def test_thermal_warmup_is_read_off_the_data() -> None:
    """热身画在哪里由数据决定。有 time_to_solution 时它是条里自己的一段（模型把它算在窗口的开销里）；
    没有时看 setup_s：不含热身就单独记下来写进说明，含热身就归到启动的"预热"一段。
    Where the thermal warm-up goes is read off the data. With time_to_solution it is a segment of
    its own in the bars (the model counts it in the overhead of a window); without it setup_s
    decides: when the warm-up is not part of it, it is kept apart for the notes, and when it is,
    it belongs to the warm-up segment of the set-up."""
    data = fep_data()
    comparison, engines = po._fep_comparison(data), po._fep_arms(data)
    parts = comparison["parts"]
    assert parts["on"]["thermal_inside"] == pytest.approx(10.0)
    assert parts["on"]["thermal_outside"] is None
    assert parts["on"]["rest"] < 1.0 < parts["on"]["first_use"]
    # 条里的"每个窗口的开销"分成两段：benchmark 自己的热身（每个窗口 10 s，编出来的数）和余下的
    # 开销；两段加起来还是模型的每窗口开销乘以窗口数。
    # The per-window overhead of the bars is two segments: the benchmark's own warm-up (10 s
    # per window, an invented number) and the rest of the overhead; together they are still the
    # per-window overhead of the model times the number of windows.
    solution = data["comparison"]["time_to_solution"]
    n = solution["n_windows"]
    warm = po._tts_warmup(comparison, engines)
    assert warm == {"off": pytest.approx(10.0 * n), "on": pytest.approx(10.0 * n)}
    bars = po._tts_bars(po.THEMES["light"], comparison, engines)
    for arm in ("off", "on"):
        seconds = dict((name, value) for name, value, _ in bars[arm])
        assert seconds[po.WARMUP_SEGMENT] == pytest.approx(10.0 * n)
        both = seconds["overhead"] + seconds[po.WARMUP_SEGMENT]
        assert both == pytest.approx(solution["per_window_overhead_s_" + arm] * n)
        assert "per-window overhead" not in seconds
    # 说明里写明这一段是什么，并给出去掉它以后的总时间和比值（由数据算出）。
    # The notes say what the segment is and give the totals and their ratio without it (computed
    # from the data).
    notes = po._fep_notes(data, engines, comparison, {"clipped": []})
    told = next(note for note in notes if note.startswith("Benchmark warm-up (the faint"))
    without = {arm: solution["measured"][arm + "_s"] - 10.0 * n for arm in ("off", "on")}
    assert "A run of your own does not pay it" in told
    number, word = po._ratio_words(without["off"] / without["on"])
    assert word in ("faster", "slower")
    assert told.endswith(
        "Without that warm-up: OFF %s, ON %s, %s %s with ON."
        % (po._duration(without["off"]), po._duration(without["on"]), number, word)
    )
    # 窗口记录里没有热身的那一项时，用整条路径的合计（全部窗口都进了对比）；连它也没有、或者热身
    # 比窗口的开销还大（放不进去）时不分段，画成一段 "per-window overhead"。
    # Without the entry in the window records the total of the arm is used (every window is in
    # the comparison); without that as well, or with a warm-up larger than the overhead of the
    # windows (it does not fit), the overhead is not split and stays one segment.
    bare = fep_data()
    for arm in ("off", "on"):
        for window in bare["engines"][arm]["windows"]:
            del window["thermal_warmup_s"]
    assert po._tts_warmup(po._fep_comparison(bare), po._fep_arms(bare))["on"] == pytest.approx(
        10.0 * n
    )
    for arm in ("off", "on"):
        bare["engines"][arm]["wall_thermal_warmup_s"] = 1.0e6
    c_bare = po._fep_comparison(bare)
    assert po._tts_warmup(c_bare, po._fep_arms(bare)) == {"off": None, "on": None}
    names = [
        name for name, _, _ in po._tts_bars(po.THEMES["dark"], c_bare, po._fep_arms(bare))["on"]
    ]
    assert "per-window overhead" in names and po.WARMUP_SEGMENT not in names

    del data["comparison"]["time_to_solution"]
    parts = po._fep_comparison(data)["parts"]
    assert parts["on"]["thermal_outside"] == pytest.approx(10.0)
    assert parts["on"]["thermal_inside"] is None
    assert parts["on"]["rest"] < 1.0 < parts["on"]["first_use"]
    notes = po._fep_notes(data, po._fep_arms(data), po._fep_comparison(data), {"clipped": []})
    assert any("untimed thermal warm-up" in note for note in notes)

    for arm in ("off", "on"):
        for window in data["engines"][arm]["windows"]:
            window["setup_s"] += window["thermal_warmup_s"]
        data["engines"][arm].update(fep_arm_summary(data["engines"][arm]["windows"]))
    del fep_compare(data)["comparison"]["time_to_solution"]
    parts = po._fep_comparison(data)["parts"]
    assert parts["on"]["thermal_outside"] is None and parts["on"]["rest"] > 10.0


def test_fep_with_one_context_per_arm(tmp_path: Path) -> None:
    """一个 Context 服务全部窗口的运行（demo3 的 --contexts shared）：窗口自己不付建 Context 和首次
    使用的时间，那笔开销在 engines[arm]["one_off_s"] 里只记一次。图不默认"每个窗口一个 Context"：
    说法取自数据，盈亏平衡点把只付一次的开销摊到窗口上再算，并且写出另一种用法下的结论。
    A run in which one Context serves every window (--contexts shared of demo3): the windows pay
    neither Context creation nor first use, and that cost is recorded once in
    engines[arm]["one_off_s"]. The figure does not assume one Context per window: its wording
    comes from the data, the break-even is computed with the one-off cost spread over the
    windows, and the verdict for the other way of using Contexts is stated as well."""
    data = fep_data(n_windows=4)
    assert po._fep_comparison(data)["context_use"] == "one Context per window"
    once = {
        "off": {"context_s": 0.9, "first_use_s": 0.36, "first_sweep_s": 0.004},
        "on": {"context_s": 0.9, "first_use_s": 3.1, "first_sweep_s": 0.005},
    }
    fep_share_context(data, once)
    solution = data["comparison"]["time_to_solution"]
    c = po._fep_comparison(data)
    assert c["context_use"] == "one shared Context per arm" and c["model"]["mode"] == "shared"
    assert c["reason"] == solution["break_even_reason"]["shared"] == "crossover"
    assert c["break_even"] == pytest.approx(solution["break_even_ps_per_window"]["shared"])
    # 截距：一次性开销的四分之一加上窗口自己的开销；交点是两路总时间相等的窗口长度。
    # The intercept: a quarter of the one-off cost plus the overhead of the window itself; the
    # crossing is the window length of equal totals.
    for arm in ("off", "on"):
        share = solution["one_off_s_" + arm] / 4 + solution["per_window_overhead_s_" + arm]
        assert c["intercept"][arm] == pytest.approx(share)
    lead, rate = c["intercept"], c["rate"]
    expected = (lead["on"] - lead["off"]) / (rate["off"] - rate["on"])
    assert c["break_even"] == pytest.approx(expected)
    other = solution["break_even_ps_per_window"]["per_window"]
    assert c["model"]["break_even"]["other"] == pytest.approx(other) and other > c["break_even"]
    lead = po.fep_lead(data)
    assert "an ON Context costs 4.0 s" in lead and "with one shared Context per arm" in lead
    assert "set-up plus sampling finishes" in po.fep_headline(data)
    assert "one shared Context per arm" in po._fep_subtitle(data)
    notes = po._fep_notes(data, po._fep_arms(data), c, {"clipped": []})
    assert any("With one Context per window instead: break-even at" in note for note in notes)
    out = tmp_path / "fep_shared_context.png"
    assert_figure(po.plot_fep(data, str(out)), out)

    # 同一份数据去掉 time_to_solution：图自己把 one_off_s 摊到窗口上，结论相同。
    # The same data without time_to_solution: the figure spreads one_off_s over the windows
    # itself and reaches the same verdict.
    del data["comparison"]["time_to_solution"]
    c = po._fep_comparison(data)
    assert c["model"] is None and c["reason"] == "crossover"
    assert c["one_off"]["on"] == pytest.approx(sum(once["on"].values()))
    lead = {arm: c["setup"][arm] + c["one_off"][arm] / 4 for arm in ("off", "on")}
    expected = (lead["on"] - lead["off"]) / (c["rate"]["off"] - c["rate"]["on"])
    assert c["break_even"] == pytest.approx(expected)
    assert "plus 4.0 s once per arm (OFF 1.3 s)" in po.fep_lead(data)


def test_fep_without_a_clean_window_pair_is_flagged(tmp_path: Path) -> None:
    """一对干净的窗口都没有：契约里 comparison 的比值是 None；图照样画，标题说 flagged。
    Not a single clean window pair: the ratios of comparison are None by contract; the figure is
    still drawn and the title says flagged."""
    data = fep_data()
    for window in data["engines"]["on"]["windows"]:
        window["disturbed"] = True
    fep_compare(data)
    assert data["comparison"]["dynamics_speedup"] is None and data["comparison"]["void_reason"]
    title = po.fep_headline(data)
    assert "No clean ON / OFF timing" in title and "flagged" in title
    assert po._fep_comparison(data)["tainted"]
    out = tmp_path / "fep_void.png"
    assert_figure(po.plot_fep(data, str(out)), out)


def test_binding_figure_from_the_summary_of_two_legs(tmp_path: Path) -> None:
    """demo3 的结合自由能汇总：画得出来，标题里的数取自汇总；两支的设置不一样、某一支的哈密顿量检查
    没过时标题说 flagged；只有 OFF、空 dict 也画得出来；模拟运行的标题不引用任何数。
    The binding summary of demo3: it is drawn and the numbers of the title come from the summary;
    with legs run under different settings or a failed Hamiltonian check in a leg the title says
    flagged; OFF only and an empty dict are drawn as well; the title of a simulated run quotes no
    number."""
    legs = {"complex": fep_data(seed=5), "solvent": fep_data(seed=6)}
    legs["complex"]["leg"] = "complex"
    for arm, shift in (("off", -0.52), ("on", -0.47)):
        legs["complex"]["engines"][arm]["dg_kcal_mol"] += shift
    for leg, data in legs.items():
        write_json(tmp_path, "demo3_fep_%s.json" % leg, data)
    summary = binding_data(legs)
    path = write_json(tmp_path, "demo3_fep_binding.json", summary)
    assert po._kind(summary) == "binding"
    out = tmp_path / "binding.png"
    assert_figure(po.plot_binding(str(path), str(tmp_path), str(out)), out)
    title = po.binding_headline(str(path), str(tmp_path))
    lead = po.binding_lead(str(path), str(tmp_path))
    on = summary["engines"]["on"]
    value = "%s ± %s" % (po._fmt(on["ddg_bind_kcal_mol"]), po._fmt(on["ddg_bind_sigma"]))
    # 标题先说范围（一条边、窗口多长），再说数；边的名字里用排版用的箭头。
    # The title states the scope first (one edge, the length of its windows) and the numbers
    # after; the name of the edge carries the typographic arrow.
    head = "TARGET lig_a → lig_b, one edge with 20 ps windows: ΔΔG(bind) is "
    assert title.startswith(head + value)
    assert "within 2σ of each other" in title and "flagged" not in title
    # 副标题总是写明：一条边、短窗口、不是收敛的预测。
    # The sub-title always says: one edge, short windows, not a converged prediction.
    scope = po._binding_subtitle(summary)
    assert scope.startswith("One edge with short windows (3 λ windows × 20 ps per leg)")
    assert "not a converged prediction" in scope
    table = out.with_suffix(".csv").read_text(encoding="utf-8")
    assert "ddg_bind_kcal_mol" in table and "computed_minus_experiment_kcal_mol" in table
    legs_read = po._binding_legs(summary, str(tmp_path))
    c = po._binding_comparison(summary, po._binding_engines(summary), legs_read)
    assert c["difference"] == pytest.approx(summary["comparison"]["on_minus_off_kcal_mol"])
    by_name = {row["name"]: row["difference"] for row in c["rows"]}
    # 循环：结合自由能之差 = complex 那一支的差减去 solvent 那一支的差。
    # The cycle: the difference in binding = that of the complex leg minus that of the solvent leg.
    assert by_name["ΔΔG(bind)"] == pytest.approx(by_name["complex leg"] - by_name["solvent leg"])
    # 离实验值多远：标题里报 kcal/mol（不下结论）；换成"这个引擎自己的 MBAR 标准误的几倍"写在导语
    # 里，并写明是哪一个 σ。
    # The distance from experiment: the title gives it in kcal/mol (without a verdict); the same
    # in units of the engine's own MBAR standard error is in the lead, which names that σ.
    assert "; experiment %s: " % po._fmt(summary["experiment"]["ddg_bind_kcal_mol"]) in title
    assert title.endswith(" kcal/mol away") and "σ away" not in title
    for arm in ("off", "on"):
        stored = summary["comparison"]["%s_minus_experiment_sigma" % arm]
        apart = summary["comparison"]["%s_minus_experiment_kcal_mol" % arm]
        assert c["gap"][arm]["z"] == pytest.approx(stored)
        assert "%s %s" % (arm.upper(), po._fmt(apart, "+.2f")) in title
        assert "%s %sσ" % (arm.upper(), po._fmt(abs(stored), ".1f")) in lead
    assert "in units of the MBAR error alone" in lead and "statistics only" in lead
    assert lead.startswith("ON − OFF = ") and "both legs together finish" in lead
    # 离实验值的那个子图的横轴是 kcal/mol：每一行带着差值、这个引擎自己的标准误和它的倍数。
    # The panel against experiment has an axis in kcal/mol: every row carries the difference,
    # the engine's own standard error and the multiple of it.
    gaps = po._binding_gap_rows(po.THEMES["light"], c)
    assert [row["name"] for row in gaps] == ["OFF − experiment", "ON − experiment"]
    for row, arm in zip(gaps, ("off", "on"), strict=True):
        assert row["diff"] == pytest.approx(row["z"] * row["sigma"]) and not row["flagged"]
        assert row["sigma"] == pytest.approx(summary["engines"][arm]["ddg_bind_sigma"])
    fig = po.plt.figure(figsize=(6.0, 2.0), dpi=50)
    ax = fig.add_axes((0.45, 0.3, 0.5, 0.5))
    assert "no verdict" in po._draw_gap(ax, po.THEMES["light"], gaps, c["experiment"])
    assert ax.get_xlabel() == "computed − experiment (kcal/mol)"
    low, high = ax.get_xlim()
    assert low < 0.0 < high and all(low < row["diff"] < high for row in gaps)
    assert po.THEMES["light"]["surface"] not in marker_faces(ax)  # 没有空心的点 / none is hollow
    po.plt.close(fig)
    # 两支各自的墙钟时间加起来就是合计。
    # The wall times of the two legs add up to the total.
    for arm in ("off", "on"):
        parts = [c["leg_wall"][leg][arm] for leg in ("complex", "solvent")]
        assert sum(parts) == pytest.approx(c["wall"][arm])
    # 这条边改了什么，由两个配体里 unique 的原子算出：一个氢变成一个甲基。
    # What the edge changes is computed from the unique atoms of the two ligands: one hydrogen
    # becomes a methyl group.
    change = po._edge_change(summary)
    assert change["text"] == "H becomes CH$_{3}$" and change["counts"] == (1, 4)
    assert change["drawn"] and change["mapped"] == 7
    points, atoms, bonds = po._ligand_points(summary["edge"]["ligand_b"])
    # 甲基写成一个基团，它的三个氢不单独画。
    # The methyl group is written as one label, and its three hydrogens are not drawn apart.
    assert [atom["label"] for atom in atoms] == ["", "", "", "", "", "", "N", "CH$_{3}$"]
    assert len(points) == 8 and len(bonds) == 8

    summary["legs_differ_in"] = ["settings.prod_ps"]
    legs["complex"]["hamiltonian_check_ok"] = False
    write_json(tmp_path, "demo3_fep_complex.json", legs["complex"])
    title = po.binding_headline(summary, str(tmp_path))
    # 标记写在标题最前面，整句在说明里。 / The flags open the title; the sentences are in the notes.
    assert title.startswith("Flagged (the legs differ in settings; complex leg: Hamiltonian")
    engines = po._binding_engines(summary)
    legs_flagged = po._binding_legs(summary, str(tmp_path))
    flags = po._binding_flags(summary, legs_flagged)
    flagged_c = po._binding_comparison(summary, engines, legs_flagged)
    notes = po._binding_notes(summary, engines, flagged_c, flags)
    assert "different settings (settings.prod_ps)" in notes[0]
    assert "Hamiltonian check of the complex leg FAILED" in notes[1]
    # 汇总自己的那句"怎么读"和副标题说的是同一件事，不再抄进说明里；它说了别的话才抄。每一支的图
    # 按图的文件名写（深色主题带同一个后缀）；循环的那条说明写明各个数是分别舍入的。
    # The summary's own sentence on how to read it says what the sub-title says and is not
    # copied into the notes; it is copied only when it says something else. The figure of each
    # leg is named by its picture file (with the same suffix in the dark theme), and the note on
    # the cycle says that every value is rounded on its own.
    assert not any(note.startswith("How to read this") for note in notes)
    assert any("demo3_fep_complex.png, demo3_fep_solvent.png" in note for note in notes)
    assert any("rounded on its own" in note for note in notes)
    other = dict(summary, note="the legs were run on two different days [synthetic]")
    notes_dark = po._binding_notes(other, engines, flagged_c, flags, figure_suffix="_dark")
    assert any(
        note.startswith("How to read this (from the summary): the legs") for note in notes_dark
    )
    assert any("demo3_fep_complex_dark.png" in note for note in notes_dark)
    # 标记落到具体的数上：两支的设置不一样 → 两个引擎的循环结果；complex 那一支的哈密顿量检查没过
    # → 那一支 ON 的 ΔG。solvent 那一支的两个 ΔG 和 complex 那一支 OFF 的 ΔG 不受影响。
    # The flags are brought down to the numbers they touch: legs with different settings → the
    # cycle result of both engines; the failed Hamiltonian check of the complex leg → the ON ΔG
    # of that leg. Both ΔG of the solvent leg and the OFF ΔG of the complex leg stand.
    suspect = po._binding_suspect(summary, legs_flagged)
    assert suspect["off"] == {"complex": False, "solvent": False, "cycle": True}
    assert suspect["on"] == {"complex": True, "solvent": False, "cycle": True}
    by_row = {row["name"]: row["flagged"] for row in po._binding_sigma_rows(flagged_c, suspect)}
    assert by_row == {"complex leg": True, "solvent leg": False, "ΔΔG(bind)": True}
    assert all(
        row["flagged"] for row in po._binding_gap_rows(po.THEMES["light"], flagged_c, suspect)
    )
    # 被标记的数画成空心，数值后面跟着 flagged：每一支的子图里只有 complex 那一支的 ON。
    # A flagged number is drawn hollow and its value is followed by the word flagged: in the
    # panel of the legs that is the ON value of the complex leg and nothing else.
    surface = po.THEMES["light"]["surface"]
    fig = po.plt.figure(figsize=(4.0, 4.0), dpi=50)
    pair = [fig.add_axes((0.2, 0.6, 0.7, 0.3)), fig.add_axes((0.2, 0.15, 0.7, 0.3))]
    po._draw_binding_legs(pair, po.THEMES["light"], flagged_c, suspect)
    assert marker_faces(pair[0]).count(surface) == 1 and surface not in marker_faces(pair[1])
    words = [text.get_text() for text in pair[0].texts]
    assert sum(1 for text in words if text.endswith("  flagged")) == 1
    po.plt.close(fig)
    # ΔΔG(bind) 的子图：两个引擎的点和差值的点都是空心的。
    # The ΔΔG(bind) panel: the dots of both engines and the dot of the difference are hollow.
    fig = po.plt.figure(figsize=(4.0, 4.0), dpi=50)
    pair = [fig.add_axes((0.2, 0.6, 0.7, 0.3)), fig.add_axes((0.2, 0.15, 0.7, 0.3))]
    po._draw_binding_dg(pair, po.THEMES["light"], engines, flagged_c, "", suspect)
    assert marker_faces(pair[0]) == [surface, surface] and marker_faces(pair[1]) == [surface]
    po.plt.close(fig)
    out = tmp_path / "binding_flagged.png"
    assert_figure(po.plot_binding(summary, str(tmp_path), str(out)), out)

    del legs["solvent"]["engines"]["on"]["dg_kcal_mol"]
    off_only = binding_data(legs)
    title, lead = po.binding_headline(off_only), po.binding_lead(off_only)
    assert "from stock OpenMM (OFF) only (the other engine did not finish both legs)" in title
    # 只有一个引擎：离实验值多远只报它一个。
    # One engine only: the distance from experiment is given for that engine alone.
    assert title.endswith(" kcal/mol away") and "ON " not in title.split("; experiment")[1]
    assert "of the MBAR error alone: OFF " in lead and "ON " not in lead
    # "窗口短"这句话跟着数据走：窗口够长时，副标题和说明都不再说它短。
    # That the windows are short follows the data: with long windows neither the sub-title nor
    # the notes call them short.
    engines_off = po._binding_engines(off_only)
    comparison = po._binding_comparison(off_only, engines_off)
    notes = po._binding_notes(off_only, engines_off, comparison, [])
    assert any("not sampled (the windows are short)" in note for note in notes)
    long_windows = copy.deepcopy(off_only)
    for leg in ("complex", "solvent"):
        long_windows["windows"][leg]["production_ps_actual"] = 5000.0
    assert po._binding_subtitle(long_windows).startswith("One edge with windows (3 λ windows ×")
    notes = po._binding_notes(long_windows, engines_off, comparison, [])
    assert any("what was not sampled, so the distance" in note for note in notes)
    # 一个字段的类型不对（这里本该是字符串的地方是 dict）：不抛异常，只是不写那一支怎么用 Context。
    # A field of the wrong type (a dict where a string belongs): nothing raises, and the use of
    # Contexts of that leg is simply not stated.
    long_windows["windows"]["complex"]["contexts"] = {"unexpected": None}
    scope = po._binding_subtitle(long_windows)
    assert "solvent leg: one Context per window" in scope and "complex leg:" not in scope
    out = tmp_path / "binding_off_only.png"
    assert_figure(po.plot_binding(off_only, None, str(out)), out)
    # 汇总在、某一支的结果文件不在：图照样画，说明里写明那一支的标记读不到，时间条不分段。
    # The summary is there and the result file of a leg is not: the figure is still drawn, the
    # notes say that the flags of that leg cannot be read, and the wall-time bar is not split.
    (tmp_path / "demo3_fep_solvent.json").unlink()
    out = tmp_path / "binding_leg_missing.png"
    assert_figure(po.plot_binding(summary, str(tmp_path), str(out)), out)
    legs_read = po._binding_legs(summary, str(tmp_path))
    assert legs_read["solvent"] == {} and legs_read["complex"]
    comparison = po._binding_comparison(summary, engines, legs_read)
    assert comparison["leg_wall"]["solvent"] == {"off": None, "on": None}
    notes = po._binding_notes(summary, engines, comparison, flags, legs_read, str(tmp_path))
    assert any("solvent leg (demo3_fep_solvent.json) could not be read" in note for note in notes)
    # 没有坐标的配体：只写名字，不画骨架。
    # Ligands without coordinates: the names are written and no skeleton is drawn.
    bare = copy.deepcopy(summary)
    for key in ("ligand_a", "ligand_b"):
        bare["edge"][key].update(atoms=[], bonds=[])
    assert not po._edge_change(bare)["drawn"] and po._edge_change(bare)["text"] == ""
    out = tmp_path / "binding_no_coordinates.png"
    assert_figure(po.plot_binding(bare, None, str(out)), out)
    out = tmp_path / "binding_empty.png"
    assert_figure(po.plot_binding({}, None, str(out)), out)
    assert po.binding_headline({}).startswith("No binding free energy")
    summary["environment"]["simulated"] = True
    assert po.binding_headline(summary) == po.SIMULATED_HEADLINE


def test_convergence_outlier_is_drawn_at_the_edge_and_listed() -> None:
    """收敛曲线里差出几十 kcal/mol 的早期估计：纵轴范围不跟着它走，它被列进说明里。
    An early estimate tens of kcal/mol off in the convergence curve: the y-range does not follow
    it, and it is listed for the notes."""
    data = fep_data()
    view = po._convergence_view(data)
    assert view["clipped"] == []  # 正常的收敛曲线没有任何点被画到边上 / an ordinary curve: none
    # 纵轴的下端不落在刻度上：最下面那条网格线不会压在横轴的轴线上。
    # The lower end of the y-axis does not fall on a tick: the lowest grid line cannot lie on
    # the axis line.
    low, high = view["ylim"]
    ticks = po.MaxNLocator(nbins=6).tick_values(low, high)
    assert all(abs(tick - low) >= 0.03 * (high - low) for tick in ticks)
    data["engines"]["on"]["convergence"]["forward_dg"][0] = 40.0
    view = po._convergence_view(data)
    low, high = view["ylim"]
    assert high < 0.0 and high - low < 6.0
    assert len(view["clipped"]) == 1 and view["clipped"][0].startswith("ON forward 10 %: 40.00")


def test_redraw_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """python plot_on_off.py <目录> --theme dark：目录里认得的 JSON 都重画，文件名带 _dark；
    认不出来的 JSON（这里是 demo1_frames.json）跳过。
    python plot_on_off.py <folder> --theme dark: every JSON of the folder that is recognised is
    redrawn, with _dark in the file name; a JSON that is not recognised (demo1_frames.json here)
    is skipped."""
    write_json(tmp_path, "demo3_fep_on_off.json", fep_data())
    write_json(tmp_path, "demo1_frames.json", {"schema": 1, "arms": {}})
    assert po.main([str(tmp_path), "--theme", "dark"]) == 0
    printed = capsys.readouterr().out
    assert (tmp_path / "demo3_fep_on_off_dark.png").stat().st_size > 0
    assert "demo3_fep_on_off_dark.png" in printed and "demo1_frames" not in printed
    # 表格不随主题变：深色的图和浅色的图共用一个 CSV，不另写一份 _dark.csv。
    # The table does not depend on the theme: the dark figure shares the CSV of the light one
    # and no second copy with _dark in its name is written.
    assert (tmp_path / "demo3_fep_on_off.csv").stat().st_size > 0
    assert not (tmp_path / "demo3_fep_on_off_dark.csv").exists()
    assert po.main([str(tmp_path / "missing")]) == 1


def set_on_clock(data: Json, system: int, ensemble: str, clock_mhz: float) -> Json:
    """把一个体系的 ON 路径每次重复的 GPU 时钟改成 clock_mhz（编出来的数），并重新汇总。
    Set the GPU clock of every ON repeat of one system to clock_mhz (an invented number) and
    aggregate again."""
    for repeat in data["systems"][system]["runs"][ensemble]["on"]["repeats"]:
        repeat["gpu"]["clock_mhz_p50"] = clock_mhz
    return md_refresh(data)


def test_md_groups_and_notes_against_flags(tmp_path: Path) -> None:
    """分组和说明。体系按组排（基准集在前，参照体系在后），组内按原子数排；标题说的是基准集那一组的
    干净运行，并且说出有几个被标记。说明（clock_mismatch）不是标记：带说明的运行仍然干净、仍然进
    标题的结论，说明写在这一行里。把同一条说明记成标记的旧文件，按文件说的当标记处理。
    Groups and notes. The systems are ordered by group (the benchmark set first, the reference
    systems after it) and by atom count inside a group; the title speaks about the clean runs of
    the benchmark set and says how many are flagged. A note (clock_mismatch) is not a flag: a run
    that carries one stays clean, stays in the finding of the title, and has the note written in
    its row. An older file that records the same thing as a flag is taken at its word."""
    groups = (REFERENCE_GROUP, BENCHMARK_GROUP, REFERENCE_GROUP, BENCHMARK_GROUP, BENCHMARK_GROUP)
    data = md_data(n_systems=5, ensembles=("npt",), groups=groups)
    # 第 4 个体系（基准集）：把 ON 的时钟改得和 OFF 的相差 30 %（编出来的数），得到一条说明；它仍然
    # 是干净的。
    # System 4 (benchmark set): the ON clock is set 30 % away from the OFF clock (an invented
    # number), which gives a note; it stays clean.
    set_on_clock(data, 3, "npt", 1.3 * CLOCK_MHZ)
    # 第 5 个体系（基准集）：一次重复受干扰，被标记。
    # System 5 (benchmark set): one repeat is disturbed, hence flagged.
    repeat = data["systems"][4]["runs"]["npt"]["off"]["repeats"][1]
    repeat["disturbed"] = True
    md_refresh(data)
    noted, flagged = (data["systems"][index]["runs"]["npt"] for index in (3, 4))
    assert noted["notes"] == ["clock_mismatch"] and noted["clean"] is True
    assert flagged["notes"] == [] and flagged["clean"] is False

    systems, remarks = po._md_systems(data)
    assert [s["name"] for s in systems] == [
        "water_4.5nm",
        "water_6.5nm",
        "water_9.0nm",
        "benzene_3.2nm",
        "dhfr",
    ]
    assert [s["group"] for s in systems] == [BENCHMARK_GROUP] * 3 + [REFERENCE_GROUP] * 2
    layout = po._row_layout([s["group"] for s in systems])
    assert [band[2:] for band in layout["bands"]] == [(BENCHMARK_GROUP, 3), (REFERENCE_GROUP, 2)]
    assert len(layout["ys"]) == 5 and layout["span"] == pytest.approx(5.0 + 2.0 * po.GROUP_BAND)
    # 没有分组的文件：和不分组的版式完全一样。 / Without groups: exactly the ungrouped layout.
    assert po._row_layout(["", "", ""])["ys"] == [0.0, 1.0, 2.0]

    title = po.md_headline(data)
    clean = [data["systems"][i]["runs"]["npt"]["speedup"] for i in (1, 3)]
    assert "%s to %s faster" % (po._times(min(clean)), po._times(max(clean))) in title
    assert "on the %s (NPT): 2 clean runs of 3" % BENCHMARK_GROUP in title
    assert "the 1 flagged run gave %s" % po._times(flagged["speedup"]) in title
    assert title.endswith("reference systems: 2 clean, 0 flagged")

    rows = po._throughput_rows(systems, "npt")
    assert rows[1]["note"] == "note: GPU clock mismatch (ON / OFF %s)" % po._fmt(
        noted["clock_ratio_on_over_off"]
    )
    # 说明不改变这一行的画法：加速比照样是粗体，没有空心的点，也没有 flagged 这个词。
    # A note leaves the row as it is: the speedup stays bold, no marker is hollow, and the word
    # flagged does not appear.
    assert rows[1]["flag"] == "" and not rows[1]["quiet"] and rows[1]["hollow"] == []
    assert "flagged" not in rows[1]["label"]
    assert rows[2]["quiet"] and rows[2]["label"].endswith("flagged") and rows[2]["note"] == ""
    notes = po._md_notes(data, systems, remarks, reference=True)
    assert any(note.startswith("Notes are not flags") and "1 of 5 runs" in note for note in notes)

    for theme in ("light", "dark"):
        out = tmp_path / ("md_groups_%s.png" % theme)
        assert_figure(po.plot_md(data, str(out), theme), out, theme)
    table = list(csv.DictReader(open(po._csv_path(str(out), "dark"), encoding="utf-8")))
    by_name = {row["system"]: row for row in table}
    assert by_name["water_6.5nm"]["notes"] == "clock_mismatch"
    assert by_name["water_6.5nm"]["clean"] == "True" and by_name["water_6.5nm"]["flags_run"] == ""
    assert by_name["dhfr"]["group"] == REFERENCE_GROUP

    # 旧文件把 clock_mismatch 记在 flags.run 里、clean 为 false：图按文件说的当作标记。
    # An older file keeps clock_mismatch under flags.run with clean false: the figure takes the
    # file at its word and treats it as a flag.
    noted["notes"], noted["flags"]["run"], noted["clean"] = [], ["clock_mismatch"], False
    systems, _ = po._md_systems(data)
    row = po._throughput_rows(systems, "npt")[1]
    assert row["flag"] == "flagged: run clock mismatch" and row["note"] == "" and row["quiet"]
    assert "1 clean run of 3" in po.md_headline(data)

    # clock_mismatch 比的是两条路径的时钟：ON 没有跑的运行里这条说明没有意义，不写进那一行，也不
    # 进表格。
    # clock_mismatch compares the clocks of the two arms: in a run whose ON arm did not run the
    # note says nothing; it is written neither in the row nor in the table.
    lone = md_data(n_systems=2, ensembles=("npt",))
    set_on_clock(lone, 0, "npt", 1.3 * CLOCK_MHZ)
    assert lone["systems"][0]["runs"]["npt"]["notes"] == ["clock_mismatch"]
    del lone["systems"][0]["runs"]["npt"]["on"]
    systems, remarks = po._md_systems(lone)
    row = po._throughput_rows(systems, "npt")[0]
    assert row["note"] == "" and row["label"] == "ON not run" and remarks["noted"] == []


def test_fep_hamiltonian_check_and_model_panels(tmp_path: Path) -> None:
    """哈密顿量检查的子图读每个 lambda 状态上的值和限值，超出限值的点记成"在限值之外"（画成空心）；
    没有限值的文件用每一行自己的 within_limits。检查没过时标题说 ON 的自由能不可信。一个 Context
    服务全部窗口的运行里，模型给两种用法各一个结论。
    The Hamiltonian panel reads the values and the limits at every lambda state, and a value
    above its limit counts as outside (drawn hollow); a file without limits falls back to
    within_limits of each row. With a failed check the title says that the ON free energy is not
    to be trusted. In a run with one shared Context per arm the model has a verdict for each of
    the two modes."""
    data = fep_data(n_windows=4)
    series = po._hamiltonian_series(data, "rel_force_rmse")
    assert sorted(series) == ["pme", "prolate"] and len(series["prolate"]) == 4
    assert all(inside for _, _, inside in series["prolate"])
    # 能量差有正负，画的是绝对值。 / The energy difference is signed; its magnitude is drawn.
    assert [v for _, v, _ in po._hamiltonian_series(data, "rel_energy_diff")["pme"]] == [1.0e-5] * 4

    # 一个状态上 Prolate 的力误差超出限值：那个点在限值之外，检查没过。
    # The force error of Prolate exceeds its limit at one state: that point is outside, and the
    # check has failed.
    data["hamiltonian_check"][2]["prolate"].update(rel_force_rmse=9.0e-3, within_limits=False)
    data["hamiltonian_check_ok"] = False
    inside = [flag for _, _, flag in po._hamiltonian_series(data, "rel_force_rmse")["prolate"]]
    assert inside == [True, True, False, True]
    # 同一行的另外两个量仍然在各自的限值以内：逐个量判断，不是整行一起判。
    # The other two quantities of that row are still within their limits: the judgement is per
    # quantity, not per row.
    assert all(flag for _, _, flag in po._hamiltonian_series(data, "rel_energy_diff")["prolate"])
    assert "Hamiltonian check FAILED" in po.fep_headline(data)
    # 检查没过：自由能子图里 ON 的点和差值的点画成空心，数值后面跟着 flagged；OFF 的点不变。
    # With the failed check the ON dot and the dot of the difference in the free-energy panel
    # are hollow and their values are followed by the word flagged; the OFF dot stays as it is.
    dark = po.THEMES["dark"]
    fig = po.plt.figure(figsize=(4.0, 4.0), dpi=50)
    pair = [fig.add_axes((0.2, 0.6, 0.7, 0.3)), fig.add_axes((0.2, 0.15, 0.7, 0.3))]
    assert po._draw_dg(pair, dark, data).startswith("Hamiltonian check FAILED")
    assert marker_faces(pair[0]) == [dark["off"], dark["surface"]]
    assert marker_faces(pair[1]) == [dark["surface"]]
    words = [text.get_text() for axis in pair for text in axis.texts]
    assert sum(1 for text in words if text.endswith("  flagged")) == 2
    po.plt.close(fig)
    out = tmp_path / "fep_check_failed.png"
    assert_figure(po.plot_fep(data, str(out), "dark"), out)

    # 没有限值的文件：用每一行自己的 within_limits。
    # A file without limits: within_limits of each row is used.
    del data["hamiltonian_check_limits"]
    inside = [flag for _, _, flag in po._hamiltonian_series(data, "rel_energy_diff")["prolate"]]
    assert inside == [True, True, False, True]
    # 没有这项检查的文件：没有第四排，图照样画。
    # A file without the check: no fourth row, and the figure is still drawn.
    del data["hamiltonian_check"]
    assert po._hamiltonian_series(data, "rel_force_rmse") == {}
    out = tmp_path / "fep_no_check.png"
    assert_figure(po.plot_fep(data, str(out)), out)

    shared = fep_data(n_windows=4)
    once = {
        "off": {"context_s": 0.9, "first_use_s": 0.36, "first_sweep_s": 0.004},
        "on": {"context_s": 0.9, "first_use_s": 3.1, "first_sweep_s": 0.005},
    }
    fep_share_context(shared, once)
    c = po._fep_comparison(shared)
    solution = shared["comparison"]["time_to_solution"]
    bars = po._tts_bars(po.THEMES["dark"], c, po._fep_arms(shared))
    for arm in ("off", "on"):
        total = sum(seconds for _, seconds, _ in bars[arm])
        assert total == pytest.approx(solution["measured"][arm + "_s"])
        first_use = dict((name, seconds) for name, seconds, _ in bars[arm])["first use"]
        # 共用一个 Context：首次使用只付一次。 / A shared Context: the first use is paid once.
        assert first_use == pytest.approx(once[arm]["first_use_s"])
    own, other = po._mode_verdict(c["model"], "own"), po._mode_verdict(c["model"], "other")
    assert own == "break-even at %s ps per window" % po._count(
        solution["break_even_ps_per_window"]["shared"]
    )
    assert other == "break-even at %s ps per window" % po._count(
        solution["break_even_ps_per_window"]["per_window"]
    )


def test_structural_panels_from_frames_of_known_rmsd(tmp_path: Path) -> None:
    """结构子图：用已知 RMSD、RMSF 的合成帧（放大 + 随机旋转 + 平移 + 逐个原子卷回盒子）检查读帧、
    把分子接回去、最优叠合这三步；数值在 int16 量化的精度以内对得上。帧文件缺失、坏掉、没有
    C-alpha 时不画这一排，说明里写明原因，不抛异常。
    The structural panels: synthetic frames of known RMSD and RMSF (scaled, rotated at random,
    shifted, and wrapped into the box atom by atom) check the three steps of decoding the frames,
    making the molecule whole and superposing optimally; the numbers agree within the precision
    of the int16 quantisation. With the frames file missing, broken or without C-alpha atoms the
    row is left out and the notes say why; nothing raises."""
    json_path = validation_files(tmp_path)
    expected = frames_file(tmp_path, n_frames=12, n_residues=24, wrap=True)
    structure = po._structure(str(tmp_path))
    assert structure["reason"] == "" and structure["n_ca"] == 24
    assert structure["resid"] == list(range(1, 25))
    for arm in ("off", "on"):
        found = structure["arms"][arm]
        assert found["time_ps"] == [float(2 * k + 1) for k in range(12)]
        # 量化步长是 6 nm / 32767，约 0.002 Å；容差取 0.01 Å。
        # The quantisation step is 6 nm / 32767, about 0.002 Å; the tolerance is 0.01 Å.
        assert found["rmsd"] == pytest.approx(expected["rmsd"][arm], abs=0.01)
        assert found["rmsf"] == pytest.approx(expected["rmsf"][arm], abs=0.01)
    assert structure["arms"]["off"]["rmsd"][0] == pytest.approx(0.0, abs=1e-9)
    assert max(expected["rmsd"]["off"]) > 0.2  # 有东西可比 / there is something to compare

    # 只做刚体运动的轨迹：RMSD 和 RMSF 都是 0（叠合把旋转和平移完全去掉了）。
    # A trajectory of rigid motions only: RMSD and RMSF are zero (superposition removes the
    # rotation and the translation completely).
    rng = np.random.default_rng(3)
    reference = rng.normal(0.0, 1.0, (30, 3))
    frames = []
    for _ in range(5):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0.0:
            rotation[:, 0] = -rotation[:, 0]
        frames.append(reference @ rotation.T + rng.normal(0.0, 2.0, 3))
    rmsd, rmsf = po._rmsd_rmsf(np.array(frames))
    assert rmsd == pytest.approx(np.zeros(5), abs=1e-9)
    assert rmsf == pytest.approx(np.zeros(30), abs=1e-9)
    # 镜像不是旋转：镜像过的结构叠不上去。 / A mirror image is no rotation: it does not fit.
    mirrored = reference * np.array([-1.0, 1.0, 1.0])
    assert po._rmsd_rmsf(np.array([reference, mirrored]))[0][1] > 0.1

    out = tmp_path / "validation_structure.png"
    assert_figure(po.plot_validation(str(json_path), str(tmp_path), str(out)), out)
    # 标题只说两条路径是否一致；骨架离起始结构多远、轨迹多长写在导语里。
    # The title says whether the two arms agree; how far the backbone moved and how long the
    # trajectory is are in the lead.
    title, lead = po.validation_headline(str(json_path)), po.validation_lead(str(json_path))
    peak = "%s Å (OFF)" % po._fmt(max(expected["rmsd"]["off"]), ".1f")
    assert "RMSD" not in title and lead.startswith("ON − OFF: temperature ")
    assert "Cα RMSD from the first frame reaches at most %s" % peak in lead
    assert lead.endswith("over 23 ps.")
    table = out.with_suffix(".csv").read_text(encoding="utf-8")
    assert "ca_rmsd_from_first_frame_angstrom" in table and "ca_rmsf_angstrom" in table
    data = json.loads(json_path.read_text(encoding="utf-8"))
    runs = po._validation_runs(data, str(tmp_path))
    rows = po._validation_differences(data, runs)
    notes = po._validation_notes(data, runs, rows, structure)
    # 说明里写明轨迹多长、这个比较说明了什么又没说明什么。
    # The notes state the length of the trajectory and what the comparison does and does not show.
    told = next(note for note in notes if note.startswith("Structural panels"))
    assert "24 C-alpha atoms, 12 stored frames per arm over 23 ps" in told
    assert "They do not show that the two engines sample the same ensemble" in told

    # 只有一条路径有帧：只画那一条，说明里写明另一条没有帧。
    # Frames of one arm only: that arm alone is drawn, and the notes say that the other has none.
    frames_file(tmp_path, arms=("off",))
    structure = po._structure(str(tmp_path))
    assert list(structure["arms"]) == ["off"]
    notes = po._validation_notes(data, runs, rows, structure)
    assert any("No frames could be decoded for ON" in note for note in notes)
    out = tmp_path / "validation_one_arm_frames.png"
    assert_figure(po.plot_validation(str(json_path), str(tmp_path), str(out), "dark"), out)

    # 帧文件坏掉、没有 C-alpha、不存在：都不抛异常，原因写在 reason 里。
    # A broken frames file, one without C-alpha atoms and a missing one: none raises, and the
    # reason is kept.
    frames_path = tmp_path / "demo1_frames.json"
    broken = json.loads(frames_path.read_text(encoding="utf-8"))
    broken["arms"]["off"]["xyz"] = "not base64 !!"
    frames_path.write_text(json.dumps(broken), encoding="utf-8")
    assert "no arm with at least two decodable frames" in po._structure(str(tmp_path))["reason"]
    broken["atoms"]["name"] = ["O"] * len(broken["atoms"]["name"])
    frames_path.write_text(json.dumps(broken), encoding="utf-8")
    assert "fewer than four C-alpha atoms" in po._structure(str(tmp_path))["reason"]
    frames_path.write_text("{ this is not JSON", encoding="utf-8")
    assert "could not be read" in po._structure(str(tmp_path))["reason"]
    out = tmp_path / "validation_broken_frames.png"
    assert_figure(po.plot_validation(str(json_path), str(tmp_path), str(out)), out)
    frames_path.unlink()
    structure = po._structure(str(tmp_path))
    assert structure["arms"] == {} and "is not next to the JSON" in structure["reason"]
    notes = po._validation_notes(data, runs, rows, structure)
    assert any(note.startswith("No structural panels") for note in notes)
    assert "RMSD" not in po.validation_lead(str(json_path))


def test_incomplete_result_set_is_redrawn_in_both_themes(tmp_path: Path) -> None:
    """一份不完整的结果目录，像一次被打断的整夜测量留下的那样：demo2 带 "incomplete" 而且有被标记的
    运行，demo3 只有 complex 那一支（没有 solvent，也没有汇总），demo1 只有 OFF。python plot_on_off.py
    <目录> 在两种主题下都把认得的文件画出来，不抛异常；没有的图就是没有。
    An incomplete results folder, as an interrupted overnight measurement leaves it: demo2 carries
    "incomplete" and holds flagged runs, demo3 has the complex leg only (no solvent leg and no
    summary), and demo1 has OFF only. python plot_on_off.py <folder> draws every file it
    recognises in both themes and raises nothing; a figure that has no file is simply not there."""
    groups = (REFERENCE_GROUP, BENCHMARK_GROUP, BENCHMARK_GROUP)
    md = md_data(n_systems=3, ensembles=("npt",), groups=groups)
    set_on_clock(md, 1, "npt", 1.3 * CLOCK_MHZ)
    md["systems"][2]["runs"]["npt"]["off"]["repeats"][0]["host"]["cpu_canary_ratio"] = 1.7
    md_refresh(md)
    # 最后一个体系的 ON 还没跑：只有 OFF，结果文件带着 "incomplete"。
    # The ON arm of the last system has not run yet: OFF only, and the file carries "incomplete".
    del md["systems"][0]["runs"]["npt"]["on"]
    md_refresh(md)
    md["summary"]["n_requested"] = 5
    md["incomplete"] = {"last_step": "benzene_3.2nm NPT OFF repeat 2 of 2", "note": "in progress"}
    write_json(tmp_path, "demo2_md_on_off.json", md)
    leg = fep_unfinished(fep_data(n_windows=4), on_windows=1)
    leg["leg"] = "complex"
    write_json(tmp_path, "demo3_fep_complex.json", leg)
    validation_files(tmp_path, arms=("off",))

    for theme, suffix in (("light", ""), ("dark", "_dark")):
        written = po.redraw(str(tmp_path), theme)
        names = sorted(Path(path).name for path in written)
        assert names == [
            "demo1_simple_md%s.png" % suffix,
            "demo2_md_on_off%s.png" % suffix,
            "demo3_fep_complex%s.png" % suffix,
        ]
        for path in written:
            assert Path(path).stat().st_size > 0
            assert Path(path).with_suffix(".svg").stat().st_size > 0
    title = po.md_headline(md)
    assert "not finished" in title and "x faster" not in title
    systems, remarks = po._md_systems(md)
    notes = po._md_notes(md, systems, remarks, reference=True)
    assert "3 of the 5 requested results are on disk" in notes[0]
    assert "not finished (stage: sampling)" in po.fep_headline(leg)
    assert "only" in po.validation_headline(str(tmp_path / "demo1_simple_md.json"))
    # 只有一条路径：副标题不说"两个引擎"。 / One arm only: the sub-title does not say two engines.
    one = json.loads((tmp_path / "demo1_simple_md.json").read_text(encoding="utf-8"))
    scope = po._validation_subtitle(one, po._validation_runs(one, str(tmp_path)))
    assert scope.startswith("Stock OpenMM (OFF) only, one run") and "two engines" not in scope


def test_title_counts_a_run_without_a_speedup_and_names_a_failed_system() -> None:
    """标题里的个数和图里的行对得上：基准集里缺一条路径的运行不进加速比的范围，但标题说有一个；
    一个计时都没有的体系不画，说明里写出文件记下的原因。
    The counts of the title add up to the rows of the figure: a run of the benchmark set that
    lacks an arm stays out of the range of the speedups, but the title says that there is one; a
    system without any timing is not drawn, and the notes give the reason the file records."""
    groups = (REFERENCE_GROUP,) + (BENCHMARK_GROUP,) * 4
    data = md_data(n_systems=5, ensembles=("npt",), groups=groups)
    del data["systems"][1]["runs"]["npt"]["on"]
    md_refresh(data)
    data["systems"][2]["runs"] = {}
    data["systems"][2]["errors"] = {"npt": "SyntheticError: nothing was timed"}
    title = po.md_headline(data)
    assert "on the %s (NPT): all 2 runs clean" % BENCHMARK_GROUP in title
    assert "; 1 run without an ON / OFF speedup; reference systems: 1 clean, 0 flagged" in title
    systems, remarks = po._md_systems(data)
    assert [s["name"] for s in systems] == [
        "water_4.5nm",
        "water_6.5nm",
        "water_9.0nm",
        "benzene_3.2nm",
    ]
    notes = po._md_notes(data, systems, remarks, reference=True)
    assert any("Not shown: dhfr (failed: SyntheticError: nothing was timed)" in n for n in notes)
    assert any(note.startswith("No ON timing for water_4.5nm NPT") for note in notes)


def test_axis_ticks_and_labels_keep_clear_of_each_other() -> None:
    """排版里由数据决定的三件事：对数轴上标签会相碰的刻度去掉一些（整十倍的优先留下）；以 σ 为单位的
    子图把每一行的名字和数值写在坐标系外面，任何数值下都压不到零线；每个窗口的比值那根轴上，所有
    刻度标签的小数位数相同。
    Three things of the layout that depend on the data: ticks of a log axis whose labels would
    touch are thinned out (decades are kept first); the panel in units of σ writes the name and
    the value of every row outside the axes, where no value can make them cross the zero line;
    and on the axis of the per-window ratio every tick label has the same number of decimals."""
    ticks = [3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    fig = po.plt.figure(figsize=(2.0, 1.0), dpi=100)
    ax = fig.add_axes((0.1, 0.3, 0.8, 0.6))
    ax.set_xscale("log")
    ax.set_xlim(2.5, 40.0)
    kept = po._spaced_ticks(ax, ticks, po._plain)
    assert 10.0 in kept and 2 <= len(kept) < len(ticks)
    to_px = ax.get_xaxis_transform().transform
    boxes = []
    for value in kept:
        half = 0.5 * po._text_width(fig, po._plain(value), po.F_SMALL) * fig.dpi
        boxes.append((to_px((value, 0.0))[0] - half, to_px((value, 0.0))[0] + half))
    assert all(left[1] < right[0] for left, right in zip(boxes, boxes[1:], strict=False))
    # 宽的坐标系里一个都不去掉。 / In a wide axes none is dropped.
    fig.set_size_inches(14.0, 1.0)
    assert po._spaced_ticks(ax, ticks, po._plain) == ticks
    po.plt.close(fig)

    # 两行编出来的数（不是任何一次运行的结果）：一行远在 ±3σ 的轴外面，一行在零附近。
    # Two rows of invented numbers (the result of no run): one far outside the ±3σ axis, one
    # near zero.
    rows = [
        {"name": "far from zero", "unit": "kcal/mol", "digits": 2, "diff": 4.5, "z": 9.0},
        {"name": "near zero", "unit": "kcal/mol", "digits": 2, "diff": -0.07, "z": -0.3},
    ]
    fig = po.plt.figure(figsize=(6.0, 2.0), dpi=50)
    ax = fig.add_axes((0.45, 0.3, 0.5, 0.5))
    assert po._draw_sigma(ax, po.THEMES["light"], rows).endswith("shaded = within ±2σ")
    frame = ax.get_window_extent(fig.canvas.get_renderer())
    written = {text.get_text(): text for text in ax.texts}
    assert {"far from zero", "near zero"} <= set(written)
    assert "+4.50 kcal/mol = +9.0σ" in written and "−0.07 kcal/mol = −0.3σ" in written
    for text in written.values():
        assert text.get_window_extent(fig.canvas.get_renderer()).x1 <= frame.x0
    po.plt.close(fig)

    fig = po.plt.figure(figsize=(5.0, 4.0), dpi=50)
    axes = [fig.add_axes((0.2, 0.5, 0.7, 0.4)), fig.add_axes((0.2, 0.15, 0.7, 0.2))]
    assert po._draw_windows(axes, po.THEMES["dark"], fep_data(n_windows=6)).startswith("median")
    formatter = axes[1].yaxis.get_major_formatter()
    labels = [formatter(value, None) for value in axes[1].get_yticks()]
    assert len(labels) >= 2 and all(label.endswith("x") and "." in label for label in labels)
    assert len({len(label.split(".")[1]) for label in labels}) == 1
    po.plt.close(fig)
    # 条里的时间用轴的单位：轴是分钟时，一分钟以上的段不写成秒。
    # A time inside a bar uses the unit of the axis: on an axis in minutes a segment of a minute
    # or more is not written in seconds.
    assert po._span_text(119.0) == "119 s" and po._span_text(119.0, minutes=True) == "2.0 min"
    assert po._span_text(45.0, minutes=True) == "45 s"


def test_scaling_axis_starts_where_the_data_are() -> None:
    """加速比随体系大小的子图：数据离 1x 不远时纵轴从 1x 起（轴标题说明 1x 是什么）；数据都远在 1x
    之上时从数据下方的半整数起，副标题写明从哪里起；有体系变慢时从 0 起。
    The panel of the speedup against system size: the y-axis starts at 1x while the data lie near
    it (and the axis label says what 1x is); with all data far above 1x it starts at the
    half-integer below them and the sub-title says where; with a system that got slower it starts
    at zero."""

    def drawn(systems: list[Json]) -> tuple[float, str, str]:
        """画一次，返回纵轴的下端、轴标题、副标题。
        Draw once; return the lower end of the y-axis, its label and the sub-title."""
        fig = po.plt.figure(figsize=(7.0, 4.0), dpi=50)
        ax = fig.add_axes((0.15, 0.15, 0.8, 0.6))
        sub = po._draw_scaling(ax, po.THEMES["light"], systems, ["npt"])
        found = (ax.get_ylim()[0], ax.get_ylabel(), sub)
        po.plt.close(fig)
        return found

    systems, _ = po._md_systems(md_data(n_systems=3, ensembles=("npt",)))
    lowest = min(s["runs"]["npt"]["low"] for s in systems)
    low, label, sub = drawn(systems)
    assert 1.0 < low < lowest and low == math.floor(2.0 * low) / 2.0
    assert "1x = same speed" not in label and "(axis from %gx)" % low in sub

    run = systems[0]["runs"]["npt"]
    run.update(speedup=1.2, low=None, high=None, rep_min=None, rep_max=None)
    low, label, sub = drawn(systems)
    assert low == 1.0 and "1x = same speed" in label and "axis from" not in sub
    run["speedup"] = 0.8
    assert drawn(systems)[0] == 0.0


def test_scaling_panel_names_reference_points_and_keeps_names_off_lines() -> None:
    """加速比随体系大小的子图里的名字。一个参照体系的原子数夹在两个基准集体系之间、它的点又正好落在
    连线旁边：它一定有名字（参照体系总是写名字），它的标记用次要的颜色、小一号，不会被看成线上的
    顶点；任何一个名字都不压在 NVIDIA 公布范围那个虚线框的边上。数全部是编出来的。
    The names in the panel of the speedup against system size. A reference system whose atom
    count lies between two systems of the benchmark set, with its point right next to the
    connecting line: it has a name (a reference system is always named), its marker wears
    secondary ink and is a size smaller, so that it cannot pass for a vertex of the line; and no
    name lies on an edge of the dashed box of NVIDIA's published range. All numbers are
    invented."""
    groups = (REFERENCE_GROUP, BENCHMARK_GROUP, REFERENCE_GROUP, BENCHMARK_GROUP, BENCHMARK_GROUP)
    systems, _ = po._md_systems(md_data(n_systems=5, ensembles=("npt",), groups=groups))
    by_name = {system["name"]: system for system in systems}
    left, right, between = (by_name[name] for name in ("water_4.5nm", "water_6.5nm", "dhfr"))
    assert left["n_atoms"] < between["n_atoms"] < right["n_atoms"]
    # 把 dhfr 的加速比挪到连线上方一点点的地方（按对数横轴在两个邻居之间插值）。
    # The speedup of dhfr is moved to just above the line (interpolated between its two
    # neighbours on the log x-axis).
    share = math.log(between["n_atoms"] / left["n_atoms"])
    share /= math.log(right["n_atoms"] / left["n_atoms"])
    ends = [system["runs"]["npt"]["speedup"] for system in (left, right)]
    near = ends[0] * (1.0 - share) + ends[1] * share + 0.03
    run = between["runs"]["npt"]
    run.update(speedup=near, low=near - 0.05, high=near + 0.05, rep_min=near - 0.01)
    run.update(rep_max=near + 0.01)

    theme = po.THEMES["light"]
    fig = po.plt.figure(figsize=(7.5, 5.0), dpi=100)
    ax = fig.add_axes((0.12, 0.12, 0.84, 0.66))
    po._draw_scaling(ax, theme, systems, ["npt"])
    renderer = fig.canvas.get_renderer()
    names = {text.get_text(): text for text in ax.texts if text.get_text() in by_name}
    assert {"dhfr", "benzene_3.2nm"} <= set(names)
    # 参照体系的标记：次要的颜色，小一号。 / The marker of a reference system: secondary ink, a
    # size smaller.
    dots = [line for line in ax.lines if list(line.get_xdata()) == [float(between["n_atoms"])]]
    marker = next(line for line in dots if line.get_marker() == "o")
    assert po.matplotlib.colors.to_hex(marker.get_markerfacecolor()) == theme["text2"]
    assert marker.get_markersize() == po.OFF_LINE_PT
    # 框的四条边（显示坐标里是横平竖直的线段）不穿过任何一个名字的框。
    # None of the four edges of the box (axis-parallel segments in display coordinates) runs
    # through the box of a name.
    published = po.PUBLISHED
    (x0, y0), (x1, y1) = ax.transData.transform(
        [(published["atoms_low"], published["low"]), (published["atoms_high"], published["high"])]
    )
    for name, text in names.items():
        box = text.get_window_extent(renderer)
        for x in (x0, x1):  # 竖的两条边 / the two vertical edges
            crossed = box.x0 <= x <= box.x1 and box.y0 <= y1 and y0 <= box.y1
            assert not crossed, "%s lies on a vertical edge of the box" % name
        for y in (y0, y1):  # 横的两条边 / the two horizontal edges
            crossed = box.y0 <= y <= box.y1 and box.x0 <= x1 and x0 <= box.x1
            assert not crossed, "%s lies on a horizontal edge of the box" % name
    po.plt.close(fig)


def test_names_of_crowded_points_are_plainly_their_own() -> None:
    """挤在一起的点的名字。两个标记几乎重合时共用一个名字；紧挨着点、不用引线的名字离自己的点明显
    比离别的点近；带引线的名字，引线不穿过已经写好的名字，也不沿着一条范围线走。位置都是编出来的。
    The names of crowded points. Two markers that all but coincide share one name; a name next to
    its point, without a leader line, is plainly nearer to its own point than to any other; and
    the leader line of a name further out neither runs through a name written before nor along a
    range line. All positions are invented."""
    theme = po.THEMES["light"]

    # (1) 画出来的子图：两个体系的原子数和加速比几乎一样，它们的名字合成一个。
    # (1) The panel as drawn: two systems with nearly the same atom count and speedup get one
    # name between them.
    groups = (BENCHMARK_GROUP,) * 5
    systems, _ = po._md_systems(md_data(n_systems=5, ensembles=("npt",), groups=groups))
    by_name = {system["name"]: system for system in systems}
    first, twin = by_name["dhfr"], by_name["water_6.5nm"]
    twin["n_atoms"] = int(first["n_atoms"] * 1.004)
    twin["runs"]["npt"].update(first["runs"]["npt"])
    fig = po.plt.figure(figsize=(7.5, 5.0), dpi=100)
    ax = fig.add_axes((0.12, 0.12, 0.84, 0.66))
    po._draw_scaling(ax, theme, systems, ["npt"])
    written = [text.get_text() for text in ax.texts]
    assert "dhfr, water_6.5nm" in written
    assert "dhfr" not in written and "water_6.5nm" not in written
    po.plt.close(fig)

    # (2) 直接调用放名字的函数：一个 480 x 480 像素的坐标系，数据坐标 0 到 100。
    # (2) The function that places a name, called directly: axes of 480 x 480 pixels with data
    # coordinates from 0 to 100.
    fig = po.plt.figure(figsize=(6.0, 6.0), dpi=100)
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72.0  # 像素每 pt / pixels per pt
    unit = 480.0 / 100.0  # 像素每个数据单位 / pixels per data unit
    look = dict(fontsize=po.F_NOTE, color=theme["text2"])
    here = (50.0, 50.0)
    mx, my = ax.transData.transform(here)

    def gap(box: Any, marker: tuple[float, float]) -> float:
        """一个标记到一个框的距离（像素）。 / The distance of a marker from a box (pixels)."""
        dx = max(box.x0 - marker[0], marker[0] - box.x1, 0.0)
        dy = max(box.y0 - marker[1], marker[1] - box.y1, 0.0)
        return math.hypot(dx, dy)

    # 右边 12 pt 处还有一个标记：名字写在离它远的一侧，不用引线。
    # A second marker 12 pt to the right: the name goes to the side away from it, without a
    # leader line.
    other = (here[0] + 12.0 * scale / unit, here[1])
    markers = [(mx, my), tuple(ax.transData.transform(other))]
    wires: list[tuple[float, float]] = []
    placed = po._name_point(
        ax, theme, "left", here, [], [], markers, [0], False, wires=wires, **look
    )
    assert placed is not None and not wires
    box = placed[0].get_window_extent(renderer)
    assert gap(box, markers[0]) * po.NAME_MARGIN <= gap(box, markers[1])
    placed[0].remove()

    # 紧挨着点的一圈全被挡住（一圈障碍点），名字只能写到外圈、带引线。第一个候选在右上方：先让一个
    # 已经写好的名字的框挡在这条引线的路上，再换成一条沿着这个方向的范围线；两次名字都必须换到别处，
    # 引线不许碰它们。
    # The ring next to the point is blocked all round (a circle of obstacle points), so the name
    # has to go further out, with a leader line. The first candidate lies up and to the right:
    # first the box of a name written before stands in the way of that leader, then a range line
    # runs in its direction; both times the name has to go elsewhere and its leader must keep
    # clear of them.
    ring = [
        (mx + 12.0 * scale * math.cos(angle), my + 12.0 * scale * math.sin(angle))
        for angle in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    ]
    free = po._name_point(ax, theme, "name", here, ring, [], [(mx, my)], [0], False, **look)
    assert free is not None
    box = free[0].get_window_extent(renderer)
    assert (
        box.x0 > mx and box.y0 > my
    )  # 没有东西挡着时在右上方 / up and right when nothing is in the way
    free[0].remove()
    for line in list(ax.lines):
        line.remove()

    blocker = po.matplotlib.transforms.Bbox.from_extents(
        mx + 8.0 * scale, my + 8.0 * scale, mx + 11.0 * scale, my + 11.0 * scale
    )
    rail = [(mx + k * scale, my + k * scale) for k in np.arange(0.0, 40.0, 3.0)]
    for boxes, ranges in (([blocker], []), ([], rail)):
        wires = []
        placed = po._name_point(
            ax,
            theme,
            "name",
            here,
            ring,
            [],
            [(mx, my)],
            [0],
            False,
            ranges=ranges,
            boxes=boxes,
            wires=wires,
            **look,
        )
        assert placed is not None and wires, "the name needs a leader line here"
        box = placed[0].get_window_extent(renderer)
        assert not (box.x0 > mx and box.y0 > my), "the name stayed up and to the right"
        for x, y in wires if boxes else []:
            inside = blocker.x0 <= x <= blocker.x1 and blocker.y0 <= y <= blocker.y1
            assert not inside, "the leader runs through a name written before"
        if ranges:
            near = [
                1
                for x, y in wires
                if min(math.hypot(x - rx, y - ry) for rx, ry in rail) < 1.5 * scale
            ]
            assert len(near) <= po.LEADER_ON_RANGE
        placed[0].remove()
        for line in list(ax.lines):
            line.remove()
    po.plt.close(fig)


def test_footer_names_the_code_that_drew_the_figure() -> None:
    """脚注里 plot_on_off 的指纹是出图时现算的（磁盘上这份文件的 sha256 的前 16 位，和
    cupo_common.file_fingerprint 同一个约定），不是测量时记在 JSON 里的那个；测量时的代码列表里
    不再列 plot_on_off。
    The fingerprint of plot_on_off in the footer is computed when the figure is drawn (the first
    16 hex digits of the sha256 of the file on disk, the convention of
    cupo_common.file_fingerprint) and is not the one the JSON recorded with the measurement; the
    list of the code of the measurement no longer carries plot_on_off."""
    import hashlib

    live = po._own_fingerprint()
    assert live == hashlib.sha256(Path(po.__file__).read_bytes()).hexdigest()[:16]
    env = synthetic_environment("demo2_md_on_off.py")
    assert env["code"]["plot_on_off.py"][:8] != live[:8]
    for recorded in (env["code"]["plot_on_off.py"], "0000000000000000"):
        env["code"]["plot_on_off.py"] = recorded
        chunks = po._provenance(env)
        assert "drawn by plot_on_off %s" % live[:8] in chunks
        code = next(chunk for chunk in chunks if chunk.startswith("code "))
        assert "plot_on_off" not in code and recorded[:8] not in " ".join(chunks)
        assert "cupo_common 01234567" in code and "demo2_md_on_off 13579246" in code


def test_numbers_and_symbols_are_written_one_way() -> None:
    """数和符号的写法（这里的数都是编出来的，只用来检查格式）：秒数先舍入再选格式；比值在标题和
    子图里小数位数相同；边的名字用排版用的箭头；差值舍入到它的标准误的两位有效数字；并排的两个
    "平均值 ± 标准误" 小数位数相同；条形图和对数轴的刻度把数据夹在带标签的刻度之间。
    How numbers and symbols are written (the numbers here are invented and only exercise the
    formats): seconds are rounded before the format is chosen; a ratio has the same decimals in
    a title and in a panel; the name of an edge carries the typographic arrow; a difference is
    rounded to the two significant digits of its standard error; two "mean ± standard error"
    values set side by side share their decimals; the ticks of bars and of log axes hold the data
    between labelled ticks."""
    assert po._seconds(0.996) == "1.0 s" and po._seconds(0.5) == "0.50 s"
    assert po._seconds(19.96) == "20 s" and po._seconds(7.25) == "7.2 s"
    assert po._faster(6.283) == "6.28x faster" and po._faster(0.5) == "2.00x slower"
    assert po._faster(1.02) == "as fast (1.02x)" and po._faster(12.34) == "12.3x faster"
    assert po._arrow("lig_a -> lig_b [synthetic]") == "lig_a → lig_b [synthetic]"
    assert po._diff_text(247.3, 310.0) == "+250" and po._diff_text(-0.0234, 0.17) == "−0.02"
    assert po._diff_text(0.00157, 0.00045) == "+0.00157" and po._diff_text(0.5, None, 1) == "+0.5"
    assert po._pair_digits([0.061, 0.34], 1) == 2 and po._pair_digits([None, None], 1) == 1
    assert po._plus_minus(123.456, 0.061, 2) == "123.46 ± 0.06"
    assert po._bar_ticks(47.0, 5) == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    assert po._bar_ticks(3.3, 5)[-1] >= 3.3 > po._bar_ticks(3.3, 5)[-2]
    assert po._tick_below(640.0) == 500.0 and po._tick_below(1.7, fine=True) == 1.5
    # 哑铃图：最小的那个值的左边有一个带标签的刻度。
    # A dumbbell panel: a labelled tick lies left of its smallest value.
    systems, _ = po._md_systems(md_data(n_systems=3, ensembles=("npt",)))
    rows = po._throughput_rows(systems, "npt")
    cv = po._Canvas(po.THEMES["light"], 10.0)
    ax = cv.axes(2.5, 0.5, 7.0, 2.5)
    limits = po._dumbbell_limits(cv, [(ax, rows)])
    po._draw_dumbbell(ax, po.THEMES["light"], rows, limits, "ns/day", None, "")
    lowest = min(
        v for row in rows for arm in ("off", "on") for v in (row[arm]["lo"], row[arm]["mid"])
    )
    assert limits[0] < min(ax.get_xticks()) <= lowest
    po.plt.close(cv.fig)


def depiction_svg(grown: bool, drop_bond: bool = False) -> tuple[str, list[tuple[float, float]]]:
    """ligand_record 那个小配体的一份 RDKit 风格的 SVG（坐标是随手取的），和每个要画的原子"应该读
    出来"的位置：(svg, 位置)。环上的碳没有标签，键画到原子中心；氮带标签，接它的键在离它 10 个像素处
    停下；改变的那个原子（H 或 CH3 的碳）另有一个高亮的 ellipse。drop_bond 为真时少画最后一条键。
    An SVG in the style of RDKit for the small ligand of ligand_record (made-up coordinates) and
    the position that has to be read for every atom to draw: (svg, positions). The ring carbons
    carry no label and their bonds reach the atom centres; the nitrogen is labelled and the bonds
    to it stop 10 pixels short; the atom that changes (the H, or the carbon of CH3) has a
    highlight ellipse of its own. With drop_bond the last bond is left out."""
    # 环心在 (centre, centre)，每条键长 bond 个像素（都是随手取的整数）。
    # The ring is centred on (centre, centre) and every bond is bond pixels long (round numbers
    # picked at will).
    centre, bond, short = 100.0, 30.0, 10.0
    ring = [
        (
            round(centre + bond * math.cos(k * math.pi / 3.0), 1),
            round(centre + bond * math.sin(k * math.pi / 3.0), 1),
        )
        for k in range(6)
    ]
    nitrogen = (centre + 2.0 * bond, centre)
    # 改变的那个原子在氮的右上（CH3 的碳）或右下（H），离氮一个键长。
    # The atom that changes sits up and right of the nitrogen (the carbon of CH3) or down and
    # right of it (the H), one bond length away.
    rise = round(bond * math.sin(math.pi / 3.0), 1)
    last = (nitrogen[0] + bond / 2.0, nitrogen[1] - rise if grown else nitrogen[1] + rise)
    paths = []
    for k in range(6):
        (ax_, ay), (bx, by) = ring[k], ring[(k + 1) % 6]
        paths.append((k, k, (k + 1) % 6, ax_, ay, bx, by))
    # 键 0-6：两段首尾相接，在离氮 short 个像素处停下。
    # Bond 0-6: two segments that meet end to end and stop short pixels before the nitrogen.
    x_ring, x_mid, x_stop = centre + bond, centre + bond + short, nitrogen[0] - short
    paths.append((6, 0, 6, x_ring, centre, x_mid, centre))
    paths.append((6, 0, 6, x_mid, centre, x_stop, centre))
    if not drop_bond:
        # 键 6-7：从离氮 short 个像素处起，到改变的那个原子的中心。
        # Bond 6-7: from short pixels off the nitrogen to the centre of the atom that changes.
        ux, uy = (last[0] - nitrogen[0]) / bond, (last[1] - nitrogen[1]) / bond
        start = (round(nitrogen[0] + short * ux, 1), round(nitrogen[1] + short * uy, 1))
        paths.append((7, 6, 7, start[0], start[1], last[0], last[1]))
    body = "<ellipse cx='%.1f' cy='%.1f' rx='6.0' ry='6.0' class='atom-7' />\n" % last
    for number, i, j, x0, y0, x1, y1 in paths:
        body += "<path class='bond-%d atom-%d atom-%d' d='M %.1f,%.1f L %.1f,%.1f' />\n" % (
            number,
            i,
            j,
            x0,
            y0,
            x1,
            y1,
        )
    svg = "<svg width='240px' height='200px' viewBox='0 0 240 200'>\n%s</svg>\n" % body
    return svg, [*ring, nitrogen, last]


def test_ligands_hydrogens_groups_and_the_stored_depiction(tmp_path: Path) -> None:
    """配体怎么画（全部是编出来的小分子）：杂原子上的氢写出来（NH）；单独画的那个氢记着它接在哪个
    原子上，并且被挪到离那个原子至少一个键长、两个圆片半径的地方；改的那个基团认得出来时有名字，认不
    出来就没有；结果文件里带着能用的二维画法时用它的坐标，读不懂或者键对不上时退回三维坐标的投影。
    How the ligands are drawn (all of them invented small molecules): the hydrogens of a hetero
    atom are written (NH); a hydrogen drawn on its own knows the atom it sits on and is moved to
    at least one bond length and two disc radii from it; the group that changes has a name when
    it is recognised and none otherwise; the coordinates of the 2D depiction in the result file
    are used when it can be read, and the projection of the 3D coordinates when it cannot or when
    its bonds are not the bonds to draw."""
    before, after = ligand_record("lig_a", -9.0, grown=False), ligand_record("lig_b", -9.4, True)
    # 给氮再加一个两个配体共有的氢：骨架式里它写成 NH，不单独画。
    # One more hydrogen on the nitrogen, shared by both ligands: a skeletal formula writes it as
    # NH and does not draw it on its own.
    for ligand in (before, after):
        ligand["atoms"].append({"element": "H", "role": "core", "xyz_nm": [1.3, 0.9, 1.0]})
        ligand["bonds"].append([6, len(ligand["atoms"]) - 1, 1.0])
    points, atoms, bonds = po._ligand_points(before)
    assert [atom["label"] for atom in atoms] == ["", "", "", "", "", "", "NH", "H"]
    assert [atom["host"] for atom in atoms] == [None] * 7 + [6]
    assert [atom["label"] for atom in po._ligand_points(after)[1]][-2:] == ["NH", "CH$_{3}$"]

    # 单独画的氢离它的原子太近时被挪开：至少一个键长（这里环上的键长是 1），至少两个圆片半径。
    # A hydrogen drawn on its own that lies too close to its atom is moved away: by at least one
    # bond length (1 for the ring bonds here) and at least two disc radii.
    ring = [[math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0)] for k in range(6)]
    flat = np.array([*ring, [2.0, 0.0], [2.3, 0.3]])
    radius = math.sqrt(po.LONE_H_DISC / math.pi)
    for pt_per_unit, least in ((40.0, 1.0), (4.0, 2.0 * radius / 4.0)):
        moved = po._clear_lone_hydrogens(flat, atoms, bonds, pt_per_unit)
        assert np.hypot(*(moved[7] - moved[6])) == pytest.approx(least)
        assert moved[:7] == pytest.approx(flat[:7])
        # 方向还是原来那条键的方向（两个向量的叉积为零）。
        # The direction is still that of the bond (the cross product of the two vectors is zero).
        (ax_, ay), (bx, by) = moved[7] - moved[6], flat[7] - flat[6]
        assert ax_ * by - ay * bx == pytest.approx(0.0, abs=1e-9) and ax_ > 0.0
    # 键在这个平面里几乎没有长度（三维里它差不多垂直于投影平面）：方向取背离那个原子的其余邻居。
    # A bond with almost no length in this plane (in 3D it is nearly perpendicular to the plane
    # of projection): the direction points away from the other neighbours of that atom.
    flat[7] = [2.0, 0.01]
    moved = po._clear_lone_hydrogens(flat, atoms, bonds, 40.0)
    assert moved[7] == pytest.approx([3.0, 0.0])

    # 改的那个基团的名字：接在羰基碳上的甲基是 acetyl，多一个碳是 propionyl；没有羰基时是 methyl 和
    # ethyl；氮上的氢变成甲基（上面那个小配体）不在表里，没有名字。
    # The name of the group that changes: a methyl on a carbonyl carbon is acetyl and with one
    # more carbon propionyl; without the carbonyl they are methyl and ethyl; a hydrogen on a
    # nitrogen that becomes a methyl (the small ligand above) is not listed and gets no name.
    def chain(grown: bool, carbonyl: bool) -> Json:
        """X-C(=O)-CH3 或 X-CH2-CH3 这样的一小段（只有元素、角色和键）。
        A fragment such as X-C(=O)-CH3 or X-CH2-CH3 (elements, roles and bonds only)."""
        atoms_ = [{"element": e, "role": "core"} for e in ("N", "C", "O", "C", "H", "H")]
        bonds_ = [[0, 1, 1.0], [1, 2, 2.0 if carbonyl else 1.0], [1, 3, 1.0], [3, 4, 1.0]]
        bonds_.append([3, 5, 1.0])
        if grown:
            atoms_.append({"element": "C", "role": "unique"})
            bonds_.append([3, 6, 1.0])
            for k in range(3):
                atoms_.append({"element": "H", "role": "unique"})
                bonds_.append([6, 7 + k, 1.0])
        else:
            atoms_.append({"element": "H", "role": "unique"})
            bonds_.append([3, 6, 1.0])
        return {"atoms": atoms_, "bonds": bonds_}

    assert po._edge_groups([chain(False, True), chain(True, True)]) == ("acetyl", "propionyl")
    assert po._edge_groups([chain(False, False), chain(True, False)]) == ("methyl", "ethyl")
    assert po._edge_groups([before, after]) is None

    # 结果文件里的二维画法：读出来的位置和 SVG 里画的一致（纵轴翻成朝上）。
    # The 2D depiction of the result file: the positions read are those the SVG draws (with the
    # y-axis turned upwards).
    plain_b = ligand_record("lig_b", -9.4, grown=True)
    points, atoms, bonds = po._ligand_points(plain_b)
    svg, expected = depiction_svg(grown=True)
    found = po._depiction(dict(plain_b, svg=svg), atoms, bonds)
    assert found is not None and found.shape == (8, 2)
    assert found == pytest.approx(np.array(expected) * np.array([1.0, -1.0]), abs=0.2)
    # 没有 SVG、读不懂的 SVG、少一条键的 SVG：都返回 None，不抛异常。
    # No SVG, an SVG that cannot be read and one that lacks a bond: None each time, never an
    # exception.
    assert po._depiction(plain_b, atoms, bonds) is None
    assert po._depiction(dict(plain_b, svg="<svg><path d='nonsense'/></svg>"), atoms, bonds) is None
    broken, _ = depiction_svg(grown=True, drop_bond=True)
    assert po._depiction(dict(plain_b, svg=broken), atoms, bonds) is None

    # 汇总里两个配体都带着能用的画法时，图用它（说明里也这样写）；只有一个带着时两个都用投影。
    # When both ligands of the summary carry a usable depiction the figure uses it (and the notes
    # say so); when only one does, both are drawn from the projection.
    legs = {"complex": fep_data(seed=5), "solvent": fep_data(seed=6)}
    summary = binding_data(legs)
    assert not po._edge_change(summary)["depicted"]
    summary["edge"]["ligand_a"]["svg"] = depiction_svg(grown=False)[0]
    assert not po._edge_change(summary)["depicted"]
    summary["edge"]["ligand_b"]["svg"] = svg
    assert po._edge_change(summary)["depicted"] and po._edge_change(summary)["drawn"]
    engines = po._binding_engines(summary)
    notes = po._binding_notes(summary, engines, po._binding_comparison(summary, engines), [])
    assert any("the 2D depiction of both ligands stored in the result file" in n for n in notes)
    out = tmp_path / "binding_depiction.png"
    assert_figure(po.plot_binding(summary, None, str(out)), out)


def test_fep_panels_say_what_their_marks_are(tmp_path: Path) -> None:
    """demo3 一支的图里几个子图的细节。哈密顿量检查：每条限值旁边写"最大值 of 限值"，离限值不到 5 %
    的那条整十倍的网格线不画。重叠矩阵：相邻状态的重叠写在格子里。自由能曲线：下面一条是 ON 减 OFF。
    数全部是编出来的。
    Details of some panels of the figure of one demo3 leg. The Hamiltonian check: next to every
    limit the largest value is written "of" its limit, and a decade grid line within 5 % of a
    limit is not drawn. The overlap matrices: the overlap of neighbouring states is written in
    its cell. The free-energy profile: the strip below is ON minus OFF. All numbers are
    invented."""
    theme = po.THEMES["light"]
    data = fep_data(n_windows=4)
    # 把 Prolate 的力的限值放在整十倍上（编出来的数）：那条网格线不画。
    # The force limit of Prolate is put on a decade (an invented number): that grid line is
    # not drawn.
    data["hamiltonian_check_limits"]["prolate"]["rel_force_rmse"] = 1.0e-3
    fig = po.plt.figure(figsize=(15.0, 3.0), dpi=50)
    axes = [fig.add_axes((0.06 + 0.32 * k, 0.25, 0.26, 0.5)) for k in range(3)]
    sub = po._draw_hamiltonian(axes, theme, data)
    assert "labelled with the largest value of that limit" in sub and "hollow" not in sub
    words = [text.get_text() for text in axes[1].texts]
    assert "max 8.0e−6 of 1.0e−3" in words and "max 2.0e−4 of 3.0e−4" in words
    assert "●" in words and "◆" in words

    def grid_levels(ax: Any) -> list[float]:
        """这个坐标系里画成网格线的那些水平线的高度。
        The heights of the horizontal lines of this axes that are drawn as grid lines."""
        return sorted(
            float(line.get_ydata()[0])
            for line in ax.lines
            if line.get_color() == theme["grid"] and len(set(line.get_ydata())) == 1
        )

    assert grid_levels(axes[1]) == pytest.approx([1.0e-6, 1.0e-5, 1.0e-4, 1.0e-2])
    # 第三个小图里没有限值落在整十倍上：那里的网格线一条不少。
    # In the third small panel no limit lies on a decade: its grid lines are all there.
    assert grid_levels(axes[2]) == pytest.approx([1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2])
    po.plt.close(fig)

    fig = po.plt.figure(figsize=(6.0, 3.5), dpi=50)
    trio = [fig.add_axes((0.08, 0.3, 0.38, 0.55)), fig.add_axes((0.54, 0.3, 0.38, 0.55))]
    trio.append(fig.add_axes((0.2, 0.08, 0.6, 0.03)))
    sub = po._draw_overlap(trio, theme, data)
    assert sub.startswith("numbers = neighbour overlaps; smallest: OFF ")
    matrix = data["engines"]["off"]["overlap_matrix"]
    written = sorted(text.get_text() for text in trio[0].texts if text.get_text().startswith("."))
    assert written == sorted(("%.2f" % matrix[i][i + 1]).lstrip("0") for i in range(3))
    assert trio[0].get_xlabel() == "λ state" and trio[0].get_ylabel() == "λ state"
    po.plt.close(fig)

    fig = po.plt.figure(figsize=(5.0, 4.0), dpi=50)
    pair = [fig.add_axes((0.2, 0.5, 0.7, 0.4)), fig.add_axes((0.2, 0.15, 0.7, 0.22))]
    assert "below: ON − OFF" in po._draw_profile(pair, theme, data)
    profiles = [data["engines"][arm]["free_energy_profile"] for arm in ("off", "on")]
    expected = [on["dg_kcal_mol"] - off["dg_kcal_mol"] for off, on in zip(*profiles, strict=True)]
    drawn = next(line for line in pair[1].lines if len(line.get_xdata()) == 4)
    assert list(drawn.get_ydata()) == pytest.approx(expected)
    # 只有一条路径有曲线：下面那一条说明它需要两条路径，不画差值。
    # With the profile of one arm only the strip says that it needs both arms and draws nothing.
    del data["engines"]["on"]["free_energy_profile"]
    po.plt.close(fig)
    fig = po.plt.figure(figsize=(5.0, 4.0), dpi=50)
    pair = [fig.add_axes((0.2, 0.5, 0.7, 0.4)), fig.add_axes((0.2, 0.15, 0.7, 0.22))]
    assert po._draw_profile(pair, theme, data).endswith("no profile for ON")
    assert not pair[1].lines
    po.plt.close(fig)
    out = tmp_path / "fep_one_profile.png"
    assert_figure(po.plot_fep(data, str(out)), out)


# 不经过 pytest 直接运行：把每种数据画一遍到一个临时目录，全部画出来才打印 PASS。
# Run directly, without pytest: every kind of data is drawn once into a temporary folder, and
# PASS is printed only when all of them were drawn.
if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        po.DPI = 50
        legs = {"complex": fep_data(seed=5), "solvent": fep_data(seed=6)}
        frames_file(work)
        outputs = [
            po.plot_md(md_data(), str(work / "md.png")),
            po.plot_fep(fep_data(), str(work / "fep.png")),
            po.plot_binding(binding_data(legs), None, str(work / "binding.png")),
            po.plot_validation(
                str(validation_files(work)), str(work), str(work / "validation.png")
            ),
            po.plot_md(md_v1(md_data()), str(work / "md_v1.png")),
            po.plot_fep(fep_unfinished(fep_data()), str(work / "fep_sampling.png")),
            po.plot_md({}, str(work / "md_empty.png")),
        ]
        assert all(Path(path).stat().st_size > 0 for path in outputs)
    print("PASS: %d figures drawn / 画出了 %d 张图" % (len(outputs), len(outputs)))
