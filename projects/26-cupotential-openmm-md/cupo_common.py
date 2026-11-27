#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
cupo_common.py -- 三个 demo 共用的工具库 / the helper library shared by the three demos
=======================================================================================

[中文]
用途
    把 "cuPotential OFF" 和 "cuPotential ON" 两条路径封装成同一套接口：

        OFF = 原版 OpenMM:  openmm.NonbondedForce + openmm.LangevinMiddleIntegrator
                            (+ openmm.MonteCarloBarostat)，CUDA 平台
        ON  = cuPotential:  nv.NonbondedForce   + nv.LangevinMiddleIntegrator
                            (+ nv.MonteCarloBarostat)，同一个 CUDA 平台
        其中 nv = nv_openmm_plugin（NVIDIA cuPotential OpenMM 插件 v0.3.5）。

    check_env.py 和三个 demo 都通过本文件建体系、建模拟、计时、记录运行环境、写结果文件，所以
    两条路径用的是同一份力场参数、初始坐标/速度/盒子、时间步长、恒温恒压设置和去质心运动的间隔
    （make_sim 把 OFF 的 CMMotionRemover 换成和 nv 积分器同样的间隔，默认每 100 步一次）。
    除了"换成插件"本身，剩下的一处设置差别是：OFF 默认不打开 CUDA 平台的 DeterministicForces
    （官方 benchmark 给原版打开了它）；make_sim(stock_deterministic=True) 可以把它打开，对应
    demo1 / demo2 的 --stock-deterministic 选项。每条路径实际用到的设置都记在 Sim.notes 里。

怎么运行
    这是一个库，没有 main，不单独运行；各个脚本用 `import cupo_common as cc` 导入它，入口是那些脚本：
        bash in_env.sh python check_env.py              # WSL / Linux 终端
        bash in_env.sh python demo2_md_on_off.py
        Cursor：Terminal > Run Task... > "cuPotential: ..."（.vscode/tasks.json）；Cursor 连到 WSL
        （Remote-WSL）时也可以按 F5（.vscode/launch.json）。
    导入本模块有副作用，而且必须发生在 import openmm 之前：CUDA_CACHE_DISABLE=1、
    PYMBAR_DISABLE_JAX=1、PATH、AMBERHOME 当中缺少的会被补上（见 ensure_runtime_environment）；
    sys.stdout 和 sys.stderr 被改成按 UTF-8 输出（见 ensure_utf8_console：不这样做，Windows 控制台
    上打印第一个中文字符时 Python 就会崩溃）。导入时不创建 CUDA Context，也不写文件。

输入
    环境变量    CUPO_SIMULATE=1（等同 --simulate）、OPENMM_PLATFORM（强制使用某个平台）、
                CUPO_OPENMM_BENCHMARKS_DIR（dhfr / apoa1 的 PDB 所在目录）；CUDA_CACHE_DISABLE、
                PYMBAR_DISABLE_JAX、AMBERHOME 已经设置时保持原值
    文件        <conda 环境>/share/openmm/examples/benchmarks/ 下的 5dfr_solv-cube_equil.pdb 和
                apoa1.pdb（build_named("dhfr" | "apoa1")）；build_named("pdb:FILE") 指定的 PDB；
                /proc/cpuinfo 和 /proc/self/maps（环境记录）；cupo_sim.py（--simulate 时的模拟器）；
                本目录下的 cupo_common.py、cupo_alchemy.py、plot_on_off.py 和正在运行的脚本
                （environment_report 给它们算 sha256 指纹）
    外部程序    nvidia-smi（GPU 型号、驱动版本、显存、利用率、功耗、温度、时钟、功耗上限）

输出
    标准输出    say() / say_refusal() / banner() 打印的中英双语行
    标准错误    本模块自己不往这里写。插件在第一次使用时打印到 stderr 的行，会被 time_md 暂时截下来
                解析，再原样写回（见 capture_plugin_stderr）
    文件        本模块自己只在两个函数里写结果文件。write_json(path, obj)：先写 path.tmp 再换名成
                path；各 demo 用它写 results/ 下的 demo1_simple_md.json、demo2_md_on_off.json、
                demo3_fep_<leg>.json 和 demo3_fep_binding.json。output_dir()：建输出目录 results/
                （--simulate 时是 results_simulated/，--quick 时是 results_quick/），并在模拟运行的目录里写
                SIMULATED_NOT_CUPOTENTIAL.txt。另外，capture_plugin_stderr 在系统临时目录里用一个
                临时文件，用完就删。

单位
    不带单位的数一律按 OpenMM 的单位制：长度 nm、时间 ps、能量 kJ/mol、质量 amu、温度 K、压强 bar。
    时间步长用 fs，计时用 ms/step、ns/day 和秒，GPU 读数用 MiB、W、°C、MHz、%。变量名和结果的键
    都带单位后缀（_nm、_fs、_k、_bar、_kj_mol、_mib、_w、_c、_pct、_s）。

[English]
Purpose
    Wraps the "cuPotential OFF" and "cuPotential ON" paths behind one interface:

        OFF = stock OpenMM:  openmm.NonbondedForce + openmm.LangevinMiddleIntegrator
                             (+ openmm.MonteCarloBarostat) on the CUDA platform
        ON  = cuPotential:   nv.NonbondedForce   + nv.LangevinMiddleIntegrator
                             (+ nv.MonteCarloBarostat) on the same CUDA platform
        where nv = nv_openmm_plugin (the NVIDIA cuPotential OpenMM plugin, v0.3.5).

    check_env.py and the three demos build their systems and simulations, take their timings,
    record the environment and write their result files through this file, so both paths get
    the same force-field parameters, starting coordinates / velocities / box, time step,
    thermostat / barostat settings and centre-of-mass removal interval (make_sim replaces the
    OFF arm's CMMotionRemover by one with the interval of the nv integrator, every 100 steps by
    default). Apart from the plugin itself one difference in settings remains: by default the
    OFF arm runs without the CUDA platform's DeterministicForces (NVIDIA's benchmark switches it
    on for stock OpenMM); make_sim(stock_deterministic=True) switches it on, which is what the
    --stock-deterministic option of demo1 / demo2 does. What each arm really used is recorded in
    Sim.notes.

How to run
    This is a library without a main; it is not run on its own. The scripts import it with
    `import cupo_common as cc`, and the scripts are the entry points:
        bash in_env.sh python check_env.py              # WSL / Linux terminal
        bash in_env.sh python demo2_md_on_off.py
        Cursor: Terminal > Run Task... > "cuPotential: ..." (.vscode/tasks.json); with Cursor
        attached to WSL (Remote-WSL) F5 works as well (.vscode/launch.json).
    Importing the module has side effects, and it has to happen before "import openmm": those of
    CUDA_CACHE_DISABLE=1, PYMBAR_DISABLE_JAX=1, PATH and AMBERHOME that are missing are set (see
    ensure_runtime_environment); sys.stdout and sys.stderr are switched to UTF-8 output (see
    ensure_utf8_console: without it Python crashes on a Windows console at the first Chinese
    character it prints). The import creates no CUDA Context and writes no file.

Inputs
    environment    CUPO_SIMULATE=1 (same as --simulate), OPENMM_PLATFORM (forces a platform),
                   CUPO_OPENMM_BENCHMARKS_DIR (directory of the dhfr / apoa1 PDB files);
                   CUDA_CACHE_DISABLE, PYMBAR_DISABLE_JAX and AMBERHOME keep a value already set
    files          5dfr_solv-cube_equil.pdb and apoa1.pdb under
                   <conda env>/share/openmm/examples/benchmarks/ (build_named("dhfr" | "apoa1"));
                   the PDB named by build_named("pdb:FILE"); /proc/cpuinfo and /proc/self/maps
                   (environment record); cupo_sim.py (the simulator, with --simulate);
                   cupo_common.py, cupo_alchemy.py, plot_on_off.py in this directory and the
                   running script (environment_report takes their sha256 fingerprints)
    programs       nvidia-smi (GPU name, driver version, memory, utilisation, power,
                   temperature, clock, power limit)

Outputs
    stdout         the bilingual lines printed by say() / say_refusal() / banner()
    stderr         nothing of this module's own. The lines the plugin prints to stderr at first
                   use are captured for a moment by time_md, parsed and written back unchanged
                   (see capture_plugin_stderr)
    files          this module itself writes result files in two functions only.
                   write_json(path, obj) writes path.tmp and renames it to path; the demos use it
                   for demo1_simple_md.json, demo2_md_on_off.json, demo3_fep_<leg>.json and
                   demo3_fep_binding.json under results/. output_dir() creates the output
                   directory results/ (results_simulated/ with --simulate, results_quick/ with
                   --quick) and writes
                   SIMULATED_NOT_CUPOTENTIAL.txt into the directory of a simulated run. Besides,
                   capture_plugin_stderr uses one temporary file in the system's temporary
                   directory and removes it when done.

Units
    Bare numbers follow OpenMM's unit system: nm, ps, kJ/mol, amu, K, bar. Time steps are in fs,
    timings in ms/step, ns/day and seconds, GPU readings in MiB, W, deg C, MHz and %. Variable
    names and result keys carry the unit as a suffix (_nm, _fs, _k, _bar, _kj_mol, _mib, _w,
    _c, _pct, _s).

流程 / flow
    demo2 做一次测量时依次调用的函数；demo1、demo3 和 check_env.py 用的是其中一部分。
    The calls demo2 makes for one measurement, in order; demo1, demo3 and check_env.py use a
    subset.

    import cupo_common
        |   ensure_runtime_environment(): CUDA_CACHE_DISABLE=1 ..., ahead of "import openmm"
        v
    load_plugin() --> pick_platform() --> banner(), environment_report()
        |   the nv module    Plat: CUDA, "mixed" | "single"
        v
    build_named("water:3.2" | "benzene:3.2" | "dhfr" | "apoa1" | "pdb:FILE")  --> Built
        |
        v
    prepare_start()   stock OpenMM only: minimise, equilibrate at 2 fs         --> StartState
        |             (one starting state, shared by both arms)
        v
    +-- once per arm, ensemble and repeat -------------------------------------------------+
    |  wait_for_quiet_gpu(); host_snapshot() is the GPU quiet, is the CPU free: before     |
    |  with GpuSampler() as sampler:         nvidia-smi in the background                  |
    |      make_sim(start, "off")            stock force + stock integrator                |
    |      make_sim(start, "on")             on_blockers() -> swap_nonbonded() -> nv       |
    |          (one of the two)              barostat -> ccma_constraints() -> nv          |
    |                                        integrator, or the stock one as a recorded    |
    |                                        fallback                             --> Sim  |
    |      time_md(sim); sim.close()         first use (timed on its own), warm-up,        |
    |                                        calibration block (untimed), 8 timed blocks,  |
    |                                        median block                                  |
    |  sampler.summary(window=...)           GPU statistics of the timed section only      |
    |  gpu_quiet_state()                     the same check once the Context is released   |
    |  disturbed_verdict(before, after)      True | False | None (cannot tell)             |
    +--------------------------------------------------------------------------------------+
        |
        v
    write_json()  --> results/demo2_md_on_off.json
    其他入口用到的 / used by the other entry points: observables() (demo1),
    energy_and_forces() + compare_energy_forces() (ON 对 OFF 的单点对比 / single-point ON vs OFF),
    reference_single_point() + force_rmse_rel() (各引擎对收敛参考 / each engine against a converged
    reference), environment_report() + reproduce_command() (出处 / provenance)

本文件的分节 / sections of this file
    0  运行环境（赶在 import openmm 之前）、默认设置、输出辅助函数
       runtime environment (ahead of "import openmm"), defaults, output helpers
    1  加载插件 / loading the plugin
    2  平台与 GPU：pick_platform、安静检查和等待预算、主机快照、GpuSampler、环境报告
       platform and GPU: pick_platform, the quiet check and its wait budget, the host snapshot,
       GpuSampler, the environment report
    3  构建体系 / building systems
    4  体系检查与换力：on_blockers、ccma_constraints、swap_nonbonded
       checks and the force swap: on_blockers, ccma_constraints, swap_nonbonded
    5  共同的起始状态：prepare_start / the common starting state: prepare_start
    6  建 ON / OFF 两条路径：make_sim / building the ON and OFF arms: make_sim
    7  计时与观测量：截获插件的 stderr、time_md、单点对比、observables
       timing and observables: capturing the plugin's stderr, time_md, single-point comparisons,
       observables
    8  结果文件、命令行选项、重跑命令、横幅
       result files, command-line options, the reproduce command, banner

开发环境和设计依据 / development environment and design reasons
    本项目开发和测试用的环境（2026-11-25 和 26 日）：Windows 11 + WSL2 Ubuntu 24.04，NVIDIA
    RTX 5000 Ada 笔记本 GPU (16 GB)，Intel Core i9-13950HX，OpenMM 8.4.0，CUDA 13.4 的 NVRTC
    13.4.92，nv_openmm_plugin 0.3.5。
    The environment this project was developed and tested in (2026-11-25 and 26): Windows 11 +
    WSL2 Ubuntu 24.04, NVIDIA RTX 5000 Ada laptop GPU (16 GB), Intel Core i9-13950HX, OpenMM
    8.4.0, the NVRTC 13.4.92 of CUDA 13.4, nv_openmm_plugin 0.3.5.
    下面只写代码怎么做，以及这样做的公开依据或设计上的理由。作者自己的运行里测到、看到的东西不写在
    本文件里：cuPotential 是预发布软件，未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、
    基准、精度或功能数据（许可第 2.12 条，见 README 的许可说明）。这些量由你自己的运行写进
    results/。
    Below is only what the code does, with the public source or the design reason for it. What
    the author's own runs measured or showed is not in this file: cuPotential is pre-release
    software, and its performance, benchmark, accuracy or functionality data must not be
    distributed or disclosed to third parties without NVIDIA's prior written permission
    (section 2.12 of its licence; see the licence note in the README). Your own runs write
    those quantities into results/.
      * 驱动：CUDA 13.4 的 NVRTC 生成的 PTX 需要 R615 或更新的驱动（NVIDIA 的安装页
        https://docs.nvidia.com/cuda/cupotential/install；WSL2 下算数的是 Windows 一侧的驱动）。
        按上游 Dockerfile 的注释，OpenMM 用环境里的 nvrtc 编译它的内核，比这个 nvrtc 旧的驱动会
        拒绝这份 PTX（"a driver older than that nvrtc rejects the PTX with
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION"）；遇到这种情况，进程停在 pick_platform 的试探上，
        消息里带着这个错误码。
        Driver: the NVRTC of CUDA 13.4 writes PTX that needs driver R615 or newer (NVIDIA's
        install page https://docs.nvidia.com/cuda/cupotential/install; under WSL2 it is the
        Windows driver that counts). According to the comment in upstream's Dockerfile, OpenMM
        compiles its kernels with the environment's nvrtc, and "a driver older than that nvrtc
        rejects the PTX with CUDA_ERROR_UNSUPPORTED_PTX_VERSION"; when that happens the process
        stops at the probe of pick_platform, with this error code in the message.
      * JIT 磁盘缓存：本项目关着驱动的 JIT 磁盘缓存运行：导入本模块时会设置 CUDA_CACHE_DISABLE=1
        （见 ensure_runtime_environment）。请保持这个设置；banner 每次都把它打印出来。
        JIT disk cache: this project runs with the driver's JIT disk cache switched off:
        importing this module sets CUDA_CACHE_DISABLE=1 (see ensure_runtime_environment). Leave
        it set; banner prints the setting on every run.
      * 共享 GPU：同一块 GPU 上另有任务在计算时，它和被测的 Context 分享 GPU 的计算时间，这时量到的
        速度说的不只是被测的这条路径。所以测量前后都检查 GPU 是否安静（wait_for_quiet_gpu /
        gpu_quiet_state / disturbed_verdict），等待的总时间有上限（QUIET_WAIT_BUDGET_S）。一个持续的
        外来负载能通过 time_md"最后两块一致"的判据，所以这个检查不能省。
        Shared GPU: another job that computes on the same GPU shares its compute time with the
        Context under test, and a speed taken meanwhile does not describe the arm alone. Hence
        the quiet-GPU check before and after a measurement (wait_for_quiet_gpu / gpu_quiet_state
        / disturbed_verdict), with an upper bound on the total waiting (QUIET_WAIT_BUDGET_S). A
        steady foreign load passes the "last two blocks agree" test of time_md, so this check
        cannot be left out.
      * 第一次使用：插件的力把设备端的准备推迟到第一次使用（上游
        plugins/openmm/tests/test_compact_policy.py 的注释："Device setup (and backend selection)
        is deferred to first use"），带截断表达式的力还用到 libcupo 的表达式编译器（上游
        plugins/openmm/python/nv_openmm_plugin/_cufft_jit.py："NVRTC is also needed by libcupo's
        expression compiler"）。所以 make_sim 的 context_seconds 不是一条路径的全部启动开销，
        time_md 把第一步单独计时（first_use_seconds）；每次运行都把它记进结果，它在你的 GPU 上是
        多少，由你自己的结果来回答。
        First use: the plugin force defers its device set-up to the first use (the comment in
        upstream's plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend
        selection) is deferred to first use"), and a force with a cutoff expression also
        involves libcupo's expression compiler (upstream's
        plugins/openmm/python/nv_openmm_plugin/_cufft_jit.py: "NVRTC is also needed by libcupo's
        expression compiler"). context_seconds of make_sim is therefore not the whole start-up
        cost of an arm, and time_md times the first step on its own (first_use_seconds); every
        run records it in its results, and what it is on your GPU is for your own results to
        say.
      * 倒空间后端：插件在第一次使用时给两种后端现场计时并各选其一（打印这个选择的代码在上游
        plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu 的第 874 行和
        第 898-906 行）。选择出自运行时的计时，事先并不固定，所以 time_md 把它记成
        plugin_convolution。
        Reciprocal-space back end: at first use the plugin times two back ends on the spot and
        picks between them (the code that prints the choice is at lines 874 and 898-906 of
        upstream's plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu). A
        choice that comes from a timing at run time is not fixed in advance, hence time_md
        records it as plugin_convolution.
      * GPU 遥测：GpuSampler.summary 有三条规则：统计量只用计时区间里的样本；降频标志按原样判断并
        报告成比例；不可信的功耗读数丢弃并计数。每一条的理由写在 GpuSampler 的类说明里。一次测量
        期间 GPU 的时钟、标志、功耗和温度是多少，和这次测量一起记在结果文件里。
        GPU telemetry: GpuSampler.summary has three rules: the statistics use the samples of the
        timed interval only; throttle flags are judged at face value and reported as a fraction;
        implausible power readings are dropped and counted. The class docstring of GpuSampler
        gives the reason for each. What the clocks, flags, power and temperature of the GPU were
        during a measurement is recorded with that measurement in the result file.
      * ON 对 OFF 的单点一致性：按插件头文件 NonbondedForce.h 的说明，Prolate 分裂和 PME 的有限
        网格误差不同，两者不必一致到舍入误差；要和原版平台比较时，头文件点名的是 PME 分裂
        （swap_nonbonded 的 method 参数）。ON 对 OFF 的比较因此说明不了谁更准，所以另有
        reference_single_point，把各个引擎都和同一个收敛的参考比。
        Single-point agreement of ON with OFF: according to the plugin header NonbondedForce.h
        the Prolate splitting and PME have different finite-mesh errors and need not agree to
        round-off; the splitting the header names for a comparison with the stock platform is
        PME (the method argument of swap_nonbonded). A comparison of ON with OFF therefore
        cannot say which one is more accurate; hence reference_single_point, which compares
        every engine with one converged reference.

依据 / based on
    cuPotential v0.3.5 (https://github.com/NVIDIA/cuPotential)；下面引用的路径和行号都对照本项目
    upstream/ 目录里的 v0.3.5 副本核对过。
    cuPotential v0.3.5 (https://github.com/NVIDIA/cuPotential); the paths and line numbers cited
    below were checked against the v0.3.5 copy in this project's upstream/ directory.
      * plugins/openmm/samples/solvated_systems/sample.py   官方 ON/OFF 示例 / the official sample
      * plugins/openmm/tests/test_bench_plugin.py           官方 benchmark 的计时方法 / its timing
      * plugins/openmm/python/nv_openmm_plugin/__init__.py  Python 接口 / the Python API
      * plugins/openmm/cpp/openmmapi/include/nvopenmm/NonbondedForce.h   力的接口 / the force API
      * https://docs.nvidia.com/cuda/cupotential/nonbonded-force   文档里的限制 / documented limits

插件的硬性限制 / hard limits of the plugin
    每一条在本文件里都有对应的预防：--precision 只提供这两个选项（add_common_arguments），其余的由
    on_blockers、ccma_constraints 和 make_sim 在创建 Context 之前检查或处理。
    Each one has its guard in this file: --precision offers these two choices only
    (add_common_arguments); the others are checked or handled by on_blockers, ccma_constraints
    and make_sim before a Context is created.
      1. 只支持 CUDA 平台的 "single" / "mixed" 精度；插件的非键内核、积分器和恒压器都拒绝双精度。
         CUDA platform with "single" or "mixed" precision only; the plugin's nonbonded kernel,
         integrator and barostat all reject double precision.
      2. 源力必须是 PME 或 LJPME，Ewald 容差必须正好是 5e-4（NonbondedForce.h 的
         ForceErrorTolerance），PME 网格不能手动指定。
         The source force must use PME or LJPME, an Ewald tolerance of exactly 5e-4
         (ForceErrorTolerance in NonbondedForce.h) and a PME mesh that is not pinned.
      3. 盒子每个方向的宽度 >= 3 x 截断半径（元胞列表每个方向至少要 3 个格子）。
         Every box width >= 3 x cutoff (the cell list needs at least 3 cells per axis).
         创建时就太小：按插件测试 tests/test_device_fault_help.py 里的说明，这种主机端的失败会打印
         FATAL 并中止进程，Python 捕获不到，所以必须事先检查。
         Too small at creation: according to the plugin's tests/test_device_fault_help.py this
         host-side failure prints FATAL and aborts the process, which Python cannot catch; hence
         the pre-check.
         NPT 运行中收缩到下限以下：抛出异常 "box shrank below the direct-space cell-grid minimum"，
         所以 NPT 的预检查多留 3% 的余量（NPT_BOX_MARGIN）。
         Shrinking below the limit during an NPT run raises "box shrank below the direct-space
         cell-grid minimum", hence the extra 3 % the NPT pre-check asks for (NPT_BOX_MARGIN).
      4. nv 积分器只解 SETTLE（刚性三点水）和 SHAKE"星形"约束；遇到别的约束，真实插件在创建
         Context 时抛出 "... constraint(s) that require CCMA"。make_sim 先用 ccma_constraints()
         判断，再决定是否回退到"原版积分器 + nv 的力"，并把原因记在 notes 里。
         The nv integrator solves SETTLE (rigid three-site water) and SHAKE "star" constraints
         only; for anything else the real plugin raises "... constraint(s) that require CCMA" at
         Context creation. make_sim decides with ccma_constraints() beforehand whether to fall
         back to the stock integrator with the nv force, and records the reason in the notes.
      5. 使用 nv 积分器时必须先移除 System 里的 CMMotionRemover：它自己每 comFrequency 步去一次
         质心运动，留着原版的就会两个都执行。
         With the nv integrator the System's CMMotionRemover has to be removed first: the
         integrator removes centre-of-mass motion itself every comFrequency steps, and a stock
         remover left in place would run as well.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib
import json
import math
import os
import platform as _platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import IO, Any


# ==============================================================================================
# 0. 运行环境：必须在 import openmm 之前设置好 / runtime environment: set before "import openmm"
# ==============================================================================================
def ensure_runtime_environment() -> dict[str, str]:
    """补上 CUDA、pymbar、AmberTools 需要而当前缺少的环境变量，返回本次的改动（变量名 -> 新值）。
    Fill in the environment variables that CUDA, pymbar and AmberTools need and that are missing;
    return what this call changed (name -> new value).

    只补缺：已经设置的变量一律不动，所以想覆盖某一项，启动前自己设置它即可（例如
    CUDA_CACHE_DISABLE=0）。它必须在本进程第一个 CUDA Context 之前、import pymbar / openfe 之前
    执行，所以本模块在 import openmm 之前就调用它。每个变量的来由见函数体里的注释。
    Fills gaps only: a variable that is already set is left alone, so to override one, set it
    yourself before starting (for example CUDA_CACHE_DISABLE=0). It has to run before the first
    CUDA Context of the process and before pymbar / openfe are imported, which is why this module
    calls it ahead of "import openmm". The reason for each variable is given in the comments of
    the function body.

    返回 / Returns:
        本次设置的变量。键只可能是 CUDA_CACHE_DISABLE、PYMBAR_DISABLE_JAX、PATH、AMBERHOME；PATH
        对应的值是被放到最前面的那个目录，不是整个 PATH。什么都不缺时返回空字典。
        The variables this call set. The only possible keys are CUDA_CACHE_DISABLE,
        PYMBAR_DISABLE_JAX, PATH and AMBERHOME; the value for PATH is the directory that was put
        in front, not the whole PATH. An empty dict when nothing was missing.

    副作用 / Side effects:
        修改 os.environ（对本进程以及之后由它启动的子进程生效）。不创建 CUDA Context，不写文件。
        Changes os.environ (for this process and for the child processes it starts afterwards).
        Creates no CUDA Context and writes no file.
    """
    changed: dict[str, str] = {}

    # ---- CUDA_CACHE_DISABLE=1：本项目关着驱动的 JIT 磁盘缓存运行 ----
    # ---- CUDA_CACHE_DISABLE=1: this project runs with the driver's JIT disk cache off ----
    #   * 这个变量的作用（NVIDIA CUDA 文档的 "CUDA Environment Variables" 一节）：设成 1 时，即时
    #     编译的结果既不写进缓存，也不从缓存里读；缓存默认在 ~/.nv/ComputeCache。
    #   * 做法：在本进程第一个 CUDA Context 之前设置它（所以放在导入本模块时、import openmm 之前）；
    #     启动前已经设置的值保持不变。请保持 CUDA_CACHE_DISABLE=1：三个 demo 只在这个设置下运行和
    #     测试过。banner 每次都打印这个设置；设置被改掉时，它打印的那一行说明该留意什么。
    #   * 代价：没有缓存可用，每个进程每次创建 Context 都要把内核重新编译一遍。建 Context
    #     （make_sim）、第一次使用、预热、试跑和校准块都排在 time_md 的计时区间之前，都不计进速度
    #     （上游 plugins/openmm/samples/solvated_systems/sample.py 给预热的注释是
    #     "Warmup (GPU clock ramp + JIT)"；第一步由 first_use_seconds 单独记下）；开着缓存能省多少
    #     没有单独测过。
    #   * 上游仓库（v0.3.5，即本项目 upstream/ 里的副本）的源码、脚本和文档里搜不到对这个缓存的任何
    #     说明。
    #   * What the variable does (the section "CUDA Environment Variables" of NVIDIA's CUDA
    #     documentation): set to 1, no JIT-compiled binary code is added to the cache or retrieved
    #     from it; the cache is in ~/.nv/ComputeCache by default.
    #   * How: it is set before the first CUDA Context of the process (hence at the import of this
    #     module, ahead of "import openmm"); a value that was set before the start is kept. Leave
    #     CUDA_CACHE_DISABLE=1 set: the three demos were run and tested with this setting only.
    #     banner prints the setting on every run; when it was changed, the line banner prints says
    #     what to look out for.
    #   * Cost: with no cache to draw on, every Context creation of every process compiles its
    #     kernels again. Context creation (make_sim), the first use, the warm-up, the probe and
    #     the calibration block all come before the timed section of time_md and do not count
    #     towards the speed (upstream's plugins/openmm/samples/solvated_systems/sample.py labels
    #     its warm-up "Warmup (GPU clock ramp + JIT)"; first_use_seconds records the first step
    #     on its own); how much an enabled cache would save was not measured.
    #   * The upstream repository (v0.3.5, the copy in this project's upstream/) says nothing about
    #     this cache anywhere in its sources, scripts or documentation.
    #
    # ---- PYMBAR_DISABLE_JAX=1：预防措施，没有单独测量 / a precaution, not measured on its own ----
    # pymbar 在装有 JAX 时会导入并使用它，而本环境里装着带 CUDA 插件的 JAX（jax 0.12.1 和
    # jax_cuda13_plugin）。JAX 在 GPU 上默认会预先占用一大块显存（JAX 文档里的默认行为），那样它会
    # 和被测的 Context 抢显存，还会计入 memory_used_mib。demo3 的 MBAR 分析在 CPU 上做就够了。
    # pymbar imports and uses JAX when it is installed, and this environment has JAX with its CUDA
    # plugin (jax 0.12.1 and jax_cuda13_plugin). On a GPU JAX preallocates a large share of the
    # device memory by default (the documented default), which would compete with the Contexts
    # under test and be counted in memory_used_mib. The MBAR analysis of demo3 is fine on the CPU.
    for name, value in (("CUDA_CACHE_DISABLE", "1"), ("PYMBAR_DISABLE_JAX", "1")):
        if name not in os.environ:
            os.environ[name] = value
            changed[name] = value

    # ---- PATH / AMBERHOME ----
    # 从 Cursor 直接运行（只选了解释器，没有执行 conda activate）时，环境的 bin 目录不在 PATH 上，
    # AMBERHOME 也没有设置；而 AM1-BCC 电荷要调用 AmberTools 的 antechamber：它靠 PATH 被找到，
    # 又靠 AMBERHOME 找自己的文件。用 in_env.sh 启动时两者都已就绪，这里什么也不改。
    # Launched straight from Cursor (an interpreter is selected, "conda activate" never ran) the
    # env's bin directory is not on PATH and AMBERHOME is unset; AM1-BCC charges call AmberTools'
    # antechamber, which is found through PATH and finds its own files through AMBERHOME. Under
    # in_env.sh both are in place already and nothing changes here.
    bin_dir = os.path.dirname(sys.executable)
    on_path = [os.path.normpath(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if bin_dir and os.path.normpath(bin_dir) not in on_path:
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        changed["PATH"] = bin_dir
    if "AMBERHOME" not in os.environ and os.path.isfile(
        os.path.join(sys.prefix, "bin", "antechamber")
    ):
        os.environ["AMBERHOME"] = sys.prefix
        changed["AMBERHOME"] = sys.prefix
    return changed


# 导入本模块时执行一次。结果留着，是为了事后能查到本进程的环境被改过哪几项；启动前已经设置好的变量
# 不在里面。
# Runs once when this module is imported. The result is kept so that it can be looked up later
# which variables of this process were changed; a variable that was set before the start is not
# in it.
RUNTIME_ENVIRONMENT_CHANGES: dict[str, str] = ensure_runtime_environment()


def ensure_utf8_console() -> None:
    """把 sys.stdout 和 sys.stderr 改成按 UTF-8 输出、编码不了的字符用替代符；任何失败都忽略。
    Switch sys.stdout and sys.stderr to UTF-8 output with a replacement for characters that
    cannot be encoded; every failure is ignored.

    为什么需要：本项目的输出全部是中英双语。在 Windows 的控制台上，打印第一个中文字符
    时 Python 就以 UnicodeEncodeError 结束，除非事先把 stdout 改成 UTF-8。errors="replace" 再加
    一层保险：不管终端是什么编码，一条消息最坏只是显示成替代符，不会让一次测量中途结束。
    Why: every line this project prints is bilingual. On a Windows
    console the first Chinese character printed ends Python with UnicodeEncodeError unless
    stdout was switched to UTF-8 beforehand. errors="replace" is the second line of defence:
    whatever the terminal's encoding, a message can at worst show replacement characters; it can
    no longer end a measurement half-way.

    本模块在导入时、打印任何东西之前调用它一次。在导入 cupo_common 之前就要打印的入口脚本，要么
    先导入 cupo_common，要么自己先调用它。重复调用没有害处。
    This module calls it once at import, before anything is printed. An entry point that prints
    before it imports cupo_common has to import cupo_common first or call this function itself.
    Calling it again does no harm.

    副作用 / Side effects:
        修改 sys.stdout 和 sys.stderr 的编码设置（流对象本身不换）。流是 None、已经关闭，或者被
        换成了没有 reconfigure 方法的对象时，那个流保持原样。
        Changes the encoding settings of sys.stdout and sys.stderr (the stream objects stay). A
        stream that is None, closed, or replaced by an object without a reconfigure method is
        left as it is.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001  (None, closed or replaced stream: leave it alone)
            pass


ensure_utf8_console()

import numpy as np  # noqa: E402  (the environment above must be set first)
import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
from openmm import unit  # noqa: E402

# ---- 类型别名 / type aliases ----
# NvModule：名叫 nv 的参数接受的对象 —— nv_openmm_plugin 模块、模拟器 cupo_sim，或者只跑 OFF 时的
# 占位对象（只有 __version__）。这三者没有共同的基类，所以只能标成 Any。
# NvModule: what a parameter called nv accepts - the nv_openmm_plugin module, the simulator
# cupo_sim, or the stand-in object of an OFF-only run (a __version__ and nothing else). The three
# share no base class, hence Any.
NvModule = Any
# Logger：say(zh, en) 形式的输出函数。函数的 log 参数传 None 就是不输出。
# Logger: an output function of the form say(zh, en). Passing None as the log argument of a
# function silences it.
Logger = Callable[[str, str], None]

# ----------------------------------------------------------------------------------------------
# 默认设置 / defaults
# 来源（行号对照 upstream/ 里 v0.3.5 的 plugins/openmm/tests/test_bench_plugin.py）：
#   * 第 92-105 行：温度、摩擦、步长、截断、氢质量、预热步数、计时块步数
#   * 第 1179-1184 行：压强 1 bar、恒压器频率 25、约束容差 1e-5
#   * EWALD_TOLERANCE 是 NonbondedForce.h 的 ForceErrorTolerance；COM_FREQUENCY 是
#     nv.LangevinMiddleIntegrator 的 comFrequency 默认值
#   * MIN_BLOCKS、MAX_BLOCKS、NPT_BOX_MARGIN 是本项目自己定的
# Sources (line numbers refer to plugins/openmm/tests/test_bench_plugin.py of v0.3.5 in upstream/):
#   * lines 92-105: temperature, friction, time step, cutoff, hydrogen mass, warm-up steps and
#     steps per timed block
#   * lines 1179-1184: pressure 1 bar, barostat frequency 25, constraint tolerance 1e-5
#   * EWALD_TOLERANCE is the ForceErrorTolerance of NonbondedForce.h; COM_FREQUENCY is the default
#     comFrequency of nv.LangevinMiddleIntegrator
#   * MIN_BLOCKS, MAX_BLOCKS and NPT_BOX_MARGIN are this project's own
# ----------------------------------------------------------------------------------------------
TEMPERATURE_K = 300.0  # K；恒温器和恒压器的温度 / thermostat and barostat temperature
FRICTION_PER_PS = 1.0  # 1/ps；Langevin 摩擦系数 / Langevin friction coefficient
# fs。上游对 4 fs 的说明是 "needs HMR + constraints"：要配合氢质量重分配（HYDROGEN_MASS_AMU）和约束。
# fs. Upstream's note on the 4 fs step is "needs HMR + constraints": it goes together with hydrogen
# mass repartitioning (HYDROGEN_MASS_AMU) and constraints.
TIMESTEP_FS = 4.0
CUTOFF_NM = 0.9  # nm；非键相互作用的实空间截断 / real-space cutoff of the nonbonded interactions
EWALD_TOLERANCE = 5e-4  # 无量纲；插件只接受这个值 / dimensionless; the only value the plugin takes
HYDROGEN_MASS_AMU = 1.5  # amu；重分配之后氢原子的质量 / hydrogen mass after repartitioning
PRESSURE_BAR = 1.0  # bar；NPT 的目标压强 / target pressure of an NPT run
BAROSTAT_FREQUENCY = 25  # 步；两次体积移动之间的步数 / steps between two volume moves
CONSTRAINT_TOLERANCE = 1e-5  # 相对于约束长度 / relative to the constrained distance
# 两条路径去质心运动的间隔（步）。ON 交给 nv 积分器，OFF 用同样间隔的 CMMotionRemover（见 make_sim）。
# Steps between centre-of-mass removals in both arms: the nv integrator does it for ON, a
# CMMotionRemover of the same interval for OFF (see make_sim).
COM_FREQUENCY = 100
# 不计入速度的预热步数：越过启动阶段的瞬态和 GPU 升频（"GPU clock ramp" 是上游自己的说法）。其中的
# 第一步由 time_md 单独计时（first_use_seconds），因为插件把设备端的准备推迟到了第一次使用。
#   * 预热按步数算，所以它的墙钟时间取决于这条路径的速度：哪条路径快，它的预热就短。time_md 在
#     预热之后还会不计时地跑一个完整的校准块，两条路径因此都有一段按墙钟时间算的预热。
#   * 预热并不能替计时块"预先捕获" CUDA graph：整步 graph 只在一次 step(n) 调用内有效，每个计时块
#     都会重新捕获（见 time_md）。
# Warm-up steps that do not count towards the speed: they get past start-up transients and the GPU
# clock ramp ("GPU clock ramp" is upstream's own wording). time_md times the first of them on its
# own (first_use_seconds), because the plugin defers its device set-up to the first use.
#   * The warm-up is counted in steps, so its wall-clock length depends on the speed of the arm:
#     the faster an arm, the shorter its warm-up. After the warm-up time_md also runs one full
#     calibration block untimed, which gives both arms a warm-up measured in wall-clock time.
#   * The warm-up does not pre-capture the CUDA graph for the timed blocks: a whole-step graph
#     lives for one step(n) call only, so every timed block captures its own (see time_md).
WARMUP_STEPS = 500
# 每个计时块的步数下限；3000 是上游固定使用的步数（test_bench_plugin.py 的 PRODUCTION_STEPS）。
# time_md(min_block_seconds=...) 只会把块加长，这时两条路径的块长可以不同，也都不再是上游的 3000 步
# （理由和代价见 time_md）。块比 nvidia-smi 的采样间隔短得多时，整个计时区间里落不进几个样本，
# 所以 demo2 要求每块至少 2 s（--min-block-s）。
# Lower bound of the steps per timed block; 3000 is the fixed count upstream uses
# (PRODUCTION_STEPS in test_bench_plugin.py). time_md(min_block_seconds=...) only ever lengthens
# a block; the two arms may then run blocks of different lengths, neither of them upstream's 3000
# steps (time_md gives the reason and the cost). When a block is short next to the sampling
# interval of nvidia-smi, hardly any sample falls into the whole timed section; demo2 therefore
# asks for at least 2 s per block (--min-block-s).
BLOCK_STEPS = 3000
# 计时块的个数。两个数相等 = 固定块数：没有停止规则，每次测量的块数相同，合并统计时每次重复的权重
# 也就相同。以前的规则是"至少 5 块、最后两块一致就停、至多 8 块"：按那样的规则，一次重复如果迟迟
# 不稳定就要多跑几块，在合并的统计里反而占更大的权重。上游的 _stabilize 是另一种做法：相邻两次测量
# 相差不超过 5% 就停（最多 6 次），只报告最后一次。调用 time_md 时传 min_blocks < max_blocks，停止
# 规则仍然可用。
# The number of timed blocks. Two equal values = a fixed count: no stopping rule, the same number
# of blocks in every measurement, and therefore the same weight for every repeat in the pooled
# statistics. The earlier rule was "at least 5 blocks, stop once the last two agree, at most 8":
# under such a rule a repeat that does not settle runs more blocks and so weighs MORE in the
# pooled statistics. Upstream's _stabilize works differently: it stops once two consecutive
# measurements agree within 5 % (6 measurements at most) and reports the last one only. The
# stopping rule is still available by passing min_blocks < max_blocks to time_md.
MIN_BLOCKS = 8
MAX_BLOCKS = 8
# NPT 的预检查要求盒宽 >= 3 x 截断 x 这个系数：恒压器让盒子涨落，一旦缩到 3 x 截断以下，插件就抛出
# "box shrank below the direct-space cell-grid minimum"。3% 是本项目自己取的余量；它是否对所有体系都
# 够用没有测过。
# The NPT pre-check requires a box width >= 3 x cutoff x this factor: the barostat makes the box
# fluctuate, and once it shrinks below 3 x cutoff the plugin raises "box shrank below the
# direct-space cell-grid minimum". The 3 % is this project's own margin; whether it is enough for
# every system was not measured.
NPT_BOX_MARGIN = 1.03

HERE = os.path.dirname(os.path.abspath(__file__))  # 本文件所在的目录 / the directory of this file
# 输出目录用绝对路径：从 Cursor 启动时工作目录不一定是本项目目录。
# Output directories are absolute: launched from Cursor, the working directory need not be this
# project's directory.
DEFAULT_OUT = os.path.join(HERE, "results")
# --simulate 的结果另放一个目录：那里的 ON 是原版 OpenMM 冒充的，不能和实测结果混在一起（output_dir
# 负责把关）。
# Results of --simulate get a directory of their own: their ON arm is stock OpenMM standing in
# and must never be mixed with measurements (output_dir enforces it).
DEFAULT_OUT_SIMULATED = os.path.join(HERE, "results_simulated")
# --quick 的极短运行只检查流程，它的数字不是测量结果，所以也不和真实结果放在一起。
# A --quick run only checks the control flow; its numbers are not measurements, so it does not
# share a directory with real results either.
DEFAULT_OUT_QUICK = os.path.join(HERE, "results_quick")


def say(zh: str, en: str | None = None) -> None:
    """把一条消息打印成两行（"[中] ..." 和 "[EN] ..."）并立即刷新 stdout。
    Print one message as two lines ("[中] ..." and "[EN] ...") and flush stdout at once.

    en 为 None 或空串时只打印中文那一行。每次都刷新，是为了输出被重定向到文件时，进程中止
    （abort）也不会丢掉缓冲区里的最后几行。
    With en None or empty only the Chinese line is printed. Flushing every time keeps the last
    lines of a redirected log when the process is aborted with output still in the buffer.
    """
    print("[中] " + zh)
    if en:
        print("[EN] " + en)
    sys.stdout.flush()


def say_refusal(
    err: object,
    what_zh: str = "cuPotential 不能用于这个体系",
    what_en: str = "cuPotential cannot take this system",
) -> None:
    """打印一条"插件不接受这个体系"的原因，并立即刷新 stdout。
    Print one reason why the plugin does not take a system, and flush stdout.

    参数 / Args:
        err: 原因，通常是一个 CupoRefusal；它的文字本身已经是中英双语的，所以原样打印。
            The reason, normally a CupoRefusal; its text is bilingual already and is printed as
            it is.
        what_zh: 原因前面的那句话（中文）。 / The sentence that precedes the reason (Chinese).
        what_en: 同一句话的英文。 / The same sentence in English.
    """
    print("[中/EN] %s / %s:\n        %s" % (what_zh, what_en, err))
    sys.stdout.flush()


def output_dir(args: argparse.Namespace, simulate: bool) -> str:
    """确定并建好本次运行的输出目录，返回它的绝对路径；模拟结果和真实结果会混放时以 SystemExit 结束。
    Decide on and create the output directory of this run and return its absolute path;
    SystemExit when simulated and real results would end up in one directory.

    args.out 还是默认值时，目录按运行方式分开：真实运行 results/，--simulate 是
    results_simulated/，--quick（真实插件上的极短运行）是 results_quick/；两个选项同时给出时以
    --simulate 为准。用户自己指定的 --out 不会被替换。
    While args.out still has its default, the directory depends on the kind of run: results/ for
    a real run, results_simulated/ with --simulate, results_quick/ with --quick (a very short run
    on the real plugin); --simulate wins when both are given. An --out the user chose is never
    replaced.

    参数 / Args:
        args: 解析好的命令行参数；读 args.out 和（如果有）args.quick。
            The parsed command line; args.out and, when present, args.quick are read.
        simulate: 本次运行是否使用模拟器（见 simulate_requested）。
            Whether this run uses the simulator (see simulate_requested).

    返回 / Returns:
        输出目录的绝对路径；返回时目录已经存在。
        The absolute path of the output directory; it exists on return.

    抛出 / Raises:
        SystemExit: 真实运行指向一个带 SIMULATED_NOT_CUPOTENTIAL.txt 的目录；或者 --simulate 指向
            的目录里已有真实运行写的 demo*.json（其中 environment.simulated 是 false）。
            A real run points at a directory that carries SIMULATED_NOT_CUPOTENTIAL.txt; or
            --simulate points at a directory that already holds a demo*.json written by a real run
            (environment.simulated is false in it).

    副作用 / Side effects:
        把 args.out 改成返回的绝对路径；创建目录；--simulate 时在目录里（重新）写标记文件
        SIMULATED_NOT_CUPOTENTIAL.txt。
        Sets args.out to the returned absolute path; creates the directory; with --simulate
        (re)writes the marker file SIMULATED_NOT_CUPOTENTIAL.txt in it.
    """
    out = os.path.abspath(args.out)
    if simulate and out == os.path.abspath(DEFAULT_OUT):
        out = os.path.abspath(DEFAULT_OUT_SIMULATED)
    elif getattr(args, "quick", False) and out == os.path.abspath(DEFAULT_OUT):
        out = os.path.abspath(DEFAULT_OUT_QUICK)
    args.out = out
    os.makedirs(out, exist_ok=True)
    marker = os.path.join(out, "SIMULATED_NOT_CUPOTENTIAL.txt")
    if not simulate and os.path.exists(marker):
        # 真实结果不能写进装着模拟结果的目录 / real results must not go into a directory of simulated ones
        raise SystemExit(
            "[中] %s 里是 --simulate 的结果，请给真实运行换一个 --out 目录。\n"
            "[EN] %s holds the results of a --simulate run; choose another --out directory for a real run."
            % (out, out)
        )
    if simulate:
        for name in os.listdir(out):  # 反过来也一样：不覆盖真实结果 / and the other way round
            if name.startswith("demo") and name.endswith(".json"):
                try:
                    with open(os.path.join(out, name), encoding="utf-8") as fh:
                        real = json.load(fh).get("environment", {}).get("simulated") is False
                except (OSError, ValueError):
                    # 读不了或者不是 JSON 的文件不能证明这里有真实结果
                    # a file that cannot be read or is not JSON is no proof of a real result
                    real = False
                if real:
                    raise SystemExit(
                        "[中] %s 里已有真实运行的结果（%s），请给 --simulate 换一个 --out 目录。\n"
                        "[EN] %s already holds real results (%s); choose another --out directory for --simulate."
                        % (out, name, out, name)
                    )
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write(
                "这个目录里的所有文件都来自 --simulate 运行：ON 这一路是原版 OpenMM 冒充的，"
                "不是 cuPotential 的实测数据。\n"
                "Every file in this directory comes from a --simulate run: stock OpenMM stood in for the ON "
                "arm. Nothing here is a cuPotential measurement.\n"
            )
    return out


def percentile(values: Sequence[float], q: float) -> float:
    """values 的第 q 百分位数，在相邻的顺序统计量之间线性插值；空序列返回 nan。
    The q-th percentile of values, linearly interpolated between neighbouring order statistics;
    nan for an empty sequence.

    和 numpy.percentile 的默认方法（"linear"）是同一个定义；q = 50 就是中位数。本文件所有的中位数、
    p05 和 p95（计时块、GPU 读数）都用它算。样本少的时候，靠边的百分位数几乎就是极值：n 个值的 p95
    落在最大的两个值之间，只要 n <= 20。
    The definition of numpy.percentile's default method ("linear"); q = 50 is the median. Every
    median, p05 and p95 of this file (timed blocks, GPU readings) is computed with it. With few
    samples an outer percentile is nearly an extreme: the p95 of n values lies between the two
    largest ones whenever n <= 20.

    参数 / Args:
        values: 任意多个数；内部转成 float 并排序，传入的序列不变。
            Any number of values; converted to float and sorted internally, the argument is left
            untouched.
        q: 百分位，0 到 100（含两端）。 / The percentile, 0 to 100 inclusive.

    抛出 / Raises:
        ValueError: q 不在 0 到 100 之间。 / q is not between 0 and 100.
    """
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be between 0 and 100, got %r" % (q,))
    data = sorted(float(v) for v in values)
    if not data:
        return float("nan")
    position = (len(data) - 1) * q / 100.0
    low = math.floor(position)
    high = min(low + 1, len(data) - 1)
    return data[low] + (data[high] - data[low]) * (position - low)


class CupoRefusal(RuntimeError):
    """体系超出了插件接受的范围（见本文件开头的限制列表）；消息本身是中英双语的。
    The System is outside what the plugin accepts (see the limits at the top of this file); the
    message itself is bilingual.

    本文件里由 make_sim 和 swap_nonbonded 抛出（cupo_alchemy 和 demo 也用它）。它让调用者能在创建
    Context 之前就放弃 ON 这一路并用 say_refusal 说明原因，而不是让真实插件走到打印 FATAL、中止
    进程的那一步。
    Raised in this file by make_sim and swap_nonbonded (cupo_alchemy and the demos use it too). It
    lets a caller give up the ON arm before a Context is created and explain why with
    say_refusal, instead of letting the real plugin reach the point where it prints FATAL and
    aborts the process.
    """


# ==============================================================================================
# 1. 插件加载 / loading the plugin
# ==============================================================================================
def simulate_requested(flag: bool = False) -> bool:
    """是否使用模拟器：命令行给了 --simulate，或者环境变量 CUPO_SIMULATE=1。
    Whether to use the simulator: --simulate on the command line, or CUPO_SIMULATE=1 in the
    environment.

    只有这两种明确的请求能打开模拟器。真实插件加载失败时 load_plugin 直接结束进程，绝不悄悄换成
    模拟器：那样原版 OpenMM 的数字就会被当成 cuPotential 的。
    Only these two explicit requests switch the simulator on. When the real plugin fails to load,
    load_plugin ends the process and never falls back silently: stock OpenMM numbers would
    otherwise pass for cuPotential's.

    参数 / Args:
        flag: --simulate 选项的值。 / The value of the --simulate option.
    """
    return bool(flag) or os.environ.get("CUPO_SIMULATE") == "1"


def load_plugin(simulate: bool = False) -> ModuleType:
    """返回插件模块 nv：真实的 nv_openmm_plugin，或者 simulate 为真时的模拟器 cupo_sim。
    Return the plugin module nv: the real nv_openmm_plugin, or the simulator cupo_sim when
    simulate is true.

    参数 / Args:
        simulate: 为真时导入本目录下的 cupo_sim：它用原版 OpenMM 重现插件的 Python 接口和检查，
            只用来检查流程，它给出的数字不是 cuPotential 的测量结果。
            True imports cupo_sim from this directory: stock OpenMM behind the plugin's Python
            API and checks, for control-flow checks only; its numbers are not cuPotential
            measurements.

    返回 / Returns:
        模块对象；之后以 nv.NonbondedForce、nv.LangevinMiddleIntegrator、nv.MonteCarloBarostat
        的形式使用。
        The module object, used afterwards as nv.NonbondedForce, nv.LangevinMiddleIntegrator and
        nv.MonteCarloBarostat.

    抛出 / Raises:
        SystemExit: 真实插件导入不了，或者它的动态库加载失败；消息里带着原始错误和下一步该做什么。
            The real plugin cannot be imported or its libraries fail to load; the message carries
            the original error and what to do next.

    副作用 / Side effects:
        加载插件的动态库（上游 __init__.py 的说明：导入这个包就是向 OpenMM 注册插件内核的唯一入口）；
        不创建 CUDA Context。simulate 为真时可能把本目录加进 sys.path。
        Loads the plugin's shared libraries (upstream's __init__.py: importing the package is the
        one hook that registers the plugin's kernels with OpenMM); creates no CUDA Context. With
        simulate true this directory may be added to sys.path.
    """
    if simulate:
        # cupo_sim.py 在本文件旁边；导入本模块的脚本不一定在这个目录里（例如 tests/ 下的测试）。
        # cupo_sim.py sits next to this file; the script that imported this module need not live
        # in this directory (the tests under tests/, for example).
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import cupo_sim

        return cupo_sim
    try:
        nv = importlib.import_module("nv_openmm_plugin")
        # 这个包在 import 时"软"加载动态库：失败会被吞掉，import 照样成功。访问它的一个类会重新加载，
        # 这时才抛出真正的错误（上游 __init__.py 的 __getattr__）。所以在这里碰一下，让加载失败现在
        # 就暴露，而不是等到建第一个力的时候。
        # The package loads its libraries softly at import: a failure is swallowed and the import
        # still succeeds. Touching one of its classes retries the load and raises the real error
        # (__getattr__ in upstream's __init__.py). Hence the access here: a failed load shows up
        # now, not when the first force is built.
        nv.NonbondedForce  # noqa: B018  (the attribute access itself is the point)
    except Exception as err:  # noqa: BLE001  (any load error ends the run with one message)
        raise SystemExit(
            "\n[中] 无法加载 cuPotential 插件 nv_openmm_plugin：%s: %s\n"
            "     请先运行 `python check_env.py` 查看原因；没有 NVIDIA GPU 的机器可以加 --simulate 只检查流程。\n"
            "[EN] Cannot load the cuPotential plugin nv_openmm_plugin: %s: %s\n"
            "     Run `python check_env.py` for the reason; on a machine without an NVIDIA GPU add\n"
            "     --simulate to check the control flow only.\n"
            % (type(err).__name__, err, type(err).__name__, err)
        ) from err
    return nv


def is_simulator(nv: NvModule) -> bool:
    """nv 是不是模拟器 cupo_sim：看它有没有为真的 IS_SIMULATOR 属性。
    Whether nv is the simulator cupo_sim: decided by a true IS_SIMULATOR attribute.

    真实插件和只跑 OFF 时的占位对象都没有这个属性，所以对它们返回 False。
    Neither the real plugin nor the stand-in object of an OFF-only run has the attribute, so
    both give False.
    """
    return bool(getattr(nv, "IS_SIMULATOR", False))


def plugin_version(nv: NvModule) -> str:
    """插件的版本号字符串，例如 "0.3.5"；模拟器是 "0.3.5+sim"。
    The plugin's version string, e.g. "0.3.5"; "0.3.5+sim" for the simulator.

    真实插件读已安装包 nv-openmm-plugin 的元数据，也就是 pip / conda 实际装上的那个版本；元数据
    读不到时，以及对其他任何对象（模拟器、只跑 OFF 时的占位对象），返回它的 __version__，没有就是
    "unknown"。
    For the real plugin this is the metadata of the installed package nv-openmm-plugin, i.e. the
    version pip / conda really installed; when the metadata cannot be read, and for any other
    object (the simulator, the stand-in of an OFF-only run), it is the object's __version__, or
    "unknown" without one.
    """
    real = isinstance(nv, ModuleType) and nv.__name__ == "nv_openmm_plugin" and not is_simulator(nv)
    if not real:
        return str(getattr(nv, "__version__", "unknown"))
    try:
        from importlib.metadata import version

        return version("nv-openmm-plugin")
    except Exception:  # noqa: BLE001
        return str(getattr(nv, "__version__", "unknown"))


# ==============================================================================================
# 2. 平台与 GPU 信息 / platform and GPU information
# ==============================================================================================
@dataclass
class Plat:
    """一个试过确实可用的 OpenMM 平台，连同创建 Context 时要传的属性。
    An OpenMM platform that was tried and works, together with the properties to pass when a
    Context is created.

    由 pick_platform 创建。之后的每个 Context（prepare_start、make_sim）都用同一个 Plat，所以两条
    路径跑在同一个平台、同一种精度、同一块 GPU 上。
    Created by pick_platform. Every later Context (prepare_start, make_sim) uses the same Plat,
    so both arms run on the same platform, with the same precision, on the same GPU.
    """

    platform: mm.Platform
    # 创建 Context 时传入的属性：CUDA / OpenCL 上是 {"Precision": ...}，指定了设备时再加
    # "DeviceIndex"；CPU 平台上是空字典。
    # The properties passed to every Context: {"Precision": ...} on CUDA / OpenCL, plus
    # "DeviceIndex" when a device was chosen; an empty dict on the CPU platform.
    properties: dict[str, str]
    name: str  # "CUDA" | "OpenCL" | "CPU"
    # "mixed" | "single"；CPU 平台为 "cpu-default" / "cpu-default" on the CPU platform
    precision: str


def pick_platform(
    simulate: bool = False, precision: str = "mixed", device_index: str | int | None = None
) -> Plat:
    """选择 OpenMM 平台，并用一个单粒子 Context 证明它能用；没有可用平台时以 SystemExit 结束。
    Choose the OpenMM platform and prove with a one-particle Context that it works; SystemExit
    when no platform does.

    真实测量只接受 CUDA（插件只支持 CUDA 平台）；simulate 为真时依次尝试 CUDA、OpenCL、CPU。环境变量
    OPENMM_PLATFORM 一旦设置，就只尝试它指定的那一个平台，不管 simulate 是真是假。
    A real measurement accepts CUDA only (the plugin supports the CUDA platform only); with
    simulate true CUDA, OpenCL and CPU are tried in this order. Once the environment variable
    OPENMM_PLATFORM is set, only the platform it names is tried, whatever simulate is.

    驱动：CUDA 13.4 的 NVRTC 生成的 PTX 需要 R615 或更新的驱动（NVIDIA 的安装页
    https://docs.nvidia.com/cuda/cupotential/install）。按上游 Dockerfile 的注释，OpenMM 用环境里的
    nvrtc 编译它的内核，比这个 nvrtc 旧的驱动会以 CUDA_ERROR_UNSUPPORTED_PTX_VERSION 拒绝这份
    PTX；遇到这种情况，进程就停在这里的试探上，消息里带着这个错误码（CUDA Driver API 文档对它的
    解释：PTX 是由比驱动所支持的更新的编译器生成的）。
    Driver: the NVRTC of CUDA 13.4 writes PTX that needs driver R615 or newer (NVIDIA's install
    page https://docs.nvidia.com/cuda/cupotential/install). According to the comment in
    upstream's Dockerfile, OpenMM compiles its kernels with the environment's nvrtc, and "a
    driver older than that nvrtc rejects the PTX with CUDA_ERROR_UNSUPPORTED_PTX_VERSION"; when
    that happens the process stops at this probe, with this error code in the message (the CUDA
    Driver API documentation explains the code as PTX generated by a compiler newer than the
    driver supports).

    参数 / Args:
        simulate: 是否是模拟运行；只有这时才允许 OpenCL 和 CPU。
            Whether this is a simulated run; only then are OpenCL and CPU allowed.
        precision: CUDA / OpenCL 的 "Precision" 属性，"mixed" 或 "single"（插件只支持这两种）。
            The "Precision" property of CUDA / OpenCL, "mixed" or "single" (the two the plugin
            supports).
        device_index: CUDA / OpenCL 的 "DeviceIndex"；None 表示让 OpenMM 自己选设备。
            The "DeviceIndex" of CUDA / OpenCL; None lets OpenMM choose the device.

    返回 / Returns:
        Plat。CPU 平台没有精度属性，它的 precision 记为 "cpu-default"。
        A Plat. The CPU platform has no precision property; its precision reads "cpu-default".

    抛出 / Raises:
        SystemExit: 候选平台全都不可用；消息列出每个平台的错误和 OpenMM 记录的插件加载失败。
            None of the candidate platforms works; the message lists the error of each and the
            plugin load failures OpenMM recorded.

    副作用 / Side effects:
        在选中的平台上创建并立即释放一个单粒子的 Context；在 CUDA 上，这是本进程的第一个 CUDA
        Context。
        Creates and at once releases a one-particle Context on the chosen platform; on CUDA this
        is the first CUDA Context of the process.
    """
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    forced = os.environ.get("OPENMM_PLATFORM")
    order = [forced] if forced else (["CUDA", "OpenCL", "CPU"] if simulate else ["CUDA"])
    probe = mm.System()
    probe.addParticle(1.0)
    errors = []
    for name in order:
        if name not in names:
            errors.append("%s: not available in this OpenMM" % name)
            continue
        plat = mm.Platform.getPlatformByName(name)
        # "mixed" 需要设备支持双精度，有的 OpenCL 设备不支持，所以在 OpenCL 上再试一次 "single"。
        # 这条路只有 --simulate 或 OPENMM_PLATFORM=OpenCL 时才走得到。
        # "mixed" needs double precision on the device, which some OpenCL devices lack; hence the
        # second attempt with "single" on OpenCL. Reachable only with --simulate or
        # OPENMM_PLATFORM=OpenCL.
        tries = [precision, "single"] if name == "OpenCL" else [precision]
        for prec in tries:
            props = {}
            if name in ("CUDA", "OpenCL"):
                props["Precision"] = prec
                if device_index is not None:
                    props["DeviceIndex"] = str(device_index)
            try:
                ctx = mm.Context(probe, mm.VerletIntegrator(0.001), plat, props)
                del ctx
                return Plat(plat, props, name, prec if props else "cpu-default")
            except Exception as err:  # noqa: BLE001
                errors.append("%s (%s): %s" % (name, prec, err))
    hint = (
        ""
        if simulate
        else (
            "\n[中] 没有可用的 CUDA 平台。请运行 `python check_env.py`；或加 --simulate 只检查流程。"
            "\n[EN] No usable CUDA platform. Run `python check_env.py`, or add --simulate to "
            "check the control flow only."
        )
    )
    raise SystemExit(
        "OpenMM platform selection failed:\n  "
        + "\n  ".join(errors)
        + hint
        + "\n  plugin load failures: "
        + "; ".join(mm.Platform.getPluginLoadFailures() or ["none"])
    )


def nvidia_smi(fields: Sequence[str]) -> list[list[str]] | None:
    """调用一次 nvidia-smi 查询一组字段：每块 GPU 返回一行（字符串列表），查不到返回 None。
    Query nvidia-smi once for a set of fields: one row (a list of strings) per GPU, None when
    the query fails.

    参数 / Args:
        fields: --query-gpu 的字段名，例如 ["memory.used", "utilization.gpu"]。
            Field names of --query-gpu, e.g. ["memory.used", "utilization.gpu"].

    返回 / Returns:
        rows[i][j] 是第 i 块 GPU 的第 j 个字段，不带单位（--format=csv,noheader,nounits），首尾空白
        已去掉；数值仍然是字符串，读不到的值是 "[N/A]" 之类。找不到 nvidia-smi、它返回非零、20 秒内
        没有结束、或者没有任何输出时，返回 None。
        rows[i][j] is field j of GPU i without its unit (--format=csv,noheader,nounits) and
        without surrounding blanks; numbers are still strings, and a value that cannot be read
        appears as "[N/A]" or similar. None when nvidia-smi is not found, exits non-zero, does
        not finish within 20 s, or prints nothing.

    副作用 / Side effects:
        启动一个 nvidia-smi 子进程并等它结束；不创建 CUDA Context。
        Starts one nvidia-smi child process and waits for it; creates no CUDA Context.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:  # noqa: BLE001
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines()]


def smi_index(plat: Plat | None = None) -> int:
    """plat 的 GPU 在 nvidia-smi 里的序号：取平台 DeviceIndex 的第一个，没有就是 0。
    The nvidia-smi index of the GPU of plat: the first DeviceIndex of the platform, 0 without
    one.

    CUDA 的 DeviceIndex 和 nvidia-smi 的序号只有在 CUDA_DEVICE_ORDER=PCI_BUS_ID 时才一致（CUDA
    默认按 FASTEST_FIRST 排序，nvidia-smi 按 PCI 总线排序）；只有一块 GPU 的机器上两者都是 0。
    多 GPU 的机器不设这个变量，gpu_info、GpuSampler 和安静检查看的就可能是另一块 GPU。
    The CUDA DeviceIndex equals the nvidia-smi index only with CUDA_DEVICE_ORDER=PCI_BUS_ID (CUDA
    orders devices FASTEST_FIRST by default, nvidia-smi by PCI bus); with a single GPU both are
    0. On a multi-GPU machine without that variable gpu_info, GpuSampler and the quiet check may
    look at another GPU.

    参数 / Args:
        plat: pick_platform 的结果；None、没有 DeviceIndex 或者它不是整数时返回 0。
            The result of pick_platform; 0 for None, without a DeviceIndex, or when it is not an
            integer.
    """
    try:
        return int(str(plat.properties.get("DeviceIndex", "0")).split(",")[0])
    except (AttributeError, ValueError):
        return 0


def gpu_info(index: int = 0) -> dict[str, Any] | None:
    """nvidia-smi 报告的 GPU 名称、驱动版本、显存总量和已用量、温度；查不到时返回 None。
    GPU name, driver version, total and used memory and temperature as nvidia-smi reports them;
    None when the query fails.

    memory.used 是整块 GPU 上所有进程的用量，不是本进程的。WSL2 下还要注意两点：driver 是 Windows
    主机驱动的版本（WSL 里用的就是 Windows 的驱动），memory.used 也包含 Windows 一侧的程序。
    memory.used is the usage of every process on the device, not of this process. Under WSL2 two
    more things hold: the driver is the Windows host driver's version (WSL uses the Windows
    driver), and memory.used includes the programs on the Windows side.

    参数 / Args:
        index: nvidia-smi 里的 GPU 序号（见 smi_index）。
            The GPU index as nvidia-smi counts (see smi_index).

    返回 / Returns:
        {"name": str, "driver": str, "memory_total_mib": float | None,
        "memory_used_mib": float | None, "temperature_c": float | None}；数值读不出来（"[N/A]"）时
        是 None。没有 nvidia-smi、查询失败或没有第 index 块 GPU 时，整个返回值是 None。
        The dict above; a number that cannot be read ("[N/A]") is None. The whole result is None
        without nvidia-smi, when the query fails, or when there is no GPU number index.
    """
    rows = nvidia_smi(["name", "driver_version", "memory.total", "memory.used", "temperature.gpu"])
    if not rows or index >= len(rows):
        return None
    name, driver, total, used, temp = rows[index]

    def num(x: str) -> float | None:
        """nvidia-smi 的一个单元格读成浮点数；"[N/A]" 之类返回 None。
        One nvidia-smi cell as a float; None for "[N/A]" and the like."""
        try:
            return float(x)
        except ValueError:
            return None

    return {
        "name": name,
        "driver": driver,
        "memory_total_mib": num(total),
        "memory_used_mib": num(used),
        "temperature_c": num(temp),
    }


# 判断"GPU 上还有别的任务在算"的门槛（utilization.gpu，%）：本进程不持有 Context 时利用率高于它，
# 就算有外来负载。
#   * 为什么要有这个检查：同一块 GPU 上另有任务在计算时，它和被测的 Context 分享 GPU 的计算时间，
#     这时量到的速度说的不只是被测的这条路径，不能当作测量结果。
#   * 为什么只看利用率、不看显存：utilization.gpu 是采样周期里有内核在运行的时间比例。一个只占着显存、
#     没在计算的任务不占 GPU 的计算时间；它占的显存会出现在记录下来的 memory_used_mib 里，但不算干扰。
#   * 15 这个数值是本项目自己取的。
# The limit (utilization.gpu, %) that decides "another job is computing on the GPU": a utilisation
# above it while this process holds no Context counts as a foreign load.
#   * Why the check exists: another job that computes on the same GPU shares its compute time with
#     the Context under test, and a speed taken meanwhile does not describe the arm alone - it
#     cannot count as a measurement.
#   * Why utilisation is judged and memory is not: utilization.gpu is the share of the sample
#     period during which a kernel was running. A job that only holds memory and does not compute
#     takes no compute time from the GPU; the memory it holds shows up in the recorded
#     memory_used_mib but is not a disturbance.
#   * The value 15 is this project's own choice.
QUIET_GPU_UTILIZATION_PCT = 15.0
# 一次安静检查读几次 nvidia-smi、相邻两次之间隔多少秒（gpu_foreign_load 的默认值）。第一次读数只读
# 不判，所以参与判断的是后 3 次。两个数都是本项目自己取的；这样的检查能发现多短的突发负载，没有
# 测过。
# How many nvidia-smi readings one quiet check takes, and how many seconds lie between two of them
# (the defaults of gpu_foreign_load). The first reading is taken but not judged, so three readings
# decide. Both values are this project's own choice; how short a burst of load such a check can
# catch was not measured.
QUIET_CHECK_SAMPLES = 4
QUIET_CHECK_PAUSE_S = 0.5
# 第一次（不判的）读数和第二次读数之间至少隔多少秒。nvidia-smi 自己的说明里，utilization.gpu 的采样
# 周期最长是 1 s；隔满这么久，本进程刚释放的 Context 留下的尾巴才不会落进第一个参与判断的读数。只隔
# 0.5 s 不够保险：测量一结束就做的那次检查会把自己的尾巴看成外来负载，把一次干净的测量判成受干扰。
# 1.0 取的是说明里的上限。在 GPU 上、紧跟一次真实测量之后，这个间隔够不够，还没有验证过。
# 加上它，一次检查的用时是 1.0 + 2 x 0.5 s 的等待，再加 4 次 nvidia-smi 调用。
# The least time in seconds between the first (unjudged) reading and the second one. By
# nvidia-smi's own help text the sample period of utilization.gpu is at most 1 s; only after that
# long can the tail of the Context this process has just released no longer fall into the first
# judged reading. 0.5 s would not be safe: the check made right after a measurement would take its
# own tail for a foreign load and call a clean measurement disturbed. 1.0 is the upper bound from
# the help text. Whether the gap is enough on the GPU right after a real measurement has not been
# verified yet.
# With it one check takes 1.0 + 2 x 0.5 s of pauses plus four nvidia-smi calls.
QUIET_CHECK_SETTLE_S = 1.0
# 整个进程用来"等 GPU 安静下来"的总预算（秒）；wait_for_quiet_gpu 每等一秒，就从里面扣一秒。
#   * 为什么要有（2026-11-26 的基准审计）：以前只限制单次等待（--wait-quiet-s，默认 900 s），不限制
#     总量。一次测量被判受干扰就重测，每次重测之前又可以再等 900 s；审计按当时的代码算出，最坏情况下
#     demo2 一共能等约 30 小时，demo3 约 16.5 小时。GPU 和别的任务共用、对方又一直算下去的话，
#     一次无人值守的运行到早上也不会有结果。
#   * 预算用完之后不再等：检查一次就返回，测量照常进行，受了干扰就如实标记出来。
#   * 1800 是本项目自己取的；命令行上对应 --max-total-wait-s（见 set_quiet_wait_budget）。
# The total budget (seconds) one process has for "waiting until the GPU is quiet"; every second
# wait_for_quiet_gpu waits is taken from it.
#   * Why it exists (the benchmark audit of 2026-11-26): only a single wait used to be limited
#     (--wait-quiet-s, 900 s by default), not the total. A measurement found disturbed is repeated,
#     and every repetition may wait another 900 s; for the code of that day the audit worked out a
#     worst case of about 30 hours of waiting in demo2 and 16.5 hours in demo3. On a GPU shared
#     with other jobs, with one of them computing on and on, an unattended run would have no
#     result by the morning.
#   * Once the budget is used up there is no more waiting: one check, then the function returns,
#     the measurement goes ahead and is flagged as disturbed if it was.
#   * 1800 is this project's own choice; on the command line it is --max-total-wait-s (see
#     set_quiet_wait_budget).
QUIET_WAIT_BUDGET_S = 1800.0
# 判断"CPU 被别的程序抢占"的门槛：host_snapshot 的 cpu_canary_ratio 高于它，这次测量就该标记为
# cpu_contention（demo 负责标记）。1.3 是本项目自己取的。
# The limit for "the CPU is contended": a measurement whose host_snapshot shows a cpu_canary_ratio
# above it should be flagged as cpu_contention (the demos do the flagging). 1.3 is this project's
# own choice.
CPU_CONTENTION_RATIO = 1.3
# host_snapshot 的"金丝雀"循环的迭代次数，固定不变，这样同一个进程里的各次读数可以互相比较。本机实测
# （2026-11-26，Python 3.12.16，i9-13950HX）：系统负载 0.8 时，100 万次迭代用 17.8 到 18.6 ms，
# 按比例 150 万次是 27 到 28 ms；另一次在系统负载 10（别的 CPU 任务在跑）时直接量 150 万次，是
# 38.5 和 39.5 ms。
# The iteration count of host_snapshot's "canary" loop; it is fixed so that the readings of one
# process can be compared with each other. Measured here (2026-11-26, Python 3.12.16,
# i9-13950HX): at a load average of 0.8 one million iterations took 17.8 to 18.6 ms, which scales
# to 27 to 28 ms for 1.5 million; measured directly at a load average of 10 (other CPU jobs
# running), 1.5 million took 38.5 and 39.5 ms.
CPU_CANARY_ITERATIONS = 1_500_000
# 一次金丝雀读数连续跑几圈（取最快的一圈，见 _cpu_canary_ms）。为什么不是一圈，本机实测
# （2026-11-26 傍晚，机器上没有别的任务，系统负载约 0.6；每次读数前等 0.4 s，和 demo 里测量之前的
# 等待相仿）：
#   * 只跑一圈：460 次读数里有 64 次（约 14 %）超过最快一圈的 1.3 倍，最慢到 1.6 倍。那是线程刚被
#     唤醒、核还在升频时的读数，不是 CPU 被抢占；照这个比例，一次安静的 demo2 里每 7 次测量就有 1 次
#     被误标成 cpu_contention。
#   * 连跑 5 圈取最快：同样的 310 次读数里 0 次超过 1.3，最大 1.106，中位数 1.058。
#   * 连跑 3 圈取最快：有一轮 100 次里 14 次在 1.47 到 1.52 之间（三圈都慢；那一轮里单圈读数有
#     99 次超过 1.3，机器当时的状态和别的几轮不同）。那一轮没有用 5 圈重测，5 圈在那种状态下够不够
#     没有数据。
# 5 圈约占用一个核 135 ms。
# How many loops one canary reading runs back to back (the fastest counts, see _cpu_canary_ms).
# Why not one, measured here (the evening of 2026-11-26, nothing else running, load average
# about 0.6; 0.4 s of waiting before each reading, much like the waits before a measurement in
# the demos):
#   * one loop: 64 of 460 readings (about 14 %) were above 1.3 times the fastest loop, up to 1.6
#     times. Those are readings of a thread that has just woken up on a core still raising its
#     clock, not of a contended CPU; at that rate one measurement in seven of a quiet demo2 would
#     be flagged cpu_contention wrongly.
#   * the fastest of 5 loops: 0 of the same 310 readings above 1.3, the largest 1.106, the median
#     1.058.
#   * the fastest of 3 loops: in one series 14 of 100 readings were between 1.47 and 1.52 (all
#     three loops slow; in that series 99 single-loop readings were above 1.3, so the machine was
#     in another state than in the other series). That series was not repeated with 5 loops:
#     whether 5 are enough in that state is not known.
# Five loops keep one core busy for about 135 ms.
CPU_CANARY_LOOPS = 5


def _smi_number(text: Any) -> float | None:
    """nvidia-smi 的一个单元格读成有限的浮点数；"[N/A]" 之类读不出来的返回 None。
    One nvidia-smi cell as a finite float; None for "[N/A]" and anything else unreadable."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class QuietCheckUnavailable(RuntimeError):
    """nvidia-smi 给不出可用的利用率读数，所以无法判断 GPU 上有没有别的任务在算。
    nvidia-smi gives no usable utilisation reading, so it cannot be told whether another job is
    computing on the GPU.

    由 gpu_foreign_load 抛出。"查不到"和"安静"是两回事：以前查不到时返回的也是 None，调用者就把它
    当成了安静。gpu_quiet_state 把这个异常变成 quiet=None，写进结果里就是 disturbed=None。
    Raised by gpu_foreign_load. "Cannot tell" is not "quiet": a failed query used to return None
    as well, and a caller took that for quiet. gpu_quiet_state turns this exception into
    quiet=None, which a result records as disturbed=None.
    """


def gpu_foreign_load(
    index: int = 0,
    utilization_limit_pct: float = QUIET_GPU_UTILIZATION_PCT,
    samples: int = QUIET_CHECK_SAMPLES,
    pause_s: float = QUIET_CHECK_PAUSE_S,
    settle_s: float = QUIET_CHECK_SETTLE_S,
) -> dict[str, Any] | None:
    """GPU 上有没有别的任务在算：有则返回它的读数，没有返回 None，查不到则抛出 QuietCheckUnavailable。
    Whether another job is computing on the GPU: its readings when one is, None when none is,
    QuietCheckUnavailable when nvidia-smi cannot tell.

    只在本进程不持有 CUDA Context 时调用才有意义：nvidia-smi 的数字是整块 GPU 的（WSL2 下看不到按
    进程的明细），本进程自己在算的时候分不出是谁的负载。
    Only meaningful while this process holds no CUDA Context: nvidia-smi's numbers are
    device-wide (WSL2 shows no per-process breakdown), so while this process computes itself the
    two loads cannot be told apart.

    规则：读 samples 次，相邻两次间隔 pause_s 秒（第一次和第二次之间不少于 settle_s 秒）；第一次读数
    不参与判断，之后只要有一次的利用率高于门槛，就算有外来负载。每一条都有来由：
      * 丢掉第一次，并且隔够 settle_s 再读第二次：按 nvidia-smi 自己的说明，utilization.gpu 是
        "刚过去的一个采样周期"（1/6 到 1 s）里有内核在运行的时间比例。本进程刚释放 Context 的时候，
        头一秒之内的读数里可能还留着它自己的尾巴。既然后面的规则是"只要有一次就算"，这个尾巴一旦
        落进参与判断的读数，一次干净的测量就会被判成受干扰（QUIET_CHECK_SETTLE_S 处有详细说明）。
      * "只要有一次"而不是"每一次"：以前的规则要求每次读数都高于门槛，利用率 99 % 之后跟一个 10 %
        就判成安静，一个断断续续在算的任务可以整个漏过去（2026-11-26 的审计用打桩的 nvidia_smi
        证实了这一点）。漏掉一个干扰的代价比多等一会儿大，所以现在宁可判成有负载。
    The rule: `samples` readings are taken `pause_s` seconds apart (at least `settle_s` seconds
    between the first and the second); the first one is not judged, and a single later reading
    above the limit makes a foreign load. Each part has a reason:
      * Dropping the first, and waiting settle_s before the second: according to nvidia-smi's
        own help text utilization.gpu is the share of "the past sample period" (1/6 to 1 s)
        during which a kernel was executing. Right after this process released its Context, a
        reading taken within the first second may still show its own tail. Since the next part
        of the rule is "a single one is enough", such a tail inside a judged reading would turn
        a clean measurement into a disturbed one (the comment at QUIET_CHECK_SETTLE_S has the
        details).
      * "A single one" rather than "every one": the rule used to demand every reading above the
        limit, so 99 % followed by 10 % was judged quiet and a job that computes in bursts could
        slip through entirely (the audit of 2026-11-26 confirmed it with a stubbed nvidia_smi).
        Missing a disturbance costs more than waiting a little longer, so the check now leans
        towards "load".

    参数 / Args:
        index: nvidia-smi 里的 GPU 序号（见 smi_index）。
            The GPU index as nvidia-smi counts (see smi_index).
        utilization_limit_pct: 门槛 (%)；严格高于它才算有负载。
            The limit (%); a load is a reading strictly above it.
        samples: 读几次，含不参与判断的第一次；小于 2 时按 2 次算（否则没有读数可判）。
            Number of readings, the unjudged first one included; values below 2 count as 2
            (otherwise no reading would be left to judge).
        pause_s: 相邻两次读数之间等待的秒数。 / Seconds between two readings.
        settle_s: 第一次（不判的）读数和第二次读数之间至少等待的秒数；实际等的是
            max(pause_s, settle_s)。
            The least number of seconds between the first (unjudged) reading and the second;
            the wait really taken is max(pause_s, settle_s).

    返回 / Returns:
        有外来负载时 / with a foreign load:
            {"utilization_pct": 参与判断的读数里最高的利用率 (%),
             "memory_used_mib": 这些读数里最高的已用显存 (MiB)，一个都读不出来时是 None,
             "readings": [[利用率, 显存], ...]，按时间顺序，含第一次；显存读不出来的是 None}
            {"utilization_pct": the highest utilisation among the judged readings (%),
             "memory_used_mib": the highest used memory among them (MiB), None when none of them
             could be read,
             "readings": [[utilisation, memory], ...] in time order, the first one included; a
             memory value that cannot be read is None}
        没有外来负载时是 None。 / None without a foreign load.

    抛出 / Raises:
        QuietCheckUnavailable: 没有 nvidia-smi、没有这块 GPU，或者某一次的利用率读不出来，而此前
            参与判断的读数里又没有发现负载。已经发现了负载时，返回的是那个负载（"查不到"不会盖过
            一个已经看到的负载）。
            There is no nvidia-smi, no such GPU, or the utilisation of one reading cannot be
            read, and no judged reading before it showed a load. A load that was already seen is
            returned instead (a failed reading does not hide a load that was observed).

    副作用 / Side effects:
        最多启动 samples 个 nvidia-smi 子进程；读数都读得出来时耗时不少于
        max(pause_s, settle_s) + (samples - 2) x pause_s 秒（默认值下是 2 s）。某一次读不出来时
        不再往下读。
        Starts up to `samples` nvidia-smi child processes; takes at least
        max(pause_s, settle_s) + (samples - 2) x pause_s seconds when every reading can be read
        (2 s with the defaults). Stops at the first reading that cannot.
    """
    readings: list[list[float | None]] = []
    failure = ""
    for k in range(max(2, int(samples))):
        if k:
            time.sleep(max(pause_s, settle_s) if k == 1 else pause_s)
        rows = nvidia_smi(["utilization.gpu", "memory.used"])
        if not rows or index >= len(rows) or not rows[index]:
            failure = "nvidia-smi gave no reading for GPU %d" % index
            break
        utilization = _smi_number(rows[index][0])
        if utilization is None:
            failure = "utilization.gpu of GPU %d reads %r" % (index, rows[index][0])
            break
        memory = _smi_number(rows[index][1]) if len(rows[index]) > 1 else None
        readings.append([utilization, memory])
    judged = readings[1:]  # 第一次不判 / the first reading is not judged
    if any(utilization > utilization_limit_pct for utilization, _memory in judged):
        memories = [memory for _utilization, memory in judged if memory is not None]
        return {
            "utilization_pct": max(utilization for utilization, _memory in judged),
            "memory_used_mib": max(memories) if memories else None,
            "readings": readings,
        }
    if failure:
        raise QuietCheckUnavailable(failure)
    return None


def gpu_quiet_state(index: int = 0) -> dict[str, Any]:
    """做一次安静检查，把三种结局都装进一个字典返回；从不抛出异常。
    Run one quiet check and return its three possible outcomes in one dict; never raises.

    测量结束、Context 已经释放之后的"第二眼"用的就是它；wait_for_quiet_gpu 的每一次检查也是它。
    This is the "second look" after a measurement, once the Context is released; every check of
    wait_for_quiet_gpu is this function as well.

    参数 / Args:
        index: nvidia-smi 里的 GPU 序号（见 smi_index）。
            The GPU index as nvidia-smi counts (see smi_index).

    返回 / Returns:
        {"quiet": True | False | None, "foreign": dict | None}
            quiet     True = 没有外来负载；False = 有；None = 无法判断（gpu_foreign_load 抛出了
                      QuietCheckUnavailable，或者出了别的错）。None 不是安静。
                      True = no foreign load; False = there is one; None = cannot tell
                      (gpu_foreign_load raised QuietCheckUnavailable, or something else went
                      wrong). None is not quiet.
            foreign   quiet 为 False 时是 gpu_foreign_load() 的字典，否则是 None。
                      The dict of gpu_foreign_load() when quiet is False, None otherwise.

    副作用 / Side effects:
        同 gpu_foreign_load：启动几个 nvidia-smi 子进程，耗时 2 s 以上。
        Those of gpu_foreign_load: a few nvidia-smi child processes and at least 2 s.
    """
    try:
        foreign = gpu_foreign_load(index)
    except Exception:  # noqa: BLE001  (QuietCheckUnavailable or anything else: "cannot tell")
        return {"quiet": None, "foreign": None}
    return {"quiet": foreign is None, "foreign": foreign}


# 等待预算的账本：budget_s 是总预算，spent_s 是本进程已经等掉的秒数。模块级的状态，因为预算是整个
# 进程的，不属于某一次测量。
# The ledger of the wait budget: budget_s is the total, spent_s the seconds this process has waited
# so far. Module-level state, because the budget belongs to the whole process and not to a single
# measurement.
_quiet_wait: dict[str, float] = {"budget_s": QUIET_WAIT_BUDGET_S, "spent_s": 0.0}
# 两种"每个进程只说一次"的提示是否已经打印过（见 wait_for_quiet_gpu）。
# Whether each of the two once-per-process notices has been printed (see wait_for_quiet_gpu).
_quiet_announced: dict[str, bool] = {"budget_used_up": False, "unavailable": False}


def set_quiet_wait_budget(seconds: float) -> None:
    """设定本进程"等 GPU 安静"的总预算（秒），并把已经用掉的时间清零。
    Set the total budget (seconds) this process may spend waiting for a quiet GPU, and reset
    what has been spent to zero.

    三个 demo 在解析完命令行之后调用一次，传 --max-total-wait-s 的值；不调用时预算是
    QUIET_WAIT_BUDGET_S。要让环境报告记下实际的预算，就要在 environment_report 之前调用。
    The three demos call it once after parsing the command line, with the value of
    --max-total-wait-s; without a call the budget is QUIET_WAIT_BUDGET_S. Call it before
    environment_report if the report is to record the budget really used.

    参数 / Args:
        seconds: 总预算；负数和 nan 按 0 算（0 = 从不等待，每次只检查一次）。
            The total budget; negative values and nan count as 0 (0 = never wait, one check
            each time).
    """
    seconds = float(seconds)
    _quiet_wait["budget_s"] = seconds if seconds > 0.0 else 0.0
    _quiet_wait["spent_s"] = 0.0
    _quiet_announced["budget_used_up"] = False


def quiet_wait_budget_left() -> float:
    """等待预算里还剩多少秒；用完了是 0.0，不会是负数。
    Seconds left in the wait budget; 0.0 once it is used up, never negative.

    demo 用它决定一次被判受干扰的测量还要不要重测：预算没了，重测也等不到安静的 GPU。
    The demos use it to decide whether a measurement found disturbed is repeated: without budget
    a repetition could not wait for a quiet GPU either.
    """
    return max(0.0, _quiet_wait["budget_s"] - _quiet_wait["spent_s"])


def wait_for_quiet_gpu(
    index: int = 0,
    max_wait_s: float = 0.0,
    poll_s: float = 10.0,
    log: Logger | None = say,
) -> dict[str, Any]:
    """等到 GPU 上没有别的负载，或者等满允许的时间；返回等待的结果。等掉的时间从进程的总预算里扣。
    Wait until nothing else loads the GPU, or until the time allowed is over; return the outcome
    of the wait. The time waited is charged to the budget of the process.

    在每次测量之前、本进程还不持有 Context 的时候调用。它从不让测量失败：等不到安静也照常返回，
    quiet 不是 True 的测量仍然可以做，但调用者必须把它作废重测，或者如实标记（disturbed_verdict）。
    Called before every measurement, while this process holds no Context yet. It never makes a
    measurement fail: it returns normally when the GPU did not become quiet, and a measurement
    taken with quiet other than True may still run, but the caller has to void and repeat it or
    flag it for what it is (disturbed_verdict).

    这一次最多等 min(max_wait_s, 预算里剩下的秒数)。预算已经用完时只检查一次就返回（原因见
    QUIET_WAIT_BUDGET_S）。只在检查结果是"有负载"时才等：查不到（quiet=None）等也没有用，立即
    返回。
    This call waits for at most min(max_wait_s, the seconds left in the budget). With the budget
    used up it checks once and returns (QUIET_WAIT_BUDGET_S gives the reason). It waits only
    while a check says "load": when the check cannot tell (quiet=None) waiting would not help,
    and the function returns at once.

    参数 / Args:
        index: nvidia-smi 里的 GPU 序号（见 smi_index）。
            The GPU index as nvidia-smi counts (see smi_index).
        max_wait_s: 这一次最多等多少秒。默认 0：只检查一次，不等待；三个 demo 传进来的是
            --wait-quiet-s 的值（该选项默认 900）。
            The longest wait of this call in seconds. The default 0 checks once without waiting;
            the three demos pass the value of --wait-quiet-s (900 by default).
        poll_s: 两次检查之间睡多少秒；实际不少于 0.5 s，也不超过剩余的等待时间。
            Seconds of sleep between two checks; in effect at least 0.5 s and at most the wait
            that is left.
        log: 打印说明用的函数；None 则不打印。开始等待时打印一条；"预算已经用完"和"nvidia-smi
            查不到"这两条每个进程各只打印一次。
            The function that prints notices; None prints nothing. One line is printed when a
            wait begins; the notices "budget used up" and "nvidia-smi cannot tell" are printed
            once per process each.

    返回 / Returns:
        {"quiet": True | False | None, "waited_s": float, "foreign": dict | None,
         "budget_left_s": float}
            quiet          最后一次检查的结果：True = 没有外来负载，False = 有，None = 无法判断 /
                           the last check: True = no foreign load, False = there is one,
                           None = cannot tell
            waited_s       从第一次检查结束算起，等了多少秒（一位小数）；第一次检查就安静时是 0.0。
                           它就是从预算里扣掉的时间。一次检查本身要 2 s 以上，所以它可以略大于
                           允许的等待时间 / seconds waited after the first check ended (one
                           decimal); 0.0 when the first check was quiet. This is the time charged
                           to the budget. One check takes more than 2 s by itself, so the value
                           can slightly exceed the wait that was allowed
            foreign        最后一次检查看到的负载（gpu_foreign_load 的字典），quiet 不是 False 时
                           是 None / the load the last check saw (the dict of gpu_foreign_load),
                           None unless quiet is False
            budget_left_s  返回时预算里还剩多少秒（一位小数）；<= 0 表示之后不会再等 / seconds left
                           in the budget on return (one decimal); <= 0 means no later call will
                           wait

    副作用 / Side effects:
        阻塞当前线程，最多约 min(max_wait_s, 剩余预算) 秒，外加检查本身的时间；反复启动
        nvidia-smi；把等掉的时间记进进程的预算；通过 log 打印至多两条消息。
        Blocks the calling thread for up to about min(max_wait_s, budget left) seconds plus the
        checks themselves; starts nvidia-smi repeatedly; charges the time waited to the budget
        of the process; prints at most two messages through log.
    """
    allowed = max(0.0, min(float(max_wait_s), quiet_wait_budget_left()))
    state = gpu_quiet_state(index)
    # 等待从第一次检查结束时算起：检查本身是每次测量都要付的固定开销，不算"等"，也不扣预算。
    # The wait counts from the end of the first check: the check itself is a fixed cost every
    # measurement pays; it is not waiting and is not charged to the budget.
    start = time.perf_counter()
    waited = 0.0
    if state["quiet"] is False and log:
        foreign = state["foreign"] or {}
        memory = foreign.get("memory_used_mib")
        load = (
            "?" if memory is None else "%.0f" % memory,
            foreign.get("utilization_pct", float("nan")),
        )
        if allowed > 0.0:
            numbers = load + (allowed, quiet_wait_budget_left())
            log(
                "GPU 上有别的任务（已用显存 %s MiB，利用率 %.0f %%）；最多等 %.0f s 让它空下来"
                "（本进程的等待预算还剩 %.0f s）..." % numbers,
                "something else is using the GPU (%s MiB in use, %.0f %% utilisation); waiting up "
                "to %.0f s for it to become quiet (%.0f s left in the wait budget of this "
                "process) ..." % numbers,
            )
        elif max_wait_s > 0.0 and not _quiet_announced["budget_used_up"]:
            _quiet_announced["budget_used_up"] = True
            log(
                "GPU 上有别的任务（已用显存 %s MiB，利用率 %.0f %%），但本进程的等待预算已经用完："
                "从现在起不再等待，测量照常进行，受干扰的会被标记出来。" % load,
                "something else is using the GPU (%s MiB in use, %.0f %% utilisation), but the "
                "wait budget of this process is used up: from now on there is no waiting; "
                "measurements go ahead and the disturbed ones are flagged." % load,
            )
    while state["quiet"] is False and waited < allowed:
        time.sleep(max(0.5, min(poll_s, allowed - waited)))
        state = gpu_quiet_state(index)
        waited = time.perf_counter() - start
    _quiet_wait["spent_s"] += waited
    if state["quiet"] is None and log and not _quiet_announced["unavailable"]:
        _quiet_announced["unavailable"] = True
        log(
            "nvidia-smi 给不出 GPU 利用率的读数，无法判断 GPU 上有没有别的任务；测量照常进行，"
            "结果里记为 disturbed = null（不是安静）。",
            "nvidia-smi gives no utilisation reading, so it cannot be told whether another job is "
            "on the GPU; measurements go ahead and are recorded with disturbed = null (which is "
            "not quiet).",
        )
    return {
        "quiet": state["quiet"],
        "waited_s": round(waited, 1),
        "foreign": state["foreign"],
        "budget_left_s": round(quiet_wait_budget_left(), 1),
    }


def disturbed_verdict(
    before: Mapping[str, Any] | None, after: Mapping[str, Any] | None
) -> bool | None:
    """由测量前后的两次安静检查得出"这次测量是否受了干扰"：True、False，或 None（无法判断）。
    Combine the quiet checks before and after a measurement into "was it disturbed": True, False,
    or None (cannot tell).

    规则，按顺序 / the rule, in this order:
        1. 任何一次检查看到了负载（quiet 是 False）       -> True
           either check saw a load (quiet is False)        -> True
        2. 否则，任何一次检查无法判断（quiet 是 None）    -> None
           otherwise, either check could not tell (None)   -> None
        3. 否则（两次都是 True）                          -> False
           otherwise (both True)                           -> False
    一个看到的负载压过"无法判断"：有一次检查失败，并不能让另一次看到的负载不算数。None 不能当成
    False 用：它表示没有证据，结果文件里另有 quiet_check_unavailable 这个标记。
    A load that was seen outranks "cannot tell": one failed check does not undo the load the
    other one observed. None must not be used as False: it means there is no evidence, and the
    result files carry the flag quiet_check_unavailable for it.

    参数 / Args:
        before: 测量之前 wait_for_quiet_gpu()（或 gpu_quiet_state()）的字典；None 按"无法判断"算。
            The dict of wait_for_quiet_gpu() (or gpu_quiet_state()) from before the measurement;
            None counts as "cannot tell".
        after: 测量之后、Context 已经释放时 gpu_quiet_state() 的字典；None 按"无法判断"算。
            The dict of gpu_quiet_state() from after the measurement, with the Context released;
            None counts as "cannot tell".
    """
    verdicts = [
        state.get("quiet") if isinstance(state, Mapping) else None for state in (before, after)
    ]
    if any(verdict is False for verdict in verdicts):
        return True
    if any(verdict is not True for verdict in verdicts):
        return None
    return False


def _loadavg_1m() -> float | None:
    """系统最近 1 分钟的平均负载（os.getloadavg 的第一个数）；这个平台给不出来时返回 None。
    The 1-minute load average of the system (the first number of os.getloadavg); None on a
    platform that cannot give it."""
    try:
        return float(os.getloadavg()[0])
    except (AttributeError, OSError):
        return None


def _cpu_canary_loop_ms() -> float:
    """跑一圈固定的纯 Python 循环（CPU_CANARY_ITERATIONS 次迭代），返回它用的毫秒数。
    Run one fixed pure-Python loop (CPU_CANARY_ITERATIONS iterations) and return the milliseconds
    it took.

    循环只做整数运算，不分配内存、不做 I/O，所以它的用时只取决于本进程分到了多少 CPU。
    The loop does integer arithmetic only, allocates nothing and does no I/O, so its duration
    depends only on how much CPU this process gets.
    """
    start = time.perf_counter()
    total = 0
    for i in range(CPU_CANARY_ITERATIONS):
        total += i & 0xFF
    return (time.perf_counter() - start) * 1000.0


def _cpu_canary_ms() -> float:
    """一次金丝雀读数：连续跑 CPU_CANARY_LOOPS 圈，返回最快一圈的毫秒数。
    One canary reading: CPU_CANARY_LOOPS loops back to back, the milliseconds of the fastest.

    为什么取最快的一圈（CPU_CANARY_LOOPS 的注释里有实测数字）：线程刚从等待里醒来时，头一两圈
    慢，那是核在升频，不是别的程序在抢 CPU；真被抢占时每一圈都慢，最快的一圈也慢。
    Why the fastest (the measurements are in the comment of CPU_CANARY_LOOPS): the first loop or
    two of a thread that has just woken up are slow because the core is still raising its clock,
    not because another program takes the CPU; under real contention every loop is slow, the
    fastest one included.
    """
    return min(_cpu_canary_loop_ms() for _ in range(CPU_CANARY_LOOPS))


# 本进程到目前为止最快的一次金丝雀用时 (ms)；None = 还没有跑过。host_snapshot 的比值以它为基准。
# The fastest canary of this process so far (ms); None = none has run yet. It is the reference of
# the ratio host_snapshot reports.
_host_state: dict[str, float | None] = {"canary_min_ms": None}


def host_snapshot() -> dict[str, float | None]:
    """测量之前给主机（CPU 一侧）拍一张快照：系统负载，外加一个固定循环的用时。
    Take a snapshot of the host (the CPU side) before a measurement: the system load plus the
    duration of one fixed loop.

    为什么需要：安静检查只看 GPU。而 MD 的每一步都要 CPU 线程去驱动 GPU，别的会话、WSL2 的调度和
    Windows 一侧的程序都可能拖慢它，两条路径受到的影响还不一定相同（这个影响在本机没有测过，
    2026-11-26 的审计把它列为未监控的干扰来源）。循环变慢，说明这一刻本进程没有拿到一整个空闲的核。
    Why: the quiet check looks at the GPU only. Every MD step needs a CPU thread to drive the GPU,
    and other sessions, WSL2's scheduler and Windows-side programs can slow that thread down,
    not necessarily by the same amount in both arms (the effect was not measured on this machine;
    the audit of 2026-11-26 listed it as an unmonitored source of disturbance). A slower loop
    means that at this moment the process did not get a whole idle core.

    局限 / limits:
      * 比值的基准是"本进程到目前为止最快的一次"，所以第一张快照的比值总是 1.0；从头到尾都被抢占
        的运行，比值看不出来，要看 cpu_canary_ms 本身和 loadavg_1m。本机实测：系统负载 0.8 时这个
        循环约 27 ms，负载 10 时是 38.5 和 39.5 ms，而后一种情况下连续两张快照的比值都是 1.0。
        The reference of the ratio is "the fastest canary of this process so far", so the first
        snapshot always reads 1.0; a run that is contended from start to end does not show in the
        ratio, only in cpu_canary_ms itself and in loadavg_1m. Measured here: the loop takes about
        27 ms at a load average of 0.8 and took 38.5 and 39.5 ms at a load average of 10, where
        two consecutive snapshots both had a ratio of 1.0.
      * 一次读数是连续 CPU_CANARY_LOOPS 圈里最快的一圈，这样线程刚醒来时的慢圈不会被当成抢占
        （实测见 CPU_CANARY_LOOPS 的注释）。i9-13950HX 有性能核和能效核两种，哪一种跑了这个循环
        没有记录。
        One reading is the fastest of CPU_CANARY_LOOPS consecutive loops, so that the slow loops
        of a thread that has just woken up are not taken for contention (measurements in the
        comment of CPU_CANARY_LOOPS). The i9-13950HX has performance and efficiency cores, and
        which kind ran the loop is not recorded.

    返回 / Returns:
        {"loadavg_1m": float | None, "cpu_canary_ms": float, "cpu_canary_ratio": float}
            loadavg_1m        系统最近 1 分钟的平均负载；WSL2 下它只算 Linux 一侧的进程 /
                              the 1-minute load average; under WSL2 it counts the processes of
                              the Linux side only
            cpu_canary_ms     这一次读数（CPU_CANARY_LOOPS 圈里最快一圈）的用时 (ms)，三位小数 /
                              duration of this reading (the fastest of CPU_CANARY_LOOPS loops) in
                              ms, three decimals
            cpu_canary_ratio  这一次 / 本进程到目前为止最快的一次，>= 1.0，三位小数；高于
                              CPU_CONTENTION_RATIO 就该标记 / this loop over the fastest of this
                              process so far, >= 1.0, three decimals; above CPU_CONTENTION_RATIO
                              the measurement should be flagged

    副作用 / Side effects:
        占用一个 CPU 核约 135 ms（CPU_CANARY_LOOPS 圈，每圈约 27 ms）；更新模块里记着的最快用时。
        不使用 GPU。
        Keeps one CPU core busy for about 135 ms (CPU_CANARY_LOOPS loops of about 27 ms each);
        updates the fastest duration the module remembers. Does not use the GPU.
    """
    canary = _cpu_canary_ms()
    fastest = _host_state["canary_min_ms"]
    fastest = canary if fastest is None else min(fastest, canary)
    _host_state["canary_min_ms"] = fastest
    return {
        "loadavg_1m": _loadavg_1m(),
        "cpu_canary_ms": round(canary, 3),
        "cpu_canary_ratio": round(canary / fastest, 3) if fastest > 0.0 else 1.0,
    }


class GpuSampler:
    """上下文管理器：在后台每 interval_s 秒读一次 nvidia-smi，记下一次测量期间 GPU 的状态。
    A context manager that reads nvidia-smi every interval_s seconds in the background and
    records the state of the GPU during one measurement.

    用法 / usage:
        with GpuSampler(smi_index(plat)) as sampler:
            sim = make_sim(...)
            timing = time_md(sim, ...)
            sim.close()
        gpu = sampler.summary(window=tuple(timing["timed_window_unix"]))

    记录的量：已用显存 (MiB)、温度 (°C)、功耗 (W)、利用率 (%)，驱动支持时还有图形时钟 (MHz) 和
    clocks_event_reasons.active（时钟被限制的原因，按位的标志）。GPU 在负载下碰到功耗或温度上限时，
    时钟低于它的上限（上游 tests/gpu_clocks.py，下面第 2 条有引文）；把这些量和每次测量一起记下来，
    速度数字才解释得清。上游的 benchmark 是先锁定 GPU 时钟再测量（tests/gpu_clocks.py）；本项目不
    锁定时钟，只记录。
    Recorded: used memory (MiB), temperature (deg C), power (W), utilisation (%) and, where the
    driver supports them, the graphics clock (MHz) and clocks_event_reasons.active (the reasons
    that limit the clock, as bit flags). Under load a GPU at its power or temperature limit runs
    below its clock ceiling (upstream's tests/gpu_clocks.py, quoted under rule 2 below); only
    with these values recorded next to each measurement can a speed be interpreted. Upstream's
    benchmarks lock the GPU clocks before they measure (tests/gpu_clocks.py); this project does
    not lock them, it records them.

    summary() 的三条规则各有来由 / the three rules of summary(), each with its reason:
      1. 温度、功耗、时钟、利用率的统计只用"负载下"的样本。with 块通常把创建 Context、第一次使用和
         预热也包在里面，那几段不是被测的负载，混进来统计说的就不是计时区间了。"负载下"有两种划法：
           * 区间规则（summary(window=...)，window 取自 time_md 的 timed_window_unix）：落在计时
             区间里的样本，但去掉其中的第一个。去掉它，是因为 nvidia-smi 的一个样本说的是它之前的
             那段时间（按它自己的说明，utilization.gpu 是刚过去的一个采样周期，Ampere 及更新的
             GPU 上 power.draw 是 1 s 的平均），区间里的第一个样本有一部分说的是区间开始之前。
           * 利用率规则（没给 window、或者时间戳解析不了时的后备）：utilization.gpu 不低于
             LOAD_UTILIZATION_PCT 的样本。
         区间规则准，利用率规则只是后备：utilization.gpu 的门槛分不出一个样本属于哪个阶段，它挑出
         的样本不一定正好是计时区间里的那些，对这些样本做的统计说的就不一定是计时区间。
         The statistics of temperature, power, clock and utilisation use the samples "under load"
         only. The with block normally spans Context creation, the first use and the warm-up as
         well, which are not the load under test; with those samples the statistics would not
         describe the timed interval. "Under load" is decided in one of two ways:
           * The window rule (summary(window=...), the window being timed_window_unix of time_md):
             the samples inside the timed interval, except the first of them. It is left out
             because an nvidia-smi sample describes the time before it (by nvidia-smi's own help
             text utilization.gpu covers the past sample period, and on Ampere and newer GPUs
             power.draw is an average over 1 s), so the first sample inside the interval partly
             describes what happened before the interval began.
           * The utilisation rule (the fallback without a window, or when the timestamps cannot
             be parsed): the samples whose utilization.gpu is at least LOAD_UTILIZATION_PCT.
         The window rule is the accurate one; the utilisation rule is only a fallback: a
         threshold on utilization.gpu cannot tell which phase a sample belongs to, so the samples
         it picks need not be exactly those of the timed interval, and statistics over them need
         not describe the timed interval.
      2. 降频标志按原样判断，并且报告成比例。负载下的一个样本只要带着 THROTTLE_MASK 里的任何一位，
         就算"时钟受限"；throttle_fraction_under_load 是这种样本在负载下（读得出标志的）样本里占
         的比例，达到 THROTTLE_FRACTION 时 throttled 为 True。这条规则改过两次，原因都留在这里：
           * 第一版对整个 with 块里的标志按原样判断。with 块还包着创建 Context、第一次使用和预热，
             这几段里出现的位也会给整次测量定性，不管计时区间里是什么样子。
           * 第二版只算"负载下出现、空闲时没有"的位。可空闲时的读数当不了基线：空闲时和负载下都
             有的位被减掉之后永远报不出来，也没有什么能保证两次空闲读数带着同样的位。
         现在的读法：GPU 在负载下碰到功耗或温度上限时，时钟本来就低于它的上限（上游
         tests/gpu_clocks.py："under load a card at its power or temperature limit runs below
         it"），这是机器的属性，不是某一次测量的缺陷。所以 throttled 为 True 本身不是丢掉一次测量
         的理由。它要和 clock_mhz_p05 / p50 / max 一起读，并且比较两条路径的时钟：时钟不同的两次
         测量，速度比里就混着时钟的差别。
         Throttle flags are judged at face value and reported as a fraction. A sample under load
         that carries any bit of THROTTLE_MASK counts as "clock limited";
         throttle_fraction_under_load is the share of such samples among the samples under load
         (those whose flags can be read), and throttled is True from THROTTLE_FRACTION on. The
         rule was changed twice, and both reasons are kept here:
           * The first version judged the flags of the whole with block at face value. The with
             block also spans Context creation, the first use and the warm-up, so a bit set in
             one of those phases decided the verdict of the whole measurement, whatever the
             timed interval looked like.
           * The second version counted only the bits that are set under load and not at idle.
             But an idle reading cannot serve as a baseline: a bit that is set at idle as well
             as under load is subtracted away and can never be reported, and nothing guarantees
             that two idle readings carry the same bits.
         How to read it now: under load a GPU at its power or temperature limit runs below its
         clock ceiling anyway (upstream's tests/gpu_clocks.py: "under load a card at its power
         or temperature limit runs below it"); that is a property of the machine, not a defect
         of one measurement. throttled = True is therefore not by itself a reason to discard a
         measurement. Read it together with clock_mhz_p05 / p50 / max and compare the clocks of
         the two arms: when two measurements ran at different clocks, their speed ratio
         contains that difference.
      3. 0 < p <= POWER_MAX_W 之外的功耗读数一律丢弃并计数，功耗用百分位数而不用最大值或平均值：
         一个不可信的 power.draw 读数就能毁掉最大值和平均值。
         Power readings outside 0 < p <= POWER_MAX_W are dropped and counted, and power is
         reported as percentiles rather than a maximum or a mean: a single implausible
         power.draw reading spoils a maximum or a mean.
    """

    # 想要的全部字段。最后两个不是每个驱动都认识，而 nvidia-smi 只要有一个字段不认识，整条查询就
    # 失败，所以 BASIC 是去掉这两个字段的后备（见 __enter__）。
    # All the fields wanted. Not every driver knows the last two, and nvidia-smi fails the whole
    # query over a single unknown field; BASIC is the fallback without them (see __enter__).
    FULL = [
        "timestamp",
        "memory.used",
        "temperature.gpu",
        "power.draw",
        "utilization.gpu",
        "clocks.gr",
        "clocks_event_reasons.active",
    ]
    BASIC = ["timestamp", "memory.used", "temperature.gpu", "power.draw", "utilization.gpu"]

    # 没有计时区间可用时的后备规则：utilization.gpu (%) 达到它才算"负载下"。数值和上游
    # tests/gpu_clocks.py 的 UNDER_LOAD_UTILIZATION_PCT 相同。
    # The fallback rule when no timed interval is available: a sample is "under load" from this
    # utilization.gpu (%) on. The value is that of UNDER_LOAD_UTILIZATION_PCT in upstream's
    # tests/gpu_clocks.py.
    LOAD_UTILIZATION_PCT = 50.0
    # 功耗读数的上限 (W)：本项目自己定的界限，对笔记本 GPU 足够宽；换成功耗超过 300 W 的桌面/服务器
    # 显卡时要调大。 / Upper bound of a plausible power reading (W): this project's own bound, wide
    # enough for a laptop GPU; raise it for a desktop / server card that draws more than 300 W.
    POWER_MAX_W = 300.0
    # 表示降频的标志位（名称取自上游 tests/gpu_clocks.py）：0x4 功耗上限、0x8 硬件降速、0x20 过热（软件）、
    # 0x40 过热（硬件）、0x80 power brake。其余的位不算降频：上游表里的 0x1 idle、0x2 application
    # clocks、0x10 sync boost、0x100 display clocks，以及那张表里没有的位。
    # The bits that mean throttling (named as in upstream's tests/gpu_clocks.py): 0x4 power cap,
    # 0x8 hardware slowdown, 0x20 thermal (software), 0x40 thermal (hardware), 0x80 power brake.
    # The other bits do not count: 0x1 idle, 0x2 application clocks, 0x10 sync boost and 0x100
    # display clocks of upstream's table, and bits that table does not list.
    THROTTLE_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
    # throttled 的门槛：负载下带降频标志的样本达到这个比例，throttled 才是 True。只要不是 0 就行的
    # 话，一个孤立的样本就能给整次测量定性。0.1 是本项目自己取的。
    # The threshold of throttled: it is True once this share of the samples under load carries a
    # throttle flag. With "any sample at all" a single stray sample would decide the verdict of a
    # whole measurement. 0.1 is this project's own choice.
    THROTTLE_FRACTION = 0.1
    # trace 最多保留的点数：结果文件里的曲线只用来画图，不需要每一个样本。
    # The trace keeps at most this many points: the curve in the result file is for plotting only
    # and does not need every sample.
    TRACE_POINTS = 120

    # 每个进程只探测一次 nvidia-smi 支持哪些字段；只缓存成功的结果，失败了下次再试。
    # Which fields nvidia-smi supports is probed once per process; only a success is cached, a
    # failed probe is tried again next time.
    _fields_cache: dict[str, list[str]] = {}

    def __init__(self, index: int = 0, interval_s: float = 0.5) -> None:
        """准备采样 nvidia-smi 的第 index 块 GPU；进入 with 块才开始采样。
        Prepare to sample GPU number index of nvidia-smi; sampling starts on entering the with
        block.

        参数 / Args:
            index: nvidia-smi 里的 GPU 序号（见 smi_index）。
                The GPU index as nvidia-smi counts (see smi_index).
            interval_s: 两个样本之间的秒数；交给 nvidia-smi 的 -lms 时换算成整数毫秒。
                Seconds between two samples; handed to nvidia-smi's -lms as whole milliseconds.
        """
        self.index: int = index
        self.interval: float = interval_s
        # 原始样本：每个样本一行，每行是和 self.fields 一一对应的字符串；由读线程追加。
        # The raw samples: one row per sample, each row the strings that belong to self.fields;
        # appended by the reader thread.
        self.rows: list[list[str]] = []
        # 本次采样用的字段；没有 nvidia-smi、或者 FULL 和 BASIC 都查不通时一直是 None。
        # The fields of this sampling; stays None without nvidia-smi or when neither FULL nor
        # BASIC can be queried.
        self.fields: list[str] | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> GpuSampler:
        """启动后台的 nvidia-smi 和读线程，返回 self。
        Start the background nvidia-smi and the reader thread; return self.

        没有 nvidia-smi、或者 FULL 和 BASIC 都查不通时，什么也不启动，之后 summary() 返回 {}。
        Without nvidia-smi, or when neither FULL nor BASIC can be queried, nothing is started and
        summary() later gives {}.

        本进程第一次进入时要先探测驱动认识哪一组字段（先 FULL，不行再 BASIC），为此多调用一两次
        nvidia-smi；探测成功的结果留在 _fields_cache 里，之后的采样器直接用。
        The first entry of a process probes which field list the driver knows (FULL first, BASIC
        otherwise), which costs one or two extra nvidia-smi calls; a successful probe stays in
        _fields_cache and later samplers use it directly.
        """
        exe = shutil.which("nvidia-smi")
        if exe is None:
            return self
        fields = GpuSampler._fields_cache.get("fields")
        if fields is None:
            # 用第一组查得通的字段：FULL 里有驱动不认识的字段时整条查询失败，这时退到 BASIC。
            # Take the first list that can be queried: FULL fails as a whole when the driver does
            # not know one of its fields, and BASIC is used instead.
            for candidate in (self.FULL, self.BASIC):
                if nvidia_smi(candidate):
                    fields = GpuSampler._fields_cache["fields"] = list(candidate)
                    break
        self.fields = fields
        if not self.fields:
            return self
        # 和上游 tests/gpu_clocks.py 一样：只起一个 nvidia-smi 后台进程，用 -lms 循环采样，这样计时
        # 进行的时候不必反复启动新进程。
        # As upstream's tests/gpu_clocks.py does: ONE background nvidia-smi process that loops with
        # -lms, so that no new process has to be started again and again while the clock runs.
        try:
            self._proc = subprocess.Popen(
                [
                    exe,
                    "-i",
                    str(self.index),
                    "--query-gpu=" + ",".join(self.fields),
                    "--format=csv,noheader,nounits",
                    "-lms",
                    str(int(self.interval * 1000)),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError:
            self._proc = None
            return self
        self._thread = threading.Thread(target=self._read, args=(self._proc.stdout,), daemon=True)
        self._thread.start()
        return self

    def _read(self, stream: IO[str]) -> None:
        """读线程的主体：逐行读 nvidia-smi 的输出，把列数对得上的行追加到 self.rows。
        Body of the reader thread: read nvidia-smi's output line by line and append the rows
        whose column count fits to self.rows.

        列数不对的行（被截断的最后一行、nvidia-smi 的报错文字）直接丢掉。流被关闭或读到末尾时返回。
        A row with another column count (a truncated last line, an error text of nvidia-smi) is
        dropped. Returns when the stream is closed or ends.
        """
        n_fields = len(self.fields or ())
        try:
            for line in stream:
                cells = [c.strip() for c in line.split(",")]
                if len(cells) == n_fields:
                    self.rows.append(cells)
        except (OSError, ValueError):  # 管道被 __exit__ 关掉了 / the pipe was closed by __exit__
            pass

    def __exit__(self, *exc: object) -> None:
        """停止采样：结束 nvidia-smi 并回收它（不留僵尸进程），等读线程结束，再关闭管道。
        Stop sampling: end nvidia-smi and reap it (no zombie), wait for the reader thread, then
        close the pipe.

        顺序有讲究：先结束进程，读线程才会读到文件末尾而退出；管道最后关，读线程就不会读一个已经
        关闭的流。with 块里抛出的异常不会被吞掉（返回 None）。之后 self.rows 不再变化，可以调用
        summary()。
        The order matters: the process ends first, so the reader thread reaches end-of-file and
        exits; the pipe is closed last, so the thread never reads a closed stream. An exception
        raised in the with block is not swallowed (None is returned). Afterwards self.rows no
        longer changes and summary() can be called.
        """
        proc = self._proc
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if proc is not None and proc.stdout is not None:
            proc.stdout.close()

    @staticmethod
    def _number(text: str) -> float | None:
        """把 nvidia-smi 的一个单元格读成有限的浮点数；"[N/A]" 之类读不出来的返回 None。
        One nvidia-smi cell as a finite float; None for "[N/A]" and anything else unreadable.

        nan 和 inf 也算读不出来：它们进了统计量，百分位数就没有意义了。
        nan and inf count as unreadable too: inside the statistics they would make the
        percentiles meaningless.
        """
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    @staticmethod
    def _flags(text: str) -> int | None:
        """clocks_event_reasons.active（例如 "0x0000000000000004"）读成整数；读不出来返回 None。
        clocks_event_reasons.active (e.g. "0x0000000000000004") as an integer; None when
        unreadable.

        带 0x 前缀的按十六进制读，否则按十进制读。
        A value with the 0x prefix is read as hexadecimal, any other as decimal.
        """
        try:
            return int(text, 16) if text.lower().startswith("0x") else int(text)
        except ValueError:
            return None

    def _times(self, rows: Sequence[Sequence[str]]) -> list[float]:
        """每个样本距第一个样本的秒数（trace 的时间轴 t_s），保留三位小数。
        Seconds from the first sample to each sample (the time axis t_s of the trace), three
        decimals.

        每个样本的 timestamp（"年/月/日 时:分:秒.毫秒"）都能解析时用它；没有这个字段，或者有一个
        解析不了，就整体退回 序号 x interval —— 不把两种时间混在一条轴上。
        Taken from nvidia-smi's timestamp ("YYYY/MM/DD HH:MM:SS.mmm") when every sample's parses;
        without the field, or when a single one does not parse, the whole axis falls back to
        index x interval, so that the two kinds of time are never mixed on one axis.
        """
        fallback = [round(i * self.interval, 3) for i in range(len(rows))]
        if not self.fields or "timestamp" not in self.fields:
            return fallback
        col = self.fields.index("timestamp")
        stamps = []
        for row in rows:
            try:
                stamps.append(datetime.datetime.strptime(row[col], "%Y/%m/%d %H:%M:%S.%f"))
            except ValueError:
                return fallback
        return [round((stamp - stamps[0]).total_seconds(), 3) for stamp in stamps]

    def _epochs(self, rows: Sequence[Sequence[str]]) -> list[float] | None:
        """每个样本的 Unix 时间（秒），取自 nvidia-smi 的 timestamp；有一个解析不了就返回 None。
        The Unix time (seconds) of every sample, from nvidia-smi's timestamp; None when one of
        them does not parse.

        summary(window=...) 用它把样本和 time_md 记下的计时区间对上。能这样比，是因为 nvidia-smi
        打印的是本机的本地时间，换算成 Unix 时间后和 time.time() 是同一个时钟。没有 timestamp 字段时
        也返回 None。
        summary(window=...) uses it to match the samples with the timed interval time_md
        recorded. The comparison is valid because nvidia-smi prints this machine's local time,
        which converted to Unix time is the clock of time.time(). None as well without the
        timestamp field.
        """
        if not self.fields or "timestamp" not in self.fields:
            return None
        col = self.fields.index("timestamp")
        try:
            return [
                datetime.datetime.strptime(row[col], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                for row in rows
            ]
        except ValueError:
            return None

    def summary(self, window: tuple[float, float] | None = None) -> dict[str, Any]:
        """采样结果的统计；没有 nvidia-smi 或一个样本都没有采到时返回 {}。
        Statistics of the samples; {} without nvidia-smi or when not one sample arrived.

        在 with 块结束之后调用。统计的规则和它们的来由见类的说明。
        Call it after the with block has ended. The rules of the statistics and their reasons are
        given in the class docstring.

        参数 / Args:
            window: (开始, 结束) 的 Unix 时间（秒），通常是 time_md 返回的 timed_window_unix。给了它
                并且每个样本的时间戳都能解析时，用区间规则："负载下" = 落在这个区间里（含两端）的
                样本，去掉其中的第一个。没给它，或者时间戳解析不了时，退回利用率规则："负载下" =
                utilization.gpu 不低于 LOAD_UTILIZATION_PCT 的样本。其余的样本（包括被去掉的那
                一个）归到"其余"一组，键名里沿用旧称 idle。
                (start, end) in Unix seconds, normally timed_window_unix of time_md. When it is
                given and every sample's timestamp parses, the window rule applies: "under load"
                = the samples inside the interval (bounds included) except the first of them.
                Without it, or with unparseable timestamps, the utilisation rule applies instead:
                "under load" = the samples whose utilization.gpu is at least
                LOAD_UTILIZATION_PCT. All other samples (the one left out included) form the
                "other" group, which the keys still call idle.

        返回 / Returns:
            一个字典。nvidia-smi 不支持某个字段时，对应的键不出现；需要区分负载的键在一个利用率读数
            都没有时也不出现（按区间划分时也是这样）。
            A dict. A key is absent when nvidia-smi does not support its field; the keys that need
            the load split are absent as well when not one utilisation reading exists (also when
            the split is made by the interval).
                samples                  样本总数 / number of samples
                samples_under_load       "负载下"的样本数 / number of samples under load
                timed_window_s           [开始, 结束]，秒，和 trace 的 t_s 是同一条时间轴；只在按
                                         window 划分时出现 / [start, end] in seconds on the axis of
                                         the trace's t_s; present only when the window was used
                memory_used_mib_max      全部样本的最大值 (MiB)，整块 GPU 的用量，含创建 Context 的
                                         阶段 / maximum over all samples (MiB), device-wide,
                                         Context creation included
                temperature_c_max        全部样本的最大值 (°C) / maximum over all samples (deg C)
                temperature_c_p50        负载下的中位数 (°C) / median under load (deg C)
                utilization_pct_p50      负载下的中位数 (%) / median under load (%)
                clock_mhz_p50, clock_mhz_p05, clock_mhz_max
                                         负载下图形时钟的中位数、第 5 百分位数和最大值 (MHz)：
                                         p05 说的是时钟被压到多低，max 说的是它到过多高 / median,
                                         5th percentile and maximum of the graphics clock under
                                         load (MHz): p05 shows how far the clock was pushed down,
                                         max how high it got
                power_w_p50, power_w_p95 负载下可信读数的中位数和第 95 百分位数 (W) / median and
                                         95th percentile of the plausible readings under load (W)
                power_samples_dropped    全部样本里被丢弃的功耗读数个数 / number of power readings
                                         dropped, over all samples
                throttle_flags_under_load_hex, throttle_flags_idle_hex
                                         两组样本各自的标志按位或，十六进制字符串；idle 指"负载下"
                                         之外的全部样本，其中有创建 Context、预热和校准块，并不都
                                         空闲 / the flags of each group OR-ed together, as a hex
                                         string; idle means every sample that is not under load,
                                         which includes Context creation, the warm-up and the
                                         calibration block and is not all idle
                throttle_fraction_under_load
                                         float | None：负载下读得出标志的样本里，带着
                                         THROTTLE_MASK 中任何一位的比例（0 到 1）；负载下一个标志都
                                         没读到时是 None / float | None: among the samples under
                                         load whose flags can be read, the share that carries any
                                         bit of THROTTLE_MASK (0 to 1); None when no flag was read
                                         under load
                throttled                bool | None：throttle_fraction_under_load >=
                                         THROTTLE_FRACTION。读不到标志或利用率、或者负载下一个标志
                                         都没读到时是 None，表示无法判断。读法见类的说明 /
                                         bool | None:
                                         throttle_fraction_under_load >= THROTTLE_FRACTION. None,
                                         i.e. undecidable, when flags or utilisation cannot be
                                         read or no flag was read under load. The class docstring
                                         says how to read it
                trace                    {"t_s", "utilization_pct", "power_w", "temperature_c"}：
                                         等长的列表，最多 TRACE_POINTS 个点（均匀抽取，保留首尾），
                                         读不出来或不可信的值是 None / lists of equal length, at most
                                         TRACE_POINTS points (evenly spaced, first and last kept),
                                         None for an unreadable or implausible value

            字段受支持但负载下一个样本都没有时，负载下的统计量（百分位数、clock_mhz_max）是 nan，
            write_json 会把它写成 null。这种情况出现在：按区间划分时，区间里的样本不到两个（测量比
            两个采样间隔还短）；或者按利用率划分时，利用率始终达不到 LOAD_UTILIZATION_PCT。
            When a field is supported but no sample lies under load, the under-load statistics
            (the percentiles and clock_mhz_max) are nan, which write_json writes as null. That
            happens when, with the window rule, fewer than two samples fall into the interval (a
            measurement shorter than two sampling intervals), or, with the utilisation rule, when
            the utilisation never reaches LOAD_UTILIZATION_PCT.
        """
        rows = list(self.rows)
        fields = self.fields
        if not rows or not fields:
            return {}

        def column(name: str) -> list[float | None]:
            """一个字段在所有样本里的数值；不支持的字段全是 None，读不出来的值是 None。
            One field's values over all samples; all None for an unsupported field, None for an
            unreadable value."""
            if name not in fields:
                return [None] * len(rows)
            i = fields.index(name)
            return [self._number(row[i]) for row in rows]

        def known(
            values: Sequence[float | None], mask: Sequence[bool] | None = None
        ) -> list[float]:
            """values 里读得出来的值；给了 mask 时只取 mask 为真的那些样本。
            The readable entries of values; with a mask, only those of the samples where the mask
            is true."""
            return [v for k, v in enumerate(values) if v is not None and (mask is None or mask[k])]

        util = column("utilization.gpu")
        memory = column("memory.used")
        temp = column("temperature.gpu")
        clock = column("clocks.gr")
        power_raw = column("power.draw")
        power = [p if p is not None and 0.0 < p <= self.POWER_MAX_W else None for p in power_raw]
        have_util = bool(known(util))
        epochs = self._epochs(rows) if window is not None else None
        out: dict[str, Any] = {"samples": len(rows)}
        if epochs is not None and window is not None:
            # timed_window_s 以第一个样本为零点，和 trace 的 t_s 对齐，画图时可以直接把计时区间标在
            # 曲线上。
            # timed_window_s takes the first sample as its origin, like t_s of the trace, so a plot
            # can mark the timed section on the curve directly.
            inside = [k for k, t in enumerate(epochs) if window[0] <= t <= window[1]]
            # 区间规则：去掉区间里的第一个样本，它有一部分说的是区间开始之前（见类的说明）。
            # The window rule: the first sample inside the interval is left out, because part of
            # what it reports happened before the interval began (see the class docstring).
            judged = set(inside[1:])
            load = [k in judged for k in range(len(rows))]
            out["timed_window_s"] = [
                round(window[0] - epochs[0], 3),
                round(window[1] - epochs[0], 3),
            ]
        else:
            load = [u is not None and u >= self.LOAD_UTILIZATION_PCT for u in util]
        if have_util:
            out["samples_under_load"] = sum(load)
        if known(memory):
            out["memory_used_mib_max"] = max(known(memory))
        if known(temp):
            out["temperature_c_max"] = max(known(temp))
            if have_util:
                out["temperature_c_p50"] = percentile(known(temp, load), 50.0)
        if known(power_raw):
            if have_util:
                out["power_w_p50"] = percentile(known(power, load), 50.0)
                out["power_w_p95"] = percentile(known(power, load), 95.0)
            out["power_samples_dropped"] = len(known(power_raw)) - len(known(power))
        if have_util:
            out["utilization_pct_p50"] = percentile(known(util, load), 50.0)
            if known(clock):
                clock_under_load = known(clock, load)
                out["clock_mhz_p50"] = percentile(clock_under_load, 50.0)
                out["clock_mhz_p05"] = percentile(clock_under_load, 5.0)
                out["clock_mhz_max"] = max(clock_under_load) if clock_under_load else float("nan")

        # None 表示"无法判断"，和 False（判断过，没有降频）不是一回事，所以先放 None。
        # None means "cannot tell", which is not the same as False (checked, not throttled); hence
        # None to begin with.
        out["throttled"] = None
        if "clocks_event_reasons.active" in fields and have_util:
            col = fields.index("clocks_event_reasons.active")
            flags = [self._flags(row[col]) for row in rows]
            if any(flag is not None for flag in flags):
                under = other = 0
                read_under_load = limited_under_load = 0
                for flag, loaded in zip(flags, load, strict=True):
                    if flag is None:
                        continue
                    if loaded:
                        under |= flag
                        read_under_load += 1
                        # 按原样判断：不减去空闲时的基线（原因见类的说明）。
                        # Face value: no idle baseline is subtracted (the class docstring says
                        # why).
                        limited_under_load += bool(flag & self.THROTTLE_MASK)
                    else:
                        other |= flag
                out["throttle_flags_under_load_hex"] = hex(under)
                out["throttle_flags_idle_hex"] = hex(other)
                out["throttle_fraction_under_load"] = None
                if read_under_load:
                    fraction = limited_under_load / read_under_load
                    out["throttle_fraction_under_load"] = fraction
                    out["throttled"] = fraction >= self.THROTTLE_FRACTION

        t_s = self._times(rows)
        if len(rows) > self.TRACE_POINTS:  # 均匀抽点，保留首尾 / evenly spaced, first and last kept
            last = self.TRACE_POINTS - 1
            keep = sorted({round(i * (len(rows) - 1) / last) for i in range(self.TRACE_POINTS)})
        else:
            keep = list(range(len(rows)))
        out["trace"] = {
            "t_s": [t_s[i] for i in keep],
            "utilization_pct": [util[i] for i in keep],
            "power_w": [power[i] for i in keep],
            "temperature_c": [temp[i] for i in keep],
        }
        return out


def strip_trace(summary: Mapping[str, Any]) -> dict[str, Any]:
    """返回 GpuSampler.summary() 结果的一份浅拷贝，去掉其中的 "trace"；传入的字典不变。
    Return a shallow copy of a GpuSampler.summary() result without its "trace"; the argument is
    left untouched.

    曲线最多有 4 x TRACE_POINTS 个数，只用来画图。结果文件给每一次重复都留一份 GPU 统计时，只有
    代表性的那一次需要带曲线，其余的用这个函数去掉。没有 "trace" 的字典（包括 {}）照样返回拷贝。
    The trace holds up to 4 x TRACE_POINTS numbers and is for plotting only. Where a result file
    keeps the GPU statistics of every repeat, only the representative repeat needs its trace;
    this function removes it from the others. A dict without "trace" ({} included) is copied all
    the same.
    """
    return {key: value for key, value in summary.items() if key != "trace"}


def is_wsl() -> bool:
    """本进程是否运行在 WSL 里：看内核版本号里有没有 "microsoft"。
    Whether this process runs inside WSL: decided by "microsoft" in the kernel release.

    记进环境报告，是因为 WSL 下 nvidia-smi 报告的驱动版本和已用显存说的是 Windows 主机（见
    gpu_info）。本机的内核版本号是 "6.6.87.2-microsoft-standard-WSL2"。
    Recorded in the environment report because under WSL the driver version and the used memory
    nvidia-smi reports describe the Windows host (see gpu_info). The kernel release of this
    machine reads "6.6.87.2-microsoft-standard-WSL2".
    """
    return "microsoft" in _platform.release().lower()


def cpu_model() -> str:
    """CPU 型号：/proc/cpuinfo 的 "model name"；读不到时退回 platform.processor()，再不行是 "unknown"。
    The CPU model: "model name" of /proc/cpuinfo; platform.processor() when that cannot be read,
    "unknown" as the last resort.

    CPU 型号要进环境报告：建一条路径时要做的编译（包括插件对 FEP 融合表达式的即时编译）是在 CPU 上
    做的，启动时间取决于它。
    The CPU model belongs in the environment report: the compilation needed to set an arm up (the
    plugin's JIT compilation of the fused FEP expression included) runs on the CPU, so set-up
    times depend on it.
    """
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return _platform.processor() or "unknown"


# /proc/self/maps 里一行末尾的库文件名，例如 ".../lib/libnvrtc.so.13.4.92"。"\.so" 紧跟库名，所以
# libnvrtc-builtins.so.* 不会被当成 nvrtc。
# The library file name at the end of a /proc/self/maps line, e.g. ".../lib/libnvrtc.so.13.4.92".
# "\.so" follows the name directly, so libnvrtc-builtins.so.* is not taken for nvrtc.
_CUDA_LIBRARY = re.compile(r"/lib(nvrtc|cudart|cufft|nvJitLink)\.so\.(\d[\d.]*)\s*$")
# 各个库对应的 pip wheel（插件的依赖）/ the pip wheel that ships each library (the plugin's dependencies)
_CUDA_WHEEL = {
    "nvrtc": "nvidia-cuda-nvrtc",
    "cudart": "nvidia-cuda-runtime",
    "cufft": "nvidia-cufft",
    "nvJitLink": "nvidia-nvjitlink",
}


def cuda_runtime_versions() -> dict[str, str]:
    """本进程已经加载的 CUDA 运行库的版本，例如 {"nvrtc": "13.4.92"}；一个都没加载（或没有 /proc）时为 {}。
    Versions of the CUDA runtime libraries this process has loaded, e.g. {"nvrtc": "13.4.92"};
    {} when none is loaded (or there is no /proc).

    版本取自 /proc/self/maps 里的文件名，所以反映的是真正被加载的那个文件，而不是 conda 里装了什么；
    还没有被加载的库不会出现，所以要在插件和平台都就绪之后再调用。
    The versions come from the file names in /proc/self/maps, so they describe the files that
    were really loaded, not what conda has installed; a library that is not loaded yet does not
    appear, so call this once the plugin and the platform are in place.

    pip 的 nvidia-* wheel 里的库文件只带主版本号（libnvrtc.so.13），这时改用该 wheel 的版本号；同一个库
    被映射了不止一份时，取版本号最完整的那个。本环境两种都有：conda 的 lib/libnvrtc.so.13.4.92 和
    pip wheel 的 site-packages/nvidia/cu13/lib/libnvrtc.so.13。
    The libraries inside pip's nvidia-* wheels carry the major version only (libnvrtc.so.13); for
    those the wheel's own version is used. When a library is mapped more than once, the most
    complete version string wins. This environment has both kinds: conda's
    lib/libnvrtc.so.13.4.92 and the pip wheel's site-packages/nvidia/cu13/lib/libnvrtc.so.13.

    返回 / Returns:
        {库名: 版本}，按库名排序；库名只可能是 "cudart"、"cufft"、"nvJitLink"、"nvrtc"。
        {library: version}, sorted by library name; the only possible names are "cudart",
        "cufft", "nvJitLink" and "nvrtc".
    """
    from importlib.metadata import version as wheel_version

    found: dict[str, str] = {}
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                match = _CUDA_LIBRARY.search(line)
                if not match:
                    continue
                name, text = match.group(1), match.group(2).rstrip(".")
                # wheel 里的文件名只有主版本号：改用 wheel 元数据里的完整版本号。
                # A file from a wheel carries the major version only: the full version is taken
                # from the wheel's metadata instead.
                if "." not in text and "site-packages/nvidia" in line:
                    try:
                        text = wheel_version(_CUDA_WHEEL[name])
                    except Exception:  # noqa: BLE001  (wheel metadata missing: keep the major)
                        pass
                # 同一个库在 maps 里占好几行，还可能来自两个文件：留下最完整的那个版本号。
                # One library takes several lines of maps and may come from two files: the most
                # complete version string is kept.
                if len(text) > len(found.get(name, "")):
                    found[name] = text
    except OSError:
        return {}
    return dict(sorted(found.items()))


# 环境报告里列出版本的包：numpy，以及配体参数化和 demo3 的 FEP 流程用到的包。openmm 和插件的版本在
# environment_report 里另有专门的键。
# The packages whose versions go into the environment report: numpy and the packages behind the
# ligand parameterisation and the FEP workflow of demo3. The versions of openmm and of the plugin
# have keys of their own in environment_report.
REPORTED_PACKAGES = ("numpy", "openfe", "openmmtools", "pymbar", "openff-toolkit")


def package_versions(names: Sequence[str] = REPORTED_PACKAGES) -> dict[str, str]:
    """已安装包的版本 {包名: 版本}；没装的包不出现。
    Versions of installed packages {name: version}; packages that are not installed are left out.

    版本取自 importlib.metadata（包的安装元数据），不导入包本身：报告一个版本号不应该带来导入一个
    大包的副作用。
    The versions come from importlib.metadata (the installation metadata) without importing the
    packages: reporting a version should not have the side effects of importing a large package.

    参数 / Args:
        names: 发行包的名字（pip / conda 里的名字，不是模块名）。
            Distribution names (as pip / conda know them, not module names).
    """
    from importlib.metadata import version

    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = version(name)
        except Exception:  # noqa: BLE001  (not installed, or unreadable metadata)
            continue
    return out


# environment_report 给这几个文件算指纹：计时和遥测（本文件）、FEP 的融合力和 MBAR（cupo_alchemy）、
# 画图（plot_on_off），再加上正在运行的那个脚本。一个结果是由它们一起产生的。
# The files environment_report fingerprints: timing and telemetry (this file), the fused FEP force
# and MBAR (cupo_alchemy), the figures (plot_on_off), plus whichever script is running. Together
# they produce a result.
FINGERPRINTED_FILES = ("cupo_common.py", "cupo_alchemy.py", "plot_on_off.py")


def file_fingerprint(path: str) -> str | None:
    """一个文件内容的 sha256 的前 16 个十六进制数字；文件读不了时返回 None。
    The first 16 hex digits of the sha256 of a file's content; None when the file cannot be
    read.

    算的是磁盘上的字节，所以换行符不同（CRLF / LF）的两份拷贝指纹不同。16 个十六进制数字是 64 位，
    用来区分同一个文件的不同版本足够了，不是为了防篡改。
    The bytes on disk are hashed, so two copies that differ in their line endings (CRLF / LF)
    have different fingerprints. 16 hex digits are 64 bits: enough to tell versions of one file
    apart, not meant as protection against tampering.
    """
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except OSError:
        return None


def code_fingerprints() -> dict[str, str | None]:
    """产生结果的那几个源文件的指纹 {文件名: file_fingerprint()}。
    The fingerprints of the source files behind a result, {file name: file_fingerprint()}.

    为什么需要（2026-11-26 的审计）：本项目的目录当时还没有纳入 git，结果文件里又没有任何代码的
    标识，一个数字就对不上产生它的那份代码。有了指纹，至少可以回答"这个结果是不是现在这份代码跑
    出来的"。
    Why (the audit of 2026-11-26): the project directory was not tracked by git at the time and
    the result files carried no identification of the code, so a number could not be tied to
    the code that produced it. With the fingerprints the question "was this result produced by
    the code as it is now" can at least be answered.

    返回 / Returns:
        FINGERPRINTED_FILES 里的每个文件（按本文件所在的目录找），再加上 sys.argv[0] 指的脚本
        （它是一个存在的文件时）。键是不带目录的文件名；读不了的文件，值是 None。
        One entry for each file of FINGERPRINTED_FILES (looked up in the directory of this
        file), plus the script sys.argv[0] names (when that is an existing file). The keys are
        file names without a directory; the value of a file that cannot be read is None.
    """
    paths = [os.path.join(HERE, name) for name in FINGERPRINTED_FILES]
    script = sys.argv[0] if sys.argv else ""
    if script and os.path.isfile(script):
        paths.append(os.path.abspath(script))
    prints: dict[str, str | None] = {}
    for path in paths:
        prints.setdefault(os.path.basename(path), file_fingerprint(path))
    return prints


def gpu_limits(index: int = 0) -> dict[str, float | None]:
    """nvidia-smi 报告的功耗上限和最高时钟；读不到的值（"[N/A]"、查询失败）是 None。
    The power limit and the maximum clocks nvidia-smi reports; None for a value that cannot be
    read ("[N/A]", a failed query).

    本项目不锁定 GPU 时钟（上游的 benchmark 会锁，见 tests/gpu_clocks.py），所以一次测量跑在多高
    的时钟上由功耗和温度决定。把上限记下来，结果里的 clock_mhz_* 才有参照：时钟离最高值有多远。
    This project does not lock the GPU clocks (upstream's benchmarks do, see
    tests/gpu_clocks.py), so the clock a measurement runs at is decided by power and
    temperature. The limits recorded here give the clock_mhz_* values of a result their
    reference: how far the clock was from its maximum.

    三个字段分三次查询：nvidia-smi 只要有一个字段不认识，整条查询就失败。
    The three fields are queried one by one: nvidia-smi fails a whole query over a single field
    it does not know.

    参数 / Args:
        index: nvidia-smi 里的 GPU 序号（见 smi_index）。
            The GPU index as nvidia-smi counts (see smi_index).

    返回 / Returns:
        {"power_limit_w": power.limit (W), "clock_max_graphics_mhz": clocks.max.graphics (MHz),
         "clock_max_memory_mhz": clocks.max.memory (MHz)}

    副作用 / Side effects:
        启动三个 nvidia-smi 子进程；不创建 CUDA Context。
        Starts three nvidia-smi child processes; creates no CUDA Context.
    """
    queries = (
        ("power_limit_w", "power.limit"),
        ("clock_max_graphics_mhz", "clocks.max.graphics"),
        ("clock_max_memory_mhz", "clocks.max.memory"),
    )
    limits: dict[str, float | None] = {}
    for key, query in queries:
        rows = nvidia_smi([query])
        readable = bool(rows) and index < len(rows) and bool(rows[index])
        limits[key] = _smi_number(rows[index][0]) if readable else None
    return limits


def environment_report(nv: NvModule, plat: Plat, simulate: bool) -> dict[str, Any]:
    """软硬件环境的记录，写进每个结果文件，方便以后核对这些数字是在什么条件下测的。
    A record of the software and hardware environment, written into every result file so that
    the conditions of a measurement can be checked later.

    在 load_plugin 和 pick_platform 之后调用：cuda_runtime 只列出此刻已经加载进本进程的库。还要在
    set_quiet_wait_budget 之后调用，quiet_check.wait_budget_s 记下的才是本次运行实际用的预算。
    Call it after load_plugin and pick_platform: cuda_runtime lists only the libraries that are
    loaded into this process by then. Call it after set_quiet_wait_budget as well, so that
    quiet_check.wait_budget_s records the budget this run really uses.

    参数 / Args:
        nv: load_plugin 的结果（或只跑 OFF 时的占位对象）；只用来取版本号。
            The result of load_plugin (or the stand-in of an OFF-only run); used for the version
            only.
        plat: pick_platform 的结果。 / The result of pick_platform.
        simulate: 本次运行是否使用模拟器。 / Whether this run uses the simulator.

    返回 / Returns:
        一个可以直接写进 JSON 的字典 / a dict that can go straight into JSON:
            date                 调用时的本地时间 "YYYY-MM-DD HH:MM:SS" / local time of the call
            python, openmm       版本号 / version strings
            os                   "系统 内核版本 (架构)" / "system release (machine)"
            plugin               "nv_openmm_plugin " + plugin_version(nv)
            simulated            bool；为真时 ON 这一路不是 cuPotential / true: the ON arm is not
                                 cuPotential
            platform, precision  取自 plat / from plat
            gpu                  gpu_info() 的结果或 None；WSL2 下 driver 是 Windows 驱动的版本，
                                 memory_used_mib 是调用那一刻整块 GPU 的用量 / the result of
                                 gpu_info() or None; under WSL2 the driver is the Windows
                                 driver's version, and memory_used_mib is the device-wide usage
                                 at the moment of the call
            cpu, wsl             cpu_model() 和 is_wsl() / cpu_model() and is_wsl()
            cuda_runtime         cuda_runtime_versions()
            packages             package_versions()
            env_vars             所有以 CUPO_、OPENMM_、CUDA_ 开头的环境变量 / every environment
                                 variable that starts with CUPO_, OPENMM_ or CUDA_
            command              shlex.join(sys.argv)：带引号的命令行，可以原样贴回 shell /
                                 the command line with shell quoting, fit to be pasted back
                                 into a shell
            cuda_cache_disabled  CUDA_CACHE_DISABLE 是否为 "1"（见 ensure_runtime_environment）/
                                 whether CUDA_CACHE_DISABLE is "1" (see ensure_runtime_environment)
            utc_offset           date 的时区，time.strftime("%z")，例如 "+0800" / the time zone
                                 of date, time.strftime("%z"), e.g. "+0800"
            openmm_git_revision  OpenMM 这一份构建的 git 提交号（openmm.version.git_revision）；
                                 取不到时是 None / the git commit of this OpenMM build
                                 (openmm.version.git_revision); None when it cannot be read
            code                 code_fingerprints()：产生结果的源文件的 sha256 前 16 位 /
                                 code_fingerprints(): the first 16 hex digits of the sha256 of
                                 the source files behind the result
            gpu_clocks_locked    恒为 False：本项目不锁定 GPU 时钟，只记录（上游的 benchmark 先锁
                                 定再测量）/ always False: this project does not lock the GPU
                                 clocks, it records them (upstream's benchmarks lock them first)
            gpu_limits           gpu_limits()：功耗上限和最高时钟 / gpu_limits(): the power limit
                                 and the maximum clocks
            loadavg_1m           调用那一刻系统最近 1 分钟的平均负载；取不到时是 None / the 1-minute
                                 load average at the moment of the call; None when unavailable
            quiet_check          安静检查的参数 {"utilization_limit_pct", "samples", "pause_s",
                                 "settle_s", "wait_budget_s"}：门槛、读数次数、间隔、第一次读数
                                 之后至少隔多久，以及本进程的等待总预算 / the parameters of the
                                 quiet check: the limit, the number of readings, the pause, the
                                 least gap after the first reading, and the total wait budget of
                                 this process

    副作用 / Side effects:
        调用四次 nvidia-smi；读 /proc/cpuinfo、/proc/self/maps 和要算指纹的源文件。不使用 GPU。
        Calls nvidia-smi four times; reads /proc/cpuinfo, /proc/self/maps and the source files
        to be fingerprinted. Does not use the GPU.
    """
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "utc_offset": time.strftime("%z"),
        "python": sys.version.split()[0],
        "os": "%s %s (%s)" % (_platform.system(), _platform.release(), _platform.machine()),
        "openmm": mm.__version__,
        "openmm_git_revision": getattr(getattr(mm, "version", None), "git_revision", None),
        "plugin": "nv_openmm_plugin " + plugin_version(nv),
        "simulated": bool(simulate),
        "platform": plat.name,
        "precision": plat.precision,
        # WSL2 下 gpu["driver"] 是 Windows 驱动的版本 / under WSL2 gpu["driver"] is the Windows driver
        "gpu": gpu_info(smi_index(plat)),
        "cpu": cpu_model(),
        "wsl": is_wsl(),
        "cuda_runtime": cuda_runtime_versions(),
        "packages": package_versions(),
        "env_vars": {
            name: os.environ[name]
            for name in sorted(os.environ)
            if name.startswith(("CUPO_", "OPENMM_", "CUDA_"))
        },
        "command": shlex.join(sys.argv),
        "cuda_cache_disabled": os.environ.get("CUDA_CACHE_DISABLE") == "1",
        "code": code_fingerprints(),
        # 上游的 benchmark 先锁定时钟再测量；这里不锁，所以明说，并把上限记在旁边。
        # Upstream's benchmarks lock the clocks before they measure; here they are not locked, so
        # the record says so and keeps the limits next to it.
        "gpu_clocks_locked": False,
        "gpu_limits": gpu_limits(smi_index(plat)),
        "loadavg_1m": _loadavg_1m(),
        "quiet_check": {
            "utilization_limit_pct": QUIET_GPU_UTILIZATION_PCT,
            "samples": QUIET_CHECK_SAMPLES,
            "pause_s": QUIET_CHECK_PAUSE_S,
            "settle_s": QUIET_CHECK_SETTLE_S,
            "wait_budget_s": _quiet_wait["budget_s"],
        },
    }


# ==============================================================================================
# 3. 构建简单体系 / building simple systems
# ==============================================================================================
@dataclass
class Built:
    """一个参数化好、可以直接用来建 Context 的体系：拓扑、坐标和 OpenMM System。
    A parameterised system that is ready for a Context: topology, positions and the OpenMM
    System.

    由 build_* 函数返回，交给 prepare_start。System 里的非键力还是原版的 NonbondedForce（PME，
    截断 CUTOFF_NM，Ewald 容差 EWALD_TOLERANCE）；换成插件的力是 make_sim 的事。
    Returned by the build_* functions and handed to prepare_start. The nonbonded force of the
    System is still the stock NonbondedForce (PME, cutoff CUTOFF_NM, Ewald tolerance
    EWALD_TOLERANCE); swapping it for the plugin's force is the job of make_sim.
    """

    # 短名字，在结果文件里用作体系的名字，例如 "benzene_3.2nm"。
    # The short name by which result files call the system, e.g. "benzene_3.2nm".
    name: str
    topology: app.Topology
    positions: unit.Quantity  # (n_atoms, 3)，带长度单位 / with a length unit
    system: mm.System
    # 给人看的一行说明：力场、电荷方法、盒子。 / One line for people: force field, charges, box.
    description: str = ""

    @property
    def n_atoms(self) -> int:
        """粒子数（取自 System，包含水和所有溶质原子）。
        Number of particles (from the System; water and all solute atoms included)."""
        return self.system.getNumParticles()


def _create_kwargs(hmr_amu: float | None) -> dict[str, Any]:
    """ForceField.createSystem 的关键字参数：PME、截断 0.9 nm、容差 5e-4、氢键约束、刚性水、HMR。
    Keyword arguments for ForceField.createSystem: PME, 0.9 nm cutoff, tolerance 5e-4,
    constrained bonds to hydrogen, rigid water, HMR.

    和官方示例 samples/solvated_systems/sample.py 的 create_system() 是同一组设置；其中 PME、截断和
    容差正是插件对源力的要求（文件开头的限制 2）。所有 build_* 函数都从这里取参数，各个体系的设置
    因此一致。
    The settings of create_system() in the official sample
    samples/solvated_systems/sample.py; PME, cutoff and tolerance are what the plugin requires of
    a source force (limit 2 at the top of this file). Every build_* function takes its arguments
    from here, which keeps the systems consistent.

    参数 / Args:
        hmr_amu: 氢原子的质量 (amu)；None 或 0 表示不做氢质量重分配。
            The hydrogen mass (amu); None or 0 means no hydrogen mass repartitioning.
    """
    return dict(
        nonbondedMethod=app.PME,
        nonbondedCutoff=CUTOFF_NM * unit.nanometer,
        ewaldErrorTolerance=EWALD_TOLERANCE,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=(hmr_amu * unit.amu if hmr_amu else None),
    )


def build_water_box(edge_nm: float, hmr_amu: float | None = HYDROGEN_MASS_AMU) -> Built:
    """最简单的体系：边长 edge_nm 的立方 TIP3P 水盒子，只需要 OpenMM。
    The simplest system: a cubic TIP3P water box of edge edge_nm; needs OpenMM only.

    参数 / Args:
        edge_nm: 立方盒的边长 (nm)。要用插件，它必须 >= 3 x CUTOFF_NM = 2.7 nm（NPT 还要再多 3%，
            见 on_blockers）。
            Edge of the cubic box (nm). For the plugin it must be >= 3 x CUTOFF_NM = 2.7 nm (3 %
            more under NPT, see on_blockers).
        hmr_amu: 氢原子的质量 (amu)；None 或 0 表示不做氢质量重分配。
            The hydrogen mass (amu); None or 0 means no hydrogen mass repartitioning.

    返回 / Returns:
        Built，名字是 "water_<边长>nm"；水分子由 Modeller.addSolvent 放置，坐标还没有做能量最小化。
        A Built named "water_<edge>nm"; the water is placed by Modeller.addSolvent and the
        coordinates are not minimised yet.
    """
    ff = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [] * unit.nanometer)
    modeller.addSolvent(
        ff, model="tip3p", boxSize=mm.Vec3(edge_nm, edge_nm, edge_nm) * unit.nanometer
    )
    system = ff.createSystem(modeller.topology, **_create_kwargs(hmr_amu))
    return Built(
        "water_%.1fnm" % edge_nm,
        modeller.topology,
        modeller.positions,
        system,
        "TIP3P water, %.1f nm cubic box" % edge_nm,
    )


def build_solute_in_water(
    edge_nm: float,
    smiles: str = "c1ccccc1",
    solute_name: str = "benzene",
    hmr_amu: float | None = HYDROGEN_MASS_AMU,
    log: Logger | None = say,
) -> Built:
    """一个小分子溶在立方 TIP3P 水盒子里：默认是苯，也就是 demo3 里 FEP（苯 -> 甲苯）的端点 A。
    A small molecule in a cubic TIP3P water box: benzene by default, i.e. end state A of the FEP
    of demo3 (benzene -> toluene).

    需要 openff-toolkit 和 openmmforcefields（setup_env.sh 装 openfe 时一并装上）。小分子用
    OpenFF 2.2.1，水用 TIP3P；溶质放在盒子中心，不加离子，所以溶质应当是中性分子。
    Needs openff-toolkit and openmmforcefields (setup_env.sh installs them together with openfe).
    The small molecule gets OpenFF 2.2.1, the water TIP3P; the solute sits in the centre of the
    box and no ions are added, so the solute should be a neutral molecule.

    部分电荷先试 am1bcc（要调用 AmberTools 的 antechamber），失败就打印原因并退回 Gasteiger；实际
    用的方法通过 log 打印出来，也写进返回值的 description。ON 和 OFF 用的是同一个 System，所以电荷
    方法不影响两者的对比；它影响的是这个体系本身的物理是否合理。
    Partial charges: am1bcc first (it calls AmberTools' antechamber); when that fails the reason
    is printed and Gasteiger charges are used instead. The method actually used is printed
    through log and is part of the returned description. ON and OFF run the same System, so the
    charge method does not affect their comparison; what it affects is how physical the system
    itself is.

    参数 / Args:
        edge_nm: 立方盒的边长 (nm)；对插件的要求同 build_water_box。
            Edge of the cubic box (nm); the plugin's requirement is that of build_water_box.
        smiles: 溶质的 SMILES。 / SMILES of the solute.
        solute_name: 溶质的名字，用在体系名和 description 里。
            Name of the solute, used in the system name and the description.
        hmr_amu: 氢原子的质量 (amu)；None 或 0 表示不做氢质量重分配。
            The hydrogen mass (amu); None or 0 means no hydrogen mass repartitioning.
        log: 打印电荷方法和失败原因的函数；None 则不打印。
            Prints the charge method and failure reasons; None prints nothing.

    返回 / Returns:
        Built，名字是 "<solute_name>_<边长>nm"；坐标还没有做能量最小化。
        A Built named "<solute_name>_<edge>nm"; the coordinates are not minimised yet.

    抛出 / Raises:
        RuntimeError: am1bcc 和 Gasteiger 两种电荷都算不出来。
            Neither am1bcc nor Gasteiger charges could be assigned.
    """
    from openff.toolkit import Molecule
    from openmmforcefields.generators import SystemGenerator

    mol = Molecule.from_smiles(smiles)
    mol.name = solute_name
    mol.generate_conformers(n_conformers=1)
    charge_method = None
    for method in ("am1bcc", "gasteiger"):
        try:
            mol.assign_partial_charges(method)
            charge_method = method
            break
        except Exception as err:  # noqa: BLE001  (the toolkit raises several unrelated types here)
            first_line = (str(err).strip().splitlines() or [""])[0][:300]
            reason = "%s: %s" % (type(err).__name__, first_line)
            if log and method == "am1bcc":
                log(
                    "am1bcc 电荷计算失败（%s）；退回 Gasteiger 电荷。" % reason,
                    "am1bcc charges failed (%s); falling back to Gasteiger charges." % reason,
                )
            elif log:
                log(
                    "%s 电荷计算失败（%s）。" % (method, reason),
                    "%s charges failed (%s)." % (method, reason),
                )
    if charge_method is None:
        raise RuntimeError("could not assign partial charges to %s" % smiles)
    if log:
        log(
            "%s 的部分电荷方法：%s" % (solute_name, charge_method),
            "partial charge method for %s: %s" % (solute_name, charge_method),
        )
    kwargs = _create_kwargs(hmr_amu)
    generator = SystemGenerator(
        forcefields=["amber/ff14SB.xml", "amber/tip3p_standard.xml"],
        small_molecule_forcefield="openff-2.2.1",
        molecules=[mol],
        forcefield_kwargs={k: kwargs[k] for k in ("constraints", "rigidWater", "hydrogenMass")},
        periodic_forcefield_kwargs={
            k: kwargs[k] for k in ("nonbondedMethod", "nonbondedCutoff", "ewaldErrorTolerance")
        },
    )
    topology = mol.to_topology().to_openmm()
    positions = mol.conformers[0].to_openmm()
    centre = np.mean(positions.value_in_unit(unit.nanometer), axis=0)
    # 把溶质的几何中心移到 (edge/2, edge/2, edge/2)，即从原点起算的盒子的中心：这样加水之后溶质
    # 不会跨在盒子的边界上。
    # Move the geometric centre of the solute to (edge/2, edge/2, edge/2), the centre of a box
    # that starts at the origin, so that the solvated solute does not straddle a face of the box.
    shifted = (positions.value_in_unit(unit.nanometer) - centre + edge_nm / 2.0) * unit.nanometer
    modeller = app.Modeller(topology, shifted)
    modeller.addSolvent(
        generator.forcefield,
        model="tip3p",
        boxSize=mm.Vec3(edge_nm, edge_nm, edge_nm) * unit.nanometer,
        neutralize=False,
    )
    system = generator.create_system(modeller.topology)
    return Built(
        "%s_%.1fnm" % (solute_name, edge_nm),
        modeller.topology,
        modeller.positions,
        system,
        "%s (OpenFF 2.2.1, %s charges) in TIP3P water, %.1f nm cubic box"
        % (solute_name, charge_method, edge_nm),
    )


# build_named 认识的 OpenMM 自带 benchmark 体系：名字 -> 已溶剂化的 PDB 文件名。
# The benchmark systems of OpenMM that build_named knows: name -> file name of the solvated PDB.
_OPENMM_BENCHMARKS = {"dhfr": "5dfr_solv-cube_equil.pdb", "apoa1": "apoa1.pdb"}


def find_openmm_benchmark(name: str) -> str | None:
    """在本机的 OpenMM 安装里找官方 benchmark 体系的 PDB 文件；找不到返回 None，不下载。
    Look for the PDB file of an OpenMM benchmark system in the local OpenMM installation; None
    when it is absent; nothing is downloaded.

    依次查找：环境变量 CUPO_OPENMM_BENCHMARKS_DIR 指的目录；然后是 sys.prefix、$CONDA_PREFIX 和
    /opt/openmm 之下的 share/openmm/examples/benchmarks/。本项目的 conda 环境（conda-forge 的
    openmm 8.4.0）在这个目录里带着这两个文件。
    Searched in this order: the directory named by the environment variable
    CUPO_OPENMM_BENCHMARKS_DIR; then share/openmm/examples/benchmarks/ under sys.prefix,
    $CONDA_PREFIX and /opt/openmm. This project's conda environment (openmm 8.4.0 from
    conda-forge) ships both files in that directory.

    参数 / Args:
        name: "dhfr" 或 "apoa1"；其他名字抛出 KeyError。
            "dhfr" or "apoa1"; any other name raises KeyError.

    返回 / Returns:
        文件的路径；哪个目录里都没有时是 None。
        The path of the file, or None when no directory has it.
    """
    filename = _OPENMM_BENCHMARKS[name]
    roots = [
        os.environ.get("CUPO_OPENMM_BENCHMARKS_DIR"),
    ]
    for prefix in (sys.prefix, os.environ.get("CONDA_PREFIX"), "/opt/openmm"):
        if prefix:
            roots.append(os.path.join(prefix, "share", "openmm", "examples", "benchmarks"))
    for root in roots:
        if root and os.path.isfile(os.path.join(root, filename)):
            return os.path.join(root, filename)
    return None


def build_from_pdb(
    path: str,
    name: str | None = None,
    forcefields: Sequence[str] = ("amber14-all.xml", "amber14/tip3p.xml"),
    hmr_amu: float | None = HYDROGEN_MASS_AMU,
) -> Built:
    """从一个已经溶剂化的 PDB 建体系，例如 OpenMM 自带的 DHFR（23,558 个原子）。
    Build a system from a PDB that is solvated already, e.g. the DHFR that ships with OpenMM
    (23,558 atoms).

    PDB 必须自带周期盒（CRYST1）、全部氢原子和溶剂：这里只读文件、套力场，不加氢、不加水、不加
    离子。
    The PDB has to bring its periodic box (CRYST1), all hydrogens and the solvent: the file is
    only read and parameterised here; no hydrogens, water or ions are added.

    参数 / Args:
        path: PDB 文件的路径。 / Path of the PDB file.
        name: 体系的短名字；None 时用不带扩展名的文件名。
            Short name of the system; None takes the file name without its extension.
        forcefields: 交给 openmm.app.ForceField 的 XML 文件名；默认是 Amber14 + TIP3P。
            XML file names for openmm.app.ForceField; Amber14 + TIP3P by default.
        hmr_amu: 氢原子的质量 (amu)；None 或 0 表示不做氢质量重分配。
            The hydrogen mass (amu); None or 0 means no hydrogen mass repartitioning.

    返回 / Returns:
        Built；坐标就是 PDB 里的坐标。 / A Built; the positions are those of the PDB.
    """
    pdb = app.PDBFile(path)
    ff = app.ForceField(*forcefields)
    system = ff.createSystem(pdb.topology, **_create_kwargs(hmr_amu))
    return Built(
        name or os.path.splitext(os.path.basename(path))[0],
        pdb.topology,
        pdb.positions,
        system,
        "%s with %s" % (os.path.basename(path), ", ".join(forcefields)),
    )


def build_named(spec: str, hmr_amu: float | None = HYDROGEN_MASS_AMU) -> Built:
    """按一个简短的描述建体系，例如 "water:3.2"；这是命令行上 --system / --systems 的写法。
    Build a system from a short spec such as "water:3.2"; this is the notation of --system /
    --systems on the command line.

    参数 / Args:
        spec: 下列形式之一 / one of:
            water:EDGE     TIP3P 水盒子，边长 EDGE nm；省略 ":EDGE" 时是 3.2
                           TIP3P water box of edge EDGE nm; 3.2 when ":EDGE" is left out
            benzene:EDGE   苯 + TIP3P 水，边长 EDGE nm；省略时是 3.2
                           benzene in TIP3P water, edge EDGE nm; 3.2 when left out
            dhfr | apoa1   OpenMM 自带的 benchmark 体系（Amber14 + TIP3P）
                           the benchmark systems that ship with OpenMM (Amber14 + TIP3P)
            pdb:FILE       任意一个已溶剂化的 PDB（Amber14 + TIP3P）
                           any solvated PDB (Amber14 + TIP3P)
        hmr_amu: 氢原子的质量 (amu)；None 或 0 表示不做氢质量重分配。
            The hydrogen mass (amu); None or 0 means no hydrogen mass repartitioning.

    返回 / Returns:
        Built（见 build_water_box、build_solute_in_water、build_from_pdb）。
        A Built (see build_water_box, build_solute_in_water, build_from_pdb).

    抛出 / Raises:
        ValueError: 不认识的描述，或者 EDGE 不是数。 / An unknown spec, or an EDGE that is no number.
        FileNotFoundError: dhfr / apoa1 的 PDB 在本机的 OpenMM 安装里找不到（可用
            CUPO_OPENMM_BENCHMARKS_DIR 指定目录）。
            The PDB of dhfr / apoa1 is not in the local OpenMM installation (point
            CUPO_OPENMM_BENCHMARKS_DIR at its directory).
    """
    kind, _, arg = spec.partition(":")
    if kind == "water":
        return build_water_box(float(arg or 3.2), hmr_amu)
    if kind == "benzene":
        return build_solute_in_water(float(arg or 3.2), hmr_amu=hmr_amu)
    if kind in _OPENMM_BENCHMARKS:
        path = find_openmm_benchmark(kind)
        if path is None:
            raise FileNotFoundError(
                "OpenMM benchmark file for %r not found under share/openmm/examples/benchmarks "
                "(set CUPO_OPENMM_BENCHMARKS_DIR)" % kind
            )
        ffs = ("amber14-all.xml", "amber14/tip3p.xml")
        return build_from_pdb(path, kind, ffs, hmr_amu)
    if kind == "pdb":
        return build_from_pdb(arg, hmr_amu=hmr_amu)
    raise ValueError(
        "unknown system spec %r (use water:EDGE, benzene:EDGE, dhfr, apoa1 or pdb:FILE)" % spec
    )


# ==============================================================================================
# 4. 体系检查与力的替换 / checks and the force swap
# ==============================================================================================
def perpendicular_widths_nm(box_vectors: Sequence[Any]) -> tuple[float, float, float]:
    """周期盒三组相对的面之间的距离 (nm)；长方体盒子时就是三条边长。
    Distances between the three pairs of opposite faces of the periodic cell (nm); the edge
    lengths for a rectangular box.

    on_blockers 拿它和 3 x 截断比较。每个宽度 = 体积 / 对应那个面的面积，例如 a 方向是
    V / |b x c|。build_water_box 和 build_solute_in_water 建的都是立方盒；对斜盒子，用面间距当
    "宽度"是本文件的选择，没有对照过插件自己对斜盒子的判据。
    on_blockers compares it with 3 x cutoff. Each width = volume / area of the corresponding
    face, e.g. V / |b x c| along a. build_water_box and build_solute_in_water create cubic boxes;
    taking the face-to-face distance as the "width" of a triclinic cell is this file's choice and
    was not checked against the plugin's own criterion for triclinic cells.

    参数 / Args:
        box_vectors: 三个盒矢量 a、b、c；分量可以带 OpenMM 的长度单位，也可以是以 nm 计的数。
            The three cell vectors a, b, c; components may carry an OpenMM length unit or be
            bare numbers in nm.

    返回 / Returns:
        (沿 a, 沿 b, 沿 c) 三个宽度，单位 nm。 / The three widths (along a, b, c) in nm.
    """
    v = [
        [c.value_in_unit(unit.nanometer) if unit.is_quantity(c) else float(c) for c in vec]
        for vec in box_vectors
    ]
    a, b, c = v

    def cross(p: Sequence[float], q: Sequence[float]) -> list[float]:
        """三维矢量的叉积 p x q。 / Cross product p x q of two 3-vectors."""
        return [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]

    def norm(p: Sequence[float]) -> float:
        """矢量的长度。 / Euclidean length of a vector."""
        return math.sqrt(sum(x * x for x in p))

    vol = abs(sum(x * y for x, y in zip(a, cross(b, c), strict=True)))
    return vol / norm(cross(b, c)), vol / norm(cross(c, a)), vol / norm(cross(a, b))


def stock_nonbonded_indices(system: mm.System, nv: NvModule | None = None) -> list[int]:
    """System 里原版 NonbondedForce 的下标；模拟器冒充的"插件力"不算在内。
    Indices of the stock NonbondedForce objects in a System; the simulator's stand-ins for
    plugin forces are not counted.

    真实插件的力是它自己的类（不是 openmm.NonbondedForce 的子类），isinstance 就把它排除了。模拟器
    的"插件力"其实是带标记的原版 NonbondedForce，要靠 nv.is_plugin_force 才认得出来；nv 是 None
    或真实插件时没有这个函数，也不需要它。
    The real plugin's force is a class of its own (no subclass of openmm.NonbondedForce) and
    fails the isinstance test. The simulator's "plugin force" is a tagged stock NonbondedForce
    and can only be recognised through nv.is_plugin_force; None and the real plugin have no such
    function and need none.
    """
    sim_check = getattr(nv, "is_plugin_force", None) if nv is not None else None
    return [
        i
        for i, f in enumerate(system.getForces())
        if isinstance(f, mm.NonbondedForce) and not (sim_check and sim_check(f))
    ]


def on_blockers(system: mm.System, ensemble: str = "nvt", nv: NvModule | None = None) -> list[str]:
    """列出这个 System 不能交给 cuPotential 的原因；空列表表示可以。
    List the reasons why this System cannot be given to cuPotential; an empty list means it
    can.

    要在创建 Context 之前调用（make_sim 会调用它）：其中盒子太小这一条，真实插件的反应是中止进程，
    事后无从补救。检查的是文件开头的限制 2 和 3：
      * 恰好有一个原版 NonbondedForce（不是的话只返回这一条，后面的检查无从做起）
      * 非键方法是 PME 或 LJPME
      * Ewald 容差正好是 EWALD_TOLERANCE
      * PME 网格没有手动指定
      * 盒子的最小宽度 >= 3 x 截断；ensemble 是 "npt" 时再乘上 NPT_BOX_MARGIN
    It has to run before a Context is created (make_sim calls it): to a box that is too small the
    real plugin reacts by aborting the process, which cannot be undone afterwards. The checks are
    limits 2 and 3 from the top of this file:
      * exactly one stock NonbondedForce (otherwise this single reason is returned; the other
        checks have nothing to work on)
      * the nonbonded method is PME or LJPME
      * the Ewald tolerance is exactly EWALD_TOLERANCE
      * the PME mesh is not pinned
      * the smallest box width is >= 3 x cutoff, times NPT_BOX_MARGIN when ensemble is "npt"

    参数 / Args:
        system: 还没有换力的 System（只读）；盒子取它的默认周期盒矢量。
            The System before the force swap (read only); the box is its default periodic box.
        ensemble: "nvt" 或 "npt"；只影响盒宽的下限。
            "nvt" or "npt"; affects the lower bound of the box width only.
        nv: 插件模块；只在模拟器下用到，用来排除它冒充的插件力。
            The plugin module; used with the simulator only, to leave out its stand-in forces.

    返回 / Returns:
        原因的列表，每一条都是"中文 / English"形式的双语文字；make_sim 用 "; " 把它们连成
        CupoRefusal 的消息。
        The list of reasons, each one bilingual in the form "Chinese / English"; make_sim joins
        them with "; " into the message of a CupoRefusal.
    """
    reasons = []
    idx = stock_nonbonded_indices(system, nv)
    if len(idx) != 1:
        return [
            "需要恰好一个 NonbondedForce，找到 %d 个 / expected exactly one NonbondedForce, found %d"
            % (len(idx), len(idx))
        ]
    f = system.getForce(idx[0])
    if f.getNonbondedMethod() not in (mm.NonbondedForce.PME, mm.NonbondedForce.LJPME):
        reasons.append("非键方法必须是 PME 或 LJPME / the nonbonded method must be PME or LJPME")
    if f.getEwaldErrorTolerance() != EWALD_TOLERANCE:
        reasons.append(
            "Ewald 容差必须正好是 5e-4（当前 %g）/ the Ewald tolerance must be exactly 5e-4 (is %g)"
            % (f.getEwaldErrorTolerance(), f.getEwaldErrorTolerance())
        )
    alpha, nx, ny, nz = f.getPMEParameters()
    if nx or ny or nz:
        reasons.append(
            "PME 网格不能手动指定；请 setPMEParameters(0,0,0,0) / "
            "the PME mesh must not be pinned; call setPMEParameters(0,0,0,0)"
        )
    rc = f.getCutoffDistance().value_in_unit(unit.nanometer)
    need = 3.0 * rc * (NPT_BOX_MARGIN if ensemble == "npt" else 1.0)
    wmin = min(perpendicular_widths_nm(system.getDefaultPeriodicBoxVectors()))
    if wmin < need:
        # 低于插件自己的下限，还是只低于本项目为 NPT 留的余量
        # below the plugin's own floor, or only below our NPT margin
        below_floor = wmin < 3.0 * rc
        reasons.append(
            "盒子最小宽度 %.3f nm < %.3f nm（3 x 截断%s）；%s / smallest box width %.3f nm < %.3f nm (3 x cutoff%s); %s"
            % (
                wmin,
                need,
                "，含 3% 的 NPT 余量" if ensemble == "npt" else "",
                "按插件测试里的说明，真实插件遇到这种盒子会中止进程"
                if below_floor
                else "恒压器一旦把盒子压到 3 x 截断以下，真实插件会报错，所以这里留了余量",
                wmin,
                need,
                " with the 3 % NPT margin" if ensemble == "npt" else "",
                "according to the plugin's tests the real plugin aborts the process on such a box"
                if below_floor
                else "the real plugin raises an error once the barostat shrinks the box below 3 x cutoff, hence the margin",
            )
        )
    return reasons


def ccma_constraints(system: mm.System) -> int:
    """nv.LangevinMiddleIntegrator 解不了的约束条数；0 表示这个体系可以用 nv 积分器。
    Number of constraints nv.LangevinMiddleIntegrator cannot solve; 0 means the nv integrator
    can take this System.

    这是 cuPotential v0.3.5 的 findConstraintClusters()（plugins/openmm/cpp/platforms/cuda/src/
    integrator/ConstraintClusters.hpp）的 Python 移植，步骤和判据都照原样。插件只解两种形状：
      (1) 刚性三点水：三个原子两两约束成一个孤立的三角形，三条边里至少两条等长（SETTLE）；
      (2) "星形"：一个中心原子连 1 到 3 个外围原子，外围原子只有这一条约束，而且各条的长度相同、
          外围原子的质量相同（SHAKE）。
    其余的约束需要 CCMA 那样的耦合求解器，插件没有，只把它们数出来；真实插件在创建 Context 时对
    这个数不为 0 的体系抛出 "... constraint(s) that require CCMA"。在 Python 里先算出同一个数，
    make_sim 就能在创建 Context 之前决定回退到原版积分器，不必靠捕获那个异常。
    A Python port of findConstraintClusters() of cuPotential v0.3.5
    (plugins/openmm/cpp/platforms/cuda/src/integrator/ConstraintClusters.hpp) that keeps its
    steps and criteria. The plugin solves two shapes only:
      (1) rigid three-site water: three atoms joined pairwise into an isolated triangle, at least
          two of the three lengths equal (SETTLE);
      (2) "stars": one central atom with 1 to 3 outer atoms that have this one constraint only,
          all with the same length and the same outer mass (SHAKE).
    Every other constraint would need a coupled solver such as CCMA, which the plugin does not
    have; such constraints are only counted, and for a System where the count is not 0 the real
    plugin raises "... constraint(s) that require CCMA" at Context creation. With the same count
    computed in Python first, make_sim can fall back to the stock integrator before a Context is
    created instead of catching that exception.

    结果只有和 C++ 一致才有用，所以细节也照搬：三角形的等长在单精度下比较；星形里的"相同"指相对
    差不超过 1e-8；两端都没有质量的约束被忽略；一条约束算不算已归组，只看它的第一个端点。
    The result is useful only if it agrees with the C++, so the details are copied too: the
    triangle's lengths are compared in single precision; "the same" in a star means a relative
    difference of at most 1e-8; a constraint between two massless atoms is ignored; whether a
    constraint is accounted for is decided by its first endpoint alone.

    参数 / Args:
        system: 要检查的 System（只读）。 / The System to check (read only).

    返回 / Returns:
        既不在刚性水三角形里、也不在可用星形里的约束条数。
        The number of constraints that belong neither to a rigid-water triangle nor to a usable
        star.
    """
    import struct

    def f32(x: float) -> float:
        """x 舍入到单精度后的值：C++ 的求解器用 float 的长度，舍入后相等的两个长度对它就是相等的。
        x rounded to single precision: the C++ solver works with float lengths, so two lengths
        that round to the same float are equal for it."""
        return struct.unpack("f", struct.pack("f", x))[0]

    n = system.getNumParticles()
    mass = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    # 第 1 步：留下至少一端有质量的约束。两端都没有质量的约束对动力学没有影响，C++ 完全忽略它，
    # 也不把它算作解不了的。
    # Step 1: keep every constraint with at least one massive atom. A constraint between two
    # massless atoms has no effect on the dynamics; the C++ ignores it and does not count it as
    # unsolved either.
    edges = []
    for k in range(system.getNumConstraints()):
        a, b, d = system.getConstraintParameters(k)
        if mass[a] == 0.0 and mass[b] == 0.0:
            continue
        edges.append((a, b, d.value_in_unit(unit.nanometer)))
    if not edges:
        return 0
    degree = [0] * n
    edges_of = [[] for _ in range(n)]
    for k, (a, b, _d) in enumerate(edges):
        degree[a] += 1
        degree[b] += 1
        edges_of[a].append(k)
        edges_of[b].append(k)

    def other(e: int, atom: int) -> int:
        """约束 e 上除 atom 之外的另一个原子。 / The atom at the other end of constraint e."""
        return edges[e][1] if edges[e][0] == atom else edges[e][0]

    taken = [0] * n
    # 第 2 步：三角形 = 刚性水。只从三个原子里下标最小的那个出发，每个三角形就只被访问一次。
    # Step 2: triangles = rigid water. Starting from the lowest index of the three only, each
    # triangle is visited exactly once.
    for p in range(n):
        if degree[p] != 2:
            continue
        e1, e2 = edges_of[p]
        q, r = other(e1, p), other(e2, p)
        if q == r or q < p or r < p or degree[q] != 2 or degree[r] != 2:
            continue
        eqr = [e for e in edges_of[q] if e != e1 and other(e, q) == r]
        if not eqr:
            continue
        lengths = (f32(edges[e1][2]), f32(edges[e2][2]), f32(edges[eqr[-1]][2]))
        if lengths[0] != lengths[1] and lengths[0] != lengths[2] and lengths[1] != lengths[2]:
            continue  # 三条都不等长：留给星形搜索 / three different lengths
        taken[p] = taken[q] = taken[r] = 1

    stars: dict[int, dict[str, Any]] = {}
    spoiled = [0] * n

    def differs(value: float, reference: float) -> bool:
        """value 和 reference 的相对差是否超过 1e-8（星形里的键长、质量必须相同）。
        Whether value differs from reference by more than 1e-8 relative (a star needs one length
        and one mass)."""
        difference = abs(value - reference)
        # C++ 里除以 0 不报错：结果是 inf（算不同）或 NaN（比较为假，算相同）。Python 会抛
        # ZeroDivisionError，所以这里把同样的结果写出来。
        # Dividing by 0 is no error in C++: the result is inf (differs) or NaN (the comparison is
        # false, i.e. the same). Python would raise ZeroDivisionError, so the same outcome is
        # spelled out here.
        if reference == 0.0:
            return difference > 0.0
        return difference / reference > 1e-8

    def abandon(central: int) -> None:
        """作废以 central 为中心的星形，并把作废沿着共用的原子传给相邻的星形。
        Give up the star around central and pass that on to the stars that share an atom with it."""
        stars[central]["usable"] = False
        pending = [central]
        while pending:
            star = stars[pending.pop()]
            spoiled[star["central"]] = 1
            for atom in star["outer"]:
                spoiled[atom] = 1
            for atom in star["outer"]:
                if atom in stars and stars[atom]["usable"]:
                    stars[atom]["usable"] = False
                    pending.append(atom)

    # 第 3 步：星形。按 System 里的顺序走一遍剩下的约束，每个中心原子长出一个候选星形；成不了星形
    # 的形状（链、环、还有别的约束的外围原子）里的原子被标成 spoiled，并连带作废碰到它们的星形。
    # Step 3: stars. The remaining constraints are walked in System order, growing one candidate
    # star per central atom; atoms of a shape that cannot be a star (a chain, a ring, an outer atom
    # with further constraints) are marked spoiled, which also gives up every star that meets them.
    for a, b, d in edges:
        if taken[a]:
            continue
        # 中心原子是约束多于一条的那一端（两端都是时取第一个端点）；都不是时取下标小的。
        # The central atom is the endpoint with more than one constraint (the first endpoint wins
        # a tie); if neither has, the lower index.
        if degree[a] > 1:
            central, outer = a, b
        elif degree[b] > 1:
            central, outer = b, a
        else:
            central, outer = (a, b) if a < b else (b, a)
        star = stars.setdefault(
            central, {"central": central, "usable": True, "outer": [], "length": 0.0, "w": 0.0}
        )
        w = 1.0 / mass[outer] if mass[outer] else float("inf")
        if len(star["outer"]) >= 3 or (
            star["outer"] and (differs(d, star["length"]) or differs(w, star["w"]))
        ):
            star["usable"] = False
        else:
            star["outer"].append(outer)
            star["length"], star["w"] = d, w
        if degree[outer] != 1 or spoiled[a] or spoiled[b]:
            abandon(central)
            if outer in stars and stars[outer]["usable"]:
                abandon(outer)
    # 第 4 步：留下幸存的星形：仍然可用、没有 spoiled 的原子、中心原子的每条约束都对应一个外围原子。
    # Step 4: keep the stars that survived: still usable, no spoiled atom, and every constraint of
    # the central atom accounted for by an outer atom.
    for central in sorted(stars):
        star = stars[central]
        if (
            star["usable"]
            and not spoiled[central]
            and len(star["outer"]) == degree[central]
            and not any(spoiled[atom] for atom in star["outer"])
        ):
            taken[central] = 1
            for atom in star["outer"]:
                taken[atom] = 1
    # 第 5 步：第一个端点不在任何一组里的约束就是解不了的。
    # Step 5: a kept constraint whose first endpoint is in no group is unsolved.
    return sum(1 for a, _b, _d in edges if not taken[a])


def add_plugin_force(system: mm.System, force: mm.Force) -> int:
    """把一个插件力加进 System 并返回它的下标；模拟器下把它的伴随力也一并加进去。
    Add a plugin force to a System and return its index; with the simulator its companion
    forces are added as well.

    真实插件下这就是 system.addForce(force)。模拟器没有"带表达式的力"这种东西，它用两个原版的力
    来表示：带标记的 NonbondedForce，加上一个装着表达式的伴随力（放在 force._sim_companions 里）。
    凡是往 System 里加插件力的地方都走这个函数，两种情况下得到的 System 才都是完整的。
    With the real plugin this is system.addForce(force). The simulator has no such thing as a
    force that carries an expression and represents one by two stock forces: the tagged
    NonbondedForce plus a companion force that holds the expression (kept in
    force._sim_companions). Every place that adds a plugin force to a System goes through this
    function, so that the System is complete in both cases.

    返回 / Returns:
        force 自己在 system 里的下标（伴随力排在它后面）。
        The index of force itself in the system (companions come after it).
    """
    index = system.addForce(force)
    for companion in getattr(force, "_sim_companions", ()):
        system.addForce(companion)
    return index


def swap_nonbonded(system: mm.System, nv: NvModule, method: str = "prolate") -> mm.Force:
    """核心的一步：把 System 里的 openmm.NonbondedForce 换成 nv.NonbondedForce，返回新的力。
    THE core step: replace the System's openmm.NonbondedForce by nv.NonbondedForce and return
    the new force.

    写法和官方示例的 swap_in_nv_force() 一样：用原版的力构造插件的力（粒子、exceptions、截断等
    都从原版的力复制过来），addForce，再把原版的力 removeForce 掉。
    Written like swap_in_nv_force() of the official sample: the plugin force is constructed from
    the stock one (particles, exceptions, cutoff and so on are copied from it), added with
    addForce, and the stock force is removed with removeForce.

    盒子余量（boxSafetyFactor）用 AutoBoxSafety：插件到创建 Context 时、System 已经完整了才定它，
    没有起作用的恒压器取 1.0，有则取 1.15。所以先换力、后加恒压器（make_sim 的顺序）没有问题。
    The box headroom (boxSafetyFactor) is AutoBoxSafety: the plugin decides it at Context
    creation, when the System is complete, as 1.0 without an active barostat and 1.15 with one.
    Swapping the force first and adding the barostat afterwards (the order of make_sim) is
    therefore fine.

    参数 / Args:
        system: 恰好含有一个原版 NonbondedForce 的 System；会被就地修改。
            A System with exactly one stock NonbondedForce; modified in place.
        nv: 插件模块。 / The plugin module.
        method: 静电的分裂方式 / the splitting of the electrostatics:
            "prolate"  插件默认的 C2 Prolate 分裂。按插件头文件 NonbondedForce.h 的说明，它和 PME
                       的有限网格误差不同，两者不必一致到舍入误差。ON 和 OFF 在单点上差多少，由
                       compare_energy_forces 来量，数值出自你自己的运行。
                       The plugin's default C2 Prolate splitting. According to the plugin header
                       NonbondedForce.h its finite-mesh error differs from that of PME and the
                       two need not agree to round-off. How far ON is from OFF at a single point
                       is what compare_energy_forces measures; the values come from your own
                       runs.
            "pme"      Ewald 分裂，alpha 和网格都和原版 PME 相同；同一份头文件说，目的是和原版平台
                       比较而不是求快时该选它。
                       Ewald splitting with the alpha and mesh of stock PME; the same header
                       names it as the choice when the point is to be compared with the stock
                       platform rather than to be fast.
            其他任何值都按 "prolate" 处理。 / Any other value is treated as "prolate".

    返回 / Returns:
        新的 nv.NonbondedForce；它已经在 system 里，原版的力已经删掉。
        The new nv.NonbondedForce; it is in the system already and the stock force is gone.

    抛出 / Raises:
        CupoRefusal: System 里的原版 NonbondedForce 不是恰好一个。
            The System does not hold exactly one stock NonbondedForce.
    """
    idx = stock_nonbonded_indices(system, nv)
    if len(idx) != 1:
        raise CupoRefusal(
            "需要恰好一个原版 NonbondedForce，找到 %d 个 / expected exactly one stock NonbondedForce, "
            "found %d" % (len(idx), len(idx))
        )
    source = system.getForce(idx[0])
    if method == "pme":
        force = nv.NonbondedForce(source, nv.NonbondedForce.AutoBoxSafety, nv.NonbondedForce.PME)
    else:
        force = nv.NonbondedForce(source)
    add_plugin_force(system, force)
    system.removeForce(idx[0])
    return force


# OpenMM 自带的四种恒压器；strip_barostats 按类把它们认出来。
# The four barostats that come with OpenMM; strip_barostats recognises them by class.
_BAROSTATS = (
    mm.MonteCarloBarostat,
    mm.MonteCarloAnisotropicBarostat,
    mm.MonteCarloFlexibleBarostat,
    mm.MonteCarloMembraneBarostat,
)


def remove_forces(system: mm.System, predicate: Callable[[mm.Force], bool]) -> int:
    """删除 System 里所有让 predicate 为真的力，返回删掉的个数。
    Remove every force of a System for which predicate is true; returns how many were removed.

    从后往前删：删掉一个力之后，它后面的力下标都会减一，从前往后删就会跳过或删错。
    Removal goes back to front: removing a force lowers the index of every force after it, and a
    front-to-back loop would skip forces or remove the wrong ones.

    参数 / Args:
        system: 被就地修改的 System。 / The System, modified in place.
        predicate: 对每个力调用一次；返回真的被删除。
            Called once per force; a force for which it returns true is removed.
    """
    removed = 0
    for i in reversed(range(system.getNumForces())):
        if predicate(system.getForce(i)):
            system.removeForce(i)
            removed += 1
    return removed


def strip_barostats(system: mm.System) -> int:
    """删除 System 里所有的恒压器（原版的、插件的、模拟器的），返回删掉的个数。
    Remove every barostat from a System (stock, plugin and simulator ones); returns how many
    were removed.

    prepare_start 和 make_sim 先用它把 System 清成没有恒压器的状态，再按系综加上该用的那一个：
    一个 System 里同时有插件的和原版的恒压器，会在创建 Context 时被插件拒绝（上游
    nv.MonteCarloBarostat 的说明）。认恒压器的三个判据：
      * OpenMM 自带的四个恒压器类（_BAROSTATS）
      * 类名是 "MonteCarloBarostat" 的对象：插件的恒压器是它自己的类，不是原版类的子类
      * 名字以 "nv.MonteCarloBarostat" 开头的力：模拟器 cupo_sim 给它的替身起的名字
    prepare_start and make_sim use it to bring a System to a state without any barostat before
    they add the one the ensemble needs: a System that holds a plugin barostat next to a stock
    one is rejected by the plugin at Context creation (upstream's note on
    nv.MonteCarloBarostat). A barostat is recognised by one of three criteria:
      * the four barostat classes that come with OpenMM (_BAROSTATS)
      * an object whose class is named "MonteCarloBarostat": the plugin's barostat is a class of
        its own, no subclass of the stock one
      * a force whose name starts with "nv.MonteCarloBarostat": the name the simulator cupo_sim
        gives its stand-in
    """
    return remove_forces(
        system,
        lambda f: (
            isinstance(f, _BAROSTATS)
            or type(f).__name__ == "MonteCarloBarostat"
            or f.getName().startswith("nv.MonteCarloBarostat")
        ),
    )


def strip_cm_remover(system: mm.System) -> int:
    """删除 System 里所有的 CMMotionRemover，返回删掉的个数。
    Remove every CMMotionRemover from a System; returns how many were removed.

    用 nv 积分器之前必须做（它自己去质心运动，留着原版的就会两个都执行）；make_sim 在其余情况下
    也先删再加，好把去质心的间隔换成 com_frequency。
    Required before the nv integrator is used (it removes centre-of-mass motion itself, and a
    stock remover left in place would run as well); in the other cases make_sim removes and
    re-adds too, in order to set the removal interval to com_frequency.
    """
    return remove_forces(system, lambda f: isinstance(f, mm.CMMotionRemover))


# ==============================================================================================
# 5. 起始状态：始终在原版 OpenMM 上做能量最小化和预平衡
#    Starting state: minimisation and pre-equilibration always run on stock OpenMM
# ==============================================================================================
@dataclass
class StartState:
    """ON 和 OFF 共用的起点：同一组坐标、速度、盒子，以及同一个不含恒压器的原版 System。
    The starting point shared by the ON and OFF arms: one set of positions, velocities and box,
    and one stock System without a barostat.

    由 prepare_start 创建，交给 make_sim。数组是不带单位的数，按 OpenMM 的单位制（nm、ps）。两条
    路径都从这一个对象出发，"两条路径模拟的是同一个物理体系"靠的就是它。
    Created by prepare_start and handed to make_sim. The arrays hold bare numbers in OpenMM's
    unit system (nm, ps). Both arms start from this one object; it is what "both arms simulate
    the same physical system" rests on.
    """

    positions: np.ndarray  # (n_atoms, 3) nm
    velocities: np.ndarray  # (n_atoms, 3) nm/ps
    box: np.ndarray  # (3, 3) nm；每行一个盒矢量 / one cell vector per row
    # 序列化成 XML 的原版 System，不含恒压器。make_sim 每次都从它反序列化出一份新的 System 再改，
    # 所以两条路径、每次重复拿到的都是同一份没被动过的底稿。
    # The stock System serialised as XML, without a barostat. make_sim deserialises a fresh System
    # from it on every call and modifies that copy, so both arms and every repeat start from the
    # same untouched original.
    system_xml: str
    n_atoms: int = 0
    # prepare_start 写下的记录：ensemble、equil_steps、prepare_seconds、box_nm（三个面间距）、
    # potential_energy_kj_mol（预平衡结束时的势能）。
    # The record prepare_start writes: ensemble, equil_steps, prepare_seconds, box_nm (the three
    # face-to-face widths) and potential_energy_kj_mol (at the end of the equilibration).
    info: dict[str, Any] = field(default_factory=dict)


def set_state(context: mm.Context, start: StartState) -> None:
    """把 StartState 的盒子、坐标、速度写进一个 Context。
    Write the box, positions and velocities of a StartState into a Context.

    顺序是先盒子、后坐标：坐标是按 Context 当前的盒子解释的。
    The box goes first, the positions second: positions are interpreted in the current box of
    the Context.
    """
    box = [mm.Vec3(*row) for row in start.box]
    context.setPeriodicBoxVectors(*box)
    context.setPositions(start.positions * unit.nanometer)
    context.setVelocities(start.velocities * (unit.nanometer / unit.picosecond))


def prepare_start(
    built_or_system: Built | mm.System,
    positions: unit.Quantity,
    plat: Plat,
    ensemble: str = "npt",
    equil_steps: int = 5000,
    seed: int = 2026,
    temperature_k: float = TEMPERATURE_K,
    pressure_bar: float = PRESSURE_BAR,
    minimize_iterations: int = 500,
    log: Logger | None = say,
    parameters: Mapping[str, float] | None = None,
) -> StartState:
    """给两条路径准备共同的起点：能量最小化，再用 2 fs 步长做一段预平衡，全部在原版 OpenMM 上。
    Prepare the common start of both arms: minimise, then equilibrate with a 2 fs step, all on
    stock OpenMM.

    为什么不用插件做这一步：刚建好的体系可能有原子重叠，力非常大；插件的力累加器是 int32 定点数，
    极大的力会让它饱和（上游测试 test_npt.py 称之为 "a documented limit"）。先在原版上把结构松弛
    好再交给插件，是稳妥的顺序。这样做还保证两条路径从完全相同的状态出发。
    Why not with the plugin: a freshly built system may contain overlapping atoms with huge
    forces; the plugin accumulates forces in int32 fixed point, which saturates for extreme
    forces ("a documented limit" in upstream's test_npt.py). Relaxing on stock OpenMM first and
    handing over afterwards is the safe order. It also guarantees that both arms start from
    exactly the same state.

    步骤：复制 System 并去掉所有恒压器 -> ensemble 是 "npt" 时加一个原版的 MonteCarloBarostat ->
    LangevinMiddleIntegrator（2 fs，摩擦 FRICTION_PER_PS，约束容差 CONSTRAINT_TOLERANCE）->
    LocalEnergyMinimizer（容差 10 kJ/mol/nm）-> 按 temperature_k 随机生成速度 -> equil_steps 步
    动力学 -> 取出状态，释放 Context。预平衡用 2 fs 而不是测量用的 4 fs：这是给刚最小化完的结构
    取的保守步长。
    Steps: copy the System and strip every barostat -> with ensemble "npt" add a stock
    MonteCarloBarostat -> LangevinMiddleIntegrator (2 fs, friction FRICTION_PER_PS, constraint
    tolerance CONSTRAINT_TOLERANCE) -> LocalEnergyMinimizer (tolerance 10 kJ/mol/nm) -> random
    velocities at temperature_k -> equil_steps steps of dynamics -> read the state and release
    the Context. The equilibration uses 2 fs rather than the 4 fs of the measurement: a
    conservative step for a structure that has just been minimised.

    参数 / Args:
        built_or_system: 一个 Built，或者直接给 System。它不会被修改（这里用的是它的副本）。
            A Built, or a System directly. It is not modified (a copy is used).
        positions: 初始坐标，(n_atoms, 3)，带长度单位。
            The initial positions, (n_atoms, 3), with a length unit.
        plat: pick_platform 的结果。 / The result of pick_platform.
        ensemble: "npt" 时带着恒压器预平衡，盒子的大小可以跟着变；其他任何值都不加恒压器，盒子不变。
            这里的默认是 "npt"，而 make_sim 的默认是 "nvt"。
            With "npt" the equilibration runs with a barostat and the box is free to change; any
            other value adds no barostat and keeps the box. The default here is "npt", while that
            of make_sim is "nvt".
        equil_steps: 预平衡的步数，每步 2 fs（默认 5000 步 = 10 ps）。
            Steps of equilibration at 2 fs each (5000 steps = 10 ps by default).
        seed: 随机数种子，恒压器、积分器和初始速度都用它。
            The random seed of barostat, integrator and initial velocities.
        temperature_k: 温度 (K)。 / Temperature (K).
        pressure_bar: 压强 (bar)；只在 ensemble 是 "npt" 时用到。
            Pressure (bar); used with ensemble "npt" only.
        minimize_iterations: 能量最小化的迭代次数上限；按 OpenMM 的约定，0 表示迭代到收敛为止。
            Upper bound of the minimiser's iterations; by OpenMM's convention 0 iterates until
            convergence.
        log: 结束时用它打印一行摘要；None 则不打印。
            Prints a one-line summary at the end; None prints nothing.
        parameters: 创建 Context 之后要设置的全局参数 {名字: 值}，例如 FEP 的 lambda。
            Global parameters {name: value} to set once the Context exists, e.g. the lambdas of
            an FEP state.

    返回 / Returns:
        StartState。坐标已经折回周期盒之内；system_xml 是不含恒压器的原版 System；info 的键是
        ensemble、equil_steps、prepare_seconds（最小化、预平衡和取状态一共用的秒数，不含创建
        Context）、box_nm、potential_energy_kj_mol。
        A StartState. The positions are wrapped into the periodic box; system_xml is the stock
        System without a barostat; the keys of info are ensemble, equil_steps, prepare_seconds
        (seconds for minimisation, equilibration and reading the state, Context creation not
        included), box_nm and potential_energy_kj_mol.

    抛出 / Raises:
        RuntimeError: 预平衡结束时势能不是有限值，也就是体系发散了。
            The potential energy at the end of the equilibration is not finite, i.e. the system
            blew up.

    副作用 / Side effects:
        在 plat 的设备上创建一个原版 OpenMM 的 Context 并运行它，返回前释放；通过 log 打印一行。
        Creates a stock OpenMM Context on the device of plat, runs it and releases it before
        returning; prints one line through log.
    """
    system = built_or_system.system if isinstance(built_or_system, Built) else built_or_system
    # 经过一次 XML 往返得到副本：调用者的 System 不会被 strip_barostats 改动。
    # A copy through an XML round trip: strip_barostats does not touch the caller's System.
    base = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    strip_barostats(base)
    base_xml = mm.XmlSerializer.serialize(base)  # 不含恒压器 / no barostat
    work = mm.XmlSerializer.deserialize(base_xml)
    if ensemble == "npt":
        baro = mm.MonteCarloBarostat(
            pressure_bar * unit.bar, temperature_k * unit.kelvin, BAROSTAT_FREQUENCY
        )
        baro.setRandomNumberSeed(seed)
        work.addForce(baro)
    integ = mm.LangevinMiddleIntegrator(
        temperature_k * unit.kelvin, FRICTION_PER_PS / unit.picosecond, 2.0 * unit.femtoseconds
    )
    integ.setRandomNumberSeed(seed)
    integ.setConstraintTolerance(CONSTRAINT_TOLERANCE)
    context = mm.Context(work, integ, plat.platform, plat.properties)
    context.setPositions(positions)
    for name, value in (parameters or {}).items():
        context.setParameter(name, value)
    t0 = time.perf_counter()
    mm.LocalEnergyMinimizer.minimize(context, 10.0, minimize_iterations)
    context.setVelocitiesToTemperature(temperature_k * unit.kelvin, seed)
    integ.step(equil_steps)
    state = context.getState(
        getPositions=True, getVelocities=True, getEnergy=True, enforcePeriodicBox=True
    )
    box = np.array(
        [[c.value_in_unit(unit.nanometer) for c in v] for v in state.getPeriodicBoxVectors()]
    )
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not math.isfinite(energy):
        raise RuntimeError(
            "the equilibration on stock OpenMM diverged (potential energy %r)" % energy
        )
    start = StartState(
        positions=np.array(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),
        velocities=np.array(
            state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        ),
        box=box,
        system_xml=base_xml,
        n_atoms=base.getNumParticles(),
        info={
            "ensemble": ensemble,
            "equil_steps": equil_steps,
            "prepare_seconds": round(time.perf_counter() - t0, 2),
            "box_nm": [round(float(x), 4) for x in perpendicular_widths_nm(box)],
            "potential_energy_kj_mol": energy,
        },
    )
    # 现在就释放这个 Context 占的显存，后面要建的 Context 才不会和它挤在一起。
    # Release the GPU memory of this Context now, so that the Contexts built later do not share
    # the device with it.
    del context, integ
    if log:
        log(
            "准备完成：%d 原子，盒子 %s nm，用时 %.1f s（原版 OpenMM）"
            % (start.n_atoms, start.info["box_nm"], start.info["prepare_seconds"]),
            "prepared: %d atoms, box %s nm, %.1f s (stock OpenMM)"
            % (start.n_atoms, start.info["box_nm"], start.info["prepare_seconds"]),
        )
    return start


# ==============================================================================================
# 6. 创建 ON / OFF 两种模拟 / building the ON and OFF simulations
# ==============================================================================================
@dataclass
class Sim:
    """一条可以跑的路径：Context、积分器、System，外加记录"它实际用了什么"的 notes。
    One runnable arm: Context, integrator and System, plus the notes that record what it really
    uses.

    由 make_sim 创建。用完要调用 close()：Context 占着显存，而一次测量不应当带着上一次留下的
    Context 进行。
    Created by make_sim. Call close() when done: the Context holds GPU memory, and a measurement
    is meant to run without a Context left over from an earlier one.

    notes 的键 / keys of notes:
        engine, ensemble, timestep_fs    传给 make_sim 的值 / the values passed to make_sim
        com_removal_every_steps          去质心运动的间隔（步），0 = 不去 / steps between
                                         centre-of-mass removals, 0 = never
        force                            "openmm.NonbondedForce (PME)"，或 "nv.NonbondedForce
                                         (C2 Prolate splitting)" / "(PME splitting)"；后者照
                                         make_sim 的 method 参数写 / the latter is written from
                                         the method argument of make_sim
        has_cutoff_expression            只有 ON：这个力带不带自定义的截断表达式（FEP 的融合力
                                         带）/ ON only: whether the force carries a custom cutoff
                                         expression (the fused FEP force does)
        integrator                       实际用的积分器；ON 回退之后是
                                         "openmm.LangevinMiddleIntegrator (with the nv force)" /
                                         the integrator really used; that string after an ON
                                         fallback
        integrator_fallback_reason       只在 ON 回退到原版积分器时出现 / present only when ON
                                         fell back to the stock integrator
        barostat                         恒压器的名字；OFF 的 NVT 是 None，ON 的 NVT 没有这个键 /
                                         name of the barostat; None for OFF under NVT, absent for
                                         ON under NVT
        precision, deterministic_forces  从 Context 读回的平台属性 / platform properties read back
                                         from the Context (_platform_settings)
        simulated                        只在模拟器下出现，值为 True / present with the simulator
                                         only, True
        context_seconds                  make_sim 自己用的秒数：建好这条路径的 System 和 Context。
                                         不含插件的力推迟到第一次使用才做的设备端准备（见 make_sim
                                         里的注释和 time_md 的 first_use_seconds）/ seconds make_sim
                                         itself took: building the System and the Context of the
                                         arm. The device set-up the plugin force defers to the
                                         first use is NOT in it (see the comment in make_sim and
                                         first_use_seconds of time_md)
        setup_seconds                    和 context_seconds 是同一个值，留给读旧键的程序 / the same
                                         value as context_seconds, kept for readers of the old key
        dof, mass_amu                    observables() 第一次调用时加上 / added by the first call
                                         of observables()
    """

    context: mm.Context
    integrator: mm.Integrator  # openmm.LangevinMiddleIntegrator 或 nv 的 / or the nv one
    system: mm.System
    engine: str  # "on" | "off"
    notes: dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        """释放 Context（连同它占的显存）和积分器；之后这个 Sim 不能再用。
        Release the Context (with its GPU memory) and the integrator; the Sim is unusable
        afterwards.

        system 和 notes 还留着：结果要用 notes，而它们不占显存。
        system and notes stay: the results need the notes, and neither holds GPU memory.
        """
        del self.context, self.integrator


def _context(
    system: mm.System,
    integrator: mm.Integrator,
    plat: Plat,
    nv: NvModule | None = None,
    extra_props: Mapping[str, str] | None = None,
) -> mm.Context:
    """在 plat 上创建 Context；传给平台的属性是 plat.properties 再加上 extra_props。
    Create a Context on plat; the platform properties are plat.properties plus extra_props.

    nv 是模拟器时，先调用它的 check_context()：真实插件在创建 Context 时做的检查（精度、盒宽、
    恒压器、约束）由它重现，模拟运行才会在和真实运行相同的地方被拒绝。平台名固定报 "CUDA"，因为
    模拟器扮演的是 CUDA 上的插件，不管它实际跑在哪个平台上；plat.precision 不是 single / mixed /
    double（即 CPU 平台的 "cpu-default"）时按 "mixed" 报。
    When nv is the simulator its check_context() runs first: it reproduces the checks the real
    plugin makes at Context creation (precision, box width, barostats, constraints), so that a
    simulated run is refused where a real run would be. The platform is always reported as
    "CUDA" because the simulator plays the plugin on CUDA whatever platform it really runs on; a
    plat.precision other than single / mixed / double (the "cpu-default" of the CPU platform) is
    reported as "mixed".
    """
    props = dict(plat.properties)
    props.update(extra_props or {})
    if nv is not None and is_simulator(nv):
        nv.check_context(
            system,
            integrator,
            platform_name="CUDA",
            precision=plat.precision
            if plat.precision in ("single", "mixed", "double")
            else "mixed",
        )
    return mm.Context(system, integrator, plat.platform, props)


def _platform_settings(context: mm.Context, plat: Plat) -> dict[str, Any]:
    """从建好的 Context 读回影响对比的平台属性：精度，以及（平台有这个属性时）DeterministicForces。
    Read back from the finished Context the platform properties that matter for the comparison:
    the precision and, where the platform has the property, DeterministicForces.

    读回而不是照抄传进去的值：记下来的是 Context 实际在用的设置。DeterministicForces 是 OpenMM
    CUDA 平台的属性，管的是原版 PME 的电荷铺展；用 swap_nonbonded 换过力的 ON System 里已经没有
    原版的 NonbondedForce，所以它在 ON 里是 false 也不起作用（依据上游 test_bench_plugin.py 第
    1185-1192 行的注释）。
    Read back rather than copied from what was passed in: the notes record what the Context
    really uses. DeterministicForces is a property of OpenMM's CUDA platform that governs the
    charge spreading of stock PME; an ON System whose force was swapped by swap_nonbonded has no
    stock NonbondedForce left, so its being false there has no effect (according to the comment
    in lines 1185-1192 of upstream's test_bench_plugin.py).

    返回 / Returns:
        {"precision": str}，平台有 DeterministicForces 属性时再加 {"deterministic_forces": bool}。
        平台没有 Precision 属性（CPU）时，precision 取 plat.precision。
        {"precision": str}, plus {"deterministic_forces": bool} when the platform has the
        DeterministicForces property. Without a Precision property (CPU) the precision is
        plat.precision.
    """
    platform = context.getPlatform()
    names = set(platform.getPropertyNames())
    settings: dict[str, Any] = {
        "precision": (
            platform.getPropertyValue(context, "Precision")
            if "Precision" in names
            else plat.precision
        )
    }
    if "DeterministicForces" in names:
        value = platform.getPropertyValue(context, "DeterministicForces")
        settings["deterministic_forces"] = value.strip().lower() == "true"
    return settings


def make_sim(
    start: StartState,
    engine: str,
    plat: Plat,
    nv: NvModule | None = None,
    ensemble: str = "nvt",
    temperature_k: float = TEMPERATURE_K,
    pressure_bar: float = PRESSURE_BAR,
    timestep_fs: float = TIMESTEP_FS,
    seed: int = 2026,
    method: str = "prolate",
    convert: Callable[[mm.System, NvModule], mm.Force] | None = None,
    stock_deterministic: bool = False,
    constraint_tolerance: float = CONSTRAINT_TOLERANCE,
    parameters: Mapping[str, float] | None = None,
    plugin_integrator: bool = True,
    com_frequency: int = COM_FREQUENCY,
    log: Logger | None = say,
) -> Sim:
    """从共同的 StartState 建一条可以跑的路径：engine "off" 是原版 OpenMM，"on" 是 cuPotential。
    Build one runnable arm from the common StartState: engine="off" is stock OpenMM, engine="on"
    is cuPotential.

    两条路径的全部差别都在这个函数里 / every difference between the two arms is made here:
        OFF  非键力不动；System 自带的 CMMotionRemover 换成间隔为 com_frequency 的一个；NPT 时加
             openmm.MonteCarloBarostat；积分器是 openmm.LangevinMiddleIntegrator。
             The nonbonded force stays; the System's CMMotionRemover is replaced by one with the
             interval com_frequency; NPT adds openmm.MonteCarloBarostat; the integrator is
             openmm.LangevinMiddleIntegrator.
        ON   先过 on_blockers()，然后 (1) 用 swap_nonbonded()（或 convert）换力；(2) NPT 时加
             nv.MonteCarloBarostat；(3) 去掉 CMMotionRemover，用 nv.LangevinMiddleIntegrator，
             它自己每 com_frequency 步去一次质心运动。
             After on_blockers(): (1) the force is swapped by swap_nonbonded() (or convert);
             (2) NPT adds nv.MonteCarloBarostat; (3) the CMMotionRemover is removed and
             nv.LangevinMiddleIntegrator is used, which removes centre-of-mass motion itself
             every com_frequency steps.
    温度、摩擦（FRICTION_PER_PS）、时间步长、约束容差和随机数种子在两条路径上相同。nv 积分器有它自己
    的随机数实现（上游说明），所以同一个种子并不给出和原版逐步相同的轨迹；两者采样的是同一个系综。
    Temperature, friction (FRICTION_PER_PS), time step, constraint tolerance and random seed are
    the same in both arms. The nv integrator has random numbers of its own (upstream's note), so
    the same seed does not give a trajectory that matches stock step by step; both sample the
    same ensemble.

    ON 的积分器有两道回退，结果都是"保留 nv 的力，改用原版积分器"，原因都记在
    notes["integrator_fallback_reason"] 里：ccma_constraints() 事先发现有解不了的约束；或者真实
    插件在创建 Context 时仍然以约束为由拒绝（消息里有 "CCMA" 或 "constraint"）。回退之后的 ON 不是
    完整的 cuPotential 路径，它的速度不能和用 nv 积分器的结果混在一起比较。
    The ON integrator has two fallbacks; either ends with the nv force under the stock
    integrator and the reason in notes["integrator_fallback_reason"]: ccma_constraints() finds
    constraints that cannot be solved beforehand; or the real plugin still refuses at Context
    creation over constraints (its message contains "CCMA" or "constraint"). An ON arm after a
    fallback is not the complete cuPotential path, and its speed must not be compared as if it
    were.

    参数 / Args:
        start: prepare_start 的结果；不会被修改。
            The result of prepare_start; it is not modified.
        engine: "off" 或 "on"。 / "off" or "on".
        plat: pick_platform 的结果。 / The result of pick_platform.
        nv: 插件模块；engine="on" 时必须给。 / The plugin module; required for engine="on".
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        temperature_k: 恒温器和恒压器的温度 (K)。 / Temperature of thermostat and barostat (K).
        pressure_bar: 恒压器的压强 (bar)；只在 NPT 时用到。
            Pressure of the barostat (bar); used under NPT only.
        timestep_fs: 时间步长 (fs)。 / Time step (fs).
        seed: 积分器和恒压器的随机数种子。 / Random seed of the integrator and the barostat.
        method: 静电的分裂方式，"prolate" 或 "pme"（见 swap_nonbonded）。给了 convert 时它只用来写
            notes["force"]，所以 convert 自己必须用同一种分裂。
            The splitting of the electrostatics, "prolate" or "pme" (see swap_nonbonded). With
            convert it only labels notes["force"], so convert itself has to use the same
            splitting.
        convert: 可选的换力函数 convert(system, nv) -> force，代替 swap_nonbonded；它要自己把新的
            力加进 system、把被取代的力删掉。demo3 用它把 FEP 杂化体系的非键力融合成一个带表达式的
            nv 力。
            An optional conversion convert(system, nv) -> force that replaces swap_nonbonded; it
            has to add the new force to the system and remove the forces it replaces. demo3 uses
            it to fuse the nonbonded forces of the FEP hybrid System into one nv force with an
            expression.
        stock_deterministic: 给 OFF 打开 CUDA 平台的 DeterministicForces，这是官方 benchmark 的
            做法。默认不开：这是 OFF 和 ON 之间剩下的唯一一处设置差别。对 ON 不起作用。
            Switch on the CUDA platform's DeterministicForces for OFF, as the official benchmark
            does. Off by default: the one remaining difference in settings between OFF and ON.
            It has no effect on ON.
        constraint_tolerance: 两条路径的约束容差（相对于约束长度）。
            Constraint tolerance of both arms (relative to the constrained distance).
        parameters: 创建 Context 之后要设置的全局参数 {名字: 值}，例如 FEP 的 lambda。
            Global parameters {name: value} to set once the Context exists, e.g. FEP lambdas.
        plugin_integrator: False 时 ON 直接用"原版积分器 + nv 的力"，不去试 nv 积分器。
            False makes ON use the stock integrator with the nv force without trying the nv
            integrator.
        com_frequency: 两条路径去质心运动的间隔（步）；0 = 不去。ON 把它交给 nv 积分器
            （comFrequency）；OFF，以及回退到原版积分器的 ON，把 System 自带的 CMMotionRemover
            （createSystem 默认每步一次）换成这个间隔的一个。不对齐的话，OFF 每一步都要多做一份 ON
            不做的工作。
            Steps between centre-of-mass removals in both arms; 0 = never. ON hands it to the nv
            integrator (comFrequency); OFF, and an ON arm that fell back to the stock integrator,
            replace the System's own CMMotionRemover (every step by createSystem's default) by
            one with this interval. Without the alignment OFF would do work on every step that
            ON does not do.
        log: 回退时用它打印一行说明；None 则不打印。
            Prints one line when a fallback happens; None prints nothing.

    返回 / Returns:
        Sim。它的 Context 已经写入 start 的盒子、坐标、速度和 parameters，可以直接走步；notes 的键
        见 Sim 的说明。
        A Sim. Its Context holds the box, positions and velocities of start and the parameters
        and can be stepped at once; the keys of notes are listed in the docstring of Sim.

    抛出 / Raises:
        ValueError: ensemble 或 engine 不是允许的值，或者 engine="on" 而 nv 是 None。
            ensemble or engine has a value that is not allowed, or engine="on" with nv None.
        CupoRefusal: on_blockers() 给出了原因，也就是体系超出了插件接受的范围。
            on_blockers() returned reasons, i.e. the System is outside what the plugin accepts.
        Exception: 创建 Context 时出的、和约束无关的错误原样抛出（真实插件抛的是普通的 Exception）。
            An error at Context creation that is not about constraints is re-raised as it is (the
            real plugin raises plain Exception).

    副作用 / Side effects:
        在 plat 的设备上创建一个 Context，它占着显存直到 Sim.close()；回退时通过 log 打印一行。
        Creates a Context on the device of plat, which holds GPU memory until Sim.close();
        prints one line through log on a fallback.
    """
    if ensemble not in ("nvt", "npt"):
        raise ValueError("ensemble must be 'nvt' or 'npt', got %r" % (ensemble,))
    # context_seconds 量的是本函数自己用了多久：反序列化 System、换力、创建 Context、写入状态。它不在
    # 任何计时区间之内，单独记进 notes["context_seconds"]（notes["setup_seconds"] 是同一个值，留给
    # 读旧键的程序）。
    # 它不是一条路径的全部启动开销，也不该被叫作"准备时间"：插件的力把设备端的准备推迟到第一次使用
    # 才做（上游 plugins/openmm/tests/test_compact_policy.py 的注释："Device setup (and backend
    # selection) is deferred to first use"），带截断表达式的力还用到 libcupo 的表达式编译器（上游
    # plugins/openmm/python/nv_openmm_plugin/_cufft_jit.py："NVRTC is also needed by libcupo's
    # expression compiler"）。所以第一次使用由 time_md 单独计时（first_use_seconds），demo3 则记在
    # windows[i].first_use_s 里；每次运行都把它记进结果，它在你的 GPU 上是多少，由你自己的结果
    # 来回答。
    # context_seconds measures this function alone: deserialising the System, swapping the force,
    # creating the Context, writing the state. It lies outside every timed section and is recorded
    # separately as notes["context_seconds"] (notes["setup_seconds"] holds the same value for
    # readers of the old key).
    # It is not the whole start-up cost of an arm and must not be called "the set-up time": the
    # plugin force defers its device set-up to the first use (the comment in upstream's
    # plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend selection) is
    # deferred to first use"), and a force with a cutoff expression also involves libcupo's
    # expression compiler (upstream's plugins/openmm/python/nv_openmm_plugin/_cufft_jit.py:
    # "NVRTC is also needed by libcupo's expression compiler"). The first use is therefore timed
    # separately by time_md (first_use_seconds), and demo3 records it as windows[i].first_use_s;
    # every run records it in its results, and what it is on your GPU is for your own results to
    # say.
    setup_start = time.perf_counter()
    com_every = max(0, int(com_frequency or 0))
    system = mm.XmlSerializer.deserialize(start.system_xml)
    # 把 System 的默认盒子设成起点的盒子（NPT 预平衡会改变它）：on_blockers 检查的是这个盒子，插件在
    # 创建 Context 时也按它来分配元胞网格。
    # Make the starting box the default box of the System (an NPT equilibration changes it):
    # on_blockers checks this box, and the plugin sizes its cell grid from it at Context creation.
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in start.box])
    strip_barostats(system)
    temperature = temperature_k * unit.kelvin
    friction = FRICTION_PER_PS / unit.picosecond
    dt = timestep_fs * unit.femtoseconds
    notes = {
        "engine": engine,
        "ensemble": ensemble,
        "timestep_fs": timestep_fs,
        "com_removal_every_steps": com_every,
    }

    if engine == "off":
        # ------------------------- OFF：原版 OpenMM / stock OpenMM -------------------------
        # 去质心运动的间隔和 ON 对齐：createSystem 给的 CMMotionRemover 每步执行一次，而 nv 积分器每
        # com_every 步才做一次；不对齐的话 OFF 每步多做一份 ON 不做的工作。
        # Align centre-of-mass removal with ON: the CMMotionRemover from createSystem acts every
        # step, the nv integrator every com_every steps; left as it is, OFF would do work on every
        # step that ON does not do.
        strip_cm_remover(system)
        if com_every:
            system.addForce(mm.CMMotionRemover(com_every))
        if ensemble == "npt":
            baro = mm.MonteCarloBarostat(pressure_bar * unit.bar, temperature, BAROSTAT_FREQUENCY)
            baro.setRandomNumberSeed(seed)
            system.addForce(baro)
        integ = mm.LangevinMiddleIntegrator(temperature, friction, dt)
        integ.setRandomNumberSeed(seed)
        integ.setConstraintTolerance(constraint_tolerance)
        extra = {}
        if stock_deterministic and "DeterministicForces" in plat.platform.getPropertyNames():
            # 官方 benchmark 给原版打开了这个选项 / the official benchmark sets it for stock
            extra["DeterministicForces"] = "true"
        context = _context(system, integ, plat, None, extra)
        notes.update(
            force="openmm.NonbondedForce (PME)",
            integrator="openmm.LangevinMiddleIntegrator",
            barostat="openmm.MonteCarloBarostat" if ensemble == "npt" else None,
            deterministic_forces=bool(extra),
        )
    elif engine == "on":
        # ------------------------- ON：cuPotential -------------------------
        if nv is None:
            raise ValueError("engine='on' needs the plugin module nv")
        blockers = on_blockers(system, ensemble, nv)
        if blockers:
            raise CupoRefusal("; ".join(blockers))
        # 第 1 步：换力。convert 是调用者自己的换法（demo3 的 FEP 融合力），没给就用标准的
        # swap_nonbonded。
        # Step 1: the force. convert is the caller's own conversion (the fused FEP force of
        # demo3); without it the standard swap_nonbonded is used.
        force = convert(system, nv) if convert else swap_nonbonded(system, nv, method)
        notes.update(
            force="nv.NonbondedForce (%s)"
            % ("PME splitting" if method == "pme" else "C2 Prolate splitting"),
            has_cutoff_expression=bool(getattr(force, "hasCutoffExpression", lambda: False)()),
        )
        # 第 2 步：NPT 用插件的恒压器。nv 的力到创建 Context 时会看到它，并把盒子余量取成 1.15
        # （见 swap_nonbonded）。
        # Step 2: NPT uses the plugin's barostat. The nv force sees it at Context creation and
        # takes a box headroom of 1.15 (see swap_nonbonded).
        if ensemble == "npt":
            system.addForce(
                nv.MonteCarloBarostat(
                    pressure_bar * unit.bar, temperature, frequency=BAROSTAT_FREQUENCY, seed=seed
                )
            )
            notes["barostat"] = "nv.MonteCarloBarostat"
        context = integ = None
        if plugin_integrator:
            n_bad = ccma_constraints(system)
            if n_bad:
                # 第一道回退：nv 积分器解不了这个体系的约束，保留 nv 的力，改用原版积分器。这是
                # 事先判断出来的，不必等真实插件在创建 Context 时抛出异常。
                # First fallback: the nv integrator cannot solve these constraints; the nv force
                # stays and the stock integrator takes over. This is decided beforehand, without
                # waiting for the real plugin to raise at Context creation.
                notes["integrator_fallback_reason"] = (
                    "%d constraint(s) need CCMA (pre-check with the rule of "
                    "cuPotential v0.3.5 ConstraintClusters.hpp)" % n_bad
                )
                if log:
                    log(
                        "nv 积分器解不了其中 %d 条约束；改用原版积分器 + nv 力。" % n_bad,
                        "the nv integrator cannot solve %d of the constraints; using the stock integrator with the nv force."
                        % n_bad,
                    )
                plugin_integrator = False
        # 第 3 步：积分器。nv 积分器自己去质心运动，所以先把 CMMotionRemover 删掉，否则两个都会执行。
        # Step 3: the integrator. The nv integrator removes centre-of-mass motion itself, so the
        # CMMotionRemover is removed first; otherwise both would run.
        if plugin_integrator:
            strip_cm_remover(system)
            if is_simulator(nv) and com_every:
                # 模拟器的替身是原版积分器，自己不去质心，所以给它补一个同样间隔的
                # CMMotionRemover。
                # The simulator's stand-in is a stock integrator that removes nothing itself, so
                # it gets a CMMotionRemover of the same interval.
                system.addForce(mm.CMMotionRemover(com_every))
            try:
                integ = nv.LangevinMiddleIntegrator(
                    temperature, friction, dt, comFrequency=com_every, seed=seed
                )
                integ.setConstraintTolerance(constraint_tolerance)
                context = _context(system, integ, plat, nv)
                notes["integrator"] = "nv.LangevinMiddleIntegrator"
            except Exception as err:  # noqa: BLE001  真实插件抛普通 Exception / the real plugin raises plain Exception
                if "CCMA" not in str(err) and "constraint" not in str(err).lower():
                    raise
                # 第二道回退：上面的预检查放过了，真实插件却在创建 Context 时以约束为由拒绝。同样
                # 保留 nv 的力，改用原版积分器；和约束无关的错误已经在上一行原样抛出。
                # Second fallback: the pre-check above let the System pass, yet the real plugin
                # refuses it at Context creation over constraints. Again the nv force stays and the
                # stock integrator takes over; an error that is not about constraints was re-raised
                # by the line above.
                notes["integrator_fallback_reason"] = str(err).splitlines()[0][:300]
                if log:
                    log(
                        "nv 积分器拒绝了这个体系（%s）；改用原版积分器 + nv 力。"
                        % notes["integrator_fallback_reason"],
                        "the nv integrator refused this System; using the stock integrator with the nv force.",
                    )
                context = integ = None
        # 回退之后（或者 plugin_integrator=False）：原版积分器 + nv 的力。去质心运动改由同样间隔的
        # CMMotionRemover 来做。
        # After a fallback (or with plugin_integrator=False): the stock integrator with the nv
        # force. Centre-of-mass removal is done by a CMMotionRemover of the same interval instead.
        if context is None:
            strip_cm_remover(system)
            if com_every:
                system.addForce(mm.CMMotionRemover(com_every))
            integ = mm.LangevinMiddleIntegrator(temperature, friction, dt)
            integ.setRandomNumberSeed(seed)
            integ.setConstraintTolerance(constraint_tolerance)
            context = _context(system, integ, plat, nv)
            notes["integrator"] = "openmm.LangevinMiddleIntegrator (with the nv force)"
    else:
        raise ValueError("engine must be 'on' or 'off', got %r" % engine)

    # 用 Context 实际的平台属性覆盖上面按"请求"写下的 deterministic_forces，并补上 precision。
    # Overwrite the deterministic_forces noted above from the request with what the Context really
    # uses, and add the precision.
    notes.update(_platform_settings(context, plat))
    set_state(context, start)
    for name, value in (parameters or {}).items():
        context.setParameter(name, value)
    if engine == "on" and is_simulator(nv):
        # 模拟器：notes 里写的是 nv.*，实际在跑的是原版 OpenMM。有了这个标记，读结果文件的人不会把
        # 它当成 cuPotential 的测量。
        # The simulator: the notes say nv.*, but stock OpenMM is what runs. The flag keeps a reader
        # of the result file from taking it for a cuPotential measurement.
        notes["simulated"] = True
    notes["context_seconds"] = round(time.perf_counter() - setup_start, 3)
    notes["setup_seconds"] = notes["context_seconds"]  # 旧键，同一个值 / the old key, same value
    return Sim(context, integ, system, engine, notes)


# ==============================================================================================
# 7. 计时与观测量 / timing and observables
# ==============================================================================================
def ns_per_day(ms_per_step: float, timestep_fs: float) -> float:
    """把每步耗时 (ms) 换算成 ns/day：一天 86400 s，每步推进 timestep_fs x 1e-6 ns。
    Convert the time per step (ms) into ns/day: 86400 s per day, timestep_fs x 1e-6 ns per step.

    例：4 fs 步长下每步 1 ms 就是 345.6 ns/day。
    Example: 1 ms per step at a 4 fs time step is 345.6 ns/day.
    """
    return 86400.0 * timestep_fs * 1e-6 / (ms_per_step * 1e-3)


@dataclass
class CapturedStderr:
    """capture_plugin_stderr() 交给 with 块的对象；text 要等 with 块结束之后才有内容。
    The object capture_plugin_stderr() hands to the with block; text is filled in once the block
    has ended.
    """

    # with 块期间写到文件描述符 2 的全部文字（按 UTF-8 解码，解不出来的字节换成替代符）。截获没有
    # 建立起来时始终是 ""。
    # Everything written to file descriptor 2 during the with block (decoded as UTF-8, bytes that
    # do not decode are replaced). Always "" when the capture could not be set up.
    text: str = ""
    # 截获是否真的建立了。False 时输出照常直接到 stderr，text 保持 ""。
    # Whether the capture was really set up. With False the output went straight to stderr as
    # usual and text stays "".
    active: bool = False


def _end_stderr_capture(saved_fd: int, capture_fd: int, path: str) -> str:
    """结束一次截获：把描述符 2 指回真正的 stderr，把截到的字节写回去，返回它们的文字。从不抛出异常。
    End a capture: point descriptor 2 back at the real stderr, write the captured bytes back to
    it and return them as text. Never raises.

    只有截到的字节全部写回之后才删除临时文件；中途任何一步失败，文件就留在原地，输出不会丢。
    The temporary file is removed only after every captured byte has been written back; if any
    step fails on the way the file is left where it is, so that no output is lost.

    参数 / Args:
        saved_fd: capture_plugin_stderr 留着的、真正的 stderr 的副本。
            The duplicate of the real stderr that capture_plugin_stderr kept.
        capture_fd: 临时文件的描述符（此刻描述符 2 指向的也是它）。
            The descriptor of the temporary file (descriptor 2 points at it right now).
        path: 临时文件的路径。 / The path of the temporary file.
    """
    data = b""
    delivered = False
    # Python 一侧在 with 块里写进 sys.stderr 缓冲区的字，要趁描述符 2 还指着临时文件时落进去，否则
    # 它们会跑到截获内容的前面。
    # Text that Python buffered in sys.stderr during the with block has to land in the temporary
    # file while descriptor 2 still points at it; otherwise it would overtake the captured text.
    with contextlib.suppress(Exception):
        sys.stderr.flush()
    try:
        os.dup2(saved_fd, 2)
        os.lseek(capture_fd, 0, os.SEEK_SET)
        chunks = []
        while True:
            chunk = os.read(capture_fd, 1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
        view = memoryview(data)
        while len(view):
            view = view[os.write(saved_fd, view) :]
        delivered = True
    except OSError:
        pass
    for fd in (capture_fd, saved_fd):
        with contextlib.suppress(OSError):
            os.close(fd)
    if delivered:
        with contextlib.suppress(OSError):
            os.unlink(path)
    return data.decode("utf-8", errors="replace")


@contextlib.contextmanager
def capture_plugin_stderr() -> Iterator[CapturedStderr]:
    """上下文管理器：截下 with 块期间写到文件描述符 2 的文字，结束时原样写回 stderr，并交给调用者。
    A context manager that captures what is written to file descriptor 2 during the with block,
    writes it back to stderr unchanged at the end, and hands it to the caller.

    用法 / usage:
        with capture_plugin_stderr() as captured:
            sim.integrator.step(1)
        choice = parse_convolution_selection(captured.text)

    为什么截的是文件描述符：插件是 C++ 写的，用 fprintf(stderr, ...) 直接写描述符 2，不经过 Python
    的 sys.stderr，换掉 sys.stderr 截不到它。第一次使用时，插件在那里报告它给倒空间选了哪个后端
    （见 parse_convolution_selection），而这条信息没有别的途径可以拿到。
    Why the file descriptor: the plugin is C++ and writes to descriptor 2 with
    fprintf(stderr, ...), bypassing Python's sys.stderr, so replacing sys.stderr would not catch
    it. At first use the plugin reports there which back end it chose for the reciprocal-space
    part (see parse_convolution_selection), and that information is available nowhere else.

    做法：把描述符 2 复制一份留着，再让 2 指向一个临时文件；with 块结束时把 2 指回原处，把临时文件
    的内容写回真正的 stderr，然后删掉临时文件。两条保证：
      * 从不抛出异常。截获建立不起来时（描述符 2 已经关闭、建不了临时文件）什么也不改，with 块
        照常执行，text 是 ""。with 块自己抛出的异常照常传出，传出之前描述符已经恢复。
      * 不丢输出。正常结束时，截到的每一个字节都回到 stderr，只是晚到 with 块结束的时候。进程要是
        在 with 块里被杀掉或者 abort（来不及恢复），文字还在临时文件里：系统临时目录下的
        cupo_plugin_stderr_<进程号>_*.txt。临时文件带名字而不是匿名的，为的就是这种情况。
    How: descriptor 2 is duplicated and the duplicate kept, then 2 is pointed at a temporary
    file; when the with block ends, 2 is pointed back, the content of the temporary file is
    written to the real stderr, and the file is removed. Two guarantees:
      * It never raises. When the capture cannot be set up (descriptor 2 is closed, no temporary
        file can be created) nothing is changed, the with block runs as usual and text is "".
        An exception raised by the with block itself propagates as usual, after the descriptor
        has been restored.
      * No output is lost. On a normal end every captured byte reaches stderr, only later: when
        the with block ends. If the process is killed or aborts inside the with block (with no
        chance to restore), the text is still in the temporary file,
        cupo_plugin_stderr_<pid>_*.txt in the system's temporary directory. That case is the
        reason why the temporary file has a name instead of being anonymous.

    代价：with 块期间，stderr 上的输出不是实时的。所以它只应该包住很短的一段（time_md 只包第一步），
    计时块绝不放在里面。
    The price: during the with block, output on stderr is not live. It should therefore wrap a
    short section only (time_md wraps the first step and nothing else), and timed blocks never
    go inside.

    产出 / Yields:
        CapturedStderr；它的 text 在 with 块结束之后读。
        A CapturedStderr; read its text after the with block has ended.

    副作用 / Side effects:
        with 块期间描述符 2（整个进程的 stderr，别的线程和这期间启动的子进程也在内）指向临时文件；
        在系统临时目录里创建并删除一个文件。
        During the with block descriptor 2 (the stderr of the whole process, other threads and
        child processes started meanwhile included) points at the temporary file; one file is
        created in the system's temporary directory and removed again.
    """
    captured = CapturedStderr()
    saved_fd = capture_fd = -1
    path = ""
    try:
        with contextlib.suppress(Exception):
            sys.stderr.flush()
        saved_fd = os.dup(2)
        capture_fd, path = tempfile.mkstemp(
            prefix="cupo_plugin_stderr_%d_" % os.getpid(), suffix=".txt"
        )
        os.dup2(capture_fd, 2)
        captured.active = True
    except Exception:  # noqa: BLE001  (no capture possible: undo what was done and go on without)
        for fd in (capture_fd, saved_fd):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        if path:
            with contextlib.suppress(OSError):
                os.unlink(path)
    try:
        yield captured
    finally:
        if captured.active:
            captured.text = _end_stderr_capture(saved_fd, capture_fd, path)


def _key_values(line: str) -> dict[str, str]:
    """一行里所有 "键=值" 形式的词，读成 {键: 值}。
    Every word of the form key=value in a line, as {key: value}."""
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def _number_list(text: str | None, kind: Callable[[str], Any]) -> list[Any] | None:
    """把 "48,40,36" 这样的文字读成数的列表；text 是 None 或者有一项读不出来时返回 None。
    Read text such as "48,40,36" as a list of numbers; None when text is None or one item cannot
    be read."""
    if text is None:
        return None
    try:
        return [kind(item) for item in text.split(",")]
    except ValueError:
        return None


def parse_convolution_selection(text: str) -> dict[str, Any] | None:
    """从插件打印到 stderr 的文字里读出它给倒空间卷积选了哪个后端；没有这样的行时返回 None。
    Read from the text the plugin printed to stderr which back end it chose for the
    reciprocal-space convolution; None when there is no such line.

    插件在第一次使用时给两种倒空间后端（compact 和 cuFFT）现场计时，然后给它的三条路径各选一个，
    并打印两行，格式如下。第二行在原文里是一整行；例子两行里的值（网格、support、compact、mode、
    后端选择和三组计时数字）都是为了说明格式编的，不是测量值；一次运行里插件实际打印的内容记在那次
    结果的 plugin_convolution 里：
        [nv-plugin cupo] convolution mesh=48,40,36 support=5,5,5 compact=1 mode=auto
        [nv-plugin cupo] convolution selection potential=cuFFT energy=compact both=compact
            compact_us=3.000,1.000,2.000 cufft_us=2.000,2.000,3.000 setup_ms=7.000
    打印它们的代码在上游 plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu
    的第 874 行和第 898-906 行。
    At first use the plugin times two reciprocal-space back ends (compact and cuFFT) on the spot,
    picks one for each of its three paths and prints two lines. The example above shows their
    format (the second line is a single line in the original); the values in both lines (mesh,
    support, compact, mode, the choices and the three groups of timing numbers) are invented for
    the illustration and are not measurements; what the plugin really prints in a run is
    recorded as plugin_convolution in that run's result file. The code that prints them is at
    lines 874 and 898-906 of upstream's
    plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu.

    为什么要记下来（2026-11-26 的基准审计）：这个选择出自插件自己的现场计时，事先并不固定（上游
    plugins/openmm/tests/test_compact_policy.py 的注释："Separate contexts can time different
    winners"），同一条路径的两次重复不一定选得一样。结果文件里不记，就说不清一次 ON 测量跑的是哪个
    后端。这个选择对一整步的速度有多大影响，没有测过。本项目不用 CUPO_COMPACT_AUTOTUNE=0 把选择
    固定下来：那样测的就不是插件的默认配置了。
    Why it is recorded (the benchmark audit of 2026-11-26): the choice comes from the plugin's
    own timing on the spot and is not fixed in advance (the comment in upstream's
    plugins/openmm/tests/test_compact_policy.py: "Separate contexts can time different
    winners"): two repeats of the same arm need not choose alike. Without the record a result
    file cannot say which back end an ON measurement ran. How much the choice moves the speed of
    a whole step was not measured. This project does not pin the choice with
    CUPO_COMPACT_AUTOTUNE=0: that would benchmark a configuration that is not the plugin's
    default.

    参数 / Args:
        text: 截到的 stderr 文字（capture_plugin_stderr 的 text），可以夹着别的行。
            The captured stderr text (text of capture_plugin_stderr); other lines may be mixed
            in.

    返回 / Returns:
        取自最后一条 "convolution selection" 行，以及它之前最近的一条 "convolution mesh" 行：
        Taken from the last "convolution selection" line and the nearest "convolution mesh" line
        before it:
            potential, energy, both  三条路径各自选中的后端，照插件打印的写法："compact" 或
                                     "cuFFT" / the back end chosen for each of the three paths,
                                     spelled as the plugin prints it: "compact" or "cuFFT"
            setup_ms                 插件打印的 setup_ms (float) / the setup_ms the plugin
                                     prints (float)
            compact_us, cufft_us     插件给两种后端计的时（微秒），各三个数，顺序是 potential、
                                     energy、both / the plugin's own timings of the two back ends
                                     (microseconds), three numbers each, in the order potential,
                                     energy, both
            mesh, support            [nx, ny, nz] 和 [sx, sy, sz]（整数）/ as lists of integers
            mode                     例如 "auto" / e.g. "auto"
        selection 行里缺的项是 None；它前面没有 mesh 行时，mesh、support、mode 是 None。
        没有 "convolution selection" 行时，整个返回值是 None：OFF 这一路、模拟器，以及插件没有
        现场计时的情况（它只在计了时之后才打印这一行）都是这样。
        An item missing from the selection line is None; without a mesh line before it mesh,
        support and mode are None.
        Without any "convolution selection" line the whole result is None: that is the case for
        the OFF arm, for the simulator, and whenever the plugin did not time the back ends (it
        prints the line only after it has).
    """
    selection: str | None = None
    mesh_before_selection: str | None = None
    mesh: str | None = None
    for line in text.splitlines():
        if "convolution selection" in line:
            selection, mesh_before_selection = line, mesh
        elif "convolution mesh" in line:
            mesh = line
    if selection is None:
        return None
    chosen = _key_values(selection)
    layout = _key_values(mesh_before_selection) if mesh_before_selection else {}
    setup_ms = _number_list(chosen.get("setup_ms"), float)
    return {
        "potential": chosen.get("potential"),
        "energy": chosen.get("energy"),
        "both": chosen.get("both"),
        "setup_ms": setup_ms[0] if setup_ms and len(setup_ms) == 1 else None,
        "compact_us": _number_list(chosen.get("compact_us"), float),
        "cufft_us": _number_list(chosen.get("cufft_us"), float),
        "mesh": _number_list(layout.get("mesh"), int),
        "support": _number_list(layout.get("support"), int),
        "mode": layout.get("mode"),
    }


# 校准块的用时不到 min_block_seconds 的这个比例，time_md 才把块再加长一次。留 10 % 的余量，是为了
# 不让一个只短了百分之几的块触发调整。本项目自己取的值。
# time_md lengthens the block once more only when the calibration block lasted less than this
# share of min_block_seconds. The 10 % of slack keeps a block that is only a few per cent short
# from triggering an adjustment. This project's own choice.
BLOCK_SHORTFALL_FRACTION = 0.9


def rescaled_block_steps(block_steps: int, block_seconds: float, min_block_seconds: float) -> int:
    """按一个刚跑完的块的实际用时，算出够 min_block_seconds 的每块步数；不需要加长时原样返回。
    From the measured duration of a block that has just run, work out the steps per block that
    reach min_block_seconds; block_steps is returned unchanged when no lengthening is needed.

    time_md 拿校准块的用时调用它。规则：块的用时不到 BLOCK_SHORTFALL_FRACTION x
    min_block_seconds 才加长，新的步数 = ceil(block_steps x min_block_seconds / block_seconds)；
    只增不减。
    time_md calls it with the duration of the calibration block. The rule: the block is
    lengthened only when it lasted less than BLOCK_SHORTFALL_FRACTION x min_block_seconds, the
    new count being ceil(block_steps x min_block_seconds / block_seconds); it is never lowered.

    为什么试跑之后还要再校一次（2026-11-26 的基准审计）：试跑最多 500 步，每次 step(n) 调用的固定
    开销在这么短的一段里摊到的步数比一整块少，估出的每步耗时因此高于一整块里的每步耗时，定出的块就
    短于要求的长度。审计用一个固定开销很大的合成例子算过：要求 0.4 s 的块，实际只有 0.088 s。校准块
    是完整的一块，固定开销在里面占的比例和计时块相同。
    Why a second calibration after the probe (the benchmark audit of 2026-11-26): the probe has
    at most 500 steps; the fixed cost of a step(n) call is spread over fewer steps in so short a
    section than in a full block, so the estimated time per step comes out higher than in a full
    block and the block shorter than asked for. The audit worked through a synthetic example
    with a large fixed cost: a block asked to last 0.4 s lasted 0.088 s. The calibration block
    is a full block, in which the fixed cost has the same share as in a timed block.

    参数 / Args:
        block_steps: 刚跑完的那一块的步数。 / The steps of the block that has just run.
        block_seconds: 它实际用的秒数；<= 0 时不调整。
            The seconds it really took; no adjustment for a value <= 0.
        min_block_seconds: 每块至少要持续的秒数；<= 0 表示没有要求，不调整。
            The seconds a block has to last at least; <= 0 means no requirement and no
            adjustment.
    """
    if min_block_seconds <= 0.0 or block_seconds <= 0.0:
        return block_steps
    if block_seconds >= BLOCK_SHORTFALL_FRACTION * min_block_seconds:
        return block_steps
    return max(block_steps, int(math.ceil(block_steps * min_block_seconds / block_seconds)))


def time_md(
    sim: Sim,
    timestep_fs: float = TIMESTEP_FS,
    warmup_steps: int = WARMUP_STEPS,
    block_steps: int = BLOCK_STEPS,
    min_blocks: int = MIN_BLOCKS,
    max_blocks: int = MAX_BLOCKS,
    tolerance: float = 0.05,
    min_block_seconds: float = 0.0,
) -> dict[str, Any]:
    """给一条路径计时：第一次使用、预热、一个不计时的校准块，然后是计时块；计时块的中位数是主结果。
    Time one arm: first use, warm-up, one untimed calibration block, then the timed blocks; the
    median over the timed blocks is the headline.

    顺序 / sequence
      1. 第一次使用：step(1)，再 getState(getEnergy=True)，单独计时成 first_use_seconds。插件的力
         把设备端的准备推迟到这里才做（见 make_sim 里的注释）。这期间插件写到 stderr 的行被截下来
         （capture_plugin_stderr），从中读出它选的倒空间后端（plugin_convolution），再原样写回。
         First use: step(1), then getState(getEnergy=True), timed on its own as
         first_use_seconds. The plugin force does its deferred device set-up here (see the
         comment in make_sim). The lines the plugin writes to stderr meanwhile are captured
         (capture_plugin_stderr), the reciprocal-space back end it chose is read from them
         (plugin_convolution), and they are written back unchanged.
      2. 预热：剩下的 warmup_steps - 1 步，再取一次能量，计时成 warmup_seconds。
         Warm-up: the remaining warmup_steps - 1 steps and one energy read-out, timed as
         warmup_seconds.
      3. 试跑（只在 min_block_seconds > 0 时）：最多 500 步，估出每步耗时（probe_ms_per_step），
         把每块的步数加大到按这个估计够 min_block_seconds；只增不减。
         Probe (only with min_block_seconds > 0): at most 500 steps give an estimate of the time
         per step (probe_ms_per_step), and the steps per block are raised to what min_block_seconds
         needs by that estimate; they are never lowered.
      4. 校准块：按这个步数完整地跑一块，不进统计（blocks_discarded = 1），用时记成
         calibration_block_seconds。它不到 0.9 x min_block_seconds 时，按它的实际用时把步数再
         加大一次（rescaled_block_steps）。它有两个作用：校正试跑的估计；给两条路径各一段按墙钟
         时间算的预热 —— 第一个计时块开始之前，GPU 已经在同样的负载下跑完了一整块。
         Calibration block: one full block of that length, kept out of the statistics
         (blocks_discarded = 1), its duration recorded as calibration_block_seconds. If it lasted
         less than 0.9 x min_block_seconds, the steps per block are raised once more from its real
         duration (rescaled_block_steps). It serves two purposes: it corrects the estimate of
         the probe, and it gives both arms a warm-up measured in wall-clock time - before the
         first timed block starts, the GPU has already run a whole block under the same load.
      5. 计时块：每块是一次 step(block_steps) 调用，后面紧跟一次 getState(getEnergy=True)，然后才
         读表：GPU 是异步执行的，取能量这一步强制它把排着队的活干完。计时块期间不截 stderr，也不做
         任何别的事。
         Timed blocks: each one is a single step(block_steps) call followed by
         getState(getEnergy=True), and only then is the clock read: the GPU runs asynchronously,
         and reading the energy forces it to finish the queued work. Nothing else happens during
         the timed blocks, and stderr is not captured there.

    块数 / number of blocks
      默认 min_blocks = max_blocks = 8，也就是固定 8 块，没有停止规则（原因见 MIN_BLOCKS 处的注释）。
      传 min_blocks < max_blocks 就启用停止规则：至少 min_blocks 块，最后两块相差不超过 tolerance
      就停，至多 max_blocks 块（max_blocks 小于 min_blocks 时以 max_blocks 为准）。两种情况下
      stable 报告的都是"最后两块是否一致"；不一致时不抛异常，由调用者决定怎么处理。stable 查不出
      持续的外来负载：一个一直在算的别的任务让每一块都同样慢，最后两块照样一致。
      By default min_blocks = max_blocks = 8, i.e. a fixed 8 blocks and no stopping rule (the
      comment at MIN_BLOCKS gives the reason). Passing min_blocks < max_blocks switches the
      stopping rule on: at least min_blocks blocks, stop once the last two agree within
      tolerance, at most max_blocks (which wins when it is below min_blocks). In both cases
      stable reports whether the last two blocks agree; when they do not, nothing is raised and
      the caller decides. stable cannot detect a steady foreign load: another job that computes
      all the time makes every block equally slow, and the last two still agree.

    时钟 / clocks
      每块的耗时用 time.perf_counter()（单调时钟）。计时区间的起止另用 time.time() 记成
      timed_window_unix，因为它要和 nvidia-smi 样本的时间戳对上（GpuSampler.summary(window=...)）；
      区间从第一个计时块开始，不含校准块。
      The blocks are timed with time.perf_counter() (monotonic). The start and end of the timed
      section are recorded with time.time() as timed_window_unix, because they have to be
      matched with the timestamps of the nvidia-smi samples (GpuSampler.summary(window=...));
      the section starts with the first timed block and does not contain the calibration block.

    min_block_seconds 和块长 / min_block_seconds and the block length
      为什么要加长：块比 nvidia-smi 的采样间隔短得多时，整次测量的计时区间里落不进几个功耗和时钟的
      读数（GpuSampler 默认每 0.5 s 要一个样本）。
      Why blocks are lengthened: when a block is short next to the sampling interval of
      nvidia-smi, hardly any power or clock reading falls into the timed section of a whole
      measurement (GpuSampler asks for a sample every 0.5 s by default).
      代价一，两条路径的块长可以不同：每块的步数是按各自的速度定的，快的那一条每块的步数多。每次
      step(n) 调用有一份固定开销（重新捕获 graph、先走一步普通步、最后取一次能量），它摊在这一块的
      所有步上，块越长每步分到的越少；加长的块量的因此和上游固定 3000 步的不是同一个量，两条路径
      受到的影响也不一定相同。这份开销在两条路径上各有多大，本项目没有系统地测过。所以每次测量都把
      block_steps 和 probe_ms_per_step 记进结果，读者可以自己核对。
      Cost one, the two arms may run blocks of different lengths: the steps per block follow
      the speed of each arm, so the faster arm has more steps per block. Every step(n) call has
      a fixed cost (the graph is captured anew, one ordinary step is taken first, the energy is
      read at the end) that is spread over all steps of the block: the longer the block, the
      less each step carries. A lengthened block therefore does not measure the same quantity
      as upstream's fixed 3000 steps, and the two arms need not be affected alike. How large
      that cost is in either arm was not measured systematically by this project. Every
      measurement therefore records block_steps and probe_ms_per_step, so that a reader can
      check.
      代价二，和上游不一样：上游的步数固定为 3000（PRODUCTION_STEPS），并且特意不按墙钟时间校准，
      好让它的基准值对应一个已知的、可复现的步数。min_block_seconds = 0 时这里用的也是固定的
      block_steps 步；想知道这一处差别有多大，用 demo2 的 --min-block-s 0 再跑一遍，把两个结果放在
      一起看。
      Cost two, it differs from upstream: upstream's step count is fixed at 3000
      (PRODUCTION_STEPS) and on purpose not calibrated by wall-clock time, so that its golden
      values belong to a known, reproducible step budget. With min_block_seconds = 0 the fixed
      block_steps are used here as well; to see how much this departure matters, run demo2 once
      more with --min-block-s 0 and put the two results side by side.

    和上游方法的对照 / compared with upstream's method
    （plugins/openmm/tests/test_bench_plugin.py 的 _warmup / _time_step / _stabilize）
      * 相同：每块是一次 step(n) 调用并以 getState(getEnergy=True) 收尾；预热的总步数（默认 500）；
        判断相邻两块是否一致的 5 % 判据。
        The same: a block is one step(n) call that ends with getState(getEnergy=True); the total
        number of warm-up steps (500 by default); the 5 % criterion for the agreement of two
        consecutive blocks.
      * 块长：上游固定 3000 步。这里的默认值也是 3000，但 min_block_seconds > 0 时会加长（见上）；
        demo2 默认要求每块至少 2 s，所以只有 3000 步本身不需要加长时，它的块长才是上游的；实际用的
        步数记在结果的 block_steps 里。
        Block length: fixed at 3000 steps upstream. The default here is 3000 as well, but
        min_block_seconds > 0 lengthens it (see above); demo2 asks for at least 2 s per block by
        default, so its block length is upstream's only where 3000 steps need no lengthening;
        the steps actually used are recorded as block_steps in the result.
      * 块数和主结果：上游相邻两次测量相差不超过 5 % 就停（2 到 6 次），报告最后一次，不收敛就抛出
        RuntimeError。这里默认固定 8 块，报告所有计时块的中位数（ms_per_step / ns_per_day），最后
        两块不一致时返回 stable=False。
        Number of blocks and headline: upstream stops once two consecutive measurements agree
        within 5 % (2 to 6 measurements), reports the last one and raises RuntimeError without
        convergence. Here the default is a fixed 8 blocks, the headline is the median over all
        timed blocks (ms_per_step / ns_per_day), and the result has stable=False when the last
        two blocks disagree.
      * ns_per_day_last_block 只是最后一个计时块的速度，留作参考。它不是"上游口径的数字"：只有
        block_steps 是 3000、块数又由上游那样的停止规则决定时，两者才是同一个量。
        ns_per_day_last_block is simply the speed of the last timed block, kept for reference. It
        is not "upstream's figure": the two are the same quantity only when block_steps is 3000
        and the number of blocks is decided by a stopping rule like upstream's.
      * 单独计时的第一步、试跑和校准块这三段，上游都没有。
        The separately timed first step, the probe and the calibration block have no counterpart
        upstream.
      * 用中位数的原因：中位数不会被个别偏离的块带偏，不管它偏离的原因是什么（比如 WSL2 下 Windows
        的程序也可能在用同一块 GPU）；blocks_* 和 spread_pct 则把离散程度如实交给读者。
        Why the median: it is not dragged by a single outlying block, whatever made that block
        differ (under WSL2, for instance, Windows programs may be using the same GPU), while
        blocks_* and spread_pct show the scatter as it is.

    预热的作用是越过启动阶段的瞬态和 GPU 升频，不是"提前捕获 CUDA graph"。按上游源码
    （plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu 的
    executeSteps()："Graphs live for ONE step(n) call"），nv 积分器用到整步 graph 时，graph 只在
    一次 step(n) 调用内有效：每个计时块先走一步普通步，再重新捕获，然后回放。所以捕获的开销在 ON 的
    每个计时块之内，摊在 block_steps 步上；上游的 _time_step 也是这样计的。同一份源码里，一个
    Context 的前 55 步不走整步 graph（wholeWarmup < 55），500 步的预热把这一段也越过去了；整步
    graph 也只在 nv 的力不带截断表达式、System 里只有它列出的几种力时才启用（wholeEnabled）。按
    这个条件，demo3 里带 FEP 融合表达式的 ON 这一路走的是普通的执行路径，不用整步 graph（同一处
    源码的注释："Custom mode and attached cutoff expressions ... Keep their ordinary execution
    path"）。
    The warm-up gets past start-up transients and the GPU clock ramp; it does not capture the
    CUDA graph in advance. According to the upstream source (executeSteps() in
    plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu: "Graphs live
    for ONE step(n) call"), where the nv integrator uses a whole-step graph, that graph lives for
    one step(n) call only: every timed block takes one ordinary step, captures the graph anew and
    then replays it. The capture cost is therefore inside every timed block of the ON arm, spread
    over block_steps steps; upstream's _time_step measures it the same way. In the same source
    the first 55 steps of a Context do not use the whole-step graph (wholeWarmup < 55), which the
    500-step warm-up gets past as well; and the whole-step graph is enabled only when the nv
    force carries no cutoff expression and the System holds nothing but the few force types the
    source lists (wholeEnabled). By that condition the ON arm of demo3, whose nv force carries
    the fused FEP expression, takes the ordinary execution path and no whole-step graph (the
    comment at that place in the source: "Custom mode and attached cutoff expressions ... Keep
    their ordinary execution path").

    参数 / Args:
        sim: make_sim 的结果；计时会推进它的轨迹。
            The result of make_sim; timing advances its trajectory.
        timestep_fs: 这个 Sim 的时间步长 (fs)，只用来把 ms/step 换算成 ns/day，必须和建 Sim 时用的
            一致。
            The time step of this Sim (fs); used only to convert ms/step into ns/day and has to
            be the one the Sim was built with.
        warmup_steps: 不计入速度的预热步数，含单独计时的第一步；0 或负数表示不预热，这时没有单独
            计时的第一步（first_use_seconds 和 plugin_convolution 是 None），第一次使用落在试跑或
            校准块里。
            Warm-up steps that do not count towards the speed, the separately timed first step
            included; 0 or a negative number means no warm-up, in which case there is no
            separately timed first step (first_use_seconds and plugin_convolution are None) and
            the first use falls into the probe or the calibration block.
        block_steps: 每个计时块的步数；min_block_seconds 可能把它加大。
            Steps per timed block; min_block_seconds may raise it.
        min_blocks: 计时块个数的下限。 / Lower bound of the number of timed blocks.
        max_blocks: 计时块个数的上限。 / Upper bound of the number of timed blocks.
        tolerance: "一致"的判据：最后一块和它前一块每步耗时的相对差（以前一块为基准）不超过它。
            The criterion of agreement: the relative difference in time per step between the
            last block and the one before it (relative to the earlier one) is at most this.
        min_block_seconds: 每块至少持续的秒数；0 = 不要求。
            Seconds a block has to last at least; 0 = no requirement.

    返回 / Returns:
        一个字典 / a dict:
            blocks_ms_per_step, blocks_ns_per_day  每个计时块，按时间顺序；不含校准块 / every timed
                                                   block, in order; the calibration block is not
                                                   among them
            ms_per_step                            计时块的中位数（主结果）/ median of the timed
                                                   blocks (the headline)
            ms_per_step_p95                        计时块的第 95 百分位数（线性插值）。块数少的时候
                                                   它几乎就是最慢的一块：8 块时它在最慢的两块之间，
                                                   离最慢的那块更近 / 95th percentile of the timed
                                                   blocks (linear interpolation). With few blocks
                                                   it is nearly the slowest block: with 8 blocks
                                                   it lies between the two slowest, closer to the
                                                   slowest
            ns_per_day                             由中位数换算 / from the median block time
            ns_per_day_last_block                  最后一个计时块的速度，仅供参考；它不是上游口径的
                                                   数字（见上）/ the speed of the last timed block,
                                                   for reference only; it is not upstream's
                                                   figure (see above)
            spread_pct                             100 x (最大 - 最小) / 中位数 /
                                                   100 x (max - min) / median
            stable                                 最后两块相差不超过 tolerance；只有一块时是
                                                   False / the last two blocks agree within
                                                   tolerance; False with a single block
            finite                                 结束时势能是有限值；False 说明这次模拟发散了，
                                                   速度没有意义 / the final potential energy is
                                                   finite; False means the run blew up and its
                                                   speed means nothing
            block_steps                            每个计时块实际的步数 / steps per timed block
                                                   actually used
            n_blocks                               计时块的个数 / number of timed blocks
            steps_timed                            block_steps x n_blocks
            timed_window_unix                      [开始, 结束]，Unix 秒，从第一个计时块开始到最后
                                                   一个结束 / [start, end] in Unix seconds, from
                                                   the start of the first timed block to the end
                                                   of the last
            final_potential_kj_mol                 最后一块结束时的势能 (kJ/mol) / the potential
                                                   energy after the last block (kJ/mol)
            first_use_seconds                      第 1 段的秒数；没有预热时是 None / seconds of
                                                   stage 1; None without a warm-up
            warmup_seconds                         第 2 段的秒数；没有预热时是 0.0 / seconds of
                                                   stage 2; 0.0 without a warm-up
            probe_ms_per_step                      试跑估出的每步耗时 (ms)；没有试跑时是 None /
                                                   the time per step the probe estimated (ms);
                                                   None without a probe
            calibration_block_seconds, calibration_block_steps
                                                   校准块的用时和步数（步数是调整之前的）/ duration
                                                   and steps of the calibration block (the steps
                                                   before any adjustment)
            blocks_discarded                       跑了但没有进统计的完整块数：恒为 1，即校准块 /
                                                   full blocks that ran but stayed out of the
                                                   statistics: always 1, the calibration block
            plugin_convolution                     parse_convolution_selection() 的结果：插件在
                                                   第一次使用时选的倒空间后端；OFF、模拟器和没有
                                                   预热时是 None / the result of
                                                   parse_convolution_selection(): the
                                                   reciprocal-space back end the plugin chose at
                                                   first use; None for OFF, for the simulator and
                                                   without a warm-up
            wholeStepGraphCaptureCount, wholeStepGraphReplayCount
                                                   只有 nv 积分器有：它报告的整步 graph 捕获和回放
                                                   次数；回放为 0 表示这条路径没有用上整步 graph /
                                                   nv integrator only: the whole-step graph
                                                   captures and replays it reports; 0 replays
                                                   means this arm ran without the whole-step graph
        几个秒数都保留四位小数。 / The durations in seconds are rounded to four decimals.

    抛出 / Raises:
        ValueError: block_steps 或 max_blocks 小于 1。 / block_steps or max_blocks is below 1.

    副作用 / Side effects:
        在 GPU 上推进 sim 的轨迹：第一步、预热、（可能有的）试跑、校准块和所有计时块。第一步期间
        进程的 stderr 被截到临时文件里，随后原样写回（见 capture_plugin_stderr）。
        Advances the trajectory of sim on the GPU: the first step, the warm-up, the probe (if
        any), the calibration block and all timed blocks. During the first step the stderr of the
        process is captured into a temporary file and written back unchanged afterwards (see
        capture_plugin_stderr).
    """
    if block_steps < 1 or max_blocks < 1:
        raise ValueError(
            "block_steps and max_blocks must be at least 1, got %r and %r"
            % (block_steps, max_blocks)
        )
    first_use_seconds: float | None = None
    warmup_seconds = 0.0
    plugin_convolution: dict[str, Any] | None = None
    if warmup_steps > 0:
        # 第 1 段，第一次使用。只有这一步在截获之内：插件在这里打印它选的后端；耗时在 with 块里面
        # 读，所以不含恢复描述符和写回文字的时间。
        # Stage 1, the first use. This step alone runs inside the capture: here the plugin prints
        # the back end it chose; the duration is read inside the with block, so restoring the
        # descriptor and writing the text back are not in it.
        with capture_plugin_stderr() as captured:
            t0 = time.perf_counter()
            sim.integrator.step(1)
            sim.context.getState(getEnergy=True)
            first_use_seconds = time.perf_counter() - t0
        plugin_convolution = parse_convolution_selection(captured.text)
        # 第 2 段，预热。末尾取一次能量，等排队的活真正干完；否则它会算进后面的试跑或校准块里。
        # Stage 2, the warm-up. The energy is read at the end so that the queued work has really
        # finished; otherwise it would be counted in the probe or the calibration block.
        t0 = time.perf_counter()
        if warmup_steps > 1:
            sim.integrator.step(warmup_steps - 1)
        sim.context.getState(getEnergy=True)
        warmup_seconds = time.perf_counter() - t0
    else:
        sim.context.getState(getEnergy=True)
    probe_ms: float | None = None
    if min_block_seconds > 0.0:
        # 第 3 段，试跑：估出每步耗时，把块加长到估计够 min_block_seconds。试跑最多 500 步，免得
        # 它本身在慢的体系上占掉太多时间。
        # Stage 3, the probe: estimate the time per step and lengthen the block to what
        # min_block_seconds needs by that estimate. The probe is capped at 500 steps so that it
        # does not take long itself on a slow system.
        probe_steps = max(1, min(block_steps, 500))
        t0 = time.perf_counter()
        sim.integrator.step(probe_steps)
        sim.context.getState(getEnergy=True)
        probe_ms = (time.perf_counter() - t0) * 1000.0 / probe_steps
        if probe_ms > 0.0:
            block_steps = max(block_steps, int(math.ceil(min_block_seconds * 1000.0 / probe_ms)))
    # 第 4 段，校准块：和计时块一模一样的一块，但不进统计。
    # Stage 4, the calibration block: exactly like a timed block, but kept out of the statistics.
    calibration_steps = block_steps
    t0 = time.perf_counter()
    sim.integrator.step(calibration_steps)
    sim.context.getState(getEnergy=True)
    calibration_seconds = time.perf_counter() - t0
    block_steps = rescaled_block_steps(block_steps, calibration_seconds, min_block_seconds)
    # 第 5 段，计时块。
    # Stage 5, the timed blocks.
    blocks: list[float] = []
    window_start = time.time()
    while True:
        t0 = time.perf_counter()
        sim.integrator.step(block_steps)
        state = sim.context.getState(getEnergy=True)
        blocks.append((time.perf_counter() - t0) * 1000.0 / block_steps)
        stable = len(blocks) >= 2 and abs(blocks[-1] - blocks[-2]) <= tolerance * blocks[-2]
        if (len(blocks) >= min_blocks and stable) or len(blocks) >= max_blocks:
            break
    window_end = time.time()
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    median = percentile(blocks, 50.0)
    out = {
        "ms_per_step": median,
        "ms_per_step_p95": percentile(blocks, 95.0),
        "ns_per_day": ns_per_day(median, timestep_fs),
        "ns_per_day_last_block": ns_per_day(blocks[-1], timestep_fs),
        "blocks_ms_per_step": list(blocks),
        "blocks_ns_per_day": [ns_per_day(b, timestep_fs) for b in blocks],
        "spread_pct": 100.0 * (max(blocks) - min(blocks)) / median,
        "stable": bool(stable),
        "block_steps": block_steps,
        "n_blocks": len(blocks),
        "steps_timed": block_steps * len(blocks),
        "timed_window_unix": [window_start, window_end],
        "final_potential_kj_mol": energy,
        "finite": bool(math.isfinite(energy)),
        "first_use_seconds": None if first_use_seconds is None else round(first_use_seconds, 4),
        "warmup_seconds": round(warmup_seconds, 4),
        "probe_ms_per_step": probe_ms,
        "calibration_block_seconds": round(calibration_seconds, 4),
        "calibration_block_steps": calibration_steps,
        "blocks_discarded": 1,
        "plugin_convolution": plugin_convolution,
    }
    for key in ("getWholeStepGraphCaptureCount", "getWholeStepGraphReplayCount"):
        getter = getattr(sim.integrator, key, None)  # 只有 nv 积分器有 / the nv integrator only
        if getter is not None:
            try:
                # 结果里的键是去掉 "get" 的方法名：wholeStepGraphCaptureCount、...ReplayCount。
                # The key in the result is the method name without "get":
                # wholeStepGraphCaptureCount, ...ReplayCount.
                out[key[3].lower() + key[4:]] = int(getter())
            except Exception:  # noqa: BLE001
                # 计数器只是附加信息；读不到它不应该丢掉已经测好的计时结果。
                # The counters are extra information; failing to read one must not lose a timing
                # that has been measured.
                pass
    return out


def energy_and_forces(sim: Sim) -> tuple[float, np.ndarray]:
    """当前构型的势能 (kJ/mol) 和力（(n_atoms, 3) 数组，kJ/mol/nm）。
    Potential energy (kJ/mol) and forces (an (n_atoms, 3) array, kJ/mol/nm) of the current
    configuration.

    这是整个 System 的势能和力（所有的力加在一起），不是单独的非键部分；ON 和 OFF 的 System 只差
    非键力的实现，所以两者之差反映的就是这个实现的差别。
    These are the energy and forces of the whole System (all forces together), not of the
    nonbonded part alone; the ON and OFF Systems differ in the implementation of the nonbonded
    force only, so their difference reflects that implementation.
    """
    state = sim.context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        np.array(
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        ),
    )


def force_rmse_rel(f: np.ndarray, f_ref: np.ndarray) -> float:
    """相对力 RMSE：逐原子力差的均方根，除以参考力的均方根大小；无量纲。
    The relative force RMSE: the root mean square of the per-atom force difference divided by
    the root-mean-square magnitude of the reference force; dimensionless.

    和官方示例 samples/solvated_systems/sample.py 的 rel_force_rmse() 是同一个定义：
        sqrt(mean_i |f_i - f_ref_i|^2) / sqrt(mean_i |f_ref_i|^2)，i 遍历所有原子。
    compare_energy_forces（ON 对 OFF）和 demo2 对收敛参考的比较用的都是它。
    The definition of rel_force_rmse() in the official sample
    samples/solvated_systems/sample.py:
        sqrt(mean_i |f_i - f_ref_i|^2) / sqrt(mean_i |f_ref_i|^2), i running over all atoms.
    compare_energy_forces (ON against OFF) and demo2's comparison with a converged reference
    both use it.

    参数 / Args:
        f: 被比较的力，(n_atoms, 3)，kJ/mol/nm。 / The forces under test, (n_atoms, 3), kJ/mol/nm.
        f_ref: 参考力，形状和原子顺序与 f 相同。
            The reference forces, with the shape and atom order of f.

    返回 / Returns:
        这个比值；参考力全为 0 时没有定义，返回 nan。
        The ratio; nan when the reference forces are all zero and the ratio is undefined.
    """
    rmse = math.sqrt(float(np.mean(np.sum((f - f_ref) ** 2, axis=1))))
    ref = math.sqrt(float(np.mean(np.sum(f_ref**2, axis=1))))
    return rmse / ref if ref > 0.0 else float("nan")


def compare_energy_forces(
    e_on: float, f_on: np.ndarray, e_off: float, f_off: np.ndarray
) -> dict[str, float]:
    """ON 对 OFF 的单点一致性：相对能量差和相对力 RMSE。
    Single-point agreement of ON with OFF: the relative energy difference and the relative force
    RMSE.

    rel_force_rmse 是 force_rmse_rel(f_on, f_off)，和官方示例的 rel_force_rmse() 是同一个定义：
    逐原子力差的均方根，除以参考力（OFF）的均方根大小。rel_energy_diff = |E_on - E_off| /
    max(|E_off|, 1 kJ/mol)；官方示例直接除以 |E_ref|，这里分母里的 1 只是为了参考能量接近 0 时不
    除以 0。这两个量在你的 GPU 上是多少、两种分裂下各是多少，由你自己的运行写进结果文件。
    rel_force_rmse is force_rmse_rel(f_on, f_off), defined as rel_force_rmse() of the official
    sample: the root mean square of the per-atom force difference divided by the
    root-mean-square magnitude of the reference (OFF) force. rel_energy_diff = |E_on - E_off| /
    max(|E_off|, 1 kJ/mol); the official sample divides by |E_ref| directly, and the 1 in the
    denominator here only avoids a division by 0 for a reference energy near 0. What the two
    quantities are on your GPU, and with each of the two splittings, is for your own runs to
    write into their result files.

    这个比较只说明 ON 和 OFF 彼此差多少，说明不了谁更准：两者名义上的力误差都是 5e-4，而按插件
    头文件 NonbondedForce.h 的说明，Prolate 和 PME 的有限网格误差不同，两者不必一致到舍入误差。
    要知道各自离收敛的结果有多远，用 reference_single_point。
    This comparison only says how far ON and OFF are from each other, not which one is more
    accurate: both nominally target a force error of 5e-4, and according to the plugin header
    NonbondedForce.h Prolate and PME have different finite-mesh errors and need not agree to
    round-off. To see how far each is from a converged result, use reference_single_point.

    参数 / Args:
        e_on: ON 的势能 (kJ/mol)。 / Potential energy of ON (kJ/mol).
        f_on: ON 的力，(n_atoms, 3)，kJ/mol/nm。 / Forces of ON, (n_atoms, 3), kJ/mol/nm.
        e_off: OFF 的势能 (kJ/mol)，作为参考。 / Potential energy of OFF (kJ/mol), the reference.
        f_off: OFF 的力，形状和原子顺序与 f_on 相同。
            Forces of OFF, with the shape and atom order of f_on.

    返回 / Returns:
        {"rel_energy_diff", "rel_force_rmse", "energy_on_kj_mol", "energy_off_kj_mol"}；前两个
        无量纲。
        {"rel_energy_diff", "rel_force_rmse", "energy_on_kj_mol", "energy_off_kj_mol"}; the first
        two are dimensionless.
    """
    return {
        "rel_energy_diff": abs(e_on - e_off) / max(abs(e_off), 1.0),
        "rel_force_rmse": force_rmse_rel(f_on, f_off),
        "energy_on_kj_mol": e_on,
        "energy_off_kj_mol": e_off,
    }


def reference_single_point(
    start: StartState, plat: Plat, ewald_tolerance: float = 1e-6
) -> tuple[float, np.ndarray] | None:
    """起点构型上一个收敛得更好的参考单点：原版 PME、更严的 Ewald 容差、双精度；算不成时返回 None。
    A better-converged reference single point at the starting configuration: stock PME, a
    tighter Ewald tolerance, double precision; None when it cannot be computed.

    为什么需要（2026-11-26 的基准审计）：ON（Prolate）和 OFF（PME）名义上的力误差都是 5e-4，而按
    插件头文件 NonbondedForce.h 的说明，两者的有限网格误差不同，不必一致到舍入误差；谁也没有和
    收敛的结果比过，读者就无从判断两者的速度是不是在同样的力精度下比较的。把三种引擎（OFF、
    ON-Prolate、ON-PME）都和同一个参考比（force_rmse_rel），这个问题才有答案。
    Why (the benchmark audit of 2026-11-26): ON (Prolate) and OFF (PME) both nominally target a
    force error of 5e-4, and according to the plugin header NonbondedForce.h their finite-mesh
    errors differ and the two need not agree to round-off; neither had been compared with a
    converged result, so a reader could not tell whether the speeds of the two are compared at
    the same force accuracy. Comparing the three engines (OFF, ON-Prolate, ON-PME) with one and
    the same reference (force_rmse_rel) answers that question.

    做法：从 start.system_xml 取出原版 System（和 OFF 用的是同一份），把它的 NonbondedForce 的
    Ewald 容差改成 ewald_tolerance（截断半径不变），在 plat 的平台上建一个 Precision 为 "double"
    的 Context（其余平台属性照 plat；平台没有 Precision 属性时不加），写入 start 的盒子和坐标，取
    能量和力。和 make_sim 一样，System 的默认盒子先设成 start 的盒子：PME 的网格是创建 Context 时
    按这个盒子定的。
    How: the stock System is taken from start.system_xml (the one OFF uses), the Ewald tolerance
    of its NonbondedForce is set to ewald_tolerance (the cutoff stays), a Context with Precision
    "double" is created on the platform of plat (the other platform properties as in plat; a
    platform without a Precision property gets none), the box and positions of start are
    written, and energy and forces are read. As in make_sim, the default box of the System is
    set to the box of start first: the PME mesh is sized from that box when the Context is
    created.

    它绝不能让一次运行停下来：任何失败（建不了 Context、显存不够、结果不是有限值）都只打印一行
    中英双语的原因并返回 None。
    It must never be able to stop a run: any failure (no Context, not enough GPU memory, a
    non-finite result) only prints one bilingual line with the reason and returns None.

    已经验证和还没验证的（2026-11-26）：这个函数在 CUDA 平台上还没有实际运行过（写它的时候不允许
    使用 GPU）。在 Reference 平台（双精度，纯 CPU）上、774 个原子的 2 nm 水盒子上测过：容差 1e-6 的
    参考和容差 1e-7 的相比，相对力 RMSE 是 1.4e-6，说明 1e-6 已经收敛到这个量级；原版 PME 在 5e-4
    容差下和这个参考相比是 6.8e-4。后一个数只是这一个小体系在 CPU 上的结果，不能代替 demo2 在 GPU
    上对各个体系的测量。
    What has and has not been verified (2026-11-26): this function has not yet run on the CUDA
    platform (using the GPU was not allowed when it was written). It was tested on the Reference
    platform (double precision, CPU only) with a 2 nm water box of 774 atoms: the reference at a
    tolerance of 1e-6 differs from one at 1e-7 by a relative force RMSE of 1.4e-6, so 1e-6 is
    converged to that level; stock PME at the tolerance 5e-4 differs from this reference by
    6.8e-4. The latter number belongs to this one small system on the CPU and does not replace
    what demo2 measures for its systems on the GPU.

    参数 / Args:
        start: prepare_start 的结果；不会被修改。
            The result of prepare_start; it is not modified.
        plat: pick_platform 的结果。 / The result of pick_platform.
        ewald_tolerance: 参考用的 Ewald 容差（无量纲）；默认 1e-6，是两条路径所用 5e-4 的五百分
            之一。
            The Ewald tolerance of the reference (dimensionless); 1e-6 by default, one
            five-hundredth of the 5e-4 both arms use.

    返回 / Returns:
        (势能 kJ/mol, 力 (n_atoms, 3) kJ/mol/nm)，和 energy_and_forces 的返回值是同样的形式；
        失败时是 None。
        (potential energy in kJ/mol, forces as an (n_atoms, 3) array in kJ/mol/nm), the form
        energy_and_forces returns; None on failure.

    副作用 / Side effects:
        在 plat 的设备上创建一个双精度的原版 OpenMM Context，返回之前一定释放（失败时也一样）；
        失败时通过 say 打印一行。
        Creates a double-precision stock OpenMM Context on the device of plat and always
        releases it before returning (on failure too); prints one line through say on failure.
    """
    context = integrator = None
    try:
        system = mm.XmlSerializer.deserialize(start.system_xml)
        system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in start.box])
        indices = stock_nonbonded_indices(system)
        if len(indices) != 1:
            raise RuntimeError("expected exactly one stock NonbondedForce, found %d" % len(indices))
        system.getForce(indices[0]).setEwaldErrorTolerance(ewald_tolerance)
        properties = dict(plat.properties)
        if "Precision" in plat.platform.getPropertyNames():
            properties["Precision"] = "double"
        # 单点计算不走步；积分器只是 Context 的构造函数要求的。
        # A single point takes no step; the integrator is there only because the Context
        # constructor asks for one.
        integrator = mm.VerletIntegrator(0.001)
        context = mm.Context(system, integrator, plat.platform, properties)
        set_state(context, start)
        state = context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = np.array(
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        )
        if not (math.isfinite(energy) and bool(np.all(np.isfinite(forces)))):
            raise RuntimeError("the reference energy or forces are not finite")
        return energy, forces
    except Exception as err:  # noqa: BLE001  (a reference must never stop a run)
        first_line = (str(err).strip().splitlines() or [""])[0][:300]
        reason = "%s: %s" % (type(err).__name__, first_line)
        say(
            "参考单点（原版 PME，Ewald 容差 %g，双精度）没有算成：%s；对参考的比较这一项留空。"
            % (ewald_tolerance, reason),
            "the reference single point (stock PME, Ewald tolerance %g, double precision) could "
            "not be computed: %s; the comparison with the reference is left empty."
            % (ewald_tolerance, reason),
        )
        return None
    finally:
        # 成功和失败都走到这里：现在就释放 Context 占的显存。
        # Reached on success and on failure alike: release the GPU memory of the Context now.
        del context, integrator


def observables(sim: Sim, system_mass_amu: float | None = None) -> dict[str, float]:
    """一条路径当前的瞬时观测量：温度、势能、体积、密度。
    The instantaneous observables of an arm: temperature, potential energy, volume and density.

    demo1 用它逐帧记录两条路径，供读者判断 ON 和 OFF 模拟的是不是同一个物理体系。
    demo1 records both arms with it frame by frame, so that a reader can judge whether ON and
    OFF simulate the same physical system.

    温度按 T = 2 KE / (dof x kB) 计算，dof = 3N - 约束数 - 3（N 只数质量大于 0 的粒子）。这里有两个
    假设：
      * 约束彼此独立（刚性水的 3 条、每条 X-H 键的 1 条都满足）；
      * 质心的 3 个自由度不带动能，也就是质心运动已被去掉。实际上质心运动只是每
        com_removal_every_steps 步去一次（com_frequency=0 时完全不去），所以这一项是近似：偏差的
        上限约为 3/dof（相对值）。这是估算，不是实测：按 demo1 的 3183 原子体系算约 0.05%，300 K 时
        约 0.14 K。ON 和 OFF 用的是同一个公式、同一个间隔，所以它不影响两者的对比。
    The temperature is T = 2 KE / (dof x kB) with dof = 3N - constraints - 3 (N counts the
    particles with a mass above 0). Two assumptions are behind it:
      * the constraints are independent (true for the 3 of a rigid water and the 1 of each X-H
        bond);
      * the 3 centre-of-mass degrees of freedom carry no kinetic energy, i.e. centre-of-mass
        motion has been removed. It is in fact removed only every com_removal_every_steps steps
        (never with com_frequency=0), so this term is an approximation: the bias is at most about
        3/dof (relative). That is an estimate, not a measurement: about 0.05 % for the 3183-atom
        system of demo1, 0.14 K at 300 K. ON and OFF use the same formula and the same interval,
        so their comparison is not affected.

    参数 / Args:
        sim: make_sim 的结果。 / The result of make_sim.
        system_mass_amu: 算密度用的总质量 (amu)；None 时用 System 里所有粒子质量之和。
            The total mass (amu) for the density; None takes the sum of all particle masses of
            the System.

    返回 / Returns:
        {"temperature_k": K, "potential_kj_mol": kJ/mol, "volume_nm3": nm^3, "density_g_ml": g/mL}

    副作用 / Side effects:
        第一次调用时把 dof 和 mass_amu 存进 sim.notes（它们是体系的常数，之后的调用直接取用）；每次
        调用都从 GPU 取一次能量。
        The first call stores dof and mass_amu in sim.notes (constants of the System, reused by
        later calls); every call reads the energy from the GPU once.
    """
    state = sim.context.getState(getEnergy=True)
    # 自由度和总质量是体系的常数：逐帧调用时不必每次都遍历所有粒子。
    # The degrees of freedom and the total mass are constants of the System: a frame-by-frame
    # caller need not walk over all particles every time.
    if "dof" not in sim.notes:
        system = sim.system
        masses = [
            system.getParticleMass(i).value_in_unit(unit.dalton)
            for i in range(system.getNumParticles())
        ]
        sim.notes["dof"] = 3 * sum(m > 0 for m in masses) - system.getNumConstraints() - 3
        sim.notes["mass_amu"] = sum(masses)
    dof, mass = sim.notes["dof"], system_mass_amu or sim.notes["mass_amu"]
    ke = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    kb = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
    volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
    # 密度的换算：1 amu/nm^3 = 1.66053906660e-3 g/mL（1 amu = 1.66053906660e-24 g，
    # 1 nm^3 = 1e-21 mL）。
    # Density conversion: 1 amu/nm^3 = 1.66053906660e-3 g/mL (1 amu = 1.66053906660e-24 g,
    # 1 nm^3 = 1e-21 mL).
    return {
        "temperature_k": 2.0 * ke / (dof * kb),
        "potential_kj_mol": state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        "volume_nm3": volume,
        "density_g_ml": mass / volume * 1.66053906660e-3,
    }


# ==============================================================================================
# 8. 结果文件、命令行选项、横幅 / result files, command-line options, banner
# ==============================================================================================
# write_json 的换名被拒绝（PermissionError）时怎么重试。两个数都是本项目自己取的，没有测过实际需要
# 多少。
# How write_json retries a refused rename (PermissionError). Both numbers are this project's own
# choice; what is really needed was not measured.
JSON_REPLACE_RETRIES = 5  # 最多重试的次数 / the largest number of retries
JSON_REPLACE_WAIT_S = 0.2  # 两次尝试之间等待的秒数 / seconds between two attempts


def _json_safe(obj: Any) -> Any:
    """递归地把 obj 变成严格的 JSON 能表示的值，返回新的对象。
    Recursively turn obj into values strict JSON can hold and return the new object.

    非有限的浮点数（NaN、±inf）变成 None；numpy 的数组变成列表，numpy 的标量变成 Python 的
    bool / int / float；元组变成列表；字典的键不动。别的对象原样返回，留给 json.dump 处理。
    Non-finite floats (NaN, +-inf) become None; numpy arrays become lists and numpy scalars
    Python bool / int / float; tuples become lists; dict keys are left alone. Any other object
    is returned as it is and left to json.dump.
    """
    if isinstance(obj, dict):
        return {key: _json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


def _json_default(obj: Any) -> float | None:
    """json.dump 不认识的对象的兜底转换：用 float() 转成数，非有限值写成 null。
    The fallback of json.dump for objects it does not know: float() turns them into a number,
    and a non-finite value becomes null.

    numpy 的类型已经由 _json_safe 处理；走到这里的是其他能被 float() 接受的对象。float() 接受不了
    的对象会让它抛出 TypeError 或 ValueError，write_json 随之失败，而不是悄悄写出错误的内容。
    numpy types are handled by _json_safe already; what arrives here is any other object float()
    accepts. An object float() does not accept makes it raise TypeError or ValueError, and
    write_json fails with it instead of silently writing something wrong.
    """
    value = float(obj)
    return value if math.isfinite(value) else None


def write_json(path: str, obj: Any) -> None:
    """把 obj 原子地写成 JSON 文件：先写 path.tmp，再换名成 path。
    Write obj as a JSON file atomically: path.tmp is written first and then renamed to path.

    这样，读结果的程序（画图脚本、仪表板）和中途被打断的运行都只会看到完整的旧文件或完整的新文件，
    看不到写了一半的文件。demo2 和 demo3 在运行过程中反复用它保存进度。
    A reader of the results (the plotting script, the dashboard) and an interrupted run thus see
    either the complete old file or the complete new one, never a half-written file. demo2 and
    demo3 save their progress with it again and again while they run.

    * 非有限的浮点数（NaN、±inf）写成 null：这些文件要给 JavaScript 读，而 NaN 不是合法的 JSON。
      Non-finite floats (NaN, +-inf) are written as null: the files are read by JavaScript, and
      NaN is not JSON.
    * 换名遇到 PermissionError 时最多重试 JSON_REPLACE_RETRIES 次，每次间隔 JSON_REPLACE_WAIT_S
      秒：/mnt/c 上的旧文件可能正被某个 Windows 程序打开着。
      A PermissionError on the rename is retried up to JSON_REPLACE_RETRIES times,
      JSON_REPLACE_WAIT_S seconds apart: a Windows program may hold the old file open on /mnt/c.
    * 文件是 UTF-8、缩进 2 格、不转义非 ASCII 字符，所以里面的中文可以直接读。
      The file is UTF-8, indented by 2 and keeps non-ASCII characters unescaped, so the Chinese
      text in it stays readable.

    参数 / Args:
        path: 目标文件；它所在的目录不存在时会被创建。
            The target file; its directory is created when missing.
        obj: 要写的对象：字典、列表、数、字符串，也可以含 numpy 的数组和标量。
            The object to write: dicts, lists, numbers, strings; numpy arrays and scalars are
            allowed inside.

    抛出 / Raises:
        PermissionError: 重试用完之后换名仍然被拒绝；新内容留在 path.tmp 里，旧文件没有动。
            The rename is still refused after the retries; the new content stays in path.tmp and
            the old file is untouched.
        TypeError, ValueError: obj 里有 JSON 表示不了的对象。
            obj contains something JSON cannot represent.

    副作用 / Side effects:
        写 path.tmp，再用它替换 path。 / Writes path.tmp and replaces path with it.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(
            _json_safe(obj),
            fh,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
            allow_nan=False,
        )
    for attempt in range(JSON_REPLACE_RETRIES + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == JSON_REPLACE_RETRIES:
                raise
            time.sleep(JSON_REPLACE_WAIT_S)


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """给解析器加上三个 demo 共用的选项，返回同一个解析器。
    Add the options the three demos share to the parser and return that parser.

    选项 / options:
        --simulate       用模拟器代替真实插件，只检查流程（环境变量 CUPO_SIMULATE=1 等效）
                         the simulator instead of the real plugin, for control-flow checks only
                         (CUPO_SIMULATE=1 in the environment does the same)
        --precision      "mixed"（默认）或 "single"，插件支持的两种 CUDA 精度
                         "mixed" (the default) or "single", the two CUDA precisions the plugin
                         supports
        --device-index   CUDA 的 DeviceIndex；默认让 OpenMM 自己选设备（另见 smi_index）
                         the CUDA DeviceIndex; by default OpenMM chooses the device (see also
                         smi_index)
        --seed           随机数种子，默认 2026 / the random seed, 2026 by default
        --out            输出目录，默认 results/；--simulate 或 --quick 时 output_dir() 把这个
                         默认值换成 results_simulated/ 或 results_quick/
                         the output directory, results/ by default; with --simulate or --quick
                         output_dir() replaces that default by results_simulated/ or
                         results_quick/
        --wait-quiet-s   每次测量前最多等多少秒让 GPU 安静下来，默认 900；0 = 不等，只在结果里
                         标记受干扰（见 wait_for_quiet_gpu）
                         how long to wait at most before every measurement for the GPU to become
                         quiet, 900 by default; 0 = no wait, the result is only flagged as
                         disturbed (see wait_for_quiet_gpu)
        --max-total-wait-s
                         整次运行一共最多等多少秒，默认 1800（QUIET_WAIT_BUDGET_S）；用完之后不再
                         等待。本函数只定义选项，demo 要自己把它的值交给 set_quiet_wait_budget()
                         how long the whole run may wait in total, 1800 by default
                         (QUIET_WAIT_BUDGET_S); once it is used up there is no more waiting. This
                         function only defines the option; a demo has to hand its value to
                         set_quiet_wait_budget() itself
    """
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="没有 NVIDIA GPU 时用模拟器检查流程（结果不是 cuPotential 的实测数据）/ "
        "use the simulator on a machine without an NVIDIA GPU (not a cuPotential measurement)",
    )
    parser.add_argument(
        "--precision",
        default="mixed",
        choices=["mixed", "single"],
        help="CUDA 精度（插件只支持这两种）/ CUDA precision (the plugin supports these two)",
    )
    parser.add_argument(
        "--device-index",
        default=None,
        help="CUDA DeviceIndex（多 GPU 时）；要和 nvidia-smi 的编号一致需设 CUDA_DEVICE_ORDER=PCI_BUS_ID / "
        "CUDA device index; it matches nvidia-smi numbering only with CUDA_DEVICE_ORDER=PCI_BUS_ID",
    )
    parser.add_argument("--seed", type=int, default=2026, help="随机数种子 / random seed")
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help="输出目录；默认是脚本旁边的 results/（--simulate 时是 results_simulated/）/ output "
        "directory; by default results/ next to the scripts (results_simulated/ with --simulate)",
    )
    parser.add_argument(
        "--wait-quiet-s",
        type=float,
        default=900.0,
        help="每次测量前，GPU 上有别的任务时最多等多少秒让它空下来；0 = 不等，只在结果里标记受干扰 / "
        "before every measurement, how long to wait at most for another job to leave the GPU; "
        "0 = do not wait, only mark the result as disturbed",
    )
    parser.add_argument(
        "--max-total-wait-s",
        type=float,
        default=QUIET_WAIT_BUDGET_S,
        help="整次运行等 GPU 空下来的总时间上限（秒）；用完之后不再等待，受干扰的测量照常进行并被标记 / "
        "upper bound in seconds on all the waiting for a quiet GPU in this run; once it is used "
        "up there is no more waiting, and disturbed measurements go ahead and are flagged",
    )
    return parser


def reproduce_command(script: str, options: Sequence[str]) -> str:
    """拼出重跑一次运行的命令行：bash in_env.sh python <脚本> <选项...>，按 shell 的规则加好引号。
    Build the command line that repeats a run: bash in_env.sh python <script> <options...>,
    quoted by the rules of the shell.

    写进每个结果文件的 settings.reproduce。经过 in_env.sh，是因为它负责激活环境、切到本目录；用
    shlex.join 加引号，带空格或特殊字符的参数（例如一个 --out 路径）贴回 shell 时才不会被拆开。
    要让这条命令真的能重现一次运行，调用者得把影响结果的选项全部列出来，包括取了默认值的那些。
    Written into settings.reproduce of every result file. It goes through in_env.sh because that
    script activates the environment and changes into this directory; shlex.join does the
    quoting, so that an argument with blanks or special characters (an --out path, for example)
    is not split when the line is pasted back into a shell. For the command to really reproduce
    a run, the caller has to list every option that affects the result, those left at their
    default included.

    参数 / Args:
        script: 脚本的文件名，例如 "demo2_md_on_off.py"。
            The file name of the script, e.g. "demo2_md_on_off.py".
        options: 命令行上的词，按顺序，例如 ["--repeats", "4", "--out", "my results"]；不是字符串
            的项（数）先用 str() 转成文字。
            The words of the command line, in order, e.g. ["--repeats", "4", "--out",
            "my results"]; an item that is not a string (a number) is converted with str() first.

    返回 / Returns:
        一行命令，例如 "bash in_env.sh python demo2_md_on_off.py --repeats 4 --out 'my results'"。
        One command line, e.g.
        "bash in_env.sh python demo2_md_on_off.py --repeats 4 --out 'my results'".
    """
    return shlex.join(["bash", "in_env.sh", "python", script, *[str(item) for item in options]])


def banner(title_zh: str, title_en: str, nv: NvModule, plat: Plat, simulate: bool) -> None:
    """打印一次运行开头的横幅：标题、软件版本、平台、GPU，以及 CUDA JIT 缓存的设置。
    Print the banner that opens a run: title, software versions, platform, GPU and the CUDA JIT
    cache setting.

    这几行让一份日志自己说清它是在什么条件下跑出来的。模拟运行时再醒目地加三行，声明下面的数字
    都不是 cuPotential 的测量结果。
    These lines make a log say for itself under which conditions it was produced. A simulated run
    adds three conspicuous lines stating that no number below is a cuPotential measurement.

    参数 / Args:
        title_zh: 标题（中文）。 / The title (Chinese).
        title_en: 标题（英文）。 / The title (English).
        nv: 插件模块或只跑 OFF 时的占位对象；只用来取版本号。
            The plugin module or the stand-in of an OFF-only run; used for the version only.
        plat: pick_platform 的结果。 / The result of pick_platform.
        simulate: 本次运行是否使用模拟器。 / Whether this run uses the simulator.

    副作用 / Side effects:
        打印到 stdout；调用一次 nvidia-smi。 / Prints to stdout; calls nvidia-smi once.
    """
    gpu = gpu_info(smi_index(plat))
    print("=" * 96)
    say(title_zh, title_en)
    print(
        "  OpenMM %s | plugin %s | platform %s (%s) | GPU: %s"
        % (
            mm.__version__,
            plugin_version(nv),
            plat.name,
            plat.precision,
            ("%s, driver %s, %.0f MiB" % (gpu["name"], gpu["driver"], gpu["memory_total_mib"] or 0))
            if gpu
            else "no NVIDIA GPU found",
        )
    )
    # 本项目关着缓存运行 ON（见 ensure_runtime_environment），所以每次都把这个设置打印出来。
    # This project runs ON with the cache disabled (see ensure_runtime_environment), so the
    # setting is printed every time.
    cache = os.environ.get("CUDA_CACHE_DISABLE")
    if cache == "1":
        line = "  CUDA JIT cache: disabled (CUDA_CACHE_DISABLE=1) / CUDA JIT 磁盘缓存：已关闭"
    else:
        line = (
            "  CUDA JIT cache: ENABLED (CUDA_CACHE_DISABLE=%s); this project runs ON with the "
            "cache disabled (an ON Context may abort with 'free(): invalid pointer'), see "
            "cupo_common.ensure_runtime_environment / CUDA JIT 磁盘缓存：开启；本项目关着它运行 ON"
            "（创建 ON 的 Context 时进程可能中止）" % cache
        )
    if is_wsl():
        line += " | WSL: the driver shown is the Windows driver / 上面的驱动版本是 Windows 驱动的"
    print(line)
    if simulate:
        print(
            "  !! SIMULATED RUN: the 'ON' arm is stock OpenMM behind the plugin's API. No number below"
        )
        print("  !! (speed, energy / force comparison, GPU memory) is a cuPotential measurement.")
        print(
            "  !! 模拟运行：ON 这一路其实是原版 OpenMM，下面的任何数字（速度、能量/力对比、显存）都不是 cuPotential 的实测结果。"
        )
    print("=" * 96)
