#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
check_env.py -- 运行 demo 之前先体检一遍环境 / check the environment before running the demos
==============================================================================================

[中文]
用途
    回答一个问题：这台机器现在能不能做"真实的 ON/OFF 对比"？OFF 是原版 OpenMM，ON 是 NVIDIA
    cuPotential 的 OpenMM 插件 nv_openmm_plugin。脚本逐项检查，每项打印 PASS / WARN / FAIL
    （NOTE 只是说明，不算问题），最后说三个 demo 各自能不能跑。结论不是看版本号得出的，而是
    "真的做一遍"：真的创建 CUDA Context，真的用插件算一个小水盒子，再和原版比较能量和力。

运行
    bash in_env.sh python check_env.py    推荐。不需要先激活环境，从哪个目录启动都可以
    python check_env.py                   在已激活的 conda 环境 cupotential 里
    Cursor 任务                           "cuPotential: check environment"（两种打开方式都能用）
    Cursor 运行配置                       "cuPotential: check_env.py (environment check)"
                                          （只在 Cursor 连到 WSL 时能用，见 .vscode/launch.json）
    Windows PowerShell
        wsl.exe --cd <本目录> -- bash in_env.sh python check_env.py
    没有命令行选项。run_all.sh 的第 0 步和 setup_env.sh 的最后一步也调用本脚本。

输入和输出
    读    /proc/version、nvidia-smi 的输出、环境变量 CUDA_CACHE_DISABLE 和
          CUPO_ALLOW_OLD_DRIVER、已安装的 Python 包；项目 data/ 里每个自带数据文件的头两个字节
          （只确认文件在、不是空的、格式标记对得上，不解析内容）。
    写    只写标准输出，每行立即刷新。不写文件，不改动已安装的环境。
    进程  打印第一行之前，把本进程的 stdout 和 stderr 改成 UTF-8（见 ensure_utf8_console）。
          导入 cupo_common 时，它给本进程补上 CUDA_CACHE_DISABLE=1、PYMBAR_DISABLE_JAX=1 和
          缺失的 PATH / AMBERHOME（都只在原来没有设置时才补）。
    GPU   先后创建几个很小的 CUDA Context（见流程图），用完一个释放一个。
    用时  没有单独计过时，所以这里不给数字。

退出码
    0   可以做真实的 ON/OFF 对比：CUDA Context 能创建，并且插件的功能测试通过。
    1   还不能。run_all.sh 看到非 0 就停下，不运行 demo（它的 --simulate 模式除外）。
    退出码只由这两项决定。其余各项的 FAIL（操作系统、glibc、Python 版本、驱动分支、OpenMM
    版本）只打印、只计数。以驱动为例：分支低于 R615 记一条 FAIL，决定退出码的却是随后
    "创建 Context"的实际结果。缺少可选包只影响对应 demo 的
    READY / NOT READY。缺少自带数据（data/），或者 cupo_targets 导入不了，也是这样处理：记一条
    WARN，写明哪个 demo 需要它，那个 demo 记为 NOT READY；退出码不变，因为原版对插件的对比本身
    不依赖这些数据。

本脚本不检查的
  * 测量是否受别的 GPU 任务干扰。本脚本只在创建第一个 Context 之前看一眼，把"GPU 现在空闲 / 有别的
    任务在算 / 判断不了"报告成一条 NOTE：这里不计时，功能测试只看算得对不对，所以它不算失败，
    也不影响退出码。给每一次测量把关的是 demo 自己（cupo_common.wait_for_quiet_gpu，选项
    --wait-quiet-s 和 --max-total-wait-s）。
  * 多 GPU：只报告 nvidia-smi 列出的第 0 块；Context 建在 OpenMM 默认选的设备上。
  * GPU 架构在不在支持列表里（列表见下面"要求"一节）。
  * 性能。功能测试里的 200 步只确认插件能积分，不是计时。
  * 自带数据的内容。这里只看文件在不在、是不是空的、开头的格式标记对不对；每个文件的 SHA-256 列在
    data/PROVENANCE.md 里，本脚本不去核对。真实的蛋白体系插件接不接受，也不在这里试：功能测试用
    的是小水盒子，接不接受由各 demo 自己的预检查回答。

[English]
Purpose
    Answers one question: can this machine run a real ON/OFF comparison right now? OFF is stock
    OpenMM, ON is nv_openmm_plugin, the OpenMM plugin of NVIDIA cuPotential. The script checks one
    item after another and prints PASS / WARN / FAIL for each (NOTE is information, not a
    problem); at the end it says which of the three demos can run. The verdict does not come from
    version numbers but from doing the thing: a CUDA Context is really created, and the plugin
    really evaluates a small water box whose energy and forces are compared with stock OpenMM.

How to run
    bash in_env.sh python check_env.py    recommended: no activation needed, any working directory
    python check_env.py                   inside the activated conda environment cupotential
    Cursor task                           "cuPotential: check environment" (works in both ways of
                                          opening the folder)
    Cursor launch configuration           "cuPotential: check_env.py (environment check)" (only
                                          with Cursor attached to WSL, see .vscode/launch.json)
    Windows PowerShell
        wsl.exe --cd <this folder> -- bash in_env.sh python check_env.py
    There are no command-line options. Step 0 of run_all.sh and the last step of setup_env.sh call
    this script as well.

Inputs and outputs
    reads    /proc/version, the output of nvidia-smi, the environment variables
             CUDA_CACHE_DISABLE and CUPO_ALLOW_OLD_DRIVER, the installed Python packages; the
             first two bytes of every vendored data file under data/ of the project (enough to
             tell that the file is there, is not empty and starts like its format; the content
             is not parsed).
    writes   standard output only, flushed line by line. No file is written and the installed
             environment is not modified.
    process  before the first line is printed, stdout and stderr of this process are switched to
             UTF-8 (see ensure_utf8_console). Importing cupo_common fills in CUDA_CACHE_DISABLE=1,
             PYMBAR_DISABLE_JAX=1 and a missing PATH / AMBERHOME for this process (each only when
             it was not set before).
    GPU      a few very small CUDA Contexts are created one after another (see the flow below);
             each is released before the next one.
    run time not timed on its own, so no number is given here.

Exit status
    0   a real ON/OFF comparison can run: a CUDA Context can be created and the functional test
        of the plugin passes.
    1   not yet. run_all.sh stops on a non-zero status and runs no demo (except in its --simulate
        mode).
    These two results alone decide the exit status. A FAIL of any other item (operating system,
    glibc, Python version, driver branch, OpenMM version) is printed and counted, nothing more.
    The driver is the example: a branch below R615 records a FAIL, but what decides the exit
    status is the real outcome of the Context creation that follows. A missing optional package
    only changes READY / NOT READY of the demo that
    needs it. Missing vendored data (data/), or a cupo_targets that cannot be imported, is
    handled in the same way: a WARN that names the demo which needs it, and NOT READY for that
    demo; the exit status stays as it is, because the stock-against-plugin comparison itself
    does not depend on that data.

Not checked by this script
  * Whether a measurement is disturbed by another GPU job. The script only takes one look before
    its first Context and reports "the GPU is quiet now / another job is computing / could not
    tell" as a NOTE: nothing is timed here and the functional test only asks whether the numbers
    are right, so this is no failure and does not touch the exit status. The demos guard each of
    their own measurements (cupo_common.wait_for_quiet_gpu, options --wait-quiet-s and
    --max-total-wait-s).
  * Several GPUs: only GPU 0 of nvidia-smi is reported, and the Contexts are created on the
    device OpenMM picks by default.
  * Whether the GPU architecture is on the supported list (the list is under "Requirements").
  * Performance. The 200 steps of the functional test only confirm that the plugin integrates;
    they are not a timing.
  * The content of the vendored data. All that is looked at is whether each file is there, is not
    empty and starts like its format; the SHA-256 of every file is listed in data/PROVENANCE.md
    and is not verified here. Whether the plugin takes the real protein systems is not tried here
    either: the functional test uses a small water box, and that question is answered by the
    pre-checks of each demo.

流程 / flow
    main() 自上而下执行；每一步都把自己的状态记进 RESULTS。
    main() runs top to bottom; every step appends its statuses to RESULTS.

    ensure_utf8_console()   stdout / stderr -> UTF-8, before the first line is printed  no GPU
          |
    check_system()          OS, glibc >= 2.38, WSL2 (a note), Python 3.12              no GPU
          |
    check_gpu()             import cupo_common  -> CUDA_CACHE_DISABLE=1 unless already set
          |                 nvidia-smi          -> name, memory, temperature of GPU 0
          |                 check_driver()      -> driver branch >= R615
    check_jit_cache()       report CUDA_CACHE_DISABLE   (no Context exists yet, so it still acts)
          |
    check_quiet_gpu()       a NOTE: is another job computing on the GPU right now?
          |                 (asked before this process creates its first Context)
    check_openmm()          OpenMM 8.4.x, the CUDA platform is listed,
          |                 first CUDA Context: one particle, mixed precision        -> cuda_ok
    check_plugin(cuda_ok)   import nv_openmm_plugin and reach for nv.NonbondedForce
          |                 only when cuda_ok, the functional test:
          |                   build_water_box(3.2)     TIP3P, PME 0.9 nm, hydrogen mass 1.5 amu
          |                   prepare_start()          stock: minimise, 500 steps of 2 fs (NVT)
          |                   make_sim("off") -> E, F  stock OpenMM, single point
          |                   make_sim("on")  -> E, F  plugin, Prolate splitting, same state
          |                   compare E and F, then 200 steps of 4 fs with ON
          |                                                                          -> plugin_ok
    check_optional()        matplotlib, pymbar, openff.toolkit, openmmforcefields,
          |                 openfe >= 1.13, AmberTools                               -> have{}
    check_data()            data/: jacs_set (the eight targets), water_100k, tyk2_rbfe,
          |                 tyk2_openfe_benchmarks -- every file there, not empty,
          |                 .gz / .npz starting like their format              no GPU -> data{}
    check_targets()         import cupo_targets; its DATA_DIR and JACS_TARGETS against the
          |                 directory and the eight names checked above; what
          |                 available_targets() lists                          no GPU -> targets
    main()                  counts per status; READY / NOT READY for demo1, demo2, demo3 (with
                            their default settings); exit status 0 when cuda_ok and plugin_ok,
                            otherwise 1

要求 / requirements（cuPotential OpenMM 插件 v0.3.5 / of the cuPotential OpenMM plugin v0.3.5）

[中文] 每一条都注明依据：
    [文档]  上游安装页 https://docs.nvidia.com/cuda/cupotential/install 和 PyPI 的说法（搭建本项目
            时读到的；本脚本不联网核对）
    [上游]  在 cuPotential 仓库 v0.3.5 的文件里能看到（路径相对于仓库根目录；本项目的 upstream/
            是它的只读副本）
    [本项目]  本项目开发和测试时用的配置（2026-11-25 和 26 日）：Windows 11 + WSL2 Ubuntu
            24.04，RTX 5000 Ada 笔记本 GPU（16 GB），CPU i9-13950HX，conda 环境 cupotential。
            这里只写用了什么，不写软件在上面表现如何
  * 平台  [文档] Linux x86-64。
          [上游] 发布的 wheel 是 nv_openmm_plugin-0.3.5-cp312-cp312-manylinux_2_38_x86_64.whl
          （plugins/openmm/docs/commands.md）：只有 Python 3.12 的，glibc 要 >= 2.38。
          [本项目] Ubuntu 24.04 的 glibc 是 2.39，满足；Ubuntu 22.04 的 glibc 是 2.35，不满足。
  * 软件  [文档] Python 3.12；OpenMM 8.4.x（带 CUDA 平台）；CUDA 13.4 运行库。
          [上游] conda 配方要求 openmm >=8.4,<8.5.0a0（plugins/openmm/recipe/meta.yaml）。
          [本项目] 环境里装的是 python 3.12.16 + openmm 8.4.0 + cuda-nvrtc 13.4.92 +
          nv-openmm-plugin 0.3.5。
  * 驱动  [文档] NVIDIA 驱动 R615 或更新。
          更旧的驱动载入不了 CUDA 13.4 的 NVRTC 生成的 PTX；创建 CUDA Context 时的错误是
          CUDA_ERROR_UNSUPPORTED_PTX_VERSION（CUDA Driver API 文档对它的解释：PTX 由比驱动所
          支持的更新的编译器生成）。WSL2 用的是 Windows 一侧的驱动：要升级的是 Windows 的
          NVIDIA 驱动，然后执行 wsl --shutdown。所以这里低于 R615 是 FAIL，不是警告。
  * 架构  [文档] GPU 架构 SM 75、80、86、89、90、100、103 或 120。
          [上游] 随发行版提供的 CUDA 13 目标文件含 compute_{75,80,86,89,90,100,103,120} 的
          NVVM IR（docs/ltoir.md）。RTX 5000 Ada 是 SM 89，在列表里。本脚本不单独检查架构。
  * WSL2  [文档] 没有提到 Windows / WSL2。[上游] 仓库里的 Markdown 文档也没有提到 WSL。
          [本项目] WSL2 就是本项目开发和测试用的环境，所以 WSL2 那一行只是说明，不是警告。
          功能测试在你的机器上结果如何，由本脚本运行时打印。
  * 缓存  [本项目] 本项目一律关掉驱动的 JIT 磁盘缓存来运行插件（CUDA_CACHE_DISABLE=1，由
          cupo_common 在导入时设置，已有的设置不覆盖）：请保持这个设置，本脚本会报告它。关掉
          以后每个 Context 都重新编译内核。
          [上游] 仓库里没有提到这个缓存。它的 run_docker 每次都用 --rm 和 HOME=/tmp/home 启动
          容器，也就是每次都从空的缓存开始。

[English] Every line names its evidence:
    [docs]      what upstream's install page (URL above) and PyPI say, as read when this project
                was set up; this script does not go online to confirm it
    [upstream]  visible in a file of the cuPotential repository at v0.3.5 (paths are relative to
                the repository root; upstream/ in this project is a read-only copy of it)
    [project]   the configuration this project was developed and tested on (2026-11-25 and 26):
                Windows 11 + WSL2 Ubuntu 24.04, RTX 5000 Ada laptop GPU (16 GB), CPU i9-13950HX,
                conda environment cupotential. It says what was used, not how the software
                behaved there
  * platform  [docs] Linux x86-64.
              [upstream] The released wheel is
              nv_openmm_plugin-0.3.5-cp312-cp312-manylinux_2_38_x86_64.whl
              (plugins/openmm/docs/commands.md): Python 3.12 only, glibc >= 2.38.
              [project] Ubuntu 24.04 has glibc 2.39 and qualifies; Ubuntu 22.04 has glibc 2.35
              and does not.
  * software  [docs] Python 3.12; OpenMM 8.4.x with its CUDA platform; the CUDA 13.4 runtime.
              [upstream] The conda recipe requires openmm >=8.4,<8.5.0a0
              (plugins/openmm/recipe/meta.yaml).
              [project] The environment holds python 3.12.16 + openmm 8.4.0 + cuda-nvrtc
              13.4.92 + nv-openmm-plugin 0.3.5.
  * driver    [docs] NVIDIA driver R615 or newer.
              An older driver cannot load the PTX that the NVRTC of CUDA 13.4 writes; the error
              when a CUDA Context is created is CUDA_ERROR_UNSUPPORTED_PTX_VERSION (which the
              CUDA Driver API documentation explains as PTX generated by a compiler newer than
              the driver supports). WSL2 runs on the WINDOWS driver: update the Windows NVIDIA
              driver, then run wsl --shutdown. Hence a driver below R615 is a FAIL here, not a
              warning.
  * GPU       [docs] GPU architecture SM 75, 80, 86, 89, 90, 100, 103 or 120.
              [upstream] The shipped CUDA 13 object files contain NVVM IR for
              compute_{75,80,86,89,90,100,103,120} (docs/ltoir.md). The RTX 5000 Ada is SM 89,
              which is on the list. This script does not check the architecture itself.
  * WSL2      [docs] Windows and WSL2 are not mentioned. [upstream] The Markdown files of the
              repository do not mention WSL either.
              [project] WSL2 is the environment this project was developed and tested in, hence
              the WSL2 line is a note only, not a warning. What the functional test finds on
              your machine is printed by this script when it runs.
  * cache     [project] This project runs the plugin with the driver's JIT disk cache off
              throughout (CUDA_CACHE_DISABLE=1, set by cupo_common at import; a value that is
              set already is not overridden): leave it that way; this script reports it. Every
              Context then compiles its kernels afresh.
              [upstream] The repository does not mention this cache. Its run_docker starts every
              container with --rm and HOME=/tmp/home, i.e. with an empty cache each time.
"""

from __future__ import annotations

import importlib
import math
import os
import platform
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

# 本文件所在的目录，也就是项目目录；main() 用它保证 cupo_common 能被导入。
# The directory of this file, i.e. the project directory; main() uses it to make cupo_common
# importable.
HERE = Path(__file__).resolve().parent

# 项目自带数据的目录。路径由本脚本自己拼，不向 cupo_targets 要：cupo_targets 导入不了的时候，
# "数据在不在"这个问题仍然要答得出来。
# The directory of the vendored data. This script builds the path itself and does not ask
# cupo_targets for it: whether the data is there has to be answerable even when cupo_targets
# cannot be imported.
DATA_DIR = HERE / "data"

# JACS / FEP+ 基准集的八个蛋白，按原子数从小到大（mcl1 20,303 个原子，cdk2 96,009 个）。每个蛋白
# 的溶剂化结构在 data/jacs_set/<名字>/solvated.pdb.gz。cupo_targets.JACS_TARGETS 是同一组名字；
# check_targets() 核对两边是否一致，改名字时两处要一起改。
# The eight proteins of the JACS / FEP+ benchmark set, ordered by atom count (mcl1 20,303 atoms,
# cdk2 96,009). The solvated structure of each is data/jacs_set/<name>/solvated.pdb.gz.
# cupo_targets.JACS_TARGETS holds the same names; check_targets() verifies that the two agree, and
# a renaming has to be made in both places.
JACS_TARGET_NAMES = ("mcl1", "thrombin", "tyk2", "ptp1b", "jnk1", "p38", "bace", "cdk2")

# 靠文件开头的两个字节认格式：gzip 是 1f 8b，.npz 是 zip 压缩包（"PK"）。目的只有一个：发现"文件
# 在，却已经不是原来那个文件"的情况（例如被当成文本改过换行符）。其他扩展名的文件只看在不在、
# 是不是空的。
# A format is recognised by the first two bytes of the file: 1f 8b for gzip, "PK" for .npz (a zip
# archive). The one purpose is to notice a file that is there but is no longer the file it was
# (one whose line endings were rewritten as if it were text, for instance). Files with any other
# extension are only checked for being there and not empty.
DATA_MAGIC = {".gz": b"\x1f\x8b", ".npz": b"PK"}


class VendoredData(NamedTuple):
    """data/ 下的一组自带数据：在哪个文件夹、必须有哪些文件、是什么、谁需要它。
    One set of vendored data under data/: its folder, the files it must hold, what it is and who
    needs it.

    folder      data/ 下的文件夹名，也是 check_data() 返回的字典里的键。
                The folder name under data/, also the key in the dict check_data() returns.
    files       必须有的文件，路径相对于该文件夹。
                The files that must be there, relative to that folder.
    what_zh, what_en        这组数据是什么（中文 / 英文），写进 PASS 和 WARN 两种行。
                            What the data is (Chinese / English), for the PASS and the WARN line.
    needed_zh, needed_en    哪个 demo 的默认设置需要它（中文 / 英文），写进 WARN 行。
                            Which demo needs it with its default settings (Chinese / English),
                            for the WARN line.
    """

    folder: str
    files: tuple[str, ...]
    what_zh: str
    what_en: str
    needed_zh: str
    needed_en: str


# 三个 demo 的默认设置要用到的自带数据。来历：前两组和 tyk2_rbfe 取自 cuPotential 的源码
# （v0.3.5），tyk2_openfe_benchmarks 取自 openfe-benchmarks；每个文件夹是什么、从哪里来、许可证和
# SHA-256，见 data/README.md 和 data/PROVENANCE.md。
# The vendored data the default settings of the three demos use. Origin: the first two sets and
# tyk2_rbfe come from the cuPotential source (v0.3.5), tyk2_openfe_benchmarks from
# openfe-benchmarks; what each folder is, where it comes from, its licence and the SHA-256 of its
# files are in data/README.md and data/PROVENANCE.md.
VENDORED_DATA = (
    VendoredData(
        folder="jacs_set",
        files=tuple(f"{name}/solvated.pdb.gz" for name in JACS_TARGET_NAMES),
        what_zh="JACS / FEP+ 基准集的八个已溶剂化的蛋白",
        what_en="the eight solvated proteins of the JACS / FEP+ benchmark set",
        needed_zh="demo1 的默认体系 tyk2，以及 demo2 默认的体系列表（八个都在里面）",
        needed_en="the default system of demo1, tyk2, and the default system list of demo2 (all "
        "eight are on it)",
    ),
    VendoredData(
        folder="water_100k",
        files=("solvated.pdb.gz",),
        what_zh="10 万原子的水盒子",
        what_en="the 100k-atom water box",
        needed_zh="demo2 默认的体系列表",
        needed_en="the default system list of demo2",
    ),
    VendoredData(
        folder="tyk2_rbfe",
        files=("system.xml.gz", "positions.npz", "manifest.upstream.json"),
        what_zh="现成的 TYK2 相对结合自由能体系，蛋白加杂化配体 ejm_31 -> ejm_42",
        what_en="the frozen TYK2 relative-binding FEP system, the protein with the hybrid ligand "
        "ejm_31 -> ejm_42",
        needed_zh="demo3 默认的边 TYK2 的复合物那条腿",
        needed_en="the complex leg of TYK2, the default edge of demo3",
    ),
    VendoredData(
        folder="tyk2_openfe_benchmarks",
        files=("protein.pdb", "ligands_antechamber_am1bcc.sdf"),
        what_zh="openfe-benchmarks 的 TYK2 蛋白和配体，配体带电荷和实验结合自由能",
        what_en="the TYK2 protein and ligands of openfe-benchmarks, the ligands with their charges "
        "and experimental binding free energies",
        needed_zh="demo3 默认的边 TYK2 的溶剂那条腿和结合自由能汇总",
        needed_en="the solvent leg and the binding summary of TYK2, the default edge of demo3",
    ),
)

# 驱动分支（版本号的第一段，例如 621.40 的 621）低于这个数就是 FAIL。615 这个界限取自 [文档]
# （见文件开头"驱动"一条）；本项目没有逐个分支去试。
# setup_env.sh 里的 MIN_DRIVER 是同一个数，改动时要一起改。
# A driver branch (the first part of the version, 621 of 621.40) below this number is a FAIL. The
# boundary 615 is the one given by [docs] (see "driver" at the top of the file); this project did
# not try the branches one by one. MIN_DRIVER in setup_env.sh is the same number: change both
# together.
MIN_DRIVER_BRANCH = 615

# 功能测试的上限，都是无量纲的相对值（定义见 cupo_common.compare_energy_forces）。这是本脚本自己定的
# 界限，不是上游给的，有意取得宽松：只用来发现"力算错了"这一类问题（本脚本每次运行都把算出来的
# 两个值打印在功能测试那一行）。功能测试里 ON 用的是插件默认的 Prolate 分裂。要看 ON 和 OFF
# 在你的机器上到底差多少，请看你自己的 demo2 / demo3 结果里逐体系、逐 lambda 的数字，不要看这
# 两个界限。
# Limits of the functional test, both dimensionless relative values (defined in
# cupo_common.compare_energy_forces). They are this script's own bounds, not upstream's, and
# deliberately loose: their one purpose is to catch a force that is plainly wrong (the script
# prints the two values it computed in the line of the functional test on every run). The
# functional test runs ON with the plugin's default Prolate splitting. For how far ON and OFF
# really are apart on your machine, read the per-system and per-lambda numbers in the results of
# your own demo2 / demo3, not these bounds.
MAX_REL_ENERGY_DIFF = 1e-3
MAX_REL_FORCE_RMSE = 1e-2

# 不需要先激活环境的启动方式；所有提示都用它，免得用户用错解释器。
# The launcher that needs no activation; every hint names it, so that nobody picks the wrong python.
LAUNCH = "bash in_env.sh python"

# 每条检查的状态（"PASS" / "WARN" / "FAIL" / "NOTE"），按打印顺序；只由 record() 追加，
# main() 结尾数一遍。
# The status of every check ("PASS" / "WARN" / "FAIL" / "NOTE") in print order; appended by
# record() only and counted once at the end of main().
RESULTS: list[str] = []


def ensure_utf8_console() -> None:
    """把 sys.stdout 和 sys.stderr 改成 UTF-8（errors="replace"）；改不了就保持原样，从不抛异常。
    Switch sys.stdout and sys.stderr to UTF-8 (errors="replace"); a stream that cannot be switched
    is left as it is, and nothing is ever raised.

    为什么需要：本项目的输出都是中英双语。在 Windows 的控制台编码（例如 cp1252）下，打印第一个
    汉字就会让 Python 以 UnicodeEncodeError 结束，用户连"请经由 WSL 运行"这条提示都
    看不到。errors="replace" 再兜一层底：编码不了的字符显示成 "?"，而不是让程序停下。
    Why: all output of this project is bilingual. Under a Windows console encoding (cp1252, for
    example) the first Chinese character printed ends Python with a UnicodeEncodeError, and the
    user never gets to read the one useful hint, "run it through WSL".
    errors="replace" is the second safety net: a character that cannot be encoded shows as "?"
    instead of stopping the program.

    为什么在这里再写一遍：cupo_common 在导入时做同一件事（它的 ensure_utf8_console），但本脚本在
    导入 cupo_common 之前就要打印，而且 cupo_common 导入不了（解释器不对，没有 numpy / OpenMM）
    正是本脚本要报告的情况之一。
    Why it is written out here once more: cupo_common does the same at import (its own
    ensure_utf8_console), but this script prints before it imports cupo_common, and a cupo_common
    that cannot be imported (the wrong interpreter, without numpy / OpenMM) is one of the very
    cases this script has to report.

    副作用：只改这两个流的编码和出错处理方式；已经打印出去的内容不受影响。
    Side effect: only the encoding and the error handling of the two streams change; what has
    been printed already is not affected.
    """
    for stream in (sys.stdout, sys.stderr):
        # 被别的程序换掉的流（pytest 的捕获、io.StringIO）可能没有 reconfigure，或者不让改编码：
        # 这不是本脚本要报告的问题，所以任何失败都忽略。
        # A stream replaced by another program (pytest's capture, an io.StringIO) may have no
        # reconfigure or refuse a new encoding: that is not for this script to report, hence
        # every failure is ignored.
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def emit(text: str = "") -> None:
    """立即打印一行（flush）。/ Print one line and flush at once.

    为什么要 flush：stdout 不是终端时（被别的程序捕获、接了管道、重定向到文件）Python 用块缓冲；
    原生代码一旦 abort()，进程直接被杀，缓冲区里的报告就全丢了。
    Why flush: whenever stdout is not a terminal (captured by another program, piped, redirected to
    a file) Python block-buffers it; if native code calls abort() the process dies at once and
    the buffered report is lost.
    """
    print(text, flush=True)


def record(status: str, zh: str, en: str) -> None:
    """打印一条双语的检查结果，并把状态记入 RESULTS。
    Print one check as a bilingual pair of lines and append its status to RESULTS.

    status  四种之一 / one of four:
            "PASS"  要求满足 / the requirement is met
            "WARN"  可以继续，但有需要知道的事（缺可选包、版本号读不懂、缓存没有关……）
                    the run can go on, but there is something to know (an optional package is
                    missing, a version cannot be parsed, the cache is not switched off, ...)
            "FAIL"  要求不满足 / the requirement is not met
            "NOTE"  纯说明，不是问题 / information only, not a problem
    zh, en  同一句话的中文和英文，各占一行；英文行缩进 7 格，和中文对齐。
            The same sentence in Chinese and in English, one line each; the English line is
            indented by 7 spaces to line up with the Chinese one.

    状态不决定流程：它只进入结尾的计数。退出码由 main() 按 check_openmm() 和 check_plugin() 的
    返回值决定。
    The status steers nothing: it only feeds the counts at the end. main() derives the exit status
    from the return values of check_openmm() and check_plugin().
    """
    RESULTS.append(status)
    emit(f"[{status}] {zh}\n       {en}")


def version_tuple(text: object) -> tuple[int, ...]:
    """把 "8.4.0" / "621.40" / "2.39" 变成整数元组，例如 (8, 4, 0)，用来比较版本的先后。
    Turn "8.4.0" / "621.40" / "2.39" into a tuple of ints such as (8, 4, 0), for ordering versions.

    text 先用 str() 转成字符串，按 "." 分段；每段只取其中的数字，遇到第一个不含数字的段就停
    （"1.13.0.dev" -> (1, 13, 0)）。一个数字都读不出来时返回空元组，调用方要自己处理这种情况。
    局限：段内的非数字字符是直接丢掉的，"39-0ubuntu8" 会读成 3908。本脚本传进来的都是纯数字加点
    的版本号（OpenMM、openfe 的 __version__，nvidia-smi 的 driver_version，platform.libc_ver()）。
    text goes through str() and is split at "."; of each part only the digits are kept, and the
    first part without a digit ends the tuple ("1.13.0.dev" -> (1, 13, 0)). When no number can be
    read the tuple is empty, which the caller has to handle.
    Limitation: non-digit characters inside a part are simply dropped, so "39-0ubuntu8" reads as
    3908. Every version passed in by this script is plain digits and dots (__version__ of OpenMM
    and openfe, driver_version of nvidia-smi, platform.libc_ver()).
    """
    out: list[int] = []
    for part in str(text).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def check_system() -> None:
    """检查操作系统（Linux x86-64）、glibc（>= 2.38）、是否 WSL2、Python 版本（3.12）。
    Check the operating system (Linux x86-64), glibc (>= 2.38), WSL2 and the Python version
    (3.12).

    不用 GPU，不返回值，只通过 record() 打印并记状态。glibc 那一行只在 C 库确实是 glibc 时出现；
    WSL2 那一行是 NOTE，只在 /proc/version 里有 "microsoft" 时出现。
    No GPU is used and nothing is returned; the results go through record(). The glibc line
    appears only when the C library really is glibc; the WSL2 line is a NOTE and appears only when
    /proc/version contains "microsoft".
    """
    system, machine = platform.system(), platform.machine()
    if system == "Linux" and machine in ("x86_64", "AMD64"):
        record("PASS", "操作系统：Linux x86-64", "operating system: Linux x86-64")
    else:
        record(
            "FAIL",
            f"操作系统是 {system} {machine}；cuPotential 只支持 Linux x86-64。Windows 上请经由 WSL2 运行："
            f'Cursor 任务 "cuPotential: check environment"，或 '
            f'wsl.exe --cd "<本目录>" -- {LAUNCH} check_env.py',
            f"the operating system is {system} {machine}; cuPotential supports Linux x86-64 only. On "
            f'Windows run it through WSL2: the Cursor task "cuPotential: check environment", or '
            f'wsl.exe --cd "<this folder>" -- {LAUNCH} check_env.py',
        )
    libc, libc_version = platform.libc_ver()
    if libc == "glibc":
        ok = version_tuple(libc_version) >= (2, 38)
        record(
            "PASS" if ok else "FAIL",
            f"glibc {libc_version}（pip wheel 的标签是 manylinux_2_38，需要 >= 2.38）",
            f"glibc {libc_version} (the pip wheel is tagged manylinux_2_38 and needs >= 2.38)",
        )
    try:
        is_wsl = "microsoft" in Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        # 没有 /proc/version（不是 Linux）：前面已经记了 FAIL，这里只当作"不是 WSL"。
        # No /proc/version (not Linux): the FAIL is recorded above; here it just means "not WSL".
        is_wsl = False
    if is_wsl:
        # 只是说明：WSL2 就是本项目开发和测试用的环境，所以这一行是 NOTE，不是警告。
        # A note only: WSL2 is the environment this project was developed and tested in, so the
        # line is a NOTE, not a warning.
        record(
            "NOTE",
            "WSL2：本项目就是在 WSL2 上开发和测试的。上游文档没有提到 WSL2；"
            "这里的 GPU 驱动就是 Windows 一侧的驱动",
            "WSL2: this project was developed and tested on WSL2. The upstream "
            "documentation does not mention WSL2; the GPU driver here is the Windows driver",
        )
    ok = sys.version_info[:2] == (3, 12)
    record(
        "PASS" if ok else "FAIL",
        f"Python {platform.python_version()}（插件的 wheel 只有 cp312）：{sys.executable}",
        f"Python {platform.python_version()} (the plugin wheel exists for cp312 only): "
        f"{sys.executable}",
    )


def import_common() -> ModuleType | None:
    """导入并返回 cupo_common；导入不了就记一条 FAIL 并返回 None。
    Import and return cupo_common; records a FAIL and returns None when it cannot be imported.

    cupo_common 需要 numpy 和 OpenMM，所以导入失败几乎总是说明用错了解释器（不是 conda 环境
    cupotential 的 python），FAIL 的文字就是按这个情况写的。
    cupo_common needs numpy and OpenMM, so a failed import nearly always means the wrong
    interpreter (not the python of the conda environment cupotential); the FAIL text is written
    for that case.

    副作用（来自 cupo_common 的导入）：它在导入时给本进程设置 CUDA_CACHE_DISABLE=1 和
    PYMBAR_DISABLE_JAX=1，并补上缺失的 PATH / AMBERHOME，都只在变量原来没有设置时才动。所以必须
    在本进程第一个 CUDA Context 之前、也在导入 pymbar / openfe 之前导入它；main() 里的顺序保证了
    这一点。
    Side effect (of importing cupo_common): at import it sets CUDA_CACHE_DISABLE=1 and
    PYMBAR_DISABLE_JAX=1 for this process and fills in a missing PATH / AMBERHOME, each only when
    the variable was not set before. It therefore has to be imported before the first CUDA Context
    of this process and before pymbar / openfe; the order in main() guarantees that.
    """
    try:
        return importlib.import_module("cupo_common")
    except ImportError as err:
        record(
            "FAIL",
            f"当前的 Python（{sys.executable}）导入不了 numpy / OpenMM（{err}）：看来它不是 conda 环境 "
            f"cupotential。请这样启动：{LAUNCH} check_env.py（环境还没建好就先运行 bash setup_env.sh）",
            f"this Python ({sys.executable}) cannot import numpy / OpenMM ({err}): it does not look like "
            f"the conda environment cupotential. Start it as: {LAUNCH} check_env.py (no environment "
            f"yet: run bash setup_env.sh first)",
        )
        return None


def check_driver(driver: str) -> bool:
    """检查驱动分支是否 >= R615（MIN_DRIVER_BRANCH）；只有记了 PASS 才返回 True。
    Check that the driver branch is >= R615 (MIN_DRIVER_BRANCH); True only when a PASS was
    recorded.

    driver  nvidia-smi 报告的 driver_version，例如 "621.40"；分支是它的第一段（621）。WSL2 下这是
            Windows 一侧驱动的版本。
            driver_version as nvidia-smi reports it, e.g. "621.40"; the branch is its first part
            (621). Under WSL2 this is the version of the Windows driver.
    返回 False 的三种情况 / the three ways to return False:
      * 版本号读不懂 -> WARN / the version cannot be parsed -> WARN
      * 低于 R615 但设置了 CUPO_ALLOW_OLD_DRIVER=1 -> WARN，交给后面"创建 Context"的检查裁决
        below R615 with CUPO_ALLOW_OLD_DRIVER=1 set -> WARN; the Context check that follows decides
      * 低于 R615 -> FAIL，并给出修复办法 / below R615 -> FAIL, with the fix
    调用它的 check_gpu() 只要它打印的那一行，不使用返回值。
    check_gpu(), its caller, wants the printed line only and does not use the return value.
    """
    branch = version_tuple(driver)[:1]
    if not branch:
        record(
            "WARN",
            f"看不懂驱动版本 {driver!r}，无法判断是否满足 R{MIN_DRIVER_BRANCH}",
            f"the driver version {driver!r} could not be parsed, so R{MIN_DRIVER_BRANCH} cannot be "
            f"checked",
        )
        return False
    if branch[0] >= MIN_DRIVER_BRANCH:
        record(
            "PASS",
            f"驱动 {driver}（需要 R{MIN_DRIVER_BRANCH} 或更新，对应 CUDA 13.4）",
            f"driver {driver} (R{MIN_DRIVER_BRANCH} or newer is needed for CUDA 13.4)",
        )
        return True
    if os.environ.get("CUPO_ALLOW_OLD_DRIVER") == "1":
        # 和 setup_env.sh 用同一个开关：原生 Linux 装了 cuda-compat-13-4 的情况。本机没有测过这条路，
        # 所以只给 WARN，由下面"创建 Context"的检查说了算。
        # The same switch as in setup_env.sh: native Linux with cuda-compat-13-4. That path was not
        # tested on this machine, hence a WARN; the Context check below decides.
        record(
            "WARN",
            f"驱动 {driver} 低于 R{MIN_DRIVER_BRANCH}，但设置了 CUPO_ALLOW_OLD_DRIVER=1"
            "（原生 Linux + cuda-compat-13-4；本机未测试）：以下面创建 Context 的结果为准",
            f"driver {driver} is below R{MIN_DRIVER_BRANCH}, but CUPO_ALLOW_OLD_DRIVER=1 is set (native "
            "Linux with cuda-compat-13-4; not tested on this machine): the Context check below decides",
        )
        return False
    record(
        "FAIL",
        f"驱动 {driver} 低于 R{MIN_DRIVER_BRANCH}：CUDA 13.4 的 NVRTC 生成的 PTX 会被它拒绝，创建 CUDA "
        "Context 时报 CUDA_ERROR_UNSUPPORTED_PTX_VERSION。"
        f"修复：把 NVIDIA 驱动升级到 R{MIN_DRIVER_BRANCH} 或更新。WSL2 用的是 Windows 一侧的驱动 —— 升级 "
        "Windows 的 NVIDIA 驱动，在 PowerShell 里执行 wsl --shutdown，再重新进入 WSL",
        f"driver {driver} is below R{MIN_DRIVER_BRANCH}: it rejects the PTX written by the NVRTC of "
        "CUDA 13.4, and creating a CUDA Context fails with CUDA_ERROR_UNSUPPORTED_PTX_VERSION. "
        f"Fix: update the NVIDIA driver to R{MIN_DRIVER_BRANCH} or newer. WSL2 runs on the WINDOWS "
        "driver -- update the Windows NVIDIA driver, run wsl --shutdown in PowerShell and come back",
    )
    return False


def check_gpu() -> dict[str, Any] | None:
    """检查有没有 NVIDIA GPU、驱动分支和空闲显存；返回 cupo_common.gpu_info() 的字典。
    Check for an NVIDIA GPU, the driver branch and the free memory; returns the dict of
    cupo_common.gpu_info().

    返回的键 / keys returned:
        name               GPU 型号 / the GPU model
        driver             驱动版本字符串 / the driver version string
        memory_total_mib   显存总量 (MiB) / total memory (MiB)
        memory_used_mib    已用显存 (MiB)，是整块 GPU 上所有进程的用量；WSL2 下还包括 Windows
                           一侧的程序 / memory in use (MiB) by every process on the device; under
                           WSL2 that includes the programs on the Windows side
        temperature_c      温度 (°C) / temperature (deg C)
        后三项在 nvidia-smi 给不出数字时是 None。
        The last three are None when nvidia-smi gives no number.
    导入不了 cupo_common，或 nvidia-smi 查不到 GPU 时返回 None（已记 FAIL）。
    Returns None when cupo_common cannot be imported or nvidia-smi finds no GPU (a FAIL is
    recorded).

    只看 nvidia-smi 列出的第 0 块 GPU。不创建 CUDA Context；副作用是第一次导入 cupo_common（见
    import_common）。
    Only GPU 0 of nvidia-smi is looked at. No CUDA Context is created; the side effect is the
    first import of cupo_common (see import_common).
    """
    cc = import_common()
    if cc is None:
        return None
    info = cc.gpu_info()
    if not info:
        record("FAIL", "找不到 nvidia-smi / NVIDIA GPU", "nvidia-smi / an NVIDIA GPU was not found")
        return None
    total = info["memory_total_mib"] or 0.0
    used = info["memory_used_mib"] or 0.0
    record(
        "PASS",
        f"GPU：{info['name']}，显存 {total:.0f} MiB（已用 {used:.0f} MiB），温度 {info['temperature_c']} C",
        f"GPU: {info['name']}, {total:.0f} MiB memory ({used:.0f} MiB in use), "
        f"{info['temperature_c']} C",
    )
    check_driver(info["driver"])
    # 2000 MiB 是本脚本自己定的提醒线，不是按 demo 的显存用量量出来的；显存读不到（total 为 0）时
    # 不提醒。
    # 2000 MiB is this script's own reminder threshold, not a measured memory need of the demos;
    # no reminder when the memory could not be read (total is 0).
    if total and total - used < 2000:
        record(
            "WARN",
            "空闲显存不足 2 GB：请关掉其他占用 GPU 的程序",
            "less than 2 GB of free GPU memory: close other GPU programs",
        )
    return info


def check_jit_cache() -> bool:
    """报告驱动的 JIT 磁盘缓存在本进程里是否已关闭（CUDA_CACHE_DISABLE=1）；已关闭时返回 True。
    Report whether the driver's JIT disk cache is off for this process (CUDA_CACHE_DISABLE=1);
    True when it is.

    只读环境变量，不改它，也不用 GPU。变量由 cupo_common 在导入时设置；用户事先把它设成了别的值
    时 cupo_common 不会覆盖，这里就记 WARN。
    Only reads the environment variable: nothing is changed and no GPU is used. cupo_common sets
    the variable at import; a value the user set beforehand is not overridden by cupo_common, and
    this function then records a WARN.

    必须在本进程第一个 CUDA Context 之前调用：这个变量只在那之前起作用。关掉缓存的代价是没有
    缓存可用，每次创建 Context 都要把内核重新编译一遍；这段时间不在任何计时区间之内，demo1 和
    demo2 把建一个 Context 的用时记在结果文件的 context_seconds 里。开着缓存能省多少没有
    测过。
    Must be called before the first CUDA Context of the process: the variable acts only before
    that. The price of switching the cache off is that, with no cache to draw on, every Context
    creation compiles its kernels again; that time lies outside every timed section, and demo1
    and demo2 record the time a Context took to build as context_seconds in their results
    files. How much an enabled cache would save was not measured.
    """
    value = os.environ.get("CUDA_CACHE_DISABLE")
    if value == "1":
        record(
            "PASS",
            "CUDA JIT 磁盘缓存已关闭（CUDA_CACHE_DISABLE=1，由 cupo_common 在导入时设置）。"
            "本项目一律在关掉这个缓存的条件下运行插件，请保持这个设置",
            "the CUDA JIT disk cache is off (CUDA_CACHE_DISABLE=1, set by cupo_common at import). "
            "This project runs the plugin with that cache off throughout: leave it that way",
        )
        return True
    record(
        "WARN",
        f"CUDA JIT 磁盘缓存没有关闭（CUDA_CACHE_DISABLE={value!r}）。本项目一律在关掉这个缓存的"
        "条件下运行插件，开着缓存不在本项目支持的用法之内。"
        "请取消对这个变量的设置（cupo_common 会设为 1），或者设为 1",
        f"the CUDA JIT disk cache is NOT off (CUDA_CACHE_DISABLE={value!r}). This project runs the "
        "plugin with that cache off throughout and does not support it switched on. "
        "Unset the variable (cupo_common then sets it to 1) or set it to 1",
    )
    return False


def check_quiet_gpu() -> bool | None:
    """用一条 NOTE 报告此刻 GPU 上有没有别的任务在算；返回 True = 空闲，False = 有，None = 判断不了。
    Report in one NOTE whether another job is computing on the GPU right now; returns True =
    quiet, False = another job is computing, None = could not tell.

    三种结果都只是 NOTE，不改变退出码：本脚本不计时，功能测试只看算得对不对，别的任务不会让它
    算错。这一行的用处是让用户在启动 demo 之前就知道：现在测出来的速度会不会被标记为受干扰。
    All three outcomes are a NOTE and leave the exit status alone: nothing is timed here and the
    functional test only asks whether the numbers are right, which another job cannot change. The
    line is there so that the user knows before starting a demo whether a speed measured now
    would be flagged as disturbed.

    判据是 cupo_common.gpu_quiet_state() 的：隔一小段时间读几次 nvidia-smi 的 utilization.gpu，
    第一次不算，之后只要有一次高于 cupo_common.QUIET_GPU_UTILIZATION_PCT 就算有别的任务。读数的
    次数和间隔是 cupo_common.gpu_foreign_load 的默认值，这次调用就花那么长时间。只看 nvidia-smi
    的第 0 块 GPU，和 check_gpu() 一样。
    The criterion is that of cupo_common.gpu_quiet_state(): a few readings of nvidia-smi's
    utilization.gpu a short pause apart, the first one ignored, and a single later reading above
    cupo_common.QUIET_GPU_UTILIZATION_PCT counts as another job. The number of readings and the
    pause are the defaults of cupo_common.gpu_foreign_load, and this call takes that long. Only
    GPU 0 of nvidia-smi is looked at, as in check_gpu().

    必须在本进程创建第一个 CUDA Context 之前调用（main() 的顺序保证了这一点）：nvidia-smi 的
    利用率是整块 GPU 的，本进程自己用过 GPU 之后，就分不清负载是谁的了。
    Has to be called before this process creates its first CUDA Context (the order in main()
    guarantees it): nvidia-smi's utilisation is device-wide, and once this process has used the
    GPU itself the two loads can no longer be told apart.
    """
    import cupo_common as cc

    def shown(value: object) -> str:
        """一个读数写成整数；不是数时写成 "?"。 / A reading as an integer; "?" when not a number."""
        return f"{value:.0f}" if isinstance(value, (int, float)) else "?"

    limit = cc.QUIET_GPU_UTILIZATION_PCT
    # gpu_quiet_state() 按约定从不抛异常。这里仍然接住一切：体检是 run_all.sh 的闸门，一条纯说明
    # 的失败不该让整套运行停在这里；接住之后按"判断不了"报告，并带上原因。
    # gpu_quiet_state() never raises by contract. Everything is caught here all the same: this
    # check is the gate of run_all.sh, and the failure of a purely informational line must not
    # stop a whole run; what is caught is reported as "could not tell", with the reason.
    try:
        state = cc.gpu_quiet_state()
        quiet, foreign, reason = state["quiet"], state["foreign"] or {}, ""
    except Exception as err:  # noqa: BLE001
        quiet, foreign, reason = None, {}, f"{type(err).__name__}: {err}"
    if quiet is True:
        record(
            "NOTE",
            f"GPU 现在空闲：本进程使用 GPU 之前的几次读数（第一次不算）里，利用率都没有超过 {limit:.0f} %。"
            "demo 在每次测量的前后还会各查一次",
            f"the GPU is quiet right now: no reading taken before this process used the GPU (the "
            f"first one ignored) showed more than {limit:.0f} % utilisation. The demos check again "
            "before and after each of their measurements",
        )
    elif quiet is False:
        utilization = shown(foreign.get("utilization_pct"))
        memory = shown(foreign.get("memory_used_mib"))
        record(
            "NOTE",
            f"GPU 上现在有别的任务在算：利用率最高 {utilization} %（门槛 {limit:.0f} %），已用显存最高 "
            f"{memory} MiB。体检不计时，所以这不算失败。demo 在每次测量前会为此等待（--wait-quiet-s，"
            "一个 demo 进程合计不超过 --max-total-wait-s）；等不到空闲的测量会在结果里标记为受干扰"
            "（disturbed）",
            f"another job is computing on the GPU right now: utilisation up to {utilization} % (limit "
            f"{limit:.0f} %), up to {memory} MiB of memory in use. Nothing is timed by this check, so "
            "this is no failure. Before each measurement a demo waits for the GPU to become quiet "
            "(--wait-quiet-s, and no more than --max-total-wait-s in total per demo process); a "
            "measurement that could not wait it out is flagged as disturbed in the results",
        )
    else:
        detail_zh = f"（{reason}）" if reason else "（nvidia-smi 没有给出读数）"
        detail_en = f" ({reason})" if reason else " (nvidia-smi gave no reading)"
        record(
            "NOTE",
            f"判断不了 GPU 上现在有没有别的任务在算{detail_zh}。demo 遇到这种情况会照常测量，并在结果里"
            "把 disturbed 记为 null（不知道）",
            f"could not tell whether another job is computing on the GPU right now{detail_en}. In "
            "that case a demo measures anyway and records disturbed as null (unknown) in the results",
        )
    return quiet


def check_openmm() -> bool:
    """检查 OpenMM 的版本和 CUDA 平台，并真的创建一个 mixed 精度的 Context；创建成功时返回 True。
    Check the OpenMM version and its CUDA platform and really create a mixed-precision Context;
    True when the Context is created.

    返回值只反映"Context 建没建起来"：OpenMM 版本不是 8.4.x 时记一条 FAIL，但检查继续，返回值
    仍由 Context 决定。这是本进程的第一个 CUDA Context（一个粒子，立即释放）；mixed 是三个 demo
    默认用的精度。驱动太旧的问题在这里现形，错误信息里带 UNSUPPORTED_PTX_VERSION。
    The return value reflects the Context alone: an OpenMM version other than 8.4.x records a FAIL,
    the check goes on, and the Context still decides what is returned. This is the first CUDA
    Context of the process (one particle, released at once); mixed is the default precision of
    the three demos. This is where a driver that is too old shows, with UNSUPPORTED_PTX_VERSION in
    the error text.
    """
    try:
        import openmm as mm
    except ImportError as err:
        record("FAIL", f"没有安装 OpenMM：{err}", f"OpenMM is not installed: {err}")
        return False
    v = version_tuple(mm.__version__)
    record(
        "PASS" if v[:2] == (8, 4) else "FAIL",
        f"OpenMM {mm.__version__}（插件要求 >= 8.4, < 8.5）",
        f"OpenMM {mm.__version__} (the plugin requires >= 8.4, < 8.5)",
    )
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    if "CUDA" not in names:
        failures = "; ".join(mm.Platform.getPluginLoadFailures())
        record(
            "FAIL",
            f"OpenMM 没有 CUDA 平台（现有：{', '.join(names)}）。加载失败信息：{failures or '无'}",
            f"OpenMM has no CUDA platform (found: {', '.join(names)}). Load failures: "
            f"{failures or 'none'}",
        )
        return False
    try:
        system = mm.System()
        system.addParticle(1.0)
        context = mm.Context(
            system,
            mm.VerletIntegrator(0.001),
            mm.Platform.getPlatformByName("CUDA"),
            {"Precision": "mixed"},
        )
        del context
    except Exception as err:  # noqa: BLE001  (OpenMM raises OpenMMException, a plain Exception)
        ptx = "UNSUPPORTED_PTX_VERSION" in str(err)
        record(
            "FAIL",
            f"CUDA 平台创建 Context 失败：{err}"
            + ("（驱动太旧，见上面驱动那一行的修复办法）" if ptx else ""),
            f"creating a Context on the CUDA platform failed: {err}"
            + (" (the driver is too old; see the fix in the driver line above)" if ptx else ""),
        )
        return False
    record(
        "PASS",
        "OpenMM 的 CUDA 平台可以创建 Context（mixed 精度）",
        "the OpenMM CUDA platform creates a Context (mixed precision)",
    )
    return True


def check_plugin(cuda_ok: bool) -> bool:
    """加载插件；cuda_ok 为 True 时再做功能测试。插件能加载且功能测试通过才返回 True。
    Load the plugin and, when cuda_ok is True, run the functional test; True only when the plugin
    loads and the test passes.

    cuda_ok  check_openmm() 的返回值。为 False 时只报告插件能不能加载，然后返回 False：没有 CUDA
             Context 就没法做功能测试。
             The return value of check_openmm(). When False, only the loading of the plugin is
             reported and False is returned: without a CUDA Context there is nothing to test.

    功能测试 / the functional test（都用 cupo_common 的函数 / all through cupo_common）:
      1. 体系：边长 3.2 nm 的 TIP3P 水盒子（PME 截断 0.9 nm，氢质量 1.5 amu）。
         System: a TIP3P water box of 3.2 nm edge (PME with a 0.9 nm cutoff, hydrogen mass
         1.5 amu).
      2. 起点：在原版 OpenMM 上能量最小化，再以 2 fs 步长跑 500 步 NVT（1 ps）。OFF 和 ON 共用它。
         Start: minimised on stock OpenMM, then 500 NVT steps of 2 fs (1 ps). OFF and ON share
         it.
      3. 单点：同一组坐标上取 OFF 和 ON 的势能 (kJ/mol) 与力 (kJ/mol/nm)。ON 用插件默认的 Prolate
         分裂和 nv 积分器。比较两个无量纲的量：
             rel_energy_diff = |E_on - E_off| / max(|E_off|, 1)          上限 MAX_REL_ENERGY_DIFF
             rel_force_rmse  = RMS(|F_on - F_off|) / RMS(|F_off|)        上限 MAX_REL_FORCE_RMSE
         Single point: potential energy (kJ/mol) and forces (kJ/mol/nm) of OFF and of ON at the
         same coordinates. ON uses the plugin's default Prolate splitting and the nv integrator.
         Two dimensionless quantities are compared, as written above, against MAX_REL_ENERGY_DIFF
         and MAX_REL_FORCE_RMSE.
      4. 积分：ON 以 4 fs 步长走 200 步（0.8 ps），之后的势能必须是有限值。
         Integration: 200 steps of 4 fs (0.8 ps) with ON; the potential energy afterwards has to
         be finite.
    rel_energy_diff 和 rel_force_rmse 由本脚本运行时打印在功能测试那一行；它们在你的 GPU 上是
    多少，由你自己的运行回答。
    The script prints rel_energy_diff and rel_force_rmse in the line of the functional test when
    it runs; what they are on your GPU is for your own run to say.

    用 GPU：先后创建四个 CUDA Context —— 选平台时的单粒子探针、起点的平衡、OFF、ON，每一个都在
    下一个之前释放。插件如果 abort()，本函数不会返回，整个进程以信号结束（run_all.sh 会解释
    这个退出码）。
    GPU use: four CUDA Contexts are created one after another -- the one-particle probe of the
    platform selection, the equilibration of the start, OFF and ON -- each released before the
    next. If the plugin calls abort() this function never returns: the whole process ends with a
    signal (run_all.sh explains that exit status).
    """
    try:
        nv = importlib.import_module("nv_openmm_plugin")
        # 上游的 __init__.py 在导入时就尝试加载动态库，但失败了不报错（try: _load() / except
        # Exception: pass）；真正的错误要等第一次取类时才抛出来（__getattr__ 里再调一次 _load()）。
        # 所以这里取一次类，让加载失败在这一行现形，而不是拖到功能测试中途。
        # Upstream's __init__.py tries to load the shared libraries at import but swallows a failure
        # (try: _load() / except Exception: pass); the real error is raised only when a class is
        # first reached (__getattr__ calls _load() again). Reaching for the class here makes a load
        # failure show up on this line rather than in the middle of the functional test.
        nv.NonbondedForce  # noqa: B018
    except Exception as err:  # noqa: BLE001  (the plugin raises plain Exception)
        record(
            "FAIL",
            f"cuPotential 插件 nv_openmm_plugin 无法加载：{type(err).__name__}: {err}"
            "（安装：bash setup_env.sh，或在环境里 pip install nv-openmm-plugin==0.3.5）",
            f"the cuPotential plugin nv_openmm_plugin does not load: {type(err).__name__}: {err} "
            "(install: bash setup_env.sh, or pip install nv-openmm-plugin==0.3.5 inside the "
            "environment)",
        )
        return False
    import cupo_common as cc

    record(
        "PASS",
        f"cuPotential 插件已加载：nv_openmm_plugin {cc.plugin_version(nv)}",
        f"the cuPotential plugin is loaded: nv_openmm_plugin {cc.plugin_version(nv)}",
    )
    if not cuda_ok:
        return False
    # 先说一声再开始：插件如果 abort()，Python 来不及报任何错，这一行就是唯一的线索。
    # Announce before starting: if the plugin calls abort(), Python reports nothing at all and this
    # line is the only clue.
    emit(
        "[....] 功能测试进行中（3.2 nm 水盒子）。进程如果在这里以 free(): invalid pointer 中止，"
        "请看上面 CUDA JIT 缓存那一行\n"
        "       functional test running (3.2 nm water box). If the process aborts here with "
        "free(): invalid pointer, see the CUDA JIT cache line above"
    )
    try:
        plat = cc.pick_platform(False)
        built = cc.build_water_box(3.2)
        start = cc.prepare_start(
            built, built.positions, plat, ensemble="nvt", equil_steps=500, log=None
        )
        off = cc.make_sim(start, "off", plat, nv)
        e_off, f_off = cc.energy_and_forces(off)
        # 先释放 OFF 再创建 ON：同一时刻只有一个 Context 占着显存。
        # Release OFF before ON is created: one Context at a time holds GPU memory.
        off.close()
        on = cc.make_sim(start, "on", plat, nv, log=None)
        e_on, f_on = cc.energy_and_forces(on)
        cmp = cc.compare_energy_forces(e_on, f_on, e_off, f_off)
        on.integrator.step(200)
        e_after = cc.energy_and_forces(on)[0]
        on.close()
    except Exception as err:  # noqa: BLE001  (the plugin raises plain Exception)
        record(
            "FAIL",
            f"功能测试失败：{type(err).__name__}: {err}",
            f"the functional test failed: {type(err).__name__}: {err}",
        )
        return False
    ok = (
        cmp["rel_energy_diff"] < MAX_REL_ENERGY_DIFF
        and cmp["rel_force_rmse"] < MAX_REL_FORCE_RMSE
        and math.isfinite(e_after)
    )
    record(
        "PASS" if ok else "FAIL",
        f"功能测试（3.2 nm 水盒子）：ON 与 OFF 的相对能量差 {cmp['rel_energy_diff']:.1e}"
        f"（上限 {MAX_REL_ENERGY_DIFF:.0e}），相对力 RMSE {cmp['rel_force_rmse']:.1e}"
        f"（上限 {MAX_REL_FORCE_RMSE:.0e}），200 步后能量 {e_after:.0f} kJ/mol",
        f"functional test (3.2 nm water box): ON vs OFF relative energy difference "
        f"{cmp['rel_energy_diff']:.1e} (limit {MAX_REL_ENERGY_DIFF:.0e}), relative force RMSE "
        f"{cmp['rel_force_rmse']:.1e} (limit {MAX_REL_FORCE_RMSE:.0e}), energy after 200 steps "
        f"{e_after:.0f} kJ/mol",
    )
    return ok


def check_optional() -> dict[str, bool]:
    """检查作图、MBAR、小分子力场和 OpenFE 用到的包；返回 {模块名: 是否可用}。
    Check the packages used for figures, MBAR, small-molecule force fields and OpenFE; returns
    {module name: usable}.

    返回的键 / keys returned: "matplotlib", "pymbar", "openff.toolkit", "openmmforcefields",
    "openfe"。"openfe" 装了但版本低于 1.13 时也是 False。
    "openfe" is False as well when it is installed but older than 1.13.

    缺少的包只记 WARN：没有它们，原版对插件的对比本身照样能做，只是用到它们的 demo 跑不了
    （哪个 demo 需要哪个包，由 main() 结尾的 READY / NOT READY 判断）。最后再报告 AmberTools 是否
    可用：它决定配体用 AM1-BCC 电荷还是退回 NAGL / Gasteiger，不影响返回值。
    A missing package is a WARN only: the stock-against-plugin comparison itself does not need
    them, only the demos that use them cannot run (which demo needs which package is decided by
    READY / NOT READY at the end of main()). Finally the availability of AmberTools is reported:
    it decides between AM1-BCC ligand charges and the NAGL / Gasteiger fallback, and it does not
    change the return value.

    不用 GPU。会真的导入这些包；pymbar / openfe 必须在 cupo_common 之后导入（见 import_common）。
    No GPU is used. The packages are really imported; pymbar / openfe have to come after
    cupo_common (see import_common).
    """
    have: dict[str, bool] = {}
    for module, zh, en in (
        ("matplotlib", "作图（demo2 / demo3）", "figures (demo2 / demo3)"),
        ("pymbar", "MBAR 自由能估计（demo3）", "MBAR free energies (demo3)"),
        (
            "openff.toolkit",
            "小分子力场（demo1 / demo2 的苯体系，demo3）",
            "small-molecule force field (the benzene system of demo1 / demo2, and demo3)",
        ),
        ("openmmforcefields", "小分子力场生成器", "small-molecule template generators"),
        ("openfe", "OpenFE（demo3）", "OpenFE (demo3)"),
    ):
        try:
            mod = importlib.import_module(module)
        except Exception as err:  # noqa: BLE001  (a broken install may raise anything)
            have[module] = False
            record("WARN", f"缺少 {module}（{zh}）：{err}", f"{module} is missing ({en}): {err}")
            continue
        have[module] = True
        version = getattr(mod, "__version__", "")
        record("PASS", f"{module} {version}：{zh}", f"{module} {version}: {en}")
    if have.get("openfe"):
        v = version_tuple(importlib.import_module("openfe").__version__)
        if v < (1, 13):
            have["openfe"] = False
            record(
                "WARN",
                "openfe 版本低于 1.13，demo3 需要 >= 1.13",
                "openfe is older than 1.13; demo3 needs >= 1.13",
            )
    if have.get("openff.toolkit"):
        try:
            from openff.toolkit.utils import AmberToolsToolkitWrapper

            if AmberToolsToolkitWrapper.is_available():
                record(
                    "PASS",
                    "AmberTools 可用：配体用 AM1-BCC 电荷",
                    "AmberTools is available: AM1-BCC ligand charges",
                )
            else:
                record(
                    "WARN",
                    "没有 AmberTools：配体电荷改用 NAGL / Gasteiger",
                    "no AmberTools: ligand charges fall back to NAGL / Gasteiger",
                )
        except Exception:  # noqa: BLE001  (an optional probe; its failure is not a finding)
            pass
    return have


def data_file_problem(path: Path) -> tuple[str, str] | None:
    """看一眼一个自带数据文件：没有问题返回 None，否则返回（中文原因, 英文原因）。
    Take one look at a vendored data file: None when nothing is wrong, otherwise (the reason in
    Chinese, the reason in English).

    只读文件开头的两个字节，所以再大的文件也不费时间。依次回答三件事：文件能不能打开；是不是
    空的；扩展名在 DATA_MAGIC 里时（.gz、.npz），开头是不是那种格式的标记。内容对不对不在这里
    判断。不用 GPU，不改动文件。
    Only the first two bytes are read, so the size of the file does not matter. Three questions
    are answered in turn: can the file be opened; is it empty; and, for an extension listed in
    DATA_MAGIC (.gz, .npz), does it start with the marker of that format. Whether the content is
    right is not judged here. No GPU is used and the file is left as it is.
    """
    try:
        with path.open("rb") as handle:
            head = handle.read(2)
    except FileNotFoundError:
        return "不存在", "is missing"
    except OSError as err:
        # 例如没有读权限，或者路径上的某一段是文件而不是目录。
        # No read permission, for instance, or a path component that is a file, not a directory.
        return f"打不开（{type(err).__name__}）", f"cannot be opened ({type(err).__name__})"
    if not head:
        return "是空文件", "is empty"
    magic = DATA_MAGIC.get(path.suffix)
    if magic is not None and head != magic:
        return (
            f"开头不是 {path.suffix} 文件的标记",
            f"does not start like a {path.suffix} file",
        )
    return None


def check_data() -> dict[str, bool]:
    """检查项目自带的数据（data/）齐不齐；返回 {文件夹名: 是否齐全}，另加一项 "jacs_set/tyk2"。
    Check that the vendored data (data/) is complete; returns {folder name: complete}, plus one
    extra entry "jacs_set/tyk2".

    VENDORED_DATA 里的每一组各打印一行：文件都在、都不是空的、格式标记都对得上 -> PASS；否则 WARN，
    列出有问题的文件和原因，并写明哪个 demo 的默认设置需要这组数据。是 WARN 而不是 FAIL，也不影响
    退出码：原版对插件的对比本身不依赖这些数据，受影响的只是用到它的 demo（main() 结尾把那个 demo
    记为 NOT READY）。
    One line is printed for each set of VENDORED_DATA: every file there, none empty, every format
    marker right -> PASS; otherwise WARN, listing the files at fault with the reason and naming
    the demo whose default settings need the set. A WARN and not a FAIL, and the exit status is
    left alone: the stock-against-plugin comparison itself does not depend on this data; only the
    demo that uses it is affected (main() marks that demo NOT READY at the end).

    返回的键 / keys returned:
        "jacs_set", "water_100k", "tyk2_rbfe", "tyk2_openfe_benchmarks"
                         该文件夹里要求的文件全部没有问题时为 True。
                         True when every required file of that folder is fine.
        "jacs_set/tyk2"  单看 data/jacs_set/tyk2/solvated.pdb.gz：demo1 的默认体系只需要这一个，
                         八个里缺了别的不妨碍它。
                         data/jacs_set/tyk2/solvated.pdb.gz on its own: the default system of
                         demo1 needs this one file only, and a gap elsewhere among the eight does
                         not stop it.

    不用 GPU，不导入 cupo_targets，只读每个文件开头的两个字节（见 data_file_problem）。
    No GPU is used and cupo_targets is not imported; only the first two bytes of each file are
    read (see data_file_problem).
    """
    have: dict[str, bool] = {}
    for item in VENDORED_DATA:
        folder = DATA_DIR / item.folder
        problems = [
            (name, problem)
            for name in item.files
            if (problem := data_file_problem(folder / name)) is not None
        ]
        have[item.folder] = not problems
        if not problems:
            record(
                "PASS",
                f"自带数据 data/{item.folder}：{item.what_zh}；要求的文件都在（{len(item.files)} 个）",
                f"vendored data data/{item.folder}: {item.what_en}; every required file is there "
                f"({len(item.files)})",
            )
            continue
        record(
            "WARN",
            f"自带数据 data/{item.folder}（{item.what_zh}）不齐："
            + "；".join(f"{name} {zh}" for name, (zh, _en) in problems)
            + f"。需要它的是 {item.needed_zh}。这些数据随项目一起提供：请从仓库恢复 data/ 目录"
            "（各文件夹的来历见 data/README.md）",
            f"vendored data data/{item.folder} ({item.what_en}) is incomplete: "
            + "; ".join(f"{name} {en}" for name, (_zh, en) in problems)
            + f". It is needed by {item.needed_en}. The data ships with the project: restore the "
            "data/ directory from the repository (data/README.md says where each folder comes "
            "from)",
        )
    have["jacs_set/tyk2"] = (
        data_file_problem(DATA_DIR / "jacs_set" / "tyk2" / "solvated.pdb.gz") is None
    )
    return have


def check_targets() -> list[str] | None:
    """导入 cupo_targets，让它列出靶点；返回它列出的名字，cupo_targets 用不了时返回 None。
    Import cupo_targets and have it list the targets; returns the names it lists, or None when
    cupo_targets cannot be used.

    cupo_targets 是 demo 取真实体系的模块（JACS 靶点、TYK2 的自由能体系和配体）。这里只用它的三样
    东西，不建任何体系，也不读任何数据文件：
        DATA_DIR              它读数据的目录
        JACS_TARGETS          它认的八个 JACS 靶点的名字
        available_targets()   它列出的、能从自带文件建出来的体系名
    cupo_targets is the module the demos get their real systems from (the JACS targets, the TYK2
    free-energy system and its ligands). Three things of it are used here; no system is built and
    no data file is read:
        DATA_DIR              the directory it reads its data from
        JACS_TARGETS          the names of the eight JACS targets it knows
        available_targets()   the names it lists of the systems it builds from a vendored file

    打印一行，四种结果 / one line is printed, with four outcomes:
      * 导入或调用失败 -> WARN，返回 None。三个 demo 的默认设置都要从它取体系。
        The import or a call fails -> WARN, None is returned. The default settings of all three
        demos get their systems from it.
      * 它的 DATA_DIR 不是本脚本检查的那个目录，或者 JACS_TARGETS 和本脚本的 JACS_TARGET_NAMES
        不是同一组名字 -> WARN：check_data() 查的文件和 demo 实际读的可能对不上。
        Its DATA_DIR is not the directory this script checked, or JACS_TARGETS and
        JACS_TARGET_NAMES of this script are not the same set of names -> WARN: the files
        check_data() looked at may not be the ones the demos read.
      * JACS_TARGETS 里有 available_targets() 没列出的名字 -> WARN，写明哪个 demo 受影响。
        A name of JACS_TARGETS is not listed by available_targets() -> WARN, naming the demos
        that are affected.
      * 否则 PASS，并把 available_targets() 给出的名字照样列出来。
        Otherwise PASS, with the names available_targets() gave listed as they are.
    后三种都返回 available_targets() 给出的名字（main() 用它决定 READY / NOT READY）。和
    check_data() 一样只给 WARN、不影响退出码，理由相同。
    The last three return the names available_targets() gave (main() derives READY / NOT READY
    from them). As in check_data() the worst status is a WARN and the exit status is left alone,
    for the same reason.

    不用 GPU。副作用是导入 cupo_targets（它会导入 cupo_common；main() 的顺序保证这时 cupo_common
    早已导入过）。
    No GPU is used. The side effect is the import of cupo_targets (which imports cupo_common; the
    order in main() makes sure cupo_common has long been imported by then).
    """
    try:
        targets = importlib.import_module("cupo_targets")
        data_dir = Path(str(targets.DATA_DIR))
        listed = [str(name) for name in targets.JACS_TARGETS]
        available = [str(name) for name in targets.available_targets()]
    except Exception as err:  # noqa: BLE001  (an import can raise anything, not only ImportError)
        record(
            "WARN",
            f"cupo_targets 用不了：{type(err).__name__}: {err}。demo1 的默认体系（tyk2）、demo2 默认的"
            "体系列表、demo3 默认的边（TYK2）都要从它取体系",
            f"cupo_targets cannot be used: {type(err).__name__}: {err}. The default system of demo1 "
            "(tyk2), the default system list of demo2 and the default edge of demo3 (TYK2) all get "
            "their systems from it",
        )
        return None
    names = ", ".join(available) or "none / 无"
    if data_dir.resolve() != DATA_DIR.resolve() or sorted(listed) != sorted(JACS_TARGET_NAMES):
        record(
            "WARN",
            f"cupo_targets 和本脚本说的不是同一批文件：它的 DATA_DIR 是 {data_dir}，JACS_TARGETS 是 "
            f"{', '.join(listed)}；上面检查自带数据时用的是 {DATA_DIR} 和 "
            f"{', '.join(JACS_TARGET_NAMES)}。所以上面 data/ 的那几行查的可能不是 demo 实际读的"
            "文件。请让 check_env.py 里的 DATA_DIR 和 JACS_TARGET_NAMES 与 cupo_targets 一致",
            f"cupo_targets and this script do not speak of the same files: its DATA_DIR is "
            f"{data_dir} and its JACS_TARGETS are {', '.join(listed)}; the data check above used "
            f"{DATA_DIR} and {', '.join(JACS_TARGET_NAMES)}. The data/ lines above may therefore "
            "not be about the files the demos read. Make DATA_DIR and JACS_TARGET_NAMES in "
            "check_env.py agree with cupo_targets",
        )
        return available
    missing = [name for name in listed if name not in available]
    if missing:
        demo1_zh = "demo1 的默认体系（tyk2）和 " if "tyk2" in missing else ""
        demo1_en = "the default system of demo1 (tyk2) and " if "tyk2" in missing else ""
        record(
            "WARN",
            f"cupo_targets 已导入，但 available_targets() 没有列出这些 JACS 靶点：{', '.join(missing)}"
            f"（它列出的是：{names}）。受影响的是 {demo1_zh}demo2 默认的体系列表",
            f"cupo_targets imports, but available_targets() does not list these JACS targets: "
            f"{', '.join(missing)} (it lists: {names}). Affected: {demo1_en}the default system list "
            "of demo2",
        )
        return available
    record(
        "PASS",
        f"cupo_targets 已导入；available_targets() 列出 {len(available)} 个体系：{names}",
        f"cupo_targets imports; available_targets() lists {len(available)} system(s): {names}",
    )
    return available


def main() -> int:
    """依次运行全部检查并打印结论；真实的 ON/OFF 对比可以跑时返回 0，否则返回 1。
    Run every check in order and print the verdict; returns 0 when a real ON/OFF comparison can
    run, otherwise 1.

    返回值就是进程的退出码：check_openmm() 和 check_plugin() 都返回 True 时为 0。其他检查的 FAIL
    只进入计数，不改变它（理由见文件开头"退出码"一节）。
    The return value is the exit status of the process: 0 when check_openmm() and check_plugin()
    both return True. A FAIL of any other check only enters the counts (see "Exit status" at the
    top of the file).

    打印的内容，依次是 / printed, in this order:
      标题（模块文档字符串的第一段）；每条检查的双语结果；四种状态各自的条数；三个 demo 各一行
      READY / NOT READY（READY 时附上启动命令；只差自带数据或 cupo_targets 时说明这一点）；对比
      还不能跑时再加两段说明。
      The title (the first paragraph of the module docstring); the bilingual result of every
      check; the count of each of the four statuses; one READY / NOT READY line per demo (with the
      command to start it when READY, and with a remark when only the vendored data or
      cupo_targets is what is lacking); two closing paragraphs when the comparison cannot run yet.

    READY 说的是 demo 不带选项运行（它的默认设置）：环境够用，并且默认设置要读的自带数据齐全。
    READY is about a demo run without options (its default settings): the environment suffices
    and the vendored data those defaults read is complete.
    """
    # 必须是第一件事：下面的每一行输出都有中文。用 Windows 的 Python 误开本脚本时，不这样做的话
    # UnicodeEncodeError 会盖住"请经由 WSL 运行"这条真正有用的提示。
    # Has to come first: every line printed below contains Chinese. Started by mistake with a
    # Windows Python, a UnicodeEncodeError would otherwise hide the one useful hint ("run it
    # through WSL").
    ensure_utf8_console()
    # 直接运行本脚本时，本目录通常已经在 sys.path 里；被别的程序导入后调用 main()，或解释器不把
    # 脚本目录加进 sys.path（python -P）时就不在了，所以这里补上，cupo_common 才导入得了。
    # Run as a script, this directory is normally on sys.path already; it is not when another
    # program imports this module and calls main(), or when the interpreter does not add the
    # script directory (python -P). Hence this line, without which cupo_common cannot be imported.
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    # 标题取自模块文档字符串的第一段（标题行和它下面的横线），所以改那两行就是改程序的输出。
    # python -OO 会去掉文档字符串（__doc__ 是 None），这时打印空行。
    # The title is the first paragraph of the module docstring (the title line and the rule below
    # it), so editing those two lines edits the output of the program. python -OO strips
    # docstrings (__doc__ is None); an empty line is printed then.
    emit((__doc__ or "").split("\n\n")[0])
    emit("-" * 96)
    check_system()
    # 顺序很重要：check_gpu() 导入 cupo_common（它设置 CUDA_CACHE_DISABLE），check_jit_cache() 报告
    # 这个设置，check_quiet_gpu() 趁本进程还没有用过 GPU 时看一眼有没有别的任务，然后
    # check_openmm() 才创建本进程的第一个 CUDA Context。cupo_common 导入失败时 check_gpu() 已经报了
    # FAIL，这两行就不再重复；nvidia-smi 查不到 GPU 时（check_gpu() 返回 None，也已经报了 FAIL）
    # 不问"GPU 空不空闲"。
    # The order matters: check_gpu() imports cupo_common (which sets CUDA_CACHE_DISABLE),
    # check_jit_cache() reports the setting, check_quiet_gpu() looks for another job while this
    # process has not used the GPU yet, and only then check_openmm() creates the first CUDA
    # Context of this process. When cupo_common cannot be imported check_gpu() has reported the
    # FAIL already and neither line is added on top; when nvidia-smi finds no GPU (check_gpu()
    # returns None, with a FAIL recorded as well) the question "is the GPU quiet" is not asked.
    gpu = check_gpu()
    if "cupo_common" in sys.modules:
        check_jit_cache()
        if gpu is not None:
            check_quiet_gpu()
    cuda_ok = check_openmm()
    plugin_ok = check_plugin(cuda_ok)
    have = check_optional()
    # 这两项放在最后：它们不用 GPU，也不决定退出码，只影响下面的 READY / NOT READY。
    # These two come last: they use no GPU and do not decide the exit status; all they change is
    # READY / NOT READY below.
    data = check_data()
    targets = check_targets()
    emit("-" * 96)
    emit(
        "   ".join(
            f"{status} {RESULTS.count(status)}" for status in ("PASS", "WARN", "FAIL", "NOTE")
        )
    )
    on_off = plugin_ok and cuda_ok
    # 每个 demo 的要求分两半，因为缺哪一半决定了提示怎么写。
    # 环境（第二项）：demo1 只要 ON/OFF 对比能跑 —— 它的图是可选的，没有 matplotlib 时照样跑完，
    # 只是不出图。demo2 和 demo3 在文件开头就导入 plot_on_off（它导入 matplotlib），所以必须有
    # matplotlib；demo3 还要 pymbar（MBAR）和 openfe（搭建溶剂那条腿的杂化体系）。
    # 默认设置要读的数据（第三项）：三个 demo 都要 cupo_targets 能用。demo1 的默认体系是 tyk2；
    # demo2 默认的体系列表里有八个 JACS 靶点和 10 万原子的水盒子；demo3 默认的边是 TYK2，复合物
    # 那条腿读 data/tyk2_rbfe，溶剂那条腿和结合自由能汇总读 data/tyk2_openfe_benchmarks。
    # What each demo needs comes in two halves, because which half is lacking decides the remark.
    # The environment (second item): demo1 needs the ON/OFF comparison only -- its figure is
    # optional, and without matplotlib it still runs to the end, just without a figure. demo2 and
    # demo3 import plot_on_off (which imports matplotlib) at the top of the file, so they need
    # matplotlib; demo3 also needs pymbar (MBAR) and openfe (to build the hybrid System of the
    # solvent leg).
    # The data the default settings read (third item): all three need a usable cupo_targets. The
    # default system of demo1 is tyk2; the default system list of demo2 holds the eight JACS
    # targets and the 100k-atom water box; the default edge of demo3 is TYK2, whose complex leg
    # reads data/tyk2_rbfe and whose solvent leg and binding summary read
    # data/tyk2_openfe_benchmarks.
    listed = set(targets or [])
    usable = targets is not None
    lines = [
        ("demo1_simple_md.py", on_off, usable and "tyk2" in listed and data["jacs_set/tyk2"]),
        (
            "demo2_md_on_off.py",
            on_off and have.get("matplotlib"),
            usable
            and listed.issuperset(JACS_TARGET_NAMES)
            and data["jacs_set"]
            and data["water_100k"],
        ),
        (
            "demo3_fep_on_off.py",
            on_off and have.get("matplotlib") and have.get("pymbar") and have.get("openfe"),
            usable and data["tyk2_rbfe"] and data["tyk2_openfe_benchmarks"],
        ),
    ]
    for name, env_ok, data_ok in lines:
        ok = env_ok and data_ok
        verdict = "READY / 可以运行      " if ok else "NOT READY / 还不能运行"
        remark = f"{LAUNCH} {name}" if ok else ""
        if env_ok and not data_ok:
            # 环境没问题，差的只是数据：单独说明，免得用户去找一个并不存在的 FAIL。
            # The environment is fine and only the data is lacking: said in so many words, so that
            # nobody goes looking for a FAIL that is not there.
            remark = (
                "默认设置要读的自带数据或 cupo_targets 不齐，见上面的 WARN / the vendored data "
                "or cupo_targets its default settings read is incomplete, see the WARN lines above"
            )
        emit(f"  {name:<22} {verdict}   {remark}")
    if not on_off:
        emit(
            "\n[中] 真实的 ON/OFF 对比现在还跑不了：请先解决上面的 FAIL（环境还没建好就运行 "
            "bash setup_env.sh）。\n"
            "     demo 的 --simulate 不能代替它：那只检查控制流，ON 由原版 OpenMM 冒充，"
            "写出的数字都不是 cuPotential 的实测数据。"
        )
        emit(
            "[EN] A real ON/OFF comparison cannot run yet: fix the FAIL lines above first (no "
            "environment yet: bash setup_env.sh).\n"
            "     The demos' --simulate is no substitute: it checks control flow only, stock OpenMM "
            "stands in for the ON arm, and nothing it writes is a cuPotential measurement."
        )
    return 0 if on_off else 1


if __name__ == "__main__":
    sys.exit(main())
