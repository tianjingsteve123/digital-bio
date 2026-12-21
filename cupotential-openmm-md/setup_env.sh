#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ==============================================================================================
# setup_env.sh -- 搭建运行环境（conda 环境 "cupotential"）/ create the conda environment "cupotential"
# ==============================================================================================
# [中文]
# 用途：在一台新机器上，从零建好三个 demo 需要的 conda 环境，并在最后体检一遍。只在环境还不存在
#   （或者要重建）时才需要运行它；日常运行 demo 用 in_env.sh / run_all.sh。
# 适用：Ubuntu 24.04，原生安装或 WSL2。
# 需要：NVIDIA 驱动 R615 或更新；约 20 GB 可用磁盘；能访问 conda-forge 和 PyPI。
#       WSL2 用的是 Windows 一侧的驱动：驱动旧就升级 Windows 的 NVIDIA 驱动，然后 `wsl --shutdown`
#       重启 WSL。
#
# 做的事（每一步开始前会打印一行说明）：
#
#     0  前置检查     Linux x86-64？glibc >= 2.38？nvidia-smi 能用？驱动 >= R615？
#        |            （否 -> 退出码 1，什么都没装）磁盘不足 20 GB 只警告
#     1  conda 工具   已有的 conda / mamba / micromamba 都可以；一个都没有时才下载 micromamba
#        |            到 ~/.local/bin
#     2  建环境       python 3.12 + openmm 8.4.0（CUDA 13.4）+ openfe + matplotlib + pytest
#        |            环境已存在且可用 -> 跳过；已存在但不可用 -> 退出码 1，不动它
#     3  装插件       在环境里 pip install nv-openmm-plugin==0.3.5（已装 -> 跳过），
#        |            再确认 pip 没有另装一份 OpenMM
#     4  记录并体检   把环境目录写进 .cupo_env（in_env.sh 靠它找到环境），运行 check_env.py
#
# 可以重复运行：环境已经建好时第 2、3 步自动跳过。
#
# 输入：环境变量 ENV_NAME、CUPO_ENV_PREFIX、CUPO_ALLOW_OLD_DRIVER（见"用法"）。没有命令行选项：-h / --help 只打印用法，
#   别的参数以退出码 2 结束，两种情况都不安装任何东西。
#   另外，第 2 步把 CONDA_OVERRIDE_CUDA 设成 13.4（已经设过就不动），原因见那一步的注释。
# 输出和副作用：
#   * conda 环境（默认 <conda 根目录>/envs/cupotential），以及 conda / pip 的下载缓存；
#   * 没有 conda 工具时，下载 ~/.local/bin/micromamba；
#   * 本目录下的 .cupo_env（一行：环境目录）；
#   * 最后一步的 check_env.py 会用 GPU（创建几个很小的 CUDA Context）。
# 退出码：0 = 四步都走完了。注意它不反映体检的结果：check_env.py 的结论只打印出来，不改变本脚本的
#   退出码（环境已经建好，体检失败的原因要看它的 FAIL 行）。1 = 前置检查没过、缺少下载 micromamba
#   要用的工具、micromamba 没有下载下来，或环境目录已被别的环境占用。conda / pip 自己出错时，脚本以
#   它们的退出码结束（set -e）。
#
# 这个脚本是在什么机器上、怎么试过的（2026-11-25 至 27；Windows 11 + WSL2 Ubuntu 24.04，RTX 5000 Ada
# 笔记本 GPU）。下面只写装了什么、走过哪条路，不写软件在 GPU 上的表现：
#   * 开发机的环境是用第 2、3 步里的两条命令手工建的（包的写法完全相同），三个 demo 的开发都在这个
#     环境里做；所以开发用的那份项目目录里没有第 4 步要写的 .cupo_env。
#   * 2026-11-27 本脚本在项目的副本里从头到尾运行过两种情况。(a) 从零开始：在一个没有任何 conda 的
#     临时家目录里，走的是"下载 micromamba"那条路（micromamba 2.10.0，求解并安装 444 个 conda 包，
#     用 pip 装插件，写出 .cupo_env，运行体检）；随后在这个环境里启动过 demo1 的 --quick。
#     (b) 环境已经在：第 2、3 步跳过，重写 .cupo_env，运行体检。
#   * 请把环境建在 WSL 自己的文件系统里（默认位置就是）：建在 /mnt/c 下面时，每个文件都要经过
#     Windows 文件系统逐个写入，安装会慢很多倍（(a) 的那个临时目录在 /mnt/c 上，用了一个多小时）。
#   * 得到的版本：python 3.12.16、openmm 8.4.0、openfe 1.13.0、openmmtools 0.26.0、pymbar 4.2.0、
#     matplotlib 3.11.2、cuda-nvrtc 13.4.92、nv-openmm-plugin 0.3.5。
#   * conda 那一步的下载量：conda 报告 Total: 3.41 GB（下面的提示文字写的是"约 4 GB"）。
#   * pip 那一步：插件的 wheel 599.2 MB，它依赖的四个 CUDA 运行库 wheel 合计约 260 MB；在当时的
#     网络上这一步的下载和安装用了 1 分 41 秒。
#   * 建好的环境占 11 GB 磁盘。
#   * 在开发机的非交互 shell 里，第 1 步选中的是 ~/miniconda3/bin/conda（conda 25.11.1）。
#
# 为什么驱动低于 R615 必须停下：R615 是 NVIDIA 安装页（https://docs.nvidia.com/cuda/cupotential/install）
# 写的要求。机制是：OpenMM 在运行时用 NVRTC 把内核编译成 PTX 再交给驱动；驱动不认识 CUDA 13.4 的
# NVRTC 生成的 PTX 版本时，会以 CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222) 拒绝它，Context 也就建不起来
# （这个错误码的含义见 CUDA Driver API 的文档）。
#
# [English]
# Purpose: on a new machine, create from scratch the conda environment the three demos need and
#   check it at the end. Needed only while the environment does not exist yet (or is to be
#   rebuilt); day-to-day runs go through in_env.sh / run_all.sh.
# For Ubuntu 24.04, native or WSL2.
# Needs: NVIDIA driver R615 or newer; about 20 GB of free disk; access to conda-forge and PyPI.
#        WSL2 runs on the WINDOWS driver: if it is old, update the Windows NVIDIA driver, then
#        restart WSL with `wsl --shutdown`.
#
# Steps (a one-line description is printed before each):
#
#     0  preflight      Linux x86-64? glibc >= 2.38? nvidia-smi works? driver >= R615?
#        |              (no -> exit status 1, nothing installed); less than 20 GB of disk is a
#        |              warning only
#     1  conda tool     an existing conda / mamba / micromamba is used; micromamba is downloaded
#        |              to ~/.local/bin only when there is none
#     2  environment    python 3.12 + openmm 8.4.0 (CUDA 13.4) + openfe + matplotlib + pytest
#        |              exists and usable -> skipped; exists but unusable -> exit status 1, left
#        |              untouched
#     3  plugin         pip install nv-openmm-plugin==0.3.5 inside it (installed -> skipped), then
#        |              make sure pip brought no second OpenMM
#     4  record, check  write the environment directory to .cupo_env (in_env.sh finds it there)
#                       and run check_env.py
#
# Safe to re-run: steps 2 and 3 are skipped when the environment is already there.
#
# Inputs: the environment variables ENV_NAME, CUPO_ENV_PREFIX and CUPO_ALLOW_OLD_DRIVER (see
#   "usage"). There are no command-line options: -h / --help only prints the usage, any other
#   argument ends with exit status 2, and in both cases nothing is installed. In addition step 2 sets CONDA_OVERRIDE_CUDA to
#   13.4 (a value that is set already is kept); the comment at that step says why.
# Outputs and side effects:
#   * the conda environment (by default <conda root>/envs/cupotential) and the download caches of
#     conda / pip;
#   * ~/.local/bin/micromamba, downloaded when no conda tool exists;
#   * .cupo_env in this directory (one line: the environment directory);
#   * check_env.py in the last step uses the GPU (it creates a few very small CUDA Contexts).
# Exit status: 0 = all four steps were carried out. Note that it does not reflect the verdict of
#   the check: check_env.py's result is printed and does not change the exit status of this script
#   (the environment exists by then; the reason for a failed check is in its FAIL lines). 1 = the
#   preflight failed, a tool needed to download micromamba is missing, micromamba could not be
#   downloaded, or the environment directory is taken by another environment. When conda / pip
#   fail themselves the script ends with their exit status (set -e).
#
# Where and how this script was tried (2026-11-25 to 27; Windows 11 + WSL2 Ubuntu 24.04, RTX 5000
# Ada laptop GPU). The list says what was installed and which path was taken, and nothing about how
# the software behaves on the GPU:
#   * The environment of the development machine was created by running the two commands of steps
#     2 and 3 by hand (the package specs are exactly the same), and the three demos were developed
#     in it; hence the project folder used for development has no .cupo_env, which step 4 writes.
#   * On 2026-11-27 the script was run from start to finish in copies of the project, in two
#     situations. (a) From scratch: in a throw-away home directory without any conda, which takes
#     the "download micromamba" path (micromamba 2.10.0, 444 conda packages resolved and
#     installed, the plugin installed with pip, .cupo_env written, the check run); demo1 --quick
#     was then started in that environment. (b) With the environment in place: steps 2 and 3 are
#     skipped, .cupo_env is written again and the check is run.
#   * Create the environment inside the file system of WSL itself (the default place): under
#     /mnt/c every file is written one by one through the Windows file system and the installation
#     takes many times longer (the throw-away directory of (a) was on /mnt/c and needed over an
#     hour).
#   * Versions obtained: python 3.12.16, openmm 8.4.0, openfe 1.13.0, openmmtools 0.26.0, pymbar
#     4.2.0, matplotlib 3.11.2, cuda-nvrtc 13.4.92, nv-openmm-plugin 0.3.5.
#   * Download size of the conda step: conda reported Total: 3.41 GB (the message below says
#     "about 4 GB").
#   * The pip step: the plugin wheel is 599.2 MB and the four CUDA runtime wheels it depends on add
#     about 260 MB; on the network of that day downloading and installing them took 1 min 41 s.
#   * The finished environment occupies 11 GB of disk.
#   * In a non-interactive shell of the development machine step 1 picks ~/miniconda3/bin/conda
#     (conda 25.11.1).
#
# Why a driver below R615 is a hard stop: R615 is the requirement of NVIDIA's install page
# (https://docs.nvidia.com/cuda/cupotential/install). The mechanism: OpenMM compiles its kernels at
# run time with NVRTC into PTX and hands it to the driver; a driver that does not know the PTX
# version written by the NVRTC of CUDA 13.4 refuses it with CUDA_ERROR_UNSUPPORTED_PTX_VERSION
# (222), and no Context can be created (the CUDA Driver API documentation explains the error code).
#
# 用法 / usage:
#     bash setup_env.sh                          默认 / default
#     ENV_NAME=cupo2 bash setup_env.sh           换一个环境名 / another environment name
#     CUPO_ENV_PREFIX=/path/to/env bash setup_env.sh    指定环境目录 / an explicit environment directory
#     CUPO_ALLOW_OLD_DRIVER=1 bash setup_env.sh  跳过驱动检查（见下）/ skip the driver check (see below)
#     Cursor: 任务 / task "cuPotential: set up the environment"（它总是用默认的环境名 / it always
#             uses the default environment name）
#   CUPO_ALLOW_OLD_DRIVER=1 只用于 NVIDIA 安装页（https://docs.nvidia.com/cuda/cupotential/install）
#   写的那一种情况：原生 Linux，数据中心 GPU 或专业 RTX GPU，驱动是 R535、R570、R580、R590、R595 或
#   R610 分支（GeForce 必须 R615）；先从 NVIDIA 的 CUDA 软件源安装 cuda-compat-13-4，并把
#   /usr/local/cuda-13.4/compat 放到 LD_LIBRARY_PATH 上。WSL2 用的是 Windows 一侧的驱动，不属于这种
#   情况。这条路本项目没有测过。
#   CUPO_ALLOW_OLD_DRIVER=1 is for the one case NVIDIA's install page
#   (https://docs.nvidia.com/cuda/cupotential/install) describes: native Linux, a data-centre GPU or
#   a professional RTX GPU on a driver of the R535, R570, R580, R590, R595 or R610 branch (GeForce
#   needs R615); install cuda-compat-13-4 from NVIDIA's CUDA repository first and put
#   /usr/local/cuda-13.4/compat on LD_LIBRARY_PATH. WSL2 runs on the Windows driver and is not
#   that case. This project did not test that path.
# ==============================================================================================
# -e：任何一步出错就停（装到一半的环境比没有环境更难排查）；-u：未定义的变量算错；pipefail：管道
# 里有一段失败就算失败（下载 micromamba 那一行是管道）。
# -e: stop at the first failing step (a half-installed environment is harder to debug than none);
# -u: an unset variable is an error; pipefail: a pipeline fails when any stage fails (the
# micromamba download below is a pipeline).
set -euo pipefail

# 本脚本没有命令行选项，所以带着参数就不安装：-h / --help 打印上面的"用法"一段，别的参数报错。
# （没有这一段的话，"bash setup_env.sh --help" 会直接开始安装。）
# This script has no command-line options, so with an argument nothing is installed: -h / --help
# prints the usage block above, anything else is an error. (Without this block
# "bash setup_env.sh --help" would start the installation.)
if [ "$#" -gt 0 ]; then
    case "$1" in
        -h|--help)
            sed -n '/^# 用法 \/ usage:/,/^# =====/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "[中] setup_env.sh 没有命令行选项（收到：$*）。什么都没有安装。用法见：bash setup_env.sh --help" >&2
            echo "[EN] setup_env.sh takes no command-line options (got: $*). Nothing was installed. Usage: bash setup_env.sh --help" >&2
            exit 2
            ;;
    esac
fi

ENV_NAME="${ENV_NAME:-cupotential}"
PLUGIN_SPEC="nv-openmm-plugin==0.3.5"
# 驱动分支的下限，和 check_env.py 里的 MIN_DRIVER_BRANCH 是同一个数；改动时要一起改。
# The lower limit of the driver branch, the same number as MIN_DRIVER_BRANCH in check_env.py;
# change both together.
MIN_DRIVER=615
# glibc 的下限（2.38 的小版本号）：插件只发布了标签为 manylinux_2_38_x86_64 的 wheel。和
# check_env.py 的 check_system() 里的 (2, 38) 是同一个数；改动时要一起改。
# The lower limit of glibc (the minor number of 2.38): the plugin is published only as a wheel
# tagged manylinux_2_38_x86_64. The same number as the (2, 38) in check_system() of check_env.py;
# change both together.
MIN_GLIBC_MINOR=38
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 每一步开始前的提示行，前面空一行，以 "==>" 开头，在一长串安装输出里容易找到。
# The line announcing each step: after an empty line and starting with "==>", easy to find in a long
# stream of installer output.
say() { echo; echo "==> $*"; }

# ---- 0. 前置检查 / preflight ----
# 在下载任何东西之前把注定失败的情况挡住：这些检查都不联网，也不创建 CUDA Context
# （nvidia-smi 只是查询驱动）。
# Stop the cases that are bound to fail before anything is downloaded: none of these checks goes
# online or creates a CUDA Context (nvidia-smi only queries the driver).
if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
    echo "[中] cuPotential 只支持 Linux x86-64；当前是 $(uname -s) $(uname -m)。Windows 请在 WSL2 (Ubuntu 24.04) 里运行本脚本。"
    echo "[EN] cuPotential supports Linux x86-64 only; this is $(uname -s) $(uname -m). On Windows run this script inside WSL2 (Ubuntu 24.04)."
    exit 1
fi
# glibc：读 `ldd --version` 第一行的最后一个词（Ubuntu 24.04 上是 2.39，22.04 上是 2.35）。低于 2.38
# 时 pip 找不到能装的 wheel（No matching distribution found），而那要等约 4 GB 的 conda 包下载并装完
# 之后才发生，所以在这里就停下。读不出版本号时（不是 glibc 的系统，或 ldd 的输出看不懂）只警告：
# check_env.py 会再查一遍。
# glibc: the last word of the first line of `ldd --version` (2.39 on Ubuntu 24.04, 2.35 on 22.04).
# Below 2.38 pip finds no wheel it can install (No matching distribution found), and that would
# happen only after about 4 GB of conda packages were downloaded and installed, hence the stop
# here. A version that cannot be read (not a glibc system, or an ldd output this does not
# understand) is a warning only: check_env.py looks again.
GLIBC_VERSION="$( { ldd --version 2>/dev/null || true; } | awk 'NR==1 {print $NF}')"
GLIBC_MAJOR=""
GLIBC_MINOR=""
case "$GLIBC_VERSION" in
    [0-9]*.[0-9]*)
        GLIBC_MAJOR="${GLIBC_VERSION%%.*}"
        GLIBC_MINOR="${GLIBC_VERSION#*.}"
        GLIBC_MINOR="${GLIBC_MINOR%%[!0-9]*}"
        case "$GLIBC_MAJOR" in *[!0-9]*) GLIBC_MAJOR="" ;; esac
        ;;
esac
if [ -z "$GLIBC_MAJOR" ] || [ -z "$GLIBC_MINOR" ]; then
    echo "[中] 警告：读不出 glibc 的版本（ldd --version 第一行的最后一个词：'${GLIBC_VERSION}'）。插件需要 glibc 2.${MIN_GLIBC_MINOR} 或更新（Ubuntu 24.04 满足）。"
    echo "[EN] warning: the glibc version could not be read (last word of the first line of ldd --version: '${GLIBC_VERSION}'). The plugin needs glibc 2.${MIN_GLIBC_MINOR} or newer (Ubuntu 24.04 has it)."
elif [ "$GLIBC_MAJOR" -lt 2 ] || { [ "$GLIBC_MAJOR" -eq 2 ] && [ "$GLIBC_MINOR" -lt "$MIN_GLIBC_MINOR" ]; }; then
    echo "[中] glibc ${GLIBC_VERSION} 低于 2.${MIN_GLIBC_MINOR}：插件只发布了 manylinux_2_${MIN_GLIBC_MINOR}_x86_64 的 wheel，在这个发行版上装不上。"
    echo "     请改用 Ubuntu 24.04。WSL：在 PowerShell 里用 wsl -l -v 看有哪些发行版；没有 24.04 就执行 wsl --install -d Ubuntu-24.04，"
    echo "     再用 wsl -d Ubuntu-24.04 进入它，在那里运行本脚本。什么都没有安装。"
    echo "[EN] glibc ${GLIBC_VERSION} is older than 2.${MIN_GLIBC_MINOR}: the plugin is published only as a manylinux_2_${MIN_GLIBC_MINOR}_x86_64 wheel and cannot be installed on this distribution."
    echo "     Use Ubuntu 24.04. WSL: wsl -l -v in PowerShell lists the distributions; without a 24.04 run wsl --install -d Ubuntu-24.04,"
    echo "     enter it with wsl -d Ubuntu-24.04 and run this script there. Nothing was installed."
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[中] 找不到 nvidia-smi：请先安装 NVIDIA 驱动（R${MIN_DRIVER} 或更新；WSL2 下装在 Windows 一侧）。"
    echo "[EN] nvidia-smi not found: install the NVIDIA driver first (R${MIN_DRIVER} or newer; on WSL2, on the Windows side)."
    exit 1
fi
if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
    echo "[中] nvidia-smi 运行失败：驱动没有装好或没有加载。"
    echo "[EN] nvidia-smi failed: the NVIDIA driver is not installed or not loaded."
    exit 1
fi
# 驱动分支 = 版本号的第一段（621.40 -> 621），取第一块 GPU 的。读不出数字时当作 0，也就是按"太旧"
# 处理（check_env.py 对读不懂的版本号只给 WARN；这里宁可停下，因为接下来要下载几个 GB）。
# awk 读完全部输出再退出，多块 GPU 时不会让 nvidia-smi 收到 SIGPIPE。
# The driver branch = the first part of the version (621.40 -> 621), of the first GPU. When no
# number can be read it counts as 0, i.e. as too old (check_env.py only gives a WARN for a version
# it cannot parse; here stopping is preferred, because several GB of downloads come next).
# awk reads all rows before it exits, so nvidia-smi gets no SIGPIPE with several GPUs.
DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. 'NR==1 {print $1}')"
case "$DRIVER_MAJOR" in ''|*[!0-9]*) DRIVER_MAJOR=0 ;; esac
if [ "$DRIVER_MAJOR" -lt "$MIN_DRIVER" ] && [ "${CUPO_ALLOW_OLD_DRIVER:-0}" != "1" ]; then
    echo "[中] 驱动主版本 ${DRIVER_MAJOR} 低于 ${MIN_DRIVER}：CUDA 13.4 的 PTX 会被驱动拒绝 (CUDA_ERROR_UNSUPPORTED_PTX_VERSION)。"
    echo "     请先升级驱动。WSL2：升级 Windows 的 NVIDIA 驱动（https://www.nvidia.com/Download/index.aspx），"
    echo "     然后在 PowerShell 里执行 wsl --shutdown 再重新进入。"
    echo "     唯一的例外（NVIDIA 安装页写的那一种；本机没有测过；GeForce 不适用；WSL2 用的是 Windows 一侧的驱动，不属于这种情况）："
    echo "     原生 Linux 上的数据中心 GPU 或专业 RTX GPU，驱动是 R535 / R570 / R580 / R590 / R595 / R610 分支，已装 cuda-compat-13-4 并把"
    echo "     /usr/local/cuda-13.4/compat 放到了 LD_LIBRARY_PATH 上。这时加上 CUPO_ALLOW_OLD_DRIVER=1 再运行。"
    echo "[EN] driver branch ${DRIVER_MAJOR} is below ${MIN_DRIVER}: the driver rejects the PTX of CUDA 13.4 (CUDA_ERROR_UNSUPPORTED_PTX_VERSION)."
    echo "     Update the driver first. WSL2: update the Windows NVIDIA driver (https://www.nvidia.com/Download/index.aspx),"
    echo "     run wsl --shutdown in PowerShell and come back."
    echo "     The one exception (the case NVIDIA's install page describes; not tested here; not for GeForce; WSL2 runs on the Windows"
    echo "     driver and is not that case): a data-centre or professional RTX GPU on native Linux with a driver of the R535 / R570 / R580 /"
    echo "     R590 / R595 / R610 branch, with cuda-compat-13-4 installed and /usr/local/cuda-13.4/compat on LD_LIBRARY_PATH. Add CUPO_ALLOW_OLD_DRIVER=1 then."
    exit 1
fi
# $HOME 所在文件系统的可用空间，换算成 GB（df -Pk 给的是 KiB）。只警告、不停下：环境也可能建在
# 别的盘上（CUPO_ENV_PREFIX）。读不出来时当作 0，于是也会警告。
# Free space of the file system that holds $HOME, in GB (df -Pk reports KiB). A warning, not a
# stop: the environment may be created on another disk (CUPO_ENV_PREFIX). An unreadable value
# counts as 0 and therefore warns as well.
FREE_GB="$(df -Pk "$HOME" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}' || true)"
case "$FREE_GB" in ''|*[!0-9]*) FREE_GB=0 ;; esac
if [ "$FREE_GB" -lt 20 ]; then
    echo "[中] 警告：$HOME 只剩 ${FREE_GB} GB，建议至少 20 GB（conda 包约 4 GB 下载，解压后更大，另加约 600 MB 的插件 wheel）。"
    echo "[EN] warning: only ${FREE_GB} GB free in $HOME; at least 20 GB is recommended (about 4 GB of conda downloads, more once unpacked, plus the 600 MB plugin wheel)."
fi

# ---- 1. conda 工具 / the conda tool ----
# 顺序：已激活的 conda (CONDA_EXE) -> PATH 上的 conda / mamba / micromamba -> 家目录下常见的安装 -> 下载 micromamba。
# 非交互 shell（Cursor 任务、wsl.exe -- bash ...）不会执行 ~/.bashrc 里的 conda init，所以要自己去常见位置找。
# 候选者要真的能运行（--version 成功）才算数，光是文件存在不够。
# Order: the active conda (CONDA_EXE) -> conda / mamba / micromamba on PATH -> the usual installs in
# $HOME -> a micromamba download. A non-interactive shell (a Cursor task, wsl.exe -- bash ...) does
# not run the conda init of ~/.bashrc, hence the look in the usual places.
# A candidate counts only when it really runs (--version succeeds); the mere existence of the file
# is not enough.
TOOL=""
for candidate in "${CONDA_EXE:-}" "$(command -v conda || true)" "$(command -v mamba || true)" \
                 "$(command -v micromamba || true)" "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" \
                 "$HOME/mambaforge/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/.local/bin/micromamba"; do
    if [ -n "$candidate" ] && "$candidate" --version >/dev/null 2>&1; then
        TOOL="$candidate"
        break
    fi
done
if [ -z "$TOOL" ]; then
    # 一个 conda 工具都没有：下载 micromamba（单个可执行文件，不需要安装器，也不改 ~/.bashrc）。
    # 它以 .tar.bz2 发布，所以需要 curl 或 wget 来下载、bzip2 来解压。这条路在一个临时家目录里
    # 走通过一次（见文件开头）。下载的是当天的最新版：没有固定版本，也没有
    # 核对校验值；介意的话先自己装好 conda / mamba / micromamba，脚本就不会下载。
    # No conda tool at all: download micromamba (a single executable, no installer, ~/.bashrc is
    # left alone). It is published as a .tar.bz2, hence curl or wget to fetch it and bzip2 to unpack
    # it. This path was taken once, in a temporary home directory (see the top of this file). It
    # fetches the latest release of the day: no version is pinned and no checksum is verified; if
    # that matters to you, install conda / mamba / micromamba yourself first and nothing is
    # downloaded.
    if command -v curl >/dev/null 2>&1; then FETCH=(curl -fsSL)
    elif command -v wget >/dev/null 2>&1; then FETCH=(wget -qO-)
    else
        echo "[中] 需要 curl 或 wget：sudo apt install curl"
        echo "[EN] curl or wget is needed: sudo apt install curl"
        exit 1
    fi
    if ! command -v bzip2 >/dev/null 2>&1; then
        echo "[中] 需要 bzip2：sudo apt install bzip2"
        echo "[EN] bzip2 is needed: sudo apt install bzip2"
        exit 1
    fi
    say "no conda / mamba / micromamba found; downloading micromamba to ~/.local/bin / 没有 conda 工具，下载 micromamba"
    echo "    ${FETCH[*]} https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba"
    mkdir -p "$HOME/.local/bin"
    # 下载失败时（网络断了一下、代理不通）管道里的 tar / bzip2 只会抱怨"压缩文件意外结束"，看不出
    # 真正的原因，所以这里接住失败，说清楚是哪一步、该怎么办。"if !" 里的命令失败不会触发 set -e；
    # 子 shell 继承了 pipefail，所以下载失败、解压失败都算失败。
    # When the download fails (a network hiccup, a proxy that does not answer) tar / bzip2 at the end
    # of the pipe only complain about a compressed file that ends unexpectedly, which hides the real
    # cause; hence the failure is caught here and named, with what to do. A failing command inside
    # "if !" does not trigger set -e; the subshell inherits pipefail, so a failed download and a
    # failed extraction both count.
    if ! ( cd "$HOME/.local" && "${FETCH[@]}" https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba ); then
        echo "[中] 下载或解压 micromamba 失败（多半是网络或代理的问题；上面 bzip2 / tar 的报错只是它的后果）。"
        echo "     请再运行一次 bash setup_env.sh。一直不行时：检查 https_proxy，或者自己先装好 conda / miniforge 再运行本脚本。"
        echo "[EN] Downloading or unpacking micromamba failed (most likely the network or a proxy; the bzip2 / tar"
        echo "     messages above are only its consequence). Run bash setup_env.sh again. If it keeps failing: check"
        echo "     https_proxy, or install conda / miniforge yourself first and run this script again."
        exit 1
    fi
    TOOL="$HOME/.local/bin/micromamba"
fi
# ROOT = 放 envs/ 的根目录。conda / mamba 用 `info --base` 问出来；micromamba 没有固定的根目录，
# 由 MAMBA_ROOT_PREFIX 决定（没设就用 ~/micromamba，in_env.sh 也按这个位置找）。
# ROOT = the directory that holds envs/. conda / mamba report it through `info --base`; micromamba
# has no fixed root and takes it from MAMBA_ROOT_PREFIX (~/micromamba when unset, which is where
# in_env.sh looks as well).
case "$(basename "$TOOL")" in
    micromamba) export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"; ROOT="$MAMBA_ROOT_PREFIX" ;;
    *)          ROOT="$("$TOOL" info --base)" ;;
esac
echo "conda tool: $TOOL ($("$TOOL" --version | head -n 1)), root: $ROOT"

# ---- 2. conda 环境 / the conda environment ----
# openmm=8.4.0      插件要求 OpenMM >= 8.4, < 8.5 / the plugin requires OpenMM >= 8.4, < 8.5
# cuda-version=13.4 让 conda-forge 的 OpenMM 用 CUDA 13.4 的运行库，与插件一致 / the CUDA runtime the plugin is built with
# openfe            会带上 openmmtools、openff-toolkit、openmmforcefields、pymbar、ambertools、rdkit
#                   brings openmmtools, openff-toolkit, openmmforcefields, pymbar, ambertools, rdkit
# matplotlib        作图 / the figures;  pytest  tests/ 里的测试 / the tests in tests/
# --override-channels  只用 conda-forge，不混入 ~/.condarc 里的 defaults / conda-forge only, no "defaults" from ~/.condarc
# 只有 python、openmm、cuda-version 钉了版本；openfe 等由 conda 当时解出来的版本决定（开发机得到的
# 版本见文件开头）。check_env.py 要求 openfe >= 1.13；demo3 用到的 OpenFE 内部名字只在 1.13.0 上
# 核对过。
# Only python, openmm and cuda-version are pinned; openfe and the rest get whatever conda resolves
# on the day (the versions the development machine obtained are at the top of the file).
# check_env.py requires openfe >= 1.13; the OpenFE internals demo3 relies on were checked for
# 1.13.0 only.
# 环境用完整路径（-p）指定，而不是名字（-n）：机器上有多个 conda 时（开发机就有 miniconda3 和
# miniforge3），名字会因为"当前是哪个 conda"而解析到不同的地方，路径不会。
# The environment is addressed by its full path (-p), not by name (-n): with several condas on one
# machine (the development machine has miniconda3 and miniforge3) a name resolves differently
# depending on which conda is active; a path does not.
ENV_PREFIX="${CUPO_ENV_PREFIX:-$ROOT/envs/$ENV_NAME}"
ENV_PY="$ENV_PREFIX/bin/python"
# 求解器靠虚拟包 __cuda 判断这台机器能跑哪个 CUDA，而 conda-forge 的 cuda-version=13.4 要求
# __cuda >= 13。conda 工具自己去探测这个数；它探测到的数低于 13 时求解会失败
# （"cuda-version =13.4 is not installable because it requires __cuda >=13"）。第 0 步已经确认驱动是
# R615 或更新（或者用户用 CUPO_ALLOW_OLD_DRIVER=1 担保了 cuda-compat-13-4），所以这里直接告诉求解器
# CUDA 13.4 可用，不依赖工具的探测。conda、mamba、micromamba 都认这个环境变量；用户自己设过
# CONDA_OVERRIDE_CUDA 时不动它。
# The solver decides which CUDA this machine can run from the virtual package __cuda, and
# cuda-version=13.4 of conda-forge requires __cuda >= 13. The conda tool detects that number
# itself; when the number it detects is below 13 the solve fails ("cuda-version =13.4 is not
# installable because it requires __cuda >=13"). Step 0 has made sure that the driver is R615 or
# newer (or the user vouched for cuda-compat-13-4 with CUPO_ALLOW_OLD_DRIVER=1), so the solver is
# told here that CUDA 13.4 is available and the detection of the tool is not relied on. conda,
# mamba and micromamba all honour this environment variable; a CONDA_OVERRIDE_CUDA the user set
# is left as it is.
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-13.4}"
say "create $ENV_PREFIX  (python 3.12, openmm 8.4.0, CUDA 13.4, openfe; about 4 GB of downloads)"
# 三种情况：(1) 环境里的 python 能导入 OpenMM 8.4 并且找得到 openfe -> 已经建好，跳过；
# (2) 有 python 但不满足 (1) -> 可能是别人的环境，停下，绝不往里装东西；(3) 没有 python -> 新建。
# openfe 用 find_spec 找而不真的导入：这里只需要知道它在不在，不需要执行它的导入。
# Three cases: (1) the environment's python imports OpenMM 8.4 and finds openfe -> already built,
# skip; (2) a python exists but (1) does not hold -> possibly somebody else's environment: stop and
# never install into it; (3) no python -> create. openfe is looked up with find_spec and not
# imported: all that matters here is whether it is there, and its import need not be executed.
if [ -x "$ENV_PY" ] && "$ENV_PY" -c 'import importlib.util as u, openmm, sys; sys.exit(0 if openmm.__version__.startswith("8.4") and u.find_spec("openfe") else 1)' >/dev/null 2>&1; then
    echo "environment exists with OpenMM 8.4 + OpenFE; skipping creation / 环境已存在且可用，跳过创建"
elif [ -x "$ENV_PY" ]; then
    echo "[中] $ENV_PREFIX 已存在，但里面没有 OpenMM 8.4 + OpenFE（可能是别的环境，或上次安装中断）。"
    echo "     请先删除它：  $TOOL env remove -y -p $ENV_PREFIX    或换个名字：  ENV_NAME=cupo2 bash setup_env.sh"
    echo "[EN] $ENV_PREFIX exists without OpenMM 8.4 + OpenFE (another environment, or an interrupted install)."
    echo "     Remove it:  $TOOL env remove -y -p $ENV_PREFIX    or use another name:  ENV_NAME=cupo2 bash setup_env.sh"
    exit 1
else
    # 没有 python：全新的环境，或上次 create 中断后只留下空壳。create 会补全它。
    # No python inside: a new environment, or the empty shell left by an interrupted create. create completes it.
    "$TOOL" create -y -p "$ENV_PREFIX" -c conda-forge --override-channels \
        "python=3.12" "openmm=8.4.0" "cuda-version=13.4" openfe matplotlib pytest pip
fi

# ---- 3. cuPotential 插件 / the cuPotential plugin ----
# PyPI 上的 wheel 依赖 openmm[cuda13]>=8.4,<8.5 和 nvidia-cuda-runtime / nvidia-cufft /
# nvidia-nvjitlink / nvidia-cuda-nvrtc (CUDA 13.4)。conda 装好的 OpenMM 8.4 已满足 openmm 这一项，
# pip 不会再装一份 OpenMM（pip 打印 Requirement already satisfied: openmm<8.5,>=8.4）。
# pip 还会打印一行 WARNING: openmm 8.4.0 does not provide the extra 'cuda13'：conda 的 OpenMM 没有
# 声明这个 extra，可以忽略。四个 CUDA 运行库 wheel 是作为插件自己的依赖装上的；装好的环境能不能用，
# 由第 4 步的 check_env.py 在你的机器上判断。
# The wheel requires openmm[cuda13]>=8.4,<8.5 and the CUDA 13.4 runtime wheels. The conda OpenMM
# 8.4 satisfies the openmm requirement and pip installs no second OpenMM (pip prints
# "Requirement already satisfied: openmm<8.5,>=8.4").
# pip also prints "WARNING: openmm 8.4.0 does not provide the extra 'cuda13'": the conda OpenMM
# does not declare that extra, and the line can be ignored. The four CUDA runtime wheels are
# installed as requirements of the plugin itself; whether the finished environment is usable is
# for check_env.py in step 4 to say, on your machine.
#
# 备选：用发布页的 conda channel（不经过 pip）；本项目没有试过这种方式
# alternative: the conda channel from the release page (no pip); not tried by this project
#   curl -fL https://github.com/NVIDIA/cuPotential/releases/download/v0.3.5/nv-openmm-plugin-conda-channel-0.3.5.tar.gz | tar -xz
#   conda install -y -p "$ENV_PREFIX" -c ./nv-openmm-plugin-conda-channel-0.3.5 -c conda-forge nv-openmm-plugin
say "pip install $PLUGIN_SPEC  (inside the environment; about 600 MB)"
if "$ENV_PY" -c 'import importlib.metadata as m, sys; sys.exit(0 if m.version("nv-openmm-plugin") == "0.3.5" else 1)' >/dev/null 2>&1; then
    echo "nv-openmm-plugin 0.3.5 is already installed; skipping / 插件已安装，跳过"
else
    # 用环境自己的 python 调 pip（python -m pip），而不是 PATH 上的 pip：这样一定装进这个环境。
    # pip is called through the environment's own python (python -m pip), not the pip on PATH: that
    # is what guarantees the install lands in this environment.
    "$ENV_PY" -m pip install "$PLUGIN_SPEC"
fi
# pip 不应该动 conda 装的 OpenMM。检查两件事：OpenMM 还能导入且是 8.4.x；没有哪个 OpenMM 包是 pip 装的
# （pip 装的 OpenMM 也会报 8.4.x，所以只看版本号发现不了"两套 OpenMM 混在一起"）。
# 第二项的办法：列出名字是 openmm / openmm-cuda-12 / openmm-cuda-13 的已安装包，看哪个的 INSTALLER
# 记录是 "pip"（conda 装的 openmm 8.4.0 这条记录是空的，pip 装的包记的是 pip）。
# 两项都只是警告：最终由下面的 check_env.py 说了算。
# pip must leave the conda OpenMM alone. Two checks: OpenMM still imports and is 8.4.x; and no OpenMM
# package was installed by pip (a pip OpenMM reports 8.4.x too, so the version alone cannot reveal
# two mixed installations).
# How the second check works: among the installed distributions named openmm / openmm-cuda-12 /
# openmm-cuda-13, those whose INSTALLER record says "pip" are listed (conda leaves that record of
# its openmm 8.4.0 empty; a package installed by pip carries "pip" there).
# Both checks only warn: check_env.py below has the final word.
OPENMM_VERSION="$("$ENV_PY" -c 'import openmm; print(openmm.__version__)' 2>/dev/null || true)"
PIP_OPENMM="$("$ENV_PY" -c 'import importlib.metadata as m; print(",".join(sorted({d.metadata["Name"] for d in m.distributions() if (d.metadata["Name"] or "").lower().replace("_", "-") in ("openmm", "openmm-cuda-12", "openmm-cuda-13") and (d.read_text("INSTALLER") or "").strip() == "pip"})))' 2>/dev/null || true)"
case "$OPENMM_VERSION" in
    8.4*) echo "OpenMM $OPENMM_VERSION (ok)" ;;
    *) echo "[中] 警告：安装插件后 OpenMM 版本是 '${OPENMM_VERSION}'，不是 8.4.x；请查看下面 check_env.py 的输出。"
       echo "[EN] warning: after installing the plugin OpenMM reports '${OPENMM_VERSION}', not 8.4.x; see the output of check_env.py below." ;;
esac
if [ -n "$PIP_OPENMM" ]; then
    echo "[中] 警告：pip 另外装了 OpenMM 包（$PIP_OPENMM），和 conda 的 OpenMM 混在了一起。如果 check_env.py 的功能测试失败，"
    echo "     请删掉环境后改用上面注释里的 conda channel 方式安装插件。"
    echo "[EN] warning: pip installed OpenMM packages of its own ($PIP_OPENMM) next to the conda OpenMM. If the functional"
    echo "     test of check_env.py fails, remove the environment and install the plugin from the conda channel (see the comment above)."
fi

# ---- 4. 记录环境位置并体检 / record the location and run the check ----
# .cupo_env 只有一行：环境目录。in_env.sh 读它，这样 Cursor 任务和 run_all.sh 都不必知道环境在哪里。
# 体检经由 in_env.sh 启动，顺便验证了"不激活也能运行"这条路。"|| true"：体检失败不让本脚本以错误
# 结束 —— 环境已经建好，体检的结论和修复办法都在它自己的输出里。
# .cupo_env holds one line, the environment directory. in_env.sh reads it, so Cursor tasks and
# run_all.sh need not know where the environment lives.
# The check is started through in_env.sh, which exercises the "no activation needed" route at the
# same time. "|| true": a failed check does not make this script end with an error -- the
# environment exists by now, and the verdict of the check and the fix are in its own output.
echo "$ENV_PREFIX" > "$HERE/.cupo_env"

# 结尾提示里"在交互终端里激活"那一行，按实际用的工具写，写出来的命令要能原样粘贴：
#   micromamba   本脚本下载的 micromamba 不在 PATH 上，它的 shell 也没有初始化过，所以先用它的完整
#                路径装上 shell hook，再 activate（直接写 micromamba activate 会报
#                "Shell not initialized"）；
#   conda/mamba  先 source 这个 conda 自己的 conda.sh，再 activate：在没有做过 conda init 的终端里
#                也成立。
# The "activate in an interactive terminal" line of the closing hints is written for the tool that
# was really used, as a command that can be pasted as it is:
#   micromamba   a micromamba this script downloaded is not on PATH and its shell was never
#                initialised, so the shell hook is installed through its full path first, then
#                activate (a bare "micromamba activate" ends in "Shell not initialized");
#   conda/mamba  this conda's own conda.sh is sourced first, then activate: that also holds in a
#                terminal where "conda init" never ran.
case "$(basename "$TOOL")" in
    micromamba)
        ACTIVATE_HINT="eval \"\$(\"$TOOL\" shell hook --shell bash)\" && micromamba activate \"$ENV_PREFIX\"" ;;
    *)
        if [ -f "$ROOT/etc/profile.d/conda.sh" ]; then
            ACTIVATE_HINT="source \"$ROOT/etc/profile.d/conda.sh\" && conda activate \"$ENV_PREFIX\""
        else
            ACTIVATE_HINT="conda activate \"$ENV_PREFIX\""
        fi ;;
esac
say "bash in_env.sh python check_env.py"
bash "$HERE/in_env.sh" python check_env.py || true

cat <<EOF

[中] 完成。之后有三种等价的运行方式：
[EN] Done. Three equivalent ways to run from here on:

  1) 不用激活，最省事（Cursor 任务用的就是这种）/ no activation needed (what the Cursor tasks use):
         bash "$HERE/in_env.sh" bash run_all.sh
         bash "$HERE/in_env.sh" python demo1_simple_md.py

  2) 在交互终端里激活（用完整路径，避免多个 conda 时找错）/ activate in an interactive terminal (by full path):
         $ACTIVATE_HINT
         cd "$HERE" && bash run_all.sh

  3) 从 Windows PowerShell / from Windows PowerShell:
         wsl.exe --cd "<this folder as a Windows path>" -- bash in_env.sh bash run_all.sh
EOF
