#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ==============================================================================================
# in_env.sh -- 在 cuPotential 的 conda 环境里运行一条命令 / run one command inside the cuPotential env
# ==============================================================================================
# [中文]
# 为什么需要它：Cursor 的任务、Windows 一侧的 wsl.exe 这类"非交互"启动方式不会执行 conda activate，
# 而 AmberTools（给配体算 AM1-BCC 电荷）依赖激活脚本设置的 AMBERHOME 和 PATH。本项目里不经过交互
# 终端、又要用这个环境的入口（.vscode/tasks.json 里除了"建环境"和"构建演示页面"之外的任务、
# run_all.sh 的自动重启、setup_env.sh 最后的体检）都经由本脚本启动。它做三件事：
#   1. 找到环境。按顺序试，第一个含有可执行的 bin/python 的目录胜出：
#        $CUPO_ENV_PREFIX -> .cupo_env 的第一行（setup_env.sh 写的）-> 几个常见的安装位置
#   2. 激活它：设置 CONDA_PREFIX、CONDA_DEFAULT_ENV、PATH，再执行环境里的
#      etc/conda/activate.d/*.sh。程序依赖的就是 conda activate 的这一部分；手写出来，对 conda、
#      mamba、micromamba 建的环境都适用，也不需要先 conda init。没有做的是 conda activate 里只服务于
#      交互终端的部分（提示符、CONDA_SHLVL、退出时的 deactivate）。最后设 PYTHONUNBUFFERED=1。
#   3. 切到本目录，用 exec 执行你给的命令。
#
# 保证（2026-11-26 在本机核对过）：
#   * 命令的工作目录是本目录，与从哪里启动无关，所以 "python check_env.py" 这样的相对路径总是对的。
#   * 命令的退出码原样返回（exec 之后本脚本的 shell 已经不存在）。demo 的三种退出码（0 = 完成，
#     3 = 跑完但记录了错误或拒绝，其他 = 崩溃；见 run_all.sh 开头）因此原样到达调用方。被信号
#     杀死时也一样，例如进程被 abort() 时的 134 —— run_all.sh 靠这个数认出 abort。
#   * 本脚本自己的退出码只有两个：2 = 没有给命令；1 = 找不到环境。两者都不是 0 或 3，所以按 demo
#     的约定来读的调用方不会把它们当成"跑完了"。
#   * 只改动传给命令的环境变量，不写任何文件，不用 GPU。
# 本机的情况：环境在 ~/miniconda3/envs/cupotential，由"常见位置"那一步找到；本机没有 .cupo_env
#   （它由 setup_env.sh 的最后一步写出，而本机的环境是手工执行同样的命令建的）。本机的 activate.d
#   里有 5 个 .sh 文件，其中 ambertools.sh 设置 AMBERHOME。
#
# [English]
# Why it exists: non-interactive launchers (Cursor tasks, wsl.exe from Windows) do not run
# `conda activate`, and AmberTools (AM1-BCC ligand charges) needs the AMBERHOME and PATH that the
# activation scripts set. Every entry point of this project that does not go through an interactive
# terminal and needs the environment (the tasks of .vscode/tasks.json other than "set up the
# environment" and "open the demo page", the self-restart of run_all.sh, the final check of
# setup_env.sh) starts through this script. It does three things:
#   1. finds the environment. Candidates are tried in order and the first directory with an
#      executable bin/python wins:
#        $CUPO_ENV_PREFIX -> the first line of .cupo_env (written by setup_env.sh) -> common places
#   2. activates it: CONDA_PREFIX, CONDA_DEFAULT_ENV, PATH, then the environment's
#      etc/conda/activate.d/*.sh. That is the part of `conda activate` programs depend on; done by
#      hand it works for conda, mamba and micromamba environments alike and needs no conda init.
#      What is left out is the part that only serves an interactive terminal (the prompt,
#      CONDA_SHLVL, the deactivate step on exit). Finally PYTHONUNBUFFERED=1 is set.
#   3. changes into this directory and runs the command you gave with exec.
#
# Guarantees (checked on this machine on 2026-11-26):
#   * The command's working directory is this directory wherever the launcher was started from, so
#     a relative path such as "python check_env.py" is always right.
#   * The command's exit status comes back unchanged (after exec the shell of this script no longer
#     exists). The three kinds of exit status of a demo (0 = complete, 3 = completed with a recorded
#     error or refusal, anything else = a crash; see the top of run_all.sh) therefore reach the
#     caller as they are. That includes death by a signal, e.g. 134 for a process ended by abort()
#     -- run_all.sh recognises an abort by that number.
#   * This script itself exits with two statuses only: 2 = no command given; 1 = no environment
#     found. Neither is 0 or 3, so a caller that reads the status by the convention of the demos
#     cannot take them for a completed run.
#   * Only the environment variables handed to the command are changed; no file is written and the
#     GPU is not used.
# On this machine: the environment is ~/miniconda3/envs/cupotential and is found by the "common
#   places" step; there is no .cupo_env here (the last step of setup_env.sh writes it, and the
#   environment of this machine was created by running the same commands by hand). activate.d holds
#   5 .sh files here, of which ambertools.sh sets AMBERHOME.
#
# 用法 / usage (WSL / Linux):
#     bash in_env.sh python check_env.py
#     bash in_env.sh python demo2_md_on_off.py
#     bash in_env.sh bash run_all.sh
#     bash in_env.sh python -m pytest tests -q
# 用法 / usage (Windows PowerShell, 或 Cursor 任务 / or a Cursor task):
#     wsl.exe --cd "<本目录的 Windows 路径 / this folder as a Windows path>" -- bash in_env.sh python check_env.py
# 从 Windows 启动时要知道的两件事 / two things to know when starting from Windows:
#   * 从 Git Bash 启动时，在命令前加 MSYS_NO_PATHCONV=1，不让它改写参数里的路径。
#     From Git Bash put MSYS_NO_PATHCONV=1 in front of the command, so that it does not rewrite the
#     paths inside the arguments.
#   * wsl.exe -- bash -c '... $VAR ...' 里的 $ 变量会被外层的 shell 先展开，到 WSL 里已经是空的
#     ：多步的 shell 逻辑请写进脚本文件，再用本脚本启动那个文件。
#     A $ variable inside wsl.exe -- bash -c '... $VAR ...' is expanded by the outer shell first and
#     arrives empty in WSL: put multi-step shell logic into a script file and start that file
#     through this launcher.
# ==============================================================================================
# -e 出错即停，-u 禁止未定义变量，pipefail 让管道里任何一段失败都算整条失败：
# 找环境这一步不该带着错继续往下走。
# -e stops on an error, -u forbids unset variables, pipefail makes any failing stage fail a
# pipeline: the search for the environment must not carry on past an error.
set -euo pipefail
# 本脚本所在的目录（绝对路径）。不用 $PWD：调用方的工作目录可以是任何地方。
# The directory of this script (absolute). Not $PWD: the caller's working directory can be anywhere.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$#" -eq 0 ]; then
    echo "[中] 用法：bash in_env.sh <命令> [参数...]   例如：bash in_env.sh python check_env.py"
    echo "[EN] usage: bash in_env.sh <command> [arguments...]   e.g.  bash in_env.sh python check_env.py"
    exit 2
fi

# ---- 1. 找到环境 / find the environment ----
# find_env：把第一个可用的环境目录打印到标准输出并返回 0；一个都没有时返回 1，什么也不打印。
# 顺序就是优先级：用户明确指定的（CUPO_ENV_PREFIX）最先，setup_env.sh 记录的其次，最后才是猜的位置。
# "可用"只看 bin/python 能不能执行，不检查里面装了什么 —— 那是 check_env.py 的事。
# find_env: prints the first usable environment directory on standard output and returns 0; returns
# 1 and prints nothing when there is none. The order is the priority: what the user names
# explicitly (CUPO_ENV_PREFIX) first, what setup_env.sh recorded second, guessed places last.
# "Usable" only means that bin/python is executable; what is installed inside is for check_env.py
# to judge.
find_env() {
    local candidate
    local recorded=""
    # 只读第一行：.cupo_env 的约定就是一行一个目录（见 setup_env.sh 第 4 步）。
    # First line only: by convention .cupo_env is one line holding one directory (step 4 of
    # setup_env.sh).
    [ -r "$HERE/.cupo_env" ] && recorded="$(head -n 1 "$HERE/.cupo_env")"
    for candidate in \
        "${CUPO_ENV_PREFIX:-}" \
        "$recorded" \
        "$HOME/miniconda3/envs/cupotential" \
        "$HOME/miniforge3/envs/cupotential" \
        "$HOME/mambaforge/envs/cupotential" \
        "$HOME/anaconda3/envs/cupotential" \
        "${MAMBA_ROOT_PREFIX:-$HOME/micromamba}/envs/cupotential"; do
        if [ -n "$candidate" ] && [ -x "$candidate/bin/python" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if ! ENV_PREFIX="$(find_env)"; then
    echo "[中] 找不到 conda 环境 cupotential。请先运行：bash setup_env.sh（或设置 CUPO_ENV_PREFIX=<环境目录>）。"
    echo "[EN] the conda environment cupotential was not found. Run: bash setup_env.sh (or set CUPO_ENV_PREFIX=<env directory>)."
    exit 1
fi

# ---- 2. 激活 / activate ----
# CONDA_PREFIX 必须在执行激活脚本之前导出：那些脚本用它拼路径（本机的 ambertools.sh 就是
# export AMBERHOME=${CONDA_PREFIX}）。PATH 把环境的 bin 放在最前面，python 才解析到环境里的那个。
# CONDA_PREFIX has to be exported before the activation scripts run: they build their paths from it
# (ambertools.sh on this machine is `export AMBERHOME=${CONDA_PREFIX}`). The environment's bin goes
# to the front of PATH so that `python` resolves to the one inside the environment.
export CONDA_PREFIX="$ENV_PREFIX"
export CONDA_DEFAULT_ENV="$(basename "$ENV_PREFIX")"
export PATH="$ENV_PREFIX/bin:$PATH"
# 激活脚本是别的包写的，按交互 shell 的习惯写成：可能读取未定义的变量（-u 下报错），也可能有返回非零
# 的命令（-e 下直接退出）。在这里它们是被 source 进来的，一出错连本脚本一起结束，所以 source 期间把
# -e 和 -u 都关掉，之后再恢复。这是预防：本机的 5 个脚本里哪一个真会触发，没有逐个试过。
# The activation scripts belong to other packages and are written for interactive shells: they may
# read unset variables (an error under -u) and may run commands that return non-zero (an exit under
# -e). They are sourced here, so such an error would end this launcher too; hence both -e and -u
# are off while they are sourced and restored afterwards. This is a precaution: which of the 5
# scripts on this machine would really trip was not tried one by one.
set +eu
# 目录不存在或没有 .sh 文件时，通配符原样留下，[ -r ] 为假，循环体什么也不做。
# When the directory is missing or holds no .sh file the pattern stays as it is, [ -r ] is false
# and the loop body does nothing.
for script in "$ENV_PREFIX"/etc/conda/activate.d/*.sh; do
    # shellcheck disable=SC1090
    [ -r "$script" ] && . "$script"
done
set -eu

# Python 的输出不缓冲：stdout 不是终端时（被别的程序捕获、接了管道、重定向到日志文件），Python 默认按块
# 缓冲，进度要等很久才出现；进程被 abort()（见 check_env.py 里 CUDA JIT 缓存一项）时缓冲区里的内容还会
# 全部丢失。
# Unbuffered Python output: whenever stdout is not a terminal (captured by another program, piped,
# redirected to a log file) Python block-buffers it, so progress shows up late; and when the process
# is abort()ed (see the CUDA JIT cache item of check_env.py) whatever sits in the buffer is lost.
export PYTHONUNBUFFERED=1

# ---- 3. 运行 / run ----
# exec 用命令取代本 shell，而不是把它当子进程：退出码和信号不经转手，原样到达调用方。
# exec replaces this shell with the command instead of running it as a child: exit status and
# signals reach the caller first-hand.
cd "$HERE"
exec "$@"
