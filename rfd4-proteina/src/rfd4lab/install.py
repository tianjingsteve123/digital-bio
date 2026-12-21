"""
rfd4lab.install — 官方安装配方（只打印，不执行）/ the official install recipe, print-only
====================================================================================

上游 ``rfd4_laptop.py`` 里 ``cmd_install()`` 的移植。**本模块永远不动你的系统**：它只把
官方安装步骤打印出来给你粘贴。上游留了 ``--run`` 的口子，这里连口子都不留 —— 这些命令
只在 Linux x86_64 + NVIDIA 主机上成立，在 Windows 上执行只会制造半装不装的环境。

A port of upstream's ``cmd_install()``. **This module never mutates your system**: it prints
the official steps for you to paste. Upstream kept a ``--run`` escape hatch; this port does
not, because the recipe is only valid on a Linux x86_64 + NVIDIA host and running it on
Windows would only half-create an environment.

★ 安全要点，必须原样保留 ★
    官方安装文档要求**先**把 pip 升级到 26.2.2（2026-10 的 CA 事件），并给了一条带 sha256
    校验的固定 wheel 地址。那一行必须从官方页面**直接复制**，不能从本脚本（或任何二手转述）
    里复制 —— 转述过的哈希值没有任何安全意义。本模块因此只给出官网链接，不复述那一行。
★ The security point this port must keep verbatim ★ The official docs require upgrading pip
    to 26.2.2 FIRST (the Oct 2026 CA incident) via a hash-pinned wheel URL. That line must be
    copied straight from the official page, never from this script or any other second-hand
    transcription — a transcribed hash proves nothing. So this module prints the link, not
    the line.

命令拆分 / command split: :func:`install_lines` 是纯函数，返回 ``list[str]``，可在 Windows 上
无 GPU 单测；:func:`install` 只负责探测与打印。
:func:`install_lines` is pure and returns ``list[str]`` so it is unit-testable on Windows with
no GPU; :func:`install` only probes and prints.
"""

from __future__ import annotations

import os
from typing import Final

# doctor 既是「探测」的归属地，也是 GPU 探针的唯一实现：安装配方要按驱动选 cu126/cu132，
# 复用它而不是再抄一份 nvidia-smi 解析。
# doctor owns probing and holds the only nvidia-smi parser; the recipe needs the driver to
# pick cu126 vs cu132, so reuse it rather than carrying a second copy.
from rfd4lab.console import C, info, rule, warn
from rfd4lab.constants import GIT_REPO
from rfd4lab.doctor import cuda_major_from_driver, nvidia_smi

__all__ = ["install", "install_lines"]

#: 判断不出驱动时的默认 CUDA 大版本。选 13 而不是 12：新驱动是多数，
#: 而装错方向的代价是对称的（都要重装），所以按概率选。
#: The CUDA major assumed when the driver cannot be read. 13, not 12: recent drivers dominate
#: and guessing wrong costs a reinstall either way, so pick on likelihood.
_DEFAULT_CUDA_MAJOR: Final[int] = 13

#: 官方安装文档 —— pip 26.2.2 那一行必须从这里复制 / copy the pip 26.2.2 line from here.
_INSTALL_DOC_URL: Final[str] = "https://rfd4-proteina.org/latest/installation.html"


def _profile(cuda_major: int) -> tuple[str, str]:
    """CUDA 大版本 → (extra, torch backend) / CUDA major -> the extra and the torch backend."""
    # 只有 13 走 cu132，其余一律 cu126 —— 与上游 cmd_install 的三元式逐字一致。
    # Only 13 maps to cu132; everything else falls back to cu126, exactly as upstream's
    # `"cu132" if cuda_major == 13 else "cu126"`.
    return f"all-cuda{cuda_major}", ("cu132" if cuda_major == 13 else "cu126")


def install_lines(cuda_major: int | None) -> list[str]:
    """安装配方的文本行；None 按 CUDA 13 处理 / the recipe's lines, None treated as CUDA 13.

    '#' 开头是注释行，'' 是空行，其余是可直接粘贴的命令 / '#' comments, '' blanks, else commands.
    """
    major = _DEFAULT_CUDA_MAJOR if cuda_major is None else cuda_major
    extra, backend = _profile(major)
    return [
        "# 1) 克隆仓库 / clone",
        f"git clone --depth 1 {GIT_REPO}",
        "cd RFD4-Proteina",
        "",
        "# 2) 一键安装（建 .venv、装依赖、下载权重、设置 DATA_PATH）",
        "#    One-shot setup: venv + deps + weights + DATA_PATH",
        "make setup",
        "source .venv/bin/activate",
        "",
        "# --- 或者 / or: 直接从 PyPI 装（不含仓库里的 benchmark 数据） ---",
        "#",
        # ★ 这六行是整份配方里唯一关乎安全的部分，一个字都不能省 ★
        # ★ These six lines are the only security-relevant part of the recipe; keep every word ★
        "# ⚠️ 官方安装文档要求**先**把 pip 升级到 26.2.2（2026-10 的 CA 事件），",
        "#    并给了一条带 sha256 校验的固定 wheel 地址。那一行请直接从官方页面",
        "#    复制，不要从本脚本转述的版本复制：",
        f"#      {_INSTALL_DOC_URL}",
        "# ⚠️ The official docs require upgrading pip to 26.2.2 FIRST (Oct 2026 CA",
        "#    incident), via a hash-pinned wheel URL. Copy that line from the",
        "#    official page above — not from a second-hand transcription.",
        "#",
        "# 升级 pip 之后 / after the pip upgrade:",
        'pip install "uv>=0.13.4"',
        "uv venv --python 3.12 && source .venv/bin/activate",
        f'uv pip install --torch-backend {backend} "rfd4-proteina[{extra}]"',
        "",
        "# 3) 设置数据目录并下载权重 + 小测试数据集",
        "#    Set the data dir, download weights + the tiny test dataset",
        'export DATA_PATH="${DATA_PATH:-$PWD/data_path}"',
        './scripts/download_assets.sh "$DATA_PATH" --with-test-dataset --skip-of3',
        "",
        "# 4) 冒烟测试 / smoke test",
        "rfd4-generate --help",
    ]


def install(cuda_major: int | None = None) -> int:
    """打印官方安装配方，永不执行；总是返回 0 / print the recipe, never run it; always 0. 写 stdout."""
    if cuda_major is None:
        # 没显式指定就按本机驱动猜一个，和上游 cmd_install 的行为一致。
        # Infer from the local driver when not pinned explicitly, as upstream's cmd_install does.
        gpus = nvidia_smi()
        cuda_major = cuda_major_from_driver(gpus[0]["driver"]) if gpus else None
    if cuda_major is None:
        warn(
            f"无法判断 CUDA 版本，默认按 CUDA {_DEFAULT_CUDA_MAJOR} 给命令 / "
            f"cannot infer the CUDA version, assuming {_DEFAULT_CUDA_MAJOR}"
        )
        cuda_major = _DEFAULT_CUDA_MAJOR

    extra, backend = _profile(cuda_major)

    print()
    rule(f"安装步骤 / install recipe (CUDA {cuda_major})")
    print()
    info(f"目标 / target: rfd4-proteina[{extra}]  ·  torch backend {backend}")
    print()

    for line in install_lines(cuda_major):
        # 注释行排成 DIM，和上游一致：命令要显眼，解释要退后。
        # Comments render DIM exactly as upstream: the commands lead, the prose recedes.
        if line.startswith("#"):
            print(f"{C.DIM}  {line}{C.OFF}")
        elif line:
            print(f"  {line}")
        else:
            print()
    print()

    rule()
    warn("本子命令只负责打印。请在 Linux x86_64 + NVIDIA 机器上手动执行上面的步骤。")
    warn("This subcommand only prints. Run the steps on a Linux x86_64 + NVIDIA host.")
    if os.name == "nt":
        # 上面全是 bash（source / export / ./scripts/...），在 PowerShell 里逐条都会失败。
        # Windows 用户需要听到的不是「失败了」，而是「到 WSL2 里去跑」。
        # The recipe is bash throughout (source / export / ./scripts/...) and fails line by line
        # in PowerShell. What a Windows user needs to hear is "run it inside WSL2", not "error".
        print()
        # 中英各一行，和上面两条 warn 一样 —— console.warn 不折行，长句会直接出血。
        # One line per language, like the two warns above: console.warn does not wrap.
        warn("检测到 Windows：上面是 bash 命令，请在 WSL2 (Ubuntu) 里跑，驱动装在 Windows 侧。")
        warn("Windows detected: the recipe is bash — run it inside WSL2, driver on the host.")
        info("本仓库的复现不需要这一套 / this repo's reproduction needs none of it: run_demo.py")
    print()
    info("注：跳过某些步骤可用 bash setup.sh --skip-weights / --skip-benchmarks / --skip-of3")
    info("Note: bash setup.sh --skip-weights / --skip-benchmarks / --skip-of3")
    print()
    return 0
