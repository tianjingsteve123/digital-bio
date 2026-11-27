"""
rfd4lab.doctor — 环境自检 / cross-platform preflight
====================================================================================

上游 ``rfd4_laptop.py`` 里 ``collect_checks()`` + ``cmd_doctor()`` 的忠实移植：每一条检查、
每一条 fix 提示都保留。两处**刻意**的改动，都是为了让它在 Windows 上说人话而不是崩掉：

  1. 非 Linux 主机的「操作系统」判为 **fail**；Windows 给 WSL2 的修法。上游那句
     「驱动装在 Windows 侧、不要装进 WSL」原本挂在 ``system == "Linux"`` 的 WSL 分支里，
     Windows 用户**永远看不到**，所以这里把它并进 Windows 的 fix 文案。
  2. 多出一条「本仓库复现 / this reproduction」检查。官方 CLI 跑不了 ≠ 什么都跑不了：
     ``rfd4lab.model`` 是纯 CPU 的参考实现，在 Windows 上照样训练、采样、出图。
     没有这一条，用户看完满屏 fail 会以为整个仓库都是废的 —— 这是本模块最重要的一行。

A faithful port of upstream's ``collect_checks()`` + ``cmd_doctor()`` — every check and
every fix hint is kept. Two deliberate changes, both so this speaks plainly on Windows
instead of crashing: the OS check *fails* off Linux and carries upstream's
driver-goes-on-the-Windows-side hint (upstream gated it behind ``system == "Linux"``, so no
Windows user ever saw it), and an extra "this reproduction" check states that
``rfd4lab.model`` runs natively on CPU regardless.

依赖 / dependencies: 只用标准库 —— ``import rfd4lab.doctor`` 必须在零第三方依赖下成功，
torch 只在 :func:`_check_torch` 里惰性探测。终端编码（Windows 的 cp1252/cp936 写不出中文）
由 ``rfd4lab.console`` 在 import 时统一解决，本模块不再重复处理。
Stdlib only: importing this module must work with zero third-party packages, and torch is
probed lazily inside :func:`_check_torch`. Terminal encoding — a Windows console cannot
encode Chinese — is handled once by ``rfd4lab.console`` at import; not repeated here.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from rfd4lab.console import C, err, info, ok, rule, warn
from rfd4lab.constants import PY_MAX_EXCL, PY_MIN, VENV_GB, WEIGHTS_GB

__all__ = [
    "Check",
    "collect_checks",
    "cuda_major_from_driver",
    "doctor",
    "nvidia_smi",
    "render_checks",
]


# ==============================================================================================
# 0. 判据阈值 / decision thresholds
#
# 上游把这些数字直接写在 collect_checks() 的函数体里。搬出来具名是因为它们是**判据**，
# 要调就调这一处。注意：它们是上游 doctor 的启发式，不是 §1 的架构事实，所以不进 constants.py。
# Upstream inlines these in collect_checks(). Named here because they are the decision
# thresholds and this is the one place to tune them. They are upstream doctor heuristics, not
# §1 architecture facts, so they do not belong in constants.py.
# 核实来源：上游 collect_checks() / verified against upstream collect_checks().
# ==============================================================================================

#: nvidia-smi 超时。驱动挂死时 nvidia-smi 会一直卡着，自检绝不能跟着卡死。
#: nvidia-smi timeout: the binary hangs when the driver wedges, and preflight must not.
_SMI_TIMEOUT_S: Final[int] = 20

#: 驱动大版本 → CUDA 大版本的启发式分界 / driver-major cutoffs for the CUDA-major heuristic.
_DRIVER_CUDA13_MIN: Final[int] = 580
_DRIVER_CUDA12_MIN: Final[int] = 525

#: 显存分档（GB）/ VRAM tiers in GB: >=15 够用，>=10 紧张，再低不建议。
_GPU_COMFORTABLE_GB: Final[float] = 15.0
_GPU_LAPTOP_TIER_GB: Final[float] = 20.0
_GPU_TIGHT_GB: Final[float] = 10.0

#: 磁盘要在「权重 + 环境」之外再留的余量 / headroom demanded beyond weights + venv.
_DISK_HEADROOM_GB: Final[float] = 10.0

#: fix 文案折行宽度；与上游 cmd_doctor 的 textwrap.wrap(width=84) 一致。
#: Fix-hint wrap width, matching upstream cmd_doctor's textwrap.wrap(width=84).
_FIX_WRAP: Final[int] = 84

#: Ada Lovelace 的 compute capability 前缀 / the Ada Lovelace compute-capability prefix.
_ADA_CC_PREFIX: Final[str] = "8.9"

#: 报告里的状态符号 / the report's status glyphs, as upstream printed them.
_SYMBOLS: Final[dict[str, str]] = {"ok": "✓", "warn": "!", "fail": "✗"}
_SYMBOL_COLOURS: Final[dict[str, str]] = {"ok": C.GREEN, "warn": C.YELLOW, "fail": C.RED}


# ==============================================================================================
# 1. 探针 / probes
# ==============================================================================================


@dataclass(frozen=True)
class Check:
    """一条自检结果 / one preflight result: 名称、ok|warn|fail、细节、怎么修。"""

    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str
    fix: str = ""  # 怎么修 / how to fix


def _run_smi(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
    """跑一次 nvidia-smi 查询；任何失败返回 None / one nvidia-smi query, None on any failure."""
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            # 显式 utf-8：nvidia-smi 的输出是 ASCII，但按 Windows 本地代码页解码可能抛
            # UnicodeDecodeError，而 nvidia_smi() 的契约是「永不抛异常」。
            # Explicit utf-8: nvidia-smi emits ASCII, but decoding through the Windows locale
            # codepage can raise UnicodeDecodeError, and nvidia_smi() must never raise.
            encoding="utf-8",
            errors="replace",
            timeout=_SMI_TIMEOUT_S,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        # SubprocessError 是 TimeoutExpired 的父类；OSError 覆盖「文件在但执行不了」。
        # SubprocessError is TimeoutExpired's parent; OSError covers present-but-unexecutable.
        return None


def nvidia_smi() -> list[dict[str, str]]:
    """每块 GPU 一个 dict(name, mem_mib, driver, cc)；没有 nvidia-smi 返回 []，永不抛异常."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    query = "name,memory.total,driver_version,compute_cap"
    out = _run_smi([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    if out is None:
        return []
    if out.returncode != 0:
        # 老驱动不认识 compute_cap，会让整条查询失败 —— 退回不带它的查询，
        # 而不是干脆放弃 GPU 检查（少一个 sm_xx 标签，总比整块卡消失好）。
        # Older drivers reject compute_cap and fail the whole query; retry without it rather
        # than dropping the GPU check — losing the sm_xx label beats losing the card.
        out = _run_smi(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
        )
        if out is None or out.returncode != 0:
            return []
    gpus: list[dict[str, str]] = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        # 少于 3 段说明这行不是 GPU 记录（驱动警告、空行），跳过而不是报错。
        # Fewer than 3 fields means the line is not a GPU record (a driver warning, a blank).
        if len(parts) < 3:
            continue
        gpus.append(
            {
                "name": parts[0],
                "mem_mib": parts[1],
                "driver": parts[2],
                "cc": parts[3] if len(parts) > 3 else "",
            }
        )
    return gpus


def cuda_major_from_driver(driver: str) -> int | None:
    """驱动版本 → CUDA 大版本的启发式 / heuristic driver -> CUDA major; None when unknown."""
    # 启发式，不是权威映射表 —— 只用来建议装 cu126 还是 cu132，不做任何硬判断。
    # A heuristic, not an authoritative table: it only suggests cu126 vs cu132.
    m = re.match(r"(\d+)", driver or "")
    if not m:
        return None
    major = int(m.group(1))
    if major >= _DRIVER_CUDA13_MIN:
        return 13
    if major >= _DRIVER_CUDA12_MIN:
        return 12
    return None


# ==============================================================================================
# 2. 各项检查 / the individual checks
#
# 上游是一个 200 行的 collect_checks()。这里按「一项检查一个函数」拆开，因为每一项都要能
# 单独 monkeypatch 来测；collect_checks() 只负责把它们串起来，顺序与上游逐条一致。
# Upstream is one 200-line collect_checks(). Split one-function-per-check so each can be
# monkeypatched in isolation; collect_checks() only sequences them, in upstream's order.
# ==============================================================================================


def _check_os() -> list[Check]:
    """操作系统 / 架构 / WSL，外加本仓库的 CPU 复现说明 / OS, arch, WSL + this repo's CPU note."""
    checks: list[Check] = []
    system, machine = platform.system(), platform.machine()

    if system == "Linux" and machine == "x86_64":
        checks.append(Check("操作系统 / OS", "ok", f"{system} {machine}"))
    elif system == "Linux":
        checks.append(
            Check(
                "操作系统 / OS",
                "warn",
                f"{system} {machine}",
                "官方只认证 x86_64；aarch64 有 wheel 但未认证 / "
                "only x86_64 is qualified; aarch64 wheels exist but are unqualified",
            )
        )
    elif system == "Windows":
        # ★ 上游把「驱动装在 Windows 侧」这句写在 WSL 分支里，而那个分支只在 Linux 上执行，
        # 结果最需要它的 Windows 用户反而看不到。这里把两句话合成一条 fix。
        # ★ Upstream put "install the driver on the Windows side" in the WSL branch, which only
        # runs on Linux — so the Windows users who need it most never saw it. Merged here.
        checks.append(
            Check(
                "操作系统 / OS",
                "fail",
                f"{system} {machine}",
                "RFD4-Proteina 官方 CLI 不支持 Windows 原生运行：请用 WSL2 (Ubuntu)，"
                "并把 NVIDIA 驱动装在 Windows 侧，不要在 WSL 里面装驱动。 / "
                "The official CLI does not run natively on Windows: use WSL2 (Ubuntu); "
                "install the NVIDIA driver on the Windows side, not inside WSL.",
            )
        )
    else:
        checks.append(
            Check(
                "操作系统 / OS",
                "fail",
                f"{system} {machine}",
                "RFD4-Proteina 不支持 macOS 原生运行；请用一台远程 Linux 机器。 / "
                "Not supported natively on macOS; use a remote Linux host.",
            )
        )

    # ★ 这一条是本移植加的，上游没有 ★
    # 无条件出现：它在任何平台上都成立，而在 Windows/macOS 上它是唯一能阻止用户把
    # 「官方 CLI 跑不了」误读成「这个仓库跑不了」的那句话。
    # ★ Added by this port, not upstream ★ Emitted unconditionally because it is true on every
    # platform, and off Linux it is the one line that stops "the official CLI will not run"
    # from reading as "nothing in this repo runs".
    checks.append(
        Check(
            "本仓库复现 / this reproduction",
            "ok",
            # detail 不会被折行（只有 fix 会），所以这里手动断成中英两行，
            # 让它在 100 列终端里也不出血。渲染时每行各自缩进。
            # detail is never wrapped (only fix is), so split the bilingual text by hand to
            # keep it inside a 100-column terminal; the renderer indents each line.
            "rfd4lab.model 纯 CPU 可跑：训练、采样、写 PDB/CIF、出可视化，不依赖上面任何一项\n"
            "rfd4lab.model runs natively on CPU: train, sample, write PDB/CIF, visualize",
            "上面的 fail 只挡住**官方 CLI**，不挡本仓库：python run_demo.py / "
            "The failures above block the OFFICIAL CLI only, not this repo: python run_demo.py",
        )
    )

    # WSL2 是 Windows 用户的正解，跑在里面时值得单独确认一声。
    # WSL2 is the right answer for Windows users; worth confirming explicitly from inside it.
    if system == "Linux":
        rel = platform.release().lower()
        if "microsoft" in rel or "wsl" in rel:
            checks.append(
                Check(
                    "WSL",
                    "ok",
                    f"检测到 WSL / WSL detected ({platform.release()})",
                    "确保已装 Windows 版 NVIDIA 驱动（不要在 WSL 内装驱动） / "
                    "Install the NVIDIA driver on Windows, not inside WSL.",
                )
            )
    return checks


def _check_python() -> Check:
    """解释器版本是否落在 [PY_MIN, PY_MAX_EXCL) / interpreter version against the pinned range."""
    v = sys.version_info
    vs = f"{v.major}.{v.minor}.{v.micro}"
    if PY_MIN <= (v.major, v.minor) < PY_MAX_EXCL:
        return Check("Python", "ok", vs)
    return Check(
        "Python",
        "fail",
        vs,
        f"官方 CLI 需要 >={PY_MIN[0]}.{PY_MIN[1]},<{PY_MAX_EXCL[0]}.{PY_MAX_EXCL[1]}，"
        f"用 uv venv --python 3.12 建环境（本仓库自己的复现不受此限制） / "
        f"the official CLI needs that range — create one with: uv venv --python 3.12 "
        f"(this repo's own reproduction is not bound by it)",
    )


def _check_gpu() -> list[Check]:
    """GPU 清单、Ada 架构提示、驱动 → CUDA 配置建议 / GPUs, the Ada note, the CUDA profile hint."""
    gpus = nvidia_smi()
    if not gpus:
        return [
            Check(
                "NVIDIA GPU",
                "fail",
                "未找到 nvidia-smi / nvidia-smi not found",
                "模型生成必须有 NVIDIA GPU；CPU 只能做预处理 / "
                "Generation requires an NVIDIA GPU; CPU is preprocessing-only.",
            )
        ]

    checks: list[Check] = []
    for i, g in enumerate(gpus):
        try:
            mem_gb = int(g["mem_mib"]) / 1024.0
        except (ValueError, KeyError):
            # 卡在、但显存读不出来：按 0 走 warn 分支，总比整条检查消失好。
            # A card we cannot size: fall through as 0 and warn, rather than dropping the check.
            mem_gb = 0.0
        cc = g.get("cc", "")
        label = f"GPU{i}: {g['name']} · {mem_gb:.1f} GB · driver {g['driver']}"
        if cc:
            label += f" · sm_{cc.replace('.', '')}"

        if mem_gb >= _GPU_COMFORTABLE_GB:
            status, fix = "ok", ""
            if mem_gb < _GPU_LAPTOP_TIER_GB:
                fix = (
                    "16 GB 档：推理很宽裕；微调请用 LoRA + batch_size=1 / "
                    "16 GB tier: inference is comfortable; fine-tune with LoRA + batch_size=1."
                )
        elif mem_gb >= _GPU_TIGHT_GB:
            status = "warn"
            fix = (
                "显存偏小：只跑短序列推理，微调用 lora.r=4 并缩小 crop / "
                "Tight: short-sequence inference only; fine-tune with lora.r=4 and smaller crops."
            )
        else:
            status = "warn"
            fix = (
                "显存不足以稳定运行；建议换卡或用 NIM/云端 / "
                "Likely insufficient; consider another GPU or the hosted NIM."
            )
        checks.append(Check(f"GPU {i}", status, label, fix))

    first_cc = gpus[0].get("cc", "")
    if first_cc.startswith(_ADA_CC_PREFIX):
        checks.append(
            Check(
                "GPU 架构 / arch",
                "ok",
                "Ada Lovelace (sm_89)",
                "同架构的 L40S / RTX 6000 Ada 在官方认证列表内 / "
                "Same-arch L40S and RTX 6000 Ada are on the qualified list.",
            )
        )

    cuda_major = cuda_major_from_driver(gpus[0]["driver"])
    if cuda_major == 13:
        checks.append(
            Check(
                "CUDA 配置 / profile",
                "ok",
                "驱动支持 CUDA 13 / driver supports CUDA 13",
                "装 [all-cuda13]（含 BioIR 加速后端） / "
                "install [all-cuda13] (includes the BioIR backend)",
            )
        )
    elif cuda_major == 12:
        checks.append(
            Check(
                "CUDA 配置 / profile",
                "warn",
                "驱动只到 CUDA 12 / driver supports CUDA 12 only",
                "装 [all-cuda12]；注意 BioIR 加速后端仅 CUDA 13 可用 / "
                "install [all-cuda12]; the BioIR backend is CUDA-13 only",
            )
        )
    else:
        checks.append(
            Check(
                "CUDA 配置 / profile",
                "warn",
                f"无法从驱动 {gpus[0]['driver']} 判断 / "
                f"cannot infer from driver {gpus[0]['driver']}",
                "手动确认后选择 [all-cuda12] 或 [all-cuda13] / "
                "check manually, then pick [all-cuda12] or [all-cuda13]",
            )
        )
    return checks


def _check_torch() -> Check:
    """torch 是否可用、是不是 CUDA 版、设备算力与余量 / torch build, CUDA availability, headroom."""
    try:
        # 惰性 import：本模块的契约是「零第三方依赖也能 import」，torch 只在**调用时**探测。
        # Lazy import: this module must import with zero third-party packages, so torch is
        # probed at call time only.
        import torch
    except ImportError:
        return Check(
            "PyTorch",
            "warn",
            "未安装 / not installed",
            "随 rfd4-proteina 一起装，会钉到 torch 2.14.1 / "
            "installed with rfd4-proteina, pinned to torch 2.14.1",
        )

    detail = f"torch {torch.__version__}, CUDA {torch.version.cuda}"
    if not torch.cuda.is_available():
        return Check(
            "PyTorch",
            "warn",
            detail + ", CUDA 不可用 / CUDA unavailable",
            "装的可能是 CPU 版 torch；本仓库的复现用 CPU 版就够 / "
            "you may have the CPU-only build — this repo's reproduction is fine with it",
        )
    try:
        cap = torch.cuda.get_device_capability(0)
        detail += f", device sm_{cap[0]}{cap[1]}"
        free_b, total_b = torch.cuda.mem_get_info(0)
        detail += f", free {free_b / 1e9:.1f}/{total_b / 1e9:.1f} GB"
    except Exception as exc:  # pragma: no cover - 驱动行为千奇百怪 / driver quirks
        # 设备查询失败不该让整条检查消失：把异常文本挂进 detail，照常报 ok。
        # A failed device query must not delete the check: surface the error and still report.
        detail += f" (查询设备失败 / device query failed: {exc})"
    return Check("PyTorch", "ok", detail)


def _check_cli() -> Check:
    """官方 rfd4-generate / rfd4-train 入口是否在 PATH 上 / are the official entry points present."""
    gen = shutil.which("rfd4-generate")
    train = shutil.which("rfd4-train")
    if gen and train:
        return Check("rfd4-proteina", "ok", f"rfd4-generate={gen}\n      rfd4-train={train}")
    if gen or train:
        return Check(
            "rfd4-proteina",
            "warn",
            "命令行入口不完整 / incomplete CLI entry points",
            "重装：uv pip install 'rfd4-proteina[all-cuda13]' / reinstall",
        )
    return Check(
        "rfd4-proteina",
        "warn",
        "未安装 / not installed",
        # 上游写的是 `python rfd4_laptop.py install --print-only`；本仓库把三个脚本并成了一个
        # CLI，所以命令改名，语义不变（都只打印安装步骤，绝不执行）。
        # Upstream said `python rfd4_laptop.py install --print-only`; this repo folds the three
        # scripts into one CLI, so the command is renamed — same semantics (print, never run).
        "跑 `python -m rfd4lab install` 看安装命令 / run `python -m rfd4lab install`",
    )


def _check_data_path(data_path: str | None) -> Check:
    """DATA_PATH 是否设置且存在 / whether DATA_PATH is set and points somewhere."""
    if not data_path:
        return Check(
            "DATA_PATH",
            "warn",
            "未设置 / unset",
            'export DATA_PATH="$PWD/data_path"，并与 .env.local 保持一致 / '
            "keep it consistent with .env.local",
        )
    p = Path(data_path)
    if p.exists():
        return Check("DATA_PATH", "ok", str(p))
    return Check(
        "DATA_PATH",
        "warn",
        f"{p}（不存在 / missing）",
        "会在下载资产时自动创建 / created on asset download",
    )


def _check_hf_auth() -> Check:
    """HuggingFace 是否已登录 / HF auth state, because the weights repo may be gated."""
    # 权重仓库可能是受限仓库，没登录要到下载的最后一步才失败，提前查省时间。
    # The weights repo may be gated; checking now beats failing at the last download step.
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        return Check("HuggingFace 认证 / auth", "ok", "环境变量 HF_TOKEN 已设置 / HF_TOKEN set")
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        return Check(
            "HuggingFace 认证 / auth", "ok", f"token 文件存在 / token file at {token_file}"
        )
    return Check(
        "HuggingFace 认证 / auth",
        "warn",
        "未登录 / not logged in",
        "`hf auth login`，或 export HF_TOKEN=... / run `hf auth login`",
    )


def _check_disk(data_path: str | None) -> Check:
    """DATA_PATH（或 cwd）所在盘的剩余空间 / free space on the DATA_PATH (or cwd) volume."""
    target = Path(data_path) if data_path else Path.cwd()
    probe = target
    # DATA_PATH 还没建出来时，沿父目录上溯到第一个存在的目录再问空间。
    # When DATA_PATH does not exist yet, walk up to the first directory that does.
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_gb = shutil.disk_usage(probe).free / 1e9
    except OSError as exc:
        return Check("磁盘空间 / disk", "warn", f"查询失败 / query failed: {exc}")
    need = WEIGHTS_GB + VENV_GB
    if free_gb >= need + _DISK_HEADROOM_GB:
        return Check("磁盘空间 / disk", "ok", f"{free_gb:.0f} GB 可用 / free")
    if free_gb >= need:
        return Check(
            "磁盘空间 / disk",
            "warn",
            f"{free_gb:.0f} GB 可用 / free",
            f"权重 ~{WEIGHTS_GB} GB + 环境 ~{VENV_GB} GB，再加数据集会很紧 / "
            f"weights + venv alone; datasets will squeeze this",
        )
    return Check(
        "磁盘空间 / disk",
        "fail",
        f"{free_gb:.0f} GB 可用 / free",
        f"至少需要 ~{need:.0f} GB / need at least ~{need:.0f} GB",
    )


def collect_checks() -> list[Check]:
    """跑一遍全部自检 / run every preflight check; returns Checks in upstream's order, never raises."""
    # DATA_PATH 读一次给两处用：磁盘检查要在它指向的盘上问空间，不是在 cwd 上。
    # Read DATA_PATH once for both users: the disk check must measure the volume it points at.
    data_path = os.environ.get("DATA_PATH")
    checks: list[Check] = []
    checks.extend(_check_os())
    checks.append(_check_python())
    checks.extend(_check_gpu())
    checks.append(_check_torch())
    checks.append(_check_cli())
    checks.append(_check_data_path(data_path))
    checks.append(_check_hf_auth())
    checks.append(_check_disk(data_path))
    return checks


# ==============================================================================================
# 3. 渲染 / rendering
# ==============================================================================================


def render_checks(checks: list[Check]) -> int:
    """打印整份报告（含结论）并返回 fail 条数 / print the report + verdict; returns the fail count."""
    symbols = {k: f"{_SYMBOL_COLOURS[k]}{v}{C.OFF}" for k, v in _SYMBOLS.items()}

    for c in checks:
        # status 用 get 兜底：外部构造的 Check 写错 status 不该让报告崩在符号表上。
        # .get() guards the glyph lookup: a hand-built Check with a bad status must not crash.
        _print(f"  {symbols.get(c.status, c.status)} {C.BOLD}{c.name}{C.OFF}")
        for line in c.detail.splitlines():
            _print(f"      {line}")
        if c.fix:
            for line in textwrap.wrap(c.fix, width=_FIX_WRAP):
                _print(f"      {C.DIM}→ {line}{C.OFF}")
        _print()

    n_fail = sum(1 for c in checks if c.status == "fail")
    n_warn = sum(1 for c in checks if c.status == "warn")

    rule("结论 / verdict")
    if n_fail:
        err(
            f"{n_fail} 项阻断性问题，{n_warn} 项警告 / "
            f"{n_fail} blocking issue(s), {n_warn} warning(s)"
        )
        _print()
        info("阻断项必须先解决，否则**官方 CLI** 跑不起来。")
        info("Blocking issues must be resolved before the OFFICIAL CLI will run.")
        # 永远给一条出路。在 Windows 上这三行是全篇最重要的输出：阻断的是官方 CLI，
        # 不是这个仓库 —— 少了它，用户会直接关掉终端。
        # Always leave an exit. On Windows these lines are the most important output in the
        # report: what is blocked is the official CLI, not this repo. Without them, users quit.
        info("本仓库的复现不受影响 / this repo's reproduction is unaffected: python run_demo.py")
    elif n_warn:
        warn(f"{n_warn} 项警告，无阻断项 / {n_warn} warning(s), nothing blocking")
        _print()
        info("可以继续，但建议先看一眼上面的 → 建议。")
        info("You can proceed; skim the → hints above first.")
    else:
        ok("全部通过 / all clear")
        _print()
        info("下一步 / next: python -m rfd4lab spec monomer --length 100 -o specs/monomer.yaml")
    _print()
    return n_fail


def doctor(as_json: bool = False) -> int:
    """跑完自检并打印；有 fail 返回 1，否则 0 / run + print preflight; 1 if anything failed."""
    _print()
    rule("RFD4-Proteina 环境自检 / preflight")
    _print()

    checks = collect_checks()
    n_fail = render_checks(checks)

    if as_json:
        # JSON 放在人读的报告之后，和上游一致：管道消费者取最后一个 JSON 文档即可。
        # JSON follows the human report, as upstream does: pipe consumers take the last doc.
        payload = [
            {"name": c.name, "status": c.status, "detail": c.detail, "fix": c.fix} for c in checks
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    return 1 if n_fail else 0


def _print(text: str = "") -> None:
    """裸 print 的薄包装 / a thin wrapper over print, so every line in this module has one door."""
    # 存在的理由：报告里既有 console.info/warn 这类带前缀的行，也有大量自己排版的裸行。
    # 把后者收口到一个函数，换行为（加缩进、写 stderr、做记录）时只改这里。
    # Why it exists: the report mixes console.info/warn prefixed lines with many hand-laid-out
    # raw lines. Funnelling the latter through one function keeps that behaviour in one place.
    print(text)
