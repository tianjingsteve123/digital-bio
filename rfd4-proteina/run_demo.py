#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_demo.py —— 一键跑完：真实 GPU 训练 → 从头设计 → 世界级可视化
               one click: real-GPU training -> de novo design -> the viewer
================================================================================

这个脚本做什么 / What this does
--------------------------------
在**真实的 NVIDIA GPU** 上，从零训练一个 RFD4-Proteina 参考实现，然后用它从
纯高斯噪声开始做从头蛋白主链设计，最后把整条去噪轨迹渲染成一个自包含的
交互式 HTML 页面。

Trains the RFD4-Proteina reference reimplementation from scratch on a real
NVIDIA GPU, runs de novo backbone design from pure Gaussian noise, and renders
the whole denoising trajectory into a self-contained interactive page.

    ┌────────────────────────────────────────────────────────────────────────┐
    │  run_demo.py                                                           │
    │                                                                        │
    │  ① GPU 前置检查 / preflight            rfd4lab.doctor + torch.cuda      │
    │     ⚠️ 没有 CUDA 直接失败退出，不退回 CPU（除非显式 --allow-cpu）       │
    │     fails closed without CUDA; no silent CPU fallback                  │
    │                        │                                               │
    │                        ▼                                               │
    │  ② 训练 / train        model.train.train(config=laptop())              │
    │     ├─ 阶段 A: 自编码器重建预训练 → 然后**冻结**                        │
    │     │  stage A: autoencoder reconstruction, then FROZEN                │
    │     └─ 阶段 B: 双模态 flow matching                                     │
    │        stage B: two-modality flow matching                             │
    │           loss = Σ‖(x₁ − (xₜ + (1−t)·v)) ⊙ mask‖² / tokens            │
    │                        │                                               │
    │                        ▼                                               │
    │  ③ 从头设计 / sample   model.sampler.sample()                          │
    │     t: 0 (纯噪声 noise) ──60 步 steps──▶ 1 (设计 design)                │
    │     两个调度器各推进自己的模态 / one scheduler per modality             │
    │                        │                                               │
    │                        ▼                                               │
    │  ④ 评估 + 落盘 / score and write    geometry + io_struct               │
    │     Rg · CA–CA 键长 · 冲突 clashes · 二级结构 → .pdb / .cif             │
    │                        │                                               │
    │                        ▼                                               │
    │  ⑤ 可视化 / visualise  scripts/build_viz.py                            │
    │     → viz/denovo_design/index.html   单文件 · 零网络 · 零依赖            │
    └────────────────────────────────────────────────────────────────────────┘

怎么跑 / How to run
--------------------
**真实 GPU（推荐，也是默认）/ real GPU — the default:**

Windows 侧的 conda torch 是 ``+cpu`` 版本，带 CUDA 的在 WSL 里，所以走包装脚本：

.. code-block:: powershell

    wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py

在 Cursor 里：``Ctrl+Shift+P`` → ``Tasks: Run Task`` → ``RFD4 ★ 真实 GPU …``

**只是想在 Windows 上跑通流程（CPU，设计质量会差很多）：**

.. code-block:: powershell

    python run_demo.py --allow-cpu --preset tiny

⚠️ ``--allow-cpu`` 是显式的逃生舱，不是默认行为。默认没有 CUDA 就直接退出，
   因为「悄悄退回 CPU」会让你以为跑的是 GPU 结果。
⚠️ ``--allow-cpu`` is an explicit escape hatch. Without it, no CUDA means exit:
   a silent CPU fallback would let you mistake CPU output for a GPU result.

许可 / License: 本仓库 MIT。RFD4-Proteina 本体与权重 BSD-3-Clause
(c) 2026 Institute for Protein Design, University of Washington.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import sys
import time
from pathlib import Path

# ★ 必须在**任何** print 之前 ★
# 本脚本的横幅是中英双语的，而 Windows 控制台（含 Cursor 的集成终端）默认代码页是
# cp1252/cp936 —— 第一个中文字符就会抛 UnicodeEncodeError 把脚本打断，连设备检查
# 都跑不到。rfd4lab.console 里有同一份修复，但它是在 main() 里才被导入的，太晚了。
# ★ Before ANY print ★ this script's banner is bilingual and a Windows console
# (Cursor's integrated terminal included) defaults to cp1252/cp936, where the first
# Chinese character raises UnicodeEncodeError and kills the run before the device check.
# rfd4lab.console carries the same fix, but it is imported inside main() — too late.
for _stream in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


# =============================================================================
# ① 设备前置检查 / device preflight
# =============================================================================


def preflight(allow_cpu: bool) -> tuple[str, dict[str, object]]:
    """确认有可用的 CUDA 设备并返回 (device, 硬件元数据) / verify CUDA; returns (device, meta)."""
    import torch

    meta: dict[str, object] = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
    }

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        cc = torch.cuda.get_device_capability(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        meta.update(
            device_name=torch.cuda.get_device_name(idx),
            compute_capability=f"sm_{cc[0]}{cc[1]}",
            vram_total_gb=round(total_b / 1e9, 2),
            vram_free_gb=round(free_b / 1e9, 2),
            bf16=bool(torch.cuda.is_bf16_supported()),
        )
        return "cuda", meta

    # ★ 失败即停 ★ 不做静默 CPU 回退 / fail closed: never fall back silently
    if not allow_cpu:
        print()
        print("  ✗ 没有可用的 CUDA 设备 / no CUDA device available")
        print(f"    torch {torch.__version__}  (torch.version.cuda = {torch.version.cuda})")
        print()
        print("  本脚本默认要求真实 GPU，不会悄悄退回 CPU。")
        print("  This script requires a real GPU by default and will not fall back silently.")
        print()
        if platform.system() == "Windows":
            print("  你在 Windows 上，而 Windows 侧的 conda torch 是 +cpu 版本。")
            print("  带 CUDA 的 torch 在 WSL 里，用包装脚本进去：")
            print("  The CUDA build lives in WSL; go through the wrapper:")
            print()
            print("      wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py")
            print()
        print("  只想在 CPU 上验证流程（设计质量会差很多）：")
        print("  To exercise the pipeline on CPU anyway (much worse designs):")
        print()
        print("      python run_demo.py --allow-cpu --preset tiny")
        print()
        raise SystemExit(2)

    meta.update(
        device_name="CPU",
        compute_capability="n/a",
        vram_total_gb=None,
        vram_free_gb=None,
        bf16=False,
    )
    return "cpu", meta


# =============================================================================
# ④ 评估 / scoring
# =============================================================================


def score(coords_nm) -> dict[str, float]:
    """给一个成品设计打几何分 / geometric scorecard for one finished design."""
    from rfd4lab.model import geometry as G

    # validation_report 而不是 bond_geometry_report：后者只有键长/冲突/Rg，而验证面板
    # 还要 断链数 · 冲突率 · 最近非键距离 · 手性。手性尤其关键 —— 镜像结构的键长、
    # Rg、冲突数**全部不变**，不查它，一条左手链会以满分通过。
    # validation_report, not bond_geometry_report: the panel also needs chain breaks, a
    # clash RATE, the worst single contact and handedness. Handedness matters most — a
    # mirrored chain is invariant under every other metric and would validate perfectly.
    report = G.validation_report(coords_nm)
    ss = G.assign_secondary_structure(coords_nm)
    n = max(len(ss), 1)
    out = {str(k): float(v) for k, v in report.items()}
    out["helix_pct"] = 100.0 * sum(1 for s in ss if s == "H") / n
    out["sheet_pct"] = 100.0 * sum(1 for s in ss if s == "E") / n
    out["loop_pct"] = 100.0 * sum(1 for s in ss if s == "L") / n
    return out


# =============================================================================
# ⑤ payload / 可视化数据
# =============================================================================


def schedule_curves(cfg, num_steps: int) -> dict[str, object]:
    """导出两条调度器曲线给可视化用 / export both scheduler curves for the viewer."""
    import torch

    from rfd4lab.model.scheduler import RFD4ProteinaScheduler

    out: dict[str, object] = {}
    for name, sc in (
        ("bb_ca", cfg.bb_ca_scheduler),
        ("local_latents", cfg.local_latents_scheduler),
    ):
        sched = RFD4ProteinaScheduler(sc)
        grid = torch.linspace(0.0, 1.0, 201)
        sigma = [float(sched.noise_scale(float(t))) for t in grid]
        # 1/t 在 t→0 处发散，截断一下免得图被一根竖线压扁
        # The 1/t mode diverges at t->0; clip so one spike does not flatten the plot.
        finite = [s for s in sigma if s == s and abs(s) != float("inf")]
        cap = sorted(finite)[int(0.98 * (len(finite) - 1))] if finite else 1.0
        out[name] = {
            "noise_mode": sc.noise_mode,
            "schedule_mode": sc.schedule_mode,
            "tsr_k": sc.tsr_k,
            "tsr_sigma": sc.tsr_sigma,
            "t": [float(t) for t in grid],
            "sigma": [min(float(s), float(cap)) for s in sigma],
            "t_lim_ode": sc.t_lim_ode,
            "t_lim_ode_below": sc.t_lim_ode_below,
            "timesteps": [float(t) for t in sched.timesteps(num_steps)],
        }
    return out


#: 参考分布抽多少条。合成一条约 28 ms，64 条 ≈ 2 s —— 够把 p05/p95 定住，
#: 又不会让「一键跑完」的体感变差。/ ~28 ms per sample; 64 pins p05/p95 in about 2 s
#: without making the one-click demo feel slower.
_REFERENCE_SAMPLES: int = 64

#: 参考分布报告哪几个判据。顺序就是页面上的显示顺序。
#: Which criteria get a reference distribution; this order is the page's display order.
_REFERENCE_METRICS: tuple[str, ...] = (
    "pct_within_tolerance",
    "chain_breaks",
    "clashscore_per_1000",
    "min_nonbonded_nm",
    "right_handed_fraction",
    "rg_ratio",
)


def reference_distribution(*, n_residues: int, n_samples: int, seed: int) -> dict[str, object]:
    """从**训练用的同一个合成分布**抽样，给每个判据一条参考分布（p05/p50/p95/mean）。"""
    # ★ 这是整个验证面板的地基 ★ 专业结构验证报告（wwPDB / MolProbity / Schrödinger）
    # 的共同约定是：一个数字必须和**它被判断的那条分布**一起出现，否则读者无从判断
    # 「冲突率 218」是好是坏。本项目的参考分布不需要外部数据库 —— 模型就是在这条
    # 合成分布上训练的，所以「模型离它的训练分布有多远」正是最诚实的那把尺子。
    # ★ The foundation of the whole validation panel ★ a number must ship with the
    # distribution it is judged against, or "clash rate 218" means nothing. This project
    # needs no external archive for that: the model was trained on this very distribution,
    # so "how far is the sample from its own training distribution" is the honest ruler.
    import numpy as np

    from rfd4lab.model import geometry as G
    from rfd4lab.model.synthetic import sample_backbone

    rows: list[dict[str, float]] = []
    for i in range(n_samples):
        # [seed, i] 作为 SeedSequence 的 entropy：每条样本独立、且与抽取顺序无关。
        # A two-element seed keeps the per-sample streams independent of draw order.
        coords, _ = sample_backbone(np.random.default_rng([seed, i]), n_residues)
        rows.append(G.validation_report(coords))

    metrics: dict[str, object] = {}
    for key in _REFERENCE_METRICS:
        values = np.asarray([r[key] for r in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        metrics[key] = {
            "p05": float(np.percentile(values, 5)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "mean": float(values.mean()),
        }
    return {
        "source": "rfd4lab.model.synthetic.sample_backbone",
        "note": (
            "模型的训练分布本身，不是 PDB。 / The model's own training distribution, not the PDB."
        ),
        "n_samples": int(n_samples),
        "n_residues": int(n_residues),
        "metrics": metrics,
    }


def artifact_index(
    *, out_dir: Path, design_ids: list[str], root: Path, params: dict[str, int]
) -> dict[str, object]:
    """磁盘上**真实存在**的产物清单：相对路径 + 字节数；文件缺失就记 None，不编造。"""

    def entry(path: Path, **extra: object) -> dict[str, object]:
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        size = path.stat().st_size if path.is_file() else None
        return {"path": rel, "bytes": size, **extra}

    ckpt = out_dir / "checkpoint"
    return {
        "checkpoint": [
            entry(ckpt / "transformer.pt", params=params.get("transformer")),
            entry(ckpt / "autoencoder.pt", params=params.get("autoencoder")),
            entry(ckpt / "history.json"),
        ],
        "designs": [
            entry(out_dir / "designs" / f"{did}.pdb", id=did, format="PDB") for did in design_ids
        ]
        + [entry(out_dir / "designs" / f"{did}.cif", id=did, format="mmCIF") for did in design_ids],
    }


def build_payload(
    *,
    designs,
    history,
    cfg,
    meta,
    model_params,
    ae_params,
    recycle_depths,
    num_steps,
    preset,
    run=None,
    reference=None,
) -> dict[str, object]:
    """组装注入 HTML 的 run payload / assemble the payload the viewer consumes."""
    from rfd4lab import constants as K

    return {
        "meta": {
            "model": f"rfd4lab {preset}() · {meta.get('device_name')}",
            "preset": preset,
            "hardware": meta,
            "params": {"transformer": model_params, "autoencoder": ae_params},
            "train": {
                # ⚠️ history.steps 存的是**被记录的步号**（每 log_every 一个），不是步数。
                # 用 len() 会把一次 3000 步的训练报成 151，可视化的"步数"一栏跟着错。
                # checkpoint 里的 history.json 存的是**完整列表**（末项 3000），从来没被
                # 污染过 —— 假数字只存在于 payload 的 meta.train.steps 这一处。
                # ⚠️ history.steps holds LOGGED step indices, one per log_every — not a
                # count. len() reported a 3000-step run as 151 and the viewer's "steps"
                # field followed it. The checkpoint's history.json always stored the FULL
                # list (last entry 3000); the fake number lived only in meta.train.steps.
                # train.py 无条件记录最后一步，所以 steps[-1] == 实际步数，与 log_every
                # 是否整除无关。/ train.py always logs the final step, so steps[-1] is the
                # true count regardless of whether log_every divides it.
                "steps": (history.steps[-1] if history.steps else 0),
                "logged_points": len(history.steps),
                "seconds": round(float(history.seconds), 2),
                "loss_first": float(history.loss[0]) if history.loss else None,
                "loss_last": float(history.loss[-1]) if history.loss else None,
            },
            "upstream": K.ARCH,
            # ★ 官方托管服务的事实 ★ 和 upstream 分开放，因为它们**不是同一个产物**：
            # upstream 读自 Diffusers 移植版的权重，service 读自 NVIDIA 的服务规格页，
            # 两者的参数量和 recycle 预算都不等。页面把两列并排显示，差异自己说话。
            # ★ The hosted service's facts ★ kept apart from `upstream` because they
            # describe DIFFERENT artifacts whose parameter counts and recycle budgets
            # disagree. The page shows both columns side by side.
            "service": K.NIM,
            "param_sources": K.PARAM_SOURCES,
            "scope_note": (
                "缩放版复现：架构与目标函数照官方公开规格重建，"
                "不加载官方 435M 权重。 / Scaled-down reproduction: architecture and "
                "objective rebuilt from the published spec; the official 435M weights "
                "are NOT loaded."
            ),
        },
        # ★ run / reference 是页面「本次运行」和「验证」两个面板的唯一数据源 ★
        # 没有它们，页面就只能显示 meta.upstream 的**官方常数**，读者会把 60 步 / 180
        # recycle 当成这一次真正跑的配置。这正是改造前的状态。
        # ★ These two blocks are the only source for the "this run" and "validation"
        # panels ★ Without them the page can only show meta.upstream's OFFICIAL constants
        # and a reader takes 60 steps / 180 recycle for what actually ran — which is
        # exactly what the page did before.
        "run": run or {},
        "reference": reference or {},
        "schedules": schedule_curves(cfg, num_steps),
        "recycle_depths": list(recycle_depths),
        "training": {
            "steps": list(history.steps),
            "loss": [float(x) for x in history.loss],
            "bb_ca": [float(x) for x in history.bb_ca],
            "local_latents": [float(x) for x in history.local_latents],
        },
        "designs": designs,
    }


# =============================================================================
# 主流程 / main
# =============================================================================


def main(argv: list[str] | None = None) -> int:
    """一键演示入口 / the one-click entry point."""
    p = argparse.ArgumentParser(
        prog="run_demo.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="真实 GPU 上的 RFD4-Proteina 从头设计演示 / real-GPU de novo design demo",
    )
    p.add_argument(
        "--preset",
        choices=["laptop", "tiny", "official"],
        default="laptop",
        help="模型规模：laptop=16GB GPU 真跑（默认），tiny=CPU 冒烟 / model size",
    )
    p.add_argument("--designs", type=int, default=6, help="生成几个设计 / how many designs")
    p.add_argument("--length", type=int, default=96, help="设计长度（残基）/ design length")
    p.add_argument(
        "--steps",
        type=int,
        default=60,
        help="采样步数，上游也是 60 / sampling steps (upstream: 60)",
    )
    p.add_argument("--train-steps", type=int, default=1500, help="训练步数 / training steps")
    p.add_argument("--batch-size", type=int, default=16, help="批大小 / batch size")
    p.add_argument(
        "--crop",
        type=int,
        default=96,
        help="★ 显存头号旋钮：训练裁剪长度（pair 轨道 O(N²)）/ the memory knob",
    )
    # 合成样本是**在 CPU 上**生成的（贪心摆放 + 立体弛豫，实测约 28 ms/条），
    # 而且 SyntheticBackbones 是惰性生成 + 按下标缓存：只有第一个 epoch 付这笔钱。
    # 2048 条 ≈ 1 分钟，换来足够的折叠拓扑多样性。
    # Synthetic samples are built on the CPU (~28 ms each) and cached per index, so only
    # the first epoch pays. 2048 is about a minute and buys real topology diversity.
    p.add_argument("--samples", type=int, default=2048, help="合成训练样本数 / synthetic samples")
    # 训练链长的下界，默认跟 --length 走，也就是**定长训练**。
    # 实测：放成 48-96 的区间后，模型会把「训练集各长度的平均紧致度」套到 96 残基的
    # 设计上，Rg 比值只有 0.79-0.83（0.82 ≈ expected_rg(64)/expected_rg(96)），
    # 链被压得过密，冲突数被顶到每条约 70 处。钉死长度就没有这个平均。
    # Lower bound on training chain length; defaults to --length, i.e. FIXED-LENGTH
    # training. Measured: a 48-96 range makes the model apply the training set's average
    # compactness to a 96-residue design (Rg ratio 0.79-0.83) and over-pack it.
    p.add_argument(
        "--n-min",
        type=int,
        default=None,
        help="训练链长下界，默认等于 --length / lower bound, defaults to --length",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="复用 outputs/checkpoint，只重新采样 / reuse the checkpoint, resample only",
    )
    p.add_argument("--seed", type=int, default=42, help="随机种子 / seed")
    p.add_argument(
        "--record-every",
        type=int,
        default=2,
        help="每几步记录一帧轨迹 / record one trajectory frame every N steps",
    )
    p.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "outputs", help="输出目录 / output dir"
    )
    p.add_argument(
        "--allow-cpu",
        action="store_true",
        help="允许在没有 CUDA 时退回 CPU（默认不允许）/ permit the CPU fallback",
    )
    p.add_argument("--skip-viz", action="store_true", help="不构建 HTML / skip the viewer build")
    args = p.parse_args(argv)

    t_start = time.perf_counter()
    print()
    print("=" * 78)
    print("  RFD4-Proteina 复现 · 从头蛋白设计 / reproduction · de novo protein design")
    print("=" * 78)

    # ── ① 设备 ───────────────────────────────────────────────────────────────
    device, meta = preflight(args.allow_cpu)
    print()
    print("  [1/5] 设备 / device")
    print(f"        {meta['device_name']}  ·  {meta['compute_capability']}")
    if meta.get("vram_total_gb"):
        print(
            f"        显存 VRAM {meta['vram_free_gb']} / {meta['vram_total_gb']} GB free"
            f"   ·   bf16 {'yes' if meta['bf16'] else 'no'}"
        )
    print(f"        torch {meta['torch']} (cuda {meta['torch_cuda']})  ·  {meta['platform']}")

    import torch

    from rfd4lab.model import config as CFG
    from rfd4lab.model import geometry as G
    from rfd4lab.model import io_struct as IO
    from rfd4lab.model.sampler import recycle_schedule, sample
    from rfd4lab.model.train import load, save, train

    cfg = getattr(CFG, args.preset)()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    designs_dir = out_dir / "designs"
    designs_dir.mkdir(parents=True, exist_ok=True)

    # ── ② 训练 ───────────────────────────────────────────────────────────────
    # 定长训练：训练链长的下界默认跟设计长度走，避免模型在长度上做平均。
    # Fixed-length training by default, so the model never averages over chain length.
    n_min = args.n_min if args.n_min is not None else min(args.length, args.crop)
    print()
    print(
        f"  [2/5] 训练 / train   preset={args.preset}  steps={args.train_steps}  "
        f"batch={args.batch_size}  crop={args.crop}  n_min={n_min}"
    )
    print("        阶段 A 自编码器重建 → 冻结；阶段 B 双模态 flow matching")
    print("        stage A autoencoder reconstruction then FREEZE; stage B flow matching")
    print()
    if args.skip_train:
        # 复用已有权重：调参采样/可视化时不必每次重训十分钟。
        # Reuse existing weights so iterating on sampling or the viz costs nothing.
        print("        --skip-train：载入 outputs/checkpoint / loading the saved checkpoint")
        model, autoencoder, history = load(out_dir / "checkpoint", cfg)
        model = model.to(device).eval()
        autoencoder = autoencoder.to(device).eval()
    else:
        model, autoencoder, history = train(
            config=cfg,
            steps=args.train_steps,
            batch_size=args.batch_size,
            n_samples=args.samples,
            seed=args.seed,
            device=device,
            crop=args.crop,
            n_min=n_min,
        )
    model_params = model.num_parameters()
    ae_params = autoencoder.num_parameters()
    print()
    print(f"        transformer {model_params:,}  ·  autoencoder {ae_params:,}")
    if history.loss:
        print(
            f"        loss {history.loss[0]:.4f} → {history.loss[-1]:.4f}"
            f"   ({history.seconds:.1f} s)"
        )
    # 峰值显存存进变量再进 payload：以前只 print 到终端，页面上永远看不到，而它正是
    # 「这台 16 GB 笔记本跑得动吗」唯一有用的那个数。/ Captured, not just printed: this
    # is the one number that answers "does it fit on this laptop", and the page never had it.
    # --skip-train 时这个读数是**载入 checkpoint** 的占用，不是训练峰值。把它当训练
    # 峰值报出去，就是给页面一个看起来合理、却从未发生过的数字 —— 宁可报「未记录」。
    # Under --skip-train this gauge reads the checkpoint LOAD footprint, not a training
    # peak. Reporting it as one publishes a plausible number that never happened.
    train_peak_gb = (
        round(torch.cuda.max_memory_reserved() / 1e9, 2)
        if device == "cuda" and not args.skip_train
        else None
    )
    if train_peak_gb is not None:
        print(f"        训练峰值显存 peak VRAM {train_peak_gb:.2f} GB")
    if not args.skip_train:
        save(model, autoencoder, history, out_dir / "checkpoint")

    # ── ③ 从头设计 ───────────────────────────────────────────────────────────
    print()
    print(
        f"  [3/5] 从头设计 / de novo design   n={args.designs}  "
        f"length={args.length}  steps={args.steps}"
    )
    # recycle 深度由采样器自己算（末端加密会把 60 步变成 70 个区间，预算按**速率**
    # 缩放而不是按总数）。这里调同一个函数，保证打印出来、写进 run.json 的，和
    # 采样时真正跑的是同一份。自己再算一遍迟早会对不上。
    # The sampler computes its own depths (tail refinement makes 60 steps 70
    # intervals, and the budget scales by RATE, not total). Calling the same helper
    # keeps what is printed and written to run.json identical to what actually ran.
    recycle = recycle_schedule(cfg, args.steps)
    print(
        f"        recycle 预算 / recycle budget = {sum(recycle)} over "
        f"{len(recycle)} 个区间 intervals (均深 avg {sum(recycle) / len(recycle):.2f})"
        f"  ·  上游速率 upstream rate: {cfg.recycle_depth_sum}/{cfg.num_inference_steps}"
        f" = {cfg.recycle_depth_sum / cfg.num_inference_steps:.2f}"
    )
    print()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    designs: list[dict[str, object]] = []
    for i in range(args.designs):
        seed = args.seed + 1000 * i
        t0 = time.perf_counter()
        traj = sample(
            model,
            n_tokens=args.length,
            config=cfg,
            autoencoder=autoencoder,
            num_steps=args.steps,
            seed=seed,
            record_every=args.record_every,
            device=device,
        )
        dt = time.perf_counter() - t0
        metrics = score(traj.final)
        ss = "".join(traj.secondary_structure)
        did = f"design_{i + 1:02d}"

        IO.write_pdb(traj.final, designs_dir / f"{did}.pdb", chain="A")
        IO.write_cif(traj.final, designs_dir / f"{did}.cif", chain="A", name=did)

        designs.append(
            {
                "id": did,
                "n_tokens": int(traj.n_tokens),
                "seed": int(seed),
                "times": [float(t) for t in traj.times],
                "coords": traj.coords.tolist(),
                "rg_nm": [float(x) for x in traj.rg_nm],
                "clashes": [int(x) for x in traj.clashes],
                "velocity_norm": [float(x) for x in traj.velocity_norm],
                "secondary_structure": ss,
                "final_metrics": metrics,
                "seconds": round(dt, 3),
            }
        )
        print(
            f"        {did}  {dt:5.2f}s  "
            f"Rg {metrics['rg_nm']:.2f}/{metrics['rg_expected_nm']:.2f} nm  "
            f"CA-CA {metrics['mean_ca_ca_nm']:.3f} nm  "
            f"clash {int(metrics['clashes']):2d}  "
            f"H {metrics['helix_pct']:4.0f}%  E {metrics['sheet_pct']:4.0f}%"
        )

    sample_peak_gb = round(torch.cuda.max_memory_reserved() / 1e9, 2) if device == "cuda" else None
    if sample_peak_gb is not None:
        print(f"        采样峰值显存 peak VRAM {sample_peak_gb:.2f} GB")

    # ── ④ payload ────────────────────────────────────────────────────────────
    print()
    print("  [4/5] 汇总 / aggregate")

    # 参考分布：从训练用的同一个合成分布再抽一批，作为验证面板的百分位底座。
    # 几秒钟的代价换来页面上每个数字都有判据可比。
    # The reference distribution the validation panel scores against: a few seconds of
    # CPU buys every number on the page something to be judged against.
    print(f"        参考分布 / reference distribution  ({_REFERENCE_SAMPLES} 条合成样本)")
    reference = reference_distribution(
        n_residues=args.length, n_samples=_REFERENCE_SAMPLES, seed=args.seed
    )

    # 「本次运行」面板的全部输入与产物。args 用 vars(args) 原样落盘，而不是手抄一遍：
    # 手抄的列表迟早会漏掉新加的旗标，然后页面安静地少显示一个真正用过的参数。
    # vars(args) verbatim rather than a hand-copied list: a hand-copied one eventually
    # misses a newly added flag and the page quietly omits a parameter that was used.
    run_meta: dict[str, object] = {
        # ⚠️ 训练步数取 history 的**实测末步**，不是 args.train_steps ⚠️
        # --skip-train 的那一跑里 args.train_steps 是个从未生效的默认值（1500），而
        # checkpoint 其实是 3000 步训出来的。照 args 写，这条「复现命令」会把读者引到
        # 一个**训不出这份权重**的跑法上 —— 一条跑得通、却复现不出本页的命令，比没有
        # 命令更糟。/ Under --skip-train, args.train_steps is a default that never took
        # effect (1500) while the checkpoint holds 3000 steps. Taking it from args would
        # publish a command that runs fine and reproduces something else entirely.
        "command": (
            f"wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py --preset {args.preset} "
            f"--designs {args.designs} --length {args.length} --steps {args.steps} "
            f"--record-every {args.record_every} "
            f"--train-steps {history.steps[-1] if history.steps else args.train_steps} "
            f"--batch-size {args.batch_size} --samples {args.samples} --seed {args.seed}"
        ),
        "args": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in sorted(vars(args).items())
            if k != "out"
        },
        "sampling": {
            "requested_steps": int(args.steps),
            "grid_nodes": int(len(recycle) + 1),
            "intervals": len(recycle),
            "recycle_sum": int(sum(recycle)),
            "recycle_min": int(min(recycle)),
            "recycle_max": int(max(recycle)),
            "record_every": int(args.record_every),
            "frames_recorded": len(designs[0]["times"]) if designs else 0,
            "t_lim_ode_below": float(cfg.bb_ca_scheduler.t_lim_ode_below),
            "t_lim_ode": float(cfg.bb_ca_scheduler.t_lim_ode),
        },
        "training": {
            "data": "rfd4lab.model.synthetic.SyntheticBackbones",
            "n_samples": int(args.samples),
            "batch_size": int(args.batch_size),
            "crop": int(args.crop),
            "n_min": int(n_min),
            "reused_checkpoint": bool(args.skip_train),
        },
        "vram_gb": {"train_peak": train_peak_gb, "sample_peak": sample_peak_gb},
        "artifacts": artifact_index(
            out_dir=out_dir,
            design_ids=[str(d["id"]) for d in designs],
            root=PROJECT_ROOT,
            params={"transformer": model_params, "autoencoder": ae_params},
        ),
    }

    payload = build_payload(
        run=run_meta,
        reference=reference,
        designs=designs,
        history=history,
        cfg=cfg,
        meta=meta,
        model_params=model_params,
        ae_params=ae_params,
        recycle_depths=recycle,
        num_steps=args.steps,
        preset=args.preset,
    )
    run_json = out_dir / "run.json"
    # newline="\n" 同 build_viz / train：run.json 的字节数被 docs/demo_summary.md 钉死，
    # 默认值在 Windows 上会多出 \r，同一次运行在两个平台下大小不同。
    run_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"        {run_json}  ({run_json.stat().st_size / 1e6:.2f} MB)")
    print(f"        {designs_dir}  ({2 * len(designs)} 个结构文件 / structure files)")

    best = max(
        designs, key=lambda d: d["final_metrics"]["helix_pct"] + d["final_metrics"]["sheet_pct"]
    )
    mean_rg_ratio = sum(
        d["final_metrics"]["rg_nm"] / d["final_metrics"]["rg_expected_nm"] for d in designs
    ) / len(designs)
    mean_bond = sum(d["final_metrics"]["mean_ca_ca_nm"] for d in designs) / len(designs)
    total_clash = sum(int(d["final_metrics"]["clashes"]) for d in designs)
    print()
    print(
        f"        平均 CA-CA 键长 mean bond   {mean_bond:.3f} nm   "
        f"(理想 ideal {G.CA_CA_DISTANCE_NM})"
    )
    print(f"        平均紧致度 mean Rg ratio    {mean_rg_ratio:.2f}x expected")
    print(f"        总冲突数 total clashes      {total_clash}")
    print(f"        二级结构最佳 best SS        {best['id']}")

    # ── ⑤ 可视化 ─────────────────────────────────────────────────────────────
    html: Path | None = None
    if not args.skip_viz:
        print()
        print("  [5/5] 构建可视化 / build the viewer")
        import build_viz

        html = build_viz.build(payload)
        print(f"        {html}  ({html.stat().st_size / 1e6:.2f} MB)")
        print("        单文件 · 零网络 · 零依赖 / single file, no network, no deps")

    print()
    print("=" * 78)
    print(f"  [SUCCESS] 总耗时 / total {time.perf_counter() - t_start:.1f} s")
    if html is not None:
        print(f"  打开它 / open it:  {html}")
    print("=" * 78)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
