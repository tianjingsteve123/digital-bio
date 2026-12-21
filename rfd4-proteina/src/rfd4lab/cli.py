# -*- coding: utf-8 -*-
"""
rfd4lab.cli —— 把上游三个脚本合并成一个命令行 / the three upstream scripts, one CLI
================================================================================

上游工具箱是三个互不 import 的脚本；这里把它们收进一个入口，子命令保持同名
同语义，这样上游文档里的任何一条命令都能一一对应地翻译过来。

Upstream ships three standalone scripts. This merges them into one entry point
with the same subcommand names and semantics, so every command in the upstream
docs maps across one-to-one.

    上游 / upstream                      本 CLI / here
    ─────────────────────────────────────────────────────────────────
    rfd4_laptop.py doctor                python -m rfd4lab doctor
    rfd4_laptop.py install               python -m rfd4lab install
    rfd4_laptop.py spec monomer …        python -m rfd4lab spec monomer …
    rfd4_laptop.py infer …               python -m rfd4lab infer …
    rfd4_laptop.py finetune …            python -m rfd4lab finetune …
    rfd4_laptop.py export-adapter …      python -m rfd4lab export-adapter …
    rfd4_laptop.py data …                python -m rfd4lab data …
    rfd4_diffusers_demo.py inspect       python -m rfd4lab inspect
    rfd4_diffusers_demo.py train-lora …  python -m rfd4lab train-lora …
                                         python -m rfd4lab demo       ← 本仓库新增

设计原则（继承自上游）/ design principles, inherited
-----------------------------------------------------
1. **不编造 API。** 只调用官方记录过的 CLI 入口和 Hydra override 名；
   文档没写死的一律用 ``--extra KEY=VAL`` 透传，不替你猜。
   No invented APIs; anything undocumented goes through ``--extra``.
2. **先打印，再执行。** 会真正执行外部命令的子命令都支持 ``--print-only``。
   Print before running.
3. **导入要廉价。** 每个子命令的实现都是**惰性导入**的 —— ``doctor`` 不应该
   因为没装 torch 而失败，``inspect`` 不应该因为没装 pandas 而失败。
   Imports are lazy: ``doctor`` must not fail because torch is missing.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from .constants import FINETUNE_EXPERIMENT, HF_MODEL_REVISION

# =============================================================================
# 子命令实现 / subcommand implementations  —— 全部惰性导入 / all lazily imported
# =============================================================================


def _doctor(a: argparse.Namespace) -> int:
    from .doctor import doctor

    return doctor(as_json=a.json)


def _selfcheck(a: argparse.Namespace) -> int:
    from .selfcheck import selfcheck

    return selfcheck(as_json=a.json)


def _install(a: argparse.Namespace) -> int:
    from .install import install

    return install(cuda_major=a.cuda)


def _spec(a: argparse.Namespace) -> int:
    from .spec import build_spec, write_spec

    text = build_spec(
        a.kind,
        length=a.length,
        contig=a.contig,
        input_path=a.input,
        chain=a.chain,
        motif_range=a.motif_range,
        target_range=a.target_range,
        hotspots=a.hotspots,
    )
    return write_spec(text, a.out)


def _infer(a: argparse.Namespace) -> int:
    from .console import info, rule
    from .native_cli import build_generate_cmd, run

    cmd = build_generate_cmd(
        inputs=a.inputs,
        out=a.out,
        num=a.num,
        seed=a.seed,
        steps=a.steps,
        recycle=a.recycle,
        adapter=a.adapter,
        inverse_folding=a.inverse_folding,
        metrics=a.metrics,
        revision=a.revision,
        extra=a.extra,
        show_config=a.show_config,
    )
    print()
    rule("推理 / inference")
    info(f"输入 / input  : {a.inputs}")
    info(f"输出 / output : {a.out}")
    if a.adapter:
        info(f"LoRA adapter  : {a.adapter}")
    print()
    return run(cmd, print_only=a.print_only, check=False)


def _finetune(a: argparse.Namespace) -> int:
    from .console import info, rule, warn
    from .native_cli import build_train_cmd, crop_alignment_warning, run

    cmd = build_train_cmd(
        experiment=a.experiment,
        out=a.out,
        lora_r=a.lora_r,
        lr=a.lr,
        batch_size=a.batch_size,
        workers=a.workers,
        accum=a.accum,
        crop=a.crop,
        smoke=a.smoke,
        resume=a.resume,
        revision=a.revision,
        extra=a.extra,
        show_config=a.show_config,
    )
    print()
    rule("LoRA 微调 / LoRA fine-tuning")
    info(f"experiment : {a.experiment}")
    info(f"输出 / out  : {a.out}")
    if msg := crop_alignment_warning(a.crop):
        warn(msg)
    print()
    # ★ OOM 时真正有效的旋钮只有 crop ★ the only knob that moves peak memory
    info("显存 / VRAM: LoRA 的优化器状态可忽略，峰值几乎全是激活值，")
    info("而激活值由**序列长度**决定（pair track 是 O(N²)）。")
    info("Peak memory is activations, driven by sequence length (the pair track is O(N^2)).")
    info(f"OOM → 只降 --crop（现在 {a.crop}）：96，再不行 64。")
    info("OOM -> lower --crop only; batch-size/accum/lora-r do not help here.")
    print()
    return run(cmd, print_only=a.print_only, check=False)


def _export_adapter(a: argparse.Namespace) -> int:
    from .console import err, info, ok, rule
    from .native_cli import build_export_adapter_script, pick_checkpoint

    ckpt = Path(a.ckpt).expanduser()
    # rfd4-train 把 checkpoint 写在 <out_dir>/checkpoints/ 下，不是 <out_dir>/last.ckpt。
    # 所以 --ckpt 允许传目录，这里自动挑（优先 EMA，其次 last）。
    # rfd4-train writes under <out_dir>/checkpoints/, so a directory is accepted.
    if ckpt.is_dir():
        picked = pick_checkpoint(ckpt)
        if picked is None:
            err(f"目录下没有 .ckpt / no .ckpt under {ckpt}")
            return 2
        info(f"从目录中选中 / picked: {picked.name}")
        ckpt = picked
    elif not ckpt.exists() and not a.print_only:
        err(f"checkpoint 不存在 / not found: {ckpt}")
        info("rfd4-train 把 checkpoint 写在 <out_dir>/checkpoints/ 下。")
        return 2

    out = Path(a.out).expanduser()
    script = build_export_adapter_script(str(ckpt), str(out.resolve()))
    script_path = Path(a.script_out) if a.script_out else out.parent / f"_export_{out.name}.py"

    print()
    rule("导出 LoRA adapter / export adapter")
    info(f"checkpoint : {ckpt}")
    info(f"输出 / out  : {out}")
    print()
    if a.print_only:
        # --print-only 不该有副作用 / no side effects under --print-only
        info(f"将要写出 / would write {script_path}:")
        for line in script.splitlines():
            print(f"    {line}")
        print()
    else:
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script, encoding="utf-8")
        ok(f"脚本 / script: {script_path}")

    from .native_cli import run as _run

    return _run([sys.executable, str(script_path)], print_only=a.print_only, check=False)


def _data(a: argparse.Namespace) -> int:
    from .dataset import scaffold

    return scaffold(
        src=Path(a.src),
        name=a.name,
        out=Path(a.out),
        configs=Path(a.configs),
        tasks=a.tasks,
        crop=a.crop,
        batch_size=a.batch_size,
        workers=a.workers,
        epochs=a.epochs,
        steps=a.steps,
        force=a.force,
        print_only=a.print_only,
    )


def _inspect(a: argparse.Namespace) -> int:
    from .console import info, warn
    from .diffusers_cli import arch_report

    print()
    for line in arch_report():
        print(line)
    print()
    if a.load:
        # 以前这里没有分支：--load 被 argparse 接受，然后**静默丢弃** —— 用户以为自己
        # 对着真权重核对过了，其实什么都没发生。本仓库不加载官方 435M 权重（见 README
        # 的诚实边界），那就必须说出来，而不是假装做了。
        # This branch did not exist: --load was accepted and then silently discarded,
        # leaving the user believing the numbers had been checked against the real
        # weights. This repo does not load them, so say so instead of pretending.
        warn(
            "--load 要加载官方 435M 权重，本仓库不做这件事 / "
            "--load would load the official 435M weights; this repository does not"
        )
        info("要实地核对，请在装好 rfd4-proteina 的 Linux 机器上用官方 CLI：")
        info("To verify against the real weights, use the official CLI on a Linux host:")
        info("    python -m rfd4lab install      # 打印安装步骤 / print the recipe")
        print()
        return 2
    return 0


def _train_lora(a: argparse.Namespace) -> int:
    from .console import err, info, ok, rule
    from .constants import DIFFUSERS_REPO_URL, OFFICIAL_EXAMPLE_DIR, OFFICIAL_SCRIPT
    from .diffusers_cli import build_train_lora_cmd, find_official_script
    from .native_cli import run

    script = find_official_script(a.script)
    if script is None:
        err("找不到官方训练脚本 / official training script not found")
        info(f"需要 / need: {OFFICIAL_EXAMPLE_DIR}/{OFFICIAL_SCRIPT}")
        info(f"取得 / get it: git clone --depth 1 {DIFFUSERS_REPO_URL}")
        info("然后 --script 指过去 / then point --script at it")
        return 2
    ok(f"官方脚本 / official script: {script}")

    if not a.data and not a.dataset:
        err("需要训练数据 / training data required: --data <目录> 或 --dataset <名字>")
        return 2

    cmd = build_train_lora_cmd(
        data=a.data,
        dataset=a.dataset,
        structure_column=a.structure_column,
        script=script,
        out=a.out,
        max_tokens=a.max_tokens,
        rank=a.rank,
        lr=a.lr,
        steps=a.steps,
        accum=a.accum,
        recycle_depth=a.recycle_depth,
        gradient_checkpointing=a.gradient_checkpointing,
        mixed_precision=a.mixed_precision,
        validation_cif=a.validation_cif,
        seed=a.seed,
        accelerate=a.accelerate,
        extra=a.extra,
    )
    print()
    rule("LoRA 微调（官方脚本）/ LoRA fine-tuning (official script)")
    info(f"rank={a.rank}  alpha={float(a.rank * 2)}  max_tokens={a.max_tokens}  steps={a.steps}")
    info("上游没有公布训练显存数字；第一次跑请盯 nvidia-smi。")
    info("No official training-VRAM figures exist; watch nvidia-smi on the first run.")
    print()
    return run(cmd, print_only=a.print_only, check=False)


def _demo(a: argparse.Namespace) -> int:
    """跑本仓库的真实 GPU 从头设计演示 / run this repo's real-GPU de novo demo."""
    # run_demo.py 在项目根目录，不在包里（它是一个脚本，不是库）。
    # run_demo.py lives at the project root: it is a script, not library code.
    root = Path(__file__).resolve().parents[2]
    demo = root / "run_demo.py"
    if not demo.is_file():
        print(f"找不到 / not found: {demo}", file=sys.stderr)
        return 2
    import runpy

    sys.argv = [str(demo), *a.rest]
    runpy.run_path(str(demo), run_name="__main__")
    return 0


# =============================================================================
# 解析器 / parser
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器 / build the argument parser."""
    p = argparse.ArgumentParser(
        prog="python -m rfd4lab",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            RFD4-Proteina 复现工具箱 / reproduction toolkit

            工具箱层驱动官方 Linux CLI；模型层是可以在本机跑起来的参考实现。
            The toolbox drives the official Linux CLI; the model layer is a
            reference reimplementation that runs here.
            """),
        epilog=textwrap.dedent("""\
            典型流程 / typical flow:
              1. doctor          环境自检 / preflight
              2. install         打印安装步骤 / print the install recipe
              3. spec            生成输入规格 / build an input spec
              4. infer           推理 / generate
              5. finetune        LoRA 微调 / LoRA fine-tune
              6. export-adapter  导出 adapter / export the adapter

            本仓库自己的演示（真实 GPU，不需要官方权重）/ this repo's own demo:
              python -m rfd4lab demo
        """),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--print-only",
            action="store_true",
            help="只打印命令，不执行 / print the command, do not run it",
        )
        sp.add_argument(
            "--extra",
            action="append",
            metavar="KEY=VAL",
            help="透传任意 Hydra override，可重复 / pass through any override",
        )
        sp.add_argument(
            "--show-config",
            action="store_true",
            help="打印解析后的真实配置 / dump the resolved config",
        )

    d = sub.add_parser("doctor", help="环境自检 / preflight check")
    d.add_argument("--json", action="store_true", help="同时输出 JSON / also emit JSON")
    d.set_defaults(func=_doctor)

    sc = sub.add_parser(
        "selfcheck",
        help="★ 本仓库在这台机器上能不能跑 / does THIS repo run here (end to end)",
    )
    sc.add_argument("--json", action="store_true", help="机器可读输出 / machine-readable")
    sc.set_defaults(func=_selfcheck)

    i = sub.add_parser("install", help="打印官方安装步骤 / print the install recipe")
    i.add_argument("--cuda", type=int, choices=[12, 13], help="强制 CUDA 大版本 / force CUDA major")
    i.set_defaults(func=_install)

    s = sub.add_parser("spec", help="生成 YAML 条件规格 / build a condition spec")
    s.add_argument("kind", choices=["monomer", "motif", "binder"])
    # type=Path 不是装饰：write_spec 对它调 .parent，传进去一个 str 就是
    # AttributeError —— 而这条命令正是 README quickstart 的第一行。
    # Not cosmetic: write_spec calls .parent on it, so a str is an AttributeError —
    # and this is the first line of the README's quickstart.
    s.add_argument("-o", "--out", type=Path, help="输出 YAML 路径 / output path")
    s.add_argument("--length", type=int, default=100, help="设计长度 / design length")
    s.add_argument("--contig", help="直接指定 contig / set the contig verbatim")
    s.add_argument("--input", help="目标结构文件 / target structure")
    s.add_argument("--chain", default="A", help="目标链 / target chain")
    s.add_argument("--motif-range", default="17-31", help="基序残基范围 / motif range")
    s.add_argument("--target-range", help="目标链残基范围 / target residue range")
    s.add_argument("--hotspots", help="热点残基，逗号分隔 / comma-separated hotspots")
    s.set_defaults(func=_spec)

    f = sub.add_parser("infer", help="推理 / generate designs")
    f.add_argument("--inputs", required=True, help="输入 spec 或结构 / input spec or structure")
    f.add_argument("--out", default="runs/infer", help="输出目录 / output dir")
    f.add_argument("-n", "--num", type=int, default=1, help="每个输入生成几个 / per input")
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--steps", type=int, help="扩散步数，默认 60 / diffusion steps")
    f.add_argument("--recycle", choices=["thinking_low", "thinking_medium", "thinking_high"])
    f.add_argument("--adapter", help="LoRA adapter 目录 / adapter directory")
    f.add_argument("--inverse-folding", action="store_true", help="反折叠 / inverse folding")
    f.add_argument(
        "--metrics",
        action="store_true",
        help="开启打分（需要 AF2/OF3 容器）/ enable metrics (needs AF2/OF3)",
    )
    f.add_argument("--revision", default=HF_MODEL_REVISION)
    common(f)
    f.set_defaults(func=_infer)

    t = sub.add_parser("finetune", help="LoRA 微调 / LoRA fine-tune")
    t.add_argument("--experiment", default=FINETUNE_EXPERIMENT)
    t.add_argument("--out", default="runs/ft")
    t.add_argument("--lora-r", type=int, help="LoRA 秩 / rank (default 8)")
    t.add_argument("--lr", type=float)
    t.add_argument("--batch-size", type=int, default=1)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--workers", type=int, default=0)
    t.add_argument(
        "--crop",
        type=int,
        default=128,
        help="★ 显存头号旋钮：collate 的 token 维度 I / the memory knob",
    )
    t.add_argument("--smoke", action="store_true", help="冒烟模式 / stop after a few steps")
    t.add_argument("--resume", help="从完整 checkpoint 恢复 / resume")
    t.add_argument("--revision", default=HF_MODEL_REVISION)
    common(t)
    t.set_defaults(func=_finetune)

    e = sub.add_parser("export-adapter", help="导出 LoRA adapter / export an adapter")
    e.add_argument("--ckpt", required=True, help="checkpoint 或其所在目录 / file or directory")
    e.add_argument("--out", required=True)
    e.add_argument("--script-out")
    e.add_argument("--print-only", action="store_true")
    e.set_defaults(func=_export_adapter)

    dd = sub.add_parser("data", help="用你自己的 CIF 搭微调数据集 / scaffold a dataset")
    dd.add_argument("--src", required=True, help="结构文件目录（递归）/ structure directory")
    dd.add_argument("--name", required=True, help="数据集名（合法标识符）/ dataset name")
    dd.add_argument("--out", default="data_path")
    dd.add_argument(
        "--configs", default="configs", help="仓库的 configs/ 目录 / the repo configs dir"
    )
    dd.add_argument("--tasks", default="plinder_tasks")
    dd.add_argument("--crop", type=int, default=128)
    dd.add_argument("--batch-size", type=int, default=1)
    dd.add_argument("--workers", type=int, default=0)
    dd.add_argument("--epochs", type=int, default=3)
    dd.add_argument("--steps", type=int, default=50)
    dd.add_argument("--force", action="store_true", help="覆盖已存在的 YAML / overwrite")
    dd.add_argument("--print-only", action="store_true")
    dd.set_defaults(func=_data)

    n = sub.add_parser("inspect", help="打印模型结构与 LoRA 目标 / dump model facts")
    n.add_argument(
        "--load", action="store_true", help="（需要官方权重）/ needs the official weights"
    )
    n.set_defaults(func=_inspect)

    tl = sub.add_parser("train-lora", help="Diffusers 路径 LoRA 微调 / LoRA on the Diffusers port")
    tl.add_argument("--data", help="本地 CIF 目录 / a local CIF directory")
    tl.add_argument("--dataset", help="Hub 数据集名 / a Hub dataset")
    tl.add_argument("--structure-column")
    tl.add_argument("--script", help="官方脚本或其目录 / the official script or its directory")
    tl.add_argument("-o", "--out", default="rfd4-proteina-lora")
    tl.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="★ 16GB 头号旋钮，官方默认 384 / the biggest knob (official 384)",
    )
    tl.add_argument("--rank", type=int, default=16, help="LoRA 秩，官方 32 / rank (official 32)")
    tl.add_argument("--lr", type=float, default=5e-5)
    tl.add_argument("--steps", type=int, default=500)
    tl.add_argument("--accum", type=int, default=2)
    tl.add_argument("--recycle-depth", type=int, default=1)
    tl.add_argument("--gradient-checkpointing", action="store_true", default=True)
    tl.add_argument(
        "--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false"
    )
    tl.add_argument("--mixed-precision", default="bf16", choices=["no", "fp16", "bf16"])
    tl.add_argument("--validation-cif")
    tl.add_argument("--seed", type=int, default=42)
    tl.add_argument("--accelerate", action="store_true", default=True)
    tl.add_argument("--no-accelerate", dest="accelerate", action="store_false")
    tl.add_argument("--extra", action="append", metavar="ARG")
    tl.add_argument("--print-only", action="store_true")
    tl.set_defaults(func=_train_lora)

    dm = sub.add_parser("demo", help="★ 本仓库的真实 GPU 从头设计演示 / this repo's real-GPU demo")
    dm.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="透传给 run_demo.py 的参数 / arguments passed to run_demo.py",
    )
    dm.set_defaults(func=_demo)

    return p


def main(argv: list[str] | None = None) -> int:
    """命令行入口 / CLI entry point."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print()
        print("已中断 / interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
