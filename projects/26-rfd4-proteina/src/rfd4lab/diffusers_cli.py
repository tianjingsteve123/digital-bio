"""
rfd4lab.diffusers_cli — Diffusers 移植版的报告与纯命令构造 / report and pure builders
====================================================================================

复现上游 ``rfd4_diffusers_demo.py`` 的 ``inspect`` 报告与 ``train-lora`` 命令装配，但把
「说」和「做」拆开：:func:`arch_report` 返回文本行而不是直接打印，
:func:`build_train_lora_cmd` 返回 ``list[str]`` 而不是 ``subprocess.run``。
于是整个模块在没有 GPU、没有网络、没装 diffusers 的 Windows 上也能被完整单测。

Ports ``inspect``'s report and the ``train-lora`` command assembly from upstream
``rfd4_diffusers_demo.py``, with *saying* split from *doing*: :func:`arch_report` returns
lines instead of printing them, and :func:`build_train_lora_cmd` returns argv instead of
running it — so the whole module is unit-testable on Windows with no GPU, no network and
no diffusers installed.

上游事实（参数量、LoRA 目标名、显存数字）一律从 :mod:`rfd4lab.constants` 取，
这里一个数字都不复制。Every upstream number comes from :mod:`rfd4lab.constants`;
not one of them is duplicated here.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from rfd4lab.constants import (
    ARCH,
    DENSE_MASK_BACKENDS,
    HF_DIFFUSERS_REPO,
    INFERENCE_VRAM_GB,
    NATIVE_LORA_TARGETS,
    OFFICIAL_EXAMPLE_DIR,
    OFFICIAL_LORA,
    OFFICIAL_SCRIPT,
    OFFICIAL_TRAIN_DEFAULTS,
    PIPE_REQUIRED_KEYS,
    SCHEDULER_SHARED,
    official_lora_param_count,
)

__all__ = [
    "MIXED_PRECISION_CHOICES",
    "accelerate_available",
    "arch_report",
    "build_train_lora_cmd",
    "find_official_script",
    "split_features",
]

#: 上游 argparse 的 --mixed-precision 可选值 / the upstream flag's choices.
#: 核实来源：rfd4_diffusers_demo.py 的 train-lora 子命令 / its train-lora subparser.
MIXED_PRECISION_CHOICES: tuple[str, ...] = ("no", "fp16", "bf16")

#: 官方脚本在 diffusers 仓库里的相对目录，转成本平台的 Path。
#: constants 里存的是 posix 字符串，Windows 上直接当 Path 用会得到一个带正斜杠的怪路径。
#: The example dir as a native Path; constants stores it as a posix string, and feeding
#: that to Path() verbatim yields a forward-slash oddity on Windows.
_EXAMPLE_DIR: Path = Path(*PurePosixPath(OFFICIAL_EXAMPLE_DIR).parts)

#: 官方公布的权重体积字符串。
#: ★ 原样引用，不由参数量反算 ★ 435,600,856 × 4 B 算出来是 1.742 GB，上游写的是 1.743，
#: 差在上游自己的取整方式上。宁可引用，也不要发明一个和官方对不上的数。
#: ★ Quoted, never re-derived ★ 435,600,856 x 4 B comes to 1.742 GB while upstream prints
#: 1.743; the gap is upstream's own rounding. Quote the official string rather than invent
#: a number that disagrees with it. 核实来源：契约 §1 / contract §1 + upstream `inspect`.
_FP32_SIZE: str = "1.743 GB"
_BF16_SIZE: str = "0.871 GB"

#: 警告行前缀。
#: 不用 ⚠ 这类符号：Windows 中文控制台是 cp936，U+26A0 不在其中，打印会直接 UnicodeEncodeError。
#: ASCII only: a Chinese Windows console is cp936, which has no U+26A0, so printing it raises.
_WARN: str = "!! "


def _human(n: int) -> str:
    """把参数量压成 1.78B/178.45M 这类短写 / compact a parameter count to 178.45M-style text."""
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return str(n)


def arch_report() -> list[str]:
    """`inspect` 的离线报告，返回可直接打印的文本行 / the offline `inspect` report as lines."""
    t: dict[str, Any] = ARCH["transformer"]
    v: dict[str, Any] = ARCH["vae"]
    lines: list[str] = []
    add = lines.append

    # ---- 总览 / overview --------------------------------------------------------------
    add("RFD4-Proteina (Diffusers) 模型概览 / model overview")
    add("")
    add(f"仓库 / repo       : {HF_DIFFUSERS_REPO}")
    add(f"总参数 / params   : {ARCH['total_params']:,} ({_human(ARCH['total_params'])})")
    add(f"                    FP32 ~ {_FP32_SIZE}   ·   BF16 ~ {_BF16_SIZE}")
    add("")

    # ---- transformer ------------------------------------------------------------------
    add(f"transformer  {t['class']}")
    add(f"    参数 / params   {t['params']:,} ({_human(t['params'])})")
    # pair track 每 update_pair_repr_every_n 层更新一次，所以 pair-update 层数是层数的整除商。
    # The pair track refreshes every `update_pair_repr_every_n` layers, hence the quotient.
    n_pair_updates = t["nlayers"] // t["update_pair_repr_every_n"]
    add(f"    层数 / layers   nlayers={t['nlayers']}  (+ {n_pair_updates} 个 pair-update 层)")
    add(f"    注意力 / attn   nheads={t['nheads']}  head_dim={t['token_dim'] // t['nheads']}")
    add(
        f"    维度 / dims     token_dim={t['token_dim']}  "
        f"pair_repr_dim={t['pair_repr_dim']}  dim_cond={t['dim_cond']}"
    )
    add(
        f"    潜空间 / latent latent_dim={t['latent_dim']}  "
        f"残基类别 / residue classes={t['num_sequence_classes']}"
    )
    add("")

    # ---- vae ---------------------------------------------------------------------------
    add(f"vae          {v['class']}")
    add(f"    参数 / params   {v['params']:,} ({_human(v['params'])})")
    add(f"    层数 / layers   nlayers={v['nlayers']} (编码器 + 解码器 / enc + dec)")
    add(
        f"    维度 / dims     token_dim={v['token_dim']}  "
        f"pair_repr_dim={v['pair_repr_dim']}  dim_cond={v['dim_cond']}"
    )
    add(f"{_WARN}VAE 的 dim_cond={v['dim_cond']}、pair_repr_dim={v['pair_repr_dim']}，")
    add(f"{_WARN}和 transformer 的 {t['dim_cond']} / {t['pair_repr_dim']} 不同，别共用常量。")
    add(f"{_WARN}VAE dims differ from the transformer's — do not share the constants.")
    add("    微调时 VAE 全程冻结，只用来把结构编码成潜变量。")
    add("    The VAE stays frozen during fine-tuning; it only encodes targets.")
    add("")

    # ---- 调度器 / schedulers -----------------------------------------------------------
    add("调度器 / schedulers  两个同类实例 / two RFD4ProteinaScheduler instances")
    for name, cfg in ARCH["schedulers"].items():
        add(f"    {name:<26} " + "  ".join(f"{k}={val}" for k, val in cfg.items()))
    add("    共有 / shared: " + ", ".join(f"{k}={val}" for k, val in SCHEDULER_SHARED.items()))
    add(f"{_WARN}没有 num_train_timesteps，也不是 FlowMatchEulerDiscreteScheduler。")
    add(f"{_WARN}No num_train_timesteps; this is NOT FlowMatchEulerDiscreteScheduler.")
    add("")
    add(
        f"采样 / sampling      {ARCH['num_inference_steps']} 步 / steps, "
        f"recycle 深度总和 / total recycle depth = {ARCH['recycle_depth_sum']}"
    )
    add("")

    # ---- LoRA 目标 / LoRA targets -------------------------------------------------------
    add("LoRA 目标模块 / LoRA target modules")
    add("")
    add("官方配方 / the official recipe")
    for key, val in OFFICIAL_LORA.items():
        if key == "trainable_params":
            continue  # 下面单独打印，连同占比 / printed below together with the ratio
        shown = list(val) if isinstance(val, tuple) else val
        add(f"    {key:<18} {shown}")
    # 这里重算一遍官方公布的 2,752,512，占比用它除以总参数——两个数都必须和官方对得上，
    # 对不上说明 constants 被改坏了。Recomputed rather than quoted: both the count and the
    # ratio must agree with the published 2,752,512 / 0.63%, or constants has drifted.
    trainable = official_lora_param_count(
        nlayers=ARCH["transformer"]["nlayers"],
        token_dim=ARCH["transformer"]["token_dim"],
        r=OFFICIAL_LORA["r"],
        n_targets=len(OFFICIAL_LORA["target_modules"]),
    )
    pct = 100.0 * trainable / ARCH["total_params"]
    add(f"    {'trainable':<18} {trainable:,}  (全模型的 {pct:.2f}% / of the whole model)")
    add("")
    add(
        f"{_WARN}Diffusers 版用 {'/'.join(OFFICIAL_LORA['target_modules'])}；"
        f"原生 rfproteina 版用 {'/'.join(NATIVE_LORA_TARGETS)}。"
    )
    add(f"{_WARN}转换时把融合的 qkv 拆开了，用错名字 PEFT 匹配到 0 个模块，而且不报错。")
    add(f"{_WARN}The two name sets are NOT interchangeable — the wrong one matches nothing,")
    add(f"{_WARN}and PEFT does not raise: the run trains and learns absolutely nothing.")
    add("")
    add(f"每层的注意力模块 / per-layer attention modules (N = 0..{t['nlayers'] - 1}):")
    square = f"[{t['token_dim']},{t['token_dim']}]"
    bias_shape = f"[{t['nheads']},{t['pair_repr_dim']}]"
    for mod, shape in (
        ("to_q", square),
        ("to_k", square),
        ("to_v", square),
        ("to_out", square),
        ("to_g", f"{square}  <- 门控，官方不适配 / gate, not targeted"),
        ("to_bias", f"{bias_shape}   <- pair->head bias, 不适配 / not targeted"),
    ):
        add(f"    transformer_layers.{{N}}.mhba.mha.{mod:<8} {shape}")
    add("")

    # ---- 显存 / VRAM --------------------------------------------------------------------
    add("显存预算 / VRAM budget")
    add("")
    add("推理（官方数据，BF16，60 步）/ inference (official, BF16, 60 steps):")
    for tokens, gb in sorted(INFERENCE_VRAM_GB.items()):
        add(f"    {tokens:<5} tokens  ~ {gb} GB")
    add("    「1024-token 设计也能装进 16 GB」/ a 1024-token design still fits in 16 GB")
    add("")
    # ★ 绝对不要在这里写一个训练显存数字 ★ 官方从未公布，任何数都是编的。
    # ★ Never put a training VRAM number here ★ upstream has never published one.
    add(f"{_WARN}官方没有给训练的显存数字。训练 = 推理激活值 + 反向图 + 优化器状态。")
    add(f"{_WARN}LoRA 把优化器状态压到可忽略（{trainable:,} 参数），但激活值和反向图照旧。")
    add(f"{_WARN}No official training VRAM figures exist — watch nvidia-smi on your first run.")
    add("")
    # pair bias 是加性 mask，这不是实现细节，而是把 FlashAttention 整类后端挡在门外的硬约束。
    # The additive pair bias is not an implementation detail: it rules out a whole backend
    # family, which is why gradient checkpointing becomes the memory lever of last resort.
    add(f"{_WARN}attention 后端受限：pair bias 以加性 mask 形式进入 logits，只能用 dense-mask")
    add(f"{_WARN}后端（{' / '.join(DENSE_MASK_BACKENDS)}）。FlashAttention 系会直接报错。")
    add(f"{_WARN}这意味着长序列少了一个常用的省显存手段，所以 16 GB 上训练几乎必须开")
    add(
        f"{_WARN}--gradient_checkpointing，并把 --max_tokens 从官方默认 "
        f"{OFFICIAL_TRAIN_DEFAULTS['--max_tokens']} 调低。"
    )
    add(f"{_WARN}The pair bias enters as an ADDITIVE mask, so only dense-mask backends work;")
    add(f"{_WARN}FlashAttention-family backends RAISE. One standard memory lever is therefore")
    add(f"{_WARN}unavailable, making --gradient_checkpointing effectively mandatory at 16 GB.")
    return lines


def find_official_script(hint: str | None, cwd: Path | None = None) -> Path | None:
    """按 hint → cwd → 已装 diffusers 的顺序找官方 LoRA 训练脚本；找不到返回 None / locate it."""
    candidates: list[Path] = []

    # hint 可能是脚本本身、它所在目录，或 diffusers 仓库根 —— 三种都试，用户不该背路径。
    # The hint may be the script, its directory, or the repo root; try all three.
    if hint:
        p = Path(hint).expanduser()
        candidates += [p, p / OFFICIAL_SCRIPT, p / _EXAMPLE_DIR / OFFICIAL_SCRIPT]

    base = Path(cwd) if cwd is not None else Path.cwd()
    candidates += [
        base / _EXAMPLE_DIR / OFFICIAL_SCRIPT,
        base / "diffusers" / _EXAMPLE_DIR / OFFICIAL_SCRIPT,
        base / OFFICIAL_SCRIPT,
    ]

    # 源码安装的 diffusers：examples/ 和包目录是兄弟（pip 装的 wheel 里没有 examples/）。
    # A from-source diffusers install keeps examples/ beside the package; a wheel does not.
    try:
        import diffusers  # type: ignore[import-not-found]  # 可选依赖 / optional dependency

        pkg = Path(diffusers.__file__).resolve().parent
        for up in (pkg.parent, pkg.parent.parent):
            candidates.append(up / _EXAMPLE_DIR / OFFICIAL_SCRIPT)
    except Exception:  # 没装 diffusers 不是错误 / an absent diffusers is fine
        pass

    for c in candidates:
        # 名字也要对：--script 指到隔壁某个 train_*.py 上，比找不到更难查。
        # Check the name too: pointing --script at a neighbouring train_*.py is worse
        # than finding nothing, because the failure surfaces much later.
        if c.is_file() and c.name == OFFICIAL_SCRIPT:
            return c.resolve()
    # 返回 None 时调用方应该照上游的话给出取得方式：
    #     git clone --depth 1 <constants.DIFFUSERS_REPO_URL>
    # 然后 --script 指到 <repo>/examples/rfd4_proteina。本函数不打印，保持纯粹。
    # On None the caller should print upstream's recovery hint — clone
    # constants.DIFFUSERS_REPO_URL and point --script at its examples/rfd4_proteina.
    # This function stays pure and prints nothing.
    return None


def accelerate_available() -> bool:
    """PATH 上有没有 accelerate 可执行文件 / whether the `accelerate` launcher is on PATH."""
    return shutil.which("accelerate") is not None


def build_train_lora_cmd(
    *,
    data: str | Path | None = None,
    dataset: str | None = None,
    structure_column: str | None = None,
    script: Path,
    out: str | Path = "rfd4-proteina-lora",
    max_tokens: int = 256,
    rank: int = 16,
    lr: float = 5e-5,
    steps: int = 500,
    accum: int = 2,
    recycle_depth: int = 1,
    gradient_checkpointing: bool = True,
    mixed_precision: str | None = "bf16",
    validation_cif: str | Path | None = None,
    seed: int = 42,
    accelerate: bool = True,
    extra: Sequence[str] | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    """装配官方 LoRA 训练脚本的 argv（纯函数，不执行）/ build the official script's argv."""
    # 本函数不重新实现训练循环，只替用户把 16 GB 该给的参数给齐。
    # This does not reimplement training; it only supplies the arguments 16 GB needs.
    if not data and not dataset:
        raise ValueError(
            "需要训练数据：data=<本地 CIF 目录> 或 dataset=<Hub 数据集名> / "
            "training data required: data=<local CIF dir> or dataset=<Hub dataset name>"
        )
    if mixed_precision is not None and mixed_precision not in MIXED_PRECISION_CHOICES:
        raise ValueError(
            f"mixed_precision 必须是 {MIXED_PRECISION_CHOICES} 之一 / must be one of them, "
            f"got {mixed_precision!r}"
        )

    # accelerate 不在 PATH 上就退回直接用 python 跑；上游是同样的降级，不是报错。
    # Fall back to plain python when accelerate is absent — upstream degrades, not fails.
    launcher = ["accelerate", "launch"] if (accelerate and accelerate_available()) else [python_exe]

    cmd: list[str] = [
        *launcher,
        str(script),
        "--pretrained_model_name_or_path",
        HF_DIFFUSERS_REPO,
        "--output_dir",
        str(Path(out).expanduser()),
    ]

    # data 和 dataset 同时给时以 data 为准，和上游一致（上游先判 args.data）。
    # `data` wins when both are given, matching upstream's branch order.
    if data:
        cmd += ["--instance_data_dir", str(Path(data).expanduser().resolve())]
    else:
        cmd += ["--dataset_name", str(dataset)]
        if structure_column:
            cmd += ["--structure_column", structure_column]

    cmd += [
        # ★ 16 GB 的头号旋钮 ★ max_tokens 决定每个样本的 token 上限，而 pair track 是 O(N²)，
        # 激活值随它平方增长。官方默认 384（见 OFFICIAL_TRAIN_DEFAULTS），这里默认 256。
        # OOM 时的顺序是：先降 --max_tokens（256 → 192 → 128），再确认梯度检查点开着。
        # ★ The biggest 16 GB knob ★ the pair track is O(N^2), so activations grow with the
        # square of max_tokens. Upstream defaults to 384; we default to 256. On OOM: lower
        # max_tokens first (256 -> 192 -> 128), then make sure checkpointing is on.
        "--max_tokens",
        str(max_tokens),
        # LoRA：官方发布的 adapter 用 r=32，16 GB 上从 16 起步。
        # LoRA: the released adapter used r=32; start at 16 on a 16 GB card.
        "--rank",
        str(rank),
        # ★ alpha = 2r 是官方比例，不是随手取的 ★ 核实来源：官方 adapter 配置 r=32 / alpha=64.0。
        # ★ alpha = 2r is the official ratio ★ verified from the released adapter config
        # (r=32, lora_alpha=64.0). Scaling is alpha/r, so keeping the ratio keeps the
        # effective update magnitude unchanged when you move the rank.
        "--lora_alpha",
        str(float(rank * 2)),
        "--learning_rate",
        str(lr),
        "--max_train_steps",
        str(steps),
        "--gradient_accumulation_steps",
        str(accum),
        "--recycle_depth",
        str(recycle_depth),
        "--seed",
        str(seed),
        # 笔记本上 worker 进程只会抢内存，而且 Windows/WSL 上 spawn 的开销更明显。
        # Workers only compete for RAM on a laptop, and spawn costs more on Windows/WSL.
        "--dataloader_num_workers",
        "0",
    ]

    # 用重算换显存。因为 pair bias 挡死了 FlashAttention 类后端，这在 16 GB 上几乎必开。
    # Trades compute for memory; near-mandatory at 16 GB since the additive pair bias
    # rules out the FlashAttention-family backends (see arch_report()).
    if gradient_checkpointing:
        cmd.append("--gradient_checkpointing")

    if mixed_precision:
        cmd += ["--mixed_precision", mixed_precision]

    if validation_cif:
        cmd += ["--validation_cif", str(Path(validation_cif).expanduser())]

    # 透传放最后：官方脚本的参数以它自己的 --help 为准，用户要覆盖什么都行。
    # Pass-through goes last so the user can override anything; the script's own --help
    # is the authority on its arguments, not this builder.
    cmd += list(extra or [])
    return cmd


def split_features(features: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """拆成 pipeline 直传 kwargs 与 conditioning_features / split into direct kwargs and cond."""
    # 这个划分来自官方 Quickstart，是硬性约定：不在 PIPE_REQUIRED_KEYS 里的特征必须走
    # conditioning_features，直接当 kwargs 传会被 pipeline 拒绝。
    # The split comes from the official Quickstart and is a hard contract: anything outside
    # PIPE_REQUIRED_KEYS must travel in conditioning_features, not as a direct kwarg.
    required = {k: features[k] for k in PIPE_REQUIRED_KEYS if k in features}
    cond = {k: v for k, v in features.items() if k not in PIPE_REQUIRED_KEYS}
    return required, cond
