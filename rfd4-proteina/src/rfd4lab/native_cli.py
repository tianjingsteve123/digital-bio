"""
rfd4lab.native_cli — 原生 Hydra CLI 的命令构造器 / command builders for the native CLI
====================================================================================

上游 ``rfd4_laptop.py`` 把「拼命令」和「跑命令」揉在一个函数里，于是在没有 GPU、没有
Linux、没装 ``rfd4-generate`` 的机器上一行都测不了。本模块把两者拆开：

  · :func:`build_generate_cmd` / :func:`build_train_cmd` 是**纯函数**，返回 ``list[str]``，
    在 Windows + CPU 上就能完整单测；
  · :func:`run` 是全模块**唯一**的 subprocess 调用点。

Upstream fuses "build the command" with "run the command", which makes it untestable on a
machine without a GPU, without Linux and without ``rfd4-generate`` installed. Here the two
are split: the builders are pure functions returning ``list[str]`` and fully unit-testable
on Windows/CPU, and :func:`run` is the module's ONE subprocess site.

★ 四个必须原样保住的行为 ★ / ★ four behaviours that must survive the port ★

1. ``~metrics`` 默认加上；一旦开了 metrics 又没显式给 tag，就补 ``metrics_tags=[design]``
   —— 因为 ``metrics_tags`` 默认是空列表 ``[]``，不补的话一个指标都不算，而且**不报错**。
   Metrics are deleted by default; enabling them without tags appends
   ``metrics_tags=[design]``, because ``metrics_tags`` defaults to ``[]`` and silently
   computes nothing.
2. 用 adapter 推理必须同时 ``compile_lengths=null``。
   An adapter also forces ``compile_lengths=null``.
3. crop 调的是 :data:`~rfd4lab.constants.COLLATE_TOKEN_DIM`，**永远不是** ``crop_size``。
   crop sets the collate token dim, NEVER ``crop_size``.
4. ``resume`` 与 ``pretrain_ckpt_path`` 互斥，前者出现就把后者删掉。
   ``resume`` drops ``pretrain_ckpt_path``; the two are mutually exclusive.

只用标准库 / stdlib only.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Final

from .console import C, err, render_cmd, rule, warn
from .constants import (
    COLLATE_TOKEN_DIM,
    FINETUNE_EXPERIMENT,
    HF_MODEL_REPO,
    HF_MODEL_REVISION,
    PRESET_FINETUNE,
    PRESET_INFER,
    PRESET_SMOKE,
)

__all__ = [
    "EXPORT_SNIPPET",
    "build_export_adapter_script",
    "build_generate_cmd",
    "build_train_cmd",
    "crop_alignment_warning",
    "kv_overrides",
    "merge_overrides",
    "parse_extra",
    "pick_checkpoint",
    "run",
]


# ==============================================================================================
# 1. Hydra override 小工具 / Hydra override helpers
# ==============================================================================================


def kv_overrides(d: dict[str, str]) -> list[str]:
    """``{k: v}`` -> Hydra 的 ``['k=v', ...]`` / dict to Hydra override strings. 纯函数 / pure."""
    # 顺序跟着 dict 的插入顺序走，所以 preset 先、用户覆盖后，命令行读起来也是这个顺序。
    # Insertion order is preserved, so presets come first and user overrides last — which is
    # also how the rendered command line reads.
    return [f"{k}={v}" for k, v in d.items()]


def merge_overrides(*dicts: dict[str, str]) -> dict[str, str]:
    """合并 override 字典，后者覆盖前者 / merge override dicts; later dicts win. 纯函数 / pure."""
    out: dict[str, str] = {}
    for d in dicts:
        out.update(d)
    return out


def parse_extra(extra: list[str] | None) -> dict[str, str]:
    """解析 ``KEY=VAL`` 透传项 / parse ``KEY=VAL`` passthroughs; 非法项抛 SystemExit."""
    # 这是整个工具箱的「逃生舱」：任何没内置的 Hydra override 都从这里透传，不用改代码。
    # 一个裸 token（没有 =）必须立刻报错，否则它会被 Hydra 当成位置参数静默吞掉。
    # The escape hatch: any Hydra override not built in goes through here without a code
    # change. A bare token (no `=`) must fail loudly, or Hydra silently eats it as a
    # positional argument.
    out: dict[str, str] = {}
    for item in extra or []:
        if "=" not in item:
            raise SystemExit(
                f"--extra 需要 KEY=VAL 形式，收到: {item!r} / expected KEY=VAL, got {item!r}"
            )
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# ==============================================================================================
# 2. rfd4-generate
# ==============================================================================================


def build_generate_cmd(
    *,
    inputs: str | Path,
    out: str | Path,
    num: int = 1,
    seed: int = 42,
    steps: int | None = None,
    recycle: str | None = None,
    adapter: str | Path | None = None,
    inverse_folding: bool = False,
    metrics: bool = False,
    revision: str = HF_MODEL_REVISION,
    extra: list[str] | None = None,
    show_config: bool = False,
    exe: str = "rfd4-generate",
) -> list[str]:
    """构造 ``rfd4-generate`` 的完整 argv / build the full rfd4-generate argv. 纯函数 / pure."""
    # exe 是参数而不是在这里 shutil.which()：查 PATH 会让这个函数依赖环境，就没法在
    # 没装 rfd4-proteina 的机器上单测。解析可执行文件的事交给 cli.py。
    # `exe` is a parameter instead of a shutil.which() call: probing PATH would make this
    # function environment-dependent and untestable where rfd4-proteina is not installed.
    # Resolving the executable is cli.py's job.
    ov = merge_overrides(
        PRESET_INFER,
        {
            "inputs": str(inputs),
            "out_dir": str(out),
            "num_replicates": str(num),
            "seed": str(seed),
            # 从 HF 拉权重并钉死 commit：不钉死的话，上游换一次权重你就复现不出同一个结果。
            # Pull weights from HF, pinned to a commit: without the pin, a new upstream
            # upload silently changes your results.
            "hf_ckpt_path": HF_MODEL_REPO,
            "hf_ckpt_revision": revision,
        },
    )

    if steps is not None:
        # 扩散步数：官方默认 60。调低线性省时间，质量下降；不影响**峰值**显存。
        # Diffusion steps, 60 by default. Lower is linearly faster and worse, and does not
        # change PEAK memory.
        ov["generation.args.nsteps"] = str(steps)

    if recycle:
        ov["recycle_strategy"] = recycle

    if adapter is not None:
        # LoRA adapter 推理：adapter 必须配套训练时的同一个 base + autoencoder。
        # 绝对路径：Hydra 会把工作目录切到 run 目录，相对路径到那时就找不到了。
        # Generating with a LoRA adapter: it must match the exact base + AE it was trained
        # on. Absolute path, because Hydra chdirs into the run directory before resolving it.
        ov["adapter_path"] = str(Path(adapter).expanduser().resolve())
        # ★ 官方要求：带 adapter 必须关掉 compile ★ 编译后的图不会走 adapter 的 forward。
        # ★ Official requirement ★ compile must be off with an adapter.
        ov["compile_lengths"] = "null"

    if inverse_folding:
        # 反折叠：给定主链，设计序列 / inverse folding: backbone in, sequence out.
        ov["generation"] = "inverse_folding"

    # 透传项最后合并，这样用户永远能覆盖掉预设 —— 包括下面 metrics_tags 的判断。
    # Passthroughs merge last so the user can always override a preset — including the
    # metrics_tags check below, which deliberately looks at the merged dict.
    ov.update(parse_extra(extra))

    cmd = [exe, *kv_overrides(ov)]

    if not metrics:
        # metrics 默认关掉：打分要 AlphaFold2 / OpenFold3 容器，笔记本上通常没有，
        # 而且它们本身很吃显存。`~metrics` 是 Hydra 的「删掉这个 group」语法。
        # Metrics are off by default: scoring needs AF2/OF3 containers, usually absent on a
        # laptop and themselves VRAM-hungry. `~metrics` is Hydra's "delete this group".
        cmd.append("~metrics")
    elif "metrics_tags" not in ov:
        # ⚠️ 光保留 metrics 组是不够的：每个指标都由 tag 门控，而 metrics_tags 默认是空列表
        #    []，所以不设 tag 一个指标都不会算，而且**不报错**。这里只开 design 类指标——
        #    它们不需要 AF2/OF3 容器。想要 refolding 自己加：
        #      extra=["metrics_tags=[design,unconditional_refolding]"]
        # ⚠️ Keeping the metrics group is not enough: every metric is tag-gated and
        #    metrics_tags defaults to [], so nothing is computed — silently. Enable the
        #    container-free design metrics only.
        cmd.append("metrics_tags=[design]")

    if show_config:
        # 打印 Hydra 解析后的真实配置 —— 排查 override 键名对不对最快的办法。
        # Dump the resolved Hydra config: the fastest way to verify key names.
        cmd += ["--cfg", "job"]

    return cmd


# ==============================================================================================
# 3. rfd4-train
# ==============================================================================================


def crop_alignment_warning(crop: int) -> str | None:
    """crop 非 16 对齐时返回劝告文本，否则 None / advisory text when crop is not 16-aligned."""
    # 16 对齐：开启 torch.compile 时模型要求 token 维度是 16 的倍数（local_latents
    # transformer 会直接报错）。本工具箱默认关掉了 compile，所以这是**劝告不是硬性要求**，
    # 但对齐一下没坏处，也方便以后把 compile 打开。
    # 16-alignment: with torch.compile on, the model requires a 16-aligned token dim. This
    # toolbox disables compile by default, so this is advisory, not fatal — but aligning
    # costs nothing and keeps the compile path open.
    if crop % 16 == 0:
        return None
    aligned = max(16, (crop // 16) * 16)
    return (
        f"--crop {crop} 不是 16 的倍数 / not 16-aligned；"
        f"开启 torch.compile 时会报错，建议用 {aligned} 或 {aligned + 16}。\n"
        f"Fine while compile is off (the default here); use {aligned} or {aligned + 16} "
        f"otherwise."
    )


def build_train_cmd(
    *,
    experiment: str = FINETUNE_EXPERIMENT,
    out: str | Path = "runs/ft",
    lora_r: int | None = None,
    lr: float | None = None,
    batch_size: int | None = 1,
    workers: int | None = 0,
    accum: int | None = 8,
    crop: int | None = 128,
    smoke: bool = False,
    resume: str | Path | None = None,
    revision: str = HF_MODEL_REVISION,
    extra: list[str] | None = None,
    show_config: bool = False,
    exe: str = "rfd4-train",
) -> list[str]:
    """构造 ``rfd4-train`` 的完整 argv / build the full rfd4-train argv. 纯函数，不打印 / pure."""
    # 不在这里打印 crop 的 16 对齐劝告：构造器保持纯函数，告警由 cli.py 调
    # crop_alignment_warning() 自己打。
    # The 16-alignment advisory is NOT printed here: builders stay pure, so cli.py calls
    # crop_alignment_warning() and prints it itself.
    ov = merge_overrides(
        PRESET_FINETUNE,
        {
            "experiment": experiment,
            # HF 便携权重包：提供 nn / flowmatcher / AE 配置。
            # The portable HF bundle supplies nn, flowmatcher and AE settings.
            "hf_ckpt_path": HF_MODEL_REPO,
            "hf_ckpt_revision": revision,
            # 官方教程里显式设 null：权重从 HF bundle 来，不走本地 native ckpt。
            # The tutorial sets this to null: weights come from the HF bundle.
            "pretrain_ckpt_path": "null",
            "out_dir": str(out),
        },
    )

    if lora_r is not None:
        ov["lora.r"] = str(lora_r)
        # alpha = 2r：LoRA 的缩放是 alpha/r，取 2r 就把缩放锁在 2，改秩时不用重调学习率。
        # 官方发布的 adapter 也是这个比例（r=32, alpha=64.0，见 constants.OFFICIAL_LORA）。
        # alpha = 2r: LoRA scales by alpha/r, so 2r pins the scale at 2 and lets you change
        # the rank without retuning the LR. The released adapter uses the same ratio
        # (r=32, alpha=64.0 — see constants.OFFICIAL_LORA).
        ov["lora.lora_alpha"] = str(float(lora_r * 2))

    if lr is not None:
        ov["opt.lr"] = str(lr)

    if batch_size is not None:
        # 官方微调 experiment (tutorial/finetune_test_dataset) 用 dataloaders.batch_size: 4；
        # 16 GB 上降到 1。/ The official experiment uses 4; drop it to 1 on 16 GB.
        ov["dataloaders.batch_size"] = str(batch_size)

    if workers is not None:
        # 官方微调 experiment 用 num_workers: 0（数据集小，多进程不划算）。
        # The official experiment uses num_workers: 0 for its tiny dataset.
        ov["dataloaders.num_workers"] = str(workers)

    if accum is not None:
        # 梯度累积用时间换等效批大小；batch=1 时它**不改变峰值显存**。
        # Gradient accumulation buys effective batch size with time; at batch=1 it does not
        # change peak memory.
        ov["opt.accumulate_grad_batches"] = str(accum)

    if crop is not None:
        # ★ 训练显存的头号旋钮 ★ 调的是 collate 的 token 维度 I，不是 crop_size。
        #
        # ⚠️ 原因在 configs/datasets/train/pipeline_defaults.yaml：
        #        crop_size: ${oc.select:dataloaders.train.dataloader_params
        #                     .collate_fn.fixed_dimensions.I, 256}
        #    crop_size 是**从 I 派生出来的**。只改 crop_size 的话，collate 仍然会把每个
        #    batch 补齐回 I=256，显存一点都省不下来，反而破坏了「两者不能不一致」的不变量。
        #    改 I 会把 crop_size 一起带下去。
        # ★ The biggest training-memory knob ★ it is the collate token dim I, not crop_size:
        #    pipeline_defaults.yaml DERIVES crop_size from I. Lowering crop_size alone still
        #    lets collate pad every batch back up to I=256 — no memory saved, and the
        #    invariant broken. Lowering I brings crop_size down with it.
        ov[COLLATE_TOKEN_DIM] = str(crop)

    if smoke:
        ov.update(PRESET_SMOKE)

    if resume is not None:
        # resume 恢复的是完整 trainer 状态（优化器、调度器、step 数），与 pretrain_ckpt_path
        # 互斥：两个一起给，等于一边说「从头加载预训练权重」一边说「接着上次练」。
        # resume restores the FULL trainer state (optimizer, scheduler, step count) and is
        # mutually exclusive with pretrain_ckpt_path — passing both says "load pretrained
        # weights fresh" and "continue where you left off" at the same time.
        ov["resume_ckpt_path"] = str(Path(resume).expanduser().resolve())
        ov.pop("pretrain_ckpt_path", None)

    # 透传项最后合并，用户永远能覆盖预设 / passthroughs merge last so the user always wins.
    ov.update(parse_extra(extra))

    cmd = [exe, *kv_overrides(ov)]
    if show_config:
        cmd += ["--cfg", "job"]
    return cmd


# ==============================================================================================
# 4. export-adapter
# ==============================================================================================

#: 导出脚本模板。这段 Python 照搬官方开发者指南给出的导出方法，不做改动。
#: Export snippet, taken as-is from the official developer guide.
#: 它是**生成出来的另一个进程的源码**，所以模板里 `{{ckpt}}` 的双括号是故意的：
#: str.format 之后它才变成生成代码里 f-string 的 `{ckpt}`。
#: This is source code for ANOTHER process, so the doubled braces are deliberate: after
#: str.format they become the `{ckpt}` of an f-string in the generated file.
EXPORT_SNIPPET: Final[str] = """\
# 由 rfd4lab 生成 / generated by rfd4lab export-adapter
# 把训练产出的 checkpoint 里的 LoRA 权重抽出来，存成标准 PEFT adapter 目录。
# Extract the LoRA weights from a training checkpoint into a standard PEFT
# adapter directory (adapter_config.json + adapter_model.safetensors).
from rfproteina.proteina import Proteina
from rfproteina.utils.lora import save_lora_adapter

ckpt = {ckpt!r}
out = {out!r}

print(f"[1/2] 载入 checkpoint / loading checkpoint: {{ckpt}}")
# map_location="cpu": 导出不需要 GPU，省显存
# map_location="cpu": exporting needs no GPU
model = Proteina.load_from_checkpoint(
    ckpt,
    map_location="cpu",
    weights_only=False,
    load_training_metrics=False,
)

print(f"[2/2] 导出 adapter / saving adapter: {{out}}")
save_lora_adapter(model, out)
print("OK")
"""


def build_export_adapter_script(ckpt: str, out: str) -> str:
    """生成导出 LoRA adapter 的 Python 脚本文本 / the export script's source. 纯函数 / pure."""
    # 用 !r 而不是裸插值：Windows 路径里的反斜杠必须被 repr 转义，否则生成的脚本里
    # 'C:\\new\\x.ckpt' 的 \n 会变成换行，路径直接烂掉。
    # !r, not bare interpolation: backslashes in a Windows path must be repr-escaped, or the
    # \n in 'C:\\new\\x.ckpt' becomes a newline in the generated script.
    return EXPORT_SNIPPET.format(ckpt=ckpt, out=out)


def pick_checkpoint(ckpt_dir: Path) -> Path | None:
    """从目录里挑一个 .ckpt（优先 ema，其次 last）/ pick one .ckpt, preferring ema then last."""
    # rfd4-train 把 checkpoint 写在 <out_dir>/checkpoints/ 下，不是 <out_dir>/last.ckpt——
    # 这是用户第一次导出 adapter 时最常踩的坑，所以这里接受目录并自动挑。
    # rfd4-train writes under <out_dir>/checkpoints/, NOT <out_dir>/last.ckpt. That is the
    # most common first-export mistake, so this accepts the directory and picks for you.
    found = sorted(ckpt_dir.rglob("*.ckpt"))
    if not found:
        return None
    # EMA 权重优先：EMA 是训练全程的指数滑动平均，比最后一步的瞬时权重稳。
    # Prefer EMA: it is the exponential moving average over training, steadier than the
    # instantaneous weights of the final step.
    for pref in ("ema", "last"):
        hit = [c for c in found if pref in c.name.lower()]
        if hit:
            return hit[0]
    return found[0]


# ==============================================================================================
# 5. 唯一的 subprocess 调用点 / the one subprocess site
# ==============================================================================================


def run(
    cmd: list[str],
    *,
    print_only: bool = False,
    cwd: Path | None = None,
    check: bool = True,
) -> int:
    """回显并执行一条命令 / echo a command then run it; print_only 时只打印. 返回退出码 / rc."""
    # 先回显再执行：上游工具箱的全部价值就是「让你看懂这条命令」，命令本身是可复制的。
    # Echo first: the whole point of this toolbox is that you can read — and paste — the
    # command it is about to run.
    rule("命令 / command")
    print(f"{C.DIM}  $ {render_cmd(cmd)}{C.OFF}")
    if cwd:
        print(f"{C.DIM}    (cwd: {cwd}){C.OFF}")
    rule()
    if print_only:
        warn("print_only：未执行 / not executed")
        return 0
    # list 形式 + 不开 shell：override 字符串里有 [] = ~ +，交给 shell 解析必然出事。
    # List form, never shell=True: the override strings are full of [] = ~ + which a shell
    # would mangle.
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if check and proc.returncode != 0:
        err(f"命令失败，退出码 {proc.returncode} / command failed with code {proc.returncode}")
    return proc.returncode
