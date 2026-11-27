"""
rfd4lab.constants — 已核实的上游常量 / verified upstream constants
====================================================================================

本模块只装「事实」，不装逻辑。每一个数字都来自 ``nvidia/RFD4-Proteina-Diffusers``
的官方 config 与 safetensors 头部、官方训练脚本、或官方文档，注释里逐条标注核实来源。
唯一的函数 :func:`official_lora_param_count` 只是把官方公布的 2,752,512 重新算一遍——
这是本复现能够**精确**对上的两个算术恒等式之一（另一个是 178,448,304 + 257,152,552）。

This module holds facts, not logic. Every number is read from the official
``nvidia/RFD4-Proteina-Diffusers`` config / safetensors headers, from the official
training script, or from the official docs; each carries a comment saying where it was
verified. The one function, :func:`official_lora_param_count`, merely re-derives the
officially published 2,752,512 — one of the two arithmetic identities this reproduction
matches exactly (the other being 178,448,304 + 257,152,552 == 435,600,856).

★ 不要在这里发明数字 ★ 上游没写的，就不要写进来。
★ Never invent a number here ★ if upstream does not state it, it does not belong.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "ARCH",
    "COLLATE_TOKEN_DIM",
    "DENSE_MASK_BACKENDS",
    "DIFFUSERS_LORA_TARGETS",
    "DIFFUSERS_REPO_URL",
    "EXAMPLES",
    "FINETUNE_EXPERIMENT",
    "GIT_REPO",
    "HF_DIFFUSERS_REPO",
    "HF_MODEL_REPO",
    "HF_MODEL_REVISION",
    "INFERENCE_VRAM_GB",
    "NATIVE_LORA_TARGETS",
    "NIM",
    "OFFICIAL_EXAMPLE_DIR",
    "OFFICIAL_LORA",
    "OFFICIAL_SCRIPT",
    "OFFICIAL_TRAIN_DEFAULTS",
    "PARAM_SOURCES",
    "PIPE_REQUIRED_KEYS",
    "PREP_COMMIT",
    "PRESET_FINETUNE",
    "PRESET_INFER",
    "PRESET_SMOKE",
    "PY_MAX_EXCL",
    "PY_MIN",
    "VENV_GB",
    "WEIGHTS_GB",
    "official_lora_param_count",
]


# ==============================================================================================
# 1. 上游钉死的仓库与版本 / upstream repos and pinned revisions
#
# 钉 commit 不是洁癖，是复现的前提：官方教程本身就钉死了 revision。
# Pinning is not fussiness; it is the precondition for reproducibility — the official
# tutorial pins the revision itself.
# ==============================================================================================

#: 权重仓库 / weights repo。核实来源：官方文档 + 官方微调教程。
HF_MODEL_REPO: Final[str] = "nvidia/RFD4-Proteina"

#: 官方微调教程钉死的 commit / the commit the official fine-tune tutorial pins.
#: 核实来源：官方教程命令行（upstream tutorial command line）。
HF_MODEL_REVISION: Final[str] = "a06e2509c7033b010fc43614e9fd840303588502"

#: Diffusers 移植版权重仓库 —— §1 的所有架构数字都读自这里的 config / safetensors 头部。
#: The Diffusers port; every architecture number below was read from its config +
#: safetensors headers. 核实来源：官方 HF 仓库 / official HF repo.
HF_DIFFUSERS_REPO: Final[str] = "nvidia/RFD4-Proteina-Diffusers"

#: ``prepare_cif`` 必须钉死到这个 commit —— 它提供本权重的编码器所需的手性与元素特征。
#: Pin ``prepare_cif`` here: it supplies the chirality / element features this checkpoint's
#: encoder expects. 核实来源：官方安装命令 / official install command.
PREP_COMMIT: Final[str] = "c9959efdebd75ac7fe9129fbbf0e291a6e0487d5"

#: 原生（非 Diffusers）上游源码仓库 / the native upstream source repo.
#: 核实来源：官方文档 / official docs.
GIT_REPO: Final[str] = "https://github.com/RosettaCommons/RFD4-Proteina.git"

#: Diffusers 本体仓库。``RFD4ProteinaPipeline`` 要到 0.42.0.dev0 才并入，所以必须装 git 版。
#: The pipeline only landed in 0.42.0.dev0, so the git build is mandatory.
#: 核实来源：官方安装说明 / official install instructions.
DIFFUSERS_REPO_URL: Final[str] = "https://github.com/huggingface/diffusers"

#: 官方微调教程使用的 Hydra experiment 名 / the experiment name used by the official
#: fine-tune walkthrough. 核实来源：官方教程 / official tutorial.
FINETUNE_EXPERIMENT: Final[str] = "tutorial/finetune_test_dataset"

#: 官方 LoRA 训练脚本在 diffusers 仓库里的相对路径（posix 写法，跨平台拼接用 PurePosixPath）。
#: Where the official training script lives inside the diffusers repo (posix string).
#: 核实来源：diffusers 仓库目录结构 / the diffusers repo tree.
OFFICIAL_EXAMPLE_DIR: Final[str] = "examples/rfd4_proteina"

#: 官方 LoRA 训练脚本文件名 / the official LoRA training script's filename.
#: 核实来源：diffusers 仓库 / the diffusers repo.
OFFICIAL_SCRIPT: Final[str] = "train_rfd4_proteina_lora.py"

#: RFD4-Proteina 要求的 Python 版本区间 [PY_MIN, PY_MAX_EXCL) / the required Python range.
#: 上游官方只支持 3.12；区间上界留到 3.15 是为了让 doctor 给出 warn 而不是直接 fail。
#: Upstream officially supports 3.12 only; the exclusive upper bound lets `doctor` warn
#: rather than hard-fail on newer interpreters. 核实来源：官方文档 / official docs.
PY_MIN: Final[tuple[int, int]] = (3, 12)
PY_MAX_EXCL: Final[tuple[int, int]] = (3, 15)

#: 权重包大小（flow + autoencoder），用于下载前的磁盘检查 / weight bundle size, for the
#: pre-download disk check. 核实来源：官方 HF 仓库文件大小 / HF repo file sizes.
WEIGHTS_GB: Final[float] = 1.7

#: 虚拟环境的大致占用（torch + CUDA wheels 是大头）/ rough venv footprint, dominated by the
#: torch + CUDA wheels. 核实来源：官方安装配方实测 / measured from the official recipe.
VENV_GB: Final[float] = 7.0


# ==============================================================================================
# 2. 架构事实 / architecture facts
#
# 读自 nvidia/RFD4-Proteina-Diffusers 的 config 与 safetensors 头部。
# 结构与上游 rfd4_diffusers_demo.py 的 ARCH 字典逐键一致，因为 arch_report() 直接按键取值。
# Read from the Diffusers port's config + safetensors headers. The shape matches the
# upstream ARCH dict key-for-key, because arch_report() indexes it directly.
# ==============================================================================================

ARCH: Final[dict] = {
    # 435,600,856 = FP32 1.743 GB = BF16 0.871 GB。核实来源：safetensors 头部求和。
    # Verified by summing the safetensors headers.
    "total_params": 435_600_856,
    "transformer": {
        "class": "RFD4ProteinaTransformer",
        # 178,448,304 —— 与 vae 相加必须等于 total_params（§1.1 恒等式之一）。
        # Must add up with `vae` to total_params — identity #1 of the reproduction.
        "params": 178_448_304,
        "nlayers": 14,
        "nheads": 12,
        "token_dim": 768,
        "pair_repr_dim": 384,
        "dim_cond": 256,
        "latent_dim": 32,
        "num_sequence_classes": 147,
        # pair track 每 2 层更新一次 —— pair 是 O(N²)，这就是长序列显存的来源。
        # The pair track updates every 2 layers; it is O(N²) and drives long-sequence memory.
        "update_pair_repr_every_n": 2,
    },
    "vae": {
        "class": "RFD4ProteinaAutoencoder",
        "params": 257_152_552,
        # ⚠️ VAE 的 pair_repr_dim=256 / dim_cond=128 与 transformer 的 384 / 256 **不同**，
        # 绝不能共用常量。⚠️ The VAE's pair_repr_dim / dim_cond differ from the transformer's;
        # never share the constants.
        "nlayers": 12,
        "nheads": 12,
        "token_dim": 768,
        "latent_dim": 32,
        "n_residue_types": 147,
        "pair_repr_dim": 256,
        "dim_cond": 128,
    },
    # 两个同类 RFD4ProteinaScheduler 实例，各管一个模态。
    # ⚠️ 不是 FlowMatchEulerDiscreteScheduler，**没有** num_train_timesteps。
    # Two instances of the same RFD4ProteinaScheduler, one per modality. It is NOT
    # FlowMatchEulerDiscreteScheduler and there is NO num_train_timesteps.
    # 核实来源：scheduler config 文件 / the scheduler config files.
    "schedulers": {
        "bb_ca_scheduler": {
            "noise_mode": "1/t",
            "schedule_mode": "log",
            "tsr_k": 16.0,
            "tsr_sigma": 3.0,
        },
        "local_latents_scheduler": {
            "noise_mode": "tan",
            "schedule_mode": "power",
            "tsr_k": 4.0,
            "tsr_sigma": 12.0,
        },
    },
    # 60 步采样；每步的 recycle 深度写在 model_index.json 的 recycle_depths（60 项，和 = 180）。
    # 60 sampling steps; per-step recycle depths live in model_index.json (60 entries, sum 180).
    "num_inference_steps": 60,
    "recycle_depth_sum": 180,
}

#: 两个调度器共享的 ODE/SDE 与尾步参数 / the ODE-SDE and tail-step knobs both schedulers share.
#: 核实来源：scheduler config / the scheduler configs.
SCHEDULER_SHARED: Final[dict[str, float | int]] = {
    "t_lim_ode": 0.95,
    "t_lim_ode_below": 0.02,
    "tail_steps": 10,
    "tail_step_multiplier": 2,
}


# ==============================================================================================
# 2-bis. 官方托管服务 NIM v1.1.0 的公开事实 / the hosted NIM service's published facts
#
# 核实来源：https://build.nvidia.com/ipd/rfd4-proteina，2026-11-26 以 text/markdown 取回，
# 逐条与原文比对（两次独立取回字节一致）；UI 的默认值另外读自该页自己交付的 playground
# 组件 JS。
#
# ⚠️ 这一节和 §2 的 ARCH **不是同一个东西** ⚠️
#    ARCH 读自 Diffusers 移植版的权重文件；这一节读自 NVIDIA 发布的托管服务规格页。
#    两边的参数量差 21,609，全部落在 autoencoder 上 —— 见 PARAM_SOURCES。
#    This section is NOT §2's ARCH. ARCH comes from the Diffusers port's weight files; this
#    comes from NVIDIA's hosted-service spec page. They disagree by 21,609 parameters, all of
#    it in the autoencoder. See PARAM_SOURCES.
# ==============================================================================================

#: 参数量的几个出处 —— 它们**互相不等**，所以逐个署名，不挑一个当「官方值」。
#: Several sources for the parameter count. They DISAGREE, so each is attributed separately
#: instead of one being promoted to "the official figure".
#:
#: ✅ 这一组数**不再是抄来的** —— 它们现在可以被重新量出来 ✅
#: 这段注释曾经写着「每一个数都是抄来的，仓库里没有提交任何称重脚本」，并且写明了
#: 唯一的出路：**提交一个读头部的脚本、并把输出入库，而不是改这里的措辞**。
#: 那件事做完了：
#:
#:     scripts/weigh_official.py                     只读 safetensors 头部，不下载权重
#:     outputs/official_435m/weights_census.json     它的输出，已入库
#:     tests/test_weigh_official.py                  普查必须与这里逐项一致
#:
#: 复查：`python scripts/weigh_official.py`（两次 HTTP Range，约 343 KB 头部，
#: 官方权重本身 4.7 GB 一字节不下）。普查还把原生 checkpoint 按张量名前缀拆开，
#: 所以「两边 denoiser 参数量相同、差值 21,609 整个落在 autoencoder 上」现在也是
#: 量出来的，不再是断言。
#: ✅ These numbers are no longer transcribed: they can be re-measured ✅
#: `scripts/weigh_official.py` reads the safetensors headers over HTTP Range (no tensor data
#: is downloaded), `outputs/official_435m/weights_census.json` is its committed output, and
#: `tests/test_weigh_official.py` holds the two in agreement. The census also splits the
#: native checkpoint by tensor-name prefix, so "the denoisers match and the whole 21,609 sits
#: in the autoencoder" is now a measurement rather than a claim.
#:
#: ⚠️ 仍然要说清楚的是 ⚠️ 量的是**参数个数**，不是权重比特：本仓库从不比对张量。
#: Counts, never bits: nothing here compares tensors.
PARAM_SOURCES: Final[dict] = {
    # §2 的 ARCH 用的就是这一套 / the set §2's ARCH uses.
    "diffusers_port": {
        "repo": HF_DIFFUSERS_REPO,
        "revision": None,  # 上游没有为这个仓库钉死 revision / upstream pins none here.
        "transformer": 178_448_304,
        "autoencoder": 257_152_552,
        "total": 435_600_856,
        "note": "safetensors 头部求和 / summed safetensors headers",
    },
    # 官方原生权重。一个 model.safetensors 里装着两个模型，按张量名前缀拆开：
    # `nn.*` 是 denoiser，`autoencoder.*` 是 VAE。
    # One file holds both models; `nn.*` is the denoiser and `autoencoder.*` the VAE.
    "official_checkpoint": {
        "repo": HF_MODEL_REPO,
        "revision": HF_MODEL_REVISION,
        "transformer": 178_448_304,
        "autoencoder": 257_174_161,
        "total": 435_622_465,
        "note": "读自官方 model.safetensors 头部，由 scripts/weigh_official.py 复现 / "
        "read from the native safetensors header; reproduced by scripts/weigh_official.py",
    },
    #: 服务规格页 Specifications 栏印的数字，与上一行的 total 相等。
    #: The Specifications field; equal to the `total` on the line above.
    "nim_specifications": 435_622_465,
    #: 同一页 Model Architecture 栏的三位有效数字写法。它和上面那个数**对不上**：
    #: 435,622,465 取三位有效数字是 4.36e8，不是 4.34e8。官方页自己没有解释这一处。
    #: The same page's Model Architecture figure. It does NOT round to the Specifications
    #: number (435,622,465 is 4.36e8 to three significant figures). The page offers no
    #: reconciliation; both are reported here rather than one being silently preferred.
    "nim_model_card_rounded": "4.34e8 (trunk 1.78e8, autoencoder 2.56e8)",
}

#: 官方托管服务的版本、入口、限制与任务清单 / the hosted service's version, endpoint,
#: limits and task list. 核实来源：上面那一节的页面。
NIM: Final[dict] = {
    "page": "https://build.nvidia.com/ipd/rfd4-proteina",
    #: ⚠️ 模型版本和 API 版本**不是一个数** ⚠️ 概览页写 "RFD4-Proteina version 1.1.0"，
    #: API 参考页写 "OpenAPI: 3.1.0. API version: 1.0.0."。页面上写「API v1.1.0」是错的。
    #: ⚠️ Model version and API version differ. Never print "API v1.1.0".
    "version": "1.1.0",
    "api_version": "1.0.0",
    "released": "2026-11-16",
    "endpoint": "https://health.api.nvidia.com/v1/biology/ipd/rfd4-proteina/generative",
    "poll_header": "NVCF-POLL-SECONDS: 300",
    "client_timeout_s": 600,
    #: 设计长度上限 / the stated design-length ceiling.
    "max_tokens": 1024,
    "publisher": "NVIDIA GenAI × Institute for Protein Design (Baker Lab)",
    "license": "BSD 3-Clause · Copyright (c) 2026, Institute for Protein Design, UW",
    "structure_format": "mmcif",
    #: API 服务的 7 个任务 / the seven tasks the API serves.
    "tasks": (
        "generation",
        "motif_scaffolding",
        "enzyme_design",
        "small_molecule_binder",
        "antibody_design",
        "partial_diffusion",
        "inverse_folding",
    ),
    #: 三个具名 recycle 档，全部 60 步，差别在 trunk 前向次数 / three named tiers.
    #: ⚠️ 185 ≠ §2 ARCH 的 recycle_depth_sum=180：那是 Diffusers 移植版 model_index.json
    #: 的 60 项之和，这是托管服务 thinking_medium 的公布值。又一处两边不等的地方。
    #: ⚠️ 185 is NOT ARCH's recycle_depth_sum of 180 — another place the two artifacts differ.
    #: peak_depth 只有 medium 一档有公布值；low / high 的峰值深度上游没写，不要补。
    #: Only medium's peak depth is published; low / high are NOT STATED — do not invent them.
    "recycle": {
        "thinking_low": {"steps": 60, "trunk_passes": 110},
        "thinking_medium": {"steps": 60, "trunk_passes": 185, "peak_depth": 6},
        "thinking_high": {"steps": 60, "trunk_passes": 295},
    },
    "recycle_default": "thinking_medium",
    #: 上游对「什么决定耗时」的原话 / upstream's own words on what drives runtime.
    "recycle_note": "耗时跟 trunk 前向次数走，不跟步数走 / runtime scales with trunk passes, not steps",
    #: 官网 playground 的两个滑块及其默认值 / the playground's two sliders and defaults.
    "playground": {
        "num_designs": {"min": 1, "max": 10, "default": 2},
        "diffusion_steps": {"min": 1, "max": 100, "default": 50},
        #: 只有步数 ≥ 9 时请求体才带上 recycle_strategy / the strategy is sent only then.
        "recycle_strategy_from_steps": 9,
        "presets": 10,
    },
    #: NVIDIA 自己的功能验证集 / NVIDIA's own functional check.
    "verification": {
        "inputs": 87,
        "families": 12,
        "breakdown": {"motif_scaffolding": 50, "generation": 25, "binder_interchain": 12},
        "note": "功能检查，不是设计质量基准 / a functional check, not a design-quality benchmark",
    },
    #: 奖励引导搜索的开销公式 / the reward-guided search cost formula.
    "search_cost": "beam_width * n_branch * (len(step_checkpoints) - 1)",
    "citation": "Watson et al. 2023, Nature 620:1089-1100, doi:10.1038/s41586-023-06415-8",
}


# ==============================================================================================
# 3. LoRA —— 上游最危险的坑就在这一节 / the section where upstream's worst footgun lives
# ==============================================================================================

#: 原生 rfproteina 路径的 LoRA 目标名 / the native path's LoRA target names.
#: 核实来源：原生 LoRA 配置默认值 / the native config's default target_modules.
NATIVE_LORA_TARGETS: Final[tuple[str, ...]] = ("to_qkv", "to_out_node")

#: Diffusers 移植版的 LoRA 目标名 / the Diffusers port's LoRA target names.
#: 核实来源：官方发布的 adapter 配置 / the released adapter's config.
DIFFUSERS_LORA_TARGETS: Final[tuple[str, ...]] = ("to_q", "to_k", "to_v", "to_out")

# ★★ 两套名字不能混用 ★★
# Diffusers 转换时把原生那个**融合的** to_qkv 拆成了 to_q / to_k / to_v，并把 to_out_node
# 改名为 to_out。所以：
#   · 在 Diffusers 模型上用 ("to_qkv", "to_out_node")  → 命中 0 个模块
#   · 在原生模型上用 ("to_q","to_k","to_v","to_out")   → 命中 0 个模块
# 而 PEFT 在命中 0 个模块时**不会抛异常**：训练照跑、loss 照打印、显存照吃，
# 但 LoRA 分支根本不在计算图里，训练结果等于什么都没学到。
# 这就是为什么 rfd4lab.model.lora.inject_lora 默认 strict=True，命中 0 个就直接报错。
#
# ★★ The two sets are NOT interchangeable ★★ The Diffusers conversion SPLIT the fused
# `to_qkv` into `to_q`/`to_k`/`to_v` and renamed `to_out_node` to `to_out`. Using the native
# names on the Diffusers port (or vice versa) matches ZERO modules — and PEFT does NOT raise:
# training runs, the loss prints, VRAM is consumed, and absolutely nothing is learned.
# That silent no-op is why rfd4lab.model.lora.inject_lora defaults to strict=True.

#: 官方 LoRA 配方 / the official LoRA recipe, read from the released adapter's config.
#: 核实来源：官方发布的 adapter 配置 / the released adapter config.
#: 注：上游把 target_modules 存成 list；这里用 tuple 以保证常量不可变，
#: 需要上游原始形状时 list(OFFICIAL_LORA["target_modules"]) 即可。
#: Note: upstream stores target_modules as a list; a tuple is used here so the constant is
#: immutable — list(...) recovers the upstream shape.
OFFICIAL_LORA: Final[dict] = {
    "r": 32,
    "lora_alpha": 64.0,
    "lora_dropout": 0.0,
    "bias": "none",
    "init_lora_weights": "gaussian",
    "target_modules": DIFFUSERS_LORA_TARGETS,
    # 只适配 transformer，VAE 完全冻结 → 2,752,512 可训练参数 = 全模型的 0.63%。
    # Transformer only, VAE fully frozen -> 2,752,512 trainable params = 0.63% of the model.
    "trainable_params": 2_752_512,
}

#: 官方 Diffusers 训练脚本 train_rfd4_proteina_lora.py 的默认值。
#: The official training script's defaults. 核实来源：脚本的 argparse 本身 / the script's own
#: argparse defaults. 全部保持字符串，因为它们是要直接拼到命令行里的。
#: Kept as strings because they go straight onto a command line.
OFFICIAL_TRAIN_DEFAULTS: Final[dict[str, str]] = {
    "--rank": "32",
    "--lora_alpha": "64.0",
    "--lora_dropout": "0.0",
    "--learning_rate": "5e-05",
    "--max_tokens": "384",
    "--max_train_steps": "500",
    "--gradient_accumulation_steps": "2",
    "--recycle_depth": "1",
    "--lr_scheduler": "constant",
    "--adam_weight_decay": "1e-4",
    "--max_grad_norm": "1.0",
    "--checkpointing_steps": "250",
    "--validation_steps": "250",
}


def official_lora_param_count(
    nlayers: int = 14, token_dim: int = 768, r: int = 32, n_targets: int = 4
) -> int:
    """LoRA 可训练参数数 / trainable LoRA params: nlayers * n_targets * 2 * token_dim * r."""
    # 每个目标是一个 [token_dim, token_dim] 的 Linear，LoRA 给它加 A[r,d] 和 B[d,r] 两块，
    # 所以是 2 * token_dim * r。默认值代入得 14*4*2*768*32 = 2,752,512，与官方公布值一致。
    # Each target is a [token_dim, token_dim] Linear; LoRA adds A[r,d] and B[d,r], hence
    # 2 * token_dim * r. The defaults give 14*4*2*768*32 = 2,752,512 == the official figure.
    return nlayers * n_targets * 2 * token_dim * r


# ==============================================================================================
# 4. Diffusers pipeline 的输入划分 / how the pipeline splits its inputs
# ==============================================================================================

#: pipeline 的直传 kwargs；其余特征必须塞进 conditioning_features。
#: Direct pipeline kwargs; every other feature goes into conditioning_features.
#: 核实来源：pipeline 源码签名 / the pipeline's source signature.
PIPE_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "padding_mask",
    "is_in_context_conditioning",
    "supports_local_latent",
    "token_type",
    "atom37_mask",
    "coords_nm",
)

#: 仓库自带的 9 个示例任务 / the 9 example tasks shipped in the repo.
#: 核实来源：官方示例目录 / the official examples directory.
EXAMPLES: Final[tuple[str, ...]] = (
    "unconditional",
    "motif_scaffolding",
    "protein_binder",
    "small_molecule_binder",
    "enzyme_design",
    "inverse_folding",
    "partial_diffusion",
    "nanobody",
    "antibody_design",
)


# ==============================================================================================
# 5. 16 GB 预设 / 16 GB VRAM presets
#
# 每一条都写明「为什么」。要更激进地省显存就改这里，不要去改函数体。
# Every entry says *why*. Tune memory here, never in the function bodies.
# 全部是 Hydra override 的 KEY=VAL 字符串，所以 value 一律是 str（含 "null" / "true"）。
# These are Hydra KEY=VAL overrides, so every value is a str (including "null" / "true").
# ==============================================================================================

#: 推理预设 / inference presets for ``rfd4-generate``.
PRESET_INFER: Final[dict[str, str]] = {
    # 批大小 1：显存占用与 batch 近似线性，笔记本上没有理由 >1。
    # batch size 1: memory scales ~linearly with batch; no reason to exceed 1 on a laptop.
    "batch_size": "1",
    # 关闭 torch.compile 预热：编译本身要额外显存和几分钟预热时间，小卡上得不偿失。
    # 官方 quickstart 也是这么做的。
    # Disable the torch.compile warm-up: compilation costs extra VRAM and minutes of
    # warm-up. The official quickstart disables it too.
    "compile_lengths": "null",
    # bf16 混合精度：Ada (sm_89) 原生支持 bf16，省一半激活显存。
    # bf16 mixed precision: Ada (sm_89) supports bf16 natively; halves activation memory.
    "precision": "bf16-mixed",
    # 最浅的 recycle 档位 = 最少的 trunk 前向次数 = 最省时间和峰值显存。
    # 档位 / tiers: thinking_low(120) < thinking_medium(180, 默认/default) < thinking_high(300)
    # thinking_low = fewest trunk passes = cheapest in both time and peak memory.
    "recycle_strategy": "thinking_low",
    # dataloader worker：笔记本内存有限，2 个够了。
    # Laptops have limited RAM; 2 workers is plenty.
    "num_workers": "2",
}

#: LoRA 微调预设 / LoRA fine-tuning presets for ``rfd4-train``.
#:
#: 注意：LoRA 把「可训练参数」从 ~160M 压到百万级，优化器状态几乎可以忽略——
#: 这才是 16 GB 上能做微调的根本原因。全量微调不建议在 16 GB 上尝试。
#: LoRA cuts trainable params from ~160M to ~1M, so optimizer state becomes negligible;
#: that is what makes fine-tuning viable at 16 GB. Full fine-tuning is not recommended here.
PRESET_FINETUNE: Final[dict[str, str]] = {
    # 单卡模式：不走 SLURM / DDP。笔记本必须加这个。
    # Single-GPU mode: no SLURM, no DDP. Required on a laptop.
    "+single": "true",
    # 关掉 Weights & Biases，否则会要求登录。
    # Turn off W&B, otherwise it asks you to log in.
    "log.log_wandb": "false",
    # --- LoRA 本体 / LoRA proper ---
    # r=8 是显存与表达力的平衡点；官方发布的 adapter 用的是 r=32。
    # 16 GB 上从 8 起步，显存有余量再往上调。
    # r=8 balances memory and capacity. The released adapter used r=32; start at 8 on
    # 16 GB and raise it if you have headroom.
    "lora.r": "8",
    "lora.lora_alpha": "16.0",
    "lora.lora_dropout": "0.0",
    "lora.train_bias": "none",
    # ★ LoRA 的硬性前提，不是可选项 ★
    # rfproteina/utils/lora.py 里有显式检查：attention_type 不是 "torch" 就直接抛
    #   "PEFT LoRA requires nn.attention_type=torch; fused attention bypasses
    #    adapter forwards."
    # 因为 cuequivariance 的融合 attention 会绕过 adapter 的 forward，LoRA 根本不参与计算。
    # 官方发布的 LoRA 配置里也把 attention_type 写死成 torch。
    # ★ REQUIRED for LoRA, not optional ★ rfproteina/utils/lora.py raises unless
    # attention_type == "torch": the fused cuequivariance kernel bypasses the adapter
    # forward entirely. The released LoRA config pins torch too.
    "nn.attention_type": "torch",
    # 关闭 torch.compile：编译期的显存尖峰在小卡上容易直接 OOM。官方的
    # tutorial/finetune_test_dataset experiment 自己也设了 use_torch_compile: false。
    # Disable compile: the compilation-time spike OOMs small cards. The official
    # tutorial/finetune_test_dataset experiment sets use_torch_compile: false too.
    "nn.use_torch_compile": "false",
    # bf16 混合精度训练（也是 training_proteina.yaml 的默认值）。
    # bf16 mixed precision — also the default in training_proteina.yaml.
    "precision": "bf16-mixed",
}

#: 微调时的「小步快跑」冒烟参数 / smoke-test knobs for fine-tuning.
#:
#: 官方开发者指南给的提示：用这两个把一次微调缩短到几步就停。
#: The developer guide's tip: these two cut a fine-tune down to a few steps.
PRESET_SMOKE: Final[dict[str, str]] = {
    "opt.steps_per_epoch": "3",
    "opt.max_epochs": "1",
}

# ★ 训练显存的头号旋钮 ★ 调的是 collate 的 token 维度 I，不是 crop_size。
# crop_size 是从这个 I 派生出来的（见 configs/datasets/train/pipeline_defaults.yaml），
# 单独改 crop_size 会被 collate 重新补齐回去，等于白改。
# ★ The biggest training-memory knob ★ it is the collate token dim I, not crop_size.
# crop_size DERIVES from this I, so setting crop_size alone just gets padded back up.
# 核实来源：原生仓库的 pipeline_defaults.yaml / the native repo's pipeline_defaults.yaml.
COLLATE_TOKEN_DIM: Final[str] = "dataloaders.train.dataloader_params.collate_fn.fixed_dimensions.I"


# ==============================================================================================
# 6. 显存与 attention 后端 / VRAM and attention backends
# ==============================================================================================

#: 官方公布的**推理**显存（BF16，60 步）/ official INFERENCE VRAM (BF16, 60 steps).
#: 1024-token 的设计也能装进 16 GB —— 这是官方给出的卖点数字。
#: "A 1024-token design still fits in 16 GB" is the official claim.
#: 核实来源：官方模型卡 / the official model card.
INFERENCE_VRAM_GB: Final[dict[int, float]] = {250: 1.4, 1024: 8.6}

#: 官方 435M 权重在**这台机器**上的实测 / the official 435M, measured on this laptop.
#:
#: 上面那条是官方**公布**的数；这一条是在同一块 16 GB 笔记本卡上**自己量**的。两者单位
#: 不同，不要直接相减：官方的 1.4 GB 多半只算模型张量，而这里是 ``nvidia-smi`` 读的
#: 整卡占用，含 CUDA context、缓存分配器的保留量和 199 MiB 的空载底。
#:
#: ⚠️ 这是**可行性普查，不是基准测试** ⚠️ 每档 3 次、无预热、不报百分位，远达不到
#: CLAUDE.md §2-bis 的基准合同（50 预热 + 200 计时迭代）。它回答的是「装不装得下、跑不跑得完」，
#: 不是「有多快」。轮询取峰值只能给**下界**。全部原始数据见
#: ``outputs/official_435m/single_gpu_feasibility.json``。
#:
#: 最值得记的一条：**显存没有 recycle 档位效应，时间有。** 9 次里 6 次恰好读到 3,018 MiB，
#: 三个偏高的读数全部落在最先跑的那三次。最初用 1 Hz 采样时两档读出**完全相同**的 3,031，
#: 差点把采样假象当成发现 —— 档内散布（253 MiB）本来就大于档间差异。
#: Measured here, not published. A feasibility census, not a benchmark: polling gives a lower
#: bound, and the within-tier spread exceeds any between-tier difference. Time scales with the
#: recycle tier; peak memory does not.
OFFICIAL_LOCAL_RUN: Final[dict] = {
    "gpu": "RTX 5000 Ada Laptop",
    "vram_total_mib": 16376,
    "driver": "621.40",
    "torch": "torch 2.14.1+cu126 (CUDA 12.6, Python 3.12)",
    "weights": "nvidia/RFD4-Proteina @ a06e2509",
    "script": "scripts/run_official_435m.sh",
    "artifact": "outputs/official_435m/single_gpu_feasibility.json",
    "input": "monomer-long",
    "longest_residues": 250,
    "runs": 9,
    "all_exited_zero": True,
    "peak_mib_range": "3,018–3,286",
    "peak_pct_of_total": "18.4–20.1",
    "spread_note": (
        "同一档重复跑，峰值散布 253 MiB，大于任何档间差异 —— 所以只给区间，不给单个数 / "
        "the within-tier spread exceeds any between-tier difference"
    ),
    "tiers": [
        {"tier": "low", "wall_s": "38–42", "peak_mib": "3,033–3,286"},
        {"tier": "medium", "wall_s": "49–51", "peak_mib": "3,018"},
        {"tier": "high", "wall_s": "66–69", "peak_mib": "3,018"},
    ],
    "bit_reproducible": False,
    "bit_reproducible_note": (
        "同 seed 同配置两次独立运行，.cif 大小一模一样（150,825 B）而 sha256 不同 —— "
        "「大小相同」从来不是「内容相同」的证据 / equal size is never equal content"
    ),
    "not_a_benchmark": (
        "可行性普查，不是基准测试：每档 3 次、无预热、不报百分位；轮询只给峰值下界 / "
        "feasibility census, not a benchmark"
    ),
}

# ⚠️ 官方**从未公布**训练显存数字 —— 任何训练显存的数都不要往外说。
# 训练 = 推理激活值 + 反向图 + 优化器状态；LoRA 只把优化器状态压到可忽略（2.75M 参数），
# 激活值和反向图照旧。第一次跑请自己盯 nvidia-smi。
# ⚠️ Training VRAM is officially UNPUBLISHED. Never state a number for it. Training =
# inference activations + backward graph + optimizer state; LoRA only makes the optimizer
# state negligible (2.75M params). Watch nvidia-smi on your first run.

#: pair bias 以**加性 mask** 的形式进入 attention logits，所以只有支持 dense mask 的后端能用。
#: FlashAttention 系后端会直接**报错**（它们只接受因果/块稀疏的 mask 形式）。
#: 后果：长序列训练少了一个常用的省显存手段，所以 16 GB 上 --gradient_checkpointing 几乎必开。
#: The pair bias enters as an ADDITIVE mask on the attention logits, so only dense-mask
#: backends work; FlashAttention-family backends RAISE. Consequence: one standard
#: memory-saving lever is unavailable, making --gradient_checkpointing effectively
#: mandatory at 16 GB. 核实来源：官方文档的 attention 后端说明 / the official docs.
DENSE_MASK_BACKENDS: Final[tuple[str, ...]] = (
    "native",
    "_native_cudnn",
    "_native_efficient",
    "_native_math",
    "flex",
)
