# -*- coding: utf-8 -*-
"""
tests.test_constants — 上游常量的算术与自洽性 / the upstream constants' arithmetic
====================================================================================

本文件守的是契约 §1「已核实的上游事实」。其中 §1.1 的两条**算术恒等式**是整个复现里
唯一能和官方数字精确对上的东西，所以它们是本文件的头条断言：

  1. 178,448,304 (transformer) + 257,152,552 (vae) == 435,600,856 (total)
  2. 14 层 × 4 个目标 × 2 块 (A,B) × 768 token_dim × r=32 == 2,752,512 == 官方公布值

其余断言是自洽性检查：常量之间不能互相打架（例如 lora_alpha 必须是 2r、
OFFICIAL_LORA 的目标必须就是 DIFFUSERS_LORA_TARGETS）。这类检查抓的是「改了一处
忘了另一处」，而这正是常量表最常见的腐烂方式。

This file guards contract §1. The two arithmetic identities of §1.1 are the only things in
the reproduction that match the official figures exactly, so they lead. Everything else is
internal consistency: constants must not contradict each other, which is how a table of
constants actually rots — one edit, one forgotten mirror.

⚠️ 这个文件**不验证**上游数字本身，只验证本仓库写对了、且写得自洽。
   验证上游是另一个文件的事：`tests/test_weigh_official.py` 对的是
   `scripts/weigh_official.py` 真读官方 safetensors 头部量出来的那份普查。
   （这句话以前写的是「我们没有权重可以称重」—— 那在称重脚本提交之前是对的。）
⚠️ This file does NOT verify the upstream numbers; it checks that this repo states them
   correctly and self-consistently. Verifying them against upstream is
   `tests/test_weigh_official.py`, which holds these constants against a census measured
   from the official safetensors headers by `scripts/weigh_official.py`.
"""

from __future__ import annotations

import re

import pytest

from rfd4lab import constants as K

# ==============================================================================================
# 0. 期望值 —— 从契约 §1 抄下来的第二份副本 / a second copy of the §1 numbers
#
# 刻意**不**从 K 里取值再和 K 比：那样等于「x == x」，什么都测不到。
# 这份字面量就是测试的全部价值所在 —— 它是契约文本在测试侧的落地。
# Deliberately NOT derived from K: comparing K to itself asserts nothing. These literals ARE
# the test; they are the contract's text, pinned on the test side.
# ==============================================================================================

TRANSFORMER_PARAMS = 178_448_304
VAE_PARAMS = 257_152_552
TOTAL_PARAMS = 435_600_856
OFFICIAL_LORA_TRAINABLE = 2_752_512

#: 契约 §3.1 点名必须存在的公开符号 / the public names §3.1 requires this module to export.
REQUIRED_NAMES = (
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
)


# ==============================================================================================
# 1. ★ 头条：契约 §1.1 的两条算术恒等式 ★
#    ★ Headline: the two arithmetic identities of contract §1.1 ★
# ==============================================================================================


def test_transformer_plus_vae_equals_total_params() -> None:
    """恒等式 1 / identity 1: transformer + vae == total, 精确相等 / exact."""
    assert K.ARCH["transformer"]["params"] == TRANSFORMER_PARAMS
    assert K.ARCH["vae"]["params"] == VAE_PARAMS
    assert K.ARCH["total_params"] == TOTAL_PARAMS
    # 这一行就是恒等式本身 / this line is the identity itself.
    assert TRANSFORMER_PARAMS + VAE_PARAMS == TOTAL_PARAMS
    assert K.ARCH["transformer"]["params"] + K.ARCH["vae"]["params"] == K.ARCH["total_params"]


def test_official_lora_param_count_is_2_752_512() -> None:
    """恒等式 2 / identity 2: 默认参数必须复现官方公布的 2,752,512 / the published figure."""
    assert K.official_lora_param_count() == OFFICIAL_LORA_TRAINABLE


# ==============================================================================================
# 1-bis. 两个权重产物的参数量差 / the gap between the two weight artifacts
#
# 435,600,856（Diffusers 移植版）与 435,622,465（官方原生 checkpoint，也正是 NVIDIA 服务
# 规格页印的数字）**各自都精确**，但彼此不等。这里把差值本身钉住，免得日后有人把其中一个
# 当成「唯一的官方值」，顺手把另一个改掉 —— 那会把一条真实的产物差异抹成一个笔误。
# Both totals are exact; they are NOT equal. Pinning the gap stops either one from later
# being "corrected" into the other, which would erase a real difference between artifacts.
# ==============================================================================================

NATIVE_VAE_PARAMS = 257_174_161
NATIVE_TOTAL_PARAMS = 435_622_465
PARAM_GAP = 21_609

#: 官方 API 服务的 7 个任务 / the seven tasks the hosted API serves.
NIM_TASKS = (
    "generation",
    "motif_scaffolding",
    "enzyme_design",
    "small_molecule_binder",
    "antibody_design",
    "partial_diffusion",
    "inverse_folding",
)


def test_the_two_weight_artifacts_disagree_by_21609_in_the_autoencoder() -> None:
    """两边各自自洽、互不相等，差值整个落在 autoencoder 上 / each exact, not equal."""
    port = K.PARAM_SOURCES["diffusers_port"]
    native = K.PARAM_SOURCES["official_checkpoint"]

    # 每一边自己都是精确恒等式 / each side is an exact identity on its own.
    assert port["transformer"] + port["autoencoder"] == port["total"] == TOTAL_PARAMS
    assert native["transformer"] + native["autoencoder"] == native["total"]
    assert native["autoencoder"] == NATIVE_VAE_PARAMS
    assert native["total"] == NATIVE_TOTAL_PARAMS

    # 两边 denoiser 的**参数量**相同，差的只有 autoencoder。比的是数，不是权重比特 ——
    # 本仓库没有加载过官方权重，也没有比对过张量。
    # The denoisers' parameter COUNTS match; only the autoencoder differs. Counts, not bits:
    # this repo never loads the official weights and never compares tensors.
    assert port["transformer"] == native["transformer"]
    assert native["autoencoder"] - port["autoencoder"] == PARAM_GAP
    assert native["total"] - port["total"] == PARAM_GAP

    # 服务规格页印的是原生那一边 / the spec page prints the native figure.
    assert K.PARAM_SOURCES["nim_specifications"] == NATIVE_TOTAL_PARAMS


def test_nim_model_card_figure_is_quoted_because_it_does_not_reconcile() -> None:
    """4.34e8 与 435,622,465 对不上（三位有效数字是 4.36e8），所以只能原样引用。"""
    # 不要把它解析成数字再比较 —— 它和同一页 Specifications 栏本来就不自洽，官方没有解释。
    # Never parse it back into a number: it is inconsistent with the Specifications field on
    # the official page itself, and that page offers no reconciliation.
    assert isinstance(K.PARAM_SOURCES["nim_model_card_rounded"], str)
    assert f"{NATIVE_TOTAL_PARAMS / 1e8:.2f}e8" == "4.36e8"


def test_nim_serves_seven_tasks() -> None:
    """官方 7 个任务，本复现只做其中的 generation / seven tasks; this repo does one."""
    assert K.NIM["tasks"] == NIM_TASKS
    assert len(K.NIM["tasks"]) == 7
    assert "generation" in K.NIM["tasks"]


def test_nim_recycle_tiers_are_all_60_steps_and_differ_in_trunk_passes() -> None:
    """三档都是 60 步，差别只在 trunk 前向次数 110 / 185 / 295 / all 60 steps."""
    rc = K.NIM["recycle"]
    assert sorted(rc) == ["thinking_high", "thinking_low", "thinking_medium"]
    assert [rc[k]["steps"] for k in rc] == [60, 60, 60]
    assert rc["thinking_low"]["trunk_passes"] == 110
    assert rc["thinking_medium"]["trunk_passes"] == 185
    assert rc["thinking_high"]["trunk_passes"] == 295
    assert K.NIM["recycle_default"] == "thinking_medium"
    # 只有 medium 有公布的峰值深度；另外两档上游**没写**，所以这里也不能有。
    # Only medium's peak depth is published; the other two must stay absent, not guessed.
    assert rc["thinking_medium"]["peak_depth"] == 6
    assert "peak_depth" not in rc["thinking_low"]
    assert "peak_depth" not in rc["thinking_high"]


def test_nim_recycle_budget_is_not_the_diffusers_recycle_sum() -> None:
    """thinking_medium 的 185 次 trunk 前向 ≠ ARCH 的 180：又一处产物差异，不是笔误。"""
    assert K.NIM["recycle"]["thinking_medium"]["steps"] == K.ARCH["num_inference_steps"] == 60
    assert K.ARCH["recycle_depth_sum"] == 180
    assert K.NIM["recycle"]["thinking_medium"]["trunk_passes"] != K.ARCH["recycle_depth_sum"]


def test_model_version_and_api_version_are_different_numbers() -> None:
    """概览页写模型 1.1.0，API 参考页写 API 1.0.0 —— 页面绝不能印「API v1.1.0」。"""
    assert K.NIM["version"] == "1.1.0"
    assert K.NIM["api_version"] == "1.0.0"
    assert K.NIM["version"] != K.NIM["api_version"]


def test_nim_verification_subcounts_add_up() -> None:
    """官方功能验证集：50 + 25 + 12 = 87，来自 12 个条件化家族 / the sub-counts sum to 87."""
    v = K.NIM["verification"]
    assert sum(v["breakdown"].values()) == v["inputs"] == 87
    assert v["families"] == 12


def test_official_lora_param_count_is_derived_from_arch_not_hardcoded() -> None:
    """同一个数必须能从 ARCH + OFFICIAL_LORA 独立推出来 / re-derived from the other constants."""
    # 不传默认值，全部从别的常量里取 —— 任何一处被改坏都会在这里炸。
    # Nothing defaulted: every argument comes from a different constant, so any drift explodes.
    assert (
        K.official_lora_param_count(
            nlayers=K.ARCH["transformer"]["nlayers"],
            token_dim=K.ARCH["transformer"]["token_dim"],
            r=K.OFFICIAL_LORA["r"],
            n_targets=len(K.DIFFUSERS_LORA_TARGETS),
        )
        == OFFICIAL_LORA_TRAINABLE
    )
    # OFFICIAL_LORA 自己也记了一份，两份必须一致 / the recipe carries its own copy; both agree.
    assert K.OFFICIAL_LORA["trainable_params"] == OFFICIAL_LORA_TRAINABLE


@pytest.mark.parametrize(
    ("kwargs", "factor"),
    [
        ({"r": 64}, 2.0),  # r 翻倍 → 参数翻倍 / doubling r doubles the count
        ({"r": 16}, 0.5),
        ({"nlayers": 28}, 2.0),  # 层数翻倍 / doubling the layers
        ({"n_targets": 2}, 0.5),  # 目标减半 / halving the targets
        ({"token_dim": 1536}, 2.0),
    ],
)
def test_lora_param_count_scales_linearly(kwargs: dict[str, int], factor: float) -> None:
    """四个参数各自线性 / the count is linear in each argument — guards a hard-coded return."""
    # 如果函数直接 `return 2_752_512`，默认参数那条测试会通过而这条会全挂。
    # A function that just `return 2_752_512` passes the test above and fails every case here.
    assert K.official_lora_param_count(**kwargs) == OFFICIAL_LORA_TRAINABLE * factor


def test_lora_param_count_unit_case() -> None:
    """最小情形 / the unit case: 一个 1x1 Linear 上 r=1 的 LoRA 就是 A、B 两个标量."""
    assert K.official_lora_param_count(nlayers=1, token_dim=1, r=1, n_targets=1) == 2


def test_lora_share_of_total_is_the_published_0_63_percent() -> None:
    """官方说 LoRA 可训练参数是全模型的 0.63% / the published 0.63% share."""
    share = OFFICIAL_LORA_TRAINABLE / TOTAL_PARAMS * 100.0
    assert share == pytest.approx(0.63, abs=0.005)


# ==============================================================================================
# 2. ARCH 自洽性 / ARCH internal consistency
# ==============================================================================================


def test_total_param_bytes_match_the_published_footprints() -> None:
    """435,600,856 参数的 FP32/BF16 体积 / the published 1.743 GB (FP32) and 0.871 GB (BF16)."""
    # 契约 §1 写的 1.743 是四舍五入后的展示值（精确值 1.7424 GB），所以用容差而不是相等。
    # §1's 1.743 is a rounded display figure (the exact value is 1.7424 GB), hence a tolerance.
    fp32_gb = TOTAL_PARAMS * 4 / 1e9
    bf16_gb = TOTAL_PARAMS * 2 / 1e9
    assert fp32_gb == pytest.approx(1.743, abs=2e-3)
    assert bf16_gb == pytest.approx(0.871, abs=2e-3)
    # BF16 正好是 FP32 的一半 —— 这就是「换精度」这件事唯一的内容。
    # BF16 is exactly half of FP32; that is all "switching precision" means here.
    assert fp32_gb == pytest.approx(2 * bf16_gb)
    # ★ 也要从 K 取一次 ★ 上面三条只用本文件的字面量：把 K.ARCH 整组换成原生那套数
    # （435,622,465），它们照样全绿 —— 那样这个测试就对 constants.py 一个字都没断言。
    # 而体积判据**看不见**那 21,609 的差：两个总数算出来都落在 ±2e-3 容差内
    # （1.742403 与 1.742490）。所以守住「K 用的是哪一套」的只能是下面这条相等断言。
    # ★ Read from K too ★ the three asserts above use only this file's literals, so swapping
    # K.ARCH for the native counts would leave them green and this test would assert nothing
    # about constants.py. The footprint check cannot see the 21,609 gap — both totals land
    # inside the tolerance — so the equality below is what actually pins which set K holds.
    assert K.ARCH["total_params"] == TOTAL_PARAMS
    assert K.ARCH["total_params"] * 4 / 1e9 == pytest.approx(fp32_gb)


def test_transformer_block_matches_the_diffusers_config() -> None:
    """transformer 的每一个结构数字 / every structural number of the transformer."""
    t = K.ARCH["transformer"]
    assert t["class"] == "RFD4ProteinaTransformer"
    assert t["nlayers"] == 14
    assert t["nheads"] == 12
    assert t["token_dim"] == 768
    assert t["pair_repr_dim"] == 384
    assert t["dim_cond"] == 256
    assert t["latent_dim"] == 32
    assert t["num_sequence_classes"] == 147
    assert t["update_pair_repr_every_n"] == 2
    # token_dim 必须能被 nheads 整除，否则 multi-head 切不开 / heads must divide the token dim.
    assert t["token_dim"] % t["nheads"] == 0


def test_vae_block_matches_the_diffusers_config() -> None:
    """VAE 的每一个结构数字 / every structural number of the autoencoder."""
    v = K.ARCH["vae"]
    assert v["class"] == "RFD4ProteinaAutoencoder"
    assert v["nlayers"] == 12
    assert v["nheads"] == 12
    assert v["token_dim"] == 768
    assert v["latent_dim"] == 32
    assert v["n_residue_types"] == 147
    assert v["pair_repr_dim"] == 256
    assert v["dim_cond"] == 128
    assert v["token_dim"] % v["nheads"] == 0


def test_vae_and_transformer_do_not_share_pair_or_cond_dims() -> None:
    """★ 最容易被「统一常量」好心改坏的一条 ★ VAE 的 pair/cond 维度和 transformer 不同."""
    # 384/256 vs 256/128 —— 有人把它们合并成一个常量，模型就会在加载时静默错位。
    # ★ The one a well-meaning "let's share this constant" refactor breaks ★ merging them
    # silently misaligns the two towers.
    t, v = K.ARCH["transformer"], K.ARCH["vae"]
    assert t["pair_repr_dim"] != v["pair_repr_dim"]
    assert t["dim_cond"] != v["dim_cond"]
    # latent_dim 则是**共享**的：VAE 产出什么维度的 latent，transformer 就得吃什么维度。
    # latent_dim IS shared: the transformer must consume exactly what the VAE emits.
    assert t["latent_dim"] == v["latent_dim"] == 32
    # 序列类别数同理共享 / the sequence-class count is shared for the same reason.
    assert t["num_sequence_classes"] == v["n_residue_types"] == 147


def test_two_schedulers_are_distinct_configs_of_the_same_class() -> None:
    """两个调度器各管一个模态，配置必须不同 / one scheduler per modality, configs must differ."""
    s = K.ARCH["schedulers"]
    assert set(s) == {"bb_ca_scheduler", "local_latents_scheduler"}
    assert s["bb_ca_scheduler"] == {
        "noise_mode": "1/t",
        "schedule_mode": "log",
        "tsr_k": 16.0,
        "tsr_sigma": 3.0,
    }
    assert s["local_latents_scheduler"] == {
        "noise_mode": "tan",
        "schedule_mode": "power",
        "tsr_k": 4.0,
        "tsr_sigma": 12.0,
    }
    assert s["bb_ca_scheduler"] != s["local_latents_scheduler"]


def test_scheduler_configs_carry_no_num_train_timesteps() -> None:
    """⚠️ 它不是 FlowMatchEulerDiscreteScheduler，**没有** num_train_timesteps."""
    # 这条是「反向断言」：契约 §1 特地点名了这个不存在的键，因为误把它当 Flow-Match-Euler 用
    # 是最容易犯的移植错误。
    # A negative assertion: §1 names this absent key explicitly, because treating the scheduler
    # as FlowMatchEulerDiscreteScheduler is the easiest porting mistake to make.
    for cfg in K.ARCH["schedulers"].values():
        assert "num_train_timesteps" not in cfg


def test_shared_scheduler_knobs() -> None:
    """两个调度器共享的 ODE/SDE 与尾步参数 / the ODE-SDE and tail-step knobs both share."""
    assert K.SCHEDULER_SHARED == {
        "t_lim_ode": 0.95,
        "t_lim_ode_below": 0.02,
        "tail_steps": 10,
        "tail_step_multiplier": 2,
    }
    # ODE 区间必须是 [below, lim] 这个方向，否则采样器的分支判断整个反过来。
    # The ODE window must run low -> high, or the sampler's branch logic inverts.
    assert K.SCHEDULER_SHARED["t_lim_ode_below"] < K.SCHEDULER_SHARED["t_lim_ode"]
    assert 0.0 < K.SCHEDULER_SHARED["t_lim_ode_below"] < 1.0
    assert 0.0 < K.SCHEDULER_SHARED["t_lim_ode"] < 1.0


def test_sampling_steps_and_recycle_depth_sum() -> None:
    """60 步采样，recycle 深度总和 180 / 60 steps, recycle depths summing to 180."""
    assert K.ARCH["num_inference_steps"] == 60
    assert K.ARCH["recycle_depth_sum"] == 180
    # 平均每步 3 次 recycle —— sampler.default_recycle_depths() 要对上这两个数。
    # Three recycles per step on average; sampler.default_recycle_depths() must match both.
    assert K.ARCH["recycle_depth_sum"] % K.ARCH["num_inference_steps"] == 0
    assert K.ARCH["recycle_depth_sum"] // K.ARCH["num_inference_steps"] == 3


# ==============================================================================================
# 3. LoRA 目标名 —— 上游最危险的坑 / the worst upstream footgun
# ==============================================================================================


def test_the_two_lora_target_sets_are_disjoint() -> None:
    """★ 原生与 Diffusers 的目标名**没有任何交集** ★ 用错一套会静默命中 0 个模块."""
    assert K.NATIVE_LORA_TARGETS == ("to_qkv", "to_out_node")
    assert K.DIFFUSERS_LORA_TARGETS == ("to_q", "to_k", "to_v", "to_out")
    assert set(K.NATIVE_LORA_TARGETS).isdisjoint(K.DIFFUSERS_LORA_TARGETS)
    # 融合的 to_qkv 在 Diffusers 转换时被拆成了 3 份，所以目标数 2 → 4。
    # The fused to_qkv was split into three on conversion, so the target count goes 2 -> 4.
    assert len(K.NATIVE_LORA_TARGETS) == 2
    assert len(K.DIFFUSERS_LORA_TARGETS) == 4


def test_lora_target_tuples_are_immutable() -> None:
    """常量必须是 tuple，不能是 list / constants are tuples so a caller cannot mutate them."""
    assert isinstance(K.NATIVE_LORA_TARGETS, tuple)
    assert isinstance(K.DIFFUSERS_LORA_TARGETS, tuple)


def test_official_lora_recipe() -> None:
    """官方发布的 adapter 配置逐字段 / the released adapter config, field by field."""
    lora = K.OFFICIAL_LORA
    assert lora["r"] == 32
    assert lora["lora_alpha"] == 64.0
    assert lora["lora_dropout"] == 0.0
    assert lora["bias"] == "none"
    assert lora["init_lora_weights"] == "gaussian"
    # 目标必须**就是** Diffusers 那一套，不是一份抄本 / the very same tuple, not a copy.
    assert lora["target_modules"] == K.DIFFUSERS_LORA_TARGETS
    # alpha = 2r 是官方配方的缩放约定，native_cli / diffusers_cli 都照抄这条。
    # alpha = 2r is the official scaling convention; both CLI builders mirror it.
    assert lora["lora_alpha"] == float(2 * lora["r"])
    assert isinstance(lora["lora_alpha"], float)


# ==============================================================================================
# 4. 仓库与版本钉子 / repos and pins
# ==============================================================================================


@pytest.mark.parametrize("sha", ["HF_MODEL_REVISION", "PREP_COMMIT"])
def test_pinned_commits_are_full_40_hex_shas(sha: str) -> None:
    """钉子必须是完整 40 位 sha / a pin must be a full 40-hex sha, never a short one."""
    # 短 sha 在 HF/GitHub 上可能歧义，而「可复现」的前提就是这个字符串唯一。
    # A short sha can be ambiguous on HF/GitHub, and reproducibility rests on uniqueness.
    value = getattr(K, sha)
    assert re.fullmatch(r"[0-9a-f]{40}", value), f"{sha} is not a 40-hex sha: {value!r}"


def test_repo_pins() -> None:
    """四个仓库标识 / the four repo identifiers."""
    assert K.HF_MODEL_REPO == "nvidia/RFD4-Proteina"
    assert K.HF_DIFFUSERS_REPO == "nvidia/RFD4-Proteina-Diffusers"
    assert K.GIT_REPO == "https://github.com/RosettaCommons/RFD4-Proteina.git"
    assert K.DIFFUSERS_REPO_URL == "https://github.com/huggingface/diffusers"
    # Diffusers 移植版是**另一个**仓库，不是同一个的子目录 / a different repo, not a subdir.
    assert K.HF_MODEL_REPO != K.HF_DIFFUSERS_REPO


def test_official_script_location_is_posix_and_relative() -> None:
    """脚本路径是 posix 相对路径 / a relative posix path, so PurePosixPath can join it."""
    assert K.OFFICIAL_EXAMPLE_DIR == "examples/rfd4_proteina"
    assert "\\" not in K.OFFICIAL_EXAMPLE_DIR
    assert not K.OFFICIAL_EXAMPLE_DIR.startswith("/")
    assert K.OFFICIAL_SCRIPT == "train_rfd4_proteina_lora.py"
    assert K.OFFICIAL_SCRIPT.endswith(".py")
    assert "/" not in K.OFFICIAL_SCRIPT  # 是文件名不是路径 / a filename, not a path


def test_finetune_experiment_name() -> None:
    """官方微调教程的 Hydra experiment 名 / the tutorial's experiment name."""
    assert K.FINETUNE_EXPERIMENT == "tutorial/finetune_test_dataset"


def test_python_version_window_and_disk_budget() -> None:
    """[PY_MIN, PY_MAX_EXCL) 必须是个非空区间 / a non-empty half-open interval."""
    assert K.PY_MIN == (3, 12)
    assert K.PY_MAX_EXCL == (3, 15)
    assert K.PY_MIN < K.PY_MAX_EXCL
    assert K.WEIGHTS_GB == 1.7
    assert K.VENV_GB == 7.0
    # 权重比环境小：装 torch+CUDA wheels 才是大头，doctor 的磁盘文案依赖这个关系。
    # Weights are smaller than the venv — the torch/CUDA wheels dominate, and doctor says so.
    assert K.WEIGHTS_GB < K.VENV_GB


# ==============================================================================================
# 5. 预设 —— 全是 Hydra override 的字符串 / the presets are Hydra KEY=VAL strings
# ==============================================================================================


@pytest.mark.parametrize("name", ["PRESET_INFER", "PRESET_FINETUNE", "PRESET_SMOKE"])
def test_presets_are_str_to_str(name: str) -> None:
    """★ 预设的值必须全是 str ★ 它们要直接拼进命令行，一个 int 会让 join 炸掉."""
    # Hydra override 的形式是 KEY=VAL 的纯文本，所以 "null" / "true" / "1" 都得是字符串。
    # Hydra overrides are plain KEY=VAL text, so "null" / "true" / "1" are all strings.
    preset = getattr(K, name)
    assert isinstance(preset, dict)
    assert preset, f"{name} is empty"
    for key, value in preset.items():
        assert isinstance(key, str), f"{name}[{key!r}] key is not a str"
        assert isinstance(value, str), f"{name}[{key!r}] = {value!r} is not a str"


def test_infer_preset_disables_compile_and_pins_batch_one() -> None:
    """16 GB 推理预设的两个关键项 / the two load-bearing entries of the inference preset."""
    assert K.PRESET_INFER["batch_size"] == "1"
    # compile_lengths=null 关掉 torch.compile 预热 —— 编译本身要额外显存。
    # compile_lengths=null disables the compile warm-up, which itself costs VRAM.
    assert K.PRESET_INFER["compile_lengths"] == "null"
    assert K.PRESET_INFER["precision"] == "bf16-mixed"
    assert K.PRESET_INFER["recycle_strategy"] == "thinking_low"


def test_finetune_preset_pins_torch_attention() -> None:
    """★ LoRA 的硬性前提 ★ nn.attention_type 必须是 torch，融合 attention 会绕过 adapter."""
    # 不是性能偏好，是正确性前提：融合 kernel 不走 adapter 的 forward，LoRA 等于没接。
    # Not a performance preference but a correctness precondition: the fused kernel bypasses
    # the adapter forward entirely, so LoRA contributes nothing.
    assert K.PRESET_FINETUNE["nn.attention_type"] == "torch"
    assert K.PRESET_FINETUNE["nn.use_torch_compile"] == "false"
    assert K.PRESET_FINETUNE["+single"] == "true"
    assert K.PRESET_FINETUNE["log.log_wandb"] == "false"


def test_finetune_preset_keeps_alpha_at_two_r() -> None:
    """预设里的 lora_alpha 也必须是 2r / the preset obeys the same alpha = 2r convention."""
    r = int(K.PRESET_FINETUNE["lora.r"])
    assert float(K.PRESET_FINETUNE["lora.lora_alpha"]) == float(2 * r)
    # 预设用 r=8（16 GB 起步档），官方发布的 adapter 用 r=32 —— 两者本来就不同，别对齐。
    # The preset starts at r=8 for 16 GB; the released adapter used r=32. They differ by design.
    assert r == 8
    assert r != K.OFFICIAL_LORA["r"]


def test_smoke_preset_is_actually_short() -> None:
    """冒烟预设必须把训练压到几步 / the smoke preset must really cut the run to a few steps."""
    assert int(K.PRESET_SMOKE["opt.steps_per_epoch"]) <= 5
    assert int(K.PRESET_SMOKE["opt.max_epochs"]) == 1


def test_official_train_defaults_are_command_line_flags() -> None:
    """官方训练脚本的默认值：键是 --flag，值是 str / keys are --flags, values are strings."""
    defaults = K.OFFICIAL_TRAIN_DEFAULTS
    for key, value in defaults.items():
        assert key.startswith("--"), f"{key!r} is not a flag"
        assert isinstance(value, str), f"{key} = {value!r} is not a str"
    # 脚本默认的 rank 就是官方 adapter 的 r，alpha 同样是 2r。
    # The script's default rank is the released adapter's r, and alpha is 2r again.
    assert int(defaults["--rank"]) == K.OFFICIAL_LORA["r"]
    assert float(defaults["--lora_alpha"]) == float(2 * int(defaults["--rank"]))
    assert float(defaults["--lora_dropout"]) == K.OFFICIAL_LORA["lora_dropout"]


# ==============================================================================================
# 6. 其余事实 / the remaining facts
# ==============================================================================================


def test_collate_token_dim_is_the_memory_knob_and_not_crop_size() -> None:
    """★ 训练显存的头号旋钮 ★ 是 collate 的 token 维度 I，**不是** crop_size."""
    # crop_size 是从 I 派生的，单独改它会被 collate 补齐回去 —— native_cli 依赖这个常量。
    # crop_size derives from I and gets padded back up; native_cli relies on this constant.
    assert K.COLLATE_TOKEN_DIM.endswith(".I")
    assert "fixed_dimensions" in K.COLLATE_TOKEN_DIM
    assert "collate_fn" in K.COLLATE_TOKEN_DIM
    assert "crop_size" not in K.COLLATE_TOKEN_DIM
    # 是个 Hydra 的点分路径，不含 '=' / a dotted Hydra path, not an override itself.
    assert "=" not in K.COLLATE_TOKEN_DIM


def test_inference_vram_table() -> None:
    """官方公布的**推理**显存（BF16, 60 步）/ the published INFERENCE VRAM figures."""
    assert K.INFERENCE_VRAM_GB == {250: 1.4, 1024: 8.6}
    # 1024 token 的设计要能装进 16 GB —— 这是官方的卖点数字。
    # The 1024-token claim is the official selling point: it must fit in 16 GB.
    assert K.INFERENCE_VRAM_GB[1024] < 16.0
    # 显存随 token 数超线性增长（pair track 是 O(N²)）/ superlinear growth, because pair is O(N²).
    ratio_tokens = 1024 / 250
    ratio_vram = K.INFERENCE_VRAM_GB[1024] / K.INFERENCE_VRAM_GB[250]
    assert ratio_vram > ratio_tokens


def test_dense_mask_backends_exclude_flash_attention() -> None:
    """pair bias 是加性 mask，FlashAttention 系后端会报错 / flash backends raise on dense masks."""
    assert K.DENSE_MASK_BACKENDS == (
        "native",
        "_native_cudnn",
        "_native_efficient",
        "_native_math",
        "flex",
    )
    assert not any("flash" in b.lower() for b in K.DENSE_MASK_BACKENDS)
    assert len(set(K.DENSE_MASK_BACKENDS)) == len(K.DENSE_MASK_BACKENDS)


def test_pipe_required_keys_are_unique() -> None:
    """pipeline 的直传 kwargs / the pipeline's direct kwargs — order and uniqueness matter."""
    assert K.PIPE_REQUIRED_KEYS == (
        "padding_mask",
        "is_in_context_conditioning",
        "supports_local_latent",
        "token_type",
        "atom37_mask",
        "coords_nm",
    )
    assert len(set(K.PIPE_REQUIRED_KEYS)) == len(K.PIPE_REQUIRED_KEYS)
    # 坐标键的单位写在名字里：nm，不是 Å —— io_struct 写 PDB 时要乘 10。
    # The unit is in the key name: nanometres, not angstroms; io_struct multiplies by 10.
    assert "coords_nm" in K.PIPE_REQUIRED_KEYS


def test_nine_bundled_examples() -> None:
    """仓库自带 9 个示例任务，名字不重复 / the 9 bundled example tasks, all distinct."""
    assert len(K.EXAMPLES) == 9
    assert len(set(K.EXAMPLES)) == 9
    assert "unconditional" in K.EXAMPLES
    assert "motif_scaffolding" in K.EXAMPLES


# ==============================================================================================
# 7. 模块卫生 / module hygiene
# ==============================================================================================


@pytest.mark.parametrize("name", REQUIRED_NAMES)
def test_contract_required_name_is_exported(name: str) -> None:
    """契约 §3.1 点名的每一个符号都必须存在且被导出 / every §3.1 name exists and is exported."""
    assert hasattr(K, name), f"constants.{name} is missing"
    assert name in K.__all__, f"constants.{name} is not in __all__"


def test_all_entries_resolve() -> None:
    """__all__ 里不能有悬空的名字 / no dangling names in __all__."""
    for name in K.__all__:
        assert hasattr(K, name), f"__all__ advertises a missing name: {name}"
