# -*- coding: utf-8 -*-
"""
rfd4lab.model.config —— RFD4-Proteina 架构配置 / architecture configuration
============================================================================

这是什么 / What this is
------------------------
用 frozen dataclass 把 RFD4-Proteina 的已核实架构数字固定在一处，供
``scheduler`` / ``attention`` / ``transformer`` / ``autoencoder`` / ``sampler`` /
``train`` 共用。纯标准库 —— **本模块刻意不 import torch**，所以环境自检、
文档生成、可视化脚本在没装 torch 的机器上也能读到这些形状。
Frozen dataclasses pinning the verified architecture numbers in one place, shared by
every model module. Pure stdlib: this module deliberately does NOT import torch, so
doctor / docs / viz tooling can read the shapes without a torch install.

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
契约 §1 的形状表 / the shape table of contract §1
（读自 ``nvidia/RFD4-Proteina-Diffusers`` 的 config 与 safetensors 头部）:

    transformer  RFD4ProteinaTransformer   178,448,304
        nlayers=14, nheads=12, token_dim=768, pair_repr_dim=384,
        dim_cond=256, latent_dim=32, num_sequence_classes=147,
        update_pair_repr_every_n=2
    vae          RFD4ProteinaAutoencoder   257,152,552
        nlayers=12 (编码器+解码器 / enc+dec), nheads=12, token_dim=768,
        latent_dim=32, n_residue_types=147, pair_repr_dim=256, dim_cond=128
    两个 RFD4ProteinaScheduler / two RFD4ProteinaScheduler instances:
        bb_ca_scheduler          noise_mode="1/t", schedule_mode="log",
                                 tsr_k=16.0, tsr_sigma=3.0
        local_latents_scheduler  noise_mode="tan", schedule_mode="power",
                                 tsr_k=4.0,  tsr_sigma=12.0
        共有 / shared: t_lim_ode=0.95, t_lim_ode_below=0.02,
                       tail_steps=10, tail_step_multiplier=2
    采样 / sampling: 60 步 / 60 steps, recycle 深度总和 / total recycle depth = 180

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块（以及整个 ``rfd4lab.model``）复现的是**公开文档里的架构与训练目标**。
它**不加载**官方的 435M 权重，参数量也**不**与上游逐位一致 ——
只有契约 §1.1 的两条恒等式是精确复现的：

    178,448,304 + 257,152,552 == 435,600,856
    14 × 4 × 2 × 768 × 32 == 2,752,512   （官方 LoRA 可训练参数 / official LoRA）

This module reproduces the DOCUMENTED architecture and training objective. It does
NOT load the official 435M weights and its parameter count is NOT bit-identical to
upstream — only the two identities in contract §1.1 are exact. ``official()`` is
therefore the 435M-**shaped** config: shapes only, no weights.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "OFFICIAL_BB_CA_SCHEDULER",
    "OFFICIAL_LOCAL_LATENTS_SCHEDULER",
    "AutoencoderConfig",
    "RFD4Config",
    "SchedulerConfig",
    "TransformerConfig",
    "laptop",
    "official",
    "tiny",
]


# =============================================================================
# 调度器 / schedulers
# =============================================================================


@dataclass(frozen=True)
class SchedulerConfig:
    """单条模态的流匹配调度旋钮 / flow-matching schedule knobs for ONE modality."""

    # "1/t"（bb_ca）或 "tan"（local_latents）：噪声随 t 衰减的形状。
    # 两条模态形状不同，是因为 nm 尺度的 CA 坐标和冻结 VAE 的潜变量量纲完全不同。
    # Noise-decay shape, "1/t" (bb_ca) or "tan" (local_latents). The two modalities
    # differ because nm-scale CA coordinates and frozen-VAE latents live on
    # completely different scales.
    noise_mode: str

    # "log"（bb_ca）或 "power"（local_latents）：基础时间网格的疏密。
    # "log" (bb_ca) or "power" (local_latents): the spacing of the base time grid.
    schedule_mode: str

    # 上游 scheduler 的两个标量旋钮。"tsr" 的全称上游没有公布，所以这里不猜；
    # 它们的数值含义由 model/scheduler.py 给出，契约 §4.2 已声明那一层是重构。
    # The two scalar knobs of the upstream scheduler. Upstream does not publish what
    # "tsr" expands to, so we do not guess: model/scheduler.py gives them meaning and
    # contract §4.2 already declares that mapping a reconstruction.
    tsr_k: float
    tsr_sigma: float

    # ★ 下面四个值两条调度器完全共享 ★ 核实自契约 §1。
    # t >= t_lim_ode 或 t <= t_lim_ode_below 的步走确定性 Euler（ODE），其余注噪（SDE）。
    # 两端都确定性，是因为 t→0 全是噪声、t→1 结构已定，再抖只会破坏结果。
    # ★ These four are shared by BOTH schedulers ★ verified in contract §1. Steps with
    # t >= t_lim_ode or t <= t_lim_ode_below run deterministic Euler (ODE); the rest
    # inject noise (SDE). Both ends are deterministic because t -> 0 is pure noise and
    # t -> 1 has already settled the fold — jitter there can only damage the result.
    t_lim_ode: float = 0.95
    t_lim_ode_below: float = 0.02

    # 末端加密：最后 tail_steps 个区间各再细分 tail_step_multiplier 份。
    # 折叠是在 t→1 那一段定下来的，步数花在那里最划算。
    # Tail refinement: each of the last `tail_steps` intervals is subdivided
    # `tail_step_multiplier` ways — the fold is decided as t -> 1, so steps buy the
    # most resolution there.
    tail_steps: int = 10
    tail_step_multiplier: int = 2

    # ⚠️ 重构 / RECONSTRUCTION —— 这个字段**不是**上游的，是本复现加的。
    #
    # 为什么必须加：上游公布了 tsr_sigma 的**取值**（3.0 / 12.0），但没公布它的
    # **量纲**。把它当成「每步注噪的绝对幅度（nm）」会直接炸掉采样 —— 实测证据：
    #
    #     t=0.317 处  sigma·(1-t)/t · sqrt(dt) = 2.65 nm
    #     而整条 96 残基主链的回旋半径只有 1.25 nm。
    #
    # 用那个口径跑真实 GPU 采样，得到的 CA-CA 键长是 4.99 nm（理想 0.38），
    # 结构被噪声彻底撕开；把注噪关掉（纯 ODE）同一个权重立刻给出 0.350 nm。
    # 也就是说：模型学对了，是注噪口径错了。
    #
    # 所以这里把 tsr_sigma 降级为**形状参数**，幅度另由 churn 控制：
    #     std = churn · clamp(noise_scale(t) / tsr_sigma, 0, 1) · sqrt(dt)
    # 除以 tsr_sigma 之后，两条重构曲线在 t=0.5 处都归一到 1；clamp 把 t→0 的极点
    # 压平；sqrt(dt) 是 Euler-Maruyama 的扩散项；churn 是唯一的幅度旋钮。
    # churn=0 就是纯 ODE。默认值由实测扫描选出，见 docs/reproduction_notes.md。
    #
    # NOT an upstream field. Upstream publishes tsr_sigma's VALUES but not its UNITS,
    # and reading it as an absolute per-step noise amplitude destroys sampling: at
    # t=0.317 it injects 2.65 nm per step into a chain whose whole radius of gyration
    # is 1.25 nm. Measured on the real GPU, that gives a 4.99 nm CA-CA bond (ideal
    # 0.38); the same weights with noise off give 0.350 nm. The model was right and the
    # noise scale was wrong. tsr_sigma is therefore demoted to a SHAPE parameter and
    # the amplitude moved here. churn=0 is the pure probability-flow ODE.
    churn: float = 0.30


#: bb_ca 模态 —— 主链 CA 坐标（atom37 的第 1 号位，单位 nm）。核实自契约 §1。
#: The bb_ca modality: backbone CA coordinates (atom37 index 1, nanometres). Per §1.
OFFICIAL_BB_CA_SCHEDULER = SchedulerConfig(
    noise_mode="1/t",
    schedule_mode="log",
    tsr_k=16.0,
    tsr_sigma=3.0,
)

#: local_latents 模态 —— 冻结 VAE 编出来的潜变量。核实自契约 §1。
#: ⚠️ k 与 sigma 相对 bb_ca 正好反向：k 小 4 倍、sigma 大 4 倍。别把两套数字记混，
#:    上游是两个**同类**的 RFD4ProteinaScheduler 实例，只有这四个数不一样。
#: ⚠️ k and sigma go the opposite way from bb_ca: 4x smaller k, 4x larger sigma. Do not
#:    mix the two sets up — upstream instantiates the SAME scheduler class twice and
#:    only these four numbers differ.
OFFICIAL_LOCAL_LATENTS_SCHEDULER = SchedulerConfig(
    noise_mode="tan",
    schedule_mode="power",
    tsr_k=4.0,
    tsr_sigma=12.0,
)


# =============================================================================
# 网络 / networks
# =============================================================================


@dataclass(frozen=True)
class TransformerConfig:
    """速度场网络的形状 / shape of the velocity-field network; defaults are the official 178M ones."""

    # 下面这组默认值就是契约 §1 核实过的官方数字 —— official() 只是「全取默认」，
    # 所以这些数字在整个包里只出现这一次。
    # These defaults ARE the official numbers verified in contract §1: official() is
    # simply "take every default", so the numbers live in exactly one place.
    nlayers: int = 14
    nheads: int = 12
    token_dim: int = 768
    pair_repr_dim: int = 384

    # AdaLN 条件化的宽度（时间步 + 条件嵌入）。注意 VAE 用的是 128，不是这个 256。
    # Width of the AdaLN conditioning (timestep + condition embedding). Note the VAE
    # uses 128, not this 256.
    dim_cond: int = 256

    # ★ 必须与 AutoencoderConfig.latent_dim 相等 ★ 这是同一个潜空间：
    # VAE 编码出 local_latents，transformer 在同一空间里预测它的速度场。
    # 契约 §1 对 transformer 和 vae 都写了 latent_dim=32，正是这个原因。
    # ★ Must equal AutoencoderConfig.latent_dim ★ it is one and the same latent space:
    # the VAE encodes local_latents and the transformer predicts a velocity field in
    # that space. Contract §1 lists latent_dim=32 for BOTH, for exactly this reason.
    latent_dim: int = 32

    # 147，不是 20。上游 transformer 叫 num_sequence_classes、VAE 叫 n_residue_types，
    # 是同一个残基字母表的大小。147 的具体构成上游没有公布，所以不解释、更不要
    # 「顺手改成 20」—— 那会让权重形状和上游对不上。
    # 147, not 20. Upstream calls it num_sequence_classes on the transformer and
    # n_residue_types on the VAE: one and the same residue-alphabet size. What the 147
    # entries are is not published, so we neither explain nor "tidy it to 20" — that
    # would put every shape out of step with upstream.
    num_sequence_classes: int = 147

    # pair 轨道每 n 层更新一次。pair 表示是 O(N²)，所以这个节奏直接决定了
    # 长序列的显存和时间 —— 它是「为什么 1024 token 推理要 8.6 GB」的那一半原因。
    # The pair track refreshes every n layers. The pair representation is O(N^2), so
    # this cadence drives memory and time at long lengths — it is half the reason
    # 1024-token inference costs 8.6 GB.
    update_pair_repr_every_n: int = 2

    # ⚠️ 重构 / RECONSTRUCTION: ffn_mult 不在契约 §1 的核实清单里 —— 上游没有公布
    # transition 的扩张倍数。4 是 transformer 的通行约定，也是契约 §4.1 钉的默认值。
    # 它只影响**本复现**的参数量，动它不会影响 §1.1 的任何一条恒等式。
    # ⚠️ ffn_mult is NOT among the verified §1 numbers: upstream does not publish the
    # transition expansion factor. 4 is the common convention and the default contract
    # §4.1 pins. It moves THIS reproduction's parameter count only, and cannot affect
    # either §1.1 identity.
    ffn_mult: int = 4

    @property
    def head_dim(self) -> int:
        """每个注意力头的宽度 / per-head width: token_dim // nheads (官方 768//12 == 64)."""
        # 调用方负责保证整除：官方 768//12==64、tiny() 128//4==32，两者都整除。
        # 这里不抛异常，是为了让 config 保持纯数据 —— 形状校验属于建网络的模块。
        # Divisibility is the caller's job: 768//12==64 officially and 128//4==32 for
        # tiny(), both exact. We do not raise here so that config stays pure data —
        # shape validation belongs to the modules that actually build the network.
        return self.token_dim // self.nheads


@dataclass(frozen=True)
class AutoencoderConfig:
    """结构自编码器的形状 / shape of the structure autoencoder; defaults are the official 257M ones."""

    # ★ nlayers 是编码器+解码器的**总和** ★ 核实自契约 §1（"nlayers=12 (enc+dec)"），
    # 所以每一侧是 nlayers // 2 层 —— 别把 12 当成单侧深度。
    # ★ nlayers counts encoder AND decoder together ★ verified in contract §1
    # ("nlayers=12 (enc+dec)"), so each side gets nlayers // 2 blocks. Do not read 12
    # as a per-side depth.
    nlayers: int = 12
    nheads: int = 12
    token_dim: int = 768

    # ⚠️ VAE 的 pair_repr_dim=256、dim_cond=128，和 transformer 的 384 / 256 **不同**。
    # 上游 rfd4_diffusers_demo.py 的 inspect 里专门为此打了一条警告：
    #   "VAE 的 dim_cond=128、pair_repr_dim=256，和 transformer 不同，别共用常量。"
    # 所以这两个字段单独存在，绝不从 TransformerConfig 取。
    # ⚠️ The VAE uses pair_repr_dim=256 and dim_cond=128 — NOT the transformer's 384 /
    # 256. Upstream's own `inspect` output warns about exactly this, which is why these
    # two fields exist separately and are never sourced from TransformerConfig.
    pair_repr_dim: int = 256
    dim_cond: int = 128

    # 与 TransformerConfig.latent_dim 是同一个潜空间，必须相等。见那边的说明。
    # The same latent space as TransformerConfig.latent_dim; they must agree. See there.
    latent_dim: int = 32

    # 与 TransformerConfig.num_sequence_classes 是同一个字母表，只是上游在 VAE 侧
    # 用了另一个名字。两处都是 147。
    # The same alphabet as TransformerConfig.num_sequence_classes, just named
    # differently on the VAE side upstream. Both are 147.
    n_residue_types: int = 147


@dataclass(frozen=True)
class RFD4Config:
    """一次复现跑所需的全部形状与调度 / every shape and schedule one reproduction run needs."""

    transformer: TransformerConfig
    autoencoder: AutoencoderConfig

    # 两条模态各有自己的调度器，在**同一条时间网格**上各自前进。
    # Each modality carries its own scheduler and advances on a SHARED time grid.
    bb_ca_scheduler: SchedulerConfig
    local_latents_scheduler: SchedulerConfig

    # 核实自契约 §1：采样 60 步；每步的 recycle 深度写在 model_index.json 的
    # recycle_depths 里（60 项，和为 180）。本包用 sampler.default_recycle_depths()
    # 重建一组和恰好为 180 的深度 —— 逐项的值是重构，总和与项数是上游事实。
    # Verified in contract §1: 60 sampling steps, with per-step recycle depths listed in
    # model_index.json (60 entries summing to 180). This package rebuilds a list summing
    # to exactly 180 in sampler.default_recycle_depths(): the per-entry values are a
    # reconstruction, the count and the total are upstream facts.
    num_inference_steps: int = 60
    recycle_depth_sum: int = 180


# =============================================================================
# 预设 / presets
# =============================================================================


def official() -> RFD4Config:
    """官方 435M **形状**的配置（只有形状，没有权重）/ the 435M-SHAPED config: shapes, no weights."""
    # 这里一个数字都没写：两个 dataclass 的默认值就是契约 §1 的官方数字，
    # 所以 official() 等于「全取默认」。想改官方数字只能去改上面的默认值，
    # 不会出现两处不同步的情况。
    # Not one number appears here: the dataclass defaults ARE the official §1 numbers, so
    # official() is just "take every default". There is no second copy to drift.
    return RFD4Config(
        transformer=TransformerConfig(),
        autoencoder=AutoencoderConfig(),
        bb_ca_scheduler=OFFICIAL_BB_CA_SCHEDULER,
        local_latents_scheduler=OFFICIAL_LOCAL_LATENTS_SCHEDULER,
    )


def tiny() -> RFD4Config:
    """★ CPU 预设，每个测试/演示/可视化都用它 / the CPU preset used by every test, demo and viz."""
    # ★ 为什么是这些维度 ★ 它们把真模型的**每一个结构特征**都保留了下来 ——
    # pair 轨道、pair-bias attention、AdaLN 条件化、两条模态 —— 只把宽度收到
    # ≈1-2M 参数（契约 §4.1 给的目标；真实值由各网络的 num_parameters() 测），
    # 于是在 CPU 上几分钟训完、几秒钟采样完。缩的是宽度，不是结构。
    # ★ Why these dims ★ they keep EVERY structural feature of the real thing — the pair
    # track, pair-bias attention, AdaLN conditioning, the two modalities — and only pull
    # the widths down to roughly 1-2M parameters (the target contract §4.1 gives; the
    # real figure comes from each network's num_parameters()). It then trains on a CPU in
    # minutes and samples in seconds. What shrinks is width, never structure.
    #
    # 刻意保持不变的量 / deliberately left at the official values:
    #   num_sequence_classes = 147   残基字母表是数据事实，不是容量旋钮
    #                                the residue alphabet is a data fact, not a capacity knob
    #   update_pair_repr_every_n = 2 pair 轨道的更新节奏要和上游一致，O(N²) 的代价才可比
    #                                keeps the O(N^2) pair-track cadence comparable to upstream
    #   两条调度器 / both schedulers  原封不动，采样轨迹才有对照意义
    #                                untouched, so the sampling trajectory stays comparable
    #   60 步 / 180 recycle          同上 / likewise
    #
    # head_dim 仍然健康：128 // 4 == 32（官方是 768 // 12 == 64）。
    # head_dim stays healthy: 128 // 4 == 32 (officially 768 // 12 == 64).
    return RFD4Config(
        transformer=TransformerConfig(
            nlayers=4,
            nheads=4,
            token_dim=128,
            pair_repr_dim=64,
            dim_cond=64,
            latent_dim=8,
            num_sequence_classes=147,
            update_pair_repr_every_n=2,
        ),
        autoencoder=AutoencoderConfig(
            nlayers=4,
            nheads=4,
            token_dim=128,
            pair_repr_dim=64,
            # ⚠️ 和 transformer 的 dim_cond=64 不同（官方那边也是 128 vs 256）——
            # tiny() 刻意保留了「VAE 条件宽度是 transformer 的一半」这个比例。
            # ⚠️ Differs from the transformer's dim_cond=64, mirroring the official 128 vs
            # 256: tiny() deliberately preserves the "VAE conditioning is half" ratio.
            dim_cond=32,
            # 与 transformer 的 latent_dim 相等 —— 同一个潜空间。
            # Equal to the transformer's latent_dim: one and the same latent space.
            latent_dim=8,
        ),
        bb_ca_scheduler=OFFICIAL_BB_CA_SCHEDULER,
        local_latents_scheduler=OFFICIAL_LOCAL_LATENTS_SCHEDULER,
    )


def laptop() -> RFD4Config:
    """★ 16 GB 笔记本 GPU 的真实训练预设 / the REAL-RUN preset for a 16 GB laptop GPU."""
    # ★ 为什么需要第三档 ★
    # tiny() 是给 CPU 测试用的，容量太小，采出来的设计只能算「形状对」。
    # official() 是 178M 的 transformer，从零在合成数据上训几分钟不会收敛，
    # 而且那是**上游权重的形状**，不是我们该从头训的东西。
    # laptop() 落在中间：结构与 official() 完全同构，宽度收到 RTX 5000 Ada
    # (sm_89, 16 GB) 上几分钟能真正训出二级结构的规模。
    # ★ Why a third tier ★ tiny() is a CPU test fixture — too small for designs worth
    # looking at. official() is the 178M upstream SHAPE, which will not converge from
    # scratch on synthetic data in minutes. laptop() sits between: structurally identical
    # to official(), with widths that actually learn secondary structure in a few minutes
    # on an RTX 5000 Ada (sm_89, 16 GB).
    #
    # 显存账（bf16，crop=96，batch=16）/ the memory argument:
    #   pair 轨道是 O(N²) 的大头 / the pair track dominates:
    #     96 × 96 × 192 × 2 B ≈ 3.5 MB 每个 pair 张量 / per pair tensor
    #     × 8 层 × 反向图 ≈ 几百 MB —— 16 GB 上非常宽裕
    #     x 8 layers x the backward graph lands in the hundreds of MB: comfortable.
    #   ⚠️ 上游**没有**公布训练显存数字；这里的估算只适用于本复现的 laptop() 规模。
    #   ⚠️ Upstream publishes NO training-VRAM figures. This estimate is about THIS
    #      reproduction at laptop() scale, and says nothing about the real 435M model.
    #
    # head_dim = 384 // 8 = 48（官方 64，tiny 32）——仍在健康区间。
    # head_dim = 48, between tiny()'s 32 and the official 64.
    return RFD4Config(
        transformer=TransformerConfig(
            nlayers=8,
            nheads=8,
            token_dim=384,
            pair_repr_dim=192,
            dim_cond=192,
            latent_dim=16,
            # 残基字母表和 pair 更新节奏与上游一致，理由同 tiny()。
            # Alphabet and pair-update cadence stay at the upstream values, as in tiny().
            num_sequence_classes=147,
            update_pair_repr_every_n=2,
        ),
        autoencoder=AutoencoderConfig(
            nlayers=6,
            nheads=8,
            token_dim=384,
            pair_repr_dim=128,
            # ⚠️ 依旧保持「VAE 的条件宽度是 transformer 的一半」这个上游比例
            # ⚠️ Still half the transformer's conditioning width, as upstream (128 vs 256).
            dim_cond=96,
            latent_dim=16,
        ),
        bb_ca_scheduler=OFFICIAL_BB_CA_SCHEDULER,
        local_latents_scheduler=OFFICIAL_LOCAL_LATENTS_SCHEDULER,
    )
