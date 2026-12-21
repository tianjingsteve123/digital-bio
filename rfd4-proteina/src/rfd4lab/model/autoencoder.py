"""
rfd4lab.model.autoencoder —— 结构自编码器 / the structure autoencoder
=====================================================================

这是什么 / What this is
------------------------
``RFD4ProteinaAutoencoder``：把 CA 骨架（纳米）编码成 ``local_latents``、再解码回坐标
的结构自编码器。微调时**全程冻结**，只用来把训练目标编码到潜空间里 —— transformer
在那个潜空间里学速度场。编码器与解码器各 ``nlayers // 2`` 个「自注意力 + transition」
块。只依赖 ``torch`` + ``rfd4lab.model.{attention,config,transformer}``。
``RFD4ProteinaAutoencoder``: encodes a CA backbone (nanometres) into ``local_latents`` and
decodes it back to coordinates. It is FROZEN throughout fine-tuning and serves only to
encode targets into the latent space in which the transformer learns its velocity field.
Encoder and decoder carry ``nlayers // 2`` blocks each of (self-attention + transition).

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
契约 §1 的 vae 一栏 —— ``RFD4ProteinaAutoencoder``，257,152,552 参数：

    nlayers=12 (enc+dec), nheads=12, token_dim=768, latent_dim=32,
    n_residue_types=147, pair_repr_dim=256, dim_cond=128

★ 注意 nlayers 是**编码器加解码器的总和** ★ 契约 §1 写的就是 "nlayers=12 (enc+dec)"，
所以每一侧是 6 块，不是 12 块。

⚠️ 最容易踩的坑：VAE 的维度和 transformer **不一样** ⚠️
    VAE   : pair_repr_dim=256, dim_cond=128
    trunk : pair_repr_dim=384, dim_cond=256
上游 ``rfd4_diffusers_demo.py`` 的 inspect 专门为此打了一条告警：
    "VAE 的 dim_cond=128、pair_repr_dim=256，和 transformer 不同，别共用常量。"
    "VAE dims differ from the transformer — do not share constants."
把两者当成同一个常量是 bug：它会让 VAE 的 pair 投影宽出 128、条件宽出 128，
257M 那一栏当场对不上，而且 forward 照跑不报错 —— 这种错只会在参数量对照时才暴露。
⚠️ Sharing those constants is a BUG, not a tidy-up: it widens the VAE's pair projection and
conditioning by 128 each, the 257M column stops matching, and nothing raises — the forward
pass runs fine and the mistake only ever surfaces in a parameter-count comparison.
``latent_dim`` is the one dimension that MUST agree with the transformer (契约 §4.1):
it is literally the same latent space on both sides.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块复现的是 RFD4-Proteina **公开文档里的架构与训练目标**。它**不加载**官方的 435M
权重，参数量也**不**与上游逐位一致 —— 只有契约 §1.1 的两条恒等式是精确复现的。上游
公布的是维度，不是层内公式：坐标怎么进 token、潜变量怎么归一化、dim_cond 条件在
编码器里来自哪里，都没有公布，下面逐条用 ⚠️ 标为重构。
This module reproduces the DOCUMENTED architecture. It does NOT load the official 435M
weights and its parameter count is NOT bit-identical to upstream — only the two identities
in contract §1.1 are exact. Upstream publishes the dimensions, not the in-layer formulas;
every reconstruction below is marked as one.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from rfd4lab.model.attention import AdaLN, PairBiasedAttention, Transition, timestep_embedding
from rfd4lab.model.config import AutoencoderConfig
from rfd4lab.model.transformer import RelativePositionPair

__all__ = [
    "AutoencoderBlock",
    "RFD4ProteinaAutoencoder",
]


# =============================================================================
# 一块 / one block
# =============================================================================


class AutoencoderBlock(nn.Module):
    """One AE block: AdaLN-gated self-attention over a STATIC pair bias + SwiGLU transition."""

    def __init__(self, cfg: AutoencoderConfig) -> None:
        """建一块 / build one encoder-or-decoder block from the AE's OWN dims (never the trunk's)."""
        super().__init__()
        # ★ 这个属性刻意**不**叫 mhba/mha ★ 契约 §1 的 transformer_layers.{N}.mhba.mha.*
        # 是 transformer 的路径；VAE 没有这条路径。叫成一样的名字会让 named_modules()
        # 凭空多出一批看起来像 LoRA 目标的路径，而官方配方明确只适配 transformer、
        # VAE 全程冻结（契约 §1）。
        # ★ Deliberately NOT named mhba/mha ★ transformer_layers.{N}.mhba.mha.* is the
        # TRUNK's path (contract §1); the VAE has no such path. Reusing the spelling would
        # make named_modules() emit a second family of LoRA-target-looking paths, while the
        # official recipe adapts the transformer only and keeps the VAE frozen.
        #
        # 用 PairBiasedAttention 而不是裸的注意力，是因为 cfg.pair_repr_dim=256 必须真的
        # 有地方用 —— 它是上游核实过的 VAE 维度。这里的 pair 是**静态**的（只有相对
        # 位置，没有 PairUpdate），所以这一块依旧是契约 §4.5 说的
        # "blocks of (self-attention + transition)"，没有 O(N²) 的轨道更新。
        # PairBiasedAttention rather than plain attention because cfg.pair_repr_dim=256 is a
        # verified upstream VAE dimension and has to be genuinely used. The pair here is
        # STATIC (relative position only, no PairUpdate), so the block is still the
        # "(self-attention + transition)" of contract §4.5, with no O(N^2) track update.
        self.attention = PairBiasedAttention(cfg.token_dim, cfg.nheads, cfg.pair_repr_dim)

        # ⚠️ 重构 / RECONSTRUCTION: AutoencoderConfig 没有 ffn_mult 字段（契约 §4.1），
        # 所以这里取 Transition 的默认值，也就是 TransformerConfig.ffn_mult=4。上游没有
        # 公布 VAE transition 的扩张倍数；这只影响**本复现**的参数量。
        # ⚠️ AutoencoderConfig has no ffn_mult field (contract §4.1), so we take Transition's
        # default, i.e. TransformerConfig.ffn_mult=4. Upstream does not publish the VAE's
        # transition width; this moves THIS reproduction's parameter count only.
        self.transition = Transition(cfg.token_dim)

        # 两个残差分支各一份 AdaLN-Zero，宽度是 VAE 自己的 dim_cond（官方 128，不是 256）。
        # One AdaLN-Zero per residual branch, at the VAE's OWN dim_cond (128 officially,
        # not the trunk's 256).
        self.norm_attn = AdaLN(cfg.token_dim, cfg.dim_cond)
        self.norm_transition = AdaLN(cfg.token_dim, cfg.dim_cond)

    def forward(self, x: Tensor, pair: Tensor, cond: Tensor, mask: Tensor | None) -> Tensor:
        """x (B,N,D), pair (B,N,N,P), cond (B,C), mask (B,N) -> (B,N,D); padded rows stay zero."""
        h, gate = self.norm_attn(x, cond)
        x = x + gate * self.attention(h, pair, mask)

        h, gate = self.norm_transition(x, cond)
        x = x + gate * self.transition(h)

        if mask is not None:
            # 残差加法会把 padding 行重新写活，每块出口再清一次。
            # The residual add revives padded rows; re-zero them at each block exit.
            x = x * mask[..., None].to(x.dtype)
        return x


# =============================================================================
# 自编码器 / the autoencoder
# =============================================================================


class RFD4ProteinaAutoencoder(nn.Module):
    """Frozen-at-fine-tune-time structure autoencoder: CA backbone (nm) <-> local latents."""

    def __init__(self, cfg: AutoencoderConfig) -> None:
        """建自编码器 / build encoder+decoder, nlayers//2 blocks each; VAE dims, never the trunk's."""
        super().__init__()
        self.cfg = cfg

        # ★ nlayers 是 enc+dec 的总和（契约 §1: "nlayers=12 (enc+dec)"）★
        # 官方 12 → 每侧 6 块。把 12 读成单侧深度会让参数量翻一倍。
        # ★ nlayers counts encoder AND decoder (contract §1: "nlayers=12 (enc+dec)") ★
        # Officially 12, so 6 blocks per side. Reading 12 as a per-side depth doubles the
        # parameter count.
        n_side = cfg.nlayers // 2
        if n_side < 1:
            raise ValueError(f"nlayers={cfg.nlayers} must be >= 2 (it counts enc+dec)")

        # ⚠️ 重构 / RECONSTRUCTION: 坐标怎么进 token 上游没有公布。这里是一个裸的
        # Linear(3, token_dim)，成立的前提是输入已经**居中**且单位是**纳米**（
        # synthetic.SyntheticBackbones 正是这么产数据的，契约 §4.9），于是数值量级在
        # O(1-2)，不需要额外缩放。上游 "local latents" 这个名字暗示的是局部坐标系特征
        # （旋转不变量），本复现**没有**做到那一步 —— 这里的潜变量不是旋转不变的。
        # ⚠️ How coordinates enter the token stream is not published. This is a bare
        # Linear(3, token_dim), which works because the input is already CENTRED and in
        # NANOMETRES (exactly what synthetic.SyntheticBackbones produces, contract §4.9), so
        # values sit at O(1-2) and need no extra scaling. Upstream's name "local latents"
        # suggests local-frame (rotation-invariant) features; this reproduction does NOT go
        # that far — the latents here are not rotation-invariant.
        self.embed_coords = nn.Linear(3, cfg.token_dim)
        self.embed_latents = nn.Linear(cfg.latent_dim, cfg.token_dim)

        # 位置信息走静态相对位置 pair，和 trunk 同一个模块类 —— 但用的是 **VAE 自己的**
        # pair_repr_dim。可以共用的是「相对位置」这个**机制**，不能共用的是**常量**。
        # Position enters through a static relative-position pair, built from the same module
        # class as the trunk but instantiated with the VAE's OWN pair_repr_dim. The
        # MECHANISM is shared; the CONSTANTS are exactly what must not be.
        self.pair_encoder = RelativePositionPair(cfg.pair_repr_dim)
        self.pair_decoder = RelativePositionPair(cfg.pair_repr_dim)

        # ⚠️ 重构 / RECONSTRUCTION: dim_cond=128 是核实过的上游维度，但上游没有说 VAE 的
        # AdaLN 由什么条件驱动 —— encode() 的签名里只有 bb_ca 和 mask，没有时间步。
        # 这里用 **crop 的占用率**（真实残基数 / 槽位数）作为条件：它是 encode() 唯一
        # 拿得到的样本级信号，而且确实有意义 —— 一条填满 96 槽的链和一条只占 40 槽的链,
        # 末端效应完全不同。复用 timestep_embedding 是因为占用率同样是 [0,1] 上的标量。
        # ⚠️ dim_cond=128 is a verified upstream dimension, but upstream never says what
        # drives the VAE's AdaLN — encode()'s signature carries bb_ca and mask only, no
        # timestep. We condition on the CROP OCCUPANCY (real residues / slots): the one
        # sample-level signal encode() actually receives, and a meaningful one — a chain
        # filling all 96 slots and one occupying 40 have very different end effects.
        # timestep_embedding is reused because occupancy is likewise a scalar in [0,1].
        self.cond_mlp = nn.Sequential(
            nn.Linear(cfg.dim_cond, cfg.dim_cond),
            nn.SiLU(),
            nn.Linear(cfg.dim_cond, cfg.dim_cond),
        )

        self.encoder = nn.ModuleList([AutoencoderBlock(cfg) for _ in range(n_side)])
        self.decoder = nn.ModuleList([AutoencoderBlock(cfg) for _ in range(n_side)])

        self.to_latent = nn.Linear(cfg.token_dim, cfg.latent_dim)
        self.to_coords = nn.Linear(cfg.token_dim, 3)

        # ⚠️ 重构 / RECONSTRUCTION: 潜空间的归一化。transformer 要在这个潜空间里学一条
        # 从 N(0,I) 出发的流（契约 §1.2），所以潜变量的尺度必须是 O(1)，否则
        # local_latents 这条模态的损失会把 bb_ca 那条整个压过去。elementwise_affine=False
        # 是刻意的：带了仿射参数，训练就能把刚刚约束好的尺度再放大回去。
        # 代价要讲清楚：LayerNorm 不可逆，每个 token 损失 2 个自由度（均值和尺度），
        # 所以重构不可能是完美的 —— 这是为了让两条模态的损失可比而付的价。
        # ⚠️ Latent normalisation. The transformer learns a flow from N(0,I) into this space
        # (contract §1.2), so the latents have to sit at O(1) or the local_latents loss term
        # simply drowns out bb_ca. elementwise_affine=False is deliberate: an affine pair
        # would let training undo the very scale constraint we just imposed. The cost, said
        # plainly: LayerNorm is not invertible and discards 2 degrees of freedom per token
        # (mean and scale), so reconstruction cannot be exact — that is the price paid for
        # making the two modalities' losses comparable.
        self.latent_norm = nn.LayerNorm(cfg.latent_dim, elementwise_affine=False)

        # 关于 n_residue_types=147：上游 VAE 带这个残基字母表（trunk 侧叫
        # num_sequence_classes），但 decode() 的契约只产坐标 (B,N,3)，而且官方目标函数
        # 明确排除了原生训练器的 sequence / insertion 辅助损失（契约 §1.2）。所以这里
        # 不建 147 路残基头 —— 没有任何损失会训练它，只会往参数量里塞永远随机的权重。
        # On n_residue_types=147: the upstream VAE carries that alphabet (the trunk calls it
        # num_sequence_classes), but decode()'s contract produces coordinates (B,N,3) only
        # and the official objective explicitly excludes the native trainer's sequence and
        # insertion losses (contract §1.2). We therefore build no 147-way residue head: no
        # loss would train it, and it would only add permanently random parameters.

    def encode(self, bb_ca: Tensor, mask: Tensor | None = None) -> Tensor:
        """bb_ca (B,N,3) centred nm -> latents (B,N,latent_dim), O(1)-scaled, padding zeroed."""
        cond = self._condition(bb_ca.shape[0], bb_ca.shape[1], mask, bb_ca)
        x = self.embed_coords(bb_ca)
        if mask is not None:
            x = x * mask[..., None].to(x.dtype)

        pair = self.pair_encoder(x)
        for block in self.encoder:
            x = block(x, pair, cond, mask)

        latents = self.latent_norm(self.to_latent(x))
        if mask is not None:
            # 先归一化再清零，顺序不能反：LayerNorm 会把清过零的 padding 行重新写成非零
            # （减均值那一步），所以清零必须是最后一步。
            # Normalise first, zero second — never the other way round: LayerNorm's mean
            # subtraction revives rows that were already zeroed, so masking must come last.
            latents = latents * mask[..., None].to(latents.dtype)
        return latents

    def decode(self, latents: Tensor, mask: Tensor | None = None) -> Tensor:
        """latents (B,N,latent_dim) -> CA coordinates (B,N,3) in nm; padding zeroed."""
        cond = self._condition(latents.shape[0], latents.shape[1], mask, latents)
        x = self.embed_latents(latents)
        if mask is not None:
            x = x * mask[..., None].to(x.dtype)

        pair = self.pair_decoder(x)
        for block in self.decoder:
            x = block(x, pair, cond, mask)

        coords = self.to_coords(x)
        if mask is not None:
            coords = coords * mask[..., None].to(coords.dtype)
        return coords

    def forward(self, bb_ca: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """bb_ca (B,N,3) nm -> (recon (B,N,3) nm, latents (B,N,latent_dim)); the training pair."""
        latents = self.encode(bb_ca, mask)
        return self.decode(latents, mask), latents

    def freeze(self) -> None:
        """★ 微调契约 / the fine-tune contract ★ requires_grad_(False) + eval(); 0 trainable params."""
        # ★ 为什么这是一条契约而不是一个优化 ★ 官方配方只适配 transformer，VAE 全程冻结
        # （契约 §1，上游 inspect 原话："微调时 VAE 全程冻结，只用来把结构编码成潜变量"）。
        # 这件事必须是两步：
        #   requires_grad_(False) 停掉梯度 —— 但**不**停 dropout / BatchNorm 的训练期行为；
        #   eval() 停掉那些行为 —— 但**不**停梯度。
        # 只做一半的后果是沉默的：潜变量目标在每个 batch 里随机抖动，transformer 去追一个
        # 会动的靶子，损失曲线看着在降，设计质量却上不去。
        # ★ Why this is a contract, not an optimisation ★ the official recipe adapts the
        # transformer only and keeps the VAE frozen throughout (contract §1; upstream's own
        # inspect: "The VAE stays frozen during fine-tuning; it only encodes targets").
        # It takes BOTH steps: requires_grad_(False) stops gradients but not train-time
        # dropout/BatchNorm behaviour, and eval() stops that behaviour but not gradients.
        # Doing half the job fails silently: the latent targets jitter from batch to batch,
        # the transformer chases a moving target, the loss curve still looks like it is
        # descending, and design quality never arrives.
        self.requires_grad_(False)
        self.eval()

    def num_parameters(self) -> int:
        """参数总数 / total parameter count, trainable or not (the 257M column's counterpart)."""
        # 不过滤 requires_grad：freeze() 之后这个网络并没有变小。可训练参数量是训练策略
        # 的问题，由 lora.LoRAReport 负责报告。
        # No requires_grad filter: freeze() does not make the network smaller. The trainable
        # count is a training-strategy question and belongs to lora.LoRAReport.
        return sum(p.numel() for p in self.parameters())

    def _condition(self, batch: int, n_tokens: int, mask: Tensor | None, like: Tensor) -> Tensor:
        """占用率条件 / crop-occupancy conditioning -> (B, dim_cond); 1.0 when mask is None."""
        if mask is None:
            occupancy = torch.ones(batch, device=like.device, dtype=torch.float32)
        else:
            occupancy = mask.sum(dim=-1).to(torch.float32) / float(n_tokens)
        return self.cond_mlp(timestep_embedding(occupancy, self.cfg.dim_cond).to(like.dtype))
