"""
test_autoencoder —— 结构自编码器与冻结契约 / the structure autoencoder and the freeze contract
================================================================================================

这是什么 / What this is
------------------------
契约 §5 对 ``test_autoencoder.py`` 点名的两条：encode / decode 的形状，以及
``freeze()`` 之后**可训练参数为零**。再加上两条容易被悄悄写错、后果却很重的：
VAE 的维度**不是** transformer 的维度，以及 VAE 身上**没有**
``transformer_layers.{N}.mhba.mha.*`` 那条 LoRA 路径。
The two things contract §5 names — the encode/decode shapes and freeze() leaving zero
trainable parameters — plus two things that are easy to get silently wrong and
expensive when wrong: the VAE's dimensions are not the trunk's, and the VAE carries
none of the trunk's LoRA module paths.

复现了哪条上游事实 / Which upstream fact this covers
----------------------------------------------------
* 契约 §1 的 VAE 形状::

      vae  RFD4ProteinaAutoencoder  257,152,552
          nlayers=12 (enc+dec), nheads=12, token_dim=768, latent_dim=32,
          n_residue_types=147, pair_repr_dim=256, dim_cond=128

  ``nlayers`` 是**编码器+解码器的总和**，所以每侧 6 块 —— 读成单侧深度会让参数量翻倍。
  ``pair_repr_dim=256`` / ``dim_cond=128`` 和 transformer 的 384 / 256 **不同**。
* 契约 §1 的官方 LoRA 配方：**只适配 transformer，VAE 全程冻结**，2,752,512 个可训练
  参数（占 435,600,856 的 0.63%）。``freeze()`` 就是这条配方的代码形式。

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本文件用 ``tiny()``（契约 §5），测的是结构与不变量。本复现**不加载**官方 435M 权重,
重建误差也不代表上游 VAE 的质量 —— 这里的潜空间还额外做了 LayerNorm（见
``autoencoder.py`` 里那条重构说明），本来就不可能精确可逆。
This file uses tiny() and asserts structure and invariants. The reproduction loads no
official weights, and its reconstruction error says nothing about the upstream VAE:
the latent space here carries an extra LayerNorm, which is not invertible by design.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch import Tensor

from rfd4lab.model.autoencoder import AutoencoderBlock, RFD4ProteinaAutoencoder
from rfd4lab.model.config import AutoencoderConfig, TransformerConfig, official, tiny

CFG: AutoencoderConfig = tiny().autoencoder
BATCH, TOKENS, REAL = 2, 9, 6


def _autoencoder() -> RFD4ProteinaAutoencoder:
    """按 tiny() 建一个自编码器 / build one autoencoder at tiny() dims, seeded."""
    torch.manual_seed(0)
    return RFD4ProteinaAutoencoder(CFG)


def _backbone(tokens: int = TOKENS) -> Tensor:
    """居中的 CA 主链 (B,N,3)，单位纳米 / a centred CA backbone in NANOMETRES, not ångström."""
    torch.manual_seed(1)
    # ⚠️ 单位是纳米（契约 §4.8）。裸 Linear(3, token_dim) 能直接吃下坐标，前提就是输入
    # 已经居中且量级在 O(1-2) —— 埃为单位的话量级大 10 倍，第一层就会饱和。
    # ⚠️ Nanometres (contract §4.8). The bare Linear(3, token_dim) can take coordinates
    # directly only because they are centred and O(1-2); in ångström they are 10x larger
    # and the first layer saturates.
    coords = torch.randn(BATCH, tokens, 3)
    return coords - coords.mean(dim=1, keepdim=True)


def _mask() -> Tensor:
    """后 3 个 token 是 padding / a mask whose last 3 tokens are padding."""
    mask = torch.ones(BATCH, TOKENS, dtype=torch.bool)
    mask[:, REAL:] = False
    return mask


# =============================================================================
# 形状 / the encode-decode contract
# =============================================================================


def test_encode_and_decode_shapes() -> None:
    """★ 契约 §5 点名 ★ (B,N,3) -> (B,N,latent_dim) -> (B,N,3) / the §4.5 shapes."""
    autoencoder = _autoencoder()
    coords = _backbone()
    latents = autoencoder.encode(coords)
    assert latents.shape == (BATCH, TOKENS, CFG.latent_dim)
    assert autoencoder.decode(latents).shape == (BATCH, TOKENS, 3)
    assert bool(torch.isfinite(latents).all())


def test_forward_returns_the_reconstruction_and_the_latents() -> None:
    """forward -> (recon, latents)，latents 与 encode 一致 / the training pair, in that order."""
    autoencoder = _autoencoder()
    coords = _backbone()
    recon, latents = autoencoder(coords)
    assert recon.shape == coords.shape
    assert latents.shape == (BATCH, TOKENS, CFG.latent_dim)
    # 顺序很容易记反。写成断言是因为训练循环按 (recon, latents) 解包：反了的话
    # 重建损失会去比较 (B,N,8) 和 (B,N,3)，报的是广播错误，而不是「你写反了」。
    # The order is easy to invert. The training loop unpacks (recon, latents); reversed,
    # the reconstruction loss compares (B,N,8) against (B,N,3) and reports a broadcast
    # error rather than the actual mistake.
    assert torch.equal(latents, autoencoder.encode(coords))


def test_encode_decode_accept_a_range_of_lengths() -> None:
    """长度是运行期维度 / N is a runtime dimension, down to a single token."""
    autoencoder = _autoencoder()
    for tokens in (1, 4, 32):
        latents = autoencoder.encode(_backbone(tokens))
        assert latents.shape == (BATCH, tokens, CFG.latent_dim)
        assert autoencoder.decode(latents).shape == (BATCH, tokens, 3)


def test_encode_is_deterministic() -> None:
    """同样输入给同样潜变量 / no reparameterisation trick: encode() is a deterministic map."""
    autoencoder = _autoencoder()
    autoencoder.eval()
    coords = _backbone()
    # 名字里有 VAE，但 encode() 的契约（§4.5）返回的是一个确定的 (B,N,latent_dim)，
    # 不是 (mu, logvar) 采样。微调时潜变量是**目标**，随机采样会让 transformer 去追一个
    # 每个 batch 都在动的靶子。
    # Upstream calls it a VAE, but §4.5's encode() returns one deterministic tensor, not a
    # sampled (mu, logvar). At fine-tune time the latents are TARGETS; sampling them would
    # make the transformer chase a target that moves every batch.
    assert torch.equal(autoencoder.encode(coords), autoencoder.encode(coords))


def test_latents_are_unit_scaled() -> None:
    """潜变量被归一化到 O(1) / the latent space is O(1) so the two modality losses stay comparable."""
    with torch.no_grad():
        latents = _autoencoder().encode(_backbone())
    # ⚠️ 重构 / RECONSTRUCTION: 潜空间的 LayerNorm 是本复现加的（见 autoencoder.py）。
    # 理由：transformer 要在这个空间里学一条从 N(0,I) 出发的流（契约 §1.2），潜变量尺度
    # 失控的话 local_latents 那条损失会把 bb_ca 整个压过去。代价也说清楚：LayerNorm 不可
    # 逆，每个 token 损失 2 个自由度，所以重建不可能精确。
    # ⚠️ The latent LayerNorm is this reproduction's addition. The transformer learns a
    # flow from N(0,I) in this space, and un-scaled latents would let the local_latents
    # loss drown out bb_ca. The cost: LayerNorm is not invertible, so reconstruction
    # cannot be exact.
    assert float(latents.mean(dim=-1).abs().max()) < 1e-4
    assert float(latents.var(dim=-1, unbiased=False).mean()) == pytest.approx(1.0, abs=1e-3)


# =============================================================================
# padding
# =============================================================================


def test_padding_is_zero_in_both_latents_and_reconstruction() -> None:
    """padding 位置的潜变量与重建都为零 / padded rows stay zero on both sides."""
    autoencoder = _autoencoder()
    mask = _mask()
    latents = autoencoder.encode(_backbone(), mask)
    recon = autoencoder.decode(latents, mask)
    # ★ 顺序陷阱 ★ latent_norm 的减均值会把已经清零的 padding 行重新写成非零，所以
    # encode() 里清零必须排在 LayerNorm **之后**。这条断言就是那个顺序的回归测试。
    # ★ The ordering trap ★ latent_norm's mean subtraction revives rows that were already
    # zeroed, so masking must come AFTER the LayerNorm. This is that ordering's regression
    # test.
    assert torch.equal(latents[:, REAL:], torch.zeros_like(latents[:, REAL:]))
    assert torch.equal(recon[:, REAL:], torch.zeros_like(recon[:, REAL:]))


def test_mask_is_optional() -> None:
    """mask=None 时整条序列都算真实 token / no mask means every slot is a real residue."""
    autoencoder = _autoencoder()
    coords = _backbone()
    # 占用率条件在 mask=None 时取 1.0（满占用），这和「crop 刚好填满」是同一件事。
    # The occupancy condition is 1.0 without a mask, which is the same thing as a crop
    # that happens to be exactly full.
    full = torch.ones(BATCH, TOKENS, dtype=torch.bool)
    assert torch.allclose(autoencoder.encode(coords), autoencoder.encode(coords, full), atol=1e-6)


# =============================================================================
# ★ 冻结契约 / the freeze contract ★
# =============================================================================


def test_freeze_leaves_zero_trainable_parameters() -> None:
    """★ 契约 §5 点名 ★ freeze() 之后可训练参数为 0 / the official recipe, in code."""
    autoencoder = _autoencoder()
    assert sum(p.numel() for p in autoencoder.parameters() if p.requires_grad) > 0
    autoencoder.freeze()
    # 官方配方：只适配 transformer，VAE 全程冻结（契约 §1）。LoRA 的 2,752,512 个可训练
    # 参数全部来自 transformer —— VAE 这边必须是**零**，否则那个 0.63% 的占比就不成立。
    # The official recipe adapts the transformer only and keeps the VAE frozen. All
    # 2,752,512 trainable LoRA parameters come from the trunk; the VAE must contribute
    # exactly zero or the published 0.63% stops being true.
    assert sum(p.numel() for p in autoencoder.parameters() if p.requires_grad) == 0


def test_freeze_also_switches_to_eval_mode() -> None:
    """freeze() 必须两步都做 / requires_grad_(False) AND eval(); half the job fails silently."""
    autoencoder = _autoencoder()
    assert autoencoder.training
    autoencoder.freeze()
    # ★ 为什么是两步 ★ requires_grad_(False) 停梯度但**不**停 dropout / BatchNorm 的
    # 训练期行为；eval() 停那些行为但**不**停梯度。只做一半的后果是沉默的：潜变量目标
    # 在每个 batch 里随机抖动，transformer 追一个会动的靶子，损失曲线看着在降,
    # 设计质量却上不去。
    # ★ Why both steps ★ requires_grad_(False) stops gradients but not train-time
    # dropout/BatchNorm behaviour; eval() stops that behaviour but not gradients. Doing
    # half fails silently: the latent targets jitter per batch, the transformer chases a
    # moving target, and the loss curve still looks like it is descending.
    assert not autoencoder.training
    assert not any(module.training for module in autoencoder.modules())


def test_a_frozen_autoencoder_produces_targets_without_a_graph() -> None:
    """冻结后的输出不带计算图 / frozen latents are detached targets, costing no backward memory."""
    autoencoder = _autoencoder()
    autoencoder.freeze()
    latents = autoencoder.encode(_backbone())
    # 这是冻结在训练循环里的**实际**好处：潜变量成了纯粹的目标张量，不占反向图,
    # 也不会把梯度漏回 VAE。requires_grad 为 False 的参数链路上没有任何 grad_fn。
    # The practical payoff inside the training loop: the latents are plain target tensors
    # that hold no backward graph and leak no gradient back into the VAE.
    assert not latents.requires_grad
    assert latents.grad_fn is None


def test_num_parameters_is_unchanged_by_freezing() -> None:
    """freeze() 不会让网络变小 / num_parameters() reports shape, not training strategy."""
    autoencoder = _autoencoder()
    total = autoencoder.num_parameters()
    autoencoder.freeze()
    # 和上游 257,152,552 对照的是**形状**那一栏。可训练参数量是另一个问题,
    # 由 lora.LoRAReport 负责报告。
    # The column compared against upstream's 257,152,552 is a SHAPE. The trainable count
    # is a different question and belongs to lora.LoRAReport.
    assert autoencoder.num_parameters() == total
    assert total == sum(p.numel() for p in autoencoder.parameters())


# =============================================================================
# 结构 / structure
# =============================================================================


def test_nlayers_is_split_between_encoder_and_decoder() -> None:
    """nlayers 是 enc+dec 的总和，每侧一半 / contract §1: "nlayers=12 (enc+dec)"."""
    autoencoder = _autoencoder()
    # ★ 把 12 读成单侧深度会让参数量直接翻倍 ★ 契约 §1 写的是 "nlayers=12 (enc+dec)"。
    # ★ Reading 12 as a per-side depth doubles the parameter count ★
    assert len(autoencoder.encoder) == CFG.nlayers // 2
    assert len(autoencoder.decoder) == CFG.nlayers // 2
    assert all(isinstance(block, AutoencoderBlock) for block in autoencoder.encoder)
    assert official().autoencoder.nlayers == 12


def test_nlayers_below_two_raises() -> None:
    """nlayers < 2 没法分给两侧，构造期报错 / a depth that cannot be split raises."""
    with pytest.raises(ValueError):
        RFD4ProteinaAutoencoder(dataclasses.replace(CFG, nlayers=1))


def test_the_vae_dimensions_are_not_the_trunk_dimensions() -> None:
    """⚠️ VAE 的 pair_repr_dim / dim_cond 与 transformer 不同 / never share the constants."""
    config = official()
    # 契约 §1 的核实值：VAE 256 / 128，transformer 384 / 256。上游 inspect 专门为此打了
    # 一条警告。共用常量的后果是沉默的 —— 形状照样合法，只是两个网络被接到了错误的宽度上。
    # The verified §1 values: the VAE uses 256 / 128 where the trunk uses 384 / 256.
    # Upstream's own inspect output warns about exactly this. Sharing the constants fails
    # silently: the shapes stay legal, the networks are simply built at the wrong width.
    assert (config.autoencoder.pair_repr_dim, config.autoencoder.dim_cond) == (256, 128)
    assert (config.transformer.pair_repr_dim, config.transformer.dim_cond) == (384, 256)
    assert config.autoencoder.pair_repr_dim != config.transformer.pair_repr_dim
    assert config.autoencoder.dim_cond != config.transformer.dim_cond


def test_the_autoencoder_is_built_from_its_own_dimensions() -> None:
    """实例化时真的用了 VAE 自己的宽度 / the built modules carry the VAE's dims, not the trunk's."""
    autoencoder = _autoencoder()
    # 光比较 config 的数字不够 —— 要确认建网络时**用的**就是那组数字。
    # Comparing config numbers is not enough; what matters is which numbers were used.
    assert autoencoder.pair_encoder.embed.embedding_dim == CFG.pair_repr_dim
    assert autoencoder.cond_mlp[0].in_features == CFG.dim_cond
    assert autoencoder.to_latent.out_features == CFG.latent_dim
    assert autoencoder.encoder[0].attention.to_bias.in_features == CFG.pair_repr_dim
    assert autoencoder.encoder[0].norm_attn.to_cond.in_features == CFG.dim_cond


def test_the_latent_space_is_shared_with_the_trunk() -> None:
    """VAE 与 transformer 的 latent_dim 必须相等 / one and the same latent space."""
    config = official()
    # VAE 编出 local_latents，transformer 在**同一个空间**里预测它的速度场,
    # 所以契约 §1 对两边都写了 latent_dim=32。不相等的话 transformer 的
    # embed_local_latents 根本接不上 encode() 的输出。
    # The VAE encodes local_latents and the trunk predicts a velocity field in that same
    # space, which is why contract §1 lists latent_dim=32 for both. Mismatched, the
    # trunk's embed_local_latents cannot even accept encode()'s output.
    assert config.autoencoder.latent_dim == config.transformer.latent_dim == 32
    assert CFG.latent_dim == tiny().transformer.latent_dim


def test_the_autoencoder_carries_no_lora_target_path() -> None:
    """VAE 身上没有 mhba.mha 这条路径 / the trunk's LoRA paths must not exist here."""
    paths = [name for name, _ in _autoencoder().named_modules()]
    # ★ 为什么这值得一条测试 ★ 官方配方只适配 transformer（契约 §1）。如果 VAE 的注意力
    # 也叫 mhba.mha，named_modules() 就会凭空多出一批**看起来像** LoRA 目标的路径,
    # 一个按路径前缀做匹配的脚本会把冻结的 VAE 一起适配进去 —— 参数量立刻对不上
    # 官方的 2,752,512。
    # ★ Why this deserves a test ★ the official recipe adapts the trunk only. Had the VAE
    # reused the mhba.mha spelling, named_modules() would emit a second family of
    # LoRA-target-looking paths and a prefix-matching script would adapt the frozen VAE
    # too, breaking the official 2,752,512 figure.
    assert not any("mhba" in path for path in paths)
    assert not any(path.startswith("transformer_layers") for path in paths)


def test_each_block_is_self_attention_plus_transition() -> None:
    """每块 = 自注意力 + transition，pair 是静态的 / §4.5 blocks, with no O(N^2) track update."""
    block = AutoencoderBlock(CFG)
    children = {name for name, _ in block.named_children()}
    assert children == {"attention", "transition", "norm_attn", "norm_transition"}
    # 没有 PairUpdate：VAE 的 pair 只有相对位置这一个静态来源，所以它不带 trunk 那条
    # O(N²) 的轨道更新 —— 这正是契约 §4.5 说的 "(self-attention + transition)"。
    # No PairUpdate: the VAE's pair comes from relative position alone, so it carries none
    # of the trunk's O(N^2) track refresh.
    assert not any("pair_update" in name for name, _ in block.named_modules())


def test_there_is_no_147_way_residue_head() -> None:
    """不建 147 路残基头 / the alphabet is a config fact; the head would never be trained."""
    autoencoder = _autoencoder()
    assert CFG.n_residue_types == 147
    # 上游 VAE 带这个字母表（trunk 侧叫 num_sequence_classes），但 decode() 的契约只产
    # 坐标 (B,N,3)，而官方目标函数明确排除了原生训练器的 sequence / insertion 辅助损失
    # （契约 §1.2）。建了头也没有任何损失会训练它。
    # The upstream VAE carries the alphabet, but decode() produces coordinates only and
    # the official objective excludes the native trainer's auxiliary losses, so no loss
    # would ever train such a head.
    assert not any(147 in tuple(p.shape) for p in autoencoder.parameters())


def test_the_latent_norm_has_no_learnable_affine() -> None:
    """latent_norm 不带仿射参数 / elementwise_affine=False keeps the scale constraint honest."""
    autoencoder = _autoencoder()
    # 带了 weight/bias，训练就能把刚刚约束好的 O(1) 尺度再放大回去,
    # 归一化等于白做。
    # With a learnable affine, training could simply undo the O(1) constraint the
    # normalisation just imposed.
    assert autoencoder.latent_norm.weight is None
    assert autoencoder.latent_norm.bias is None


def test_tiny_keeps_the_vae_conditioning_narrower_than_the_trunk() -> None:
    """tiny() 保留了「VAE 条件宽度是 transformer 一半」这个上游比例 / the preserved ratio."""
    config = tiny()
    # 官方是 128 对 256；tiny() 是 32 对 64。缩的是宽度，不是结构 —— 这条比例被刻意
    # 保留下来，正是为了让 tiny() 的结构特征与 official() 一一对应（契约 §4.1）。
    # Officially 128 against 256; tiny() uses 32 against 64. Width shrinks, structure does
    # not: the ratio is kept so tiny()'s structure maps one-to-one onto official().
    assert config.autoencoder.dim_cond * 2 == config.transformer.dim_cond
    assert official().autoencoder.dim_cond * 2 == official().transformer.dim_cond
    assert TransformerConfig().dim_cond == 256
