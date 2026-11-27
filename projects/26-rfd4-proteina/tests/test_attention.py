"""
test_attention —— pair-bias 注意力与 trunk 的零件 / the pair-biased attention building blocks
==============================================================================================

这是什么 / What this is
------------------------
契约 §5 对 ``test_attention.py`` 点名的三条：输出形状、**mask 真的屏蔽住了**
（padding token 不能改变任何真实 token 的输出）、**pair bias 真的改变输出**。
再加上同一文件里另外四个零件（MHBA 包装、AdaLN-Zero、Transition、PairUpdate、
timestep_embedding）的形状与不变量 —— 它们没有自己的测试文件，而 transformer
与 autoencoder 两层都直接搭在它们上面。
The three things contract §5 names for this file — output shape, the mask genuinely
masking, and the pair bias genuinely changing the output — plus the shape and
invariant checks for the other pieces in the same module, which have no test file of
their own and carry both the trunk and the autoencoder.

复现了哪条上游事实 / Which upstream fact this covers
----------------------------------------------------
* 契约 §1 的六个权重名与形状::

      transformer_layers.{N}.mhba.mha.to_q/to_k/to_v/to_out/to_g   [768,768]
      transformer_layers.{N}.mhba.mha.to_bias                      [12,384]

  前四个是官方 Diffusers 版 LoRA 的 target_modules，to_g / to_bias **不是**。
  ``test_official_dims_reproduce_the_upstream_weight_shapes`` 按官方维度实例化一层，
  逐个核对这六个张量的形状 —— 包括 ``to_bias`` 的方向（[nheads, pair_repr_dim]，
  不是反过来）。
* 契约 §1 的后端限制：pair bias 是**加性**项，直接落在 logits 上，所以
  FlashAttention 系后端用不了。``test_pair_bias_is_additive_on_the_logits``
  用 softmax 的平移不变性把「加性」这件事本身变成可检验的断言。

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本文件测的是形状与不变量，**不是**数值等价：本复现不加载官方 435M 权重，
参数量也不与上游逐位一致（契约 §4 的范围声明）。
This file asserts shapes and invariants, never numerical agreement with upstream: the
reproduction does not load the official weights.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from rfd4lab.model.attention import (
    MHBA,
    AdaLN,
    PairBiasedAttention,
    PairUpdate,
    Transition,
    timestep_embedding,
)
from rfd4lab.model.config import TransformerConfig, tiny

# 每个测试都用 tiny()（契约 §5）：CPU 上毫秒级，而结构特征一个不少。
# tiny() everywhere, per contract §5: milliseconds on a CPU, with every structural
# feature of the real thing intact.
CFG: TransformerConfig = tiny().transformer
BATCH, TOKENS, REAL = 2, 9, 6


def _attention() -> PairBiasedAttention:
    """按 tiny() 维度建一层 pair-bias 注意力 / one attention layer at tiny() dims, seeded."""
    torch.manual_seed(0)
    return PairBiasedAttention(CFG.token_dim, CFG.nheads, CFG.pair_repr_dim)


def _inputs() -> tuple[Tensor, Tensor, Tensor]:
    """(x, pair, mask)：后 3 个 token 是 padding / inputs whose last 3 tokens are padding."""
    torch.manual_seed(1)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    pair = torch.randn(BATCH, TOKENS, TOKENS, CFG.pair_repr_dim)
    mask = torch.ones(BATCH, TOKENS, dtype=torch.bool)
    mask[:, REAL:] = False
    return x, pair, mask


# =============================================================================
# 形状与权重名 / shapes and the weight names
# =============================================================================


def test_forward_shape() -> None:
    """x (B,N,D), pair (B,N,N,P) -> (B,N,D) / the §4.3 forward contract."""
    attention = _attention()
    x, pair, _ = _inputs()
    out = attention(x, pair, None)
    assert out.shape == (BATCH, TOKENS, CFG.token_dim)
    assert bool(torch.isfinite(out).all())


def test_the_six_upstream_weight_names_exist_and_carry_no_bias() -> None:
    """六个 to_* 的名字与 bias=False 逐字复现上游 / the six names, all bias-free, as upstream."""
    attention = _attention()
    names = {name for name, _ in attention.named_children()}
    # ★ 改任何一个名字都会悄悄废掉 LoRA ★ 上游 PEFT 按属性名匹配，匹配到 0 个模块时
    # **不报错**，训练照跑、什么都学不到（契约 §1）。所以名字本身是一条契约。
    # ★ Renaming any of these silently disables LoRA ★ upstream PEFT matches by attribute
    # name and does NOT raise when it matches nothing: training runs and learns nothing.
    assert names == {"to_q", "to_k", "to_v", "to_out", "to_g", "to_bias"}
    for name in names:
        # bias=False 是从上游 safetensors 头部反推的：只有 [768,768] 这一个张量，
        # 没有伴随的 [768] 偏置项。
        # bias=False follows from the upstream safetensors header: the [768,768] tensor
        # appears with no companion [768] bias entry.
        assert getattr(attention, name).bias is None


def test_official_dims_reproduce_the_upstream_weight_shapes() -> None:
    """官方维度下六个张量的形状逐字等于契约 §1 / the verified [768,768] and [12,384] shapes."""
    official = TransformerConfig()
    attention = PairBiasedAttention(official.token_dim, official.nheads, official.pair_repr_dim)
    for name in ("to_q", "to_k", "to_v", "to_out", "to_g"):
        # 契约 §1: transformer_layers.{N}.mhba.mha.to_q 等五个都是 [768,768]。
        assert tuple(getattr(attention, name).weight.shape) == (768, 768)
    # ★ to_bias 的方向 ★ nn.Linear 的 weight 是 (out, in)，所以 [12, 384] 唯一地说明
    # 它把 pair 通道投成**每个头一个标量**，而不是反过来。写反了形状一样跑得动（384
    # 和 12 都是合法宽度），只是把 pair 轨道接到了错误的维度上。
    # ★ The direction of to_bias ★ weight is (out, in), so [12, 384] says it maps pair
    # channels to ONE scalar per head. Reversed, it would still run — both widths are
    # legal — while wiring the pair track into the wrong axis.
    assert tuple(attention.to_bias.weight.shape) == (12, 384)
    assert attention.head_dim == 64  # 768 // 12，契约 §1 的官方头宽 / the official head width


def test_requires_token_dim_divisible_by_nheads() -> None:
    """token_dim 不整除 nheads 时构造期报错 / caught at construction, not by a silent reshape."""
    # config.py 刻意把这条校验留给「真正建网络的模块」。头宽算错不会抛异常，只会让
    # view/transpose 悄悄错位 —— 跑得通、结果全错。
    # config.py leaves this check to the modules that build the network. A wrong head
    # width does not raise, it silently misaligns the reshape: it runs, and it is wrong.
    with pytest.raises(ValueError):
        PairBiasedAttention(10, 4, CFG.pair_repr_dim)


# =============================================================================
# mask 真的屏蔽住了 / the mask genuinely masks
# =============================================================================


def test_padded_tokens_cannot_change_an_unpadded_tokens_output() -> None:
    """★ 契约 §5 点名的不变量 ★ padding 怎么变都碰不到真实 token / the headline mask invariant."""
    attention = _attention()
    x, pair, mask = _inputs()
    baseline = attention(x, pair, mask)

    # 把 padding 位置换成量级大 5 倍的垃圾。如果 mask 只是「软」屏蔽（例如用 -1e4 而不是
    # finfo.min，或者只屏蔽了 query 而没屏蔽 key），这里的真实行就会动。
    # Replace the padded rows with junk 5x larger. If the mask were soft (say -1e4 instead
    # of finfo.min) or masked queries instead of keys, the real rows would move.
    torch.manual_seed(2)
    polluted = x.clone()
    polluted[:, REAL:] = torch.randn(BATCH, TOKENS - REAL, CFG.token_dim) * 5.0
    after = attention(polluted, pair, mask)

    # 精确相等，不是近似：被屏蔽的 logit 取 finfo.min，softmax 后下溢成**精确的** 0，
    # 于是那些 value 以 0 权重进入求和，一个 ulp 都不会漏。
    # Exact equality, not approximate: a finfo.min logit underflows to an EXACT zero
    # weight after softmax, so those values enter the sum with weight 0 — not one ulp.
    assert torch.equal(baseline[:, :REAL], after[:, :REAL])


def test_padded_rows_come_back_zero() -> None:
    """padding 位置的输出被清零 / padded outputs are zeroed so the residual stream stays clean."""
    attention = _attention()
    x, pair, mask = _inputs()
    out = attention(x, pair, mask)
    # 不清零的话，残差流会把 padding 的激活带进 pair 轨道和下游每一层。
    # Without this, the residual stream carries padded activations into the pair track
    # and every layer downstream.
    assert torch.equal(out[:, REAL:], torch.zeros_like(out[:, REAL:]))


def test_pair_entries_touching_padding_are_ignored() -> None:
    """碰到 padding 的 pair 格子影响不了真实 token / masked pair cells cannot leak either."""
    attention = _attention()
    x, pair, mask = _inputs()
    torch.manual_seed(3)
    polluted = pair.clone()
    polluted[:, :, REAL:] = torch.randn(BATCH, TOKENS, TOKENS - REAL, CFG.pair_repr_dim) * 3.0
    # pair bias 走的是 key 维 j，和被屏蔽的 key 是同一维，所以 mask 顺带也挡住了它 ——
    # 但这件事值得单独测一次：bias 是在 masked_fill **之前**加上去的，顺序反了就会溢出。
    # The pair bias enters on the key axis j, the same axis the mask covers, so masking
    # handles it too — worth its own test because the bias is added BEFORE masked_fill and
    # swapping that order overflows straight back to -inf.
    assert torch.allclose(
        attention(x, pair, mask)[:, :REAL], attention(x, polluted, mask)[:, :REAL], atol=1e-6
    )


def test_an_all_padding_row_stays_finite() -> None:
    """整行被屏蔽时不产生 NaN / a fully masked row degrades to finite output, never NaN."""
    attention = _attention()
    x, pair, _ = _inputs()
    empty = torch.zeros(BATCH, TOKENS, dtype=torch.bool)
    out = attention(x, pair, empty)
    # ★ 这是 finfo.min 而不是 -inf 的全部理由 ★ 整行 -inf 会让 softmax 吐 NaN，并顺着
    # 残差流污染整个 batch；finfo.min 退化成均匀权重，有限，而且下游照样被清零。
    # 一条全 padding 的序列在 batch 里是真实会发生的（crop 到比最短链还短的时候）。
    # ★ The whole reason for finfo.min over -inf ★ an all -inf row makes softmax emit NaN
    # which then poisons the batch, while finfo.min degrades to uniform weights: finite,
    # and zeroed downstream anyway. An all-padding row does happen in practice.
    assert bool(torch.isfinite(out).all())
    assert torch.equal(out, torch.zeros_like(out))


# =============================================================================
# pair bias 真的在起作用 / the pair bias genuinely matters
# =============================================================================


def test_pair_bias_changes_the_output() -> None:
    """★ 契约 §5 点名的不变量 ★ 换一份 pair，输出必须变 / the pair track reaches the output."""
    attention = _attention()
    x, pair, _ = _inputs()
    torch.manual_seed(4)
    with torch.no_grad():
        without = attention(x, torch.zeros_like(pair), None)
        with_pair = attention(x, pair, None)
    # 量级要够大才算「真的在起作用」—— 1e-7 级的差别说明 to_bias 基本是个零矩阵。
    # The difference must be substantial: a 1e-7 gap would mean to_bias is ~zero.
    assert float((with_pair - without).abs().max()) > 1e-3


def test_pair_bias_is_additive_on_the_logits() -> None:
    """★ 这就是 FlashAttention 用不了的原因 ★ bias 加在 logits 上 / the §1 backend restriction."""
    attention = _attention()
    x, pair, _ = _inputs()
    # pair 整体加一个常数 => to_bias 是线性的 => 每个头的 bias 沿 key 维 j 平移一个常数
    # => softmax 平移不变 => 输出不变。只有当 bias 是**加在 logits 上的加性项**时这条
    # 才成立；如果它是乘性的、或者被塞进 value，常数平移就会改变结果。
    # 上游正是因为这一项是任意稠密的加性 mask，才只能用 dense-mask 后端（契约 §1）:
    # FlashAttention 从不物化完整的 logit 矩阵，没地方放它。
    # Adding a constant to pair shifts each head's bias by a constant along the key axis,
    # and softmax is shift-invariant, so the output must not move. This holds only if the
    # bias is ADDITIVE on the logits — which is exactly why upstream accepts dense-mask
    # backends only: FlashAttention never materialises the logit matrix.
    shifted = attention(x, pair + 1.0, None)
    assert torch.allclose(attention(x, pair, None), shifted, atol=1e-6)


def test_output_is_gated_by_to_g() -> None:
    """输出被 sigmoid(to_g(x)) 逐通道门控 / the gate is applied per token and per channel."""
    attention = _attention()
    x, pair, _ = _inputs()
    with torch.no_grad():
        # to_g 清零 => sigmoid(0)=0.5 => 输出恰好是无门控结果的一半。这同时验证了门控是
        # 逐通道相乘（不是加法、也不是作用在 value 上）。
        # Zeroing to_g gives sigmoid(0)=0.5, so the output must be exactly half the
        # ungated result — which also pins the gate as a per-channel multiply.
        attention.to_g.weight.zero_()
    gated = attention(x, pair, None)
    with torch.no_grad():
        projected = attention.to_out(
            torch.matmul(
                torch.softmax(
                    torch.matmul(
                        attention.to_q(x).view(BATCH, TOKENS, CFG.nheads, -1).transpose(1, 2),
                        attention.to_k(x)
                        .view(BATCH, TOKENS, CFG.nheads, -1)
                        .transpose(1, 2)
                        .transpose(-1, -2),
                    )
                    * attention.scale
                    + attention.to_bias(pair).permute(0, 3, 1, 2),
                    dim=-1,
                ),
                attention.to_v(x).view(BATCH, TOKENS, CFG.nheads, -1).transpose(1, 2),
            )
            .transpose(1, 2)
            .reshape(BATCH, TOKENS, CFG.token_dim)
        )
    assert torch.allclose(gated, 0.5 * projected, atol=1e-5)


# =============================================================================
# MHBA 包装 / the MHBA wrapper
# =============================================================================


def test_mhba_wrapper_exposes_the_upstream_module_path() -> None:
    """路径必须读作 mhba.mha.to_q / the wrapper exists purely to spell the upstream path."""
    wrapper = MHBA(CFG.token_dim, CFG.nheads, CFG.pair_repr_dim)
    paths = {name for name, _ in wrapper.named_modules()}
    # ★ 中间这一级必须叫 `mha` ★ 上游完整路径是 transformer_layers.{N}.mhba.mha.to_q
    # （契约 §1）。test_transformer.py 断言的是完整路径，这里断言的是包装层自己这一段。
    # ★ The middle level must be named `mha` ★ test_transformer.py asserts the full path;
    # this asserts the wrapper's own segment of it.
    assert {"mha", "mha.to_q", "mha.to_k", "mha.to_v", "mha.to_out"} <= paths
    assert isinstance(wrapper.mha, PairBiasedAttention)


def test_mhba_is_a_pure_pass_through() -> None:
    """包装层不做任何计算 / the wrapper computes nothing of its own."""
    wrapper = MHBA(CFG.token_dim, CFG.nheads, CFG.pair_repr_dim)
    x, pair, mask = _inputs()
    assert torch.equal(wrapper(x, pair, mask), wrapper.mha(x, pair, mask))


# =============================================================================
# AdaLN-Zero / the conditioning
# =============================================================================


def test_adaln_zero_starts_as_the_exact_identity() -> None:
    """零初始化 => gate=0 且调制退化成裸 LayerNorm / AdaLN-Zero, verbatim."""
    adaln = AdaLN(CFG.token_dim, CFG.dim_cond)
    torch.manual_seed(5)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    cond = torch.randn(BATCH, CFG.dim_cond)
    modulated, gate = adaln(x, cond)
    # ★ gate 精确为 0 ★ 这让每个残差分支在第 0 步恰好是恒等映射 —— 深层 trunk 从恒等
    # 开始训练稳定得多。它同时解释了为什么刚初始化的模型上 recycle_depth 是精确 no-op
    # （见 test_transformer.py）。
    # ★ The gate is exactly 0 ★ every residual branch starts as the exact identity, which
    # is also why recycle_depth is an exact no-op at init (see test_transformer.py).
    assert torch.equal(gate, torch.zeros_like(gate))
    # (1 + scale) 而不是 scale：零初始化时必须退化成单位缩放，否则第 0 步会把激活清零。
    # (1 + scale), not scale: at zero-init it must degrade to unit scaling, or step 0
    # would annihilate the activations instead of passing them through.
    assert torch.allclose(modulated, F.layer_norm(x, (CFG.token_dim,)), atol=1e-6)


def test_adaln_broadcasts_a_per_sample_condition_over_tokens() -> None:
    """(B,C) 的条件广播到所有 token，(B,N,C) 则逐 token / both conditioning ranks work."""
    adaln = AdaLN(CFG.token_dim, CFG.dim_cond)
    torch.manual_seed(6)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    # 时间步条件走 (B,C) 这条路（一个样本一个 t）；(B,N,C) 留给逐 token 的条件。
    # A timestep condition takes the (B,C) path: one t per sample.
    _, gate = adaln(x, torch.randn(BATCH, CFG.dim_cond))
    assert gate.shape == (BATCH, 1, CFG.token_dim)
    _, gate_per_token = adaln(x, torch.randn(BATCH, TOKENS, CFG.dim_cond))
    assert gate_per_token.shape == (BATCH, TOKENS, CFG.token_dim)


def test_adaln_conditioning_matters_once_the_projection_is_trained() -> None:
    """to_cond 非零后不同条件给不同结果 / the condition reaches the output once trained."""
    adaln = AdaLN(CFG.token_dim, CFG.dim_cond)
    torch.manual_seed(7)
    with torch.no_grad():
        adaln.to_cond.weight.normal_(0.0, 0.05)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    first, _ = adaln(x, torch.zeros(BATCH, CFG.dim_cond))
    second, _ = adaln(x, torch.ones(BATCH, CFG.dim_cond))
    # 零初始化是训练技巧，不是「条件被丢掉了」。这条测试把两者区分开。
    # Zero-init is a training trick, not "the condition is discarded"; this separates the
    # two readings.
    assert not torch.allclose(first, second, atol=1e-4)


# =============================================================================
# Transition / the SwiGLU FFN
# =============================================================================


def test_transition_shape_and_hidden_width() -> None:
    """token_dim -> ffn_mult*token_dim -> token_dim / the §4.3 SwiGLU contract."""
    transition = Transition(CFG.token_dim, CFG.ffn_mult)
    torch.manual_seed(8)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    assert transition(x).shape == x.shape
    assert transition.w_in.out_features == CFG.token_dim * CFG.ffn_mult
    assert transition.w_gate.out_features == CFG.token_dim * CFG.ffn_mult


def test_transition_default_mult_comes_from_the_config() -> None:
    """默认倍数取 TransformerConfig.ffn_mult，全包只有一处定义 / one definition, no drift."""
    # autoencoder.AutoencoderBlock 正是靠这个默认值建 Transition（AutoencoderConfig 没有
    # ffn_mult 字段），所以这条默认值是跨模块的契约，不是局部细节。
    # autoencoder.AutoencoderBlock relies on this default because AutoencoderConfig has no
    # ffn_mult field, so the default is a cross-module contract, not a local detail.
    assert Transition(CFG.token_dim).w_in.out_features == CFG.token_dim * TransformerConfig.ffn_mult


def test_transition_never_mixes_tokens() -> None:
    """逐 token 计算，不沿序列维混合 / strictly per-token, hence padding-safe by construction."""
    transition = Transition(CFG.token_dim, CFG.ffn_mult)
    torch.manual_seed(9)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    # 截断前 3 个 token 单独过一遍，结果必须和整条序列的前 3 行一致 —— 这就是「FFN 天然
    # 不会让 padding 影响真实 token」的可检验形式。
    # Running the first 3 tokens alone must match the first 3 rows of the full pass: the
    # checkable form of "an FFN cannot let padding reach a real token".
    assert torch.allclose(transition(x)[:, :3], transition(x[:, :3]), atol=1e-6)


def test_transition_uses_the_three_non_lora_names() -> None:
    """w_gate/w_in/w_out 刻意不叫 to_* / the FFN names must never collide with a LoRA target."""
    names = {name for name, _ in Transition(CFG.token_dim).named_children()}
    # inject_lora 按**属性名**匹配。FFN 里出现一个 to_out 就会被一起适配，官方
    # 2,752,512 这个参数量立刻对不上（契约 §1.1 的第二条恒等式）。
    # inject_lora matches by ATTRIBUTE NAME. One to_out inside the FFN would be adapted
    # too and the official 2,752,512 figure would stop matching (contract §1.1).
    assert names == {"w_gate", "w_in", "w_out"}
    assert not names & {"to_q", "to_k", "to_v", "to_out", "to_qkv", "to_out_node"}


# =============================================================================
# pair 轨道 / the pair track
# =============================================================================


def test_pair_update_shape_and_residual() -> None:
    """pair (B,N,N,P) 残差更新，形状不变 / the O(N^2) update is a residual, shape preserved."""
    pair_update = PairUpdate(CFG.token_dim, CFG.pair_repr_dim)
    x, pair, _ = _inputs()
    out = pair_update(pair, x, None)
    assert out.shape == pair.shape
    # pair_out 零初始化（和 AdaLN-Zero 同理），所以第 0 步的更新恰好是 pair + 外积，
    # transition 分支不贡献 —— pair 轨道在第 0 步只带 outer product 的信号。
    # pair_out is zero-initialised, so at step 0 the update is exactly pair + outer
    # product and the transition branch contributes nothing.
    normalised = pair_update.norm_tokens(x)
    outer = (
        pair_update.to_pair_a(normalised)[:, :, None, :]
        * pair_update.to_pair_b(normalised)[:, None, :, :]
    )
    assert torch.allclose(out, pair + outer, atol=1e-5)


def test_pair_update_zeroes_every_cell_touching_padding() -> None:
    """只有 i 和 j 都真实的格子才保留 / a cell survives only when BOTH tokens are real."""
    pair_update = PairUpdate(CFG.token_dim, CFG.pair_repr_dim)
    x, pair, mask = _inputs()
    out = pair_update(pair, x, mask)
    # 行和列都要清：padding 既不能进下一层的 attention bias，也不能进下一层的 pair 残差。
    # Both rows and columns: padding must reach neither the next layer's attention bias
    # nor its pair residual.
    assert torch.equal(out[:, REAL:, :], torch.zeros_like(out[:, REAL:, :]))
    assert torch.equal(out[:, :, REAL:], torch.zeros_like(out[:, :, REAL:]))


def test_pair_update_is_quadratic_in_length() -> None:
    """pair 张量随长度平方增长 / doubling the length quadruples the pair tensor."""
    pair_update = PairUpdate(CFG.token_dim, CFG.pair_repr_dim)
    torch.manual_seed(10)
    small = pair_update(
        torch.zeros(1, 8, 8, CFG.pair_repr_dim), torch.randn(1, 8, CFG.token_dim), None
    )
    large = pair_update(
        torch.zeros(1, 16, 16, CFG.pair_repr_dim), torch.randn(1, 16, CFG.token_dim), None
    )
    # ★ 这是「为什么 250 token ≈ 1.4 GB 而 1024 token ≈ 8.6 GB」的那一行（契约 §1）★
    # 长度翻倍 => pair 张量元素数翻四倍。显存由**设计长度**主导，不是采样步数。
    # ★ The line behind "250 tokens ≈ 1.4 GB vs 1024 tokens ≈ 8.6 GB" (contract §1) ★
    # memory is driven by DESIGN LENGTH, not by the step count.
    assert large.numel() == 4 * small.numel()


def test_pair_update_names_avoid_the_lora_targets() -> None:
    """pair 轨道的投影名同样避开六个 LoRA 名字 / no LoRA-target spelling in the pair track."""
    names = {name for name, _ in PairUpdate(CFG.token_dim, CFG.pair_repr_dim).named_children()}
    assert not names & {"to_q", "to_k", "to_v", "to_out", "to_g", "to_bias"}


# =============================================================================
# 时间嵌入 / the time embedding
# =============================================================================


@pytest.mark.parametrize("dim", [2, 7, 8, 64])
def test_timestep_embedding_returns_exactly_dim_columns(dim: int) -> None:
    """(B,) in [0,1] -> (B, dim)，奇数维补零 / the width is exactly dim, odd dims padded."""
    emb = timestep_embedding(torch.rand(BATCH), dim)
    # 调用方按 dim_cond 建 Linear，差一列只会在 forward 时才炸，而且报的是矩阵乘法的错。
    # Callers size their Linear by dim_cond; being one column off only explodes at forward
    # time, and reports itself as a matmul shape error.
    assert emb.shape == (BATCH, dim)
    assert bool(torch.isfinite(emb).all())


def test_timestep_embedding_accepts_both_input_ranks() -> None:
    """(B,) 与 (B,1) 等价 / a (B,1) time is squeezed, matching the (B,) call."""
    t = torch.rand(BATCH)
    assert torch.equal(timestep_embedding(t, 16), timestep_embedding(t[:, None], 16))


def test_timestep_embedding_separates_nearby_continuous_times() -> None:
    """[0,1] 上相邻的 t 必须编出不同向量 / neighbouring continuous times stay distinguishable."""
    close = timestep_embedding(torch.tensor([0.50, 0.51]), 64)
    # ★ 为什么模块里要把 t 放大到步号量级 ★ 经典正弦频带是为 0..1000 的**步号**设计的，
    # 把 [0,1] 的连续时间直接喂进去，所有高频分量都挤在 args≈0 附近，相邻时刻几乎编成
    # 同一个向量。这条测试就是那个缩放的回归测试。
    # ★ Why the module rescales t into the index band ★ the classic frequency ladder is
    # built for step indices 0..1000; feeding continuous [0,1] directly collapses every
    # high-frequency component near args≈0 and neighbouring times embed almost
    # identically. This is the regression test for that rescale.
    assert float((close[0] - close[1]).abs().max()) > 1e-2


def test_timestep_embedding_rejects_bad_rank_and_width() -> None:
    """非 (B,)/(B,1) 的输入与 dim<2 报错 / wrong rank or an unusable width raises."""
    with pytest.raises(ValueError):
        timestep_embedding(torch.rand(2, 3), 8)
    with pytest.raises(ValueError):
        timestep_embedding(torch.rand(2), 1)
