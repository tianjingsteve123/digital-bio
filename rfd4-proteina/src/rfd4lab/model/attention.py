"""
rfd4lab.model.attention —— pair-bias 注意力积木 / the pair-biased attention blocks
==================================================================================

这是什么 / What this is
------------------------
RFD4-Proteina transformer 的全部层内积木：pair-bias 多头注意力（``MHBA`` /
``PairBiasedAttention``）、AdaLN-Zero 条件化、SwiGLU ``Transition``、O(N²) 的
``PairUpdate`` pair 轨道更新，以及连续时间的正弦嵌入 ``timestep_embedding``。
只依赖 ``torch`` 与 ``rfd4lab.model.config``，CPU 可跑，不含任何 ``torch.compile``。
Every in-layer building block of the RFD4-Proteina transformer: pair-biased multi-head
attention, AdaLN-Zero conditioning, a SwiGLU transition, the O(N^2) pair-track update
and a continuous-time sinusoidal embedding. ``torch`` plus ``rfd4lab.model.config``
only; CPU-friendly; no ``torch.compile`` anywhere.

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
契约 §1 的 per-layer attention module paths。★ 这些名字是会被测试逐字比对的 ★ ——
LoRA 的 target_modules 是按**属性名**匹配的，名字错一个字母就匹配到 0 个模块：

    transformer_layers.{N}.mhba.mha.to_q      [768,768]
    transformer_layers.{N}.mhba.mha.to_k      [768,768]
    transformer_layers.{N}.mhba.mha.to_v      [768,768]
    transformer_layers.{N}.mhba.mha.to_out    [768,768]
    transformer_layers.{N}.mhba.mha.to_g      [768,768]   门控 / gate, NOT a LoRA target
    transformer_layers.{N}.mhba.mha.to_bias   [12,384]    pair→head bias, NOT a target

The module paths above are load-bearing: LoRA matches target modules by ATTRIBUTE NAME,
and the wrong spelling matches exactly zero modules while PEFT stays silent (契约 §1).
``[12,384]`` is also the shape proof that ``to_bias`` is ``Linear(pair_repr_dim=384,
nheads=12, bias=False)`` — an ``nn.Linear`` stores its weight as ``(out, in)``.

★ 为什么 FlashAttention 系后端在上游会直接报错 ★
    pair bias 是加到 attention **logits** 上的一个 (B, H, N, N) 稠密加性项。
    FlashAttention 系的 kernel 从不把完整的 logits 矩阵物化出来，也就没地方接受一个
    任意的稠密 bias —— 所以上游只能用 dense-mask 后端（native / _native_cudnn /
    _native_efficient / _native_math / flex）。见契约 §1 "attention backend"。
★ Why FlashAttention-family backends raise upstream ★ the pair bias is a dense additive
    (B, H, N, N) term on the attention LOGITS. FlashAttention-style kernels never
    materialise the full logit matrix, so there is nowhere to add an arbitrary dense
    bias; only dense-mask backends work. This is why long-sequence training loses its
    usual memory lever and ``--gradient_checkpointing`` is effectively mandatory at
    16 GB (契约 §1).

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块（以及整个 ``rfd4lab.model``）复现的是 RFD4-Proteina **公开文档里的架构与训练
目标**。它**不加载**官方的 435M 权重，参数量也**不**与上游逐位一致 —— 只有契约 §1.1
的两条恒等式是精确复现的。上游没有公布层内的具体算子（outer-product 的形式、
transition 的倍数、时间嵌入的缩放），这些在下面逐条用 ⚠️ 标注为重构。
This module reproduces the DOCUMENTED architecture of RFD4-Proteina. It does NOT load
the official 435M weights and its parameter count is NOT bit-identical to upstream —
only the two identities in contract §1.1 are exact. Upstream publishes the module NAMES
and SHAPES, not the in-layer formulas; every formula below that is a reconstruction is
marked as one.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rfd4lab.model.config import TransformerConfig

__all__ = [
    "MHBA",
    "AdaLN",
    "PairBiasedAttention",
    "PairUpdate",
    "Transition",
    "timestep_embedding",
]


# =============================================================================
# 重构常量 / reconstruction constants
# =============================================================================

# ⚠️ 重构 / RECONSTRUCTION: pair transition 的扩张倍数。契约 §1 只钉了
# pair_repr_dim=384，没有给 pair 轨道上 transition 的宽度。取 2（而不是 token 侧的 4）
# 是因为 pair 张量是 (B, N, N, P)：在 O(N²) 的轨道上每多一倍宽度，显存就多一倍，
# 而它正是 1024-token 推理要 8.6 GB 的那一半原因。只影响**本复现**的参数量。
# ⚠️ The pair-transition expansion factor is NOT an upstream number: §1 pins
# pair_repr_dim=384 and says nothing about the pair transition's width. 2 (rather than
# the token side's 4) because the pair tensor is (B, N, N, P): on an O(N^2) track every
# extra multiple costs another full copy, and that track is half the reason 1024-token
# inference needs 8.6 GB. It moves THIS reproduction's parameter count only.
_PAIR_TRANSITION_MULT: int = 2

# ⚠️ 重构 / RECONSTRUCTION: 连续时间的正弦嵌入缩放。契约 §1 明确说上游**没有**
# num_train_timesteps —— 时间是 [0,1] 上的连续量，不是离散步号。但经典的
# ``exp(-log(max_period) * i / half)`` 频率带是为 0..1000 量级的步号设计的：直接喂
# t ∈ [0,1] 的话所有高频分量都塌在 args≈0 附近，嵌入几乎分辨不出相邻时间。所以先把 t
# 放大到同一量级再取 sin/cos。1000.0 是扩散/流匹配实现里的通行做法，不是上游数字。
# ⚠️ Scaling for the continuous-time sinusoidal embedding. §1 states upstream has NO
# num_train_timesteps: time is continuous on [0,1], not a discrete step index. The
# classic frequency band is built for indices of order 0..1000, so feeding t in [0,1]
# directly collapses every high-frequency component near args≈0 and the embedding can
# barely tell neighbouring times apart. We rescale t into that band first. 1000.0 is the
# common convention in diffusion / flow-matching code, NOT an upstream constant.
_CONTINUOUS_TIME_SCALE: float = 1000.0


# =============================================================================
# 注意力 / attention
# =============================================================================


class PairBiasedAttention(nn.Module):
    """to_q/to_k/to_v/to_out/to_g: Linear(d,d,bias=False); to_bias: Linear(pair_dim, nheads, bias=False)."""

    def __init__(self, token_dim: int, nheads: int, pair_repr_dim: int) -> None:
        """建一层 pair-bias 注意力 / build one pair-biased attention; raises if token_dim % nheads."""
        super().__init__()
        # config.py 刻意把整除校验留给「真正建网络的模块」—— 就是这里。
        # 头宽算错不会立刻报错，只会让 reshape 悄悄错位，所以必须在构造期拦住。
        # config.py deliberately leaves the divisibility check to "the modules that
        # actually build the network" — this one. A wrong head width does not raise, it
        # silently misaligns the reshape, so it has to be caught at construction time.
        if token_dim % nheads != 0:
            raise ValueError(f"token_dim={token_dim} must be divisible by nheads={nheads}")

        self.token_dim = token_dim
        self.nheads = nheads
        self.head_dim = token_dim // nheads
        self.scale = self.head_dim**-0.5

        # ★ 下面六个属性名是契约 §1 的逐字复现，改名即破坏 LoRA ★
        # to_q / to_k / to_v / to_out 是官方 Diffusers 版 LoRA 的四个 target_modules；
        # to_g（门控）与 to_bias（pair→head）**不**被适配。
        # ★ These six attribute names reproduce contract §1 verbatim; renaming any of
        # them breaks LoRA ★ to_q/to_k/to_v/to_out are the four official Diffusers-path
        # target_modules; to_g (gate) and to_bias (pair->head) are NOT adapted.
        # bias=False 是从上游权重形状推出来的：safetensors 头部只有 [768,768] 这一个
        # 张量，没有伴随的 [768] 偏置项。
        # bias=False follows from the upstream weight shapes: the safetensors header
        # lists only the [768,768] tensor, with no companion [768] bias entry.
        self.to_q = nn.Linear(token_dim, token_dim, bias=False)
        self.to_k = nn.Linear(token_dim, token_dim, bias=False)
        self.to_v = nn.Linear(token_dim, token_dim, bias=False)
        self.to_out = nn.Linear(token_dim, token_dim, bias=False)
        self.to_g = nn.Linear(token_dim, token_dim, bias=False)

        # ★ to_bias 的方向由上游形状 [12, 384] 反推确定 ★ nn.Linear 的 weight 是
        # (out_features, in_features)，所以 [nheads=12, pair_repr_dim=384] 唯一地说明
        # 它把 pair 通道投影成**每个头一个标量 bias**，而不是反过来。
        # ★ The direction of to_bias is pinned by the upstream shape [12, 384] ★ an
        # nn.Linear stores weight as (out, in), so [nheads=12, pair_repr_dim=384] says
        # unambiguously that it maps pair channels to ONE scalar bias PER HEAD.
        self.to_bias = nn.Linear(pair_repr_dim, nheads, bias=False)

    def forward(self, x: Tensor, pair: Tensor, mask: Tensor | None) -> Tensor:
        """x (B,N,D), pair (B,N,N,P), mask (B,N) bool -> (B,N,D); pair bias ADDS to the logits."""
        b, n, _ = x.shape
        h, hd = self.nheads, self.head_dim

        q = self.to_q(x).view(b, n, h, hd).transpose(1, 2)  # (B,H,N,hd)
        k = self.to_k(x).view(b, n, h, hd).transpose(1, 2)
        v = self.to_v(x).view(b, n, h, hd).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B,H,N,N)

        # ★ 这一行就是整个后端限制的根源 ★ pair bias 是一个任意的稠密 (B,H,N,N) 加性项，
        # 直接落在 logits 上。FlashAttention 系 kernel 为了省显存从不物化完整 logits
        # 矩阵，也就无处安放这一项 —— 所以上游只接受 dense-mask 后端（契约 §1）。
        # ★ This single line is the whole backend restriction ★ the pair bias is an
        # arbitrary dense (B,H,N,N) ADDITIVE term on the logits. FlashAttention-family
        # kernels never materialise the full logit matrix in order to save memory, so
        # there is nowhere to put it, and upstream accepts dense-mask backends only.
        bias = self.to_bias(pair).permute(0, 3, 1, 2)  # (B,N,N,H) -> (B,H,N,N)
        logits = logits + bias

        if mask is not None:
            # 只屏蔽 **key**（最后一维 j）：padding token 不能被任何 query 看到，
            # 这正是「padded token 不能影响 unpadded 输出」这条不变量的来源。
            # Mask KEYS only (the last axis j): a padded token must be invisible to every
            # query. That is exactly the "padded tokens cannot influence unpadded
            # outputs" invariant the tests assert.
            #
            # 用 finfo.min 而不是 -inf：整行全被屏蔽（例如整条序列都是 padding）时，
            # -inf 会让 softmax 产出 NaN 并污染整个 batch；finfo.min 则退化成均匀权重，
            # 数值有限、下游照样被 mask 清零。注意必须**最后**填充 —— 先填 finfo.min
            # 再加 bias 会直接溢出成 -inf。
            # finfo.min rather than -inf: if a whole row is masked (e.g. an all-padding
            # sequence) -inf makes softmax emit NaN and poisons the batch, while
            # finfo.min degrades to uniform weights — finite, and zeroed downstream
            # anyway. It must be applied LAST: filling before the bias add would
            # overflow straight back to -inf.
            logits = logits.masked_fill(~mask[:, None, None, :], torch.finfo(logits.dtype).min)

        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, h * hd)

        # 输出门控：sigmoid(to_g(x)) 是**逐 token、逐通道**的，只看自己那一个 token，
        # 所以它不会把 padding 的信息漏进来。上游把 to_g 排除在 LoRA 之外。
        # Output gate: sigmoid(to_g(x)) is per-token and per-channel and reads only its
        # own token, so it cannot leak padding in. Upstream leaves to_g out of LoRA.
        out = self.to_out(out) * torch.sigmoid(self.to_g(x))

        if mask is not None:
            # padding 位置的输出清零，免得残差流把垃圾带到 pair 轨道和下游层。
            # Zero the padded rows so the residual stream never carries junk into the
            # pair track or the layers downstream.
            out = out * mask[..., None].to(out.dtype)
        return out


class MHBA(nn.Module):
    """Wrapper so the module path reads `...mhba.mha.to_q`, matching upstream."""

    def __init__(self, token_dim: int, nheads: int, pair_repr_dim: int) -> None:
        """包一层 PairBiasedAttention / wrap one PairBiasedAttention under the name `mha`."""
        super().__init__()
        # ★ 这个属性必须叫 `mha`，不能叫 `attn`/`attention` ★
        # 上游的完整路径是 transformer_layers.{N}.mhba.mha.to_q —— 中间这一级就是
        # 这个包装层。LoRA 的 target-name 测试是按字符串比对路径的，所以这里纯粹为了
        # 让 named_modules() 吐出和上游一模一样的路径而存在，没有任何计算。
        # ★ This attribute MUST be named `mha` ★ the upstream path is
        # transformer_layers.{N}.mhba.mha.to_q and this wrapper is that middle level.
        # The LoRA target-name test compares those paths as strings, so this class exists
        # purely to make named_modules() emit upstream's exact spelling; it computes
        # nothing of its own.
        self.mha = PairBiasedAttention(token_dim, nheads, pair_repr_dim)

    def forward(self, x: Tensor, pair: Tensor, mask: Tensor | None) -> Tensor:
        """直通 / pass-through: x (B,N,D), pair (B,N,N,P), mask (B,N) -> (B,N,D)."""
        return self.mha(x, pair, mask)


# =============================================================================
# 条件化与前馈 / conditioning and feed-forward
# =============================================================================


class AdaLN(nn.Module):
    """AdaLN-Zero conditioning from the `dim_cond` time/condition embedding."""

    def __init__(self, dim: int, dim_cond: int) -> None:
        """建一层 AdaLN-Zero / build one AdaLN-Zero; the conditioning projection starts at zero."""
        super().__init__()
        # elementwise_affine=False：缩放与平移完全交给条件分支，否则同一个自由度
        # 会被 LayerNorm 的 weight/bias 和 to_cond 同时学，训练初期互相打架。
        # elementwise_affine=False: scale and shift belong entirely to the conditioning
        # branch. Keeping LayerNorm's own weight/bias would duplicate that degree of
        # freedom and the two parameterisations fight each other early in training.
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

        # 一次投影出 shift / scale / gate 三份，比三个 Linear 省一次 GEMM。
        # 属性名刻意不叫 to_* 系的任何一个 —— 它不是 LoRA 目标，重名会让
        # inject_lora 的匹配数对不上 4*nlayers。
        # One projection for shift/scale/gate saves two GEMMs. The name deliberately
        # avoids every to_q/to_k/to_v/to_out/to_qkv/to_out_node spelling: it is not a
        # LoRA target, and a collision would throw off inject_lora's 4*nlayers count.
        self.to_cond = nn.Linear(dim_cond, 3 * dim)

        # ★ AdaLN-**Zero** 的全部内容就是这两行 ★ 权重与偏置都清零 => 初始时
        # scale=shift=0 且 gate=0，于是每个残差分支在第 0 步恰好是恒等映射。
        # 深层 transformer 从恒等开始训练要稳定得多，这就是 Zero 的理由。
        # ★ These two lines ARE AdaLN-Zero ★ zeroing weight and bias gives
        # scale=shift=0 and gate=0 at init, so every residual branch starts as the exact
        # identity. Deep transformers train far more stably from an identity start.
        nn.init.zeros_(self.to_cond.weight)
        nn.init.zeros_(self.to_cond.bias)

    def forward(self, x: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        """x (B,N,D) + cond (B,C) 或 (B,N,C) -> (modulated (B,N,D), gate (B,1,D) 或 (B,N,D))."""
        shift, scale, gate = self.to_cond(cond).chunk(3, dim=-1)
        if shift.dim() == x.dim() - 1:
            # 每个样本一份条件 (B,C) -> 广播到所有 token。时间步条件走的就是这条路。
            # One condition per sample (B,C), broadcast over tokens. This is the path a
            # timestep condition takes.
            shift, scale, gate = shift[:, None], scale[:, None], gate[:, None]
        # (1 + scale) 而不是 scale：零初始化时它必须退化成单位缩放。
        # (1 + scale), not scale: at zero-init it has to degrade to unit scaling.
        return self.norm(x) * (1.0 + scale) + shift, gate


class Transition(nn.Module):
    """SwiGLU FFN, token_dim -> ffn_mult*token_dim -> token_dim."""

    def __init__(self, token_dim: int, ffn_mult: int = TransformerConfig.ffn_mult) -> None:
        """建一层 SwiGLU transition / build one SwiGLU transition; default mult comes from config."""
        super().__init__()
        # 默认倍数直接取 TransformerConfig.ffn_mult，整个包里这个数字只有一处定义；
        # 契约 §4.1 已经把它标成重构（上游没公布 transition 的扩张倍数）。
        # The default comes straight from TransformerConfig.ffn_mult so the number is
        # defined in exactly one place; contract §4.1 already marks it a reconstruction
        # (upstream does not publish the transition's expansion factor).
        hidden = token_dim * ffn_mult

        # ⚠️ 重构 / RECONSTRUCTION: SwiGLU 本身不是上游公布的算子，只是 2023 年以来
        # transformer FFN 的通行选择。w_gate/w_in/w_out 这三个名字也是刻意起的：
        # 它们**不是** to_q/to_k/to_v/to_out 中的任何一个，否则 inject_lora 按属性名
        # 匹配时会连 FFN 一起适配，LoRA 参数量就对不上官方的 2,752,512。
        # ⚠️ SwiGLU is not an upstream-published choice, just the common transformer FFN
        # since 2023. The names w_gate/w_in/w_out are deliberate: none of them is a LoRA
        # target name, because inject_lora matches by attribute name and a collision here
        # would adapt the FFN too, putting the parameter count off the official
        # 2,752,512.
        self.w_gate = nn.Linear(token_dim, hidden, bias=False)
        self.w_in = nn.Linear(token_dim, hidden, bias=False)
        self.w_out = nn.Linear(hidden, token_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """x (B,N,D) -> (B,N,D); 逐 token，不混合序列维 / strictly per-token, no mixing."""
        # 逐 token 意味着它天然不会让 padding 影响到任何真实 token。
        # Being per-token, it cannot let padding reach a real token in the first place.
        return self.w_out(F.silu(self.w_gate(x)) * self.w_in(x))


# =============================================================================
# pair 轨道 / the pair track
# =============================================================================


class PairUpdate(nn.Module):
    """Outer-product token->pair update + pair transition; the O(N^2) track."""

    def __init__(self, token_dim: int, pair_repr_dim: int) -> None:
        """建一层 pair 更新 / build one pair update: tokens (B,N,D) -> pair (B,N,N,P) residual."""
        super().__init__()
        # ★ 为什么是**设计长度**而不是步数主导峰值显存 ★
        # 下面的 outer product 产出 (B, N, N, P)：长度翻倍 => pair 张量翻四倍。采样步数
        # 只是把同一块显存重复用 60 次（no_grad 下前一步的激活立刻释放），而长度是直接
        # 乘进峰值里的。这就是官方 250 token ≈ 1.4 GB、1024 token ≈ 8.6 GB 的来源
        # （契约 §1），也是训练时先调 collate 的 token 维 I、而不是别的旋钮的原因。
        # ★ Why DESIGN LENGTH, not step count, drives peak memory ★ the outer product
        # below produces (B, N, N, P): double the length and the pair tensor quadruples.
        # The sampling steps merely reuse the same buffer 60 times (under no_grad the
        # previous step's activations are freed at once), whereas length multiplies into
        # the peak directly. That is where the official 250 tokens ≈ 1.4 GB vs
        # 1024 tokens ≈ 8.6 GB comes from (契约 §1), and why the first training knob to
        # touch is the collate token dim I.
        self.norm_tokens = nn.LayerNorm(token_dim)

        # ⚠️ 重构 / RECONSTRUCTION: outer product 的具体形式（两路投影后逐通道相乘）
        # 上游没有公布；契约 §4.3 只说 "outer-product token->pair update"。这里取
        # AlphaFold 系最常见的那一种。属性名同样避开了全部六个 LoRA 名字。
        # ⚠️ The exact outer-product form (two projections multiplied channel-wise) is
        # not published upstream; contract §4.3 says only "outer-product token->pair
        # update". We take the most common AlphaFold-family variant. The names again
        # steer clear of all six LoRA spellings.
        self.to_pair_a = nn.Linear(token_dim, pair_repr_dim, bias=False)
        self.to_pair_b = nn.Linear(token_dim, pair_repr_dim, bias=False)

        hidden = pair_repr_dim * _PAIR_TRANSITION_MULT
        self.norm_pair = nn.LayerNorm(pair_repr_dim)
        self.pair_in = nn.Linear(pair_repr_dim, hidden, bias=False)
        self.pair_out = nn.Linear(hidden, pair_repr_dim, bias=False)

        # pair transition 零初始化，理由和 AdaLN-Zero 一样：pair 轨道在第 0 步只带
        # outer product 的信号，不额外注入未训练的噪声。
        # Zero-init the pair transition for the same reason as AdaLN-Zero: at step 0 the
        # pair track carries the outer-product signal only, with no untrained noise.
        nn.init.zeros_(self.pair_out.weight)

    def forward(self, pair: Tensor, x: Tensor, mask: Tensor | None) -> Tensor:
        """pair (B,N,N,P) + x (B,N,D) + mask (B,N) -> (B,N,N,P); residual, masked pairs zeroed."""
        xn = self.norm_tokens(x)
        a = self.to_pair_a(xn)  # (B,N,P)
        b = self.to_pair_b(xn)  # (B,N,P)

        # ★ O(N²) 就在这一行 ★ (B,N,1,P) * (B,1,N,P) -> (B,N,N,P)
        # ★ The O(N^2) lives on this line ★
        pair = pair + a[:, :, None, :] * b[:, None, :, :]

        # pre-norm 残差：pair 在层与层之间不断累加，先归一化再过 transition 才不会漂。
        # Pre-norm residual: pair accumulates across layers, so normalising before the
        # transition is what keeps it from drifting.
        pair = pair + self.pair_out(F.silu(self.pair_in(self.norm_pair(pair))))

        if mask is not None:
            # 只有 i 和 j **都**是真实 token 的格子才保留。任何碰到 padding 的格子清零，
            # 于是 padding 既进不了注意力的 bias，也进不了下一层的 pair 残差。
            # Keep a cell only when i AND j are real tokens. Zeroing every cell that
            # touches padding keeps padding out of the attention bias and out of the next
            # layer's pair residual alike.
            pair = pair * (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1).to(pair.dtype)
        return pair


# =============================================================================
# 时间嵌入 / time embedding
# =============================================================================


def timestep_embedding(t: Tensor, dim: int, max_period: float = 10_000.0) -> Tensor:
    """Sinusoidal embedding; t (B,) or (B,1) in [0,1] -> (B, dim)."""
    if dim < 2:
        raise ValueError(f"timestep_embedding needs dim >= 2, got {dim}")
    if t.dim() == 2 and t.shape[-1] == 1:
        t = t.squeeze(-1)
    if t.dim() != 1:
        raise ValueError(f"t must be (B,) or (B,1), got {tuple(t.shape)}")

    half = dim // 2
    # 频率按几何级数从 1 衰减到 1/max_period：低频编码「大致在轨迹哪一段」，
    # 高频编码「这一步和上一步的差别」。
    # Frequencies decay geometrically from 1 to 1/max_period: the low bands encode
    # roughly where we are along the trajectory, the high bands the step-to-step detail.
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    # t ∈ [0,1] 先放大到步号量级，见文件顶部 _CONTINUOUS_TIME_SCALE 的说明。
    # Rescale t in [0,1] into the index-sized band; see _CONTINUOUS_TIME_SCALE above.
    args = (t.float() * _CONTINUOUS_TIME_SCALE)[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        # 奇数维补一列零，保证返回的宽度精确等于 dim（调用方按 dim_cond 建 Linear）。
        # Pad one zero column for odd dim so the width is exactly dim — callers size
        # their Linear by dim_cond and a one-off mismatch would only surface at runtime.
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb.to(t.dtype if t.is_floating_point() else torch.float32)
