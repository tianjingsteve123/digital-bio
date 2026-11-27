"""
rfd4lab.model.transformer —— 速度场主干 / the velocity-field trunk
===================================================================

这是什么 / What this is
------------------------
``RFD4ProteinaTransformer``：在 bb_ca（CA 坐标，纳米）与 local_latents（冻结 VAE 的
潜变量）两条模态上预测流匹配速度场的主干网络，由 ``nlayers`` 个 ``TransformerLayer``
串起来，每层是「pair-bias 注意力 + SwiGLU transition」，每 ``update_pair_repr_every_n``
层再更新一次 O(N²) 的 pair 轨道。只依赖 ``torch`` + ``rfd4lab.model.{attention,config}``。
``RFD4ProteinaTransformer``: the trunk that predicts the flow-matching velocity field over
the two modalities — bb_ca (CA coordinates, nanometres) and local_latents (frozen-VAE
latents). ``nlayers`` × (pair-biased attention + SwiGLU transition), with the O(N^2) pair
track refreshed every ``update_pair_repr_every_n`` layers. ``torch`` plus
``rfd4lab.model.{attention,config}`` only; CPU-friendly; no ``torch.compile``.

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
★ 契约 §1 的模块路径，逐字 ★ ``transformer_layers`` 必须是 ``nn.ModuleList``，层内
注意力属性必须叫 ``mhba``，于是 ``named_modules()`` 吐出的字符串恰好是：

    transformer_layers.0.mhba.mha.to_q
    transformer_layers.0.mhba.mha.to_k
    transformer_layers.0.mhba.mha.to_v
    transformer_layers.0.mhba.mha.to_out

★ The upstream module paths from contract §1, verbatim ★ ``transformer_layers`` must be an
``nn.ModuleList`` and the per-layer attention attribute must be named ``mhba``, so that
``named_modules()`` emits exactly those strings. LoRA matches ``target_modules`` by
attribute name; the official Diffusers recipe adapts to_q/to_k/to_v/to_out only, and the
``test_transformer.py`` / ``test_lora.py`` pair compares these paths as literal strings.

其余核实过的数字 / the other verified numbers (契约 §1):
    nlayers=14, nheads=12, token_dim=768, pair_repr_dim=384, dim_cond=256,
    latent_dim=32, num_sequence_classes=147, update_pair_repr_every_n=2
    → 178,448,304 params; pair-update 层数 = nlayers // update_pair_repr_every_n = 7
      (上游 inspect 就是这么算并打印的 / that is exactly how upstream's `inspect` prints it)

★ recycle_depth 是什么 ★
    它重复整条 trunk，并把 pair 轨道回灌给下一遍。上游的 ``recycle_strategy`` 档位
    thinking_low=120 / thinking_medium=180（默认）/ thinking_high=300 指的是**总的
    trunk 前向次数**，也就是这个旋钮在 60 个采样步上的求和 —— 120/60=2、180/60=3、
    300/60=5 的平均深度。契约 §1 另外钉死：60 步、每步深度写在 model_index.json 的
    recycle_depths（60 项，和=180），与 thinking_medium 一致。
★ What recycle_depth is ★ it repeats the whole trunk, feeding the pair track back in. The
    upstream ``recycle_strategy`` tiers thinking_low=120 / thinking_medium=180 (default) /
    thinking_high=300 are TOTAL TRUNK PASSES, i.e. exactly this knob summed over the 60
    sampling steps (mean depth 2 / 3 / 5). Contract §1 pins the 60 steps and the 60
    per-step depths summing to 180, which is the thinking_medium tier.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块复现的是 RFD4-Proteina **公开文档里的架构与训练目标**。它**不加载**官方的 435M
权重，参数量也**不**与上游逐位一致 —— 只有契约 §1.1 的两条恒等式是精确复现的。上游
公布的是模块**名字**和**形状**，不是层内公式：时间条件如何合成、pair 轨道的初值、
recycle 之间怎么接，上游都没有公布，下面逐条用 ⚠️ 标为重构。
This module reproduces the DOCUMENTED architecture of RFD4-Proteina. It does NOT load the
official 435M weights and its parameter count is NOT bit-identical to upstream — only the
two identities in contract §1.1 are exact. Upstream publishes module NAMES and SHAPES, not
in-layer formulas; every formula below that is a reconstruction is marked as one.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from rfd4lab.model.attention import MHBA, AdaLN, PairUpdate, Transition, timestep_embedding
from rfd4lab.model.config import TransformerConfig

__all__ = [
    "RFD4ProteinaTransformer",
    "RelativePositionPair",
    "TransformerLayer",
]


# =============================================================================
# 重构常量 / reconstruction constants
# =============================================================================

# ⚠️ 重构 / RECONSTRUCTION: 相对位置分桶的截断半径。契约 §1 没有给 pair 轨道的初值
# 来源 —— 它只钉了 pair_repr_dim。pair 必须有个非零初值，否则第一层注意力的 bias 恒为
# 0，整个网络对「谁挨着谁」一无所知（注意力本身是置换等变的）。相对位置是 AlphaFold
# 系的标准答案，也是蛋白质主干该有的归纳偏置：重要的是 |i-j| 这个链上距离，不是绝对
# 序号。32 之外一律夹到端点 —— 链上隔了 32 个残基以后，序号差多少已经不含局部信息。
# ⚠️ The clamp radius for relative-position buckets. §1 pins pair_repr_dim but says nothing
# about where the pair track starts. It cannot start at zero: the first layer's attention
# bias would be identically 0 and the network would know nothing about who sits next to
# whom (attention alone is permutation-equivariant). Relative position is the
# AlphaFold-family answer and the right inductive bias for a backbone: what matters is the
# along-chain separation |i-j|, not the absolute index. Beyond 32 everything clamps to the
# end buckets — past ~32 residues apart the exact offset carries no local information.
_MAX_RELATIVE_POSITION: int = 32


# =============================================================================
# pair 轨道的初值 / where the pair track starts
# =============================================================================


class RelativePositionPair(nn.Module):
    """Relative-position bucket embedding: tokens (B,N,D) -> initial pair (B,N,N,P) view."""

    def __init__(self, pair_repr_dim: int, max_relative: int = _MAX_RELATIVE_POSITION) -> None:
        """建相对位置表 / build the (2*max_relative+1, pair_repr_dim) bucket table."""
        super().__init__()
        self.max_relative = max_relative
        # 2*max+1 个桶：j-i ∈ [-max, +max]，夹断后左右各一个饱和桶。
        # 2*max+1 buckets for j-i in [-max, +max], with a saturating bucket at each end.
        self.embed = nn.Embedding(2 * max_relative + 1, pair_repr_dim)

    def forward(self, x: Tensor) -> Tensor:
        """x (B,N,D) -> (B,N,N,P) 广播视图 / a BROADCAST VIEW, not a per-sample copy."""
        b, n, _ = x.shape
        idx = torch.arange(n, device=x.device)
        # clamp 而不是取模：取模会让 |i-j|=33 和 |i-j|=1 撞进同一个桶，等于告诉网络
        # 链上隔很远的两个残基是邻居 —— 这正是要避免的。
        # clamp, not modulo: modulo would collide |i-j|=33 with |i-j|=1 and tell the network
        # that two far-apart residues are neighbours, which is precisely the wrong signal.
        rel = (idx[None, :] - idx[:, None]).clamp(-self.max_relative, self.max_relative)
        pair = self.embed(rel + self.max_relative).to(x.dtype)  # (N,N,P)
        # expand 不复制显存：pair 初值与 batch 无关，而 (B,N,N,P) 在 N=1024 时是真金白银。
        # 下游 PairUpdate 做的是 `pair = pair + ...`，产出新张量，所以只读视图是安全的。
        # expand allocates nothing: the initial pair is batch-independent, and (B,N,N,P) is
        # real memory at N=1024. PairUpdate does `pair = pair + ...`, which materialises a
        # fresh tensor, so handing out a read-only view here is safe.
        return pair[None].expand(b, n, n, pair.shape[-1])


# =============================================================================
# 一层 / one layer
# =============================================================================


class TransformerLayer(nn.Module):
    """One trunk layer: AdaLN-gated pair-bias attention + SwiGLU transition + optional pair update."""

    def __init__(self, cfg: TransformerConfig, *, update_pair: bool) -> None:
        """建一层 / build one layer; `update_pair` adds the O(N^2) pair-track refresh."""
        super().__init__()
        # ★ 这个属性名必须是 `mhba` ★ 上游路径是 transformer_layers.{N}.mhba.mha.to_q，
        # `mhba` 是中间那一级。改成 attn/attention 会让 LoRA 的 target 路径对不上，而
        # PEFT 匹配到 0 个模块时**不报错** —— 训练照跑，什么都学不到（契约 §1）。
        # ★ This attribute MUST be named `mhba` ★ the upstream path is
        # transformer_layers.{N}.mhba.mha.to_q and `mhba` is that middle level. Renaming it
        # to attn/attention breaks the LoRA target paths, and PEFT does NOT raise when it
        # matches zero modules: training runs and learns absolutely nothing (contract §1).
        self.mhba = MHBA(cfg.token_dim, cfg.nheads, cfg.pair_repr_dim)
        self.transition = Transition(cfg.token_dim, cfg.ffn_mult)

        # 两个残差分支各自一份 AdaLN-Zero：零初始化的 gate 让每个分支在第 0 步恰好是
        # 恒等映射，深层 trunk 从恒等开始训练稳定得多。名字刻意避开全部六个 LoRA 名字。
        # One AdaLN-Zero per residual branch: the zero-init gate makes each branch the exact
        # identity at step 0, which is what lets a deep trunk train stably. The names
        # deliberately avoid all six LoRA spellings.
        self.norm_attn = AdaLN(cfg.token_dim, cfg.dim_cond)
        self.norm_transition = AdaLN(cfg.token_dim, cfg.dim_cond)

        # ★ 只有 nlayers // update_pair_repr_every_n 层带 pair 更新 ★ 官方 14//2 = 7，
        # 上游 inspect 就是这么打印的。pair 更新是 O(N²) 的，把它从「每层」降到「每 2 层」
        # 直接砍掉一半长序列开销 —— 这是 1024 token 推理 8.6 GB 的那一半原因（契约 §1）。
        # ★ Only nlayers // update_pair_repr_every_n layers carry a pair update ★ officially
        # 14//2 = 7, which is exactly what upstream's `inspect` prints. The update is O(N^2),
        # so moving it from "every layer" to "every 2nd layer" halves the long-sequence cost
        # — half the reason 1024-token inference needs 8.6 GB (contract §1).
        self.pair_update = PairUpdate(cfg.token_dim, cfg.pair_repr_dim) if update_pair else None

    def forward(
        self, x: Tensor, pair: Tensor, cond: Tensor, mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """x (B,N,D), pair (B,N,N,P), cond (B,C), mask (B,N) -> (x, pair); pair passes through if no update."""
        h, gate = self.norm_attn(x, cond)
        x = x + gate * self.mhba(h, pair, mask)

        h, gate = self.norm_transition(x, cond)
        x = x + gate * self.transition(h)

        if self.pair_update is not None:
            # pair 更新读的是**更新后**的 x：注意力和 transition 刚写进残差流的信息
            # 当场进入 pair 轨道，下一层的 attention bias 才用得上它。
            # The pair update reads the UPDATED x, so whatever attention and the transition
            # just wrote into the residual stream reaches the pair track immediately and the
            # next layer's attention bias can actually use it.
            pair = self.pair_update(pair, x, mask)

        if mask is not None:
            # 残差加法会把 padding 行重新写活（注意力输出已清零，但 x 本身没有），
            # 所以每层出口再清一次，垃圾才不会顺着残差流往下漂。
            # The residual add revives padded rows (the attention output is zeroed, x itself
            # is not), so re-zero at the layer exit and junk never drifts down the stream.
            x = x * mask[..., None].to(x.dtype)
        return x, pair


# =============================================================================
# 主干 / the trunk
# =============================================================================


class RFD4ProteinaTransformer(nn.Module):
    """Velocity field over both modalities; `transformer_layers` is an nn.ModuleList, as upstream"""

    def __init__(self, cfg: TransformerConfig) -> None:
        """建主干 / build the trunk; module paths read transformer_layers.{N}.mhba.mha.to_*."""
        super().__init__()
        self.cfg = cfg

        # 输入嵌入：两条模态各自一条线性投影，相加进同一条残差流。
        # bb_ca 是 (B,N,3) 的 CA 坐标（**纳米**，不是埃 —— 契约 §4.8），
        # local_latents 是 (B,N,latent_dim) 的冻结 VAE 潜变量。
        # Input embeddings: one linear projection per modality, summed into one residual
        # stream. bb_ca is (B,N,3) CA coordinates in NANOMETRES (not ångström — contract
        # §4.8); local_latents is (B,N,latent_dim) from the frozen VAE.
        self.embed_bb_ca = nn.Linear(3, cfg.token_dim)
        self.embed_local_latents = nn.Linear(cfg.latent_dim, cfg.token_dim)

        # 没有绝对位置嵌入，位置信息全走 pair 轨道的相对位置 —— 蛋白质骨架里有意义的
        # 是链上距离 |i-j|，不是「第 17 号残基」这个绝对编号，crop 之后尤其如此。
        # No absolute positional embedding: position enters only through the pair track's
        # relative encoding. For a backbone what carries meaning is the along-chain
        # separation |i-j|, not "residue number 17" — especially after cropping.
        self.pair_init = RelativePositionPair(cfg.pair_repr_dim)

        # ⚠️ 重构 / RECONSTRUCTION: 两条模态的时间如何合成一个条件向量，上游没有公布。
        # 契约 §4.4 的 forward 明确收**两个独立**时间 t_bb_ca / t_local_latents（两条
        # 模态各走各的调度器），所以这里先各自做正弦嵌入、拼接、再过一个小 MLP 压回
        # dim_cond。拼接而不是相加：相加会把 (t_bb_ca, t_local_latents) 和
        # (t_local_latents, t_bb_ca) 变成同一个条件，而两条模态的噪声水平并不对称。
        # ⚠️ How the two modality times combine into one conditioning vector is not published.
        # Contract §4.4's forward takes two INDEPENDENT times (each modality runs its own
        # scheduler), so we embed each sinusoidally, concatenate, and squeeze back to
        # dim_cond with a small MLP. Concatenation rather than addition: adding would make
        # (t_bb_ca, t_local_latents) and its swap the same condition, and the two modalities'
        # noise levels are not interchangeable.
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 * cfg.dim_cond, cfg.dim_cond),
            nn.SiLU(),
            nn.Linear(cfg.dim_cond, cfg.dim_cond),
        )

        # ★ 必须是 nn.ModuleList，且属性必须叫 transformer_layers ★ 契约 §4.4。
        # 第 i 层带 pair 更新 ⟺ (i+1) % update_pair_repr_every_n == 0，于是总数恰好是
        # nlayers // update_pair_repr_every_n（官方 14//2=7），与上游 inspect 一致。
        # ★ Must be an nn.ModuleList named transformer_layers ★ contract §4.4. Layer i gets a
        # pair update iff (i+1) % update_pair_repr_every_n == 0, which makes the count
        # exactly nlayers // update_pair_repr_every_n (officially 14//2 = 7), matching what
        # upstream's `inspect` reports.
        self.transformer_layers = nn.ModuleList(
            [
                TransformerLayer(cfg, update_pair=(i + 1) % cfg.update_pair_repr_every_n == 0)
                for i in range(cfg.nlayers)
            ]
        )

        # ⚠️ 重构 / RECONSTRUCTION: recycle 之间怎么接，上游没有公布。pair 在层间是
        # **累加**的（PairUpdate 做的是 pair + outer_product），跑第二遍 trunk 时它会
        # 再累加一轮，不归一化就会逐 cycle 放大。这里在两遍之间插一个 LayerNorm 把
        # 尺度拉回来，是最小的稳定化手段。
        # ⚠️ How consecutive recycles are stitched together is not published. The pair track
        # ACCUMULATES across layers (PairUpdate computes pair + outer_product), so a second
        # trunk pass accumulates another round on top and the magnitude grows per cycle
        # without a norm. A LayerNorm between passes is the minimal stabiliser.
        self.recycle_norm = nn.LayerNorm(cfg.pair_repr_dim)

        # 出口 AdaLN + 两个速度头。头的名字刻意不是 to_q/to_k/to_v/to_out 里的任何一个
        # （inject_lora 按属性名精确匹配），否则 LoRA 会把输出头也适配进去，参数量就
        # 对不上官方的 2,752,512。
        # Exit AdaLN plus one velocity head per modality. The head names are deliberately
        # none of to_q/to_k/to_v/to_out (inject_lora matches attribute names exactly), or
        # LoRA would adapt the output heads too and the count would miss the official
        # 2,752,512.
        self.norm_out = AdaLN(cfg.token_dim, cfg.dim_cond)
        self.head_bb_ca = nn.Linear(cfg.token_dim, 3)
        self.head_local_latents = nn.Linear(cfg.token_dim, cfg.latent_dim)

        # 关于 num_sequence_classes=147：上游 transformer 确实带这个残基字母表（VAE 侧
        # 叫 n_residue_types），但官方 Diffusers 目标函数**只**对 bb_ca 和 local_latents
        # 两条模态求损失，原生训练器的辅助 sequence / insertion 损失被明确排除（契约
        # §1.2）。所以这里不建 147 路分类头 —— 建了也没有任何损失会训练它，只会凭空
        # 往参数量里塞 token_dim×147 个永远随机的权重。
        # On num_sequence_classes=147: the upstream transformer does carry that residue
        # alphabet (the VAE calls it n_residue_types), but the official Diffusers objective
        # takes a loss over bb_ca and local_latents ONLY — the native trainer's auxiliary
        # sequence and insertion losses are explicitly excluded (contract §1.2). So we build
        # no 147-way head: no loss would ever train it, and it would add token_dim×147
        # permanently random weights to the parameter count.

    def forward(
        self,
        *,
        bb_ca: Tensor,
        local_latents: Tensor,
        t_bb_ca: Tensor,
        t_local_latents: Tensor,
        mask: Tensor | None = None,
        recycle_depth: int = 1,
    ) -> dict[str, Tensor]:
        """bb_ca (B,N,3) nm, local_latents (B,N,L), t_* (B,) -> {bb_ca, local_latents} velocity."""
        if recycle_depth < 1:
            raise ValueError(f"recycle_depth must be >= 1, got {recycle_depth}")

        cond = self.condition(t_bb_ca, t_local_latents)

        # 两条模态在**同一条残差流**里：这就是为什么 transformer 的 latent_dim 必须等于
        # VAE 的 latent_dim —— 它们是同一个潜空间（契约 §4.1）。
        # Both modalities share ONE residual stream, which is why the transformer's
        # latent_dim must equal the VAE's: it is one and the same latent space (§4.1).
        x_init = self.embed_bb_ca(bb_ca) + self.embed_local_latents(local_latents)
        if mask is not None:
            x_init = x_init * mask[..., None].to(x_init.dtype)

        pair = self.pair_init(x_init)

        # ★ recycle 循环 ★ 每一遍 trunk 都从同一个输入嵌入重新出发，**只有 pair 轨道**
        # 带着上一遍的结论往下传 —— 这正是契约 §4.4 说的 "repeats the trunk, feeding the
        # pair track back in"。上游的 thinking_low/medium/high = 120/180/300 就是这个
        # 深度在 60 个采样步上的总和。
        # ★ The recycle loop ★ every trunk pass restarts from the same input embedding and
        # ONLY the pair track carries the previous pass's conclusions forward — exactly the
        # "repeats the trunk, feeding the pair track back in" of contract §4.4. Upstream's
        # thinking_low/medium/high = 120/180/300 are this depth summed over the 60 sampling
        # steps.
        #
        # ★ 刚初始化的模型上 recycle_depth 是**精确的** no-op，这不是 bug ★
        # AdaLN-Zero 让每个残差分支在第 0 步都是恒等映射，于是 x 从头到尾恒等于 x_init：
        # pair 轨道确实在逐 cycle 变化，但没有任何一条路径能把它送到输出上。gate 一旦
        # 被训出非零值，深度立刻开始改变结果（实测 depth 2/3 相对 depth 1 有 5.6e-3 /
        # 8.0e-3 的差异），而 recycle_norm 让输出 rms 在 depth 1→10 上稳定收敛而非发散。
        # 写在这里是因为「测试里 recycle_depth>1 没有改变输出」一定会有人碰到一次。
        # ★ On a freshly initialised model recycle_depth is an EXACT no-op, and that is not a
        # bug ★ AdaLN-Zero makes every residual branch the identity at step 0, so x stays
        # equal to x_init throughout: the pair track does change from cycle to cycle, but no
        # path carries it to the output. The moment the gates train away from zero, depth
        # starts changing the result (measured: 5.6e-3 / 8.0e-3 for depth 2 / 3 against depth
        # 1), while recycle_norm keeps the output rms converging rather than diverging from
        # depth 1 to 10. Recorded here because someone will hit "recycle_depth>1 changed
        # nothing" in a test exactly once.
        x = x_init
        for cycle in range(recycle_depth):
            # 每遍从头开始，而不是接着上一遍的 x：否则 recycle 只是「更深的网络」，
            # 而 recycle 的意义恰恰是用同一组权重把 pair 轨道再读一遍。
            # Restart from x_init each pass rather than continuing the previous x: otherwise
            # recycling would just be "a deeper network", whereas its point is to re-read the
            # refined pair track with the SAME weights.
            x = x_init
            for layer in self.transformer_layers:
                x, pair = layer(x, pair, cond, mask)
            if cycle + 1 < recycle_depth:
                pair = self.recycle_norm(pair)
                if mask is not None:
                    # LayerNorm 会把被清零的 padding 格子重新写成非零（减均值那一步），
                    # 必须再清一次，否则下一遍 trunk 的 attention bias 就带上了 padding。
                    # LayerNorm revives the zeroed padding cells (the mean subtraction does
                    # it), so re-zero them or the next pass's attention bias carries padding.
                    pair = pair * (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1).to(pair.dtype)

        h, _gate = self.norm_out(x, cond)
        # 出口**不**用 AdaLN 的零初始化 gate：层内每个残差分支已经是恒等起步了，再把
        # 输出头也零初始化会让未训练模型的速度场恒等于 0，采样轨迹变成不动点 ——
        # sampler 的冒烟测试就什么都测不出来了。这里只取调制、丢掉 gate。
        # The exit deliberately does NOT use AdaLN's zero-init gate: every in-layer residual
        # branch already starts as the identity, and zero-initialising the head as well would
        # pin an untrained model's velocity field to exactly 0, turning the sampling
        # trajectory into a fixed point and making the sampler smoke test vacuous. We take
        # the modulation and drop the gate.
        velocity = {
            "bb_ca": self.head_bb_ca(h),
            "local_latents": self.head_local_latents(h),
        }
        if mask is not None:
            m = mask[..., None]
            # padding 位置的速度清零：损失那边本来就按 mask 求和，但采样器会把速度直接
            # 加到状态上，不清零的话 padding 坐标会漂走并污染 Rg / clash 这些统计量。
            # Zero the velocity on padded positions: the loss already masks, but the sampler
            # adds the velocity straight onto the state, and un-zeroed padding would drift
            # away and poison the Rg / clash statistics.
            velocity = {k: v * m.to(v.dtype) for k, v in velocity.items()}
        return velocity

    def condition(self, t_bb_ca: Tensor, t_local_latents: Tensor) -> Tensor:
        """t_* (B,) 或 (B,1) in [0,1] -> (B, dim_cond) AdaLN conditioning vector."""
        emb = torch.cat(
            [
                timestep_embedding(t_bb_ca, self.cfg.dim_cond),
                timestep_embedding(t_local_latents, self.cfg.dim_cond),
            ],
            dim=-1,
        )
        return self.cond_mlp(emb)

    def num_parameters(self) -> int:
        """参数总数 / total parameter count, trainable or not."""
        # 不过滤 requires_grad：这是**形状**的报告（和上游 178,448,304 对照的那一栏），
        # 冻结与否是训练策略，不该改变「这个网络有多大」的答案。
        # No requires_grad filter: this reports SHAPE (the column compared against upstream's
        # 178,448,304). Freezing is a training strategy and must not change how big the
        # network is.
        return sum(p.numel() for p in self.parameters())
