"""
test_transformer —— 主干与那条逐字复现的模块路径 / the trunk and its verbatim module path
===========================================================================================

这是什么 / What this is
------------------------
契约 §5 对 ``test_transformer.py`` 点名的三条：**模块路径逐字等于
``transformer_layers.0.mhba.mha.to_q``**、forward 的形状、``recycle_depth>1`` 能跑。
路径那条是整份契约里最重要的一条字符串断言，所以它排在最前面，并且四个官方 LoRA
目标在**每一层**上都查一遍。
The three things contract §5 names: the module path matching
``transformer_layers.0.mhba.mha.to_q`` verbatim, the forward shapes, and
``recycle_depth>1`` running. The path assertion is the single most important string
in the contract, so it comes first and is checked for all four official targets on
every layer.

复现了哪条上游事实 / Which upstream fact this covers
----------------------------------------------------
契约 §1 的逐层注意力模块路径（Diffusers 命名）::

    transformer_layers.{N}.mhba.mha.to_q      [768,768]   ← LoRA 目标 / target
    transformer_layers.{N}.mhba.mha.to_k      [768,768]   ← LoRA 目标 / target
    transformer_layers.{N}.mhba.mha.to_v      [768,768]   ← LoRA 目标 / target
    transformer_layers.{N}.mhba.mha.to_out    [768,768]   ← LoRA 目标 / target
    transformer_layers.{N}.mhba.mha.to_g      [768,768]   ← **不是**目标 / NOT a target
    transformer_layers.{N}.mhba.mha.to_bias   [12,384]    ← **不是**目标 / NOT a target

★ 为什么一条字符串值得一个测试 ★ 官方 Diffusers 配方的 target_modules 是
``["to_q","to_k","to_v","to_out"]``，原生路径则是 ``["to_qkv","to_out_node"]``，
两者**不可互换**；用错的那一套会匹配到**零个**模块，而 PEFT **不报错** ——
训练照跑，LoRA 什么都学不到（契约 §1）。重命名这条路径上的任何一级都会复现那个
静默失败，所以它被钉在这里。
★ Why one string deserves a test ★ the Diffusers target list and the native one are
not interchangeable; the wrong set matches ZERO modules and PEFT does not raise, so
training runs and the adapter learns nothing. Renaming any level of this path
reproduces that silent failure.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本文件用 ``tiny()``（契约 §5），测的是结构与不变量。本复现**不加载**官方 435M 权重，
参数量也**不**与上游逐位一致 —— 只有契约 §1.1 的两条恒等式是精确的。
This file uses tiny() and asserts structure and invariants. The reproduction does not
load the official 435M weights; only the two §1.1 identities are exact.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from rfd4lab.model.attention import MHBA, AdaLN
from rfd4lab.model.config import TransformerConfig, tiny
from rfd4lab.model.transformer import (
    RelativePositionPair,
    RFD4ProteinaTransformer,
    TransformerLayer,
)

CFG: TransformerConfig = tiny().transformer
BATCH, TOKENS, REAL = 2, 9, 6

#: 官方 Diffusers 路径的 LoRA target_modules（契约 §1）。原生路径是
#: ("to_qkv", "to_out_node")，和这一套不可互换 —— 见模块头。
#: The official Diffusers-path target_modules (contract §1); the native path uses a
#: different, non-interchangeable set.
DIFFUSERS_TARGETS = ("to_q", "to_k", "to_v", "to_out")


def _model() -> RFD4ProteinaTransformer:
    """按 tiny() 建一次主干 / build one trunk at tiny() dims, seeded for reproducibility."""
    torch.manual_seed(0)
    return RFD4ProteinaTransformer(CFG)


def _batch(tokens: int = TOKENS) -> dict[str, Tensor]:
    """一个 forward 批次 / one forward batch: bb_ca in nm, latents, and two modality times."""
    torch.manual_seed(1)
    return {
        # bb_ca 是 **纳米**，不是埃（契约 §4.8）。量级 O(1) 就是 nm 下的主链尺度。
        # bb_ca is in NANOMETRES, not ångström (contract §4.8); O(1) is the nm scale.
        "bb_ca": torch.randn(BATCH, tokens, 3),
        "local_latents": torch.randn(BATCH, tokens, CFG.latent_dim),
        "t_bb_ca": torch.rand(BATCH),
        "t_local_latents": torch.rand(BATCH),
    }


# =============================================================================
# ★ 那条路径 / THE module path ★
# =============================================================================


def test_the_literal_upstream_module_path_is_present() -> None:
    """★ 契约 §5 点名 ★ "transformer_layers.0.mhba.mha.to_q" 必须在 named_modules() 里."""
    paths = {name for name, _ in _model().named_modules()}
    # 逐字比对，不做任何字符串拼接 —— 契约要求的就是这个字面量本身。
    # Compared as a literal, with no f-string assembly: the contract names this exact text.
    assert "transformer_layers.0.mhba.mha.to_q" in paths


def test_every_layer_exposes_all_four_official_lora_targets() -> None:
    """每一层的四个官方目标都在 / all four Diffusers targets exist on every layer."""
    model = _model()
    paths = {name for name, _ in model.named_modules()}
    for layer in range(CFG.nlayers):
        for target in DIFFUSERS_TARGETS:
            assert f"transformer_layers.{layer}.mhba.mha.{target}" in paths
    # 官方配方的可训练参数量 2,752,512 = nlayers × 4 个目标 × 2 个 LoRA 矩阵 ×
    # token_dim × r（契约 §1.1 的第二条恒等式）。「4 个目标 × nlayers 层」这个计数
    # 正是那条恒等式的结构前提，所以在这里数一遍。
    # The official 2,752,512 trainable count is nlayers x 4 targets x 2 LoRA matrices x
    # token_dim x r (contract §1.1). The "4 targets per layer" count is the structural
    # premise of that identity, so it is counted here.
    matched = [p for p in paths if p.endswith(DIFFUSERS_TARGETS) and ".mhba.mha." in p]
    assert len(matched) == 4 * CFG.nlayers


def test_the_gate_and_pair_bias_are_present_but_are_not_lora_targets() -> None:
    """to_g 与 to_bias 在路径上，但不在官方目标里 / present, deliberately NOT adapted."""
    paths = {name for name, _ in _model().named_modules()}
    assert "transformer_layers.0.mhba.mha.to_g" in paths
    assert "transformer_layers.0.mhba.mha.to_bias" in paths
    # 契约 §1 明确把这两个排除在 target_modules 之外。如果它们被当成目标，LoRA 的
    # 可训练参数量立刻对不上官方的 2,752,512 —— 而且 to_bias 是 [12,384]，和四个
    # [768,768] 目标根本不同形。
    # Contract §1 excludes both from target_modules. Adapting them would break the
    # official 2,752,512 figure outright — and to_bias is [12,384], a different shape
    # from the four [768,768] targets entirely.
    assert "to_g" not in DIFFUSERS_TARGETS
    assert "to_bias" not in DIFFUSERS_TARGETS


def test_the_native_path_target_names_match_nothing_here() -> None:
    """原生名字在 Diffusers 路径上匹配到零个模块 / the documented silent-no-op, reproduced."""
    attribute_names = {name.rsplit(".", 1)[-1] for name, _ in _model().named_modules()}
    # ★ 这就是上游最危险的脚印 ★ 原生路径的 LoRA 目标是 ("to_qkv", "to_out_node")，
    # 在 Diffusers 命名的模型上**一个都匹配不到**，而 PEFT 不报错（契约 §1）。
    # 这里把「匹配到零个」这件事本身断言出来；``lora.inject_lora(strict=True)`` 负责
    # 把它从静默变成异常，那条由 test_lora.py 覆盖。
    # ★ Upstream's most dangerous footgun ★ the native targets match nothing on a
    # Diffusers-named model and PEFT stays silent. The zero-match is asserted here;
    # turning it into an exception is inject_lora(strict=True)'s job, covered elsewhere.
    assert "to_qkv" not in attribute_names
    assert "to_out_node" not in attribute_names


def test_transformer_layers_is_a_module_list() -> None:
    """属性必须叫 transformer_layers 且是 ModuleList / the exact attribute name and type."""
    model = _model()
    # nn.ModuleList 才会让 named_modules() 吐出 "transformer_layers.0."、
    # "transformer_layers.1." 这样的数字索引。换成 nn.Sequential 路径还对，换成普通
    # list 则整个子树从 named_modules() 里消失 —— 参数也不会被 optimizer 看到。
    # Only an nn.ModuleList gives named_modules() the numeric "transformer_layers.0."
    # spelling. A plain Python list would drop the whole subtree from named_modules()
    # and hide its parameters from the optimizer.
    assert isinstance(model.transformer_layers, torch.nn.ModuleList)
    assert len(model.transformer_layers) == CFG.nlayers
    assert isinstance(model.transformer_layers[0].mhba, MHBA)


# =============================================================================
# forward 形状 / the forward contract
# =============================================================================


def test_forward_returns_one_velocity_per_modality() -> None:
    """-> {"bb_ca": (B,N,3), "local_latents": (B,N,L)} / the §4.4 forward contract."""
    velocity = _model()(**_batch())
    assert set(velocity) == {"bb_ca", "local_latents"}
    assert velocity["bb_ca"].shape == (BATCH, TOKENS, 3)
    assert velocity["local_latents"].shape == (BATCH, TOKENS, CFG.latent_dim)
    assert all(bool(torch.isfinite(v).all()) for v in velocity.values())


def test_an_untrained_velocity_field_is_not_identically_zero() -> None:
    """未训练模型也要输出非零速度 / an untrained field must still move the state."""
    with torch.no_grad():
        velocity = _model()(**_batch())
    # ★ 为什么出口 AdaLN 刻意不用零初始化的 gate ★ 层内每个残差分支已经是恒等起步，
    # 如果输出头也零初始化，未训练模型的速度场会恒等于 0，采样轨迹变成不动点，
    # sampler 的冒烟测试就什么都测不出来了。
    # ★ Why the exit AdaLN deliberately drops its zero-init gate ★ with the head zeroed
    # too, an untrained velocity field would be exactly 0, the sampling trajectory would
    # be a fixed point, and the sampler smoke test would be vacuous.
    assert float(velocity["bb_ca"].abs().max()) > 1e-3
    assert float(velocity["local_latents"].abs().max()) > 1e-3


def test_forward_accepts_a_range_of_lengths() -> None:
    """长度不是编译期常量 / N is a runtime dimension; no absolute positional table to outgrow."""
    model = _model()
    for tokens in (1, 5, 32):
        velocity = model(**_batch(tokens))
        assert velocity["bb_ca"].shape == (BATCH, tokens, 3)
    # 没有绝对位置嵌入：位置只经 pair 轨道的相对编码进入网络，所以任意长度都合法 ——
    # crop 之后「第 17 号残基」这个绝对编号本来也没有意义。
    # There is no absolute positional embedding: position enters only through the pair
    # track's relative encoding, so any length is legal — and after cropping, an absolute
    # residue index carries no meaning anyway.
    assert not any("pos_embed" in name for name, _ in model.named_parameters())


def test_condition_collapses_two_modality_times_into_one_vector() -> None:
    """两条模态的时间合成一个 (B, dim_cond) 条件 / two independent times, one conditioning vector."""
    model = _model()
    times = torch.rand(BATCH)
    assert model.condition(times, times).shape == (BATCH, CFG.dim_cond)
    # 拼接而不是相加：相加会让 (t_bb_ca, t_local_latents) 和它的交换变成同一个条件，
    # 而两条模态的噪声水平并不对称（一条走 "1/t"/k=16，另一条走 "tan"/k=4）。
    # Concatenation, not addition: adding would make the pair and its swap the same
    # condition, and the two modalities' noise levels are not interchangeable.
    first = model.condition(torch.zeros(BATCH), torch.ones(BATCH))
    swapped = model.condition(torch.ones(BATCH), torch.zeros(BATCH))
    assert not torch.allclose(first, swapped, atol=1e-5)


# =============================================================================
# mask / padding
# =============================================================================


def test_mask_zeroes_the_velocity_on_padded_tokens() -> None:
    """padding 位置的速度为零 / padded velocities are exactly zero, both modalities."""
    mask = torch.ones(BATCH, TOKENS, dtype=torch.bool)
    mask[:, REAL:] = False
    velocity = _model()(**_batch(), mask=mask)
    # 损失那边本来就按 mask 求和，但采样器会把速度**直接加到状态上** —— 不清零的话
    # padding 坐标会漂走，并污染 Rg / clash 这些按整条链算的统计量。
    # The loss masks already, but the sampler adds the velocity straight onto the state;
    # un-zeroed padding drifts away and poisons whole-chain statistics like Rg and clashes.
    for value in velocity.values():
        assert torch.equal(value[:, REAL:], torch.zeros_like(value[:, REAL:]))


def test_masking_is_equivalent_to_cropping() -> None:
    """mask 掉尾部 == 直接用短序列 / a masked run equals the same run on a cropped batch."""
    model = _model()
    batch = _batch()
    mask = torch.ones(BATCH, TOKENS, dtype=torch.bool)
    mask[:, REAL:] = False

    with torch.no_grad():
        masked = model(**batch, mask=mask)
        cropped = model(
            bb_ca=batch["bb_ca"][:, :REAL],
            local_latents=batch["local_latents"][:, :REAL],
            t_bb_ca=batch["t_bb_ca"],
            t_local_latents=batch["t_local_latents"],
        )
    # ★ 这是整条 padding 链路的端到端检验 ★ 注意力的 key mask、每层出口的清零、
    # pair 轨道的 i/j 双向清零、recycle 之间 LayerNorm 之后的再清零 —— 任何一处漏掉，
    # 这条断言都会失败。batch 里混长度是训练的常态，所以这条必须成立。
    # ★ The end-to-end check of the whole padding path ★ the attention key mask, the
    # per-layer exit zeroing, the pair track's two-axis zeroing and the re-zero after the
    # inter-recycle LayerNorm: miss any one and this assertion fails. Mixed lengths in a
    # batch are the training norm, so it has to hold.
    for key in masked:
        assert torch.allclose(masked[key][:, :REAL], cropped[key], atol=1e-6)


# =============================================================================
# recycle / the thinking budget
# =============================================================================


def test_recycle_depth_greater_than_one_runs() -> None:
    """★ 契约 §5 点名 ★ recycle_depth>1 跑得通且形状不变 / deeper recycling still returns shapes."""
    model = _model()
    batch = _batch()
    for depth in (1, 2, 5):
        velocity = model(**batch, recycle_depth=depth)
        assert velocity["bb_ca"].shape == (BATCH, TOKENS, 3)
        assert bool(torch.isfinite(velocity["bb_ca"]).all())


def test_recycle_depth_is_an_exact_no_op_on_a_freshly_initialised_model() -> None:
    """刚初始化时 recycle 是精确 no-op —— 这不是 bug / documented in transformer.py, not a bug."""
    model = _model()
    batch = _batch()
    with torch.no_grad():
        once = model(**batch, recycle_depth=1)
        thrice = model(**batch, recycle_depth=3)
    # ★ 「测试里 recycle_depth>1 没有改变输出」一定会有人碰到一次 ★ AdaLN-Zero 让每个
    # 残差分支在第 0 步都是恒等映射，于是 x 恒等于 x_init：pair 轨道确实在逐 cycle 变化,
    # 但没有任何一条路径能把它送到输出上。下一条测试证明 gate 一旦非零，深度立刻起作用。
    # ★ Someone will hit "recycle_depth>1 changed nothing" exactly once ★ AdaLN-Zero makes
    # every branch the identity at init, so x stays equal to x_init: the pair track does
    # change per cycle but nothing carries it to the output. The next test shows that the
    # moment the gates are non-zero, depth matters.
    for key in once:
        assert torch.equal(once[key], thrice[key])


def test_recycle_depth_changes_the_output_once_the_gates_are_trained() -> None:
    """gate 非零后 recycle 深度立刻改变结果 / depth becomes the thinking budget it is meant to be."""
    model = _model()
    batch = _batch()
    torch.manual_seed(11)
    with torch.no_grad():
        # 模拟「训练过一会儿」：把每个 AdaLN 的条件投影从零挪开，残差分支不再是恒等。
        # Simulate "a little training": move every AdaLN projection off zero so the
        # residual branches stop being the identity.
        for module in model.modules():
            if isinstance(module, AdaLN):
                module.to_cond.weight.normal_(0.0, 0.02)
                module.to_cond.bias.normal_(0.0, 0.02)
        once = model(**batch, recycle_depth=1)
        twice = model(**batch, recycle_depth=2)
    # 上游的 recycle_strategy 档位 thinking_low=120 / medium=180 / high=300 就是这个
    # 深度在 60 个采样步上的总和（契约 §4.4）。如果深度不改变输出，那三个档位就只是
    # 在白烧算力。
    # Upstream's thinking_low=120 / medium=180 / high=300 are this depth summed over the
    # 60 sampling steps (contract §4.4). If depth changed nothing, those tiers would be
    # burning compute for free.
    assert any(not torch.allclose(once[k], twice[k], atol=1e-5) for k in once)


def test_recycle_depth_must_be_at_least_one() -> None:
    """recycle_depth < 1 报错 / zero recycling is a caller bug, not a fast path."""
    with pytest.raises(ValueError):
        _model()(**_batch(), recycle_depth=0)


# =============================================================================
# 结构 / structure
# =============================================================================


def test_the_pair_track_refreshes_every_n_layers() -> None:
    """带 pair 更新的层数 == nlayers // update_pair_repr_every_n / the §1 cadence."""
    model = _model()
    with_update = [layer for layer in model.transformer_layers if layer.pair_update is not None]
    # 官方 14 // 2 = 7，正是上游 inspect 打印的数字（契约 §1）；tiny() 是 4 // 2 = 2。
    # pair 更新是 O(N²) 的，把它从「每层」降到「每 2 层」直接砍掉一半长序列开销。
    # Officially 14 // 2 = 7, exactly what upstream's inspect prints; tiny() gives 2. The
    # update is O(N^2), so halving its cadence halves the long-sequence cost.
    assert len(with_update) == CFG.nlayers // CFG.update_pair_repr_every_n
    # 第 i 层带更新 ⟺ (i+1) % n == 0，所以最后一层总是带的。
    # Layer i carries an update iff (i+1) % n == 0, so the last layer always does.
    expected = [(i + 1) % CFG.update_pair_repr_every_n == 0 for i in range(CFG.nlayers)]
    assert [layer.pair_update is not None for layer in model.transformer_layers] == expected


def test_a_single_layer_passes_the_pair_through_when_it_has_no_update() -> None:
    """不带 pair 更新的层原样传回 pair / a non-updating layer returns the pair untouched."""
    torch.manual_seed(12)
    layer = TransformerLayer(CFG, update_pair=False)
    x = torch.randn(BATCH, TOKENS, CFG.token_dim)
    pair = torch.randn(BATCH, TOKENS, TOKENS, CFG.pair_repr_dim)
    cond = torch.randn(BATCH, CFG.dim_cond)
    out_x, out_pair = layer(x, pair, cond, None)
    assert out_x.shape == x.shape
    # 原样传回（是同一个对象），所以中间层不会悄悄复制一份 (B,N,N,P) 的大张量。
    # Returned as-is (the same object), so an intermediate layer never silently copies a
    # (B,N,N,P) tensor.
    assert out_pair is pair


def test_there_is_no_147_way_sequence_head() -> None:
    """不建 147 路残基分类头 / the alphabet exists, the head deliberately does not."""
    model = _model()
    assert CFG.num_sequence_classes == 147
    # 上游 transformer 确实带这个字母表，但官方 Diffusers 目标函数**只**对 bb_ca 和
    # local_latents 求损失 —— 原生训练器的辅助 sequence / insertion 损失被明确排除
    # （契约 §1.2）。建了头也没有任何损失会训练它，只会凭空塞进永远随机的权重。
    # The upstream transformer carries the alphabet, but the official objective takes a
    # loss over bb_ca and local_latents ONLY; a 147-way head would never be trained and
    # would only add permanently random parameters.
    assert not any(147 in tuple(p.shape) for p in model.parameters())


def test_num_parameters_reports_shape_not_training_strategy() -> None:
    """num_parameters() 不过滤 requires_grad / freezing must not change how big the net is."""
    model = _model()
    total = model.num_parameters()
    assert total == sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    # 冻结是训练策略，不该改变「这个网络有多大」这个答案 —— 和上游 178,448,304 对照的
    # 是**形状**那一栏。可训练参数量由 lora.LoRAReport 负责报告。
    # Freezing is a training strategy and must not change the size answer: the column
    # compared against upstream's 178,448,304 is a SHAPE. Trainable counts belong to
    # lora.LoRAReport.
    assert model.num_parameters() == total


# =============================================================================
# 梯度 / gradients
# =============================================================================


def test_backward_reaches_the_heads_and_the_input_embeddings() -> None:
    """反向能走到出口头和输入嵌入 / the graph is connected end to end."""
    model = _model()
    velocity = model(**_batch())
    loss = velocity["bb_ca"].square().mean() + velocity["local_latents"].square().mean()
    loss.backward()
    # 只查这四个张量，不查全部参数：AdaLN-Zero 让层内分支在第 0 步的梯度**精确为零**
    # （gate=0 乘出去了），那是设计，不是断链。出口头和输入嵌入在任何初始化下都必须有
    # 非零梯度，否则网络根本训不动。
    # Only these four tensors, not every parameter: AdaLN-Zero makes the in-layer branch
    # gradients exactly zero at step 0 (the gate multiplies them out) — by design, not a
    # broken graph. The heads and the input embeddings must carry gradient under any
    # initialisation, or nothing can train.
    for parameter in (
        model.head_bb_ca.weight,
        model.head_local_latents.weight,
        model.embed_bb_ca.weight,
        model.embed_local_latents.weight,
    ):
        assert parameter.grad is not None
        assert float(parameter.grad.abs().sum()) > 0.0


# =============================================================================
# pair 轨道的初值 / where the pair track starts
# =============================================================================


def test_relative_position_buckets_depend_only_on_the_offset() -> None:
    """同一个 j-i 给同一份嵌入，方向有区别 / the bucket is the offset, and it is signed."""
    torch.manual_seed(13)
    relative = RelativePositionPair(CFG.pair_repr_dim)
    pair = relative(torch.randn(1, 6, CFG.token_dim))
    assert pair.shape == (1, 6, 6, CFG.pair_repr_dim)
    # 沿链平移同一个偏移量 => 同一个桶。这正是蛋白质主干该有的归纳偏置：重要的是链上
    # 距离 |i-j|，不是绝对序号。
    # The same offset anywhere along the chain means the same bucket — the right inductive
    # bias for a backbone, where along-chain separation matters and the index does not.
    assert torch.equal(pair[0, 0, 1], pair[0, 3, 4])
    # 但方向要区分：i→j 和 j→i 不是同一件事。
    # Direction still matters: i->j is not j->i.
    assert not torch.equal(pair[0, 0, 1], pair[0, 1, 0])


def test_relative_position_clamps_instead_of_wrapping() -> None:
    """超过截断半径就饱和，不取模 / far-apart residues saturate; modulo would alias them."""
    relative = RelativePositionPair(CFG.pair_repr_dim, max_relative=4)
    pair = relative(torch.randn(1, 12, CFG.token_dim))
    # 取模会让 |i-j|=5 和 |i-j|=1 撞进同一个桶，等于告诉网络链上隔很远的两个残基是邻居。
    # 夹断则让它们共享「很远」这个饱和桶 —— 信息量低，但方向是对的。
    # Modulo would collide |i-j|=5 with |i-j|=1 and claim two distant residues are
    # neighbours. Clamping makes them share a "far" bucket instead: less information,
    # but the right sign.
    assert torch.equal(pair[0, 0, 5], pair[0, 0, 9])
    assert not torch.equal(pair[0, 0, 1], pair[0, 0, 5])


def test_relative_position_hands_out_a_broadcast_view() -> None:
    """按 batch 展开但不复制显存 / expanded, not copied: (B,N,N,P) is real memory at N=1024."""
    relative = RelativePositionPair(CFG.pair_repr_dim)
    pair = relative(torch.randn(4, 7, CFG.token_dim))
    assert pair.shape == (4, 7, 7, CFG.pair_repr_dim)
    # expand 的标志是 batch 维 stride 为 0。pair 初值与 batch 无关，而下游 PairUpdate 做
    # 的是 `pair = pair + ...`（产出新张量），所以只读视图是安全的。
    # A zero stride on the batch axis is the signature of expand. The initial pair is
    # batch-independent and PairUpdate materialises a fresh tensor, so the view is safe.
    assert pair.stride(0) == 0
