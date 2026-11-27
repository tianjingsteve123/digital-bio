"""
tests/test_lora.py —— LoRA 的头条复现测试 / the headline LoRA reproduction tests
==================================================================================

这个文件测什么 / What this file asserts
---------------------------------------
契约 §5 把本文件列为「★ 头条测试 ★」，因为它钉死的是整个复现里**唯一能逐位核对**
的两条恒等式之一，外加上游那个最贵的坑:

    1. 在 tiny() 的 transformer 上注入 DIFFUSERS_LORA_TARGETS → 命中 4 × nlayers 个模块
    2. 注入 NATIVE_LORA_TARGETS → 命中 **0** 个，且 strict=True 时**抛异常**
    3. count_lora_parameters(14, 768, 32, 4) == 2,752,512   ← 官方公布值（契约 §1.1）
    4. 刚注入的适配器在 forward 上是**精确**的恒等（torch.equal，不是 allclose）
    5. attention_backend_guard 只放行 "torch"，别的一律抛

Contract §5 marks this file as the headline test set: it pins one of only two
bit-checkable identities in the whole reproduction, plus upstream's most expensive
footgun — the wrong `target_modules` matching ZERO modules while PEFT stays silent.

为什么第 2 条值这么多笔墨 / Why item 2 earns this much ink
----------------------------------------------------------
Diffusers 转换把融合的 ``to_qkv`` 拆成了 ``to_q``/``to_k``/``to_v``，``to_out_node``
改名成 ``to_out``。名字用错 → 命中 0 个 → **PEFT 不抛异常**：训练照跑、loss 照打印、
显存照吃，几小时后学到的东西精确等于零。本文件同时测两件事：命中 0 这个**事实**
（strict=False 时如实复现），以及我们**拒绝**让它静默通过（strict=True 时抛）。
The Diffusers conversion split the fused ``to_qkv`` and renamed ``to_out_node``. The
wrong set matches zero modules and PEFT does not raise. We assert both the fact
(strict=False reproduces the silent no-op) and the refusal (strict=True raises).

运行 / How to run
------------------
    python -m pytest tests/test_lora.py

CPU only，无网络，全文件 1-2 秒 / CPU only, no network, a second or two end to end.
"""

from __future__ import annotations

import re

import pytest
import torch
from torch import Tensor, nn

from rfd4lab.constants import (
    DIFFUSERS_LORA_TARGETS,
    NATIVE_LORA_TARGETS,
    OFFICIAL_LORA,
    official_lora_param_count,
)
from rfd4lab.model.attention import MHBA, AdaLN
from rfd4lab.model.config import TransformerConfig, tiny
from rfd4lab.model.lora import (
    LoRALinear,
    LoRAReport,
    attention_backend_guard,
    count_lora_parameters,
    inject_lora,
)
from rfd4lab.model.transformer import RFD4ProteinaTransformer

# 官方公布的可训练参数量（契约 §1）。写成字面量而不是调用被测函数算出来，
# 否则公式写错时测试会跟着一起错 —— 这一行是独立的第二份事实。
# The official trainable-parameter figure (contract §1). Spelled as a literal rather than
# derived from the function under test: a wrong formula would otherwise move the expected
# value with it. This line is an independent second copy of the fact.
OFFICIAL_LORA_PARAMS = 2_752_512

# 官方全模型参数量（契约 §1），只用来核对 0.63% 这个占比口径。
# The official total (contract §1), used only to check the 0.63% ratio.
OFFICIAL_TOTAL_PARAMS = 435_600_856


# =============================================================================
# 夹具与小工具 / fixtures and helpers
# =============================================================================


@pytest.fixture
def cfg() -> TransformerConfig:
    """tiny() 的 transformer 配置 / the CPU preset's transformer config (contract §4.1)."""
    return tiny().transformer


@pytest.fixture
def trunk(cfg: TransformerConfig) -> RFD4ProteinaTransformer:
    """每个测试拿一棵全新的 trunk / a fresh trunk per test: inject_lora mutates in place."""
    # function 作用域不是偷懒：inject_lora 是**原地**替换子模块的，共享一个实例会让
    # 测试之间互相污染（第二次注入会撞上已经被包过的 LoRALinear）。
    # Function scope is deliberate: inject_lora swaps children IN PLACE, so a shared
    # instance would leak between tests (a second injection would meet already-wrapped
    # LoRALinear modules).
    torch.manual_seed(0)
    return RFD4ProteinaTransformer(cfg).eval()


def _trunk_batch(cfg: TransformerConfig, *, batch: int = 2, n: int = 9) -> dict[str, Tensor]:
    """一批确定性的 trunk 输入 / one deterministic trunk batch; -> forward's kwargs."""
    gen = torch.Generator().manual_seed(1234)
    mask = torch.ones(batch, n, dtype=torch.bool)
    # 留几个 padding：真实训练永远是 padded 的，恒等性必须在 mask 存在时也成立。
    # Leave some padding: real batches are always padded, and the no-op must hold there too.
    mask[1, -3:] = False
    return {
        "bb_ca": torch.randn(batch, n, 3, generator=gen),
        "local_latents": torch.randn(batch, n, cfg.latent_dim, generator=gen),
        "t_bb_ca": torch.rand(batch, generator=gen),
        "t_local_latents": torch.rand(batch, generator=gen),
        "mask": mask,
    }


def _wake_adaln_gates(module: nn.Module, *, std: float = 0.05) -> None:
    """把 AdaLN-Zero 的 gate training 掉 / give AdaLN-Zero non-zero gates; mutates in place."""
    # ★ 没有这一步，trunk 级别的恒等性测试是**空测试** ★
    # AdaLN-Zero 把 to_cond 的 weight/bias 都清零，于是每条残差分支在初始化时 gate=0，
    # x 从头到尾恒等于 x_init：attention 里改什么都传不到输出上。那样「注入 LoRA 后
    # 输出没变」就不是在证明适配器是恒等的，只是在证明 attention 根本没被用到。
    # ★ Without this the trunk-level no-op test would be VACUOUS ★ AdaLN-Zero zeroes
    # to_cond, so every residual branch starts with gate=0 and x stays equal to x_init:
    # nothing inside attention can reach the output. "The output did not change" would
    # then prove the attention path is dead, not that the adapter is an identity.
    with torch.no_grad():
        for child in module.modules():
            if isinstance(child, AdaLN):
                nn.init.normal_(child.to_cond.weight, std=std)
                nn.init.normal_(child.to_cond.bias, std=std)


class _NativeAttention(nn.Module):
    """只有原生拼写的玩具模块 / a toy module carrying ONLY the native rfproteina spelling."""

    def __init__(self, dim: int = 8) -> None:
        """建一个融合 qkv 的原生风格注意力壳 / build a native-style fused-qkv shell."""
        super().__init__()
        # 原生路径是**融合的** to_qkv（一次投影出 q/k/v）加 to_out_node —— 契约 §1。
        # Diffusers 转换正是把这两个名字改掉的那一步。
        # The native path has a FUSED to_qkv (one projection for q/k/v) plus to_out_node
        # (contract §1). Renaming exactly these two is what the Diffusers conversion did.
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.to_out_node = nn.Linear(dim, dim, bias=False)


# =============================================================================
# 1. target_modules —— 两套名字不能混用 / the two target sets are not interchangeable
# =============================================================================


def test_diffusers_targets_match_four_modules_per_layer(
    trunk: RFD4ProteinaTransformer, cfg: TransformerConfig
) -> None:
    """★ Diffusers 目标名命中 4 × nlayers 个模块 / matches exactly 4*nlayers modules ★"""
    report = inject_lora(trunk, targets=DIFFUSERS_LORA_TARGETS)

    # 4 个目标 × 每层一套。tiny() 是 4 层 → 16 个；官方是 14 层 → 56 个。
    # Four targets, one set per layer: 4 layers -> 16 here, 14 layers -> 56 upstream.
    assert len(report.matched) == 4 * cfg.nlayers
    assert len(report.matched) == len(set(report.matched)), "同一个模块不能被包两次"

    # ★ 路径必须逐字等于上游的 transformer_layers.{N}.mhba.mha.to_* ★（契约 §1）
    # 这不是风格问题：LoRA 按**属性名**匹配，名字一改官方配方就命中不到。
    # ★ The paths must read exactly as upstream's transformer_layers.{N}.mhba.mha.to_* ★
    # Not a style point: LoRA matches by ATTRIBUTE NAME, so a rename breaks the recipe.
    path_re = re.compile(r"^transformer_layers\.(\d+)\.mhba\.mha\.(to_q|to_k|to_v|to_out)$")
    by_layer: dict[str, set[str]] = {}
    for path in report.matched:
        hit = path_re.match(path)
        assert hit is not None, f"unexpected LoRA path: {path}"
        by_layer.setdefault(hit.group(1), set()).add(hit.group(2))

    assert sorted(by_layer, key=int) == [str(i) for i in range(cfg.nlayers)]
    assert all(names == set(DIFFUSERS_LORA_TARGETS) for names in by_layer.values())

    # 被包住的确实换成了 LoRALinear；LoRALinear **不是** nn.Linear 的子类，
    # 所以这两个断言合起来能区分「包过」和「没包」。
    # The matched children are now LoRALinear, which is NOT an nn.Linear subclass, so the
    # two assertions together really do separate "wrapped" from "untouched".
    mha = trunk.transformer_layers[0].mhba.mha
    assert all(isinstance(getattr(mha, name), LoRALinear) for name in DIFFUSERS_LORA_TARGETS)

    # ★ to_g（门控）和 to_bias（pair→head 偏置）明确**不是** LoRA 目标（契约 §1）★
    # 把它们也适配进去，参数量就对不上官方的 2,752,512 了。
    # ★ to_g (the gate) and to_bias (pair->head) are explicitly NOT targets (contract §1) ★
    # Adapting them too would break the official 2,752,512.
    assert isinstance(mha.to_g, nn.Linear) and not isinstance(mha.to_g, LoRALinear)
    assert isinstance(mha.to_bias, nn.Linear) and not isinstance(mha.to_bias, LoRALinear)


def test_diffusers_injection_trainable_count_follows_the_official_formula(
    trunk: RFD4ProteinaTransformer, cfg: TransformerConfig
) -> None:
    """注入后的可训练数 == 官方公式代入 tiny() / the same formula, evaluated at tiny()'s dims."""
    report = inject_lora(trunk, targets=DIFFUSERS_LORA_TARGETS, r=32, alpha=64.0)

    # 同一条公式，换一组维度：nlayers × n_targets × 2 × token_dim × r。
    # 这是把「官方那个 2,752,512」和「本仓库真正建出来的张量」接起来的那根线 ——
    # 公式对、实现也对，而不是只有公式对。
    # The same formula at different dims. This is the wire connecting the official
    # 2,752,512 to the tensors this repo actually allocates: the formula AND the
    # implementation, not just the formula.
    expected = count_lora_parameters(cfg.nlayers, cfg.token_dim, 32, len(DIFFUSERS_LORA_TARGETS))
    assert report.trainable == expected
    assert report.trainable == cfg.nlayers * 4 * 2 * cfg.token_dim * 32


def test_native_targets_match_zero_and_raise(trunk: RFD4ProteinaTransformer) -> None:
    """★ 用错名字命中 0 个，strict=True 直接抛 / zero match RAISES under strict=True ★"""
    with pytest.raises(ValueError) as excinfo:
        inject_lora(trunk, targets=NATIVE_LORA_TARGETS)

    message = str(excinfo.value)
    assert "matched ZERO modules" in message
    # 报错必须**指出修法**，否则就只是换一种方式浪费人的时间。
    # The error must name the fix, or it is just a different way to waste someone's day.
    assert "DIFFUSERS_LORA_TARGETS" in message
    assert "PEFT does NOT raise" in message

    # 抛之前不能留下半棵被改过的树：命中 0 个意味着一次 setattr 都没发生。
    # Nothing may be left half-adapted: zero matches means no setattr ever happened.
    assert not any(isinstance(m, LoRALinear) for m in trunk.modules())


def test_native_targets_without_strict_reproduce_the_silent_no_op(
    trunk: RFD4ProteinaTransformer,
) -> None:
    """strict=False 如实复现上游的静默空转 / faithfully reproduces upstream's silent no-op."""
    # 这个测试存在的意义是把那个坑**钉成一个可见的事实**：同样的调用，PEFT 会返回一个
    # 「成功」的模型，而我们返回一份写着 matched=() / trainable=0 的报告。
    # This test exists to pin the footgun as a visible fact: on this very call PEFT hands
    # back a "successful" model, whereas we hand back a report saying matched=(),
    # trainable=0 — the same nothing, but legible.
    report = inject_lora(trunk, targets=NATIVE_LORA_TARGETS, strict=False)

    assert report.matched == ()
    assert report.trainable == 0
    assert report.percent == 0.0
    assert report.total == sum(p.numel() for p in trunk.parameters())
    assert not any(isinstance(m, LoRALinear) for m in trunk.modules())


def test_the_two_target_sets_are_mirror_images() -> None:
    """两套名字互为镜像：各自只在自己那一侧命中 / each set matches only on its own side."""
    native = _NativeAttention()

    # 原生壳上用原生名字：命中 2 个（to_qkv + to_out_node）。
    # The native names on the native shell: 2 hits.
    report = inject_lora(native, targets=NATIVE_LORA_TARGETS, r=4, alpha=8.0)
    assert set(report.matched) == {"to_qkv", "to_out_node"}

    # 原生壳上用 Diffusers 名字：命中 0 个，而且报错要认出「这是原生命名」。
    # The Diffusers names on the native shell: zero, and the error must recognise which
    # side it is standing on.
    with pytest.raises(ValueError, match="native rfproteina names"):
        inject_lora(_NativeAttention(), targets=DIFFUSERS_LORA_TARGETS)


def test_zero_match_on_an_unrelated_module_says_neither_set_fits() -> None:
    """两套名字都不命中时的诊断分支 / the 'neither official set matches' diagnostic."""
    bare = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
    with pytest.raises(ValueError, match="Neither official set matches"):
        inject_lora(bare, targets=DIFFUSERS_LORA_TARGETS)


def test_empty_targets_is_refused(trunk: RFD4ProteinaTransformer) -> None:
    """空 targets 按构造就命中不到任何东西，直接拒绝 / an empty target set is refused."""
    with pytest.raises(ValueError, match="targets is empty"):
        inject_lora(trunk, targets=())


# =============================================================================
# 2. 官方那个数字 / the official figure (契约 §1.1)
# =============================================================================


def test_official_lora_parameter_count_is_exact() -> None:
    """★ count_lora_parameters(14, 768, 32, 4) == 2,752,512 —— 契约 §1.1 的恒等式 ★"""
    # 14 层 × 4 个目标 × 2 块（A 和 B）× token_dim 768 × rank 32。
    # 这是本复现**唯一**两条能逐位核对的上游事实之一，所以这里把它写了三遍:
    # 函数、手写的乘法、以及 constants 里存着的官方值。三者必须同时成立。
    # 14 layers x 4 targets x 2 matrices (A and B) x token_dim 768 x rank 32.
    # One of only two bit-checkable upstream facts in this reproduction, so it is written
    # three ways here — the function, the longhand product, and the stored official value.
    assert count_lora_parameters(14, 768, 32, 4) == OFFICIAL_LORA_PARAMS
    assert OFFICIAL_LORA_PARAMS == 14 * 4 * 2 * 768 * 32
    assert OFFICIAL_LORA["trainable_params"] == OFFICIAL_LORA_PARAMS

    # model 层的函数只是 constants 层的别名，不能是第二份公式。
    # The model-layer function must be an ALIAS of the constants-layer one, not a copy.
    assert count_lora_parameters(14, 768, 32, 4) == official_lora_param_count(
        nlayers=14, token_dim=768, r=32, n_targets=4
    )

    # 官方配方的三个旋钮确实就是代进去的那三个（契约 §1）。
    # The three knobs substituted above really are the official recipe's (contract §1).
    assert OFFICIAL_LORA["r"] == 32
    assert OFFICIAL_LORA["lora_alpha"] == 64.0
    assert tuple(OFFICIAL_LORA["target_modules"]) == DIFFUSERS_LORA_TARGETS


def test_official_lora_share_is_zero_point_six_three_percent() -> None:
    """官方口径的 0.63% / the official 0.63% share, both denominators."""
    # 契约 §1 写的是「2,752,512 可训练 = 全模型的 0.63%」。注入之后宿主的总参数量会多出
    # 那 2.75M，两种分母都四舍五入到 0.63%，所以两种口径都测。
    # Contract §1 says 2,752,512 trainable = 0.63% of the model. After injection the host
    # carries the extra 2.75M, so both denominators are checked; both round to 0.63.
    before = LoRAReport(matched=(), trainable=OFFICIAL_LORA_PARAMS, total=OFFICIAL_TOTAL_PARAMS)
    after = LoRAReport(
        matched=(),
        trainable=OFFICIAL_LORA_PARAMS,
        total=OFFICIAL_TOTAL_PARAMS + OFFICIAL_LORA_PARAMS,
    )
    assert round(before.percent, 2) == 0.63
    assert round(after.percent, 2) == 0.63

    # 没有参数的宿主不能把 percent 变成 ZeroDivisionError。
    # A host with no parameters must not turn percent into a ZeroDivisionError.
    assert LoRAReport(matched=(), trainable=0, total=0).percent == 0.0


# =============================================================================
# 3. 恒等性 —— B 零初始化 ⇒ forward 逐位不变 / the exact forward no-op
# =============================================================================


def test_fresh_adapter_is_an_exact_forward_no_op() -> None:
    """★ 刚注入的适配器逐位等于基座（torch.equal，不是 allclose）/ bit-exact, not approximate ★"""
    torch.manual_seed(0)
    base = nn.Linear(16, 32, bias=True)
    x = torch.randn(4, 16)
    before = base(x)

    adapted = LoRALinear(base, r=8, alpha=16.0)

    # B 零初始化 ⇒ B(A(x)) 精确是 0.0 ⇒ 加上去的是 IEEE 意义上的零，不是「很小的数」。
    # 所以这里用 torch.equal 而不是 allclose：容差会把真正的回归放过去。
    # B starts at zero, so B(A(x)) is exactly 0.0 and what gets added is an IEEE zero, not
    # "a small number". Hence torch.equal rather than allclose: a tolerance would let a
    # genuine regression through.
    assert torch.equal(adapted(x), before)
    assert torch.count_nonzero(adapted.lora_B.weight) == 0
    assert torch.count_nonzero(adapted.lora_A.weight) > 0, "A 必须是随机的，否则梯度也走不动"

    # 基座被原地冻结，但数值一个都没动 —— 适配器随时可以摘掉。
    # The base is frozen in place but numerically untouched: the adapter can be removed.
    assert adapted.base is base
    assert not base.weight.requires_grad
    assert adapted.scaling == pytest.approx(2.0)


def test_fresh_adapter_is_an_exact_no_op_inside_attention(cfg: TransformerConfig) -> None:
    """在真正用到 to_q/to_k/to_v/to_out 的模块里验恒等 / the no-op where those Linears are USED."""
    torch.manual_seed(0)
    block = MHBA(cfg.token_dim, cfg.nheads, cfg.pair_repr_dim).eval()
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(2, 7, cfg.token_dim, generator=gen)
    pair = torch.randn(2, 7, 7, cfg.pair_repr_dim, generator=gen)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[1, -2:] = False

    before = block(x, pair, mask)
    report = inject_lora(block, targets=DIFFUSERS_LORA_TARGETS, r=4, alpha=8.0)
    assert sorted(report.matched) == ["mha.to_k", "mha.to_out", "mha.to_q", "mha.to_v"]
    assert torch.equal(block(x, pair, mask), before)

    # ★ 非空性保证 ★ 把 B 推离零，输出必须变 —— 否则上面那个 equal 只是在证明
    # 「这条路径根本没被用到」，而不是「适配器是恒等的」。
    # ★ Non-vacuity guard ★ push B off zero and the output MUST move; otherwise the
    # assertion above would only be proving the path is dead, not that the adapter is an
    # identity.
    with torch.no_grad():
        nn.init.normal_(block.mha.to_q.lora_B.weight, std=0.5)
    assert not torch.equal(block(x, pair, mask), before)


def test_fresh_adapter_is_an_exact_no_op_on_the_trunk_forward(
    trunk: RFD4ProteinaTransformer, cfg: TransformerConfig
) -> None:
    """整条 trunk 的 forward 在注入前后逐位相同 / the whole trunk forward is bit-identical."""
    _wake_adaln_gates(trunk)
    batch = _trunk_batch(cfg)
    before = trunk(**batch)

    # ★ 非空性保证（注入**之前**做）★ 扰动一个 LoRA 目标，输出必须变；复原后必须逐位
    # 回到原值。这两步合起来证明:（a）attention 的确影响输出,（b）forward 是确定性的,
    # 于是后面的 torch.equal 才是在说「适配器是恒等的」。
    # ★ Non-vacuity guard, BEFORE injecting ★ perturb one LoRA target and the output must
    # move; restore it and the output must come back bit-for-bit. Together these show
    # (a) attention really drives the output and (b) forward is deterministic — only then
    # does the torch.equal below mean "the adapter is an identity".
    probe = trunk.transformer_layers[0].mhba.mha.to_q.weight
    saved = probe.detach().clone()
    with torch.no_grad():
        probe.add_(0.1)
    assert not torch.equal(trunk(**batch)["bb_ca"], before["bb_ca"])
    with torch.no_grad():
        probe.copy_(saved)
    assert torch.equal(trunk(**batch)["bb_ca"], before["bb_ca"])

    inject_lora(trunk, targets=DIFFUSERS_LORA_TARGETS)
    after = trunk(**batch)

    assert set(after) == set(before) == {"bb_ca", "local_latents"}
    for name in before:
        assert torch.equal(after[name], before[name]), f"{name} moved after a no-op injection"


def test_merged_weight_matches_the_residual_forward() -> None:
    """W + (alpha/r)·B@A 与残差写法等价 / the merged weight reproduces the residual forward."""
    torch.manual_seed(0)
    base = nn.Linear(12, 10, bias=True)
    adapted = LoRALinear(base, r=4, alpha=8.0)
    with torch.no_grad():
        # B 必须先推离零，否则这个测试退化成「0 == 0」。
        # B has to leave zero first, or this degenerates into 0 == 0.
        nn.init.normal_(adapted.lora_B.weight, std=0.5)

    x = torch.randn(5, 12)
    merged = torch.nn.functional.linear(x, adapted.merged_weight(), base.bias)

    # 合并版和残差版在数学上相同，但浮点运算顺序不同（先合权重 vs 先算两条分支），
    # 所以这里用 allclose —— 恒等性那条测试才是 torch.equal 的地方。
    # Mathematically identical, numerically a different order of operations (merge the
    # weights vs. evaluate two branches), hence allclose here. torch.equal belongs to the
    # no-op test, where the added term is an exact zero.
    assert torch.allclose(adapted(x), merged, atol=1e-6)
    assert adapted.merged_weight().shape == base.weight.shape


def test_at_init_the_gradient_moves_b_and_leaves_a_still() -> None:
    """初始步只有 B 收到梯度 / at init only B gets gradient — a documented LoRA property."""
    torch.manual_seed(0)
    base = nn.Linear(8, 8, bias=False)
    adapted = LoRALinear(base, r=4, alpha=8.0)
    adapted(torch.randn(3, 8)).pow(2).sum().backward()

    # dL/dB ∝ A(x) ≠ 0；dL/dA ∝ Bᵀ(dL/dy) 而 B=0 ⇒ 精确为 0。所以第一步只动 B，
    # 适配器从恒等开始**连续地**离开恒等，不会一步把预训练模型打乱。
    # dL/dB is proportional to A(x) and non-zero; dL/dA carries a B^T factor and B is zero,
    # so it is exactly zero. The first step moves B alone and the adapter leaves the
    # identity continuously instead of scrambling the pretrained base in one jump.
    assert adapted.lora_B.weight.grad is not None
    assert torch.count_nonzero(adapted.lora_B.weight.grad) > 0
    assert adapted.lora_A.weight.grad is not None
    assert torch.count_nonzero(adapted.lora_A.weight.grad) == 0

    # 冻结的基座根本不该拿到 .grad —— 优化器状态省下来的那一大块就是这么来的。
    # The frozen base must not even receive a .grad: that is where the optimizer-state
    # saving comes from.
    assert base.weight.grad is None


# =============================================================================
# 4. 冻结契约 / the freeze contract (VAE frozen, transformer adapted)
# =============================================================================


def test_injection_leaves_only_lora_parameters_trainable(
    trunk: RFD4ProteinaTransformer, cfg: TransformerConfig
) -> None:
    """★ 先冻结宿主再注入 ⇒ 只有 A/B 可训练 / freeze first, then inject: only A and B train ★"""
    # ★ 调用顺序是契约的一部分 ★ 反过来（先注入再 requires_grad_(False)）会把刚建好的
    # A/B 一起冻住，可训练参数变成 0 个 —— 又一次静默空转，只是换了个入口。
    # ★ The call order is part of the contract ★ the other way round freezes the brand-new
    # A/B too, leaving zero trainable parameters: the same silent no-op through another door.
    trunk.requires_grad_(False)
    report = inject_lora(trunk, targets=DIFFUSERS_LORA_TARGETS)

    trainable = [(name, p) for name, p in trunk.named_parameters() if p.requires_grad]
    assert trainable, "注入之后必须有东西可训练 / something must be trainable after injection"
    assert all(".lora_A." in name or ".lora_B." in name for name, _ in trainable)
    assert sum(p.numel() for _, p in trainable) == report.trainable

    # 官方口径：只适配 transformer，其余全冻 → 占比是个很小的正数。
    # The official shape of it: adapt the transformer, freeze everything else.
    assert 0.0 < report.percent < 10.0
    assert report.total == sum(p.numel() for p in trunk.parameters())


def test_lora_linear_rejects_degenerate_configuration() -> None:
    """r<=0 和未知 init 直接拒绝，而不是悄悄什么都不做 / refuse, never silently do nothing."""
    base = nn.Linear(4, 4)
    # PEFT 把 r=0 当作「禁用适配器」；这里它会让 alpha/r 除零，更要紧的是它又是一个
    # 「跑得动但什么都没学」的入口。本文件的全部主题就是拒绝这种东西。
    # PEFT reads r=0 as "adapter disabled"; here it would divide by zero, and more to the
    # point it is one more "runs but learns nothing" door. Refusing those is this file's job.
    with pytest.raises(ValueError, match="rank must be positive"):
        LoRALinear(base, r=0, alpha=1.0)
    with pytest.raises(ValueError, match="rank must be positive"):
        LoRALinear(base, r=-4, alpha=1.0)
    with pytest.raises(ValueError, match="init must be one of"):
        LoRALinear(base, r=4, alpha=8.0, init="xavier")


# =============================================================================
# 5. attention 后端硬性前提 / the hard attention-backend precondition
# =============================================================================


@pytest.mark.parametrize(
    "backend",
    ["cuequivariance", "flash", "flash_attention", "te", "Torch", "TORCH", "torch ", ""],
)
def test_attention_backend_guard_rejects_everything_but_torch(backend: str) -> None:
    """★ 只有 "torch" 放行；大小写和空格都不算 / only exactly "torch" passes ★"""
    # 上游 rfproteina/utils/lora.py 的原话（契约 §1）:
    #   "PEFT LoRA requires nn.attention_type=torch; fused attention bypasses adapter
    #    forwards."
    # 为什么连 "Torch" 都不放行：这个字符串是直接写进 Hydra 配置的，上游比对的是精确
    # 相等；在这里宽容一点，就等于让一个在上游会静默失效的配置在这里通过检查。
    # Upstream's own message, quoted in contract §1. Why even "Torch" is rejected: the
    # string goes straight into a Hydra config and upstream compares it exactly. Being
    # lenient here would wave through a config that silently does nothing upstream.
    with pytest.raises(ValueError, match=re.escape("nn.attention_type=torch")):
        attention_backend_guard(backend)


def test_attention_backend_guard_accepts_torch() -> None:
    """放行时安静返回 None / passes quietly, returning None."""
    assert attention_backend_guard("torch") is None


def test_attention_backend_guard_message_explains_the_failure_mode() -> None:
    """报错要说清楚「为什么」而不只是「不行」/ the message must say WHY, not just "no"."""
    with pytest.raises(ValueError) as excinfo:
        attention_backend_guard("cuequivariance")
    message = str(excinfo.value)
    # 融合 kernel 直接吃基座权重，根本走不到 LoRALinear.forward —— 适配器不在计算图里。
    # The fused kernel consumes the base weights and never reaches LoRALinear.forward, so
    # the adapter is simply absent from the graph.
    assert "bypasses adapter" in message
    assert "cuequivariance" in message
