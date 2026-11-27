"""
tests/test_losses.py —— 流匹配目标函数的头条复现测试 / the headline flow-matching tests
==========================================================================================

这个文件测什么 / What this file asserts
---------------------------------------
契约 §1.2 把时间约定**推导**了出来（不是猜的）：把 rectified flow 的
``x_t = (1-t)·x_0 + t·x_1`` 与 ``v = x_1 - x_0`` 代进官方那行 ``estimate``::

    x_t + (1-t)·v = (1-t)x_0 + t·x_1 + (1-t)x_1 - (1-t)x_0 = x_1

这个等式**当且仅当** t=0 是纯噪声、t=1 是干净数据时恒成立。所以本文件的头条断言就是
这条推导本身：**喂进真实速度，clean_estimate 必须还原出 x_1，损失必须是 0**。
它同时钉死了采样方向（t: 0 → 1）—— 约定反了，这两个断言立刻失败。

Contract §1.2 DERIVES the time convention rather than guessing it, and this file asserts
the derivation itself: with the true velocity, ``clean_estimate`` must return ``x_1`` and
the loss must be zero. That single pair of assertions also pins the sampling direction
(t: 0 -> 1); flip the convention and both fail immediately.

另外三组不变量 / the other three groups
----------------------------------------
    · mask 真的排除 padding —— 往 padding 里灌垃圾，损失**逐位不变**
    · 速度不对时损失为正 —— 否则上面那个「零」毫无意义
    · 归约轴照搬官方 —— 每个**样本**等权，不是每个 token 等权

运行 / How to run
------------------
    python -m pytest tests/test_losses.py

CPU only，无网络，不碰模型，全文件不到一秒 / CPU only, no network, no model, sub-second.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import pytest
import torch
from torch import Tensor

from rfd4lab.model.losses import (
    clean_estimate,
    flow_matching_loss,
    modality_loss,
    steric_violation_loss,
)

# 两条模态的名字（契约 §1.2）/ the two modality names: CA coords in nm, and VAE latents.
MODALITIES = ("bb_ca", "local_latents")

# 「为零」的判据。契约 §5 要求 1e-6；float32 下真实残差在 1e-13 量级，留了七个数量级
# 的余量，所以这个阈值测的是「公式对不对」，不是「浮点好不好」。
# The "is zero" bar. Contract §5 asks for 1e-6; the real float32 residual lands around
# 1e-13, so seven orders of margin mean this threshold tests the FORMULA, not the floats.
ZERO_TOL = 1e-6


# =============================================================================
# 小工具 / helpers
# =============================================================================


class RFBatch(NamedTuple):
    """一组落在 rectified-flow 路径上的张量 / one batch sitting exactly on the RF path."""

    clean: dict[str, Tensor]  # x_1, (B,N,D) per modality
    noise: dict[str, Tensor]  # x_0, (B,N,D) per modality
    state: dict[str, Tensor]  # x_t = (1-t)·x_0 + t·x_1
    velocity: dict[str, Tensor]  # v* = x_1 - x_0
    times: dict[str, Tensor]  # t, (B,) per modality
    mask: Tensor  # (B,N) bool


def _rectified_flow_batch(
    *, batch: int = 3, n: int = 11, dims: dict[str, int] | None = None, seed: int = 0
) -> RFBatch:
    """造一组**精确**落在 rectified-flow 路径上的样本 / one batch exactly on the RF path."""
    dims = dims or {"bb_ca": 3, "local_latents": 8}
    gen = torch.Generator().manual_seed(seed)

    mask = torch.ones(batch, n, dtype=torch.bool)
    # 最后一个样本是短链：padding 必须参与每一个测试，真实 batch 永远是 padded 的。
    # The last sample is a short chain: padding takes part in every test, because a real
    # batch always has some.
    mask[-1, -4:] = False

    clean: dict[str, Tensor] = {}
    noise: dict[str, Tensor] = {}
    state: dict[str, Tensor] = {}
    velocity: dict[str, Tensor] = {}
    times: dict[str, Tensor] = {}

    for name, dim in dims.items():
        x1 = torch.randn(batch, n, dim, generator=gen)  # 干净数据 / clean data at t=1
        x0 = torch.randn(batch, n, dim, generator=gen)  # 纯噪声   / pure noise at t=0
        # ★ 两条模态各有自己的时间 ★ 它们跑的是两个不同的调度器（契约 §4.1），
        # 所以这里刻意**不**让 t 相同 —— 共用一个 t 会把广播错误藏起来。
        # ★ Each modality carries its own time ★ they run different schedulers (§4.1), so
        # the times are deliberately NOT shared: one common t would hide a broadcast bug.
        t = torch.rand(batch, generator=gen)
        tt = t[:, None, None]
        clean[name] = x1
        noise[name] = x0
        state[name] = (1.0 - tt) * x0 + tt * x1  # x_t = (1-t)·x_0 + t·x_1
        velocity[name] = x1 - x0  # v* = x_1 - x_0，沿路径恒定 / constant along the path
        times[name] = t

    return RFBatch(clean=clean, noise=noise, state=state, velocity=velocity, times=times, mask=mask)


def _official_snippet(
    clean: dict[str, Tensor],
    state: dict[str, Tensor],
    velocity: dict[str, Tensor],
    times: dict[str, Tensor],
    mask: Tensor,
) -> Tensor:
    """契约 §1.2 那三行官方代码的逐字实现 / the three official lines, verbatim -> scalar."""
    # 参照实现：只照抄，不做任何加固（没有 clamp、没有 dtype 转换、没有键一致性检查）。
    # 它的全部作用是在测试里当「上游原文」用，让被测函数去对齐它。
    # The reference: copied as-is, with none of the hardening (no clamp, no dtype casts, no
    # key check). Its only job is to stand in for the upstream text so the function under
    # test can be held against it.
    tokens = mask.sum(dim=-1)
    loss = torch.zeros(())
    for name in clean:
        estimate = state[name] + (1 - times[name][..., None, None]) * velocity[name]
        error = (clean[name] - estimate) * mask[..., None]
        loss = loss + ((error**2).sum(dim=(-1, -2)) / tokens).mean()
    return loss


# =============================================================================
# 1. ★ 头条：真实速度 ⇒ 还原 x_1 ⇒ 损失为零 / the headline derivation ★
# =============================================================================


def test_clean_estimate_returns_x1_for_the_true_velocity() -> None:
    """★ x̂ = x_t + (1-t)·v* 必须精确还原干净数据 / must reconstruct x_1 (contract §1.2) ★"""
    batch = _rectified_flow_batch()
    for name in MODALITIES:
        estimate = clean_estimate(batch.state[name], batch.velocity[name], batch.times[name])
        # 这不是一个近似恒等式，是代数恒等式：
        #   x_t + (1-t)v = (1-t)x_0 + t·x_1 + (1-t)(x_1 - x_0) = x_1
        # 残差只来自 float32 的舍入。它成立**当且仅当** t=0 是噪声、t=1 是数据 ——
        # 把约定调个头（t=0 是数据），这一行立刻失败。
        # Not an approximation but an algebraic identity; the residual is float32 rounding
        # alone. It holds IFF t=0 is noise and t=1 is data — flip the convention and this
        # single line fails.
        assert torch.allclose(estimate, batch.clean[name], atol=ZERO_TOL)


def test_flow_matching_loss_is_zero_for_the_true_velocity() -> None:
    """★ 真实速度 ⇒ 总损失与每条模态都为 0 / the loss and every modality term are zero ★"""
    batch = _rectified_flow_batch()
    loss, parts = flow_matching_loss(
        batch.clean, batch.state, batch.velocity, batch.times, batch.mask
    )

    assert float(loss) < ZERO_TOL
    assert set(parts) == set(MODALITIES)
    assert all(value < ZERO_TOL for value in parts.values())
    # 返回的是 Tensor（不是 float），否则 .backward() 无从谈起。
    # The total is a Tensor, not a float, or .backward() would be impossible.
    assert isinstance(loss, Tensor) and loss.shape == ()
    # 两条模态**不加权**直接相加（官方那行就是裸 `loss += ...`，没有 lambda）。
    # The modalities are summed UNWEIGHTED: the official line is a bare `loss += ...`.
    assert float(loss) == pytest.approx(sum(parts.values()), abs=1e-12)


def test_clean_estimate_endpoints_match_the_convention() -> None:
    """t=0 与 t=1 两个端点的行为 / the two endpoints pin the convention's direction."""
    gen = torch.Generator().manual_seed(3)
    state = torch.randn(2, 5, 3, generator=gen)
    velocity = torch.randn(2, 5, 3, generator=gen)

    # t=1（干净数据端）：系数 (1-t)=0，速度被完全忽略 —— 已经到终点，没有路要走。
    # t=1 (the clean end): the (1-t) factor is 0 and the velocity is ignored outright —
    # we are already at the destination, there is no path left to walk.
    assert torch.equal(clean_estimate(state, velocity, torch.ones(2)), state)

    # t=0（纯噪声端）：系数 (1-t)=1，整条速度一次性走完 —— 这正是「v 沿路径为常数」。
    # t=0 (pure noise): the factor is 1 and the whole velocity is taken in one go, which
    # is exactly what "v is constant along the path" means.
    assert torch.allclose(clean_estimate(state, velocity, torch.zeros(2)), state + velocity)


def test_clean_estimate_accepts_scalar_and_per_sample_times() -> None:
    """标量 t 与 (B,) 的 t 在同值时结果一致 / a scalar t and a (B,) t agree when equal."""
    gen = torch.Generator().manual_seed(5)
    state = torch.randn(4, 6, 3, generator=gen)
    velocity = torch.randn(4, 6, 3, generator=gen)

    scalar = clean_estimate(state, velocity, torch.tensor(0.25))
    per_sample = clean_estimate(state, velocity, torch.full((4,), 0.25))
    assert torch.equal(scalar, per_sample)
    assert torch.equal(clean_estimate(state, velocity, 0.25), per_sample)

    # ★ 真正重要的是**每个样本一个 t** ★ 一个 batch 里不同样本的噪声水平不同，
    # 把 t 错当成标量会让整个 batch 用同一个系数 —— 训练照跑，梯度全错。
    # ★ What actually matters is a PER-SAMPLE t ★ samples in one batch sit at different
    # noise levels; treating t as a scalar applies one factor to all of them — training
    # still runs, every gradient is wrong.
    mixed = torch.tensor([0.0, 0.5, 1.0, 0.25])
    out = clean_estimate(state, velocity, mixed)
    for i, t in enumerate(mixed.tolist()):
        assert torch.allclose(out[i], state[i] + (1.0 - t) * velocity[i], atol=1e-7)


# =============================================================================
# 2. 损失必须会动 / the loss must actually move (否则「零」毫无意义)
# =============================================================================


def test_loss_is_positive_for_a_wrong_velocity() -> None:
    """速度错了损失必须为正 / a wrong velocity must cost something."""
    batch = _rectified_flow_batch()
    # 零速度：模型什么都不预测。x̂ 退化成 x_t，误差就是「还没走完的那一段」。
    # Zero velocity: the model predicts nothing. x̂ collapses to x_t and the error is
    # exactly the distance still to travel.
    zero = {name: torch.zeros_like(v) for name, v in batch.velocity.items()}
    loss, parts = flow_matching_loss(batch.clean, batch.state, zero, batch.times, batch.mask)
    assert float(loss) > 1e-3
    assert all(value > 0.0 for value in parts.values())

    # 速度**反号**比不预测更糟 —— 损失必须认得出方向错误，不能只看幅度。
    # A SIGN-FLIPPED velocity is worse than predicting nothing: the loss has to see
    # direction, not just magnitude.
    flipped = {name: -v for name, v in batch.velocity.items()}
    worse, _ = flow_matching_loss(batch.clean, batch.state, flipped, batch.times, batch.mask)
    assert float(worse) > float(loss)


def test_loss_grows_with_the_error_scale() -> None:
    """误差放大 k 倍，损失放大 k² 倍 / scaling the error by k scales the loss by k^2."""
    gen = torch.Generator().manual_seed(11)
    clean = torch.zeros(2, 5, 3)
    state = torch.zeros(2, 5, 3)
    mask = torch.ones(2, 5, dtype=torch.bool)
    t = torch.zeros(2)
    velocity = torch.randn(2, 5, 3, generator=gen)

    base = float(modality_loss(clean, state, velocity, t, mask))
    scaled = float(modality_loss(clean, state, 3.0 * velocity, t, mask))
    # 二次式，不是一次式：这是「均方误差」四个字里的「方」。
    # Quadratic, not linear — that is the "squared" in mean-squared error.
    assert scaled == pytest.approx(9.0 * base, rel=1e-5)


# =============================================================================
# 3. mask 必须真的排除 padding / the mask must really exclude padded tokens
# =============================================================================


def test_padded_tokens_cannot_change_the_loss() -> None:
    """往 padding 里灌垃圾，损失逐位不变 / junk in the padded rows leaves the loss bit-identical."""
    batch = _rectified_flow_batch()
    mask: Tensor = batch.mask
    zero_velocity = {name: torch.zeros_like(v) for name, v in batch.velocity.items()}
    before, _ = flow_matching_loss(batch.clean, batch.state, zero_velocity, batch.times, mask)

    # ★ 用的是**很大但有限**的垃圾，不是 NaN ★ IEEE 里 NaN*0 == NaN、inf*0 == NaN，
    # 乘 mask 根本屏蔽不掉它们 —— 任何声称「mask 能挡住 NaN」的测试都是假的。
    # 1e20 则不同：先乘 mask 得到精确的 0；要是反过来先平方，float32 下 1e40 会溢出成
    # inf，再乘 0 就变 NaN。所以这个测试测的正是**先乘后平方**这个顺序。
    # ★ The junk is LARGE BUT FINITE, not NaN ★ in IEEE, NaN*0 and inf*0 are both NaN, so
    # masking cannot remove them and any test claiming otherwise is lying. 1e20 is the real
    # case: multiplying by the mask first gives an exact 0, whereas squaring first would
    # overflow float32 to inf and then inf*0 would be NaN. This test pins that ORDER.
    junk = {name: value.clone() for name, value in batch.clean.items()}
    for value in junk.values():
        value[~mask] = 1e20

    after, _ = flow_matching_loss(junk, batch.state, zero_velocity, batch.times, mask)
    assert torch.isfinite(after)
    assert torch.equal(after, before)


def test_shrinking_the_mask_changes_the_loss() -> None:
    """mask 不是摆设：少算几个 token，结果就该不同 / the mask is load-bearing, not decoration."""
    gen = torch.Generator().manual_seed(13)
    clean = torch.randn(2, 8, 3, generator=gen)
    state = torch.zeros(2, 8, 3)
    velocity = torch.zeros(2, 8, 3)
    t = torch.zeros(2)

    full = modality_loss(clean, state, velocity, t, torch.ones(2, 8, dtype=torch.bool))
    narrow_mask = torch.ones(2, 8, dtype=torch.bool)
    narrow_mask[:, 4:] = False
    narrow = modality_loss(clean, state, velocity, t, narrow_mask)
    assert not torch.equal(full, narrow)


def test_all_padding_sample_contributes_zero_instead_of_nan() -> None:
    """整条序列都是 padding 时得 0 而不是 NaN / a fully padded row yields 0, never NaN."""
    # 不兜底的话 tokens=0 ⇒ 0/0 = NaN，而**一个** NaN 会顺着 .mean() 把整个 batch 的损失
    # 变成 NaN，整步训练作废。clamp(min=1) 让退化样本安静地贡献 0。
    # Without the guard tokens=0 gives 0/0 = NaN, and ONE NaN propagates through .mean() to
    # poison the entire batch and void the training step. clamp(min=1) lets the degenerate
    # row contribute a quiet zero.
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[1] = False

    clean = torch.zeros(2, 4, 3)
    state = torch.zeros(2, 4, 3)
    velocity = torch.full((2, 4, 3), 0.5)
    t = torch.zeros(2)

    loss = modality_loss(clean, state, velocity, t, mask)
    assert torch.isfinite(loss)

    # 样本 0：每个 token 的误差都是 -0.5，沿 (N,D) 求和得 0.25·3·4，再除以自己的 4 个
    # token ⇒ 0.75。样本 1 全是 padding ⇒ 0。跨样本取平均 ⇒ 0.375。
    # Sample 0: every token's error is -0.5, summed over (N,D) that is 0.25*3*4, divided by
    # its own 4 tokens -> 0.75. Sample 1 is all padding -> 0. The batch mean is 0.375.
    assert float(loss) == pytest.approx(0.375, rel=1e-6)


def test_gradient_is_zero_on_padded_tokens() -> None:
    """padding 位置拿不到梯度 / padded positions receive exactly zero gradient."""
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[:, 4:] = False

    gen = torch.Generator().manual_seed(17)
    clean = torch.randn(2, 6, 3, generator=gen)
    state = torch.zeros(2, 6, 3)
    velocity = torch.zeros(2, 6, 3, requires_grad=True)

    modality_loss(clean, state, velocity, torch.zeros(2), mask).backward()

    assert velocity.grad is not None
    # 有效 token 上必须有梯度，padding 上必须精确为零 —— mask 的语义要在**反向**上也成立，
    # 不只是在前向数值上看着对。
    # Valid tokens must carry gradient and padded ones exactly none: the mask's meaning has
    # to hold on the BACKWARD pass too, not merely look right in the forward value.
    assert torch.count_nonzero(velocity.grad[:, :4]) > 0
    assert torch.count_nonzero(velocity.grad[:, 4:]) == 0


# =============================================================================
# 4. 归约轴与官方原文 / the reduction axes and the upstream text
# =============================================================================


def test_modality_loss_matches_the_official_snippet() -> None:
    """与契约 §1.2 的官方三行逐行对齐 / line-by-line agreement with the official snippet."""
    batch = _rectified_flow_batch(seed=23)
    # 换成一个**不是**真实速度的输入，否则两边都是 0，比对毫无信息量。
    # Feed something that is NOT the true velocity, or both sides are 0 and the comparison
    # carries no information at all.
    gen = torch.Generator().manual_seed(29)
    velocity = {
        name: torch.randn(value.shape, generator=gen) for name, value in batch.velocity.items()
    }

    mine, parts = flow_matching_loss(batch.clean, batch.state, velocity, batch.times, batch.mask)
    theirs = _official_snippet(batch.clean, batch.state, velocity, batch.times, batch.mask)

    assert float(mine) == pytest.approx(float(theirs), rel=1e-6)
    assert float(mine) > 1e-3, "参照比对必须在非零值上做 / the comparison must be non-trivial"
    assert len(parts) == 2


def test_per_sample_weighting_not_per_token_weighting() -> None:
    """每个**样本**等权，不是每个 token 等权 / per-SAMPLE weighting, not per-token."""
    # 官方的归约是 sum(dim=(-1,-2)) / tokens 再 .mean()：先按样本求和、除以**该样本自己**
    # 的 token 数、最后跨样本平均。于是长链和短链权重相同。构造一个每个有效 token 误差都
    # 恒为 c 的场景：每个样本的项都是 c²·D，与 token 数无关 —— 这正是上面那句话的判据。
    # Upstream reduces as sum(dim=(-1,-2)) / tokens then .mean(): sum per sample, divide by
    # THAT sample's token count, then average across the batch, so a long chain and a short
    # one weigh the same. With a constant per-token error c, every sample's term is c^2*D
    # regardless of its length — which is exactly the claim.
    const, dim = 0.5, 3
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[1, 6:] = False  # 4 个 token 的短链 / a 4-token chain
    mask[2, 2:] = False  # 2 个 token 的更短链 / a 2-token chain

    clean = torch.zeros(3, 10, dim)
    state = torch.zeros(3, 10, dim)
    velocity = torch.full((3, 10, dim), const)

    loss = modality_loss(clean, state, velocity, torch.zeros(3), mask)
    assert float(loss) == pytest.approx(const**2 * dim, rel=1e-6)

    # 要是归约成「每个 token 等权」，长度不同的三条链会被加权平均成同一个数 —— 在这个
    # 构造下两种写法碰巧同值，所以再做一次长度不同、误差也不同的对照来区分它们。
    # If the reduction were per-token, the three chains would be pooled by length. Under the
    # construction above the two conventions coincide, so a second case varies the error per
    # sample as well, where they genuinely differ.
    velocity = torch.zeros(3, 10, dim)
    velocity[0] = 1.0  # 10 个 token，每个误差 1 / 10 tokens, error 1 each
    velocity[1] = 2.0  # 4 个 token，每个误差 2  / 4 tokens, error 2 each
    loss = modality_loss(clean, state, velocity, torch.zeros(3), mask)
    # 样本项：1²·3 = 3、2²·3 = 12、0 ⇒ 平均 5。按 token 等权会得到
    # (10·3 + 4·12 + 0) / 16 = 4.875，两者可区分。
    # Sample terms 3, 12, 0 -> mean 5. Per-token pooling would give 4.875 instead.
    assert float(loss) == pytest.approx(5.0, rel=1e-6)
    assert not math.isclose(float(loss), 4.875, rel_tol=1e-6)


# =============================================================================
# 5. 键一致性 —— 又一种静默空转 / key agreement: another silent no-op
# =============================================================================


def test_missing_modality_is_refused() -> None:
    """少一条模态必须报错，不能静默少算一项 / a missing modality raises, never drops a term."""
    batch = _rectified_flow_batch()
    # 官方那行是在 clean 的模态上 `loss += ...`，所以 state 里少一条**不会**报错，只会
    # 悄悄少一项损失 —— 和 LoRA 命中 0 个模块是同一类错误，这里直接拦住。
    # The official `loss += ...` loops over clean's modalities, so a missing entry elsewhere
    # does not raise — it silently drops a loss term. Same family of bug as a zero-match
    # LoRA injection, and refused here for the same reason.
    partial = {"bb_ca": batch.velocity["bb_ca"]}
    with pytest.raises(ValueError, match="modality keys disagree"):
        flow_matching_loss(batch.clean, batch.state, partial, batch.times, batch.mask)

    extra = dict(batch.times)
    extra["sequence"] = torch.rand(3)
    with pytest.raises(ValueError, match="modality keys disagree"):
        flow_matching_loss(batch.clean, batch.state, batch.velocity, extra, batch.mask)


def test_empty_modalities_are_refused() -> None:
    """零条模态的损失是 bug，不是输入 / a loss over zero modalities is a bug, not an input."""
    with pytest.raises(ValueError, match="clean is empty"):
        flow_matching_loss({}, {}, {}, {}, torch.ones(1, 2, dtype=torch.bool))


def test_loss_carries_gradient_to_both_modalities() -> None:
    """总损失对两条模态的速度都有梯度 / the total reaches BOTH modalities' velocities."""
    batch = _rectified_flow_batch(seed=31)
    velocity = {
        name: torch.zeros_like(value, requires_grad=True) for name, value in batch.velocity.items()
    }
    loss, _ = flow_matching_loss(batch.clean, batch.state, velocity, batch.times, batch.mask)
    loss.backward()

    # 两条模态是**相加**的，所以梯度必须同时到达两边；只到一边说明某一项被丢了。
    # The modalities are summed, so gradient must reach both: one-sided gradient would mean
    # a term went missing somewhere.
    for name in MODALITIES:
        grad = velocity[name].grad
        assert grad is not None and torch.count_nonzero(grad) > 0


# ==============================================================================================
# steric_violation_loss —— 本复现自加的几何约束 / this reproduction's own geometric constraint
#
# 审计指出：它是 __all__ 里的公开函数、默认参与训练目标，却一个断言都没有。
# 一个改变训练目标的项，必须有测试说清楚它**到底罚什么、不罚什么**。
# The audit found it public, in __all__, on by default in the objective — and untested.
# A term that changes what the model optimises must have tests that pin what it penalises.
# ==============================================================================================


def _ideal_helix_tensor(n: int = 32) -> torch.Tensor:
    from rfd4lab.model.geometry import ideal_helix

    return torch.tensor(ideal_helix(n), dtype=torch.float32).unsqueeze(0)


def test_steric_is_exactly_zero_on_clash_free_geometry() -> None:
    """理想螺旋没有冲突，罚分必须是精确的 0，不是"很小" / exactly zero, not merely small."""
    xyz = _ideal_helix_tensor(32)
    mask = torch.ones(1, 32, dtype=torch.bool)
    assert float(steric_violation_loss(xyz, mask)) == 0.0


def test_steric_is_positive_when_residues_interpenetrate() -> None:
    """压扁成一团就必须被罚 / a collapsed blob must be penalised."""
    blob = torch.zeros(1, 16, 3)
    mask = torch.ones(1, 16, dtype=torch.bool)
    assert float(steric_violation_loss(blob, mask)) > 0.0


def test_steric_ignores_bonded_neighbours() -> None:
    """|i-j| < separation 的对一律不罚 —— 否则会和键长项打架。"""
    # 一条每相邻 0.30 nm 的直链：所有"过近"的对都是 |i-j|=1，按契约不该被罚。
    # 若把 separation 降到 1，同一条链就必须被罚 —— 这证明排除逻辑真的在起作用，
    # 而不是因为这条链碰巧没有冲突。
    # A straight chain spaced 0.30 nm: every too-close pair is |i-j|=1 and must be exempt.
    # Lowering separation to 1 must then penalise the SAME chain, proving the exemption is
    # doing the work rather than the chain happening to be clash-free.
    n = 10
    chain = torch.zeros(1, n, 3)
    chain[0, :, 0] = torch.arange(n, dtype=torch.float32) * 0.30
    mask = torch.ones(1, n, dtype=torch.bool)
    assert float(steric_violation_loss(chain, mask)) == 0.0
    assert float(steric_violation_loss(chain, mask, separation=1)) > 0.0


def test_steric_ignores_padded_positions() -> None:
    """补零位置永远重合，必须被 mask 排除，否则每个 batch 都在罚一堆幽灵冲突。"""
    # 这是真实的失败模式：padding 坐标常常全是 0，彼此距离精确为 0，是最严重的"冲突"。
    # 不按 mask 排除的话，短链会被罚得比长链重，等效学习率随链长漂移。
    # A real failure mode: padded coordinates are all-zero, i.e. exactly coincident and
    # maximally "clashing". Without masking, shorter chains are penalised harder and the
    # effective learning rate drifts with chain length.
    n_real = 20
    xyz = torch.zeros(1, 40, 3)
    xyz[0, :n_real] = _ideal_helix_tensor(n_real)[0]
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[0, :n_real] = True
    assert float(steric_violation_loss(xyz, mask)) == 0.0


def test_steric_gradient_is_finite_even_for_coincident_points() -> None:
    """完全重合时 sqrt 的梯度是 inf —— 必须被 eps 挡住，否则第一步就 nan。"""
    xyz = torch.zeros(1, 8, 3, requires_grad=True)
    mask = torch.ones(1, 8, dtype=torch.bool)
    (grad,) = torch.autograd.grad(steric_violation_loss(xyz, mask), xyz)
    assert torch.isfinite(grad).all()


def test_steric_threshold_is_stricter_than_the_clash_metric() -> None:
    """★ 训练阈值 0.38 nm 严于评测阈值 0.32 nm，这是**有意**的余量 ★"""
    # 审计曾指出注释里声称两者"是同一个量"，那是错的。这条测试把真实关系钉死：
    # 一对距离落在 (0.32, 0.38) 之间的残基，训练**会**罚它，而 clash_count **不**计它。
    # The audit caught a comment claiming the two were the same quantity. This pins the
    # real relationship: a pair between 0.32 and 0.38 nm IS penalised but is NOT counted
    # as a clash — the margin that keeps the model clear of the evaluation boundary.
    from rfd4lab.model.geometry import clash_count

    pair = torch.zeros(1, 3, 3)
    pair[0, 2, 0] = 0.35  # |i-j| = 2，落在两个阈值之间 / between the two thresholds
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert float(steric_violation_loss(pair, mask)) > 0.0
    assert clash_count(pair[0].numpy()) == 0
