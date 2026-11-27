"""
rfd4lab.model.losses —— 两模态流匹配损失 / the two-modality flow-matching objective
====================================================================================

这是什么 / What this is
------------------------
官方训练目标：由速度场重建「干净估计」``x̂``，在 mask 覆盖的 token 上求均方误差，
两条模态相加。外加一个**本复现自己的**立体冲突项（见下方范围声明）。
零状态、纯 ``torch``、CPU 可跑。
The official training objective — reconstruct the clean estimate ``x̂`` from the predicted
velocity, take the masked mean-squared error, sum over the two modalities — plus one
addition of this reproduction's own (see the scope statement below). No state, pure
``torch``, CPU-friendly.

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
官方损失片段，契约 §1.2 逐字引用 / quoted verbatim in contract §1.2::

    # 模型预测速度场 v；损失打分的是重建出来的「干净估计」x̂ = x_t + (1-t)·v
    # The model predicts a velocity v; the loss scores the reconstructed
    # clean estimate x̂ = x_t + (1-t)·v
    estimate = state[name] + (1 - times[name][..., None, None]) * velocity
    error    = (clean[name] - estimate) * mask[..., None]
    loss    += ((error ** 2).sum(dim=(-1, -2)) / tokens).mean()

本文件就是这三行的逐行复现，``[..., None, None]`` 的广播、``sum(dim=(-1,-2))`` 的
归约轴、以及模态之间**不加权直接相加**的写法都照搬。
This module is a line-by-line reproduction of those three lines: the
``[..., None, None]`` broadcast, the ``sum(dim=(-1, -2))`` reduction axes, and the
unweighted ``+=`` across modalities are all kept as-is.

时间约定是**推导出来的，不是猜的** / the time convention is DERIVED (契约 §1.2)
--------------------------------------------------------------------------------
把 rectified flow 的 ``x_t = (1-t)·x_0 + t·x_1`` 与 ``v = x_1 - x_0`` 代进上面的
``estimate``::

    x_t + (1-t)·v = (1-t)x_0 + t·x_1 + (1-t)x_1 - (1-t)x_0 = x_1

这个等式**当且仅当** t=0 是纯噪声、t=1 是干净数据时恒成立。所以:

    t = 0 → 纯噪声 / pure noise          t = 1 → 干净数据 / clean data
    x_t  = (1-t)·x_0 + t·x_1             v*   = x_1 - x_0  （沿路径为常数 / constant）
    x̂    = x_t + (1-t)·v                 采样沿 t: 0 → 1 积分 / sampling integrates 0 → 1

``clean_estimate`` 喂进真实速度必须**精确**返回 ``x_1``，``flow_matching_loss`` 必须
为 0 —— 这是测试逐点核对的不变量，也是整条约定的证明。
Feeding the true velocity into ``clean_estimate`` must return ``x_1`` and the loss must
be 0; the tests assert exactly that, and it is what pins the convention down.

两条模态 / the two modalities
------------------------------
    bb_ca          主链 CA 坐标（atom37 的第 1 号位，单位 **nm**）/ CA coords, atom37 index 1, nm
    local_latents  冻结 VAE 编码出来的潜变量 / latents from the frozen VAE

监督掩码只覆盖 CA 原子已解析的 token / the mask covers only tokens with a resolved CA.

⚠️ 官方 README 明确说明：这个损失**不包含**原生训练器的**序列损失**和**插入损失**。
    这里也**刻意不加** —— 补上它们就不再是在复现官方 Diffusers 路径的目标函数了。
⚠️ The official README states that this objective OMITS the native trainer's auxiliary
    SEQUENCE and INSERTION losses. They are deliberately left out here too: adding them
    would stop this being a reproduction of the official Diffusers-path objective.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块（以及整个 ``rfd4lab.model``）复现的是 RFD4-Proteina **公开文档里的架构与训练
目标**。它**不加载**官方的 435M 权重，参数量也**不**与上游逐位一致 —— 只有契约 §1.1
的两条恒等式是精确的。

**本文件分成界限分明的两部分，读的时候务必分清：**

1. ``clean_estimate`` / ``modality_loss`` / ``flow_matching_loss`` —— **官方目标函数**。
   损失是上游逐字公开的，所以这三个函数里**没有任何重构**，每一行都来自契约 §1.2
   引用的那段官方代码。

2. ``steric_violation_loss`` —— **本复现自己加的**几何约束，和官方无关。
   它不在官方目标函数里，权重设成 0 就完全不参与。加它的理由、实测证据和取值
   都写在它自己的 banner 注释里。

**This file has two clearly separated halves.** The first three functions ARE the official
objective, published verbatim, with no reconstruction. ``steric_violation_loss`` is THIS
REPRODUCTION'S OWN addition, is not part of the official objective, and vanishes entirely
at weight 0. Its rationale and measured evidence live in its own banner below.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "clean_estimate",
    "flow_matching_loss",
    "modality_loss",
    "steric_violation_loss",
]


def _broadcast_t(t: Tensor | float, like: Tensor) -> Tensor:
    """标量或 (B,) 的时间 -> 可与 like 相乘的形状 / reshape t to broadcast against `like`."""
    tt = torch.as_tensor(t, dtype=like.dtype, device=like.device)
    # 官方写的是 times[name][..., None, None]：(B,) 对上 (B, N, D)，补两个尾部单维。
    # 这里做成通用版本（补到 rank 对齐），标量 t 自然落到全 1，不需要特判 —— 行为在
    # (B,) + (B,N,D) 这个官方情形下与原式逐位一致。
    # The official line is times[name][..., None, None]: (B,) against (B, N, D), i.e. two
    # trailing singleton dims. This is the general form (pad until the ranks match), which
    # also covers a scalar t and is bit-identical to the original in the official case.
    while tt.ndim < like.ndim:
        tt = tt.unsqueeze(-1)
    return tt


def clean_estimate(state: Tensor, velocity: Tensor, t: Tensor) -> Tensor:
    """x̂ = x_t + (1-t)·v；state/velocity (B,N,D), t (B,) 或标量 -> (B,N,D) / official §1.2."""
    # ★ 整个训练目标的支点就是这一行 ★ 模型输出的是**速度场**，但损失从不直接打分速度，
    # 而是打分由速度重建出的干净估计。两者只差一个 (1-t) 的系数，可是这个系数让早期
    # （t 小、噪声大）的速度误差被放大，晚期（t→1）被压缩 —— 于是梯度天然偏向轨迹前段。
    # ★ This single line is the pivot of the objective ★ the model emits a VELOCITY, but
    # the loss never scores the velocity directly: it scores the clean estimate rebuilt
    # from it. The two differ only by a factor (1-t), yet that factor amplifies velocity
    # error early (small t, heavy noise) and shrinks it late (t -> 1), so the gradient
    # naturally weights the start of the trajectory more.
    return state + (1.0 - _broadcast_t(t, state)) * velocity


def modality_loss(
    clean: Tensor, state: Tensor, velocity: Tensor, t: Tensor, mask: Tensor
) -> Tensor:
    """一条模态的损失 / one modality: clean/state/velocity (B,N,D), t (B,), mask (B,N) -> () scalar."""
    estimate = clean_estimate(state, velocity, t)

    # mask[..., None] 把 (B,N) 的 token mask 广播到通道维。先乘 mask 再平方，顺序不能反:
    # padding 位置上的 (clean - estimate) 是任意的垃圾，平方之后再屏蔽虽然数值上也对，
    # 但 inf/NaN 的 padding 会先污染平方项，梯度一样坏掉。
    # mask[..., None] broadcasts the (B,N) token mask over the channel dim. Multiply BEFORE
    # squaring, not after: the residual at a padded position is arbitrary junk, and an
    # inf/NaN there would poison the square first and the gradient with it, even though
    # masking afterwards would look numerically fine.
    error = (clean - estimate) * mask[..., None].to(clean.dtype)

    # 每个样本的有效 token 数。clamp(min=1) 兜住「整条序列都是 padding」的退化样本:
    # 分子本来就是 0，分母换成 1 得到 0；不兜的话是 0/0 = NaN，而一个 NaN 会顺着
    # .mean() 把**整个 batch** 的损失变成 NaN。这和 attention 里用 finfo.min 而不是
    # -inf 是同一个理由：让退化输入安静地退化，而不是毁掉整步训练。
    # Valid tokens per sample. clamp(min=1) covers the degenerate all-padding row: the
    # numerator is already 0, so a denominator of 1 yields 0, whereas 0/0 would be NaN and
    # one NaN propagates through .mean() to poison the WHOLE batch. Same reasoning as
    # using finfo.min instead of -inf in attention: let degenerate input degrade quietly.
    tokens = mask.sum(dim=-1).to(error.dtype).clamp(min=1.0)

    # 归约轴照搬官方：sum(dim=(-1,-2)) 把 (B,N,D) 压成 (B,)，也就是**先按样本求和**、
    # 除以该样本自己的 token 数、最后才跨样本取平均。结果是每个**样本**权重相同，而不是
    # 每个 token 权重相同 —— 长短序列混在一个 batch 里时这两种写法并不等价。
    # Reduction axes exactly as upstream: sum(dim=(-1,-2)) collapses (B,N,D) to (B,), so we
    # sum per sample, divide by THAT sample's token count, and only then average across the
    # batch. Every SAMPLE carries equal weight, not every token — the two are not the same
    # thing once a batch mixes short and long chains.
    return ((error**2).sum(dim=(-1, -2)) / tokens).mean()


def flow_matching_loss(
    clean: dict[str, Tensor],
    state: dict[str, Tensor],
    velocity: dict[str, Tensor],
    times: dict[str, Tensor],
    mask: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """两条模态求和 / sum over modalities; dicts keyed by modality, mask (B,N) -> (scalar, parts)."""
    if not clean:
        raise ValueError("clean is empty: a loss over zero modalities is a bug, not an input")

    # 四个字典的键必须完全一致。官方那行是 `loss += ...` 在 clean 的模态上循环，所以
    # 少一条模态不会报错，只会**静默少一项损失** —— 另一种静默空转，和 LoRA 命中 0 个
    # 模块同一类错误。这里直接拦住。
    # The four dicts must agree exactly. The official `loss += ...` loops over the
    # modalities of `clean`, so a missing modality does not raise — it silently drops a
    # loss term. That is the same family of bug as a zero-match LoRA injection, so it is
    # refused here.
    expected = set(clean)
    for name, given in (("state", state), ("velocity", velocity), ("times", times)):
        if set(given) != expected:
            raise ValueError(
                f"modality keys disagree: clean has {sorted(expected)}, {name} has {sorted(given)}"
            )

    # 按 clean 的插入顺序遍历（dict 顺序稳定），让浮点求和顺序可复现。
    # Iterate in clean's insertion order (dict order is stable) so the floating-point
    # summation order is reproducible run to run.
    per_modality: dict[str, float] = {}
    terms: list[Tensor] = []
    for name in clean:
        term = modality_loss(clean[name], state[name], velocity[name], times[name], mask)
        terms.append(term)
        per_modality[name] = float(term.detach())

    # ★ 模态之间是**不加权**直接相加的 ★ 官方那行就是 `loss += ...`，没有 lambda。
    # 相对权重其实是被**单位**隐式决定的：bb_ca 是 nm 量级的坐标，local_latents 是冻结
    # VAE 的潜变量。这正是「坐标必须是 nm 而不是 Å」在这里不是风格问题的原因 ——
    # 换成 Å 等于把 bb_ca 这一项的权重放大 100 倍。
    # ★ The modalities are summed UNWEIGHTED ★ the official line is a bare `loss += ...`
    # with no lambda. The relative weight is set implicitly by the UNITS: bb_ca is in
    # nanometres, local_latents are frozen-VAE latents. That is why "coordinates are in nm,
    # not angstrom" is not a style question here — switching to angstrom would multiply the
    # bb_ca term's weight by 100.
    # torch.stack(...).sum() 而不是 Python 的 sum()：避免引入一个 int 0 的起始项，
    # 保证返回值在任何情况下都是 Tensor（并保留梯度）。
    # torch.stack(...).sum() rather than Python's sum(): no int 0 seed term, and the return
    # value is a Tensor carrying grad in every case.
    return torch.stack(terms).sum(), per_modality


# ==============================================================================================
# 立体冲突惩罚 / the steric violation term
#
# ⚠️⚠️ 这一项**不属于官方目标函数** ⚠️⚠️
# 官方 Diffusers 训练脚本的损失就是上面那条双模态 flow matching，README 还明确说明它
# **不含**原生训练器的序列损失与插入损失。本函数是**本复现自己加的**，和官方无关。
#
# 为什么要加：本复现是从零训练的，预算是分钟级而不是 GPU-月级。纯 MSE 目标对
# 「排斥体积」一无所知 —— 它只会把 x̂ 拉向目标结构，拟合误差就直接表现为残基互相穿插。
# 实测：3000 步之后键长已经很准（0.357 nm / 理想 0.380），但每条 96 残基设计仍有约
# 72 处冲突，而训练集本身是零冲突的。缺的不是数据，是一个**显式**的几何约束。
#
# ⚠️⚠️ NOT part of the official objective ⚠️⚠️ The official loss is the two-modality flow
# matching above, and its README states it omits even the native trainer's auxiliary
# sequence and insertion losses. This term is THIS REPRODUCTION'S OWN addition.
# Rationale: trained from scratch on a minutes-scale budget, a pure MSE objective knows
# nothing about excluded volume — fitting error shows up directly as residues passing
# through one another. Measured: bonds are accurate (0.357 nm vs 0.380 ideal) yet each
# 96-residue design still carries ~72 clashes, while the training set has zero. What is
# missing is an explicit geometric constraint, not more data.
#
# 想要严格忠实于官方目标：权重取 0，这一项就完全不参与。
# For strict fidelity to the official objective, set the weight to 0 and it vanishes.
# ==============================================================================================


def steric_violation_loss(
    coords: Tensor,
    mask: Tensor,
    *,
    d_min_nm: float = 0.38,
    separation: int = 2,
) -> Tensor:
    """软排斥：对 |i-j|>=separation 且距离 < d_min_nm 的 CA 对惩罚；coords (B,N,3) nm -> () 标量."""
    # 排除 |i-j| < separation：相邻 CA 被虚拟键锁在 0.38 nm 左右，拿排斥去罚它们等于
    # 和键长项打架。separation=2 与 geometry.clash_count 的 triu(k=2) 完全一致 ——
    # **哪些对参与**这件事两边口径相同。
    #
    # ⚠️ 但**阈值不同，而且是故意的** ⚠️
    #     训练惩罚:            d < 0.38 nm   （= 键长，本函数的 d_min_nm）
    #     评测 clash_count:    d < 0.32 nm
    # 留这 0.06 nm 的余量，是为了把模型推到判据**之外**，而不是刚好压在判据线上 ——
    # 训练目标恰好等于评测指标的话，模型学到的是"擦着及格线过"。
    # 说清楚这一点很重要：早先这里的注释声称两者"是同一个量"，那是**错的**。
    #
    # |i-j| < separation is excluded: consecutive CAs are held near 0.38 nm by the virtual
    # bond, so repelling them would fight the bond term. separation=2 matches
    # geometry.clash_count's triu(k=2), so WHICH PAIRS participate is identical.
    # ⚠️ The THRESHOLDS differ, deliberately: training penalises below 0.38 nm (the bond
    # length) while clash_count reports below 0.32 nm. That 0.06 nm margin pushes the model
    # clear of the evaluation boundary instead of onto it — training exactly on the metric
    # teaches a model to scrape past it. An earlier version of this comment claimed the two
    # were "the same quantity", which was simply false.
    n = coords.shape[1]
    diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B,N,N,3)
    # +eps 再开方：d=0 处 sqrt 的梯度是 inf，两个残基完全重合时会直接把训练炸成 nan。
    # 这不是理论风险 —— padding 位置常常就是全零，彼此距离精确为 0。
    # sqrt(+eps): the gradient of sqrt at d=0 is infinite, and padded positions are
    # routinely all-zero, i.e. exactly coincident. Without the epsilon this is a nan.
    dist = torch.sqrt((diff * diff).sum(-1) + 1e-8)  # (B,N,N)

    idx = torch.arange(n, device=coords.device)
    far_enough = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= separation  # (N,N)
    both_real = mask.unsqueeze(1) & mask.unsqueeze(2)  # (B,N,N)
    pair_mask = both_real & far_enough.unsqueeze(0)

    # 单边 hinge：只罚「太近」，从不奖励「更远」。奖励远离会把结构推散，
    # 而紧致度已经由重建项负责 —— 两个目标各管一件事，不要互相覆盖。
    # One-sided hinge: penalise too-close only, never reward far-apart. Rewarding
    # separation would inflate the structure, and compactness is already the
    # reconstruction term's job. One objective, one responsibility.
    violation = torch.clamp(d_min_nm - dist, min=0.0) ** 2
    violation = violation * pair_mask.to(violation.dtype)

    # 按**实际参与的对数**归一化，而不是 N²：否则同一个 batch 里短链的惩罚会被
    # padding 稀释，长链被过度加权，等效学习率随链长漂移。
    # Normalise by the number of participating PAIRS, not N^2: otherwise padding dilutes
    # short chains and over-weights long ones, drifting the effective learning rate.
    n_pairs = pair_mask.sum(dim=(-1, -2)).clamp_min(1).to(violation.dtype)
    return (violation.sum(dim=(-1, -2)) / n_pairs).mean()
