# -*- coding: utf-8 -*-
"""
rfd4lab.model.train —— 两阶段训练循环 / the two-stage training loop
====================================================================

这是什么 / What this is
------------------------
在 ``synthetic.SyntheticBackbones`` 上，用**官方两模态流匹配目标**训练一个
``tiny()`` 规模的 RFD4-Proteina。两个阶段严格照搬上游的微调契约：

    阶段 1 / stage 1   自编码器重建预训练 ``steps // 4`` 步
                       pre-train the autoencoder for ``steps // 4`` reconstruction steps
    阶段 2 / stage 2   ★ 冻结自编码器 ★ 只训 transformer 的速度场；VAE 从此只负责
                       把结构编码成 ``local_latents`` 监督目标
                       ★ FREEZE the autoencoder ★ and train only the transformer's
                       velocity field; the VAE now only encodes targets

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
契约 §1.2 的官方损失，逐字引自上游 ``rfd4_diffusers_demo.py`` 的模块头：
The official objective of contract §1.2, quoted verbatim from the upstream module
header of ``rfd4_diffusers_demo.py``::

    estimate = state[name] + (1 - times[name][..., None, None]) * velocity
    error    = (clean[name] - estimate) * mask[..., None]
    loss    += ((error ** 2).sum(dim=(-1, -2)) / tokens).mean()

两条模态 / the two modalities:

    bb_ca          主链 CA 坐标（atom37 的第 1 号位，单位 **nm**）
                   backbone CA coordinates (atom37 index 1, **nanometres**)
    local_latents  **冻结** VAE 编出来的潜变量 / latents from the **frozen** VAE

以及上游 ``inspect`` 里那句决定本模块结构的话：
and the one upstream line that dictates this module's shape:

    「微调时 VAE 全程冻结，只用来把结构编码成潜变量。」
    "The VAE stays frozen during fine-tuning; it only encodes targets."

官方 README 明确说明：这个损失**不包含**原生训练器的序列损失和插入损失 ——
本模块同样不包含（契约 §1.2 / §4.7）。

⚠️ 但本模块**确实多了一项官方没有的东西** ⚠️
   ``steric_weight``（默认非零）会把 ``losses.steric_violation_loss`` 加进总损失。
   那是**本复现自己加的**几何约束，不属于官方目标函数，理由与实测证据写在
   ``losses.py`` 里它自己的 banner 和 ``docs/results.md``。设成 0 就完全退回官方目标。
   另外训练期的时间 t 走的是 **logit-normal** 分布而非均匀分布（见 ``_stratified_times``），
   这同样是本复现的选择，上游没有公布训练期 t 的分布。
⚠️ This module DOES add something the official objective has not: ``steric_weight``
   (non-zero by default) adds ``losses.steric_violation_loss``. It is this reproduction's
   own geometric constraint; set it to 0 to fall back to the official objective exactly.
   Training-time t is also logit-normal rather than uniform (see ``_stratified_times``) —
   again this reproduction's choice; upstream publishes no training-time distribution.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块复现的是**公开文档里的架构与训练目标**。它**不加载**官方的 435M 权重，
参数量也**不**与上游逐位一致 —— 只有契约 §1.1 的两条恒等式是精确复现的。
这里训练的是 ``config.tiny()``（CPU 几分钟）或 ``config.laptop()``，不是
``official()``：178M 的 transformer 在合成数据上从零训几分钟不会收敛，而且那是
**上游权重的形状**，本来就不该从头训。
This module reproduces the DOCUMENTED architecture and training objective. It does
NOT load the official 435M weights and its parameter count is NOT bit-identical to
upstream — only the two §1.1 identities are exact. What trains here is ``tiny()`` (or
``laptop()``), never ``official()``.

⚠️ 本模块里哪些东西是重构 / what in THIS module is a reconstruction ⚠️
上游**没有**公布训练配方的任何一项：优化器、学习率曲线、梯度裁剪阈值、训练期 t 的
采样分布、两阶段的步数划分。逐条都在下面用 ``# ⚠️ 重构 / RECONSTRUCTION:`` 标注。
被复现的是**目标函数**和**冻结契约**，不是超参。
Upstream publishes NO part of the training recipe: optimizer, LR curve, clip
threshold, the training-time distribution of t, the stage split. Each is flagged
below with ``# ⚠️ 重构 / RECONSTRUCTION:``. What is reproduced is the OBJECTIVE and
the FREEZING CONTRACT, not the hyper-parameters.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from rfd4lab.model.autoencoder import RFD4ProteinaAutoencoder
from rfd4lab.model.config import RFD4Config, tiny
from rfd4lab.model.losses import (
    clean_estimate,
    flow_matching_loss,
    steric_violation_loss,
)
from rfd4lab.model.scheduler import RFD4ProteinaScheduler
from rfd4lab.model.synthetic import SyntheticBackbones
from rfd4lab.model.transformer import RFD4ProteinaTransformer

__all__ = [
    "MODALITIES",
    "TrainHistory",
    "load",
    "save",
    "train",
]


# =============================================================================
# 模块常量 / module constants
# =============================================================================

#: 官方目标求和的两条模态，顺序固定 —— 日志列、history 字段、checkpoint 都按它排。
#: The two modalities the official objective sums over. The order is fixed so the log
#: columns, the history fields and the checkpoints all line up.
MODALITIES: tuple[str, str] = ("bb_ca", "local_latents")

# ⚠️ 重构 / RECONSTRUCTION: 下面四个训练旋钮上游一个都没公布。它们是本复现为了在
# CPU 上几分钟内稳定收敛而选的常规值，不是 RFD4-Proteina 的官方配方 —— 不要引用。
# None of these four is published upstream. They are ordinary values chosen so this
# reproduction converges in CPU-minutes, NOT the official RFD4-Proteina recipe.

#: 梯度裁剪的全局范数上限。流匹配损失按 (1-t)² 加权（见 ``_WHY_WINDOW_MEAN``），
#: t≈0 的样本梯度比 t≈1 的大两个数量级，不裁剪时偶发的大步会把刚学到的东西抹掉。
#: Global grad-norm cap. The objective weights velocity error by (1-t)², so a batch
#: drawn near t=0 carries ~100x the gradient of one near t=1; without clipping those
#: outlier steps undo what the previous hundred learned.
GRAD_CLIP_NORM: float = 1.0

#: 线性 warmup 占总步数的比例。AdamW 的二阶矩在头几十步还没估准，满学习率直接上会
#: 让 pair 轨道（O(N²)，初始化后方差最大的一支）先发散。
#: Linear-warmup fraction. AdamW's second moment is still mis-estimated for the first
#: few dozen steps, and the pair track is the branch that blows up first.
WARMUP_FRACTION: float = 0.1

#: AdamW 的解耦权重衰减。
#: Decoupled weight decay for AdamW.
WEIGHT_DECAY: float = 0.01

#: 预编码 latent bank 时的分块大小，纯粹为了峰值内存，不影响结果（VAE 已冻结，
#: 逐块编码与整批编码逐位相同）。
#: Chunk size when pre-encoding the latent bank: a peak-memory knob only. The VAE is
#: frozen, so chunked and whole-batch encoding are bit-identical.
_ENCODE_CHUNK: int = 64

#: ``SyntheticBackbones`` 的默认链长下界 —— 契约 §4.9 把它钉成 n_min=48，所以这里引用的
#: 是契约常量，不是在抄实现细节。``_build_bank`` 用它把下界夹到 crop 以内。
#: The default lower bound on chain length in ``SyntheticBackbones``. Contract §4.9 pins it
#: at n_min=48, so this references a contract constant rather than copying an implementation
#: detail. ``_build_bank`` uses it to clamp the lower bound into the crop window.
_DATASET_N_MIN: int = 48

#: checkpoint 的三个文件名；``save`` / ``load`` 共用，避免两处字符串漂移。
#: The three checkpoint filenames, shared by ``save`` / ``load`` so they cannot drift.
_TRANSFORMER_FILE: str = "transformer.pt"
_AUTOENCODER_FILE: str = "autoencoder.pt"
_HISTORY_FILE: str = "history.json"


# =============================================================================
# 训练日志 / the training log
# =============================================================================


@dataclass
class TrainHistory:
    """阶段 2 的日志点（每个 log_every 一条）+ 整跑墙钟秒数 / logged points of stage 2."""

    # ★ 这里记的是**窗口均值**，不是那一步的瞬时值 ★
    # 理由是目标函数本身：把 x̂ = x_t + (1-t)·v 代回去，
    #     clean - x̂ = (1-t)·(v* - v̂)
    # 所以每步损失被 (1-t)² 加权，t 是随机抽的 —— 单步数字主要在讲「这批抽到了多大的
    # t」，而不是「模型学得怎么样」。按窗口取均值后曲线才读得懂、才能回答「降了没有」。
    # ★ These are WINDOW MEANS, not instantaneous values ★ Substituting the official
    # x̂ = x_t + (1-t)·v back into the error gives clean - x̂ = (1-t)·(v* - v̂), so every
    # step is weighted by (1-t)² with t drawn at random. A single step's number mostly
    # reports which t it drew, not how the model is doing. Averaging over the logging
    # window is what makes the curve readable and "did it go down?" answerable.
    steps: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    bb_ca: list[float] = field(default_factory=list)
    local_latents: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    #: 立体冲突项（本复现自加，非官方）/ the steric term: this repo's addition
    steric: list[float] = field(default_factory=list)

    # 整跑墙钟，**含**阶段 1 和合成数据构建 —— 契约 §4.11 的 3 分钟性能闸门量的就是它。
    # Whole-run wall clock, INCLUDING stage 1 and the synthetic-data build: this is the
    # number the contract §4.11 performance gate is about.
    seconds: float = 0.0


# =============================================================================
# 内部工具 / internals
# =============================================================================


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    """第 step 步（从 1 数）的学习率：线性 warmup 后余弦退火到 0 / warmup-then-cosine LR."""
    # ⚠️ 重构 / RECONSTRUCTION: 曲线形状是通行约定，上游未公布。
    # ⚠️ The curve shape is the common convention; upstream publishes none of it.
    if step <= warmup:
        # max(1, ·) 兜住 warmup==0：没有它，steps 很小的冒烟跑会除零。
        # max(1, ·) guards warmup==0, which a tiny smoke run would otherwise divide by.
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _masked_mse(target: Tensor, pred: Tensor, mask: Tensor) -> Tensor:
    """掩码重建损失，(B,N,D) 对 (B,N) -> 标量 / masked reconstruction loss, stage 1 only."""
    # ★ 归一方式与 losses.modality_loss **逐字相同** ★ 对 (-1,-2) 求和再除以真实 token
    # 数、最后取 batch 均值。这样阶段 1 的 recon 和阶段 2 的 loss 在同一个量纲上，日志
    # 两行可以直接对比。不直接调 modality_loss，是因为它的签名是流匹配的
    # (clean, state, velocity, t, mask)，而这里只是一个纯重建误差，没有速度场。
    # ★ The normalisation is verbatim losses.modality_loss ★ sum over (-1,-2), divide by
    # the real token count, mean over the batch — so stage 1 and stage 2 print numbers
    # on the same scale. modality_loss itself is not reused because its signature is
    # flow-matching (clean, state, velocity, t, mask) and this is a plain reconstruction.
    #
    # clamp_min(1) 兜住全 padding 的样本：合成数据集不会产生这种样本，但除零会静默地
    # 把 nan 传遍整个 batch，代价远高于一次 clamp。
    # clamp_min(1) guards an all-padding row: the synthetic dataset never emits one, but
    # a division by zero would spread nan through the whole batch in silence.
    tokens = mask.sum(dim=-1).clamp_min(1).to(target.dtype)
    err = (target - pred) * mask[..., None]
    return ((err**2).sum(dim=(-1, -2)) / tokens).mean()


#: logit-normal 时间warp 的参数 / parameters of the logit-normal time warp.
#: mu=0 把中位数留在 t=0.5；sigma=1 是 SD3 用的宽度。两者都是**重构**，上游没公布
#: 训练期 t 的分布 —— 选它们的依据是实测（见 _stratified_times 里的数字）。
#: Both are RECONSTRUCTIONS: upstream publishes no training-time distribution for t.
#: 立体冲突项的默认权重。⚠️ 这一项**不在官方目标函数里**，是本复现自己加的，
#: 见 losses.steric_violation_loss 的说明。设成 0.0 就退回严格忠实于官方的目标。
#: ★ 200 这个数是实测扫出来的，不是拍脑袋 ★（laptop 预设，1500 步，96 残基，4 个种子）
#:     权重      键长 nm   Rg 比值   冲突数
#:        0      0.374     0.91     66.5      ← 只有重建项
#:      0.5      0.374     0.91     66.5      ← 本项量级约 1e-4，淹没在 0.17 的 bb_ca 损失里
#:      200      0.395     1.02     24.2      ← 采用
#:     1000      0.402     1.10     10.8      ← 冲突更少，但链被推散了（Rg 1.10）
#: 选 200 是因为它把 Rg 推到 1.02（理想 1.00）同时砍掉 64% 的冲突；1000 虽然冲突更少，
#: 却把回旋半径顶到 1.10、键长顶到 0.402，用两个更硬的物理指标去换一个软指标，不划算。
#: Measured, not guessed (laptop preset, 1500 steps, 96 residues, 4 seeds): weight 0 and
#: 0.5 are indistinguishable because the term is ~1e-4 against a 0.17 bb_ca loss; 200 puts
#: Rg at 1.02 (ideal 1.00) and removes 64% of clashes; 1000 removes more clashes but
#: inflates Rg to 1.10 and the bond to 0.402, trading two harder physical targets for a
#: softer one.
#: Default weight of the steric term. NOT part of the official objective — this
#: reproduction's own addition. 0.0 restores strict fidelity. The value comes from a
#: measured sweep, not from taste.
_STERIC_WEIGHT: float = 200.0

_T_LOGIT_MU: float = 0.0
_T_LOGIT_SIGMA: float = 1.0
#: 把 u 夹离 0/1，否则 ndtri 返回 ±inf，sigmoid 之后 t 恰好是 0 或 1。
#: t=0 让损失权重 (1-t)² 退化成 1 却没有任何信息，t=1 则梯度恒为 0 —— 两端都是浪费。
#: Keep u off the endpoints: ndtri would return +-inf there.
_T_WARP_EPS: float = 1e-6


def _stratified_times(batch: int, generator: torch.Generator, device: torch.device) -> Tensor:
    """一批分层后再经 logit-normal 变换的时间 t∈(0,1)，形状 (batch,) / stratified, logit-normal warped."""
    # ⚠️ 重构 / RECONSTRUCTION: 上游没公布训练期 t 的分布。这里取 [0,1] 均匀 —— 流匹配
    # 的标准选择，也是唯一与「v* 沿路径恒定」这条约定一致的无偏选择（契约 §1.2）。
    # ⚠️ Upstream publishes no training-time distribution for t. Uniform on [0,1] is the
    # standard flow-matching choice and the one consistent with "v* is constant along
    # the path" (contract §1.2).
    #
    # 分层（第 i 个样本落在第 i 个等宽桶里）是**方差缩减**，期望与朴素均匀完全相同：
    # 损失按 (1-t)² 加权，朴素抽样下一个 batch 可能整批落在 t≈1，那一步几乎没有梯度。
    # 分层保证每个 batch 都覆盖整条时间轴，于是梯度稳、曲线干净、不改变目标。
    # Stratifying (sample i lands in bucket i) is pure variance reduction with an
    # identical expectation: because the loss is (1-t)²-weighted, a naive batch can land
    # entirely near t=1 and carry almost no gradient. Stratification makes every batch
    # span the whole axis — steadier gradients, cleaner curves, same objective.
    u = torch.rand(batch, generator=generator, device=device)
    u = (torch.arange(batch, device=device, dtype=u.dtype) + u) / batch

    # ⚠️ 重构 / RECONSTRUCTION: 在分层均匀之上再套一个 **logit-normal 时间warp**。
    #
    # 为什么不是纯均匀 —— 这是实测逼出来的，不是照搬论文：
    # 用纯均匀 t 训 3000 步（laptop 预设，RTX 5000 Ada），损失在第 ~480 步就压平在
    # 0.66 不再下降，而采出来的设计是「键长对、全局塌掉」：
    #     CA-CA 0.375 nm（理想 0.380，好）
    #     Rg 比值 0.70（应为 1.00，塌成一团）
    #     冲突 125 处 / 96 残基
    # 原因在目标函数本身：t→0 时 x_t 几乎是纯噪声，此时 E[x_1|x_t] 就是**所有合法
    # 折叠的平均**，也就是一个球。均匀抽样把将近一半的训练预算花在这段几乎不可学
    # 的区间上，模型于是学会了输出那个平均值 —— 塌陷正是这么来的。
    #
    # Measured, not cargo-culted: with uniform t the loss plateaued at step ~480 and the
    # designs came out with correct bonds but a collapsed globule (Rg ratio 0.70, 125
    # clashes). At t -> 0 the MSE-optimal target IS the mean over all valid folds — a
    # ball — so uniform t spends half the budget teaching the model to emit that ball.
    #
    # logit-normal（SD3 / Flux 等现代流匹配模型的标准做法）把密度压向中段 t，
    # 也就是结构真正成形、梯度真正有信息的那一段。mu=0 → 中位数 t=0.5。
    # The logit-normal schedule concentrates density on mid t, where structure actually
    # forms. mu=0 keeps the median at 0.5.
    u = u.clamp(_T_WARP_EPS, 1.0 - _T_WARP_EPS)
    t = torch.sigmoid(_T_LOGIT_MU + _T_LOGIT_SIGMA * torch.special.ndtri(u))

    # 打散，免得 t 与 batch 内的样本下标相关（多 worker / shuffle 时这类相关最难发现）。
    # Shuffle so t does not correlate with the within-batch sample index.
    return t[torch.randperm(batch, generator=generator, device=device)]


def _build_bank(
    n_samples: int, crop: int, seed: int, device: torch.device, n_min: int | None = None
) -> tuple[Tensor, Tensor]:
    """一次性物化合成数据集 -> ((N,crop,3) nm 坐标, (N,crop) bool mask) / materialise the dataset."""
    # ★ 为什么一次性摊平，而不是每步走 DataLoader ★
    # 1) ``SyntheticBackbones`` 本身就确定且带缓存，物化不改变任何数值；
    # 2) 每步 __getitem__ + torch.stack 是纯 Python 开销，在 CPU 上和一次前向同量级；
    # 3) Windows 上 DataLoader 的多进程 worker 要 spawn，启动成本比整段训练还贵。
    # 摊平之后每步只剩一次 index_select —— 这是契约 §4.11 三分钟闸门的主要来源。
    # ★ Why materialise instead of a per-step DataLoader ★ (1) SyntheticBackbones is
    # already deterministic and cached, so this changes no number; (2) a per-step
    # __getitem__ + torch.stack is pure Python overhead, comparable to a forward pass on
    # CPU; (3) DataLoader workers must spawn on Windows, costing more than the whole run.
    # Afterwards each step is one index_select, which is most of the §4.11 budget.
    #
    # ★ 下界必须跟着 crop 夹 ★ SyntheticBackbones 在 crop < n_min 时**直接抛错**，而契约
    # §5 的冒烟用例正是 train(..., crop=32)：不夹，那条测试连数据集都建不出来。夹到 crop
    # 之后链长退化成「正好塞满窗口」，而不是在链中间砍一刀留下假接缝（数据集 __getitem__
    # 里 min(n_max, crop) 那段解释了同一件事）。crop >= 48 时这行什么也不改。
    # ★ The lower bound must follow crop ★ SyntheticBackbones RAISES when crop < n_min, and
    # the contract §5 smoke case is exactly train(..., crop=32) — without this clamp that
    # test cannot even build its dataset. Clamped, the chain length degrades to "exactly
    # fills the window" instead of being cut mid-fold (the same reasoning as the dataset's
    # own min(n_max, crop)). For crop >= 48 this line changes nothing.
    # ★ n_min 为什么值得单独开出来 ★ 实测证据：
    # 默认 n_min=48 / n_max=96 时，模型在 n=96 上采出来的设计 Rg 比值只有 0.79-0.83，
    # 系统性偏小。0.82 ≈ expected_rg(64)/expected_rg(96) —— 也就是说模型把"训练集里
    # 各种长度的平均紧致度"套到了 96 残基上，于是整条链被压得过密，连带把冲突数顶到
    # 每条约 70 处。把训练长度钉死在 crop 上，这个长度平均就消失了。
    # ★ Why n_min is exposed ★ measured: with the default 48-96 range the designs come out
    # at Rg ratio 0.79-0.83 — and 0.82 is almost exactly expected_rg(64)/expected_rg(96).
    # The model was applying the training set's AVERAGE compactness to a 96-residue chain,
    # over-packing it and driving ~70 clashes per design. Pinning the training length to
    # crop removes that averaging.
    # ⚠️ 上界也必须跟着 crop 夹 ⚠️ SyntheticBackbones 的 n_max 默认是 96。只夹下界的话：
    #   · crop < 96 时，数据集仍想抽到 96 残基的链，塞不进 crop 的窗口；
    #   · crop > 96 时，n_min=crop 会大于 n_max=96，构造函数直接抛 ValueError。
    # 定长训练（n_min == crop）本来就是靠"上下界都等于 crop"实现的 —— 只夹一边，
    # 换个设计长度就会悄悄把长度平均那个 bug 放回来，而那正是本仓库刚修掉的东西。
    # ⚠️ The UPPER bound must follow crop too: n_max defaults to 96, so clamping only the
    # lower bound either asks for chains too long for the window (crop < 96) or makes
    # n_min > n_max and raises (crop > 96). Fixed-length training IS "both bounds equal
    # crop"; clamping one side silently reintroduces the length-averaging bias at any
    # design length other than 96 — the very bug this repo just fixed.
    lo = min(_DATASET_N_MIN if n_min is None else n_min, crop)
    dataset = SyntheticBackbones(n_samples, n_min=lo, n_max=crop, seed=seed, crop=crop)
    items = [dataset[i] for i in range(n_samples)]
    coords = torch.stack([item["bb_ca"] for item in items]).to(device)
    mask = torch.stack([item["mask"] for item in items]).to(device)
    # "ss" 标签只有可视化用得上，训练目标里没有序列项（官方 README：不含序列损失），
    # 所以这里丢掉，不让它占着内存。
    # The "ss" labels are for the viz only — the objective carries no sequence term
    # (official README: no sequence loss) — so they are dropped rather than kept around.
    return coords, mask


def _encode_bank(autoencoder: RFD4ProteinaAutoencoder, coords: Tensor, mask: Tensor) -> Tensor:
    """冻结 VAE 把整个数据集编码成 local_latents 监督目标 -> (N,crop,latent_dim)."""
    # ★ 为什么能预编码一次 ★ 因为 VAE 已经 freeze()：requires_grad_(False) + eval()，
    # 对固定输入是确定映射。于是「每步跑一次 VAE 前向」变成「整跑跑一次」——
    # 阶段 2 每步省下一个与 transformer 同量级的前向，这是性能闸门的另一半。
    # 语义上完全等价：上游微调期 VAE 本来就只是个固定的目标编码器。
    # ★ Why one pass is enough ★ freeze() means requires_grad_(False) + eval(), so the
    # VAE is a fixed deterministic map. "One VAE forward per step" becomes "one per run",
    # saving a transformer-sized forward every step — the other half of the budget. It is
    # exactly equivalent: upstream the VAE is a fixed target encoder during fine-tuning.
    with torch.no_grad():
        chunks = [
            autoencoder.encode(coords[i : i + _ENCODE_CHUNK], mask[i : i + _ENCODE_CHUNK])
            for i in range(0, coords.shape[0], _ENCODE_CHUNK)
        ]
    return torch.cat(chunks)


# =============================================================================
# 训练 / training
# =============================================================================


def train(
    *,
    config: RFD4Config | None = None,
    steps: int = 400,
    batch_size: int = 8,
    lr: float = 3e-4,
    n_samples: int = 512,
    seed: int = 0,
    device: str = "cpu",
    crop: int = 96,
    n_min: int | None = None,
    steric_weight: float = _STERIC_WEIGHT,
    log_every: int = 20,
    out_dir: Path | None = None,
    progress: bool = True,
) -> tuple[RFD4ProteinaTransformer, RFD4ProteinaAutoencoder, TrainHistory]:
    """两阶段训练 tiny()：先重建预训 VAE steps//4 步再冻结，然后训速度场；副作用见下。"""
    # 副作用 / side effects:
    #   · 调 torch.manual_seed(seed) —— 权重初始化走全局 RNG，不可复现的唯一来源；
    #   · out_dir 非空时在那里写三个 checkpoint 文件；
    #   · progress=True 时往 stdout 打进度行。
    #   · calls torch.manual_seed(seed); writes checkpoints when out_dir is given;
    #     prints to stdout when progress=True.
    if steps < 1:
        raise ValueError(f"steps 必须 >= 1 / must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size 必须 >= 1 / must be >= 1, got {batch_size}")
    if n_samples < 1:
        raise ValueError(f"n_samples 必须 >= 1 / must be >= 1, got {n_samples}")
    if log_every < 1:
        raise ValueError(f"log_every 必须 >= 1 / must be >= 1, got {log_every}")

    cfg = tiny() if config is None else config
    dev = torch.device(device)
    started = time.perf_counter()

    # ★ 两个随机源，分工明确 ★
    # 全局种子只管**权重初始化**：nn.Linear 的 reset_parameters 不收 generator，想让
    # 初始权重可复现就只能钉全局 RNG。采样端（批下标、t、噪声）走独立的 Generator，
    # 这样别处动了全局 RNG 也不会把这一跑的数据流搅乱 —— 对照 scheduler.step 的
    # generator 参数，整个包对「可复现」的处理是一致的。
    # ★ Two independent sources of randomness ★ The global seed covers WEIGHT INIT only,
    # because nn.Linear.reset_parameters takes no generator. Everything sampled per step
    # (batch indices, t, noise) draws from a private Generator, so unrelated global-RNG
    # use elsewhere cannot perturb this run's data stream. Same stance as the explicit
    # generator argument on scheduler.step.
    torch.manual_seed(seed)
    model = RFD4ProteinaTransformer(cfg.transformer).to(dev)
    autoencoder = RFD4ProteinaAutoencoder(cfg.autoencoder).to(dev)
    generator = torch.Generator(device=dev).manual_seed(seed)

    if progress:
        print(
            f"[init] transformer {model.num_parameters():,} 参数/params  "
            f"vae {autoencoder.num_parameters():,}  device={dev}  crop={crop}"
        )
        print(f"[data] 构建 {n_samples} 条合成主链 / building {n_samples} backbones ...")

    coords, mask = _build_bank(n_samples, crop, seed, dev, n_min)
    if progress:
        print(f"[data] 就绪 / ready  {time.perf_counter() - started:6.1f}s")

    # ── 阶段 1：自编码器重建预训练 / stage 1: autoencoder reconstruction ──────────
    # ⚠️ 重构 / RECONSTRUCTION: steps//4 这个划分来自本仓库的契约 §4.11，不是上游数字。
    # 上游根本没有这一步：官方微调拿的是**已经训好的** 257M VAE，直接冻结。本复现没有
    # 权重，所以必须先把潜空间训出个样子 —— 一个随机初始化的 VAE 虽然也是个合法的固定
    # 编码器（随机投影），但它的 latent 几乎不含结构信息，阶段 2 会白训一条模态。
    # ⚠️ The steps//4 split comes from this repo's contract §4.11, not from upstream. There
    # is no such stage upstream: official fine-tuning starts from an ALREADY-TRAINED 257M
    # VAE and simply freezes it. This reproduction has no weights, so the latent space has
    # to be given some structure first — a randomly initialised VAE is still a valid fixed
    # encoder (a random projection), but its latents carry almost no structural signal and
    # one of the two modalities would be learning noise.
    ae_steps = steps // 4
    if ae_steps > 0:
        ae_opt = torch.optim.AdamW(autoencoder.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        ae_warmup = max(1, round(ae_steps * WARMUP_FRACTION))
        ae_window = 0.0
        ae_seen = 0
        for step in range(1, ae_steps + 1):
            index = torch.randint(0, n_samples, (batch_size,), generator=generator, device=dev)
            batch_coords, batch_mask = coords[index], mask[index]
            recon, _ = autoencoder(batch_coords, batch_mask)
            ae_loss = _masked_mse(batch_coords, recon, batch_mask)

            ae_lr = _cosine_lr(step, ae_steps, lr, ae_warmup)
            for group in ae_opt.param_groups:
                group["lr"] = ae_lr
            ae_opt.zero_grad(set_to_none=True)
            ae_loss.backward()
            torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), GRAD_CLIP_NORM)
            ae_opt.step()

            ae_window += float(ae_loss.detach())
            ae_seen += 1
            # 第 1 步、每 log_every 步、最后一步都打 —— 最后一步必打，否则 steps 比
            # log_every 小的冒烟跑会一行日志都没有。
            # Log step 1, every log_every, and ALWAYS the last step: without the last a
            # smoke run with steps < log_every would emit nothing at all.
            if progress and (step == 1 or step % log_every == 0 or step == ae_steps):
                print(
                    f"[vae ] {step:>5}/{ae_steps}  recon {ae_window / ae_seen:.4e}  "
                    f"lr {ae_lr:.2e}  {time.perf_counter() - started:6.1f}s"
                )
                ae_window, ae_seen = 0.0, 0

    # ★ 冻结 —— 这一行就是上游的微调契约 ★
    # 「微调时 VAE 全程冻结，只用来把结构编码成潜变量。」freeze() 同时做
    # requires_grad_(False) 和 eval()，所以它之后 VAE 既不会收梯度，也不会再有训练期行为。
    # ★ This single line IS the upstream fine-tuning contract ★ "The VAE stays frozen
    # during fine-tuning; it only encodes targets." freeze() does requires_grad_(False)
    # and eval(), so from here the VAE takes no gradient and has no train-mode behaviour.
    autoencoder.freeze()
    latents = _encode_bank(autoencoder, coords, mask)

    # ── 阶段 2：官方两模态流匹配 / stage 2: the official two-modality objective ────
    # 两条模态各有自己的调度器，噪声形状完全不同（契约 §1：1/t+log vs tan+power），
    # 但它们共享同一批 mask 和同一个 batch —— 上游也是两个同类实例，不是两套模型。
    # Each modality carries its own scheduler with a different noise shape (contract §1:
    # 1/t+log vs tan+power) while sharing one batch and one mask — upstream likewise
    # instantiates the SAME scheduler class twice.
    schedulers = {
        "bb_ca": RFD4ProteinaScheduler(cfg.bb_ca_scheduler),
        "local_latents": RFD4ProteinaScheduler(cfg.local_latents_scheduler),
    }
    clean_bank = {"bb_ca": coords, "local_latents": latents}

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    warmup = max(1, round(steps * WARMUP_FRACTION))
    history = TrainHistory()
    window = {"loss": 0.0, "bb_ca": 0.0, "local_latents": 0.0, "steric": 0.0}
    seen = 0

    for step in range(1, steps + 1):
        index = torch.randint(0, n_samples, (batch_size,), generator=generator, device=dev)
        batch_mask = mask[index]

        clean: dict[str, Tensor] = {}
        state: dict[str, Tensor] = {}
        times: dict[str, Tensor] = {}
        for name in MODALITIES:
            clean[name] = clean_bank[name][index]
            # ★ 每条模态**各自**抽 t ★ 这是官方损失里 times 是个 dict 的原因：
            # 两条模态在同一步可以处在时间轴上完全不同的位置。共用一个 t 会让模型永远
            # 看不到「坐标已经清晰但潜变量还很噪」这类组合，而采样时两条调度器的噪声
            # 形状不同，这类组合恰恰一直在发生。
            # ★ Each modality draws its OWN t ★ which is why `times` is a dict in the
            # official loss: at one step the two modalities may sit at completely
            # different points on the time axis. Sharing one t would never show the model
            # "coordinates already sharp while latents are still noisy" — yet because the
            # two schedulers have different noise shapes, that case occurs constantly at
            # sampling time.
            times[name] = _stratified_times(batch_size, generator, dev)
            # 用 empty_like().normal_(generator=...) 而不是 randn_like：randn_like 不收
            # generator，而本跑的可复现性全靠这一个 Generator。与 scheduler.step 同理。
            # empty_like().normal_(generator=...) because randn_like takes no generator,
            # and this run's reproducibility rests on that one Generator. As in
            # scheduler.step.
            noise = torch.empty_like(clean[name]).normal_(generator=generator)
            state[name] = schedulers[name].add_noise(clean[name], noise, times[name])

        # recycle_depth=1：训练期只走一遍 trunk。上游把 recycle 当**采样**旋钮用（60 步
        # 共 180 次 trunk），训练期加深只会线性地变慢而不改变目标。
        # recycle_depth=1: one trunk pass while training. Upstream uses recycling as a
        # SAMPLING knob (180 trunk passes over 60 steps); deepening it here would only
        # scale the cost linearly without changing the objective.
        velocity = model(
            bb_ca=state["bb_ca"],
            local_latents=state["local_latents"],
            t_bb_ca=times["bb_ca"],
            t_local_latents=times["local_latents"],
            mask=batch_mask,
            recycle_depth=1,
        )
        loss, parts = flow_matching_loss(clean, state, velocity, times, batch_mask)

        # ⚠️ 官方目标到上一行为止 ⚠️ 下面这一项是本复现自加的几何约束。
        # 它打分的是**干净估计** x̂ = x_t + (1-t)·v，而不是带噪状态 —— 只有 x̂ 才声称
        # 自己是一个合法结构，对 x_t 罚排斥体积是没有意义的（它本来就该是乱的）。
        # ⚠️ The official objective ends on the line above ⚠️ What follows is this
        # reproduction's own geometric constraint. It scores the CLEAN ESTIMATE
        # x̂ = x_t + (1-t)·v, never the noisy state: only x̂ claims to be a valid
        # structure, and penalising excluded-volume on x_t would be meaningless.
        steric_value = 0.0
        if steric_weight > 0.0:
            x_hat = clean_estimate(state["bb_ca"], velocity["bb_ca"], times["bb_ca"])
            steric = steric_violation_loss(x_hat, batch_mask)
            loss = loss + steric_weight * steric
            steric_value = float(steric.detach())

        step_lr = _cosine_lr(step, steps, lr, warmup)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # ★ 只裁 transformer 的参数 ★ VAE 已经 freeze()，它的参数 requires_grad=False、
        # 也不在 optimizer 里；把它们混进 clip_grad_norm_ 只会让范数统计失真。
        # ★ Clip the transformer's parameters only ★ the VAE is frozen, out of the
        # optimizer, and including it would only distort the norm statistic.
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        window["loss"] += float(loss.detach())
        window["steric"] += steric_value
        for name in MODALITIES:
            window[name] += parts[name]
        seen += 1

        if step == 1 or step % log_every == 0 or step == steps:
            history.steps.append(step)
            history.loss.append(window["loss"] / seen)
            history.bb_ca.append(window["bb_ca"] / seen)
            history.local_latents.append(window["local_latents"] / seen)
            history.steric.append(window["steric"] / seen)
            history.lr.append(step_lr)
            if progress:
                print(
                    f"[flow] {step:>5}/{steps}  loss {history.loss[-1]:.4e}  "
                    f"bb_ca {history.bb_ca[-1]:.3e}  latents {history.local_latents[-1]:.3e}  "
                    + (f"steric {history.steric[-1]:.2e}  " if steric_weight > 0.0 else "")
                    + f"lr {step_lr:.2e}  {time.perf_counter() - started:6.1f}s"
                )
            window = {"loss": 0.0, "bb_ca": 0.0, "local_latents": 0.0, "steric": 0.0}
            seen = 0

    history.seconds = time.perf_counter() - started
    if progress:
        print(
            f"[done] {steps} 步 / steps  {history.seconds:.1f}s  "
            f"loss {history.loss[0]:.4e} -> {history.loss[-1]:.4e}"
        )
    if out_dir is not None:
        save(model, autoencoder, history, Path(out_dir))
    return model, autoencoder, history


# =============================================================================
# 存档 / checkpoints
# =============================================================================


def save(
    model: RFD4ProteinaTransformer,
    autoencoder: RFD4ProteinaAutoencoder,
    history: TrainHistory,
    out_dir: Path,
) -> None:
    """把两套 state_dict + history.json 写进 out_dir；副作用：建目录并覆盖同名文件。"""
    # ★ 存 state_dict，不存整个 Module ★ torch.save 一个 Module 会把类路径 pickle 进去，
    # 于是 rfd4lab 任何一次重构都会让旧存档加载失败。state_dict 只是张量字典，和代码
    # 布局解耦 —— 上游（以及 safetensors 那条路）用的也是这个约定。
    # ★ state_dicts, never whole Modules ★ torch.save of a Module pickles the class path,
    # so any refactor of rfd4lab would break old checkpoints. A state_dict is just a dict
    # of tensors, decoupled from the code layout — the same convention upstream uses.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / _TRANSFORMER_FILE)
    torch.save(autoencoder.state_dict(), out_dir / _AUTOENCODER_FILE)
    # history 走 JSON 而不是 pickle：可视化（viz/denovo_design）和文档要直接读它，
    # 而且纯文本能进 git diff。
    # JSON rather than pickle: viz/denovo_design and the docs read it directly, and plain
    # text survives a git diff.
    # newline="\n" 不是风格偏好：history.json 是**入库且按字节钉死**的产物，而
    # `write_text` 的默认值在 Windows 上把每个 \n 翻成 \r\n。README 文档化的
    # `python run_demo.py --allow-cpu --preset tiny` 正是在 Windows 上跑的，于是同一份
    # 训练历史在 Windows 和 WSL 下字节数不同，`.gitattributes` 的 `-text` 又明确要求它
    # 逐字节照搬 —— 两边对不上。build_viz.build() 早就因为同样的原因钉死了 LF。
    # Not style: history.json is a byte-pinned tracked artifact, and write_text's default
    # translates \n to \r\n on Windows -- which the documented Windows CPU path hits.
    (out_dir / _HISTORY_FILE).write_text(
        json.dumps(asdict(history), indent=2), encoding="utf-8", newline="\n"
    )


def load(
    out_dir: Path, config: RFD4Config
) -> tuple[RFD4ProteinaTransformer, RFD4ProteinaAutoencoder, TrainHistory]:
    """从 out_dir 还原 (transformer, **已冻结的** autoencoder, history)；config 必须与存档同形。"""
    # config 没有默认值是有意的：存档里不带形状，用错 config 会在 load_state_dict 处报
    # 形状不符 —— 那正是我们要的，比默认成 tiny() 然后静默加载错模型好得多。
    # `config` deliberately has no default: a checkpoint carries no shapes, so the wrong
    # config raises a shape mismatch in load_state_dict. That is the desired outcome, far
    # better than defaulting to tiny() and silently loading the wrong model.
    out_dir = Path(out_dir)
    model = RFD4ProteinaTransformer(config.transformer)
    autoencoder = RFD4ProteinaAutoencoder(config.autoencoder)

    # weights_only=True：存档是数据，不是代码。显式写出来，免得将来 torch 改默认值时
    # 这里变成一个任意反序列化点。map_location="cpu" 让 GPU 上存的档也能在本仓库加载。
    # weights_only=True: a checkpoint is data, not code. Spelled out so this never becomes
    # an arbitrary-unpickle site if the torch default changes. map_location="cpu" lets a
    # GPU-saved checkpoint load in this CPU-only repo.
    model.load_state_dict(
        torch.load(out_dir / _TRANSFORMER_FILE, map_location="cpu", weights_only=True)
    )
    autoencoder.load_state_dict(
        torch.load(out_dir / _AUTOENCODER_FILE, map_location="cpu", weights_only=True)
    )
    # 存档是在 freeze() 之后写的，还原必须回到同一个状态 —— 否则下游谁先 backward 一下，
    # 一个本该冻结的 VAE 就悄悄开始吃梯度了。
    # The checkpoint was written after freeze(), so loading must restore that same state:
    # otherwise the first backward downstream silently starts training a VAE that the
    # upstream contract says is frozen.
    autoencoder.freeze()

    raw = json.loads((out_dir / _HISTORY_FILE).read_text(encoding="utf-8"))
    return model, autoencoder, TrainHistory(**raw)
