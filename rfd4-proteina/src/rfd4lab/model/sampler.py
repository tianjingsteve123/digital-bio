"""
rfd4lab.model.sampler —— 从噪声积分到设计 / integrate noise into a design
==========================================================================

这是什么 / What this is
------------------------
de novo 主链设计的采样循环：两条模态（``bb_ca`` 与 ``local_latents``）各自带一个
``RFD4ProteinaScheduler``，在**同一条节点网格**上沿 t: 0 → 1 前进 —— t=0 是纯高斯
噪声，t=1 是设计（契约 §1.2）。每记录一帧就把质心挪回原点，并算好 Rg / 冲突数 /
速度范数，于是 ``Trajectory`` 可以**直接**喂给 §7 的可视化，前端不需要再做任何几何。
The sampling loop for de novo backbone design: the two modalities (``bb_ca`` and
``local_latents``) each carry their own ``RFD4ProteinaScheduler`` and advance along
t: 0 -> 1 on a SHARED node grid — t=0 is pure Gaussian noise, t=1 is the design
(contract §1.2). Every recorded frame is re-centred at the origin and comes with its
Rg / clash count / velocity norm, so a ``Trajectory`` feeds the §7 visualisation
directly and the front end never has to do geometry.

复现了哪条上游事实 / Which upstream fact this reproduces
--------------------------------------------------------
契约 §1 的采样预算 / the sampling budget of contract §1:

    采样 60 步；每步的 recycle 深度写在 model_index.json 的 recycle_depths
    （60 项，和 = 180）
    sampling: 60 steps; per-step recycle depths in model_index.json (60 entries,
    sum = 180)

以及上游 ``recycle_strategy`` 的三个档位（``rfd4_laptop.py`` 第 179 行逐字核实）：
and the three upstream ``recycle_strategy`` tiers, verified verbatim at
``rfd4_laptop.py`` line 179:

    thinking_low(120) < thinking_medium(180, 默认/default) < thinking_high(300)

★ 这三个档位就是 trunk 前向总次数 ★ 所以 recycle 深度是一份**预算**，不是每步一个
独立旋钮 —— ``default_recycle_depths`` 的职责正是把预算分摊到各步并保证和精确相等。
★ Those tiers ARE the total trunk-pass count ★ so recycle depth is a BUDGET, not an
independent per-step knob — which is exactly what ``default_recycle_depths`` does:
spread the budget across the steps with an exact sum.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块复现的是**公开文档里的架构与训练目标**，**不加载**官方的 435M 权重，参数量也
**不**与上游逐位一致 —— 只有契约 §1.1 的两条恒等式是精确复现的。逐步的 recycle 深度
在上游是一张公布好的表（model_index.json），本仓库拿不到那张表的内容，所以
``default_recycle_depths`` 重建了一条「越往后越深」的分配：**项数与总和是上游事实，
逐项的值是重构**。
This module reproduces the DOCUMENTED architecture and training objective. It does NOT
load the official 435M weights and its parameter count is NOT bit-identical to upstream
— only the two identities in contract §1.1 are exact. The per-step recycle depths are a
published table upstream (model_index.json) whose contents this repo does not have, so
``default_recycle_depths`` reconstructs a late-weighted allocation: the COUNT and the
SUM are upstream facts, the per-entry values are a reconstruction.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from rfd4lab.model import geometry
from rfd4lab.model.config import RFD4Config
from rfd4lab.model.scheduler import RFD4ProteinaScheduler

if TYPE_CHECKING:  # pragma: no cover
    # ★ 只在类型检查时导入 ★ 采样器**消费**一个已经建好的网络，自己从不构造它，
    # 所以运行时没有任何理由把 transformer / autoencoder 拖进来。好处是实打实的：
    # ``scripts/build_viz.py`` 和 ``docs`` 只想拿 ``Trajectory`` 和
    # ``default_recycle_depths``，不必为此实例化 14 层网络。
    # ★ Type-checking only ★ the sampler CONSUMES a built network and never constructs
    # one, so there is no runtime reason to drag those modules in. The payoff is real:
    # ``scripts/build_viz.py`` and the docs want ``Trajectory`` and
    # ``default_recycle_depths`` without instantiating a 14-layer network to get them.
    from rfd4lab.model.autoencoder import RFD4ProteinaAutoencoder
    from rfd4lab.model.transformer import RFD4ProteinaTransformer

__all__ = [
    "Trajectory",
    "default_recycle_depths",
    "recycle_schedule",
    "sample",
]


# =============================================================================
# 模块常量 / module constants
# =============================================================================

# ⚠️ 重构 / RECONSTRUCTION: 「越往后越深」的斜率。上游公布的是**结果**（60 项，和
# 180），没有公布生成规则，所以这条幂律是本仓库自定的。
# 为什么是 1.5 而不是 1 或 2：权重 ((i+1)/n)^p 决定了末步相对首步拿到多少额外深度。
#   p=1.0 → 深度 1..5，坡度太平，叫不上「weighted toward the late steps」；
#   p=1.5 → 深度 1..6，前 1/5 在底线、尾段 6 倍，是想要的形状；
#   p=2.0 → 深度 1..7，但有整整 1/4 的步被压在深度 1，预算浪费在「几乎不思考」的早期。
# 三组数字都是用本文件的分配器在 (60, 180) 上实测出来的，不是估计。
# The slope of the late-weighting. Upstream publishes the RESULT (60 entries summing to
# 180), never the rule that produced it, so this power law is this repo's own. Why 1.5:
# the weight ((i+1)/n)^p sets how much extra depth the last step gets over the first.
#   p=1.0 -> depths 1..5, too flat to deserve the name "weighted toward the late steps";
#   p=1.5 -> depths 1..6, the first fifth at the floor and a 6x tail: the shape we want;
#   p=2.0 -> depths 1..7, but a full quarter of the schedule pinned at depth 1, spending
#            the budget on steps that barely think.
# All three were measured with this file's allocator at (60, 180), not estimated.
_RECYCLE_WEIGHT_EXPONENT: float = 1.5

# 进度行的刷新间隔（秒）。采样循环本身很快，每帧都打印只会把终端刷爆。
# Refresh interval of the progress line, in seconds: the loop is fast and printing every
# frame would just flood the terminal.
_PROGRESS_INTERVAL_S: float = 0.25


# =============================================================================
# recycle 深度分配 / recycle-depth allocation
# =============================================================================


def recycle_schedule(config: RFD4Config, num_steps: int | None = None) -> list[int]:
    """给定配置和步数，返回 ``sample()`` **实际会用**的逐步 recycle 深度 / the depths sample() will use."""
    # ★ 为什么要把它单独开出来 ★ 预算不是「上游的 180」那么简单：末端加密把 60 步变成 70
    # 个积分区间，而我们保留的是上游的**速率**（3 次/区间）而不是总数。调用方（run_demo、
    # 报告、可视化）如果各自再算一遍，迟早会和采样器真正用的那份对不上，然后在图上
    # 画出一个从来没发生过的数字。所以算法只写一遍，在这里。
    # ★ Why this is public ★ the budget is not simply upstream's 180: tail refinement turns
    # 60 steps into 70 intervals and we preserve upstream's RATE, not its total. Any caller
    # that recomputes it will eventually disagree with what the sampler actually ran and
    # publish a number that never happened. One implementation, here.
    steps = int(config.num_inference_steps if num_steps is None else num_steps)
    n_intervals = int(RFD4ProteinaScheduler(config.bb_ca_scheduler).timesteps(steps).numel() - 1)
    rate = float(config.recycle_depth_sum) / float(config.num_inference_steps)
    return default_recycle_depths(n_intervals, max(round(rate * n_intervals), n_intervals))


def default_recycle_depths(num_steps: int = 60, total: int = 180) -> list[int]:
    """``num_steps`` 个正整数，和**精确**等于 ``total``，越靠后越深（上游默认 60 / 180）。"""
    if num_steps < 1:
        raise ValueError(f"num_steps 必须 >= 1 / must be >= 1, got {num_steps}")
    if total < num_steps:
        # 每步至少要走一次 trunk，否则那一步的速度场根本没被算出来 —— 与其返回一个
        # 含 0 的列表让调用方静默跳过几步，不如在这里说清楚预算不够。
        # Every step needs at least one trunk pass or its velocity field is never
        # computed. Better to say the budget is too small than to hand back a list with
        # zeros in it and let the caller silently skip steps.
        raise ValueError(
            f"total 必须 >= num_steps（每步至少 1 次 trunk 前向）/ total must be >= "
            f"num_steps (each step needs >= 1 trunk pass): {total} < {num_steps}"
        )

    # 先给每步垫 1，再分配剩下的预算 —— 正性就此成为结构保证，不靠事后 clamp。
    # Floor every step at 1 first and apportion only the remainder: positivity becomes a
    # structural guarantee instead of something a post-hoc clamp has to repair.
    extra = total - num_steps
    weights = [((i + 1) / num_steps) ** _RECYCLE_WEIGHT_EXPONENT for i in range(num_steps)]
    scale = sum(weights)
    shares = [extra * w / scale for w in weights]

    # ★ 用最大余数法（Hamilton）分配，不是四舍五入 ★ 逐项 round 的和是**漂的**
    # （60 项能差好几），而契约和测试都要求和精确等于 total。最大余数法先取整数部分，
    # 再把差额按小数部分从大到小补齐，所以和在算术上必然精确。
    # ★ Largest-remainder (Hamilton) apportionment, not rounding ★ per-entry round() has
    # a DRIFTING sum (several units off over 60 entries), while the contract and the
    # tests demand an exact total. Hamilton takes the integer parts and hands the deficit
    # to the largest fractional remainders, so the sum is exact by arithmetic.
    floors = [math.floor(s) for s in shares]
    deficit = extra - sum(floors)
    # 并列时让**靠后**的步胜出（key 里的 i 与 reverse=True 共同实现）：平手本来就该
    # 偏向折叠真正定型的那一端。
    # Ties go to the LATER step (the i in the key plus reverse=True): a tie should break
    # towards the end, where the fold actually settles.
    order = sorted(range(num_steps), key=lambda i: (shares[i] - floors[i], i), reverse=True)
    for i in order[:deficit]:
        floors[i] += 1

    # 排序只动并列造成的毛刺：权重本身单调递增，floor 也单调，唯一可能的倒挂来自上面
    # 那一轮补齐。排序保持和不变，却让序列严格「越往后越深」，可视化里的曲线才干净。
    # The sort only smooths ties: the weights are monotone and so are their floors, so the
    # single possible inversion comes from the deficit pass above. Sorting preserves the
    # sum while making the sequence genuinely late-weighted, which keeps the viz curve clean.
    floors.sort()
    return [1 + e for e in floors]


# =============================================================================
# 轨迹 / the trajectory
# =============================================================================


@dataclass
class Trajectory:
    """一次采样的完整记录：逐帧几何 + 最终设计，字段与可视化的 JSON 一一对应。"""

    #: 每个记录帧的 bb_ca 流匹配时间 t ∈ [0,1]，0 = 噪声、1 = 设计。
    #: The bb_ca flow-matching time of each recorded frame; 0 = noise, 1 = design.
    times: list[float]

    #: (S, N, 3) float32，单位 nm，每帧已居中。/ (S, N, 3) float32 nm, each frame centred.
    coords: np.ndarray

    #: 每帧速度场的逐残基模长均值，单位 nm/单位 t。/ Mean per-residue velocity magnitude.
    velocity_norm: list[float]

    rg_nm: list[float]
    clashes: list[int]

    #: (N, 3) float32 nm —— 最后一帧，同样已居中。/ The last frame, likewise centred.
    final: np.ndarray

    #: 长度 N 的 'H'/'E'/'L'，是**残基**维度，不是帧维度。
    #: Length-N 'H'/'E'/'L' labels: this list is per-RESIDUE, not per-frame.
    secondary_structure: list[str]

    n_tokens: int
    seed: int

    def __post_init__(self) -> None:
        """校验帧/残基维度并把坐标规范成 float32；不一致直接抛 ValueError。"""
        # ★ 为什么要在这里校验 ★ 可视化（§7）把 times / velocity_norm / rg_nm / clashes
        # 当成四条**等长**曲线和 coords 的第 0 维对齐画出来。长度差一位不会报错，只会让
        # 滑块的第 k 帧配上第 k-1 帧的 Rg —— 一个看起来完全正常、却处处错位的图。
        # 这类错位在浏览器里查到死，所以在数据出生的地方就拦住。
        # ★ Why validate here ★ the §7 viz plots times / velocity_norm / rg_nm / clashes as
        # four curves of EQUAL length aligned to coords' first axis. An off-by-one raises
        # nothing; it just pairs frame k's slider position with frame k-1's Rg — a figure
        # that looks entirely normal and is wrong everywhere. That is murder to debug in a
        # browser, so it is caught where the data is born.
        coords = np.asarray(self.coords, dtype=np.float32)
        if coords.ndim != 3 or coords.shape[2] != 3:
            raise ValueError(
                f"coords 形状必须是 (S, N, 3) / shape must be (S, N, 3), got {coords.shape}"
            )
        final = np.asarray(self.final, dtype=np.float32)
        if final.ndim != 2 or final.shape[1] != 3:
            raise ValueError(f"final 形状必须是 (N, 3) / shape must be (N, 3), got {final.shape}")
        n_frames, n_res = int(coords.shape[0]), int(coords.shape[1])
        if final.shape[0] != n_res:
            raise ValueError(
                f"final 的残基数与 coords 不一致 / residue count disagrees with coords: "
                f"{final.shape[0]} vs {n_res}"
            )
        if int(self.n_tokens) != n_res:
            raise ValueError(
                f"n_tokens 与 coords 的残基数不一致 / n_tokens disagrees with coords: "
                f"{self.n_tokens} vs {n_res}"
            )
        for name, seq in (
            ("times", self.times),
            ("velocity_norm", self.velocity_norm),
            ("rg_nm", self.rg_nm),
            ("clashes", self.clashes),
        ):
            if len(seq) != n_frames:
                raise ValueError(
                    f"{name} 每帧应有且仅有一项 / needs exactly one entry per frame: "
                    f"{len(seq)} != {n_frames}"
                )
        if len(self.secondary_structure) != n_res:
            raise ValueError(
                f"secondary_structure 是逐残基的 / is per-residue: "
                f"{len(self.secondary_structure)} != {n_res}"
            )
        # 统一成 float32 存：可视化读的是 JSON，float64 只会把文件撑大一倍而不多一位
        # 有效信息 —— 坐标本来就是 float32 网络算出来的。
        # Store float32: the viz reads JSON, and float64 doubles the file without adding a
        # single bit of real information — the coordinates came out of a float32 network.
        self.coords = coords
        self.final = final

    def frames(self) -> int:
        """记录了多少帧 / number of recorded frames == coords.shape[0]."""
        return int(self.coords.shape[0])


# =============================================================================
# 内部工具 / internal helpers
# =============================================================================


def _frame_metrics(
    state: Tensor, velocity: Tensor, mask: Tensor
) -> tuple[np.ndarray, float, float, int]:
    """把一帧的 bb_ca 状态与速度折算成 (居中坐标 float32, |v|, Rg nm, 冲突数)。"""
    # 只取 batch 0：采样器永远只跑一条链（见 sample 里 B=1 的理由）。
    # Batch 0 only: the sampler always runs a single chain (see the B=1 note in sample).
    real = mask[0]
    xyz64 = state[0][real].detach().to(device="cpu", dtype=torch.float64).numpy()
    # ★ 在这里居中，而不是留给前端 ★ 契约 §4.10 的原话。Canvas 的投影管线默认绕原点
    # 转，没居中的帧会在播放时绕着一个偏心点甩出去 —— 看起来像模型在漂移，其实是坐标系。
    # ★ Centre here, not in the front end ★ contract §4.10 says so outright. The canvas
    # projection rotates about the origin, so an un-centred frame swings around an
    # off-centre point during playback and reads as the model drifting — it is the frame.
    centred = geometry.center(xyz64)
    # 逐残基模长再取均值：这样读数与残基数无关（换个长度还能横向比），单位是
    # nm/单位 t。用 sum 或者展平后的 L2 都会随 N 变大，曲线就失去了可比性。
    # Mean of per-residue magnitudes, so the reading is independent of chain length and
    # comparable across designs; the unit is nm per unit t. A sum, or an L2 over the
    # flattened tensor, would grow with N and lose that comparability.
    vnorm = float(velocity[0][real].norm(dim=-1).mean())
    return (
        centred.astype(np.float32),
        vnorm,
        geometry.radius_of_gyration(centred),
        geometry.clash_count(centred),
    )


def _progress_line(frame: int, t: float, rg: float, clashes: int, vnorm: float) -> None:
    """就地刷新一行采样进度；只在 progress=True 时调用，无返回值。"""
    # 用 \r 原地刷新而不是逐行打印：60 步会刷出几十行噪声，而这一行要和 train.py 的
    # 紧凑进度行风格一致。end="" + flush 才能在 Windows 终端里真的即时更新。
    # In-place \r refresh rather than one line per frame: 60 steps would scroll dozens of
    # lines, and this has to match train.py's compact progress style. end="" plus flush is
    # what actually makes it update live in a Windows terminal.
    sys.stdout.write(
        f"\r[sample] frame {frame:>4d}  t={t:0.3f}  Rg={rg:6.2f} nm  "
        f"clashes={clashes:>4d}  |v|={vnorm:7.3f}  "
    )
    sys.stdout.flush()


# =============================================================================
# 采样 / sampling
# =============================================================================


@torch.no_grad()
def sample(
    model: RFD4ProteinaTransformer,
    *,
    n_tokens: int,
    config: RFD4Config,
    autoencoder: RFD4ProteinaAutoencoder | None = None,
    num_steps: int | None = None,
    seed: int = 42,
    record_every: int = 1,
    device: str = "cpu",
    progress: bool = False,
) -> Trajectory:
    """de novo 主链设计：沿 t: 0(噪声) → 1(设计) 积分；把 model/autoencoder 移到 device。"""
    if n_tokens < 1:
        raise ValueError(f"n_tokens 必须 >= 1 / must be >= 1, got {n_tokens}")
    if record_every < 1:
        raise ValueError(f"record_every 必须 >= 1 / must be >= 1, got {record_every}")
    steps = int(config.num_inference_steps if num_steps is None else num_steps)
    if steps < 1:
        raise ValueError(f"num_steps 必须 >= 1 / must be >= 1, got {steps}")

    latent_dim = int(config.transformer.latent_dim)
    if autoencoder is not None and int(config.autoencoder.latent_dim) != latent_dim:
        # ★ 这是 config.py 专门警告过的那个 bug ★ transformer 与 autoencoder 共用同一个
        # 潜空间，latent_dim 必须相等。不拦的话第一次 decode 会报一个谁也看不懂的
        # matmul 形状错误，而真正的病根在配置里，离出错点十万八千里。
        # ★ This is the bug config.py warns about ★ the transformer and the autoencoder
        # share one latent space, so latent_dim must agree. Unguarded, the first decode
        # throws an unreadable matmul shape error while the actual cause sits in the
        # config, nowhere near the traceback.
        raise ValueError(
            f"latent_dim 不一致，transformer 与 autoencoder 必须共用同一个潜空间 / "
            f"latent_dim disagrees; the transformer and the autoencoder share one latent "
            f"space: {latent_dim} vs {config.autoencoder.latent_dim}"
        )

    dev = torch.device(device)

    # 两条模态各建各的调度器，**各自**的 schedule_mode / tsr_k 都生效：bb_ca 是
    # log + k=16，local_latents 是 power + k=4（契约 §1）。两条网格的**长度**必然相同，
    # 因为 tail_steps / tail_step_multiplier 是两者共享的 —— 这正是「同一条时间网格」
    # 的技术含义：节点一一对应，节点上的 t 值各不相同。
    # One scheduler per modality, each with its OWN schedule_mode / tsr_k: bb_ca is
    # log + k=16, local_latents is power + k=4 (contract §1). The two grids necessarily
    # share a LENGTH because tail_steps / tail_step_multiplier are shared — and that is
    # precisely what "a shared time grid" means here: the nodes correspond one-to-one
    # while the t value at each node differs per modality.
    bb_sched = RFD4ProteinaScheduler(config.bb_ca_scheduler)
    ll_sched = RFD4ProteinaScheduler(config.local_latents_scheduler)
    t_bb = bb_sched.timesteps(steps).to(device=dev, dtype=torch.float32)
    t_ll = ll_sched.timesteps(steps).to(device=dev, dtype=torch.float32)
    if t_bb.numel() != t_ll.numel():
        raise ValueError(
            f"两条调度器的网格长度必须相同 / the two schedulers must share a grid length: "
            f"{t_bb.numel()} vs {t_ll.numel()}"
        )
    n_nodes = int(t_bb.numel())
    n_intervals = n_nodes - 1

    # ⚠️ 重构 / RECONSTRUCTION: 预算怎么随步数缩放。
    # 上游给了两个数：60 步、180 次 trunk 前向，也就是**每步平均 3 次**。我们的网格因为
    # tail_step_multiplier=2（同样是上游事实）把最后 10 步各劈成 2 份，所以 60 步实际是
    # 70 个积分区间。这里保留上游的**速率** 3 次/区间，于是官方设置下预算是 210 而不是
    # 180 —— 末端加密本来就是用算力换分辨率，多出来的那 30 次正是加密的代价。
    # 保留速率而不是保留总数，还有一个实际理由：num_steps 调小时运行时间要真的跟着下来，
    # 否则 steps=4 的冒烟跑会和 steps=60 一样慢。
    # How the budget scales with the step count. Upstream gives two numbers — 60 steps and
    # 180 trunk passes, i.e. 3 per step on average. Our grid splits each of the last 10
    # steps in two (tail_step_multiplier=2, also an upstream fact), so 60 steps really means
    # 70 integration intervals. We keep upstream's RATE of 3 passes per interval, which puts
    # the official setting at 210 rather than 180: refining the tail buys resolution with
    # compute, and those 30 extra passes are its price. Keeping the rate also has a practical
    # reason — lowering num_steps must actually get faster, or a steps=4 smoke run would cost
    # exactly as much as a steps=60 production run.
    rate = float(config.recycle_depth_sum) / float(config.num_inference_steps)
    budget = max(round(rate * n_intervals), n_intervals)
    depths = default_recycle_depths(n_intervals, budget)

    # 把网络搬到目标设备。★ 这是本函数唯一的副作用 ★ nn.Module.to 是原地的，所以调用方
    # 的 model 会留在 dev 上；这是 torch 的通行约定，写在 docstring 里而不是偷偷做。
    # Move the networks. ★ The function's only side effect ★ nn.Module.to is in-place, so
    # the caller's model stays on dev afterwards. That is the ordinary torch convention, and
    # the docstring says so rather than hiding it.
    model.to(dev)
    was_training = model.training
    model.eval()
    ae_was_training = False
    if autoencoder is not None:
        autoencoder.to(dev)
        ae_was_training = autoencoder.training
        autoencoder.eval()

    # 可复现性全部挂在这一个 generator 上：初始噪声和每个 SDE 步的抖动都从它取数，
    # 所以同一个 seed 一定还原出同一条轨迹。generator 的 device 必须和张量一致，
    # 否则 torch 会报错（CPU generator 配 CUDA 张量是最常见的一种）。
    # Reproducibility hangs off this single generator: the initial noise and every SDE
    # step's jitter both draw from it, so one seed replays one trajectory exactly. Its
    # device must match the tensors' (a CPU generator with CUDA tensors is the classic trip).
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    # B=1：一次采一条链。批量采样属于调用方的循环，不是这里的事 —— 把 B 开出来只会让
    # 每帧的几何统计需要再分裂一层，而 Trajectory 按契约是**单条**设计的记录。
    # B=1: one chain per call. Batching belongs in the caller's loop, not here — a batch
    # axis would split every per-frame statistic again, and a Trajectory is by contract the
    # record of ONE design.
    state_bb = torch.empty((1, n_tokens, 3), device=dev, dtype=torch.float32).normal_(generator=gen)
    state_ll = torch.empty((1, n_tokens, latent_dim), device=dev, dtype=torch.float32).normal_(
        generator=gen
    )
    # 全 True 的 mask：de novo 设计没有 padding。仍然显式传进去，走的就是训练时那条带
    # mask 的代码路径，不会出现「采样走了另一条分支」的偏差。
    # An all-True mask: de novo design has no padding. It is still passed explicitly so the
    # masked code path — the one training uses — is the one sampling exercises too.
    mask = torch.ones((1, n_tokens), dtype=torch.bool, device=dev)

    times: list[float] = []
    frames: list[np.ndarray] = []
    velocity_norm: list[float] = []
    rg_nm: list[float] = []
    clashes: list[int] = []
    started = time.perf_counter()
    last_print = 0.0

    try:
        for k in range(n_nodes):
            is_last = k == n_intervals
            # 末节点没有「下一步」，借用最后一段的深度做读数 —— 见下面记录处的说明。
            # The final node has no next step; it borrows the last interval's depth for its
            # read-out pass. See the recording note below.
            depth = depths[-1] if is_last else depths[k]
            out = model(
                bb_ca=state_bb,
                local_latents=state_ll,
                t_bb_ca=t_bb[k].reshape(1),
                t_local_latents=t_ll[k].reshape(1),
                mask=mask,
                recycle_depth=depth,
            )
            v_bb, v_ll = out["bb_ca"], out["local_latents"]

            # 末帧永远记录：可视化的滑块必须能停在 t=1 的成品上，不能因为
            # record_every 不整除而把设计本身漏掉。
            # The final frame is always recorded: the viz slider has to be able to land on
            # the finished design at t=1, and must not lose it because record_every happens
            # not to divide the grid.
            if is_last or k % record_every == 0:
                xyz, vnorm, rg, clash = _frame_metrics(state_bb, v_bb, mask)
                frames.append(xyz)
                times.append(float(t_bb[k]))
                velocity_norm.append(vnorm)
                rg_nm.append(rg)
                clashes.append(clash)
                now = time.perf_counter()
                if progress and (now - last_print >= _PROGRESS_INTERVAL_S or is_last):
                    _progress_line(len(frames) - 1, times[-1], rg, clash, vnorm)
                    last_print = now

            if not is_last:
                # 两条模态各用**自己**的 t 走自己的一步：bb_ca 的区间和 local_latents 的
                # 区间长度不同（两条调度器 warp 不同），所以 dt 必须分别取，混用会让其中
                # 一条模态的 Euler 步长系统性地偏掉。
                # Each modality steps with its OWN t: the bb_ca interval and the
                # local_latents interval have different lengths because the two schedulers
                # warp differently, so dt must be taken separately. Sharing one dt would
                # systematically mis-scale the Euler step of one modality.
                state_bb = bb_sched.step(
                    state_bb, v_bb, float(t_bb[k]), float(t_bb[k + 1]), generator=gen
                )
                state_ll = ll_sched.step(
                    state_ll, v_ll, float(t_ll[k]), float(t_ll[k + 1]), generator=gen
                )

        # 末节点那次前向不是浪费：它换来的是 t=1 处**真实**的速度范数。否则末帧只能填 0，
        # 而 0 是编造的数 —— 可视化的速度曲线最后一截会凭空掉到地板上。
        # The forward at the final node is not waste: it buys the REAL velocity norm at t=1.
        # The alternative is writing 0 into the last frame, and 0 is a fabricated number —
        # the viz velocity curve would drop to the floor out of nowhere.
        final = frames[-1]
        secondary_structure = geometry.assign_secondary_structure(final)

        if autoencoder is not None:
            # 解码最终潜变量，和坐标轨道比一比。这**不会**改变设计：bb_ca 按契约 §1.2 本身
            # 就是 CA 坐标，不需要解码器才能拿到结构。这一步是守卫 + 诊断 —— 形状对不上就
            # 当场炸（上面的 latent_dim 检查之外的最后一道），对得上就把两条轨道的一致性
            # 用 Kabsch RMSD 报给 progress。
            # Decode the final latents and compare against the coordinate track. This does
            # NOT change the design: bb_ca IS the CA coordinate modality per contract §1.2,
            # so no decoder is needed to obtain a structure. The step is a guard plus a
            # diagnostic — a shape mismatch blows up here (the last net after the latent_dim
            # check above), and a match reports the two tracks' Kabsch RMSD via progress.
            decoded = autoencoder.decode(state_ll, mask=mask)
            if decoded.shape != (1, n_tokens, 3):
                raise ValueError(
                    f"autoencoder.decode 应返回 (1, N, 3) / should return (1, N, 3), got "
                    f"{tuple(decoded.shape)}"
                )
            if progress:
                decoded_np = decoded[0].detach().to(device="cpu", dtype=torch.float64).numpy()
                rmsd = geometry.kabsch_rmsd(decoded_np, final.astype(np.float64))
                sys.stdout.write(f"\n[sample] latent/coordinate consistency RMSD = {rmsd:.3f} nm")
                sys.stdout.flush()

        if progress:
            elapsed = time.perf_counter() - started
            sys.stdout.write(
                f"\n[sample] {len(frames)} frames, {n_intervals} steps, "
                # 末节点 (t=1) 那次读数前向复用 depths[-1]，它同样是一次真实的 trunk
                # 前向。只报 sum(depths) 会少算一次 —— 而这个数字的用处就是跟上游的
                # 120/180/300 比，少算就比错了。
                # The read-out forward at the terminal node reuses depths[-1] and is a real
                # trunk pass too. Reporting sum(depths) alone under-counts by one, and this
                # number exists precisely to be compared against upstream's 120/180/300.
                f"{sum(depths) + depths[-1]} trunk passes, {elapsed:.1f}s\n"
            )
            sys.stdout.flush()
    finally:
        # 恢复调用方的 train/eval 状态。采样被用在训练循环中间做中途可视化时，
        # 偷偷把模型留在 eval 下会让后面的训练少掉 dropout —— 一个安静到极点的回归。
        # Restore the caller's train/eval flags. When sampling is called mid-training to
        # visualise progress, silently leaving the model in eval would drop dropout out of
        # the rest of the run: about as quiet a regression as they come.
        model.train(was_training)
        if autoencoder is not None:
            autoencoder.train(ae_was_training)

    return Trajectory(
        times=times,
        coords=np.stack(frames, axis=0),
        velocity_norm=velocity_norm,
        rg_nm=rg_nm,
        clashes=clashes,
        final=final,
        secondary_structure=secondary_structure,
        n_tokens=int(n_tokens),
        seed=int(seed),
    )
