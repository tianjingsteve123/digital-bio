"""
rfd4lab.model.scheduler —— 流匹配调度器 / the flow-matching scheduler
=====================================================================

这是什么 / What this is
------------------------
``RFD4ProteinaScheduler`` —— 上游在 ``nvidia/RFD4-Proteina-Diffusers`` 里被实例化
**两次**（bb_ca 一次、local_latents 一次）的那个调度器类的参考实现。一个实例只管
一条模态，负责三件事：把 [0,1] 的时间轴切成采样网格、决定每一步注多少噪、走一步
Euler。两条模态共享同一条时间轴，但各自带一套旋钮，所以**不要共用同一个实例**。
A reference implementation of the scheduler class upstream instantiates TWICE (once
for bb_ca, once for local_latents). One instance serves ONE modality and owns three
jobs: cutting [0,1] into a sampling grid, deciding how much noise each step injects,
and taking one Euler step. The two modalities share a time axis but not a knob set,
so never share one instance between them.

⚠️ 它**不是** ``FlowMatchEulerDiscreteScheduler``，也**没有** ``num_train_timesteps``
    这两条是契约 §1 核实过的上游事实。按 Diffusers 的习惯去找 ``num_train_timesteps``
    或 ``set_timesteps(n)`` 会扑空：这里的时间是连续的 [0,1]，步数只是**采样入参**，
    不是训练常量，所以 ``SchedulerConfig`` 里根本没有步数字段。
⚠️ This is NOT ``FlowMatchEulerDiscreteScheduler`` and there is NO
    ``num_train_timesteps`` — both verified in contract §1. Time here is continuous on
    [0,1]; the step count is a sampling argument, not a training constant, which is why
    ``SchedulerConfig`` carries no step field at all.

流匹配约定 / the flow-matching convention —— 推导出来的，不是猜的
-----------------------------------------------------------------
官方损失片段，契约 §1.2 逐字引用 / quoted verbatim in contract §1.2::

    estimate = state[name] + (1 - times[name][..., None, None]) * velocity
    error    = (clean[name] - estimate) * mask[..., None]

把 rectified flow 的 ``x_t = (1-t)·x_0 + t·x_1``、``v = x_1 - x_0`` 代进去::

    x_t + (1-t)·v = (1-t)x_0 + t·x_1 + (1-t)x_1 - (1-t)x_0 = x_1

右边正好是干净样本。这个等式成立**当且仅当** t=0 是纯噪声、t=1 是干净数据 ——
反过来（t=1 是噪声）同一行代码就不再是恒等式。所以本仓库全程::

    t = 0   → 纯噪声 / pure noise
    t = 1   → 干净数据 / clean data
    x_t     = (1 - t)·x_0 + t·x_1
    v*      = x_1 - x_0            沿路径恒定 / constant along the path
    x̂       = x_t + (1 - t)·v      上面那条恒等式 / the identity above
    采样沿 t: 0 → 1 积分 / sampling integrates t from 0 to 1

这条推导是**精确**的，不是重构：它是让官方损失代码自洽的唯一约定。
``add_noise`` / ``target_velocity`` 直接实现它，``losses.clean_estimate`` 实现 x̂。
This derivation is EXACT, not a reconstruction: it is the only convention under which
the official loss snippet is self-consistent.

上游事实 vs 重构 / upstream facts vs reconstruction
----------------------------------------------------
**旋钮的名字和数值是上游的**（契约 §1，读自 Diffusers config）::

    bb_ca_scheduler          noise_mode="1/t",  schedule_mode="log",
                             tsr_k=16.0, tsr_sigma=3.0
    local_latents_scheduler  noise_mode="tan",  schedule_mode="power",
                             tsr_k=4.0,  tsr_sigma=12.0
    共有 / shared: t_lim_ode=0.95, t_lim_ode_below=0.02,
                   tail_steps=10, tail_step_multiplier=2

**旋钮背后的公式是重构的**：上游公布了名字和数值，没有公布 ``base_grid`` /
``shift`` / ``noise_scale`` 的解析形式。本文件里每一条公式都带
``⚠️ 重构 / RECONSTRUCTION:`` 注释，写清楚它被重构成做什么、为什么只能是这个形状。
不要把它们当成上游数字去引用。
The FORMULAS behind those knobs are a reconstruction: upstream publishes the knob
names and values but not the analytic forms. Every formula below carries a
``⚠️ 重构 / RECONSTRUCTION:`` comment saying what it is reconstructed to do and why
that shape is forced. Never cite them as upstream numbers.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块（以及整个 ``rfd4lab.model``）复现的是 RFD4-Proteina **公开文档里的架构与训练
目标**。它**不加载**官方 435M 权重，参数量也**不**与上游逐位一致 —— 只有契约 §1.1
的两条恒等式是精确复现的。
This module reproduces the DOCUMENTED architecture and training objective of
RFD4-Proteina. It does NOT load the official 435M weights and its parameter count is
NOT bit-identical to upstream; only the two identities in contract §1.1 are exact.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from rfd4lab.model.config import SchedulerConfig

__all__ = [
    "DEFAULT_NUM_STEPS",
    "NOISE_MODES",
    "SCHEDULE_MODES",
    "RFD4ProteinaScheduler",
]


# =============================================================================
# 模块常量 / module constants
# =============================================================================

#: 官方采样步数 —— 契约 §1 的 "sampling: 60 steps"。``timesteps()`` 默认取它，因为
#: ``SchedulerConfig`` 不带步数（上游也不带：步数是采样入参，见模块头的警告）。
#: The official sampling step count, verified in contract §1. ``timesteps()`` defaults
#: to it because ``SchedulerConfig`` carries no step count — upstream does not either.
DEFAULT_NUM_STEPS: int = 60

#: 上游只公布了这两个取值；别的值一律拒绝，见 ``__init__`` 的理由。
#: The only two values upstream publishes; anything else is rejected in ``__init__``.
NOISE_MODES: tuple[str, ...] = ("1/t", "tan")
SCHEDULE_MODES: tuple[str, ...] = ("log", "power")

# ⚠️ 重构 / RECONSTRUCTION: "log" 网格的曲率常数，被重构为 e-1。
# 理由只有一条：它让 log1p((e-1)·u)/log1p(e-1) 的分母恰好是 1，端点 0/1 不靠浮点
# 运气就精确落位。上游没公布这个常数，这里只是给 "log 间距" 一个确定的最简含义。
# The curvature of the "log" grid, reconstructed as e-1 for one reason: it makes the
# denominator exactly 1, so the endpoints land on 0/1 without relying on float luck.
_LOG_CURVATURE: float = math.e - 1.0

# ⚠️ 重构 / RECONSTRUCTION: "power" 网格的指数，被重构为 2（契约 §4.2 把 "power"
# 写成 u**2，这里照办）。2 以外的取值上游没有任何依据，所以不做成可配置项。
# The exponent of the "power" grid, reconstructed as 2 per contract §4.2. No other
# value has any upstream basis, so it is deliberately not a knob.
_POWER_EXPONENT: float = 2.0

# ⚠️ 重构 / RECONSTRUCTION: 两条重构出来的噪声曲线在 t→0 处都发散（"1/t" 是除零，
# "tan" 是正切极点），这个 eps 同时兜住它们。
# ★ 这个发散永远落不进采样循环 ★ t <= t_lim_ode_below(0.02) 的步是确定性 ODE 步，
# 压根不调用噪声项 —— 这正是上游留着 t_lim_ode_below 这个旋钮的理由。
# Both reconstructed noise curves diverge as t -> 0 (a division by zero for "1/t", the
# tangent pole for "tan"); this eps guards both. ★ The divergence is unreachable from
# the sampling loop ★ because steps with t <= t_lim_ode_below (0.02) are deterministic
# ODE steps that never touch the noise term — which is exactly why upstream keeps a
# t_lim_ode_below knob at all.
_T_EPS: float = 1e-6


def _broadcast_t(t: Tensor | float, like: Tensor) -> Tensor:
    """标量或 (B,) 的时间 -> 可与 like 相乘的形状 / reshape t to broadcast against `like`."""
    tt = torch.as_tensor(t, dtype=like.dtype, device=like.device)
    # 官方损失写的是 times[..., None, None]（(B,) 对 (B,N,D)）。这里做成通用版本：
    # 一直补尾部的单维直到 rank 对齐 —— 标量 t 自然落到全 1，不需要特判。
    # The official loss writes times[..., None, None]. This is the general form: pad
    # trailing singleton dims until the ranks match, which also covers a scalar t.
    while tt.ndim < like.ndim:
        tt = tt.unsqueeze(-1)
    return tt


def _normalise_endpoints(grid: Tensor) -> Tensor:
    """把网格仿射到端点精确 0.0 / 1.0 / affinely rescale so the endpoints are exactly 0 and 1."""
    # 契约 §4.2 的不变量要求端点**精确**相等，不是「约等于」。用 x/x 做归一：IEEE 下
    # 有限非零数除以自己恰好是 1.0，比 clamp 干净，而且不会打乱中间点的次序。
    # Contract §4.2 asserts exact endpoints, not approximate ones. An affine rescale is
    # the clean way: x/x is exactly 1.0 in IEEE for finite non-zero x, and unlike a
    # clamp it cannot disturb the ordering of the interior points.
    return (grid - grid[0]) / (grid[-1] - grid[0])


# =============================================================================
# 调度器 / the scheduler
# =============================================================================


class RFD4ProteinaScheduler:
    """单条模态的流匹配调度器 / flow-matching scheduler for ONE modality (bb_ca or local_latents)."""

    def __init__(self, config: SchedulerConfig) -> None:
        """校验并保存一份 SchedulerConfig；无副作用 / validate and store one SchedulerConfig."""
        # ★ 为什么要在这里拦 ★ 未知的 mode 如果被放行，只会悄悄走进 else 分支，跑出一条
        # 看着合理、实则错误的时间轴 —— 和上游 LoRA 目标名写错时 PEFT 匹配到 0 个模块
        # 却不报错是同一类静默失败。本仓库对这类失败的立场是：拒绝，不是容忍。
        # ★ Why validate here ★ an unknown mode would silently fall through to the other
        # branch and produce a plausible-but-wrong schedule — the same class of silent
        # failure as upstream's LoRA target names matching zero modules without raising.
        if config.noise_mode not in NOISE_MODES:
            raise ValueError(
                f"未知 noise_mode / unknown noise_mode {config.noise_mode!r}; "
                f"上游只有 / upstream publishes only {NOISE_MODES}"
            )
        if config.schedule_mode not in SCHEDULE_MODES:
            raise ValueError(
                f"未知 schedule_mode / unknown schedule_mode {config.schedule_mode!r}; "
                f"上游只有 / upstream publishes only {SCHEDULE_MODES}"
            )
        if config.tsr_k <= 0.0:
            raise ValueError(f"tsr_k 必须为正 / must be positive, got {config.tsr_k}")
        if config.tail_steps < 0:
            raise ValueError(f"tail_steps 不能为负 / must be >= 0, got {config.tail_steps}")
        if config.tail_step_multiplier < 1:
            raise ValueError(
                f"tail_step_multiplier 必须 >= 1 / must be >= 1, got {config.tail_step_multiplier}"
            )
        self.config = config

    def __repr__(self) -> str:
        """一行可读摘要，可视化的 facts 面板直接用 / one-line summary for the viz facts panel."""
        c = self.config
        return (
            f"RFD4ProteinaScheduler(noise_mode={c.noise_mode!r}, "
            f"schedule_mode={c.schedule_mode!r}, tsr_k={c.tsr_k}, tsr_sigma={c.tsr_sigma})"
        )

    # ── 时间网格 / the time grid ──────────────────────────────────────────────

    def base_grid(self, num_steps: int) -> Tensor:
        """(num_steps+1,) 的基础网格，端点精确 0/1 / base time grid in [0,1], endpoints exact."""
        if num_steps < 1:
            raise ValueError(f"num_steps 必须 >= 1 / must be >= 1, got {num_steps}")
        # 先在 float64 里建网格再降到 float32：log1p 和除法的 1-ulp 抖动在 float64 里
        # 根本够不着相邻点（70 点网格的最小间隔约 3e-4），单调性不会被浮点误差咬掉。
        # Build in float64 and cast down: a 1-ulp wobble from log1p/division cannot reach
        # the neighbouring knot (the finest gap of a 70-point grid is ~3e-4), so strict
        # monotonicity never depends on rounding.
        u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
        if self.config.schedule_mode == "log":
            # ⚠️ 重构 / RECONSTRUCTION: "log" 被重构为 log1p 间距 —— 一条凹函数，把网格点
            # 往 t=1 推，于是越靠近干净数据网格越密。上游只给了 "log" 这个名字；选凹而不是
            # 凸，是因为同一份配置里 tail_steps 也在末端加密，两者必须同向。
            # "log" is reconstructed as log1p spacing: a concave warp that pushes knots
            # toward t=1, so the grid is finest near clean data. Upstream gives only the
            # name; concave (not convex) is forced by tail_steps refining the same end.
            curved = torch.log1p(_LOG_CURVATURE * u) / math.log1p(_LOG_CURVATURE)
            return _normalise_endpoints(curved).to(torch.float32)
        # ⚠️ 重构 / RECONSTRUCTION: "power" 被重构为 u**2 —— 凸函数，和 "log" 正好相反：
        # 低 t 处密、高 t 处疏。local_latents 用它而 bb_ca 用 "log"，是上游核实过的配对；
        # 两条模态在同一条时间轴上按不同疏密取样，这个反向正是这组旋钮唯一的结构含义。
        # "power" is reconstructed as u**2: convex, the mirror image of "log" — dense at
        # low t, sparse at high t. The pairing (local_latents=power, bb_ca=log) is the
        # verified upstream one, and this opposite curvature is the only structural
        # meaning the pair of knobs can carry.
        curved = u**_POWER_EXPONENT
        return _normalise_endpoints(curved).to(torch.float32)

    def shift(self, u: Tensor) -> Tensor:
        """tsr_k 时间扭曲 t = k·u / (1 + (k-1)·u)；严格单调、固定 0/1 / monotone warp fixing 0 and 1."""
        # ⚠️ 重构 / RECONSTRUCTION: tsr_k 被重构为 flow matching 里的标准 timestep shift。
        # 上游公布的只是 "tsr_k=16.0 / 4.0" 两个数，没有公布它进哪条公式。选这一条的理由：
        # 它是常见形式里唯一同时满足「固定两端 + 严格单调 + 只带一个参数」的；
        # 方向上 t'(0)=k、t'(1)=1/k，k>1 时步长在 t→1 处收紧，和 tail_steps 的末端加密同向，
        # 也和「折叠是在 t→1 那一段定下来的」一致。bb_ca 的 k=16 比 local_latents 的 k=4
        # 激进 4 倍，所以主链坐标的步数几乎全花在接近干净数据的那一端。
        # tsr_k is reconstructed as the standard flow-matching timestep shift. Upstream
        # publishes the two values but not the formula they feed. This form is the only
        # common one that fixes both endpoints, is strictly monotone and takes a single
        # parameter. Direction: t'(0)=k and t'(1)=1/k, so k>1 tightens the step size as
        # t -> 1 — the same end tail_steps refines, and the end where the fold is decided.
        #
        # ⚠️ 这条公式带来的一个实测后果，写给 sampler.py / viz 的作者 ⚠️
        # k=16 的 bb_ca 很激进：timesteps(60) 的第一步就从 t=0 跳到 0.317，而 t<=0.02 的
        # 下端 ODE 区里只剩 t=0 这一个点（上端 ODE 区却有 45 个）。local_latents(k=4) 则
        # 分布均匀得多（下端 5 个、上端 11 个、中间 55 个）。所以轨迹动画的第一帧会是一次
        # 大跳 —— 这是本文件这组重构公式的性质，**不是**上游的说法，也不是 bug。
        # ⚠️ A measured consequence of this formula, for whoever writes sampler.py / the viz:
        # bb_ca (k=16) is aggressive — the first step of timesteps(60) jumps from t=0 to
        # 0.317, leaving only the single knot t=0 inside the t <= 0.02 bottom ODE band (the
        # top band holds 45). local_latents (k=4) is far more even (5 / 55 / 11). So the
        # first frame of a trajectory movie is one big jump. That is a property of THESE
        # reconstructed formulas, not an upstream claim, and not a bug.
        k = float(self.config.tsr_k)
        return k * u / (1.0 + (k - 1.0) * u)

    def num_timesteps(self, num_steps: int | None = None) -> int:
        """``timesteps()`` 的长度，不建张量 / the contracted grid length, without building it."""
        n = DEFAULT_NUM_STEPS if num_steps is None else int(num_steps)
        if n < 1:
            raise ValueError(f"num_steps 必须 >= 1 / must be >= 1, got {n}")
        tail = min(int(self.config.tail_steps), n)
        return n + tail * (int(self.config.tail_step_multiplier) - 1) + 1

    def timesteps(self, num_steps: int | None = None) -> Tensor:
        """严格递增的一维采样网格，t[0]=0.0、t[-1]=1.0 / strictly increasing 1-D grid, 0 -> 1."""
        n = DEFAULT_NUM_STEPS if num_steps is None else int(num_steps)
        if n < 1:
            raise ValueError(f"num_steps 必须 >= 1 / must be >= 1, got {n}")
        # 三段流水线：基础疏密(schedule_mode) → 时间扭曲(tsr_k) → 末端加密(tail_*)。
        # The pipeline: base spacing (schedule_mode) -> warp (tsr_k) -> tail refinement.
        t = self.shift(self.base_grid(n))

        # tail_steps 可能比 num_steps 还大（冒烟测试会用很小的步数），所以夹一下。
        # 夹过之后长度读作 num_steps + min(tail_steps, num_steps)·(mult-1) + 1；在契约
        # 写死的 num_steps >= tail_steps 区间里，它逐字就是契约 §4.2 的那条公式。
        # tail_steps can exceed num_steps (smoke runs use very few steps), hence the clamp.
        # The length then reads num_steps + min(tail_steps,num_steps)*(mult-1) + 1, which
        # is verbatim the contract §4.2 formula throughout its stated domain.
        tail = min(int(self.config.tail_steps), n)
        mult = int(self.config.tail_step_multiplier)

        # 每份区间插 mult-1 个内点，再把**原始节点**原封不动接回去。不用
        # lo+(hi-lo)*1.0 去重算右端点，是为了让细分后的网格仍然精确包含原节点。
        # Insert mult-1 interior points per interval, then re-append the ORIGINAL knot
        # rather than recomputing it as lo+(hi-lo)*1.0, so the refined grid still contains
        # the unrefined knots exactly.
        frac = torch.arange(1, mult, dtype=t.dtype) / float(mult)
        pieces: list[Tensor] = [t[: n - tail + 1]]
        for i in range(n - tail, n):
            lo, hi = t[i], t[i + 1]
            pieces.append(lo + (hi - lo) * frac)
            pieces.append(hi.reshape(1))
        out = torch.cat(pieces)

        # 端点钉死：base_grid 和 shift 各自已经精确命中 0/1，但这条不变量是测试直接断言
        # 的，不留给上游两步浮点运算的运气。
        # Pin the endpoints: base_grid and shift each already land exactly on 0/1, but this
        # invariant is asserted directly by the tests and is not left to float luck.
        out[0] = 0.0
        out[-1] = 1.0
        return out

    # ── 噪声 / the noise ──────────────────────────────────────────────────────

    def noise_scale(self, t: Tensor | float) -> Tensor:
        """t 处的注噪强度，t=1 处恰好为 0 / per-step noise magnitude, exactly zero at t=1."""
        tt = torch.as_tensor(t)
        if not torch.is_floating_point(tt):
            tt = tt.to(torch.get_default_dtype())
        # 夹到 [0,1]：时间按约定就住在这个区间里，夹一下可以让越界输入变成端点行为，
        # 而不是在 "1/t" 分支里变出一个负的噪声强度（负 sigma 会静默地把采样搞反）。
        # Clamp to [0,1]: time lives there by convention, and clamping turns an
        # out-of-range input into endpoint behaviour instead of a NEGATIVE noise scale in
        # the "1/t" branch, which would silently invert the sampler.
        tt = tt.clamp(0.0, 1.0)
        sigma = float(self.config.tsr_sigma)

        if self.config.noise_mode == "1/t":
            # ⚠️ 重构 / RECONSTRUCTION: "1/t" 被重构为 sigma·(1-t)/t。
            # 名字给了 1/t 这一项；契约 §4.2 同时要求 noise_scale(1)==0，而光写 sigma/t
            # 在 t=1 处等于 sigma、不等于 0 —— 两条约束只有加上 (1-t) 这个包络才能同时满足。
            # 这个包络不是硬凑的：按 §1.2 的约定，(1-t) 本身就是「还剩多少噪声」。
            # "1/t" is reconstructed as sigma*(1-t)/t. The name supplies the 1/t factor;
            # contract §4.2 also requires noise_scale(1)==0, which a bare sigma/t does not
            # satisfy (it equals sigma there). The (1-t) envelope is the only way to honour
            # both, and it is not arbitrary: under §1.2, (1-t) IS the remaining noise
            # fraction. t=1 gives an exact 0.0 because the factor (1-t) is exactly 0.0.
            return sigma * (1.0 - tt) / tt.clamp_min(_T_EPS)

        # ⚠️ 重构 / RECONSTRUCTION: "tan" 被重构为 sigma·tan(pi/2·(1-t))。
        # t=1 → tan(0)=0（精确零，满足不变量）；t→0 → 奔向极点，同样被 t_lim_ode_below
        # 的确定性区间挡在采样循环外面。
        # ★ 这里的 clamp_min 不是凑整，是在躲一个真实的浮点陷阱 ★ float32 的 pi/2 舍入
        # 之后**比真实的 pi/2 大**，所以 t=0 时 tan 会直接**越过极点变成大负数** ——
        # 一个负的噪声强度不会报错，只会把采样悄悄带偏。用和 "1/t" 分支同一个 _T_EPS
        # 把参数压在极点左边：两条重构公式的极点都在 t→0，于是守卫也是同一个。
        # ★ The clamp_min dodges a real floating-point trap, not a tidiness issue ★ pi/2
        # rounds UP in float32, so at t=0 the tangent lands PAST the pole and returns a
        # large NEGATIVE value — a negative noise scale raises nothing and silently
        # corrupts sampling. The same _T_EPS as the "1/t" branch keeps the argument on the
        # near side: both reconstructions have their pole at t -> 0, so both share a guard.
        # 和上面那条重构相比：两条曲线在 t=0.5 处都等于 sigma，但 tan 在噪声端更温和、
        # 在干净端更重（t=0.2: 3.08 vs 4.00；t=0.8: 0.325 vs 0.250）。这是本文件这两条
        # 重构公式之间的关系，**不是**上游的说法。
        # "tan" is reconstructed as sigma*tan(pi/2*(1-t)): exactly 0 at t=1, blowing up as
        # t -> 0 where the t_lim_ode_below ODE region again keeps it out of the loop. The
        # two reconstructed curves cross at t=0.5; tan is gentler at the noise end and
        # heavier at the clean end. That relation describes THESE formulas, not upstream.
        return sigma * torch.tan(math.pi / 2.0 * (1.0 - tt.clamp_min(_T_EPS)))

    def is_ode_step(self, t: float) -> bool:
        """该步是否走确定性 Euler / True when this step integrates deterministically (no noise)."""
        # ⚠️ 重构 / RECONSTRUCTION: 名字 t_lim_ode / t_lim_ode_below 和数值 0.95 / 0.02 是
        # 上游核实过的（契约 §1）；「两端之外走 ODE、中间走 SDE」这层语义是重构。
        # 为什么两端都确定性：t→0 时样本本来就是纯高斯，再注噪没有信息可加，而重构出来的
        # noise_scale 在那里还发散；t→1 时折叠已经定下来，抖动只会破坏结果。
        # The names and the values 0.95 / 0.02 are upstream-verified (contract §1); the
        # semantics "ODE outside both ends, SDE in between" is the reconstruction. Both
        # ends are deterministic because at t -> 0 the state is already pure Gaussian (and
        # the reconstructed noise_scale diverges there), and at t -> 1 the fold has
        # settled, so jitter can only damage it.
        cfg = self.config
        return bool(t >= cfg.t_lim_ode or t <= cfg.t_lim_ode_below)

    # ── 前向加噪与目标速度 / forward interpolation and target velocity ─────────

    def add_noise(self, clean: Tensor, noise: Tensor, t: Tensor | float) -> Tensor:
        """x_t = (1-t)·noise + t·clean；clean/noise 同形，t 标量或 (B,) / the §1.2 forward path."""
        # 形状不一致时 torch 会广播出一个尺寸离谱的张量而不报错（(B,N,3) 对 (B,N,1) 就是
        # 典型例子），所以这里先拦一道 —— 这类错误往下游表现为「loss 不降」，极难定位。
        # Mismatched shapes would broadcast into a wrong-sized tensor without raising
        # ((B,N,3) against (B,N,1) is the classic case); downstream that shows up only as
        # "the loss does not go down", which is very hard to trace back.
        if clean.shape != noise.shape:
            raise ValueError(
                f"clean 与 noise 形状必须一致 / shapes must match: "
                f"{tuple(clean.shape)} vs {tuple(noise.shape)}"
            )
        # 契约 §4.2 的不变量写的是 add_noise(c, n, 0) / add_noise(c, n, 1)，所以 t 的标注
        # 放宽到 Tensor | float：裸 0 / 1 必须能用。两端都是精确的 ——
        # t=0 → 1.0*noise + 0.0*clean = noise；t=1 → 0.0*noise + 1.0*clean = clean。
        # Contract §4.2 writes the invariant with a bare 0 / 1, so the annotation is widened
        # to Tensor | float. Both endpoints are exact, not approximate.
        tt = _broadcast_t(t, clean)
        return (1.0 - tt) * noise + tt * clean

    def target_velocity(self, clean: Tensor, noise: Tensor) -> Tensor:
        """v* = clean - noise，沿路径恒定 / the constant regression target of §1.2."""
        # 「沿路径恒定」是这条约定最有用的一面：同一个 (x_0, x_1) 对在任何 t 上的回归目标
        # 都是同一个向量，所以网络只需在一个 t 上采样就能学到整条路径，
        # 而 losses.clean_estimate(x_t, v*, t) 在任何 t 上都恒等于 clean。
        # "Constant along the path" is the useful half of the convention: one (x_0, x_1)
        # pair has the SAME target at every t, so one sampled t teaches the whole path, and
        # losses.clean_estimate(x_t, v*, t) returns clean at every t.
        if clean.shape != noise.shape:
            raise ValueError(
                f"clean 与 noise 形状必须一致 / shapes must match: "
                f"{tuple(clean.shape)} vs {tuple(noise.shape)}"
            )
        return clean - noise

    # ── 积分一步 / one integration step ───────────────────────────────────────

    def step(
        self,
        state: Tensor,
        velocity: Tensor,
        t_cur: float,
        t_next: float,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """走一步 Euler，SDE 步再叠 sigma·sqrt(dt)·eps / one Euler step, noise only on SDE steps."""
        lo, hi = float(t_cur), float(t_next)
        dt = hi - lo
        # 采样严格沿 t: 0 → 1 积分，倒着走只可能是调用方的 bug。不静默吞掉：sqrt(负数)
        # 会变成 nan 一路传下去，等到采样结束才发现，那时已经分不清是哪一步坏的。
        # Sampling integrates strictly 0 -> 1, so a backwards dt is a caller bug. Do not
        # swallow it: sqrt of a negative would spread nan silently to the end of the run.
        if dt < 0.0:
            raise ValueError(f"t_next 必须 >= t_cur / must be >= t_cur: {hi} < {lo}")

        out = state + velocity * dt
        if self.is_ode_step(lo):
            return out

        # 注噪强度按**步长**缩放：Euler-Maruyama 的扩散项是 sigma·sqrt(dt)·N(0,1)，
        # 不是 sigma·dt —— 写成 dt 的话细分末端步数时噪声会被系统性地压掉。
        # The diffusion term of Euler-Maruyama scales with sqrt(dt), not dt: using dt would
        # systematically shrink the injected noise whenever the tail steps are subdivided.
        # ★ 幅度归一化 ★ noise_scale 给的是**形状**，不是绝对幅度（见 SchedulerConfig.churn
        # 里的实测证据：按绝对幅度读会把 CA-CA 键长从 0.350 nm 炸到 4.99 nm）。
        # 除以 tsr_sigma 让两条重构曲线在 t=0.5 处都归一到 1；clamp 到 1 把 t→0 的极点
        # 压平（t_lim_ode_below 只挡住 t<=0.02，0.02~0.5 这段仍然会发散）；
        # 再乘 churn 这个唯一的幅度旋钮。churn=0 → 纯概率流 ODE。
        # ★ Amplitude normalisation ★ noise_scale returns a SHAPE. Dividing by tsr_sigma
        # normalises both reconstructions to 1 at t=0.5; the clamp flattens the pole as
        # t -> 0 (t_lim_ode_below only guards t <= 0.02); churn is the one amplitude knob.
        sigma_ref = abs(float(self.config.tsr_sigma)) or 1.0
        shape = min(float(self.noise_scale(lo)) / sigma_ref, 1.0)
        std = float(self.config.churn) * shape * math.sqrt(dt)
        # 用 empty_like().normal_(generator=...) 而不是 randn_like：randn_like 不收
        # generator，而可复现的采样必须能把 generator 传进来。generator 的 device 要和
        # state 一致，否则 torch 会报错（CPU generator 配 CUDA 张量是最常见的那一种）。
        # empty_like().normal_(generator=...) is used because randn_like takes no generator
        # and reproducible sampling needs one. The generator's device must match state's.
        eps = torch.empty_like(out).normal_(generator=generator)
        return out + std * eps
