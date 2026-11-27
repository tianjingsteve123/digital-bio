"""
rfd4lab.model.lora —— LoRA 注入，以及上游最危险的那个坑 / LoRA injection and upstream's footgun
================================================================================================

这是什么 / What this is
------------------------
一个最小但完整的 LoRA 实现：``LoRALinear`` 把一个**冻结的** ``nn.Linear`` 包成
``y = W x + (alpha/r)·B(A(x))``，``inject_lora`` 按**属性名**把整棵模块树里的目标
Linear 换掉，``LoRAReport`` 报告命中了哪些路径、可训练多少参数。
只依赖 ``torch`` 与 ``rfd4lab.constants``（后者是纯标准库），CPU 可跑。
A minimal but complete LoRA: ``LoRALinear`` wraps a FROZEN ``nn.Linear`` as
``y = W x + (alpha/r)·B(A(x))``, ``inject_lora`` swaps every target Linear in a module
tree by ATTRIBUTE NAME, and ``LoRAReport`` says which paths were hit and how many
parameters became trainable. ``torch`` plus the stdlib-only ``rfd4lab.constants``.

★★ 复现并且**拆除**上游最危险的坑 ★★ / ★★ reproducing AND defusing the footgun ★★
-------------------------------------------------------------------------------------
契约 §1 核实过的两套 target_modules 名字:

    原生 rfproteina 路径 / the native path   ["to_qkv", "to_out_node"]
    Diffusers 移植版     / the Diffusers port ["to_q", "to_k", "to_v", "to_out"]

Diffusers 转换时把**融合的** ``to_qkv`` 拆成了 ``to_q``/``to_k``/``to_v``，并把
``to_out_node`` 改名成 ``to_out``。于是用错名字 → 命中 **0 个模块**，
而 **PEFT 在命中 0 个模块时不抛异常**：训练照跑、loss 照打印、显存照吃，
LoRA 分支根本不在计算图里 —— 跑几个小时，学到的东西精确等于零。
``inject_lora(strict=True)`` 就是为这件事存在的：**命中 0 个直接抛**。
The Diffusers conversion SPLIT the fused ``to_qkv`` into ``to_q``/``to_k``/``to_v`` and
renamed ``to_out_node`` to ``to_out``. Using the wrong set matches ZERO modules — and
PEFT does NOT raise: training runs, the loss prints, VRAM is consumed, and after hours
the model has learned exactly nothing. ``inject_lora(strict=True)`` exists for precisely
this: a zero match RAISES. That is the single most valuable line in this file.

★ 第二个硬性前提：``nn.attention_type=torch`` ★ / ★ the second hard precondition ★
``attention_backend_guard`` 复现 ``rfproteina/utils/lora.py`` 里的显式检查，上游原话:
    "PEFT LoRA requires nn.attention_type=torch; fused attention bypasses adapter
     forwards."
因为 cuequivariance 的融合 attention 会**绕过 adapter 的 forward**，LoRA 一样不参与
计算。官方发布的 LoRA 配置里也把 attention_type 写死成 torch。
Reproduces the explicit check in ``rfproteina/utils/lora.py``: the fused cuequivariance
attention bypasses the adapter forward entirely, so LoRA would contribute nothing. The
released LoRA config pins ``attention_type: torch`` too.

官方 LoRA 配方 / the official recipe (契约 §1, 核实自发布的 adapter 配置)
-------------------------------------------------------------------------
    r=32, lora_alpha=64.0, lora_dropout=0.0, bias="none",
    init_lora_weights="gaussian", target_modules=["to_q","to_k","to_v","to_out"]
    只适配 transformer，VAE 完全冻结 / transformer only, VAE fully frozen
    → 2,752,512 可训练参数 = 全模型的 0.63%

这条是本复现里**精确成立**的两条恒等式之一（契约 §1.1）:
    14 × 4 × 2 × 768 × 32 == 2,752,512
This identity is one of only two things this reproduction reproduces EXACTLY.

⚠️ 范围声明 / SCOPE STATEMENT ⚠️
---------------------------------
本模块（以及整个 ``rfd4lab.model``）复现的是 RFD4-Proteina **公开文档里的架构与训练
目标**。它**不加载**官方的 435M 权重，参数量也**不**与上游逐位一致 —— 只有契约 §1.1
的两条恒等式是精确的。上游没有公布 LoRA 分支的初始化细节与 dropout 的插入位置，
这些在下面逐条用 ⚠️ 标注为重构。
This module reproduces the DOCUMENTED architecture and training objective of
RFD4-Proteina. It does NOT load the official 435M weights and its parameter count is NOT
bit-identical to upstream — only the two identities in contract §1.1 are exact. Upstream
publishes the LoRA RECIPE (r / alpha / dropout / bias / init name / target names), not
the branch's initialisation formula; everything reconstructed below is marked.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor, nn

from rfd4lab.constants import (
    DIFFUSERS_LORA_TARGETS,
    NATIVE_LORA_TARGETS,
    official_lora_param_count,
)

__all__ = [
    "LORA_INITS",
    "REQUIRED_ATTENTION_TYPE",
    "LoRALinear",
    "LoRAReport",
    "attention_backend_guard",
    "count_lora_parameters",
    "inject_lora",
]


# =============================================================================
# 模块常量 / module constants
# =============================================================================

#: LoRA 唯一合法的 attention 后端名 —— 契约 §1 与 ``rfproteina/utils/lora.py`` 的显式检查。
#: ⚠️ 不要和 ``constants.DENSE_MASK_BACKENDS`` 混为一谈：那一组说的是 **SDPA 的 kernel
#: 后端**（pair bias 是加性 dense mask，所以 FlashAttention 系会报错）；这里说的是
#: rfproteina 自己的 Hydra 旋钮 ``nn.attention_type``，它只有取 "torch" 时 adapter 的
#: forward 才会真的被调用。两件事都真实存在，但不是同一个旋钮。
#: The only attention backend LoRA may run on, per contract §1. ⚠️ Not to be confused
#: with ``constants.DENSE_MASK_BACKENDS``: that list is about SDPA kernels (the pair bias
#: is an additive dense mask, so FlashAttention-family kernels raise), whereas this is
#: rfproteina's own Hydra knob ``nn.attention_type``, which must be "torch" or the
#: adapter's forward is never called. Two real constraints, two different knobs.
REQUIRED_ATTENTION_TYPE: str = "torch"

#: A 矩阵支持的初始化方式 / the supported initialisations for the A matrix.
#: 官方配方只用到 "gaussian"（契约 §1 的 ``init_lora_weights="gaussian"``）；
#: "kaiming" 是 PEFT 的默认档，留着是为了能和默认配置做对照实验。
#: The official recipe only ever uses "gaussian" (contract §1); "kaiming" is PEFT's
#: default option, kept so a default-config ablation is possible.
LORA_INITS: tuple[str, ...] = ("gaussian", "kaiming")


# =============================================================================
# 适配器本体 / the adapter itself
# =============================================================================


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a rank-r branch: y = W x + (alpha/r) * B(A(x))."""

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        dropout: float = 0.0,
        init: str = "gaussian",
    ) -> None:
        """包住一个 Linear / wrap one Linear; side effect: `base` is frozen in place, B starts at 0."""
        super().__init__()
        # r=0 在 PEFT 里是「禁用适配器」的意思，但在这里它会让 scaling 除零；与其返回一个
        # 悄悄什么都不做的对象，不如直接拒绝 —— 本文件的全部主题就是拒绝静默空转。
        # r=0 means "adapter disabled" in PEFT, but here it would divide by zero in
        # `scaling`. Rather than hand back an object that silently does nothing, refuse:
        # refusing silent no-ops is this entire file's reason to exist.
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got r={r}")
        if init not in LORA_INITS:
            raise ValueError(f"init must be one of {LORA_INITS}, got {init!r}")

        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)

        # ★ 官方配方是 r=32 / alpha=64.0，即 alpha = 2r，scaling 恰好是 2.0 ★
        # 把 alpha 和 r 分开存而不是只存 scaling：换 r 做显存消融时，惯例是同时把 alpha
        # 调成 2r（上游的 finetune 预设就是这么写的），两个数都留着才看得出来。
        # ★ The official recipe is r=32 / alpha=64.0, i.e. alpha = 2r, so scaling == 2.0 ★
        # alpha and r are stored separately rather than collapsed into `scaling` because
        # the convention when sweeping r is to move alpha to 2r with it (upstream's
        # fine-tune preset does exactly that), and that is only visible if both survive.
        self.scaling = self.alpha / self.r

        # ★ 冻结基座权重 ★ LoRA 的全部意义就是只训练 A/B：优化器状态从 ~160M 参数掉到
        # 百万级，这才是 16 GB 上能微调的根本原因（上游 PRESET_FINETUNE 的注释）。
        # ★ Freeze the base ★ training only A/B is the whole point: optimizer state drops
        # from ~160M parameters to ~1M, which is what makes fine-tuning viable at 16 GB.
        self.base.requires_grad_(False)

        # A/B 必须和基座同 device 同 dtype：注入通常发生在模型已经 .to("cuda")/bf16 之后，
        # 用默认 factory kwargs 建出来的 fp32-CPU 张量会在 forward 里才炸，离现场很远。
        # A/B must match the base's device and dtype: injection usually happens after the
        # model was moved to cuda/bf16, and defaulting to fp32-CPU would only blow up far
        # away inside forward.
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Linear(base.in_features, self.r, bias=False, **factory)
        self.lora_B = nn.Linear(self.r, base.out_features, bias=False, **factory)

        # ⚠️ 重构 / RECONSTRUCTION: dropout 的插入位置（作用在**进入 A 之前的 x** 上）。
        # 契约 §1 只钉死了 lora_dropout=0.0 这个**取值**，没说它插在哪。取 PEFT 的位置。
        # 官方配方是 0.0，所以这条分支在复现官方配方时根本不会被启用。
        # ⚠️ Where dropout sits (on x, before A) is not pinned by the contract: §1 pins
        # only the VALUE lora_dropout=0.0. We take PEFT's placement. With the official
        # recipe the branch is never active at all.
        self.lora_dropout: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if init == "gaussian":
            # ⚠️ 重构 / RECONSTRUCTION: std = 1/r。契约 §1 只给了
            # init_lora_weights="gaussian" 这个**名字**，没有给方差。1/r 是 PEFT 对
            # "gaussian" 的实现约定；随 r 变大而收窄，是为了让 B@A 的初始尺度不随秩膨胀。
            # ⚠️ std = 1/r: §1 pins only the NAME init_lora_weights="gaussian", not the
            # variance. 1/r is PEFT's convention for that option; narrowing with r keeps
            # the initial scale of B@A from growing with the rank.
            nn.init.normal_(self.lora_A.weight, std=1.0 / self.r)
        else:
            # ⚠️ 重构 / RECONSTRUCTION: a=sqrt(5) 是 nn.Linear 自己的默认初始化参数，
            # 不是上游数字；只在 init="kaiming" 的对照实验里用到。
            # ⚠️ a=sqrt(5) is nn.Linear's own default, not an upstream number; it is only
            # reachable from the "kaiming" ablation path.
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))

        # ★ B 必须零初始化 ★ 这样 B(A(x)) ≡ 0，刚注入的适配器在 forward 上是**精确**的
        # 恒等（不是近似）：微调从「和基座完全一致」开始，第一步不会把预训练模型打乱。
        # 测试会用 torch.equal 逐位比对这一点。
        # ★ B MUST start at zero ★ then B(A(x)) is identically 0 and a freshly injected
        # adapter is an EXACT no-op on the forward pass — not an approximate one. Fine-
        # tuning starts from the base model's own behaviour and the first step cannot
        # scramble the pretrained weights. The test checks this bit-for-bit.
        nn.init.zeros_(self.lora_B.weight)

    @property
    def lora_parameters(self) -> list[Tensor]:
        """这一层里真正会被训练的参数 / the trainable parameters here: [A.weight, B.weight]."""
        # 标成 Tensor 而不是 nn.Parameter：torch 的类型存根把 Linear.weight 标为 Tensor，
        # 标 Parameter 只是在对编译器撒一个它当场就能拆穿的谎。运行期它们确实是
        # Parameter，但类型签名该说的是**调用方拿到什么**。
        # Typed Tensor, not nn.Parameter: torch's stubs type Linear.weight as Tensor, so
        # claiming Parameter is a lie the checker catches immediately. At runtime they are
        # Parameters, but a signature should describe what the CALLER receives.
        return [self.lora_A.weight, self.lora_B.weight]

    def forward(self, x: Tensor) -> Tensor:
        """x (..., in_features) -> (..., out_features); 刚注入时逐位等于基座 / bit-exact base at init."""
        # 残差写法（基座 + 旁路），不是合并写法：基座权重保持冻结且不被改写，适配器可以
        # 随时摘掉；而且 B=0 时加的是精确的 0.0，恒等性是 IEEE 层面的，不靠容差。
        # Residual form (base + branch), not a merged weight: the base stays frozen and
        # unmodified so the adapter can be removed at any time, and with B=0 we are adding
        # an exact 0.0 — the no-op is an IEEE fact, not a tolerance.
        return self.base(x) + self.scaling * self.lora_B(self.lora_dropout(self.lora_A(x)))

    def merged_weight(self) -> Tensor:
        """W + (alpha/r)·B@A -> (out_features, in_features); 等价性测试用 / for the equivalence test."""
        # nn.Linear 的 weight 是 (out, in)：B.weight (out, r) @ A.weight (r, in) -> (out, in)。
        # 只有在 dropout=0（或 eval 模式）时合并才与 forward 严格等价 —— 官方配方正是 0.0。
        # nn.Linear stores weight as (out, in): B.weight (out, r) @ A.weight (r, in).
        # Merging matches forward exactly only when dropout is 0 (or in eval mode); the
        # official recipe's 0.0 makes that the normal case.
        return self.base.weight + self.scaling * (self.lora_B.weight @ self.lora_A.weight)


@dataclass(frozen=True)
class LoRAReport:
    """一次注入的结果 / the outcome of one injection: which paths matched and what now trains."""

    matched: tuple[str, ...]
    trainable: int
    total: int

    @property
    def percent(self) -> float:
        """可训练参数占比 / trainable share in percent; 0.0 when the host has no parameters."""
        # 官方口径：2,752,512 / 435,600,856 = 0.63%（契约 §1）。这里的 total 是**注入之后**
        # 整个宿主的参数量，所以分母比官方多了那 2.75M —— 两种口径都四舍五入到 0.63%。
        # Official figure: 2,752,512 / 435,600,856 = 0.63% (contract §1). `total` here is
        # the host's parameter count AFTER injection, so the denominator carries the extra
        # 2.75M; both conventions round to 0.63%.
        return 0.0 if self.total == 0 else 100.0 * self.trainable / self.total


# =============================================================================
# 注入 / injection
# =============================================================================


def _linear_name_hits(module: nn.Module, names: Sequence[str]) -> int:
    """数这组属性名能命中多少个子 Linear / count child Linears whose attribute name is in `names`."""
    # 和上游 inspect 子命令里的诊断逐字同构：取完整路径的最后一段再比对，
    # 因为 LoRA 匹配的是**属性名**而不是路径前缀。
    # Structurally identical to the diagnostic in upstream's `inspect` subcommand: compare
    # the LAST path segment, because LoRA matches by ATTRIBUTE NAME, not by path prefix.
    wanted = set(names)
    return sum(
        1
        for path, child in module.named_modules()
        if isinstance(child, nn.Linear) and path.rsplit(".", 1)[-1] in wanted
    )


def _zero_match_message(module: nn.Module, targets: Sequence[str]) -> str:
    """命中 0 个时的报错正文 / the body of the zero-match error; pure string building, no side effects."""
    diffusers_hits = _linear_name_hits(module, DIFFUSERS_LORA_TARGETS)
    native_hits = _linear_name_hits(module, NATIVE_LORA_TARGETS)

    lines = [
        f"inject_lora matched ZERO modules with targets={tuple(targets)}.",
        "★ 这就是上游最危险的坑：PEFT 命中 0 个模块时**不会**抛异常 ★",
        "★ This is upstream's worst footgun: PEFT does NOT raise on a zero match ★",
        "训练会照跑、loss 照打印、显存照吃，但 LoRA 分支不在计算图里，几小时后学到的",
        "东西精确等于零。strict=True 就是为了把这种静默空转变成一个立刻可见的错误。",
        "Training would run, the loss would print, VRAM would be consumed — and after "
        "hours nothing at all would have been learned. strict=True turns that silent "
        "no-op into an immediate, visible failure.",
        f"本模块里的命中数 / hits in this module: "
        f"{tuple(DIFFUSERS_LORA_TARGETS)} -> {diffusers_hits}, "
        f"{tuple(NATIVE_LORA_TARGETS)} -> {native_hits}",
    ]
    if diffusers_hits and not native_hits:
        lines.append(
            "这个模型用的是 Diffusers 命名（qkv 已拆开）：改用 DIFFUSERS_LORA_TARGETS。"
            " / This module uses the Diffusers names (split qkv): pass "
            "DIFFUSERS_LORA_TARGETS."
        )
    elif native_hits and not diffusers_hits:
        lines.append(
            "这个模型用的是原生 rfproteina 命名（qkv 是融合的）：改用 NATIVE_LORA_TARGETS。"
            " / This module uses the native rfproteina names (fused qkv): pass "
            "NATIVE_LORA_TARGETS."
        )
    else:
        lines.append(
            "两套官方名字都命中 0 个：检查传进来的是不是 transformer 本体"
            "（VAE 是冻结的，不该被适配）。 / Neither official set matches: check that "
            "the transformer itself was passed (the VAE is frozen and never adapted)."
        )
    return "\n".join(lines)


def inject_lora(
    module: nn.Module,
    *,
    targets: Sequence[str],
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.0,
    init: str = "gaussian",
    strict: bool = True,
) -> LoRAReport:
    """按属性名把子 Linear 换成 LoRALinear / swap child Linears by ATTRIBUTE NAME; mutates in place."""
    # 默认 r=32 / alpha=64.0 就是契约 §1 核实过的官方配方（OFFICIAL_LORA），
    # 这样「不传参数直接调」得到的就是官方那一套。
    # The defaults r=32 / alpha=64.0 ARE the official recipe verified in contract §1, so
    # calling this with no tuning knobs reproduces the released adapter's configuration.
    if not targets:
        raise ValueError("targets is empty: inject_lora would match nothing by construction")

    wanted = set(targets)
    matched: list[str] = []
    trainable = 0

    # 先把 named_modules() 物化成 list 再改树：边遍历边 setattr 会动到生成器正在走的
    # 结构。物化之后新插入的 LoRALinear 不会被这轮循环看到，也就不会被二次包装。
    # Materialise named_modules() before mutating: setattr during the walk would disturb
    # the generator's own traversal. After the snapshot, the freshly inserted LoRALinear
    # modules are invisible to this loop and so cannot be wrapped twice.
    for parent_path, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name not in wanted:
                continue
            # 名字对上但不是 Linear：跳过而不是报错。目标名是按属性名匹配的，别的模块
            # 恰好重名是可能的；把它算成命中反而会让 matched 数对不上 4*nlayers。
            # Name matches but the child is not a Linear: skip rather than raise. Targets
            # match by attribute name, so an unrelated module may share a spelling;
            # counting it as a hit would throw off the 4*nlayers match count.
            if not isinstance(child, nn.Linear):
                continue
            adapted = LoRALinear(child, r=r, alpha=alpha, dropout=dropout, init=init)
            setattr(parent, child_name, adapted)
            matched.append(f"{parent_path}.{child_name}" if parent_path else child_name)
            trainable += sum(p.numel() for p in adapted.lora_parameters)

    # ★ 全文件的重点就是这三行 ★ 命中 0 个 => 抛，不给静默空转任何机会。
    # ★ These three lines are the point of the whole file ★ zero matches => raise; a
    # silent no-op never gets the chance to waste a training run.
    if not matched and strict:
        raise ValueError(_zero_match_message(module, targets))

    # ★ 调用顺序很要紧 ★ 要冻结宿主的其余部分，必须**先** module.requires_grad_(False)
    # 再调 inject_lora：反过来会把刚建好的 A/B 一起冻住，于是可训练参数变成 0 个 ——
    # 又一次静默空转，只是换了个入口。inject_lora 只冻结它亲手包住的那些 Linear。
    # ★ Call order matters ★ to freeze the rest of the host, call
    # module.requires_grad_(False) BEFORE inject_lora: the other order freezes the
    # just-created A/B too, leaving zero trainable parameters — the same silent no-op
    # through a different door. inject_lora freezes only the Linears it wraps itself.
    #
    # ★ 第三道「跑了但没学」的门：把 LoRA 挂到一个**未训练**的基座上 ★
    # 本复现的 transformer 用 AdaLN-Zero，``to_cond`` 是零初始化的；一旦按上面的顺序
    # 冻结基座，这些 gate 会**永远**保持 0，于是每条残差分支都被乘以 0，分支里的 LoRA
    # 收到的梯度精确为 0 —— 跑得动、loss 有限、什么都学不到。真实微调不会遇到，因为基座
    # 是预训练好的（gate 早就非零）；但在 tiny()/laptop() 上从随机权重起步做 LoRA 冒烟
    # 测试就会撞上。要在未训练基座上验证 LoRA，请同时解冻 AdaLN 的 to_cond。
    # ★ A third "runs but learns nothing" door: adapting an UNTRAINED base ★ this
    # reproduction's transformer uses AdaLN-Zero with a zero-initialised ``to_cond``.
    # Freeze the base in the order above and those gates stay exactly 0 forever, so every
    # residual branch is multiplied by zero and the LoRA inside it receives exactly zero
    # gradient — it runs, the loss is finite, nothing is learned. Real fine-tuning never
    # hits this because the base is pretrained (its gates are long since non-zero), but a
    # LoRA smoke test starting from random tiny()/laptop() weights walks straight into it.
    # To exercise LoRA on an untrained base, leave AdaLN's to_cond trainable as well.
    total = sum(p.numel() for p in module.parameters())
    return LoRAReport(matched=tuple(matched), trainable=trainable, total=total)


# =============================================================================
# 官方数字与硬性前提 / the official figure and the hard precondition
# =============================================================================


def count_lora_parameters(nlayers: int, token_dim: int, r: int, n_targets: int) -> int:
    """LoRA 可训练参数数 / trainable LoRA params; (14, 768, 32, 4) -> 2,752,512, the official figure."""
    # 公式只在 constants.py 里定义一次（那里是契约 §1 事实的家），这里只是模型层的别名。
    # 复制一份公式过来就会有第二处可以漂移 —— 而这正是本复现唯一能逐位核对的两条恒等式
    # 之一（契约 §1.1）：14 × 4 × 2 × 768 × 32 == 2,752,512。
    # The formula is defined once, in constants.py (the home of contract §1 facts); this is
    # the model layer's alias. A second copy would be a second thing that can drift — and
    # this is one of only two identities this reproduction reproduces exactly (§1.1).
    return official_lora_param_count(nlayers=nlayers, token_dim=token_dim, r=r, n_targets=n_targets)


def attention_backend_guard(attention_type: str) -> None:
    """attention_type 必须是 "torch"，否则抛 / raises unless attention_type == "torch"; returns None."""
    if attention_type == REQUIRED_ATTENTION_TYPE:
        return
    # 上游 rfproteina/utils/lora.py 的原话（契约 §1 / 附件逐字引用）：
    #   "PEFT LoRA requires nn.attention_type=torch; fused attention bypasses adapter
    #    forwards."
    # 为什么是硬性前提而不是性能建议：cuequivariance 的融合 kernel 直接吃基座权重，
    # 根本不会走到 LoRALinear.forward —— 适配器在计算图里不存在，又是一次静默空转。
    # Upstream's own message, quoted verbatim. Why it is a hard precondition and not a
    # performance hint: the fused cuequivariance kernel consumes the base weights directly
    # and never reaches LoRALinear.forward, so the adapter is absent from the graph —
    # the same silent no-op again.
    raise ValueError(
        "PEFT LoRA requires nn.attention_type=torch; fused attention bypasses adapter "
        f"forwards. 收到 / got attention_type={attention_type!r}. "
        "融合 attention 会绕过 adapter 的 forward，LoRA 不会参与任何计算。"
    )
