# 方法 / Method

> **版本范围（2026-12-22 补充）：** 本页保留本仓库早期参考实现与其采用的
> Diffusers 训练路径。原生 RFD4 后续公开的完整公式、双轨 recycling、
> 立体化学与 best-of-four 训练，见 [模型解释与源码对照](model-explained.md)。
> 本页提到“上游未公开”的内容反映当时复现条件，不代表当前上游状态；
> 本地重构公式也不能当成原生实现的精确说明。
>
> This page records the earlier reference reconstruction and its Diffusers training
> path. See the [current native-method guide](model-explained.md) for the published
> equations and an explicit comparison with the local implementation.

RFD4-Proteina 的训练目标、采样过程与架构，以及本复现对应的实现。
The objective, the sampler and the architecture — and what this repository implements.

---

## 1. 流匹配的时间约定（这一节是**推导**，不是猜测）

### The flow-matching convention — derived, not guessed

官方 Diffusers 训练脚本的损失函数，逐字引用：
The official Diffusers training script's loss, quoted verbatim:

```python
estimate = state[name] + (1 - times[name][..., None, None]) * velocity
error    = (clean[name] - estimate) * mask[..., None]
loss    += ((error ** 2).sum(dim=(-1, -2)) / tokens).mean()
```

这段代码本身就把时间约定钉死了。把整流流（rectified flow）的插值写成

This snippet pins the time convention by itself. Write the rectified-flow
interpolation as

$$x_t = (1-t)\,x_0 + t\,x_1,\qquad v^\star = x_1 - x_0$$

代入 `estimate`：
and substitute into `estimate`:

$$
x_t + (1-t)\,v^\star
= (1-t)x_0 + t x_1 + (1-t)(x_1 - x_0)
= t x_1 + (1-t) x_1
= x_1
$$

**只有当 $t=0$ 是纯噪声、$t=1$ 是干净数据时，这才是一个恒等式。** 于是：

**This is an identity only if $t=0$ is pure noise and $t=1$ is clean data.** Hence:

| 量 / quantity | 定义 / definition |
|---|---|
| $t = 0$ | 纯高斯噪声 / pure Gaussian noise |
| $t = 1$ | 干净数据 / clean data |
| 加噪 / forward | $x_t = (1-t)x_0 + t x_1$ |
| 目标速度 / target velocity | $v^\star = x_1 - x_0$（沿路径为常量 / constant along the path） |
| 干净估计 / clean estimate | $\hat{x} = x_t + (1-t)v$ |
| 采样方向 / sampling | $t: 0 \rightarrow 1$ |

这条推导在 `tests/test_losses.py` 里被当作可执行断言：喂进真速度 $v^\star$，
`clean_estimate` 必须返回 $x_1$，损失必须是 0（到 1e-6）。

The derivation is an executable assertion in `tests/test_losses.py`: fed the true
velocity, `clean_estimate` must return $x_1$ and the loss must be zero to 1e-6.

> 注意速度场**不是**噪声预测。模型输出 $v$，损失打分的是由 $v$ 重建出来的
> 干净估计 $\hat{x}$，不是 $v$ 本身。这是 flow matching 与 DDPM 系 $\epsilon$-预测
> 最容易混淆的一点。
>
> The network predicts a velocity, not noise, and the loss scores the
> *reconstruction* $\hat{x}$ rather than $v$ itself.

### 两条模态 / Two modalities

| 名字 / name | 内容 / content | 单位 / unit |
|---|---|---|
| `bb_ca` | 主链 CA 坐标（atom37 的第 1 号位）/ backbone CA coordinates | 纳米 / nanometres |
| `local_latents` | 冻结 VAE 编码出的潜变量 / latents from the frozen VAE | — |

两条模态各有自己的调度器和自己的 $t$，损失是两者之和。监督掩码只覆盖
CA 已解析的 token。

Each modality carries its own scheduler and its own $t$; the loss is their sum,
masked to tokens whose CA is resolved.

官方 README 明确说明：这个目标函数**不包含**原生训练器的序列损失和插入损失。
本复现也不包含 —— 复现一个被明确声明省略的东西只会制造假的「更完整」。

The official README states that this objective omits the native trainer's
auxiliary sequence and insertion losses. This reproduction omits them too.

---

## 2. 调度器 / The scheduler

上游配置里是两个 `RFD4ProteinaScheduler` 实例：
Upstream ships two instances:

| 实例 / instance | `noise_mode` | `schedule_mode` | `tsr_k` | `tsr_sigma` |
|---|---|---|---|---|
| `bb_ca_scheduler` | `1/t` | `log` | 16.0 | 3.0 |
| `local_latents_scheduler` | `tan` | `power` | 4.0 | 12.0 |

共有参数 / shared: `t_lim_ode=0.95`, `t_lim_ode_below=0.02`,
`tail_steps=10`, `tail_step_multiplier=2`。

> ⚠️ 它**不是** `FlowMatchEulerDiscreteScheduler`，也**没有** `num_train_timesteps`。
> 把它当成 diffusers 的标准调度器用会直接失败。
>
> ⚠️ It is **not** `FlowMatchEulerDiscreteScheduler` and has **no**
> `num_train_timesteps`.

### 哪些是事实，哪些是重构 / What is fact and what is reconstruction

| 项 / item | 状态 / status |
|---|---|
| 旋钮**名字**与**官方取值** / knob names and official values | ✅ 读自官方 config / from the official config |
| `t=0` 噪声、`t=1` 数据 / the time convention | ✅ 由官方损失推导（§1）/ derived from the official loss |
| 旋钮背后的**公式** / the formulas behind the knobs | ⚠️ **重构 / RECONSTRUCTION** |

上游没有公开这些公式，所以 `scheduler.py` 里每一条都标了
`# WARNING 重构 / RECONSTRUCTION:`。本复现的选择是：

Upstream does not publish the formulas, so every one is marked in the source.
This reproduction's choices:

- **`schedule_mode`** 决定基础时间网格 $u \in [0,1]$ 的疏密：
  `log` 用 `log1p` 间距，`power` 用 $u^2$。
  shapes the base grid: `log1p` spacing versus a quadratic.
- **`tsr_k`** 是标准的流匹配时间平移
  $t = \dfrac{k\,u}{1 + (k-1)u}$。该映射在端点的导数是 $t'(0)=k$、$t'(1)=1/k$，
  所以 **$k$ 越大，步数越往 $t\to1$（干净端）集中**，而不是往低 $t$ 集中。
  实测（`num_steps=60`，`schedule_mode` 固定）：$k=4$ 时有 8 个节点落在 $t<0.5$、
  26 个落在 $t\ge0.95$；$k=16$ 时是 3 个和 45 个。
  The shift has $t'(0)=k$ and $t'(1)=1/k$, so a **larger $k$ concentrates steps near
  $t\to1$**, the clean end — not near low $t$. (An earlier version of this file stated
  the opposite; it was wrong, and `scheduler.py` has always said the correct thing.)
- **`noise_mode`** 决定随机步注入的噪声幅度 $g(t)$：
  $$\texttt{1/t}:\; g(t)=\sigma\cdot\frac{1-t}{\max(t,\epsilon)}
  \qquad\qquad \texttt{tan}:\; g(t)=\sigma\tan\!\Big(\frac{\pi}{2}(1-t)\Big)$$
  两者都在 $t\to1$ 时**精确为 0** —— 接近干净数据时不再注入噪声。
  both are exactly 0 at $t=1$: no noise injected near clean data.

  > ⚠️ `1/t` 那一项的 $(1-t)$ 包络**不能省**。只写 $\sigma/\max(t,\epsilon)$ 的话，
  > $t=1$ 处等于 $\sigma=3.0$ 而不是 0，与本节下面的那句话以及
  > `tests/test_scheduler.py` 的不变量直接冲突；而且 §2 里的归一化
  > $\min(g(t)/\sigma,1)$ 会退化成恒等于 1，整条噪声包络被抹平 ——
  > 那正是 [`results.md`](results.md) 里 Bug 1 记录的灾难。本文件早先漏了这个包络。
  > ⚠️ The $(1-t)$ envelope is load-bearing: without it $g(1)=\sigma$, the normalisation
  > $\min(g/\sigma,1)$ collapses to a constant 1, and the entire taper flattens — exactly
  > the failure documented as Bug 1. An earlier version of this file omitted it.
- **`t_lim_ode` / `t_lim_ode_below`** 划出确定性区间：
  $t \ge 0.95$ 或 $t \le 0.02$ 走纯 ODE 欧拉步，中间走随机步。
  mark the deterministic bands; the middle is stochastic.
- **`tail_steps` / `tail_step_multiplier`**：最后 10 个区间各再细分 2 份，
  在结构真正定型的地方加密步长。
  subdivide the last ten intervals, refining the grid where the fold is decided.

### 采样 / Sampling

比较两次运行时，先确认计数的对象。[版本常量测试](../tests/test_constants.py#L173-L193)记录了两组数字。Diffusers 配置的 60 项循环深度之和为 180。NIM 的低、中、高三档各有 60 步，主干计算次数分别为 110、185、295。

本仓库参考模型的默认路径还会细分区间并在末节点读数。按这一路径计数，60 个名义步对应 70 个区间、71 次模型前向、216 次主干计算。推导和源码对照见[计算图解](model-explained.md)。

The Diffusers schedule sums to 180 trunk passes. NIM lists 110, 185 and 295 passes across its three 60-step tiers. The local reference count of 216 includes interval subdivision and a final readout. These counts alone do not establish runtime.

> `--recycle` 和 `--steps` 主要增加顺序执行的前向计算次数，通常首先影响耗时。
> 峰值显存还取决于 batch、设计长度、精度、后端、缓存与轨迹保存方式。
> 排查推理 OOM 时先减小 batch，再检查长度及运行配置；不要把缩短长度视为唯一办法。
>
> These controls primarily change sequential compute. Peak memory also depends on
> batch size, length, precision, backend, caching and trajectory retention. Reduce
> batch size first and inspect the remaining settings when diagnosing an OOM.

---

## 3. 架构 / Architecture

```
                       ┌─────────────────────────────────────────┐
  bb_ca (B,N,3) ──┐    │  RFD4ProteinaTransformer                │
                  ├───▶│                                         │
  local_latents ──┘    │   token track  (B,N,token_dim)          │
     (B,N,latent)      │        │                                │
                       │        │   ┌──────────────────────────┐ │
  t_bb_ca      ──┐     │        ├──▶│ mhba.mha                 │ │
  t_local_lat  ──┴────▶│ AdaLN  │   │  to_q to_k to_v to_out   │ │
     sinusoidal        │  cond  │   │  to_g   (门控 gate)       │ │
     (B,dim_cond)      │        │   │  to_bias (pair→head)     │ │
                       │        │   └──────────┬───────────────┘ │
                       │        │              │ 加性偏置         │
                       │        │              │ ADDITIVE bias   │
                       │   pair track (B,N,N,pair_repr_dim)  ◀───┘ │
                       │        每 update_pair_repr_every_n 层更新  │
                       │        O(N²) ← 峰值显存的来源             │
                       │                                         │
                       │   × nlayers,  recycle_depth 次重跑       │
                       └────────────────┬────────────────────────┘
                                        ▼
                       velocity: {bb_ca (B,N,3), local_latents (B,N,latent)}
```

### 官方尺寸 / Official dimensions

| | transformer | autoencoder |
|---|---|---|
| 类名 / class | `RFD4ProteinaTransformer` | `RFD4ProteinaAutoencoder` |
| 参数 / params | 178,448,304 | 257,152,552 |
| `nlayers` | 14 | 12（编码器+解码器 / enc+dec） |
| `nheads` | 12 | 12 |
| `token_dim` | 768 | 768 |
| `pair_repr_dim` | **384** | **256** |
| `dim_cond` | **256** | **128** |
| `latent_dim` | 32 | 32 |
| `num_sequence_classes` | 147 | 147 |

> ⚠️ **两边的 `dim_cond` 和 `pair_repr_dim` 不一样。** 共用一份常量是 bug。
> ⚠️ The two differ. Sharing the constants is a bug.

微调时 **VAE 全程冻结**，只用来把结构编码成潜变量。
The VAE stays frozen during fine-tuning; it only encodes targets.

### 为什么不能用 FlashAttention / Why FlashAttention is ruled out

pair bias 以**加性 mask** 的形式进入 attention logits。FlashAttention 系的
后端不接受任意稠密加性 mask，所以上游只能用 dense-mask 后端：

The pair bias enters the attention logits as an additive mask, which the
FlashAttention family cannot take, so only dense-mask backends work:

```
native · _native_cudnn · _native_efficient · _native_math · flex
```

这意味着长序列少了一个常用的省显存手段 —— 所以 Diffusers 路径上
`--gradient_checkpointing` 在 16 GB 上几乎是必开的。

Long sequences therefore lose a standard memory lever, which is why gradient
checkpointing is effectively mandatory at 16 GB.

---

## 4. LoRA —— 以及上游最危险的一个坑

### LoRA, and upstream's most dangerous footgun

官方发布的 adapter 配方（Diffusers 路径）/ the released recipe:

```
r = 32,  lora_alpha = 64.0,  lora_dropout = 0.0,  bias = "none",
init_lora_weights = "gaussian"
target_modules = ["to_q", "to_k", "to_v", "to_out"]
只适配 transformer，VAE 完全不动 / transformer only; the VAE is untouched
→ 2,752,512 个可训练参数（全模型的 0.63%）
```

这个数字可以精确验证 / this number checks out exactly:

$$14 \times 4 \times 2 \times 768 \times 32 = 2{,}752{,}512$$

（14 层 × 4 个目标模块 × 2 个低秩因子 A/B × 768 × r=32）

### ☠️ 两套目标名字不能混用

```
原生路径 native  rfproteina      →  ["to_qkv", "to_out_node"]
Diffusers 路径   RFD4Proteina*   →  ["to_q", "to_k", "to_v", "to_out"]
```

Diffusers 转换时把融合的 `to_qkv` 拆开并重命名了。
**用错一套，PEFT 会匹配到 0 个模块，而且不报错** —— 训练照跑几小时，
产出一个什么都没学到的 adapter。

The Diffusers conversion split the fused `to_qkv`. **The wrong set matches zero
modules and PEFT does not raise** — training runs for hours and learns nothing.

本复现的 `inject_lora(..., strict=True)` 在零匹配时**直接抛错**。
这是故意偏离上游行为的：静默的无操作比崩溃危险得多。

This reproduction's `inject_lora(strict=True)` **raises** on a zero match — a
deliberate divergence, because a silent no-op is far more dangerous than a crash.

### 另一个硬性前提 / The other hard prerequisite

原生路径必须设 `nn.attention_type=torch`。`rfproteina/utils/lora.py` 里有显式检查：
融合的 cuequivariance attention 会**绕过 adapter 的 forward**，LoRA 根本不参与计算。
本复现用 `attention_backend_guard()` 复刻了这个检查。

The native path requires `nn.attention_type=torch`; the fused cuequivariance
kernel bypasses the adapter forward entirely. Reproduced as
`attention_backend_guard()`.

---

## 5. 本复现的训练分布 / This reproduction's training distribution

本复现**从零训练**，不加载官方权重，所以需要一个训练分布。
`rfd4lab.model.synthetic` 生成**合成的理想几何主链**：

This reproduction trains from scratch, so it needs data.
`rfd4lab.model.synthetic` generates synthetic ideal-geometry backbones:

- 理想螺旋与折叠片段（CA–CA 0.38 nm，螺旋每残基约 100°，上升 0.15 nm）
- 短环连接，跨接处强制 0.38 nm 间距
- 整条链压成紧致球状，$R_g$ 对齐 $0.22 \cdot N^{0.38}$ nm
- 有冲突就重采

> 这是**声明过的训练分布**，不是「没有 GPU 时的合成回退」。
> 模型确实在学它 —— 学到的是真实蛋白主链的局部几何与紧致堆积先验。
> 它**不是**从 PDB 学来的真实结构分布，所以设计结果应当被看作
> 「几何上像蛋白」，而不是「可折叠的真实蛋白」。
>
> This is a **declared** training distribution, not a no-GPU fallback. The model
> genuinely learns it: real local backbone geometry and a compact-packing prior.
> It is **not** the PDB distribution, so the designs should be read as
> "geometrically protein-like", never as "foldable real proteins".

---

## 6. 16 GB 的旋钮 / The 16 GB knobs

见 [`laptop_16gb.md`](laptop_16gb.md)。两条最反直觉的：

See [`laptop_16gb.md`](laptop_16gb.md). The two counter-intuitive ones:

1. **要调的是 `collate_fn.fixed_dimensions.I`，不是 `crop_size`。**
   `configs/datasets/train/pipeline_defaults.yaml` 里写着
   ```yaml
   crop_size: ${oc.select:dataloaders.train.dataloader_params.collate_fn.fixed_dimensions.I, 256}
   ```
   `crop_size` 是**从 `I` 派生出来的**。只改 `crop_size`，collate 仍会把每个
   batch 补齐回 `I=256`，显存一点都省不下来。
   `crop_size` DERIVES from `I`; lowering it alone gets padded straight back up.

2. **`nn.attention_type=torch` 不是省显存选项，是 LoRA 的硬性前提。** 见 §4。

---

## 参考 / References

- 仓库 / repo: <https://github.com/RosettaCommons/RFD4-Proteina>
- 权重 / weights: <https://huggingface.co/nvidia/RFD4-Proteina>
- Diffusers 移植 / port: <https://huggingface.co/nvidia/RFD4-Proteina-Diffusers>
- 文档 / docs: <https://rfd4-proteina.org/>
- 预印本 / preprint: Corley et al., *Biomolecular design through latent reasoning
  with RFD4-Proteina*, 2026.
- 公告 / announcement: <https://rosettacommons.org/2026/10/23/rfd4-proteina-improves-computational-protein-design-through-open-science-and-collaboration/>
