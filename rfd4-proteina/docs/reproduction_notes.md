# 复现核对表 / Reproduction notes

这一页只回答一个问题：**这个仓库到底复现了什么，没复现什么。**
This page answers exactly one question: what is actually reproduced, and what is not.

复现工作最常见的失败模式不是做得少，是**把做到的程度说过头**。所以下面逐条分级，
每一条都给出可验证的依据或明确的"做不到"。

The usual failure mode of a reproduction is not doing too little — it is claiming
too much. Every row below is graded, with either a checkable basis or an explicit
"not done".

---

## 1. ✅ 精确复现 / Exact

数字完全相等，有测试断言。
Numerically equal, asserted in the test suite.

| 项 / item | 依据 / basis | 测试 / test |
|---|---|---|
| 总参数 `178,448,304 + 257,152,552 = 435,600,856` | **Diffusers 移植版**的 safetensors 头部 / config | `test_constants.py` |
| 原生 checkpoint `178,448,304 + 257,174,161 = 435,622,465` | 由 `scripts/weigh_official.py` 读官方 `model.safetensors` 头部量出（普查入库在 `outputs/official_435m/weights_census.json`），与 build.nvidia.com 规格页相同 | `test_constants.py` · `test_weigh_official.py` |
| 两份产物的 denoiser 参数量**完全相同**，差值 `21,609` 整个落在 autoencoder | 同一次普查按张量名前缀（`nn.*` / `autoencoder.*`）拆开相减，不是推断 | `test_weigh_official.py` |
| 两者之差 `21,609`，整个落在 autoencoder | 两份不同的权重产物；两边 denoiser 的**参数量**都是 178,448,304（比的是数，不是权重比特） | `test_constants.py` |
| 官方 LoRA 可训练参数 `14 × 4 × 2 × 768 × 32 = 2,752,512`（全模型 0.63%） | 官方发布的 adapter 配方 | `test_constants.py` · `test_lora.py` |
| LoRA 目标模块命中数 = `4 × nlayers` | 模块路径与上游逐字一致 | `test_lora.py` |
| 错误的目标名集合命中 **0** 个模块 | 两条路径的命名差异 | `test_lora.py` |

第二条值得单独说一句：它不是巧合，而是把「14 层 × 4 个目标模块 × 2 个低秩因子
× token_dim 768 × r=32」一路乘出来正好等于官方公布的数字。如果我们对层数、
目标模块集合、token_dim 或 r 的理解有任何一处错，这个乘积就对不上。
**所以它是一个真正的架构一致性检验，而不是抄一个常数。**

The second row is not a coincidence: the product of nlayers, the target-module
set, the two low-rank factors, token_dim and r lands exactly on the published
figure. Any misunderstanding of any factor would break it — so it is a genuine
consistency check on the architecture, not a copied constant.

---

## 2. ✅ 推导复现 / Derived

不是读来的，是从官方公开的代码片段**推出来**的，并写成了可执行断言。
Not read off a page — derived from a published snippet and turned into an
executable assertion.

| 项 | 推导 | 测试 |
|---|---|---|
| 时间约定：`t=0` 纯噪声、`t=1` 干净数据 | 由官方损失 `x̂ = x_t + (1-t)·v` 推出（见 [`method.md §1`](method.md)） | `test_losses.py` |
| 目标速度 `v* = x_1 - x_0` 为常量 | 同上 | `test_losses.py` |
| 喂入真速度时损失恒为 0 | 同上 | `test_losses.py` |

---

## 3. ✅ 结构复现 / Structural

形状、模块命名、数据流与上游同构；**参数量不逐位一致，也没有声称一致**。
Isomorphic in shape, naming and dataflow. The parameter count is **not**
bit-identical to upstream, and is not claimed to be.

| 项 | 说明 |
|---|---|
| 双模态（`bb_ca` + `local_latents`） | 各带自己的调度器与自己的 `t` |
| pair-bias attention | `to_q/to_k/to_v/to_out/to_g/to_bias`；pair bias 以**加性**项进入 logits |
| 模块路径 `transformer_layers.{N}.mhba.mha.to_q` | 与上游逐字一致，LoRA 测试依赖它 |
| pair 轨道每 `update_pair_repr_every_n=2` 层更新 | O(N²)，长度决定峰值显存 |
| AdaLN 条件化 | 从 `dim_cond` 的时间/条件嵌入调制 |
| 冻结 VAE | `freeze()` 后可训练参数为 0，即上游的微调契约 |
| recycle | `recycle_depth` 重跑 trunk；60 步求和 = 上游的 `recycle_strategy` 档位 |
| LoRA 的两套目标名 | 复刻差异，并把静默无操作改成**抛错** |
| `attention_type` 门禁 | 复刻 `rfproteina/utils/lora.py` 的显式检查 |

### 为什么参数量不可能逐位一致

官方 transformer 是 178,448,304 个参数。要复出这个精确数字，需要知道
FFN 的确切形式（SwiGLU? 比例?）、偏置的有无、pair 轨道的确切结构、
嵌入层的确切构成 —— 这些上游没有逐一公布。

本复现按公开的 `nlayers / nheads / token_dim / pair_repr_dim / dim_cond /
latent_dim / update_pair_repr_every_n` 重建，得到的是一个**同构但不同参数量**的网络。
声称"参数量也对上了"需要逐位比对权重，而我们没有加载权重。

Matching 178,448,304 exactly would require the FFN's exact form, the bias policy,
the pair track's exact composition and the embedding layout — none of which is
published per-tensor. This reproduction is isomorphic, not parameter-identical.

> 唯一能精确对上的是 LoRA 的 2,752,512 —— 因为它**只**取决于
> 层数、目标模块集合、token_dim 和 r，这四项全部是公开的。
>
> The one exact match is the LoRA count, because it depends only on quantities
> that are published.

---

## 4. ⚠️ 重构 / Reconstruction

**旋钮名字和官方取值是事实；公式是我们补的。** 源码里每一处都标了
`# WARNING 重构 / RECONSTRUCTION:`。

The knob names and their official values are facts; the formulas are ours, and
every one is marked in the source.

| 项 | 事实部分 | 重构部分 |
|---|---|---|
| `noise_mode` `1/t` / `tan` | 名字与取值 | $g(t)$ 的具体形式 |
| `schedule_mode` `log` / `power` | 名字与取值 | 基础时间网格的疏密函数 |
| `tsr_k` = 16.0 / 4.0 | 取值 | 采用标准流匹配时间平移 $t=\frac{ku}{1+(k-1)u}$ |
| `tsr_sigma` = 3.0 / 12.0 | 取值 | 作为随机步噪声幅度的标度 |
| `t_lim_ode` 0.95 / `t_lim_ode_below` 0.02 | 取值 | 解释为"此区间走确定性 ODE 步" |
| `tail_steps` 10 / `tail_step_multiplier` 2 | 取值 | 解释为"末尾 10 个区间各细分 2 份" |
| FFN / pair 轨道的内部结构 | — | 按常见做法重建 |
| 合成训练分布 | — | **完全是本仓库的设计**，不是上游的数据管线 |

---

## 5. ❌ 没有复现 / Not reproduced

明确不做，也不假装。
Explicitly not done, and not pretended.

| 项 | 为什么 |
|---|---|
| 官方 435M 权重 | 需要 Linux + 官方环境 + 1.7 GB 下载；本仓库是**从零训练**的参考实现 |
| 真实 PDB 训练分布 | 训练数据是**声明过的合成理想几何主链**，不是 PDB |
| 序列设计 | 模型是 CA-only；输出主链坐标，不输出序列。写 PDB 时用 poly-GLY 占位 |
| 原生 `rfproteina` 的序列损失与插入损失 | 官方 Diffusers README 明确说明其目标函数不含它们 |
| 官方训练显存数字 | **官方从未公布**。任何声称知道的说法都应被怀疑，包括本仓库 |
| 与官方模型的设计质量对比 | 没有共同基线就没有可比性；不做无依据的对比 |
| AlphaFold2 / OpenFold3 refolding 打分 | 需要容器；本仓库只做几何打分 |

---

## 6. 设计结果该怎么读 / How to read the designs

本仓库跑出来的主链应当读作：

> **几何上像蛋白** —— 局部键长接近理想值、有真实的二级结构片段、堆积紧致。

而**不是**：

> ~~可折叠的真实蛋白~~ / ~~有功能的设计~~ / ~~与 RFdiffusion 输出可比~~ /
> ~~无立体冲突~~

> ⚠️ **最后一条必须单独说清楚。** 本文件早先把"无立体冲突"写进了正面描述，
> 那是**假的**：最近一次运行的 6 个设计每条有 11–46 处冲突（均值 20.5），
> 更早的版本是 18–48（均值 27.3）和 45–108（均值 71.7）。冲突数是本复现**尚未解决**
> 的短板，不是已经达成的指标。完整数字见 [`results.md`](results.md) §3。
> ⚠️ An earlier version of this file listed "no steric clashes" among the things these
> designs ARE. That was false: the latest run carries 11–46 clashes per design
> (mean 20.5). Clash count is this reproduction's outstanding weakness, not an
> achievement. See [`results.md`](results.md) §3 for the measured table.

因为模型是在合成分布上从零训练的，它学到的是**几何先验**，不是进化/物理约束下的
真实蛋白结构分布。要得到后者，需要官方权重，走 [`laptop_16gb.md`](laptop_16gb.md)
描述的官方路径。

The model learns a geometric prior, not the evolutionary/physical distribution of
real proteins. For that you need the official weights and the official path.

### 几何打分的口径 / What the scorecard measures

| 指标 | 口径 | 合格区间 | 最近一次运行 |
|---|---|---|---|
| `mean_ca_ca_nm` | 相邻 CA 距离均值 | 0.38 nm ± 2% → [0.3724, 0.3876] | **0.372**（6 个里 3 个在带内） |
| `rg_nm` / `rg_expected_nm` | 回旋半径 ÷ $0.22 N^{0.38}$ nm（紧致球状预期） | 0.75 – 1.35 | **1.04** ✓ |
| `clashes` | $\lvert i-j\rvert \ge 2$ 且距离 < 0.32 nm 的 CA 对数 | 越少越好，0 最佳 | **20.5/条** ✗ |
| `helix_pct` / `sheet_pct` | 由 CA 几何判定（i→i+3 距离 + 虚拟键角） | — | H 8% · E 17% |

> 合格区间是本仓库**自己定的**，列在这里是为了让"达标 / 没达标"这句话有依据。
> 最后一列是真实测量值，没达标的就标 ✗ —— 定了带又不照着说，比不定带更糟。
> The bands are this repository's own. The last column is what was actually measured,
> marked ✗ where it misses: defining a band and then not holding yourself to it is worse
> than not defining one.
>
> ⚠️ 训练时的立体惩罚阈值是 **0.38 nm**，比这里的评测阈值 0.32 nm **更严**，
> 是有意留的余量（见 `losses.steric_violation_loss`）。两者不是同一个数，
> 早先源码注释里声称它们"是同一个量"，已更正。
> ⚠️ Training penalises below 0.38 nm, deliberately stricter than this 0.32 nm metric.
> They are not the same number; a source comment that claimed they were has been fixed.

> 二级结构判定**不是 DSSP**。DSSP 需要主链 N/O 来算氢键，而 CA-only 模型
> 永远不会产出它们。这里用的是纯 CA 几何判据，源码里写明了。
>
> Not DSSP: DSSP needs backbone N/O for hydrogen bonds, which a CA-only model
> never produces.

---

## 7. 怎么自己验证 / How to check all of this yourself

```powershell
# ★ 先装测试依赖 ★ `pip install -e .` 的依赖是空的，pytest 不会被带进来
pip install -e ".[dev]"

# Windows：跳过 test_selfcheck.py（它带 slow 标记：要真训练一次再采样）
python -m pytest tests -m "not slow"

# WSL：同一套用例全跑，换成 Python 3.11 + CUDA 构建的 torch
wsl.exe -- bash scripts/wsl_gpu.sh -m pytest tests

# 上游事实的离线剖析
python -m rfd4lab inspect
```
