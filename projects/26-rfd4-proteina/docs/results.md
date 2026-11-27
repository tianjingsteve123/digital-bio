# 实测结果 / Measured results

一次**真实 GPU 运行**的全部数字，以及拿到它们之前修掉的四个 bug。
Everything from one real GPU run — and the four bugs fixed to get there.

> **硬件 / hardware** NVIDIA **RTX 5000 Ada Generation Laptop GPU** · sm_89 · 16 GB
> · driver **621.40** · WSL2 Ubuntu · torch **2.10.0+cu126** (CUDA 12.6)
>
> 驱动号取自**运行发生的那一侧**（WSL）。Windows 侧的 `nvidia-smi` 报 581.95，
> 是另一个数；早先本文件引的就是那个错的号。
> The driver is read on the side where the run happened. Windows-side `nvidia-smi`
> reports a different number, which an earlier version of this file quoted by mistake.

**一行复现 / one-line reproducer** —— 这条命令就是产生下面所有数字的那一条，
参数一个不少（省掉任何一个都会得到不同的 run）：

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py --preset laptop --designs 6 --length 96 `
  --steps 60 --record-every 2 --train-steps 1500 --batch-size 16 --samples 2048 --seed 42
```

产物 / artifacts: `outputs/checkpoint/history.json` · `outputs/designs/*.{pdb,cif}` ·
`outputs/step_sweep.json` · `benchmarks/reports/*.json` —— 以上全部入库，克隆下来即可核对。

> **`outputs/run.json` 不入库**（1.38 MB，每跑一次整份重写）。下表凡标 `#rfd4-data`
> 的字段，都原样嵌在已入库的
> [`viz/denovo_design/index.html`](../viz/denovo_design/index.html) 的
> `<script type="application/json" id="rfd4-data">` 里，**JSON 指针与 `run.json` 相同**
> —— 在浏览器里打开那一页按 F12，或直接用文本编辑器搜 `rfd4-data`，就能读到同一个数。
> 不入库的代价只有一条：拿不到全精度逐帧轨迹（页面里的是按字段降精度后的版本）。
>
> `run.json` is not tracked. Every field cited below as `#rfd4-data` is embedded verbatim
> in the tracked page at the same JSON pointer; only the full-precision trajectory is lost.

---

## 1. 模型 / The model

| | 本复现 `laptop()` | 上游 official |
|---|---|---|
| transformer | **25,169,491** | 178,448,304 |
| autoencoder | **16,438,227** | 257,152,552 |
| layers / heads / token_dim | 8 / 8 / 384 | 14 / 12 / 768 |
| pair_repr_dim · dim_cond | 192 · 192 | 384 · 256 |

结构同构，宽度缩小。**不加载官方权重**，从零训练。
Structurally isomorphic, narrower, trained from scratch.

## 2. 训练 / Training

| 项 | 值 | 来源 |
|---|---|---|
| 数据 | 2048 条合成理想几何主链，**定长 96 残基** | `synthetic.py` |
| 阶段 1 | autoencoder 重建 **375** 步（`ae_steps = steps // 4`）→ 冻结 | `train.py:460` |
| 阶段 2 | flow matching **1500** 步 | `#rfd4-data` `/run/args/train_steps` |
| 批大小 · crop | 16 · 96 | `#rfd4-data` `/run/args` |
| 墙钟 / wall clock | **285.7 s** | `history.json` `seconds` |
| 损失 | **13.451 → 0.554** | `history.json` `loss` |
| 损失分解 | bb_ca **0.1798** + latents **0.3568** + 200 × steric 8.56e-05 (**0.0171**) = **0.5537** ✓ | `history.json` 末步 |
| 训练峰值显存 | **5.25 GB** / 16 GB | `#rfd4-data` `/run/vram_gb/train_peak` |
| 训练精度 | **fp32**（本复现没有用 autocast / AMP） | `train.py` |

> ⚠️ 这是**本复现 `laptop()` 规模**的数字。上游**从未公布**训练显存，本仓库不拿这组
> 数字去推断它。另外 `config.py` 里提到 bf16 是在说**上游推理**的精度，不是本复现的
> 训练精度 —— 本复现训练跑的是纯 fp32。
> These are this reproduction's figures. Upstream publishes no training-VRAM numbers, and
> the bf16 mention in `config.py` refers to UPSTREAM INFERENCE, not this training run,
> which is pure fp32.

> **2026-11-26 更正。** 上表此前写的是 3000 步 / 492.3 s / 13.914 → 0.501，并把来源标成
> `history.json`。提交进仓库的 `history.json` 里没有这组数：它有 **76 个记录点、步长 20、
> 止于 1500**（3000 步按步长 20 应是 151 点），`seconds = 285.674`，末 loss `0.5537`。
> 页面内嵌的 `#rfd4-data` 一致：`/run/args/train_steps = 1500`，
> `/meta/train/logged_points = 76`，而 `/run/command` 记下的原始命令就带着
> `--train-steps 1500`。那个 `0.501` 实际住在
> `step_sweep.json` 的 `checkpoint_loss_last`，不是 `history.json`。阶段 1 的 750 步同理
> ——`ae_steps = steps // 4`（`train.py:460`），750 对应的是 3000 步的运行，1500 步对应 375。
> 结论：旧数字描述的是一次更早的 3000 步运行，其产物已被当前这次 1500 步的运行覆盖。
> 「最终 recon 2.19e-05」一并删除：`history.json` 没有任何阶段 1 的字段，没有任何已提交的
> 产物记录过它。页面 `viz/denovo_design/index.html` 自始至终渲染的就是这次运行的数据，
> 所以它一直是对的 —— 错的是这份文档。
>
> **Correction, 2026-11-26.** The table above read 3000 steps / 492.3 s / 13.914 -> 0.501,
> sourced to `history.json`. The committed `history.json` holds none of that: 76 logged
> points at stride 20 ending at 1500 (3000 steps would be 151 points), `seconds = 285.674`,
> final loss `0.5537`. `run.json` agrees, and its recorded `/run/command` carries
> `--train-steps 1500`. The `0.501` actually lives in `step_sweep.json` as
> `checkpoint_loss_last`. Stage 1 follows from `ae_steps = steps // 4` (`train.py:460`), so
> 750 belongs to a 3000-step run and 375 to this one. The old figures describe an earlier
> 3000-step run whose artifacts this run overwrote. "final recon 2.19e-05" is dropped
> because no committed artifact records a stage-1 loss at all. The page renders `run.json`
> directly, so it was never wrong -- this document was.

## 3. 从头设计 / De novo designs

6 个设计 · 96 残基 · 请求 60 步 → 70 个积分区间 · 每个 2.4–2.5 s。源数据：`outputs/run.json`。

| design | R<sub>g</sub> (nm) | R<sub>g</sub> 比值 | CA–CA (nm) | 冲突 | H% | E% |
|---|---|---|---|---|---|---|
| 01 | 1.41 | 1.13 | 0.360 | 16 | 8 | **22** |
| 02 | 1.28 | 1.03 | 0.348 | **11** | 8 | 8 |
| 03 | 1.21 | **0.97** | 0.391 | 18 | **19** | 15 |
| 04 | 1.24 | **0.99** | 0.381 ✓ | 14 | 9 | **22** |
| 05 | 1.24 | **0.99** | 0.373 ✓ | 46 | 5 | 21 |
| 06 | 1.37 | 1.10 | 0.380 ✓ | 18 | 0 | 12 |
| **均值** | 1.29 | **1.04** | **0.372** | **20.5** | 8 | 17 |
| *理想* | *1.25* | *1.00* | *0.380* | *0* | — | — |

✓ = 该设计的 CA–CA **均值**落在 0.380 ± 2% 带内（[0.3724, 0.3876]）。

### 验证判据 / validation criteria

上表是**描述性**的；下表是**判决性**的 —— 每条判据都对照**模型自己的训练分布**
（`synthetic.sample_backbone`，64 个样本，96 残基）。这是页面验证面板显示的同一组数字。
The table above describes; this one adjudicates, against the model's own training
distribution — the same numbers the page's validation panel shows.

| design | 键长合格率 | 断链 | 冲突/1000 CA | 最近非键 (nm) | 右手比例 | R<sub>g</sub> 比值 |
|---|---|---|---|---|---|---|
| 01 | 12.6% | 1 | 166.7 | 0.099 | 0.45 | 1.13 ✓ |
| 02 | 10.5% | 2 | 114.6 | 0.059 | **0.67** | 1.03 ✓ |
| 03 | 12.6% | 12 | 187.5 | 0.100 | 0.41 | 0.97 ✓ |
| 04 | **17.9%** | 7 | 145.8 | 0.097 | 0.47 | 0.99 ✓ |
| 05 | 10.5% | 9 | **479.2** | **0.040** | 0.48 | 0.99 ✓ |
| 06 | 4.2% | 10 | 187.5 | **0.168** | 0.52 | 1.10 ✓ |
| **均值** | **11.4%** | **6.8** | **213.5** | **0.094** | **0.50** | **1.04** |
| *判据* | *≥ 95%* | *= 0* | *≤ 10* | *≥ 0.320* | *≥ 0.80* | *0.85–1.15* |
| *训练分布中位数* | *100%* | *0* | *0.0* | *0.397* | *0.89* | *0.97* |
| **通过 / pass** | **0/6** | **0/6** | **0/6** | **0/6** | **0/6** | **6/6** |

**总计 6/36 通过，全部来自紧致度一条。** Six of thirty-six, all from compactness.

**怎么读这张表 —— 包括它不好看的地方 / how to read it, warts included**

- **CA–CA 键长均值 0.372 nm。** 本仓库自己定义的合格带是 0.380 ± 2%，即
  **[0.3724, 0.3876]**。均值 0.372 **刚好落在带外**（差 0.0002 nm，这一次是偏**短**），
  6 个设计里 **3 个在带内**（04/05/06，上表打 ✓），其余 3 个在带外。
  说"局部几何学对了"是过头的；准确的说法是**接近但未全部达标**。
  The repo's own band is ±2%. The mean sits 0.0002 nm BELOW it — short this time, where an
  earlier run sat just above — with 3 of 6 design means inside. That is what the table says.
- ⚠️ **而"均值在带内"和"键在带内"是两件事。** 上一条说的是每个设计的**均值**；
  验证表里的键长合格率说的是**单根键**，只有 **11.4%** 落在同一条带内，标准差
  **0.134 nm**。再加上每条链 **1–12 根**键超过 1.5×0.38 nm（断链），
  "接近但未全部达标"仍然偏乐观：分布是散的，不是整体偏移。
  The row above is about each design's MEAN; the validation table's bond rate is about
  INDIVIDUAL bonds — only 11.4% land in the same band, sd 0.134 nm, with 1–12 bonds per
  chain long enough to count as breaks. The mean hides the spread, not a shift.
- **R<sub>g</sub> 比值均值 1.04**（范围 0.97–1.13），最接近理想的是 design_04 / design_05
  的 **0.99**。链整体偏**松**约 4%，不是偏密 —— 仍是唯一 **6/6 全过**的判据。
- **冲突 20.5/条**，归一化后 **213.5/1000 CA**，训练分布是 **0**。
  最近非键接触均值 **0.094 nm**（最差是 design_05 的 **0.040 nm**）—— 对照训练分布的
  0.397 nm，这是**原子级重叠**，不是"稍微挤了一点"。**这仍是最大的短板**。
- ☠️ **模型是外消旋的 / the model is racemic。** 右手比例均值 **0.50**（范围 0.41–0.67），
  训练分布 **0.89**。损失函数里没有任何手性项，模型就没学到手性。
  **这一条此前测不出来**：键长、R<sub>g</sub>、冲突数在镜像变换下全部不变，
  一条完全左手的链能在上面每一项上拿满分。加入虚拟二面角符号判据之后才暴露。
  Bond length, R<sub>g</sub> and clash count are all mirror-invariant, so a fully
  left-handed chain scored perfectly on every pre-existing metric. Only the signed
  virtual-dihedral criterion surfaced it.
- **二级结构**真的出来了：最高折叠片 **22%**（design_01 与 design_04），
  最高螺旋 **19%**（design_03）—— 和上面 §3 的表、以及入库那一页的 payload 同源。
  训练分布本身是 **74.1%** H+E（实测，`synthetic.py`，固定 96 残基、48 个样本）——
  早先本文件写的 86% 是**没有出处的**，已更正。

> 这些设计应当读作「**几何上像蛋白**」，不是「可折叠的真实蛋白」。
> 模型在**声明过的合成分布**上从零训了不到 5 分钟（285.7 s），学到的是几何先验。
> Read these as *geometrically protein-like*, never as foldable proteins.

## 4. 采样步数的影响 / The effect of step count

源数据：`outputs/step_sweep.json`（同一 checkpoint，**6 个种子**，96 残基）。

| 步数 | CA–CA (nm) | R<sub>g</sub> 比值 | 冲突 |
|---|---|---|---|
| **60**（上游协议） | 0.363 | 0.96 | 21.8 |
| 120 | 0.378 | 0.97 | 23.8 |
| 240 | 0.383 | 0.96 | 23.0 |
| 400 | 0.385 | 0.96 | 22.2 |

**结论变了，而且这件事值得写下来。** 上一版本的模型（无立体项、变长训练）在 60 步时
明显没收敛，于是本文件曾建议把步数加到 240。加上立体项并改成定长训练之后，
**60 步基本就够了** —— R<sub>g</sub> 与冲突数在 60→400 之间几乎不动，只有键长还
从 0.363 慢慢爬到 0.385。也就是说：当初那条"多跑步数有用"的结论，是在给一个
**欠拟合的模型**打补丁，而不是采样器本身需要更多步。上游的 60 步协议站得住。

The conclusion changed and that is worth recording: "more steps help" was compensating
for an under-trained model, not a property of the sampler. With the steric term and
fixed-length training, upstream's 60-step protocol essentially suffices.

> ⚠️ **这张表和 §3 不是同一个 checkpoint 上跑的。** `step_sweep.json` 自己记着
> `checkpoint_loss_last = 0.5010`，而当前 checkpoint 的末 loss 是 **0.5537**（§1）——
> 这次扫描跑在**更早那次 3000 步**训练的权重上，那份权重随后被 1500 步的那次覆盖了。
> 所以本表与 §3 的数值**不可逐格对照**（§3 请求的同样是 60 步）；能对照的是结论
> 本身："60 步基本够用"。
>
> ⚠️ **而且你重跑不了：产生这个文件的扫描脚本不在仓库里。** `git grep step_sweep`
> 只命中文档、`.gitignore` 和那份数据自己 —— **没有任何代码写它**，只有数据，没有生成器。所以这张表
> 是**可核对但不可复现**的：它自己记的 `checkpoint_loss_last` 你能验（和
> `outputs/checkpoint/history.json` 的末 loss 一比就知道不同源），但没法拿当前
> checkpoint 再跑一遍。要补齐，得先把那个扫描脚本写出来并提交 —— 在那之前，
> 本节应当读作**一次历史测量的记录**，不是一条随时可以重做的实验。
>
> ⚠️ This sweep ran on a DIFFERENT checkpoint: `step_sweep.json` records
> `checkpoint_loss_last = 0.5010` while the current checkpoint ends at 0.5537. It predates
> the 1500-step run that overwrote it. Compare the conclusion, not the cells. And note the
> table is checkable but NOT reproducible: no code in this repo produces
> `step_sweep.json` (`git grep step_sweep` matches only the docs, `.gitignore` and the data
file itself — no code writes it), so re-running it against the current
> checkpoint means writing that script first. Until then, read this section as the record of
> one historical measurement, not as an experiment you can repeat.

---

## 5. 路上修掉的四个 bug / Four bugs found on the way

这一节比上面的表更有用：它是这次复现真正的内容。
This section is the actual content of the reproduction.

### Bug 1 — `tsr_sigma` 被当成了绝对噪声幅度

**症状**：训练损失收敛到 0.59，采样出来的 CA–CA 键长却是 **4.99 nm**（理想 0.38）。

**定位**：不猜，做对照 —— 关掉注噪跑纯 ODE，**同一份权重**立刻给出 0.350 nm。

```
A 默认（带 SDE 注噪）   CA-CA 4.985 nm   Rg 3.96/1.25
B 纯 ODE（关掉注噪）    CA-CA 0.350 nm   Rg 1.00/1.25   ← 模型是对的
```

**根因**：上游公布了 `tsr_sigma` 的**取值**（3.0 / 12.0）却没公布它的**量纲**。
按绝对幅度读，在 t=0.317 处每步注入 2.65 nm 噪声，而整条链的 R<sub>g</sub> 只有 1.25 nm。

**修法**：`tsr_sigma` 降级为**形状参数**，幅度交给新增的 `churn`：
`std = churn · clamp(noise_scale(t)/tsr_sigma, 0, 1) · sqrt(dt)`，`churn=0` 即纯 ODE。

### Bug 2 — 均匀采样 t 把一半训练预算花在不可学的区间

**症状**：损失第 ~480 步就压平；设计"键长对、全局塌掉"（R<sub>g</sub> 0.70，冲突 125/条）。

**根因**：t→0 时 x_t 几乎是纯噪声，MSE 的最优解就是**所有合法折叠的平均** —— 一个球。

**修法**：**logit-normal** 时间 warp，把密度压向结构真正成形的中段 t。R<sub>g</sub> 0.70 → 0.78。

### Bug 3 — 训练长度区间让模型在长度上做平均

**症状**：R<sub>g</sub> 比值随长度单调恶化 —— n=48 时 0.90，n=96 时 0.70。

**根因**：`expected_rg(64)/expected_rg(96) ≈ 0.82`，与观测偏小量几乎一致。

**修法**：定长训练（`n_min = n_max = crop`）。R<sub>g</sub> 0.78 → 0.83。

### Bug 4 — 目标函数里根本没有"排斥体积"这回事

**症状**：键长已经很准，但每条设计仍有约 72 处立体冲突，而训练集是**零冲突**的。

**根因**：纯 MSE 目标只把 x̂ 拉向目标结构，拟合误差就直接表现为残基互相穿插。
缺的不是数据，是一个**显式**的几何约束。

**修法**：加一项软排斥 `steric_violation_loss`（打分对象是干净估计 x̂，不是带噪状态）。
⚠️ **这一项不在官方目标函数里，是本复现自己加的**，`steric_weight=0` 即完全退回官方。
权重由实测扫描选出（laptop 预设，1500 步，96 残基，4 个种子）：

| 权重 | 键长 nm | R<sub>g</sub> 比值 | 冲突 |
|---|---|---|---|
| 0 | 0.374 | 0.91 | 66.5 |
| 0.5 | 0.374 | 0.91 | 66.5 ← 本项量级 ~1e-4，淹没在 0.17 的 bb_ca 损失里 |
| **200** | **0.395** | **1.02** | **24.2** ← 采用 |
| 1000 | 0.402 | 1.10 | 10.8 ← 冲突更少，但链被推散了 |

选 200：它把 R<sub>g</sub> 推到 1.02 同时砍掉 64% 冲突；1000 用两个更硬的物理指标
（R<sub>g</sub>、键长）去换一个软指标，不划算。

### 还有几个是测试和审计抓住的 / and several the tests and the audit caught

- `dataset.render_configs` 把路径裸写成 YAML plain scalar：含 `' #'` 的路径被当注释**静默截断**。
- `Path().as_posix()` 在 Linux 上不转 Windows 路径 —— 同一份代码两个平台结果不同。
- `build_viz` 的占位符在模板里出现**两次**，整份数据被注入两遍（页面体积翻倍，
  JSON 落进 HTML 注释上下文）。
- `build_viz._round` 不递归 dict，三处四舍五入是**静默空操作**。
- 只转义 `"</"` 不足以逃出 HTML 脚本数据语法；改为把每个 `<` 写成 `<`。
- `.vscode/settings.json` 里的单反斜杠是**非法 JSON 转义**，整个文件被 Cursor 静默忽略。
- `cli.py` 的 `spec -o` 少了 `type=Path`，README quickstart 第一条命令直接崩。
- `inspect --load` 被接受然后**静默丢弃**。
- `run_demo` 把"日志点数"当成"训练步数"上报（3000 步报成 151）。

---

## 6. GPU 基准 / GPU benchmark

严格协议：预热 50 · 计时 200 · 每次测量窗口外 `torch.cuda.synchronize()` ·
报告 p50 **和** p95 · 两种 dtype 同 shape/layout。源数据：`benchmarks/reports/*.json`。

### trunk 前向 / trunk forward (batch 1)

| N | bf16 p50 | bf16 p95 | bf16 峰值 | fp32 p50 | fp32 p95 | fp32 峰值 |
|---|---|---|---|---|---|---|
| 64 | 10.88 ms | 13.43 ms | 0.19 GB | 11.95 ms | 19.97 ms | 0.22 GB |
| 96 | 11.63 ms | 13.62 ms | 0.19 GB | 13.23 ms | 33.89 ms | 0.27 GB |
| 128 | 11.37 ms | 14.28 ms | 0.20 GB | 21.71 ms | 38.52 ms | 0.31 GB |
| 192 | 14.15 ms | 17.58 ms | 0.26 GB | 31.80 ms | 49.44 ms | 0.46 GB |
| 256 | 17.62 ms | 20.70 ms | 0.36 GB | 39.52 ms | 76.73 ms | 0.55 GB |
| 384 | 33.14 ms | 38.22 ms | 0.59 GB | 67.32 ms | 75.10 ms | 1.02 GB |
| 512 | **50.94 ms** | 89.60 ms | **0.89 GB** | **118.57 ms** | 159.22 ms | **1.66 GB** |

端到端一个设计（96 残基 · 60 步 · **fp32**）：p50 **6.60 s** · p95 8.34 s · 峰值 0.27 GB。

> ⚠️ 两条必须说清楚的 / two caveats that matter
> 1. 端到端只重复 20 次，**不满足** ≥200 的严格计数，报告里标的是
>    `strict_protocol: false`，这里也一样 —— 它是墙钟，不是基准。
> 2. 它跑的是 **fp32**，与 `--dtypes` 选什么无关：`bench_trunk` 原地改模型 dtype
>    再还原成 float32。报告里现在显式记了 `dtype` 字段，免得被误读成上表的 bf16 列。

### 缩放分析 / scaling analysis

| dtype | 时间（全程） | 时间（尾部 256→512） | 显存（全程） | 显存（尾部） |
|---|---|---|---|---|
| bf16 | N<sup>0.74</sup> | **N<sup>1.53</sup>** | N<sup>0.77</sup> | N<sup>1.28</sup> |
| fp32 | N<sup>1.10</sup> | **N<sup>1.57</sup>** | N<sup>0.95</sup> | N<sup>1.58</sup> |

短序列端是平的：`laptop()` 只有 25M 参数，N≤128 时 kernel 太小，墙钟被 kernel launch
开销支配，**只报"全程"指数会严重低估**，看起来像在反驳 O(N²)。把最后三个长度单独
拟合，指数升到 **1.5–1.6**，pair track 开始接管。

> ⚠️ **尾部指数在不同运行之间会变。** 本机实测跨运行见过 **1.53 到 1.84**。
> 三个点的拟合对热节流、后台负载都很敏感，所以正确的说法是
> 「**明显超线性，但短于 N²**」，而**不是**引用某一次最好看的 1.84。
> 早先本文件就引了 1.84 并称其"确认了 O(N²)" —— 那是在用噪声讲故事。
> ⚠️ The tail exponent VARIES between runs (1.53–1.84 measured on this machine). A
> three-point fit is sensitive to thermal state and background load, so the honest claim
> is "clearly superlinear, short of N²" — not the best-looking single number, which an
> earlier version of this file quoted as confirmation.
>
> 同样的道理，端到端墙钟在本机跨运行见过 **1.6 s 到 6.6 s**（同样的参数、同一台机器，
> 差别在热状态与前序负载）。这正是它被标成非严格基准的原因。

> ⚠️ 这些数字是**本复现 `laptop()` 规模**在本机的测量。官方 435M 模型的 kernel
> 大得多，那段启动开销平台期根本不存在 —— 不要拿这组数字去推断它。
