# RFD4-Proteina 复现 / reproduction

**在一块 16 GB 笔记本 GPU 上，把 RFD4-Proteina 复现到能真正跑出从头设计结果。**

**A reproduction of RFD4-Proteina that actually runs de novo design on one 16 GB
laptop GPU — and shows you the result.**

## 模型解释 / Understand the model

**[看懂 RFD4-Proteina 的计算图](docs/model-explained.md)** · **[PDF 图解 · 15 页](docs/rfd4-proteina-explained.pdf)** · [交互实验](viz/model_explainer/index.html#tensor-cost)

从矩阵的一个格子读起，看看长度翻倍为何让关系张量占用四倍空间、稠密三角收缩需要八倍运算。
再沿着代码数清楚，参考模型的 60 个名义步如何对应 216 次主干计算。
图解也讨论镜像几何、联合损失与梯度去向。下载仓库后，用浏览器打开交互实验即可离线操作。

Trace one matrix entry through a tensor contraction, count repeated trunk calls and follow the gradients.
The illustrated guide links the published method to specific lines in the reference code. Open the interactive HTML locally after downloading the repository.

> ### ▶ 先看结果 / see the result first
> **[`viz/denovo_design/index.html`](viz/denovo_design/index.html)** —— 一次真实 GPU 运行的结果页：
> 可旋转、可播放去噪轨迹、可存图。**入库的单文件，克隆下来双击即开**，零网络、零依赖、零安装。
> 想先看懂它在说什么，读 [`DEMO.md`](DEMO.md)。
> The tracked single-file page: clone it, double-click it. No network, no install.
>
> [在线回放 / Public replay](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0) · [完整查看器](https://tianjingsteve123.github.io/demos/rfd4/)

## 环肽研究 / Cyclic peptide study

[中英图解](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0#cyclic-evidence) · [研究笔记](docs/cyclic-peptide-evidence.md) · [统计复算](scripts/cyclic_summary.py) · [工具参考 · BioNeMo 技能目录](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/tree/main/skills/bionemo-agent-toolkit/skills)

本轮设计以 CADD 为主，AI 模型只起了辅助作用。送测的 6 条环肽中，3 条的生物活性高于参照肽。下一轮，我们计划试用 [Li 等人的 SARP 框架](https://arxiv.org/abs/2612.33788v1)，把本轮的 CADD 评分作为强化学习的奖励信号。

We relied mainly on CADD, with limited help from AI models. Three of the six cyclic peptides we tested showed higher activity than the reference. Next round, we plan to try SARP with our CADD scores as reinforcement learning rewards. The public Diffusers study and the six replay trajectories are separate from this assay.

---

## 交付速览 / Delivery at a glance

**按你手头的时间选一条路。五条都给出了「成功长什么样」，照着比对就知道跑对没有。**
Pick by time budget. Each path states what success looks like, so you can tell.

| 时间 | 你要做什么 | 需要 GPU？ | 命令 |
|---|---|---|---|
| **10 秒** | 看一次真实运行的结果 | ❌ | 双击 [`viz/denovo_design/index.html`](viz/denovo_design/index.html) |
| **1 分钟** | 确认**工具箱层**在你的机器上能跑 | ❌ | `pip install -e . && python -m rfd4lab selfcheck` |
| **+ 下载 torch** | 端到端验完**全部六层**（CPU 就够） | ❌ | `pip install -e ".[model]" && python -m rfd4lab selfcheck` |
| **约 6 分钟** | 自己跑出一套全新的设计 | ✅ | `wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py` |
| **约 45 秒** | 用**官方 435M 权重**生成一个设计 | ✅ | `wsl.exe -- bash scripts/run_official_435m.sh` |

> **最省事的一条：第一条。** `viz/denovo_design/index.html` 是**入库的交付物**，
> 562,434 B 单文件，**零网络、零依赖、零安装** —— 克隆下来双击就能旋转结构、
> 播放去噪轨迹、导出 PDB。不需要 GPU，不需要 Python，离线也能开。
> 想先看懂这一页在说什么，读 [`DEMO.md`](DEMO.md) 和 [`docs/demo_summary.md`](docs/demo_summary.md)。
>
> **The easiest path is the first one.** The page is a tracked deliverable: one
> self-contained file, no network, no npm, no install. Clone and double-click.

### 前置条件 / Prerequisites

只有**第四、五条**路径需要这些；前三条在任何装了 Python 的机器上都能跑
（第一条连 Python 都不用 —— 双击那个 HTML 就行）。
Only the GPU paths need these.

| | 要求 / requirement | 本仓库实测用的 / what was measured here |
|---|---|---|
| GPU | NVIDIA，计算能力 ≥ 8.0，显存 ≥ 8 GB | RTX 5000 Ada Laptop，16 GB，sm_89 |
| 驱动 / driver | 支持 CUDA 12.6 的版本 | **621.40** |
| 操作系统 / OS | Linux，或 Windows 11 + WSL2 | Windows 11 + WSL2 Ubuntu 24.04 |
| Python | 3.11+（本仓库）· 3.12（官方模型） | 3.13 / 3.11 / 3.12 |
| 磁盘 / disk | 本仓库约 1 GB；官方权重另需 **4.7 GB** | — |
| 网络 / network | 只有下载官方权重时需要 | — |

> ⚠️ **Windows 侧的 torch 是 `+cpu` 版本，跑不了 GPU。** 所有真实 GPU 的路径都要进
> WSL —— 这不是偏好，是因为带 CUDA 的 torch 装在 WSL 里。`scripts/wsl_gpu.sh`
> 是那一层包装，它同时处理了 WSL interop 的 `ld.so` 坑（见脚本注释）。

### 这个交付物里有什么 / What you are getting

| | |
|---|---|
| ✅ 一个**能跑的**从头设计复现 | 训练 + 采样 + 打分 + 可视化，一条命令 |
| ✅ 一页**入库的**交互式结果 | 单文件，零依赖，双击即开 |
| ✅ **835 个测试**（本机 830 通过 · 5 跳过） | `pip install -e ".[dev]" && python scripts/check.py` 跑 ruff + mypy + pytest |
| ✅ 官方 435M 权重的**本机可行性实测** | **10 次运行**（9 次重复套件 + 1 次单跑），见下文 §4 |
| ✅ 逐条**诚实边界** | 做到了什么、没做到什么、哪些数字是抄的，全部写明 |
| ❌ **不是**可投产的蛋白设计工具 | 设计结果读作「几何上像蛋白」，见下文「诚实边界」 |

---

RFD4-Proteina 是 RFdiffusion 的新一代模型，由 Institute for Protein Design
（Baker Lab）与 NVIDIA GenAIR 于 2026 年 10 月联合发布，BSD-3-Clause。
它是一个 **flow matching** 生物分子设计模型，覆盖单体、蛋白/DNA binder、
抗体与纳米抗体、酶、motif scaffolding、小分子口袋等任务。

RFD4-Proteina is the next-generation RFdiffusion model from the Institute for
Protein Design and NVIDIA GenAIR (October 2026, BSD-3-Clause): a flow-matching
biomolecular design model covering monomers, protein and DNA binders, antibodies
and nanobodies, enzymes, motif scaffolding and small-molecule pockets.

---

## 这个仓库是什么 / What this is

两层，目的不同，不要混为一谈。
Two layers with different jobs. Do not conflate them.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  ① 工具箱层 / toolbox          rfd4lab.{doctor,install,spec,native_cli,…}    │
│     驱动**官方** Linux CLI（rfd4-generate / rfd4-train）与 Diffusers 路径。  │
│     纯标准库，Windows / macOS / Linux 都能跑。命令构造是纯函数，可单测。     │
│     Drives the OFFICIAL CLI. Pure stdlib, runs anywhere, builders are pure   │
│     functions so they unit-test without a GPU.                              │
│     → 需要官方权重和 Linux 才能真正产出设计 / needs the real weights + Linux │
├─────────────────────────────────────────────────────────────────────────────┤
│  ② 模型层 / model              rfd4lab.model.*                               │
│     按公开架构与训练目标**从零重建**的参考实现：双模态 flow matching、       │
│     pair-bias attention、冻结 VAE、LoRA。在本机 GPU 上训练 + 采样 + 可视化。 │
│     A from-scratch reference reimplementation of the documented architecture │
│     and objective. Trains, samples and visualises on your own GPU.          │
│     → 不加载官方 435M 权重 / does NOT load the official 435M weights         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 诚实边界 / Honest scope

| | 状态 / status |
|---|---|
| 官方公开的**数字与事实** | ✅ 逐条核实并固化在 `constants.py`，有测试 |
| 两条**精确恒等式**（见下） | ✅ 精确复现，有测试 |
| **时间约定**（t=0 噪声 / t=1 数据） | ✅ 由官方损失函数**推导**得到，有测试 |
| 架构**结构**（pair 轨道、pair-bias attention、AdaLN、两条模态） | ✅ 同构重建 |
| 调度器**公式** | ⚠️ 重构 / reconstruction（旋钮名与取值是官方的，公式不是） |
| 官方 **435M 权重** | ❌ 不加载 / not loaded |
| 与官方模型的**参数量逐位一致** | ❌ 做不到，也没有声称 |
| 官方**训练显存数字** | ❌ 官方从未公布；本仓库不假装知道 |

> 设计结果应当读作「**几何上像蛋白**」，而不是「可折叠的真实蛋白」。
> 模型是在**声明过的合成理想几何分布**上从零训练的，不是 PDB。
>
> Read the designs as *geometrically protein-like*, never as foldable proteins:
> the model is trained from scratch on a declared synthetic ideal-geometry
> distribution, not on the PDB.

---

## 两条可以精确验证的恒等式 / Two exactly verifiable identities

这是本复现最硬的部分 —— 不是「看起来差不多」，是**数字完全相等**。
The hardest part of this reproduction: not "about right", but exactly equal.

```
① 总参数 / total parameters
   178,448,304  (transformer / denoiser)
 + 257,152,552  (autoencoder)
 = 435,600,856  ← Diffusers 移植版的 safetensors 求和 / the Diffusers port  ✓

② 官方 LoRA 可训练参数 / the official LoRA trainable count
   nlayers × |targets| × 2 × token_dim × r
 =    14    ×     4     × 2 ×   768    × 32
 = 2,752,512  ← 官方公布值，占全模型 0.63% / published, 0.63% of the model  ✓
```

两条都在 `tests/test_constants.py` 和 `tests/test_lora.py` 里断言。
Both are asserted in the test suite.

> ⚠️ **①里那个总参数不是 NVIDIA 公布的那个数 —— 这里更正过。**
> build.nvidia.com 的 Specifications 栏印的是 **435,622,465**；官方原生
> `model.safetensors` 头部读出来的也是 **435,622,465**（autoencoder **257,174,161**）。
>
> ✅ **这个数可以自己量一遍**，不必信这份 README：
>
> ```powershell
> python scripts/weigh_official.py
> ```
>
> 它只读 safetensors 的头部（两次 HTTP Range，共约 343 KB），官方权重本身 4.7 GB
> **一个字节都不下载** —— 参数量只取决于张量的 shape，而 shape 就写在头部里。
> 输出已入库在 [`outputs/official_435m/weights_census.json`](outputs/official_435m/weights_census.json)，
> 由 `tests/test_weigh_official.py` 与 `constants.py` 保持一致。
> 这段话以前写的是「本仓库实际下载并称重」（假的，没有任何称重代码），
> 之后改成了「转录的上游事实，要让它可复现得提交一个读头部的脚本」—— 现在那个脚本在了。
>
> 两边 denoiser 的**参数量相同**（都是 178,448,304），差的 **21,609** 整个落在 autoencoder 上 ——
> 它们是**两份不同的权重产物**，不是谁抄错了一位。两条恒等式各自精确，但彼此不等。
> 差值本身由 `test_the_two_weight_artifacts_disagree_by_21609_in_the_autoencoder` 钉住，
> 免得日后有人把其中一个「改正」成另一个，顺手抹掉一处真实差异。
>
> ⚠️ **The total in ① is not the figure NVIDIA publishes.** The Specifications field on
> build.nvidia.com and the native `model.safetensors` header both give **435,622,465**.
> You can re-measure that second number yourself with `python scripts/weigh_official.py`: it
> reads only the safetensors headers over HTTP Range (~343 KB; none of the 4.7 GB of tensor
> data), and its output is committed at `outputs/official_435m/weights_census.json`. Both
> denoisers report the same
> parameter COUNT (178,448,304) and all 21,609 of the gap sits in the autoencoder. Two
> different weight artifacts — neither total is a typo for the other. A test pins the gap so
> neither can later be "corrected" into the other. These are counts, not weights: nothing in
> this repo compares tensors.

---

## 实测结果 / Measured results

在 **RTX 5000 Ada Laptop (16 GB, sm_89)** 上的一次真实运行 ——
完整数字、四个被修掉的 bug、基准全表都在 [`docs/results.md`](docs/results.md)。

| | 结果 |
|---|---|
| 训练 / training | 25.2M transformer + 16.4M VAE · 1500 步 · **285.7 s** · loss 13.451 → **0.554** · 峰值 **5.25 GB** |
| 设计 / designs | 6 × 96 残基 · CA–CA 均值 **0.372 nm**（理想 0.380）· R<sub>g</sub> 比值均值 **1.04**（最好 0.99）· 冲突 **20.5/条** |
| 验证 / validation | 6 条判据 × 6 个设计，对照**模型自己的训练分布**：**6/36 通过**，全部来自紧致度一条 |
| 基准 / benchmark | trunk 前向 N=512: bf16 **50.9 ms** p50 / 89.6 ms p95 · 端到端一个设计 **6.6 s**（fp32，非严格） |
| 缩放 / scaling | 尾部指数 **N<sup>1.5–1.8</sup>**（跨运行）—— 明显超线性，短于 N² |

设计结果读作「**几何上像蛋白**」—— 而且按本仓库自己的验证面板，**连这一点也只做到了
紧致度**：6 个设计全部落在 R<sub>g</sub> 合格带内（0.97–1.13，最好 0.99），也确实长出了
二级结构（最多 **33.3%** 的残基有规则结构：design_03 的 96 个残基里 18 个螺旋 + 14 个折叠片）。
其余五条判据 **0/6 通过**：

| 判据 / criterion | 实测（6 个设计的范围） | 均值 | 训练分布中位数 |
|---|---|---|---|
| 键长合格率（0.380 nm ±2%） | **4.2 – 17.9 %** | 11.4 % | 100 % |
| 断链（键长 > 1.5 × 0.38 nm） | **1 – 12 根/条** | 6.8 | 0 |
| 冲突率 / 1000 CA | **114.6 – 479.2** | 213.5 | 0 |
| 最近非键接触 | **0.040 – 0.168 nm** | 0.094 nm | 0.397 nm |
| 右手比例 | **0.41 – 0.67** | 0.50 | 0.89 |

> ⚠️ **均值会骗人。**「CA–CA 均值 0.372 nm」看上去只差理想值 2%，但**单根键**只有
> **11.4%** 落在 ±2% 带内（标准差 **0.134 nm**），而且每条链有 **1–12 根**键长到
> 算断裂 —— 均值把整个分布藏在了后面。
>
> ⚠️ **模型是外消旋的。** 右手比例 **0.50** ≈ 抛硬币，训练分布是 **0.89**：手性没学到。
> 这一条在加入手性判据之前**根本测不出来**，因为键长、R<sub>g</sub>、冲突数在镜像下
> 全部不变 —— 一条左手链能满分通过前面每一项。
>
> 模型在声明过的合成分布上从零训了不到 5 分钟，没有加载官方 435M 权重。
> 全部判据的逐条读法见 [`docs/demo_summary.md`](docs/demo_summary.md)。

---

## 快速开始 / Quickstart

### 0-a. 从零装环境 / setting up from nothing

**三个环境，用途不同，装哪个取决于你要走哪条路。**
Three environments; which you need depends on which path you take.

**① Windows（或任何机器）—— 跑测试、CLI、自检。不需要 GPU。**

```powershell
cd C:\path\to\rfd4-proteina
pip install -e .
python -m rfd4lab selfcheck
```

**② WSL —— 跑本仓库的真实 GPU 训练与采样。**

```bash
# 在 WSL 里 / inside WSL
conda create -n bio_env python=3.11 -y
conda activate bio_env
pip install "torch>=2.10" --index-url https://download.pytorch.org/whl/cu126
pip install -e /mnt/c/path/to/rfd4-proteina
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> ⚠️ **`scripts/wsl_gpu.sh` 默认找 `$HOME/miniconda3/envs/bio_env/bin/python`。**
> 这个路径跟着你的用户走，但那个 conda 环境得你自己建（见上一步）。
> 装在别处就**用 `RFD4_WSL_PYTHON` 指向你自己的解释器**：
>
> ```bash
> export RFD4_WSL_PYTHON=$HOME/miniconda3/envs/bio_env/bin/python
> ```
>
> 没设而路径又不存在时，脚本会打印「找不到 WSL 解释器」并退出，**不会**悄悄
> 退回别的 python。这是故意的 —— 用错解释器会让你把 CPU 结果当成 GPU 结果。

**③ WSL —— 跑官方 435M 权重（可选，只有 §4 需要）。**

官方模型是**另一套环境**，和本仓库的 `bio_env` 互不相干：Python 3.12 +
`torch 2.14.1+cu126`，按上游自己的安装说明装到一个目录里（脚本默认找
`$HOME/src/RFD4-Proteina`）。用 `python -m rfd4lab install` 打印官方安装步骤。

```bash
export RFD4_OFFICIAL_ROOT=$HOME/src/RFD4-Proteina   # 指向你装官方环境的位置
```

**环境变量一览 / the knobs you may need to set：**

| 变量 | 作用 | 默认值 |
|---|---|---|
| `RFD4_WSL_PYTHON` | 本仓库在 WSL 用哪个解释器 | `$HOME/miniconda3/envs/bio_env/bin/python` |
| `RFD4_OFFICIAL_ROOT` | 官方模型环境装在哪 | `$HOME/src/RFD4-Proteina` |
| `RFD4_PROJECT_DIR` | 本仓库在 WSL 里的路径 | 从脚本自身位置推导，**通常不用设** |
| `RFD4_OFFICIAL_OUT` | 官方运行的输出目录 | `outputs/official_435m_runs/<时间戳>` |

> ⚠️ **`RFD4_OFFICIAL_OUT` 是在 WSL 内部读的。** 在 Windows 的 shell 里 `export`
> 它**不会**跨过边界 —— 实测踩过：脚本照样用了默认值。要覆盖就写在 WSL 命令内部：
> `wsl.exe -- bash -lc 'RFD4_OFFICIAL_OUT=/tmp/x bash scripts/run_official_435m.sh'`

### 0-b. 在 Cursor 里跑 / running from Cursor

`Ctrl+Shift+P` → `Tasks: Run Task`，九个任务都在那里。**两种打开方式都支持，
不需要改任何配置** —— `.vscode/tasks.json` 里每个 GPU 任务都带平台分支：

| Cursor 怎么打开这个文件夹 | 任务实际怎么跑 |
|---|---|
| 打开 **Windows 文件夹** | 任务在 Windows 上，经 `wsl.exe` 进 WSL |
| **连接到 WSL**（Remote-WSL） | 任务**已经在 WSL 里**，直接 `bash`，不嵌套 |

> 为什么要分：Remote-WSL 下再调 `wsl.exe` 就是在 WSL 里套一层 WSL。
> VS Code 的任务格式支持 `"windows"` 覆盖段，所以顶层写 Linux 的跑法、
> `"windows"` 段写 `wsl.exe`，一个任务两种模式都对。
> **两种模式都实跑验证过**，不是只改了配置。

### 0-c. 先确认它在你的机器上能跑 / first, confirm it runs here

```powershell
pip install -e .
python -m rfd4lab selfcheck
```

`pyproject.toml` 里 `dependencies = []` —— 这个包的**工具箱层是纯标准库**，所以
上面两行只装它自己，几秒就完。它验到的是：9 个模块导入 + 两条参数恒等式。
其余四层（几何 / PyTorch / 网络前向 / 端到端）需要 `numpy` 和 `torch`，
**没装就报「跳过」，不报「失败」，退出码仍是 0。**

`dependencies = []` is not an oversight: the toolbox layer is pure stdlib. The four
layers that need numpy/torch report themselves as SKIPPED, not failed, and the exit
code stays 0 — "an optional dependency is absent" is not "this repo is broken".

要把六层全部验一遍（**不需要 GPU**，CPU 版 torch 就够）:

```powershell
pip install -e ".[model]"
python -m rfd4lab selfcheck
```

这一条会装几百 MB 的 torch，时间取决于网速。装完之后 selfcheck 端到端把每一层各跑
一遍：导入 → 两条恒等式 → 几何 → 网络前向 → LoRA 防线 → 训练 2 步 → 采样 5 步 →
写 PDB/CIF → 渲染 HTML。全部在临时目录里做，**不碰 `outputs/`、不碰 `viz/`**，
跑完自己清理。

The full six-layer check needs no GPU — the CPU torch wheel is enough. It runs end to
end in a temp directory and cleans up after itself.

> `selfcheck` 问的是「**本仓库**在你这个解释器下能不能跑」；
> `doctor` 问的是「能不能跑**官方** RFD4-Proteina」（要 Linux + Python 3.12 + GPU + 权重）。
> 在 Windows 上 `doctor` 报阻断项是**正确的**，和本仓库能不能跑无关。
>
> `selfcheck` asks whether THIS repo runs under your interpreter; `doctor` asks
> whether the OFFICIAL model can run. On Windows `doctor` reporting blockers is correct.

`pip install -e .` 之后 `import rfd4lab` 在任何目录都能用，不需要设 `PYTHONPATH`。
不想装也行，`run_demo.py` 和 `pytest` 都会自己把 `src/` 放进 `sys.path`。


### 1. ★ 真实 GPU 从头设计 / real-GPU de novo design

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py
```

在 Cursor 里：`Ctrl+Shift+P` → `Tasks: Run Task` → **RFD4 ★ 真实 GPU 从头设计**

它会：训练 → 从纯噪声采样出 6 个主链设计 → 打几何分 → 写 `.pdb` / `.cif`
→ 生成一个**单文件、零网络、零依赖**的交互式页面：

It trains, samples six backbones from pure noise, scores them, writes structure
files, and builds a single-file interactive page:

```
viz/denovo_design/index.html      ← 双击打开 / double-click to open
outputs/designs/design_01.pdb     ← 可以直接拖进 PyMOL / ChimeraX
outputs/run.json                  ← 全部原始数据；**不入库**，跑完才有
                                    all raw data — not tracked, produced by the run
```

> **为什么要走 WSL** / why WSL: Windows 侧 conda 的 torch 是 `+cpu` 版本，
> 带 CUDA 的在 WSL 的 `bio_env` 里（`torch 2.10.0+cu126`）。
> `scripts/wsl_gpu.sh` 处理了 WSL interop 的 `ld.so` 坑，见脚本里的注释。

### 2. 只想在 Windows 上验证流程 / just exercise the pipeline on Windows

```powershell
python run_demo.py --allow-cpu --preset tiny
```

`--allow-cpu` 是**显式的逃生舱**。默认没有 CUDA 直接退出 —— 悄悄退回 CPU
会让你把 CPU 结果当成 GPU 结果。

`--allow-cpu` is an explicit escape hatch: by default, no CUDA means exit,
because a silent fallback would let you mistake CPU output for a GPU result.

### 3. 工具箱层 / the toolbox

```powershell
python -m rfd4lab doctor          # 环境自检（任何机器都能跑）/ preflight, runs anywhere
python -m rfd4lab inspect         # 官方模型剖析（离线）/ official model facts, offline
python -m rfd4lab install         # 打印官方安装步骤 / print the install recipe
python -m rfd4lab spec monomer --length 100 -o specs/monomer.yaml
python -m rfd4lab infer --inputs specs/monomer.yaml --out runs/m --print-only
python -m rfd4lab finetune --smoke --crop 128 --print-only
```

### 4. 官方 435M 权重 / the official 435M weights

`run_demo.py` 仍然训练自己的 `laptop()` 参考模型，不加载官方权重。
官方模型是另一条路径，环境在 WSL 的
`$HOME/src/RFD4-Proteina`（Python 3.12，`torch 2.14.1+cu126`）。
装在别处就设 `RFD4_OFFICIAL_ROOT` 指过去 —— 脚本的默认值就是上面这个 `$HOME` 路径，
所以**不用改脚本**（环境变量表见 §0-a）：

`run_demo.py` still trains the local `laptop()` reference model. The official
model is a separate environment:

```powershell
wsl.exe -- bash scripts/run_official_435m.sh
```

它调用官方 `rfd4-generate`，权重是 Hugging Face `nvidia/RFD4-Proteina`，
revision `a06e2509c7033b010fc43614e9fd840303588502`。一次已完成的运行写到
`outputs/official_435m/inference_samples/monomer-short/monomer-short_generated.cif`：
100 残基、793 个原子、全原子序列。denoiser 张量数 **178,448,304**，与公布值一致；
同一份 `model.safetensors` 里的 autoencoder 是 **257,174,161**，合计 **435,622,465**。

It calls the official `rfd4-generate`. One finished run wrote a 100-residue,
793-atom all-atom structure. The denoiser tensor count matches the published
178,448,304; the autoencoder in that same file is 257,174,161.

在这台 WSL 上，`torch 2.14.1+cu132` 会在 `cuInit` 里以 `free(): invalid pointer`
中止。官方 CUDA 12 配置（`all-cuda12`）可以初始化同一块 RTX 5000 Ada。

On this WSL host, `torch 2.14.1+cu132` aborts inside `cuInit`. The official
CUDA 12 profile initializes the same RTX 5000 Ada.

#### 它在一块 16 GB 笔记本卡上跑得动吗？跑得动，而且只用了约五分之一。

**9 次运行，全部 exit 0**（三档 recycle × 各 3 次）。输入 `monomer-long`
（250 残基 / 2,012 原子），`nsteps=60`，`bf16-mixed`，`batch_size=1`，seed 42：

| recycle 档 | trunk 前向 | 墙钟 / wall | 峰值显存 / peak VRAM |
|---|---|---|---|
| `thinking_low` | 110 | **38–42 s** | 3,033–3,286 MiB |
| `thinking_medium` | 185 | **49–51 s** | 3,018 MiB（三次全同） |
| `thinking_high` | 295 | **66–69 s** | 3,018 MiB（三次全同） |

**峰值 3,018–3,286 MiB / 16,376 MiB ≈ 18–20%，这张卡远不是瓶颈。**

> **两条结论，强弱不同，不要混用：**
>
> ✅ **时间随 recycle 档位上升**，而且三档区间不重叠（38-42 / 49-51 / 66-69）—— 这条是硬的。
>
> ⚠️ **显存看不出档位效应。** 9 次里 6 次恰好读到 3,018 MiB，三个偏高的读数**全部**
> 落在最先跑的那一档。**档内散布（253 MiB）大于任何档间差异**，所以不能按显存给三档排序。
>
> ❌ **一条被撤回的结论，留在这里当教训：** 最初用 1 Hz 采样时，两个不同档读出了
> **完全相同**的 3,031 MiB，据此写了「recycle 买的是算力不是显存」。改成 200 ms
> 采样并重复三次之后，同一档读出 3,184 —— **那个"相等"是采样假象。**
> 两次测量落在同一个数上，是测量假象的签名，不是规律的签名。结论已撤回，
> 没有悄悄改措辞。全部原始数据见
> [`outputs/official_435m/single_gpu_feasibility.json`](outputs/official_435m/single_gpu_feasibility.json)。

**这不是基准测试。** 每档 3 次、无预热、不报百分位，达不到本仓库自己的基准合同
（见 `benchmarks/`）。它回答的是「装不装得下、跑不跑得完」，不是「有多快」。
而且 `nvidia-smi` 轮询只能给峰值的**下界**：比采样间隔更短的尖峰会被漏掉。

**和官方公布值对照 —— 单位不同，不要直接相减。** `constants.py` 里记着官方公布的
推理显存是 250 token → **1.4 GB**、1024 token → **8.6 GB**。上面量到的 ~3.0 GB 是
`nvidia-smi` 读的**整卡占用**，含 CUDA context、缓存分配器保留量和 199 MiB 空载底；
官方那个数多半只算模型张量。两者不是同一个量。**1024 token 没有实测过**，
但按官方自己的 8.6 GB，16 GB 仍然装得下。

> ⚠️ **官方模型在这台机器上不是逐位可复现的。** 同 seed 42、同配置、同一份权重，
> 两次独立运行写出的 `.cif` **大小一模一样（150,825 B）而 sha256 不同**。
> 「大小相同」从来不是「内容相同」的证据。
> **注意别和本仓库自己的采样器混了** —— `rfd4lab` 的采样器**是**逐位可复现的，
> 那是两个不同的东西。

**每次运行的输出落在 `outputs/official_435m_runs/<时间戳>/`**（不入库）。
它**不会**写进 `outputs/official_435m/` —— 那个目录装着文档引用的证据，
不能被后来的运行覆盖。

---

## 可视化 / The visualization

`viz/denovo_design/index.html` —— 手写的 Canvas-2D 三维管线（旋转矩阵 →
透视除法 → 画家算法深度排序），骨架用 Catmull-Rom 样条加平行传输坐标架挤成管状。
**没有 CDN、没有 npm、没有外部字体**，离线也能开。

A hand-written Canvas-2D 3D pipeline with no CDN, no npm and no webfonts.

| 面板 / panel | 内容 / shows |
|---|---|
| 主视图 / main | 主链管状渲染，按二级结构 / 残基序号 / 深度着色，可拖拽旋转缩放 |
| **去噪轨迹 / trajectory** | ★ 拖动或播放，看链从 t=0 的高斯噪声凝聚成 t=1 的折叠主链 |
| 调度曲线 / schedules | 两条模态的噪声调度，ODE 区间加底色 |
| 接触图 / contact map | CA–CA < 0.8 nm；对角线外的亮块就是三级接触 |
| 指标 / metrics | 每帧 R<sub>g</sub>、冲突数、速度场范数 |
| **等价请求 / API call** | ★ 本次运行照官方 `DesignRequest` 的字段名写出来；对不上的字段**空着并说明** |
| **官方模型 / model card** | RFD4-Proteina 1.1.0 的版本 · 许可 · 长度上限 · recycle 三档；官方 7 个任务只点亮本页做的那一个 |
| **参数量 / param sources** | ★ 两份权重产物各自精确却差 **21,609**，并排显示 |
| 架构事实 / facts | Diffusers 移植版的架构数字 + 「这是缩放版复现」的明确声明 |

---

## 目录 / Layout

```
rfd4-proteina/
├── README.md                    ← 你在这里 / you are here
├── DEMO.md                      ← 在线 demo 链接 + 操作说明
├── run_demo.py                  ← ★ 一键：训练 → 设计 → 可视化
├── pyproject.toml
├── src/rfd4lab/
│   ├── constants.py             上游事实的唯一来源 / the only source of upstream facts
│   ├── console.py               双语输出（含 Windows UTF-8 修复）
│   ├── doctor.py  install.py    环境自检 / 安装指引
│   ├── spec.py                  选择器语法 + 三种 YAML 模板
│   ├── native_cli.py            rfd4-generate / rfd4-train 命令构造（纯函数）
│   ├── diffusers_cli.py         Diffusers 路径：剖析 / 驱动官方训练脚本
│   ├── dataset.py               自定义数据集脚手架（parquet + 3 个 YAML）
│   ├── cli.py                   python -m rfd4lab
│   ├── selfcheck.py             ★ 端到端自检：本仓库在这台机器上能不能跑
│   └── model/                   ← 参考实现 / the reference reimplementation
│       ├── config.py            tiny() · laptop() · official()
│       ├── scheduler.py         双模态 flow-matching 调度器
│       ├── attention.py         pair-bias attention（to_q/k/v/out/g/bias）
│       ├── transformer.py       RFD4ProteinaTransformer
│       ├── autoencoder.py       RFD4ProteinaAutoencoder（微调时冻结）
│       ├── lora.py              LoRA + 复刻并**拆除**上游的静默无操作陷阱
│       ├── losses.py            官方 flow-matching 目标函数
│       ├── geometry.py          主链几何 · 二级结构 · 冲突 · R_g
│       ├── synthetic.py         训练分布（合成理想几何主链）
│       ├── sampler.py           t: 0 → 1 采样 + 轨迹记录
│       ├── train.py             两阶段训练（AE 预训练 → 冻结 → flow matching）
│       └── io_struct.py         PDB / mmCIF / 轨迹 JSON
├── tests/                       pytest；在 Windows 上可全跑（没有 GPU 专属用例）
├── benchmarks/bench_sampling.py 真实 GPU 基准（warmup≥50 · ≥200 次 · p50+p95）
├── examples/
├── viz/denovo_design/           ★ 交互式页面 + 模板
├── scripts/
│   ├── wsl_gpu.sh               进 WSL 跑真实 GPU 的包装脚本
│   ├── run_official_435m.sh     用官方 435M 权重生成一个设计（§4）
│   ├── check.py                 质量闸门：ruff + mypy + pytest + 端到端自检
│   ├── weigh_official.py        称重官方 model.safetensors
│   └── build_viz.py             把 run.json 注入模板
├── docs/
│   ├── results.md               ★ 一次真实 GPU 运行的全部数字 + 四个 bug
│   ├── method.md                流匹配推导 · 架构 · LoRA 陷阱
│   ├── laptop_16gb.md           16 GB 运行手册（官方模型）
│   └── reproduction_notes.md    逐条核对表 / the verification table
└── .vscode/                     Cursor 的任务与调试配置
```

---

## 上游最该知道的三个坑 / Three upstream footguns worth knowing

1. **LoRA 目标模块名两套不能混用。** 原生路径是 `[to_qkv, to_out_node]`，
   Diffusers 路径是 `[to_q, to_k, to_v, to_out]`。用错一套，**PEFT 匹配到 0 个
   模块而且不报错** —— 训练跑几小时，adapter 什么都没学到。
   本仓库的 `inject_lora(strict=True)` 在零匹配时**直接抛错**。

2. **要调的是 `collate_fn.fixed_dimensions.I`，不是 `crop_size`。**
   `crop_size` 是从 `I` 派生的；只改前者，collate 仍会把 batch 补齐回 256，
   显存一点都省不下来。

3. **`nn.attention_type=torch` 不是省显存选项，是 LoRA 的硬性前提。**
   融合的 cuequivariance attention 会绕过 adapter 的 forward。

细节见 [`docs/method.md`](docs/method.md) 与 [`docs/laptop_16gb.md`](docs/laptop_16gb.md)。

---

## 故障排查 / Troubleshooting

**下面每一条都是在这台机器上真撞到过的报错，不是设想出来的。**
Every entry below is an error actually hit here, not a hypothetical.

| 你看到的 / symptom | 原因 / cause | 怎么办 / fix |
|---|---|---|
| `找不到 WSL 解释器 / WSL interpreter not found` | `wsl_gpu.sh` 默认指向本机路径，你的机器上没有 | `export RFD4_WSL_PYTHON=<你的 python>`（见 §0-a） |
| `free(): invalid pointer`，在 `cuInit` 里中止 | torch 的 CUDA 构建和驱动对不上（`+cu132` 在这台 WSL 上会炸） | 换官方 CUDA 12 配置（`torch 2.14.1+cu126`） |
| `Inconsistency detected by ld.so: dl-setup_hash.c: 36` | 从 Windows 用 `wsl.exe -- <python>` **直接**调 conda 的 python 再 import torch，WSL interop 的已知问题 | 永远经由 `scripts/wsl_gpu.sh`，它清掉 `LD_*` 再 exec |
| `找不到 run payload / run payload not found`，exit 2 | `outputs/run.json` **不入库**，新克隆没有它 | 先跑一次 demo；**或者根本不用跑** —— 页面已入库，双击即可 |
| `UnicodeEncodeError: 'charmap' codec can't encode` | Windows 控制台默认 cp1252，中英混排会崩 | 用 `python -X utf8`，或只输出 ASCII |
| `ls: cannot access 'C:/Program Files/Git/home/...'` | Git Bash 把 `/home/...` 当 Windows 路径改写了 | `export MSYS_NO_PATHCONV=1` |
| 设了 `RFD4_OFFICIAL_OUT` 却没生效 | Windows 的环境变量**不会**传进 WSL | 写在 WSL 命令内部（见 §0-a 的警告） |
| `No module named rfd4lab` | 用错解释器了（例如 Git Bash 默认的 Windows Store Python） | 用装过本仓库的那个解释器；或 `pip install -e .` |
| Cursor 的 GPU 任务在 Remote-WSL 下行为奇怪 | 旧配置写死 `wsl.exe`，在 WSL 里就成了嵌套 | 已修：任务带平台分支（见 §0-b） |
| `python -m rfd4lab doctor` 在 Windows 上报阻断项 | **这是正确的** —— `doctor` 问的是能不能跑**官方**模型（要 Linux + 权重） | 不用管；要问本仓库能不能跑，用 `selfcheck` |
| `pytest -q` 没有打印 `N passed` | `pyproject.toml` 的 `addopts` 已经带 `-q`，再加一个就成了 `-qq` | 直接 `python -m pytest`，别自己加 `-q` |

---

## 质量闸门 / Quality gates

```powershell
pip install -e ".[dev]"          # ★ 先装闸门用的工具 ★ ruff + mypy + pytest
python scripts/check.py          # ruff + mypy + pytest + 端到端自检，一条命令
python scripts/check.py --fast   # 跳过最慢的那一关
```

> **第一行不能省。** `pip install -e .` 装的依赖是**空的**（`dependencies = []`，
> 见 §0-c：工具箱层刻意只要标准库），所以 ruff / mypy / pytest 一个都不会被带进来，
> 闸门会以 `No module named ruff` 连错三关。`.[dev]` 就是为这三样准备的。
> **The first line is not optional.** `pip install -e .` installs nothing by design, so the
> gate fails with `No module named ruff` until you install the `dev` extra.

提交前自动跑快闸门：`pip install pre-commit && pre-commit install`。

> 本项目是大仓库下的一个**子目录**，而 GitHub 只读仓库根的 `.github/workflows`，
> 所以这里**不放**一份永远不会被触发的 CI 配置 —— 装饰性的绿勾比没有勾更糟。
> `scripts/check.py` 就是真正能跑的那道闸门。
> No decorative CI file: this is a subdirectory of a larger repo and GitHub only reads
> workflows at the repo root. `scripts/check.py` is the gate that actually runs.

## 测试 / Tests

```powershell
pip install -e ".[dev]"   # 同上：pytest 不在默认依赖里 / pytest is not a default dep

# Windows / Python 3.13 / torch CPU
python -m pytest tests

# WSL / Python 3.11 / torch CUDA —— 同一套用例，另一套解释器与 torch 构建
wsl.exe -- bash scripts/wsl_gpu.sh -m pytest tests
```

> 两条命令都**没有**再写 `-q`：`pyproject.toml` 的 `addopts` 已经带了一个，再加一个
> 就是 `-qq`，连 `N passed` 那行都会被吞掉 —— 正是本页疑难表里的那一条。
> Neither line repeats `-q`: `addopts` already has one, and `-qq` swallows the summary.

两条命令跑的是**同一批用例**。测试套件整体不需要 CUDA：模型层在 CPU 上就能验证，
这是刻意的设计（没有 GPU 也能改代码）。在 WSL 下再跑一遍，证明的是同一份代码在
**Python 3.11 + CUDA 构建的 torch** 下同样通过 —— 这里真的抓到过两个只在
Linux 上失败的 bug（Windows 路径规范化、解释器版本断言）。

Both commands run the SAME tests; the suite needs no CUDA by design. Running it under WSL
proves the same code passes on Python 3.11 with the CUDA torch build — which did catch two
genuinely Linux-only bugs.

> 早先这里写成「跳过 GPU 用例 / 全跑含真实 GPU」，但套件里**没有任何**带 `gpu`
> 标记的用例，两条命令跑的集合完全一样。已更正。
> This block previously implied a GPU-only subset; no test carries the `gpu` marker and
> both commands run an identical set. Corrected.

---

## 与 digital_bio 工装的关系 / Relationship to the digital_bio harness

本项目**刻意不接入** `digital_bio` 的 examples 工装（`run_all_examples.py` /
`scripts/run_all_tests.py`），也没有注册成 `examples/<name>_example.py`。
它是一个自包含的复现仓库，有自己的 `pyproject.toml`、自己的 `tests/`、
自己的 pytest 配置。

原因：`digital_bio/CLAUDE.md` 的规则 1 要求每个 examples 入口都 GPU 门控、
禁止 CPU 路径；而本项目需要在 Windows 的 Cursor 里也能打开、跑测试、调试
（Windows 侧只有 CPU 版 torch）。两者的目标不同，所以分开，而不是放宽规则 1。
真实 GPU 运行通过 `scripts/wsl_gpu.sh` 走 WSL，默认**失败即停**，不做静默 CPU 回退。

This project is deliberately NOT registered in the digital_bio examples harness.
That harness requires every entrypoint to be GPU-gated with no CPU path, while
this project must also open and test inside Cursor on Windows, where only the CPU
torch build exists. Rather than relax that rule, the project stays self-contained.
Real GPU runs go through `scripts/wsl_gpu.sh`, and fail closed by default.

---

## 引用 / Citation

```bibtex
@article{corley2026rfd4proteina,
  title  = {Biomolecular design through latent reasoning with RFD4-Proteina},
  author = {Corley, et al.},
  year   = {2026}
}
```

- 源码 / source: <https://github.com/RosettaCommons/RFD4-Proteina>
- 权重 / weights: <https://huggingface.co/nvidia/RFD4-Proteina>
- Diffusers 移植: <https://huggingface.co/nvidia/RFD4-Proteina-Diffusers>
- 文档 / docs: <https://rfd4-proteina.org/>

## 许可 / License

本仓库的代码 **MIT** —— 正文见 [`LICENSE`](LICENSE)。
（在补上那个文件之前，`pyproject.toml` 写着 MIT 而仓库里没有正文，克隆者严格讲
**没有使用它的权利** —— 公开仓库缺 LICENSE 默认是 all rights reserved。）
The code here is MIT; see [`LICENSE`](LICENSE). A public repository with no licence
text defaults to all rights reserved, whatever the packaging metadata says.
RFD4-Proteina 本体与权重 **BSD-3-Clause**, © 2026 Institute for Protein Design,
University of Washington。
Diffusers 侧的官方训练脚本属于 `huggingface/diffusers`（Apache-2.0）。
训练数据与可选的 AlphaFold2 / OpenFold3 组件各有其独立条款，使用前请自行核对。
