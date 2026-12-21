# Demo 总结 / Demo summary

`viz/denovo_design/index.html` 这一页到底跑了什么、用了哪份权重、产出了什么、
结果算不算过关 —— 一页纸讲完。
What the page actually ran, which weights it used, what it wrote to disk, and whether
the result passes — on one page.

> **一句话 / In one line.**
> 一个 41.6 M 参数的 RFD4-Proteina 缩放复现，在 RTX 5000 Ada 上从零训练 1500 步，
> 然后从纯高斯噪声采出 6 条 96 残基的 CA 主链。**坐标是真实的模型推理**；
> **权重是本地训练的，不是官方 435 M**；**训练数据是合成的，不是 PDB**。
> 按本仓库自己的验收线，36 项判据里过了 6 项。
> Real model inference, locally trained weights, synthetic training data, 6/36 criteria passed.

---

## 1. 这是不是模型推理的结果 / Is this real inference?

**是**，但有三层必须一起说的限定。混淆任何一层，这一页就会被读成它不是的东西。
**Yes** — with three qualifiers that have to travel together.

| 层次 / layer | 结论 | 证据 / evidence |
|---|---|---|
| 坐标 coordinates | **真实前向推理** | `sampler.py` 在每个网格节点调用 `model(...)` 取速度场，再用它做 Euler/SDE 积分。不是回放，不是插值，不是合成数据直通 |
| 权重 weights | **本地训练的 41.6 M**，非官方 435 M | `transformer.pt` 100,741,513 B = 25,169,491 参数 × 4 B + 63,549 B 容器开销（见下表）。官方权重从未加载 |
| 训练数据 data | **合成主链**，不是 PDB/AFDB | `synthetic.py` 用 numpy 贪心摆放 + 约束弛豫造「像蛋白质」的链。上游在真实结构上训练 |

所以这一页展示的是**管线与方法的复现**，不是**结果的复现**。
It reproduces the pipeline and the method, not upstream's results.

---

## 2. 输入 / Inputs

全部来自 payload 的 `run` 块，由 `run_demo.py` 在运行时**实测**写下，不是常数表。
Everything below is measured at run time into the payload's `run` block.

| 项 | 值 |
|---|---|
| 预设 preset | `laptop()` |
| 设计 designs | 6 条 × 96 残基，seed 42 / 1042 / 2042 / 3042 / 4042 / 5042 |
| 训练数据 | `rfd4lab.model.synthetic.SyntheticBackbones` · **2048** 条合成链 |
| 训练链长 | 定长 96（`n_min = length`，不做长度平均） |
| 批大小 · crop | 16 · 96 |
| 训练步数 | **1500**（flow）+ 375（autoencoder 预训后冻结，`steps // 4`） |
| 采样请求步数 | **60** |
| 记录间隔 | 每 2 个积分区间记一帧 |

### 采样预算的真相 / what the sampling budget really was

这一组数字此前**页面上完全没有**，读者只能看到上游常数。本次运行的请求步数与上游默认
相同，差别全在末端加密带来的区间数、以及由此而来的 trunk 预算。
These were absent from the page; only the upstream constants were shown. This run requests
the same step count as the upstream default; the whole difference is the tail-refined
interval count and the trunk budget that follows from it.

> 「官方」在这里有歧义，所以表头写明是哪一份：Diffusers 移植版的 `model_index.json`
> 给的是 **180**，而 NVIDIA 托管服务公布的 `thinking_medium` 是 **185** trunk 前向。
> 两个都是「官方」，但不是同一个产物。
> "Upstream" is ambiguous here, so the column says which one: the Diffusers port's
> `model_index.json` gives 180, the hosted service's `thinking_medium` gives 185.

| | 本次运行 / this run | Diffusers 移植版 / the port |
|---|---|---|
| 请求步数 | 60 | 60 |
| 时间网格节点 | 71 | 71 |
| **积分区间** | **70** | 70 |
| **trunk 前向总数** | **210** | 180（速率 3.0/步）· 托管服务 thinking_medium 是 **185** |
| 逐步 recycle 深度 | 1 – 6 | — |
| 记录帧数 | 36 | — |
| 确定性 ODE 段 | t < 0.02 与 t > 0.95 | 同 |

末端加密（`tail_steps=10`, `tail_step_multiplier=2`）把 60 步变成 70 个区间；
预算按上游**速率** 3.0 次/区间保留，所以是 210 而不是 180 —— 上游那个 180 是按
**每步** 3.0 算的，本次是按**每区间** 3.0 算的，多出的 30 次正是末端加密的代价。
Tail refinement turns 60 steps into 70 intervals; the budget preserves upstream's RATE of
3.0 passes per interval, so 210 rather than 180 -- upstream's 180 counts 3.0 per STEP,
this run counts 3.0 per INTERVAL, and the extra 30 passes are what tail refinement costs.

---

## 3. 模型与权重 / Model and checkpoints

| | 本复现 `laptop()` | 上游 official |
|---|---|---|
| transformer | **25,169,491** | 178,448,304 |
| autoencoder | **16,438,227** | 257,152,552 |
| layers / heads / token_dim | 8 / 8 / 384 | 14 / 12 / 768 |

结构同构，宽度缩小。两条精确恒等式仍然成立：
178,448,304 + 257,152,552 = **435,600,856**；14 × 4 × 2 × 768 × 32 = **2,752,512**（0.63 %，官方 LoRA 可训练参数）。

> ⚠️ 上表「上游 official」那一列是 **Diffusers 移植版**的数字。NVIDIA 在
> build.nvidia.com 的 Specifications 栏印的是 **435,622,465**，读官方原生
> `model.safetensors` 的头部得到的也是这个数（autoencoder **257,174,161**）——
> 这个数现在**可以自己量**：`python scripts/weigh_official.py` 只读 safetensors 头部
> （两次 HTTP Range，共约 343 KB；官方权重 4.7 GB 一个字节都不下），普查入库在
> `outputs/official_435m/weights_census.json`。同一次普查把原生 checkpoint 按张量名
> 前缀拆开（`nn.*` / `autoencoder.*`），所以下面这句也是量出来的、不是推断的：
> **denoiser 两边参数量完全相同（都是 178,448,304），差的 21,609 整个落在 autoencoder 上。**
> 两份不同的权重产物，不是笔误。比的是**参数量**，不是权重比特：本仓库没有比对过张量。
>
> 这段话的历史值得留着：最早写的是「本仓库称重」（假的，当时没有任何称重代码），
> 改成了「转录的上游事实」（诚实但不可复现），现在才是可复现的。
> ⚠️ The "upstream" column is the **Diffusers port**. NVIDIA publishes 435,622,465, and
> `scripts/weigh_official.py` now re-measures it from the native safetensors header, splitting
> the file by tensor-name prefix so that "the denoisers match and the whole 21,609 sits in the
> autoencoder" is measured rather than asserted. Counts, never bits.

### 磁盘上的权重 / checkpoints on disk

| 文件 | 大小 | 参数 × 4 B | 容器开销 | 内容 |
|---|---|---|---|---|
| `outputs/checkpoint/transformer.pt` | 100,741,513 B | 100,677,964 | 63,549 B | 25,169,491 参数 fp32 state_dict |
| `outputs/checkpoint/autoencoder.pt` | 65,789,335 B | 65,752,908 | 36,427 B | 16,438,227 参数 fp32 state_dict |
| `outputs/checkpoint/history.json` | 10,475 B | — | — | 76 个日志点（步号 1→**1500**，步长 20）、loss、bb_ca、latents、lr、steric、wall |

> 文件体积 = 参数量 × 4 B **加上** `torch.save` 的 zip 容器与 pickle 元数据（0.06 % 左右）。
> 对得上的是**量级和精度**：差值只有几十 KB，容不下第二份权重，也排除了 fp16/bf16 存盘
> （那会是一半）。这不是逐位恒等式 —— 本仓库只有两条逐位恒等式，都在上面那一节。
> File size = params × 4 B **plus** `torch.save`'s zip container and pickle metadata
> (~0.06 %). What this confirms is the magnitude and the precision: the residual is tens
> of KB — too small to hide a second copy of the weights, and far from the halving that
> fp16/bf16 storage would show. It is **not** a bit-exact identity; this repo has exactly
> two of those, both in the section above.

---

## 4. 输出 / Outputs

| 产物 | 数量 / 大小 | 入库？ |
|---|---|---|
| `outputs/designs/design_0{1..6}.pdb` | 6 × 8,505 B — CA-only，带 `REMARK 999` 声明 N/C/O **缺失而非编造** | ✅ |
| `outputs/designs/design_0{1..6}.cif` | 6 × 10,701 B — mmCIF | ✅ |
| `outputs/run.json` | 1,380,150 B = **1.38 MB** — 页面的全部数据，其中 92.1% 是 62,208 个逐帧坐标浮点 | ❌ |
| `viz/denovo_design/index.html` | 548,620 B = **0.55 MB** — 单文件、零网络、零依赖 | ✅ |

> **为什么唯独 `run.json` 不入库。** 它是单行 JSON，92.1% 的字节是每跑一次就全部改写的
> 坐标浮点 —— 入库等于每次重跑都往 git 历史里压一份 1.38 MB 的不可压缩增量。
> 而撤掉它**不让任何一个数字失去出处**：入库的那一页在
> `<script type="application/json" id="rfd4-data">` 里嵌着同一份 payload 的**超集**
> （`run.json` 的 170 条路径一条不少，另加由 `backfill_service_facts()` 从 `constants.py`
> 补上的上游事实），差别只有精度：`compact()` 把坐标舍到 3 位小数（nm，最大偏差
> **0.005 Å**），`designs[]` 的 `times` / `rg_nm` / `velocity_norm` / `final_metrics` 舍到
> 4 位，`schedules` 和 `training` 舍到 5 位。坐标只是舍得最粗的那一组，不是唯一被舍的
> 一组 —— 这一句原先写成「差别只有坐标」，是错的。
> 这不是一句承诺：`tests/test_payload_parity.py` 拿 `run.json` 跑一遍仓库里的构建器，
> 断言结果与页面嵌的 payload **逐值相等**（本机没有 `run.json` 时整份 skip）。
> 代价只有一条，写在第 7 节：新克隆不能单独重建这一页。
> **Why only `run.json` is left out.** One line of JSON, 92.1% of it coordinates that all
> change on every run — an incompressible 1.38 MB delta per rerun. Nothing loses its
> provenance: the tracked page embeds a superset of the same payload at identical JSON
> pointers, and `tests/test_payload_parity.py` rebuilds it from `run.json` with the tracked
> builder and asserts value-for-value equality (skipped when `run.json` is absent).

页面右栏的「下载 PDB / mmCIF」按钮直接从内联坐标生成文件，离线可用，
导出里继续带着落盘器那 5 条 `REMARK 999`，另加 3 条本页特有的（量化精度、标准文件
路径、设计与种子），共 8 条。
The page's export buttons build the files from the inlined coordinates, offline, and
carry the same disclosure into the exported file.

---

## 5. 结果 / Results

6 条设计 · 96 残基 · 请求 60 步 → 70 个积分区间 · 每条 **2.4–2.5 s**。
本次**没有**走 `--skip-train`：训练和采样在同一个进程里跑完，`run.vram_gb` 两栏都记作
**5.25 GB**。两栏相同不是巧合 —— 读的是 `torch.cuda.max_memory_reserved()`，而
`reset_peak_memory_stats()` 只把峰值计数器压回**当前已保留量**；缓存分配器不会把训练
申请到的 5.25 GB 还给驱动，所以采样那一栏是训练留下的**地板**，不是采样自己的需求。
对照得上：`benchmarks/reports/` 里那次**不训练**的采样基准，同样 96 残基 60 步，峰值只有
**0.273 GB**。采样真实需要的是那个数，不是 5.25。
Both VRAM figures read 5.25 GB because the reserved pool is sticky: resetting the peak
counter resets it to the CURRENT reservation, so sampling inherits training's floor. The
benchmark process, which never trains, measures 0.273 GB for the same sampling job.

| design | R<sub>g</sub> (nm) | R<sub>g</sub> 比值 | CA–CA (nm) | 冲突 | H % | E % |
|---|---|---|---|---|---|---|
| 01 | 1.41 | 1.13 | 0.360 | 16 | 8 | **22** |
| 02 | 1.28 | 1.03 | 0.348 | **11** | 8 | 8 |
| 03 | 1.21 | **0.97** | 0.391 | 18 | **19** | 15 |
| 04 | 1.24 | **0.99** | 0.381 | 14 | 9 | **22** |
| 05 | 1.24 | **0.99** | 0.373 | 46 | 5 | 21 |
| 06 | 1.37 | 1.10 | 0.380 | 18 | 0 | 12 |
| **均值** | 1.29 | **1.04** | **0.372** | 20.5 | 8 | 17 |

---

## 6. 验证 / Validation

**参考分布不是 PDB，是模型自己的训练分布** —— 从 `synthetic.sample_backbone` 另抽
64 条 96 残基的链算出 p05/p50/p95。问的问题因此是最诚实的那个：
**采出来的链，离它被教的那条分布有多远？**
The reference is the model's OWN training distribution, so the question is the honest
one: how far is the sample from what it was taught?

阈值是**本仓库自己的验收线**，不是 wwPDB / MolProbity 标准 —— 那些标准需要全原子坐标。
These thresholds are this repo's own bars, not wwPDB / MolProbity standards.

| 判据 | 阈值 | 训练分布 p50 | 6 条设计 | 结果 |
|---|---|---|---|---|
| 键长合格率（0.380 ±2 %） | ≥ 95 % | **100 %** | 4.2 – 17.9 % | ✗ 全失败 |
| 断链（> 1.5×0.38 nm） | = 0 | **0** | 1 – 12 | ✗ 全失败 |
| 冲突率 / 1000 CA | ≤ 10 | **0** | 115 – 479 | ✗ 全失败 |
| 最近非键接触 | ≥ 0.32 nm | **0.397** | 0.040 – 0.168 | ✗ 全失败 |
| **右手比例** | ≥ 0.80 | **0.887** | 0.41 – 0.67 | ✗ 全失败 |
| 紧致度 R<sub>g</sub> 比值 | 0.85 – 1.15 | **0.966** | 0.97 – 1.13 | ✓ 全通过 |

**总计 6 / 36 通过（17 %）。唯一过关的是紧致度。**

### 三件以前看不见的事 / three things that were invisible before

1. **模型是外消旋的。** 右手比例 0.500（均值）≈ 抛硬币，训练分布中位数是 0.887。
   损失函数里**没有任何手性项**，所以模型学到的是一个无手性的近似。
   这件事此前完全测不出来，因为**键长、R<sub>g</sub>、冲突数在镜像下全部不变** ——
   一条左手链会以满分通过改造前的质量条。
   The loss has no chiral term and every other metric is mirror-invariant, so a
   left-handed chain used to score perfectly.
2. **链是断的。** 平均键长 0.372 nm 看起来只差 2 %，但每条链有 1–12 根键超过
   1.5 × 0.38 nm。均值把分类失败（断链）藏在了精度问题后面。
3. **冲突是灾难性的，不是边缘的。** 最近非键接触 0.040 nm —— 两个 CA 几乎重合，
   而训练分布是 0.397 nm。那条链（design_05）同时也是冲突最多的一条，46 处；
   但只看计数仍然看不出严重程度，要看最近接触距离才看得出是**原子级重叠**。

### 未检验 / not checked

专业验证报告会列出自己**没查**什么。以下四项由 CA-only 坐标在原理上排除，
**声明为范围外，而不是用近似值冒充**：

| 项 | 为什么做不了 |
|---|---|
| Ramachandran φ/ψ | 需要 N / CA / C 全原子主链 |
| MolProbity clashscore | 定义在含氢全原子上（范德华重叠 ≥ 0.4 Å） |
| designability / scRMSD | 需要 ProteinMPNN → ESMFold 回折；本页离线、无权重 |
| DSSP 二级结构 | DSSP 依赖氢键；本页用 `geometry.assign_secondary_structure`（虚拟键角 τ 窗口） |

---

## 7. 复现 / Reproduce

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py --preset laptop --designs 6 --length 96 --steps 60 --record-every 2 --train-steps 1500 --batch-size 16 --samples 2048 --seed 42
```

只重新采样、复用已有权重（⚠️ 原先这里写「约 48 s」—— **没有任何产物记过这个时间**：
`run.json` 的 `/run/sampling` 只有步数和 recycle 统计，没有墙钟字段，`history.json` 记的
285.7 s 是训练的。所以那是一次观察，不是可核对的测量 / observed once, never recorded）：

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py --skip-train --steps 240 --record-every 6
```

只重建页面（复用 `outputs/run.json`）：

```powershell
python scripts/build_viz.py
```

> ⚠️ **上面三条里，新克隆只跑得了第一条。** 另外两条各缺一份不入库的产物：
>
> | 命令 | 新克隆 | 缺什么 |
> |---|---|---|
> | 完整重跑（训练+采样+构建） | ✅ 跑得了 | —— |
> | `--skip-train` 只重新采样 | ❌ | `outputs/checkpoint/{transformer,autoencoder}.pt`（100,741,513 + 65,789,335 B = 159 MiB，被 `.gitignore` 挡着）。`run_demo.py` 会走到 `load(out_dir / "checkpoint", cfg)` 然后抛**未捕获的文件缺失错误** |
> | `build_viz.py` 只重建页面 | ❌ | `outputs/run.json`。这条**失败得干净**：`exit 2` 并提示先跑 `run_demo.py`，不崩、不写半成品 |
>
> **而且你本来两条都不需要跑** —— `viz/denovo_design/index.html` 已经入库，克隆下来双击
> 就是完整的那一页。这两条是给「改了模板或构建器、要重新出页面」的人用的。
> ⚠️ **Only the first of the three runs on a fresh clone.** `--skip-train` needs the two
> checkpoints (159 MiB, git-ignored) and dies with an uncaught missing-file error;
> `build_viz.py` needs `outputs/run.json` and fails cleanly with exit 2. Neither is needed:
> the page itself is tracked and complete.

**`rfd4lab` 自己的采样器**是逐位可复现的：同一份 `laptop()` checkpoint + 同一组 seed，
两次独立运行给出逐位相同的 6 条设计（已实测）。
rfd4lab's own sampler is bit-reproducible given its checkpoint and the seeds.

> ⚠️ **这句话只管 `rfd4lab`，不要推广到官方 435M 模型 —— 后者在同一台机器上不是逐位
> 可复现的。** 实测：`monomer-short`，同样的 seed 42、同样的配置、同一份官方权重，
> 两次独立运行写出的 `.cif` **大小一模一样（150,825 B）而 sha256 不同**。
> 这正好说明**「大小相同」从来不是「内容相同」的证据** —— 只比体积就会把这两次读成同一个
> 结果。官方模型那一侧的全部实测见
> [`outputs/official_435m/single_gpu_feasibility.json`](../outputs/official_435m/single_gpu_feasibility.json)。
> ⚠️ **This covers rfd4lab only.** The official 435M is NOT bit-reproducible here: the same
> seed, config and weights gave two `.cif` files of identical size (150,825 B) with
> different sha256. Equal size is never evidence of equal content.

---

## 8. 页面怎么读 / How to read the page

| 区域 | 看什么 |
|---|---|
| 头部 | 成熟度标签（**复现 · 非官方权重**）、方法署名、硬件、训练步数 |
| 左栏 · 验证 | 每条判据的实测值 · PASS/FAIL · 相对训练分布的位置（灰带 = p05–p95，白刻度 = 中位数，黄线 = 阈值，圆点 = 本设计） |
| 左栏 · 未检验 | 本页**没有**检查的四项，以及原因 |
| 中栏 | 3D cartoon（缎带/箭头/管）、二级结构条、t = 0 → 1 的去噪轨迹、三张带单位的曲线 |
| 右栏 · 本次运行 | 输入 · 采样预算（并排显示 Diffusers 移植版与托管服务两套默认）· 权重文件 · 结构产物 · 复现命令 |
| 右栏 · **等价请求** | 本次运行照官方 `DesignRequest` 的字段名写出来；`input` 与 `recycle_strategy` **空着并说明**，不编 |
| 右栏 · 接触图 | 对角线外的亮块 = 三级接触 |
| 右栏 · **官方模型** | RFD4-Proteina 1.1.0 的版本 · 许可 · 长度上限 · recycle 三档；官方 7 个任务只点亮 `generation` |
| 右栏 · **参数量** | 两份权重产物各自精确却差 **21,609**，并排显示，不合成一个数 |

---

## 9. 诚实边界 / Honest boundaries

- 这些设计应读作**「几何上像蛋白」**，而且按上面的验证表，**连这一点都只做到了一部分**。
  不是可折叠的真实蛋白。
- 模型在**声明过的合成分布**上从零训了**不到 5 分钟**（285.7 s），学到的是几何先验，
  不是进化约束下的真实结构分布。
- 上游公布的**架构与训练目标**是复现对象；**权重、训练数据、逐步 recycle 表**都不是。
  逐条核对见 [`reproduction_notes.md`](reproduction_notes.md)。
- 页面上的基准数字是 `laptop()` 规模在本机的测量值，**不能**外推到官方 435 M 模型。

---

## 相关文档 / See also

| 文件 | 内容 |
|---|---|
| [`results.md`](results.md) | 全部实测数字、四个 bug 的根因与修法、步数消融、GPU 基准 |
| [`method.md`](method.md) | 流匹配时间约定的推导、两条模态、调度器、架构图 |
| [`reproduction_notes.md`](reproduction_notes.md) | 逐条核对：精确复现 / 结构复现 / 重构 / 未复现 |
| [`laptop_16gb.md`](laptop_16gb.md) | 官方模型在 16 GB 笔记本上的运行手册 |
| [`../DEMO.md`](../DEMO.md) | 在线链接与页面交互说明 |
