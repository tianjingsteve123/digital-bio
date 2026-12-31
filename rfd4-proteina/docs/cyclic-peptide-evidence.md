# 环肽设计笔记 · 本轮的 CADD 筛选与下一轮的 SARP 计划

[中英交互图](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0#cyclic-evidence) · [汇总数字](cyclic-summary.json) · [统计复算](../scripts/cyclic_summary.py) · [模型图解](model-explained.md)

## 这次送测的 6 条环肽，有 3 条活性高于参照肽

这轮环肽设计主要靠计算机辅助药物设计（CADD），AI 模型只起了辅助作用。我们研究了含非天然氨基酸替换的环肽。筛选时，我们参考了界面评分和分子动力学（MD）估算的结合自由能。

**3/6 是送测样本中生物活性高于参照环肽的比例。** 这份汇总没有逐条活性读数、重复测量或未入选样本的结果，因此看不出活性提高了多少，也无法据此估计 CADD 评分对活性的预测能力。这里的 6 条环肽和 [Demo 回放](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0)中的 6 条轨迹来自不同的研究。

**This round.** We relied mainly on CADD, with limited help from AI models. Three of the six cyclic peptides we tested showed higher activity than the reference peptide. The six trajectories in the replay come from a separate study.

## 下一轮想试试 SARP

我们计划尝试 Li 等人提出的 SARP 框架，把本轮摸索出的 CADD 评分作为强化学习（RL）的奖励信号。我们想知道，模型得到更高的计算评分时，候选环肽在实验中是否也会表现得更好。这个问题还没有实验结果。

**Next round.** We plan to try SARP with our CADD scores as reinforcement learning rewards. Whether higher scores translate into higher activity in the assay remains an open question.

**方法出处** · Yanjing Li, Shayaan Uddin, Kieran Didi et al. [*Online Search-Augmented Reinforcement Post-Training for All-Atom Protein Design*](https://arxiv.org/abs/2612.33788v1). arXiv:2612.33788v1，2026 年 12 月 21 日，预印本。SARP 是 Search-Augmented Reinforcement Post-Training 的缩写。论文中的研究与上面这 6 条环肽的实验相互独立。

## 独立的公开研究 · Diffusers 的 RFD4 结构评估

二硫键组的接触数中位数从 150.5 增至 262，闭环数却从 12 个降至 6 个。这两项指标都描述结构，无法据此判断环肽的生物活性。

[Diffusers 的原始记录](https://github.com/huggingface/diffusers/blob/b41f85a31da535637d19cdaf9b6edc22bfd1785f/examples/rfd4_proteina/README.md#cyclic-peptide-check)描述了一次 LoRA 微调。作者冻结了自编码器，只更新去噪网络中的适配器。测试仅涉及一个未参与微调的靶点 PD-1，每种环化方式前后使用相同的 16 个随机种子。

| 环化方式 | 接触数中位数，前 → 后 | 中位数之差 | 闭环数，前 → 后 | 闭环率变化 | 从闭合变为未闭合的可能数量 |
|---|---:|---:|---:|---:|---:|
| 首尾相连 | 187.5 → 229.5 | +42 | 16/16 → 16/16 | 0 个百分点 | 0 |
| 二硫键 | 150.5 → 262 | +111.5 | 12/16 → 6/16 | −37.5 个百分点 | 6–10 |
| 异肽键 | 160.5 → 220 | +59.5 | 5/16 → 1/16 | −25 个百分点 | 4–5 |

接触数统计距离在 5 Å 以内的重原子对。中位数可以有小数。两次中位数相减，得不到每个样本变化量的中位数。仅凭这张表也看不出接触数增加与未闭环是否发生在同一条样本上。

### 净少 6 个，为什么最多有 10 个失去闭环？

二硫键组的闭环率从 75% 降到 37.5%，相差 37.5 个百分点。若后来的 6 个闭环全部来自原来的 12 个，恰有 6 个失去闭环。若原先未闭环的 4 个后来全部闭合，就只剩 2 个始终闭合，原来的 12 个中会有 10 个失去闭环。

一般地，同一组 $n$ 个样本，前后分别有 $a$ 和 $b$ 个闭合。失去闭环的数量 $L$ 满足

$$\max(0,a-b) \le L \le \min(a,n-b).$$

这是汇总计数允许的取值范围。确定实际数目需要逐个种子的配对记录。这里没有估计统计显著性，也没有把同一次运行当作多次独立实验。

## 工具参考 · NVIDIA BioNeMo Agent Toolkit

[NVIDIA 的技能目录](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/tree/main/skills/bionemo-agent-toolkit/skills)把 RFD4-Proteina 的开放模型和 NIM 托管服务分开列出。按[本次查阅的版本](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/1798daf62dab6a8187c033bcd9564f9c7759e366/README.md#L182-L194)，开放模型有 9 项技能，各有配套评测。这里的评测关注智能体使用工具的表现。上文的 3/6 来自我们自己的环肽活性实验。

**Tool reference.** NVIDIA lists nine open-model skills for RFD4-Proteina separately from its hosted NIM service. The toolkit evaluations assess how agents use the tools. The activity results come from our own assays.

## 哪些公开研究回答了相近的问题？

| 公开记录 | 作者实际报告的终点 | 与这组实验的区别 |
|---|---|---|
| [Diffusers · RFD4-Proteina](https://github.com/huggingface/diffusers/blob/b41f85a31da535637d19cdaf9b6edc22bfd1785f/examples/rfd4_proteina/README.md#cyclic-peptide-check) | 接触与闭环，最贴近这里的模型和环肽任务 | 记录了 LoRA 微调，未报告 CADD 奖励驱动的 RL 或活性实验 |
| [Wang 等 · J. Med. Chem., 2025](https://pubmed.ncbi.nlm.nih.gov/40824037/) | 环肽强化学习研究，作者报告送测 9 条中有 4 条表现出较强结合及细胞活性 | 4/9 的判定条件与“超过参照肽”不同，两个比例不能直接比较 |
| [HighPlay · J. Med. Chem., 2025](https://pubmed.ncbi.nlm.nih.gov/40406858/) | 环肽强化学习研究，作者报告了微摩尔级的亲和力测量 | 结合亲和力和功能性生物活性回答不同的问题 |
| [Neopep · 2026 年预印本](https://doi.org/10.64898/2026.10.22.760799) | 含非天然氨基酸的肽结构预测，作者用与参考结构的偏差评估结果 | 结构偏差变小无法证明活性提高 |
| [Novo Nordisk · CycPepBenchmark](https://github.com/novonordisk-research/CycPepBenchmark) | 公开的环肽构象预测与排序基准，包含参考结构和预测偏差 | 可以核对几何评估的含义，未给出这 6 条的活性数据 |

## 复算范围

在 `rfd4-proteina/` 下运行 `python3 scripts/cyclic_summary.py`，只读取 [两份汇总记录](cyclic-summary.json)。不联网，无需模型权重或 GPU。输出顺序为送测样本占比，以及各组的中位数差、闭环率百分点变化和失去闭环的数量范围。范围计算有[小样本穷举测试](../tests/test_cyclic_summary.py)。

这份复算没有重跑模型、模拟或湿实验。3/6 来自我们这轮的实验记录，尚未经独立核验。公开结果按所链接版本摘录，文献比较以作者报告的终点为准。
