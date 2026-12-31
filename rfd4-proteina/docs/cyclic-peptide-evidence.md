# 环肽筛选与生物活性评估

[中英交互图](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0#cyclic-evidence) · [汇总数据](cyclic-summary.json) · [统计复算](../scripts/cyclic_summary.py) · [模型图解](model-explained.md)

## 本轮研究 · CADD 筛选与活性测定

**6 条受测环肽中，3 条的生物活性高于参照肽。** 本轮研究的对象为含非天然氨基酸替换的环肽。设计以计算机辅助药物设计（CADD）为主，AI 模型仅起辅助作用。筛选依据包括界面评分和分子动力学（MD）模拟估算的结合自由能。

3/6 仅描述这组受测样本。汇总数据未列出各条环肽的活性测量值、重复测量结果及未入选样本的实验结果，因此无法估计活性提高的幅度，也无法判断 CADD 评分对生物活性的预测能力。[三维回放](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0)中的 6 条轨迹来自另一项研究。

**Assay results.** Three of the six cyclic peptides tested showed higher biological activity than the reference peptide. The study relied primarily on computer-aided drug design (CADD). AI models played a limited role. The summary lacks individual measurements and replicate data. The six trajectories in the 3D replay come from a separate study.

## 下一轮研究计划 · SARP

下一轮研究拟采用 Li 等人提出的 SARP 框架，以本轮建立的 CADD 评分作为强化学习（RL）的奖励信号。计算评分与实测生物活性是否同步提高，尚待实验验证。

**Proposed study.** In the proposed application of SARP, the current CADD scores would serve as rewards for reinforcement learning. Whether higher scores correspond to higher activity in the assay remains untested.

**方法出处** · Yanjing Li, Shayaan Uddin, Kieran Didi et al. [*Online Search-Augmented Reinforcement Post-Training for All-Atom Protein Design*](https://arxiv.org/abs/2612.33788v1). arXiv:2612.33788v1，2026 年 12 月 21 日，预印本。SARP 是 Search-Augmented Reinforcement Post-Training 的缩写。本轮 6 条环肽的活性数据来自独立实验。

## 公开研究 · Diffusers 的 RFD4 结构评估

在二硫键组，微调后接触数中位数由 150.5 增至 262，闭环数由 12 个降至 6 个。两项指标均为结构指标，无法据此判断环肽的生物活性。

[Diffusers 的原始记录](https://github.com/huggingface/diffusers/blob/b41f85a31da535637d19cdaf9b6edc22bfd1785f/examples/rfd4_proteina/README.md#cyclic-peptide-check)描述了一次 LoRA 微调。作者冻结了自编码器，只更新去噪网络中的适配器。测试仅涉及一个未参与微调的靶点 PD-1，每种环化方式前后使用相同的 16 个随机种子。

| 环化方式 | 接触数中位数，前 → 后 | 中位数之差 | 闭环数，前 → 后 | 闭环率变化 | 从闭合变为未闭合的可能数量 |
|---|---:|---:|---:|---:|---:|
| 首尾相连 | 187.5 → 229.5 | +42 | 16/16 → 16/16 | 0 个百分点 | 0 |
| 二硫键 | 150.5 → 262 | +111.5 | 12/16 → 6/16 | −37.5 个百分点 | 6–10 |
| 异肽键 | 160.5 → 220 | +59.5 | 5/16 → 1/16 | −25 个百分点 | 4–5 |

接触数指相距 5 Å 以内的重原子对数。每组有 16 个观测值，排序后取第 8 和第 9 个值的平均数作为中位数，因此结果可能包含小数。表中列出的是微调前后两组中位数之差，该数值未必等于各样本变化量的中位数。判断接触数增加与闭环失败是否发生在同一样本上，需要逐样本的配对数据。

### 二硫键组失去闭环的样本数范围

二硫键组的闭环率由 75% 降至 37.5%，降幅为 37.5 个百分点。闭环数净减少 6 个。根据汇总数据，失去闭环的样本数为 **6 至 10 个**。

- **下限为 6 个。** 若微调后闭环的 6 个样本在微调前均已闭环，则原有 12 个闭环样本中有 6 个失去闭环。
- **上限为 10 个。** 若微调前未闭环的 4 个样本在微调后全部闭环，则仅有 2 个样本始终闭环，原有 12 个闭环样本中有 10 个失去闭环。

对同一组 $n$ 个样本，设微调前后闭环的样本数分别为 $a$ 和 $b$，失去闭环的样本数 $L$ 满足

$$\max(0,a-b) \le L \le \min(a,n-b).$$

这一范围由汇总计数确定。实际数量取决于各随机种子对应的配对记录。分析未将同一次运行视为多次独立实验，也未估计统计显著性。

## 工具参考 · NVIDIA BioNeMo Agent Toolkit

[NVIDIA 官方技能目录](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/tree/main/skills/bionemo-agent-toolkit/skills)分别列出 RFD4-Proteina 开放模型与 NIM 托管服务。[本次查阅的版本](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/1798daf62dab6a8187c033bcd9564f9c7759e366/README.md#L182-L194)收录了 9 项 RFD4-Proteina 开放模型技能，每项均附评测数据集。评测对象为智能体使用工具的表现。本文报告的 3/6 来自本轮环肽活性测定。

**Tool reference.** NVIDIA lists nine open-model skills for RFD4-Proteina separately from its hosted NIM service. The toolkit evaluations assess how agents use the tools. The 3/6 result comes from the cyclic peptide assay described above.

## 相关研究与评价终点

| 公开记录 | 研究终点 | 与本轮活性测定的可比性 |
|---|---|---|
| [Diffusers · RFD4-Proteina](https://github.com/huggingface/diffusers/blob/b41f85a31da535637d19cdaf9b6edc22bfd1785f/examples/rfd4_proteina/README.md#cyclic-peptide-check) | RFD4 环肽的接触数与闭环数 | 记录了 LoRA 微调，未报告 CADD 奖励驱动的 RL 或活性实验 |
| [Wang 等 · J. Med. Chem., 2025](https://pubmed.ncbi.nlm.nih.gov/40824037/) | 该强化学习研究报告，9 条受测环肽中有 4 条表现出较强的结合能力和细胞活性 | 4/9 的判定条件与“超过参照肽”不同，两个比例不能直接比较 |
| [HighPlay · J. Med. Chem., 2025](https://pubmed.ncbi.nlm.nih.gov/40406858/) | 环肽强化学习研究报告了微摩尔级亲和力 | 结合亲和力与功能活性属于不同的评价终点 |
| [Neopep · 2026 年预印本](https://doi.org/10.64898/2026.10.22.760799) | 含非天然氨基酸的肽结构预测，作者用与参考结构的偏差评估结果 | 结构偏差减小本身不足以证明活性提高 |
| [Novo Nordisk · CycPepBenchmark](https://github.com/novonordisk-research/CycPepBenchmark) | 公开的环肽构象预测与排序基准，包含参考结构和预测偏差 | 用于解释几何指标，未提供本轮 6 条环肽的活性数据 |

## 复算范围

在 `rfd4-proteina/` 下运行 `python3 scripts/cyclic_summary.py`。脚本仅读取[两份汇总记录](cyclic-summary.json)，可离线运行，无需模型权重或 GPU。输出依次为受测样本中活性高于参照肽的比例、各组接触数中位数之差、闭环率的百分点变化及失去闭环的样本数范围。范围计算另有[小样本穷举测试](../tests/test_cyclic_summary.py)。

复算仅涉及汇总统计，未重复模型推理、分子模拟或活性实验。本轮活性测定结果（3/6）尚未经独立核验。公开数据引用自所列版本，文献比较以各研究报告的终点为准。
