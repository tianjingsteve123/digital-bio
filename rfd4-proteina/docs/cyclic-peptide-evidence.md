# 环肽的接触数增加了，活性也会提高吗？

[中英交互图](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0#cyclic-evidence) · [原始汇总数字](cyclic-summary.json) · [统计复算](../scripts/cyclic_summary.py) · [模型图解](model-explained.md)

在 Hugging Face 的一次 RFD4-Proteina 微调中，二硫键组的接触数中位数从 150.5 增至 262，同时闭环数从 12 个降至 6 个。单看第一个数字，很容易错过第二个。

**In brief.** In one public RFD4 LoRA run, all three groups gained median contacts and two lost closed rings. A separate case reported that three of six selected peptides outperformed a reference in an activity assay. The two sources share no identified samples. Neither establishes that an RL reward improved biological activity.

## 先弄清楚 3/6 的分母

一则匿名实验记录描述了一组含非天然氨基酸替换的环肽。研究者在筛选时参考了计算机辅助药物设计（CADD）的界面评分和分子动力学（MD）相关的结合自由能估计。据报告，最终送测的 6 条中，有 3 条生物活性高于参照环肽。

**50% 是送测样本中超过参照的比例。** 活性究竟提高了多少，另外 3 条是否与参照相当，现有记录都没有说明。缺少逐条读数、重复测量、未入选样本的结果和可比的对照组，也就无法核实评分与活性的相关性，或量化筛选带来的增益。

这里的 6 条与 [Demo 回放](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0) 中的 6 条轨迹来自不同记录。回放展示小型参考模型的去噪过程。没有证据表明这组送测样本来自 RFD4，或曾用强化学习（RL）训练模型。

## 同一份公开报告，两种结构指标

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

## 哪些公开研究回答了相近的问题？

| 公开记录 | 作者实际报告的终点 | 与这组实验的区别 |
|---|---|---|
| [Diffusers · RFD4-Proteina](https://github.com/huggingface/diffusers/blob/b41f85a31da535637d19cdaf9b6edc22bfd1785f/examples/rfd4_proteina/README.md#cyclic-peptide-check) | 接触与闭环，最贴近这里的模型和环肽任务 | 记录了 LoRA 微调，未报告 CADD 奖励驱动的 RL 或活性实验 |
| [Wang 等 · J. Med. Chem., 2025](https://pubmed.ncbi.nlm.nih.gov/40824037/) | 环肽强化学习研究，作者报告送测 9 条中有 4 条表现出较强结合及细胞活性 | 4/9 的判定条件与“超过参照肽”不同，两个比例不能直接比较 |
| [HighPlay · J. Med. Chem., 2025](https://pubmed.ncbi.nlm.nih.gov/40406858/) | 环肽强化学习研究，作者报告了微摩尔级的亲和力测量 | 结合亲和力和功能性生物活性回答不同的问题 |
| [Neopep · 2026 年预印本](https://doi.org/10.64898/2026.10.22.760799) | 含非天然氨基酸的肽结构预测，作者用与参考结构的偏差评估结果 | 结构偏差变小无法证明活性提高 |
| [Novo Nordisk · CycPepBenchmark](https://github.com/novonordisk-research/CycPepBenchmark) | 公开的环肽构象预测与排序基准，包含参考结构和预测偏差 | 可以核对几何评估的含义，未给出这 6 条的活性数据 |

**CADD 评分能否用作 RL 奖励？** 从机器学习的角度说，计算分数可以充当代理奖励。已有候选的排序只改变哪些结果被选中，强化学习则让奖励影响模型行为。LoRA 描述参数更新的方式，单凭 LoRA 这个名称无法判断训练时是否使用了奖励。即使代理分数上升，也还缺少一个独立结论，即相对参照的实验活性是否改善。上述资料没有验证这一整项主张。

## 复算范围

在 `rfd4-proteina/` 下运行 `python3 scripts/cyclic_summary.py`，只读取 [两份汇总记录](cyclic-summary.json)。不联网，无需模型权重或 GPU。输出顺序为送测样本占比，以及各组的中位数差、闭环率百分点变化和失去闭环的数量范围。范围计算有[小样本穷举测试](../tests/test_cyclic_summary.py)。

这份复算没有重跑模型、模拟或湿实验。匿名观察由项目作者提供，未独立核验。公开结果按所链接版本摘录，文献比较以作者报告的终点为准。
