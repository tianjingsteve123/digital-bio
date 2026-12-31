# 文档 / Docs

| 文件 | 内容 |
|---|---|
| [model-explained.md](model-explained.md) | **模型计算图** · 张量形状、运算量、循环计数、镜像几何与梯度路径 · [15 页 PDF](rfd4-proteina-explained.pdf) |
| [cyclic-peptide-evidence.md](cyclic-peptide-evidence.md) | 本轮 CADD 筛选结果、下一轮 SARP 研究计划及公开结构数据的[统计复算](../scripts/cyclic_summary.py) |
| `demo_summary.md` | ★ **从这里开始** —— 一页纸讲完 demo：输入 · 权重 · 产物 · 结果 · 验证判决（6/36 通过）· 复现命令 · 诚实边界 |
| `method.md` | 流匹配时间约定的**推导**（从官方损失函数反推）、两条模态、调度器、架构图、LoRA 的两套目标名陷阱 |
| `laptop_16gb.md` | **官方模型**在 16 GB 笔记本 GPU 上的运行手册：推理/训练旋钮、OOM 决策顺序、自定义数据集格式、排查速查表 |
| `results.md` | ★ 一次**真实 GPU 运行**的全部数字：模型规模、训练、6 个设计的几何打分、基准全表，以及路上修掉的四个 bug |
| `reproduction_notes.md` | 逐条核对表：什么是精确复现的、什么是结构复现的、什么是重构、什么没有复现 |

下载仓库后，用浏览器打开[交互实验](../viz/model_explainer/index.html#tensor-cost)，点选输出矩阵里的格子，查看点积的每一项。
图解和 PDF 共用同一份正文，重建步骤见[排版说明](pdf-source/README.md)。

核对运行结果的顺序 / reading order for measured results: `demo_summary.md`（一页纸看懂这个 demo）→
`results.md`（全部实测数字与四个 bug）→ `method.md`（怎么来的）→
`reproduction_notes.md`（哪些是真的复现）→ `laptop_16gb.md`（官方模型怎么跑）。
