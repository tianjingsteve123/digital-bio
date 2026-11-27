# 基准 / Benchmarks

| 文件 | 作用 |
|---|---|
| `bench_sampling.py` | 真实 GPU 基准：trunk 前向的长度×dtype 扫描 + 端到端采样墙钟 |
| `reports/` | 每次运行落盘一份 JSON（含硬件元数据与一行复现命令） |

## 纪律 / Discipline

严格遵守本项目的基准合同 —— 全文就在下面，**不依赖仓库外的任何文件**：

- 预热 ≥ 50 次 · 计时 ≥ 200 次
- 每次测量**窗口之外** `torch.cuda.synchronize()`
- 报告 **p50 和 p95**，不是平均值
- 硬件元数据：GPU 型号、算力、CUDA 版本、驱动版本、PyTorch 版本
- 基线与被测项使用**相同的** dtype / shape / layout
- 一行复现命令随报告落盘

端到端采样的重复次数**不足 200**（一次完整设计是 60 步 trunk 前向，跑 200 次要
几十分钟），所以它在报告里用 `strict_protocol: false` 明确标注为"墙钟时间"，
不冒充严格基准。

## 跑 / Run

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh benchmarks/bench_sampling.py
```

## 这些数字说明什么 / What they mean

它们是**本复现 `laptop()` 规模**在本机上的测量值。
它们**不能**用来推断官方 435M 模型的性能 —— 那是另一个规模的模型，
而且官方从未公布训练显存数字。

长度扫描直接检验上游反复强调的一点：pair 轨道是 **O(N²)**，
**设计长度**（而不是步数）决定峰值显存。
