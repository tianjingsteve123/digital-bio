# 示例 / Examples

| 文件 | 需要什么 | 作用 |
|---|---|---|
| `01_toolbox_tour.py` | 只要 Python（无 GPU、无权重、不联网） | 工具箱导览：上游事实、选择器语法、命令构造、LoRA 目标名陷阱 |

```powershell
python examples/01_toolbox_tour.py
```

更大的东西不在这里：

| 想做什么 | 用什么 |
|---|---|
| ★ 真实 GPU 从头设计 + 可视化 | `wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py` |
| 真实 GPU 基准（p50/p95） | `wsl.exe -- bash scripts/wsl_gpu.sh benchmarks/bench_sampling.py` |
| 环境自检 | `python -m rfd4lab doctor` |
| 官方模型离线剖析 | `python -m rfd4lab inspect` |

在 Cursor 里：`Ctrl+Shift+P` → `Tasks: Run Task`，或按 `F5` 用 `.vscode/launch.json` 里的配置。
