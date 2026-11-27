# `rfd4lab` 包 / package

两层，目的不同。工具箱层只依赖标准库，模型层依赖 torch + numpy。
Two layers: the toolbox is stdlib-only, the model layer needs torch + numpy.

## 工具箱层 / toolbox — 移植官方 CLI 驱动

| 文件 | 作用 |
|---|---|
| `constants.py` | **上游事实的唯一来源**。每个数字都注明在哪里核实的（官方 config / safetensors 头 / 源码 / 文档）。改这里，不要在别处复制。 |
| `console.py` | 双语输出辅助。**在导入时把 stdout 切到 UTF-8** —— Windows 控制台默认 cp1252，第一个中文字符就会抛 `UnicodeEncodeError` 把程序打断。 |
| `doctor.py` | 环境自检。跨平台：Windows 上报"用 WSL2"，并额外说明本仓库的复现不受影响。 |
| `selfcheck.py` | **端到端自检**：本仓库在**你这个解释器**下能不能跑，六层逐层验。和 `doctor.py` 问的不是一件事 —— `doctor` 问的是能不能跑**官方** RFD4-Proteina。缺可选依赖记成**跳过**而不是失败，所以没装 torch 也退出 0。 |
| `install.py` | 打印官方安装步骤（含 CUDA 12/13 的区别）。只打印，不执行。 |
| `spec.py` | 选择器语法 + 三种 YAML 条件规格模板。`sel()` 是 4 段 `<chain>/<res_name>/<res_id>/<atom_name>`，写错段=零匹配且不报错，所以语法集中在这里。 |
| `native_cli.py` | `rfd4-generate` / `rfd4-train` 命令构造。**纯函数**，返回 `list[str]`，所以没有 GPU 也能单测。唯一的 subprocess 调用点是 `run()`。 |
| `diffusers_cli.py` | Diffusers 路径：离线模型剖析、定位官方训练脚本、构造 16 GB 预设命令。 |
| `dataset.py` | 自定义数据集脚手架：1 个 parquet + 3 个 YAML。pandas **惰性导入**，没装也不影响其余功能。 |
| `cli.py` / `__main__.py` | `python -m rfd4lab <cmd>`。每个子命令惰性导入，`doctor` 不会因为没装 torch 而失败。 |

## 模型层 / model — 参考实现

| 文件 | 作用 |
|---|---|
| `config.py` | `tiny()`（CPU 测试）· `laptop()`（16 GB GPU 真跑）· `official()`（官方形状，无权重） |
| `scheduler.py` | 双模态 flow-matching 调度器。时间约定由官方损失**推导**；公式本身是重构，逐条标注。 |
| `attention.py` | pair-bias attention。模块路径与上游逐字一致（`transformer_layers.{N}.mhba.mha.to_q`），LoRA 测试依赖它。 |
| `transformer.py` | `RFD4ProteinaTransformer`，输出两条模态的速度场。 |
| `autoencoder.py` | `RFD4ProteinaAutoencoder`。维度与 transformer **不同**（`dim_cond=128` vs `256`），共用常量是 bug。 |
| `lora.py` | LoRA + 复刻并**拆除**上游的静默无操作陷阱：零匹配时直接抛错。 |
| `losses.py` | 官方 flow-matching 目标函数，逐字对应。 |
| `geometry.py` | 主链几何：键长、R<sub>g</sub>、接触图、冲突、二级结构（仅用 CA，不是 DSSP）。 |
| `synthetic.py` | 训练分布：合成理想几何主链 + 球状堆积 + 立体弛豫。 |
| `sampler.py` | `t: 0 → 1` 采样，记录完整轨迹供可视化。 |
| `train.py` | 两阶段：AE 重建预训练 → **冻结** → 双模态 flow matching。 |
| `io_struct.py` | CA-only PDB / mmCIF / 轨迹 JSON。写出时 nm → Å。 |

## 单位约定 / Units

**模型内部一律纳米 (nm)，写 PDB/CIF 时转成埃 (Å)。** 这是最容易出的静默 bug，
所以每个涉及长度的签名都在参数名或 docstring 里写明单位。
