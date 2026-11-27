# 16 GB 笔记本 GPU 运行手册 / The 16 GB laptop runbook

把官方 RFD4-Proteina 跑在**一块 16 GB Ada 笔记本 GPU**上（RTX 5000 Ada
Generation Laptop, sm_89）所需要的全部旋钮，以及每个旋钮**为什么**有效。

Every knob needed to run the official RFD4-Proteina on a single 16 GB Ada laptop
GPU — and why each one works.

> 本页讲的是**官方模型**。本仓库的复现（`rfd4lab`）是另一回事，见
> [`reproduction_notes.md`](reproduction_notes.md)。
>
> This page is about the **official** model. This repository's reproduction is a
> separate thing.

---

## 0. 平台硬性要求 / Hard platform requirement

RFD4-Proteina 官方**只支持 Linux x86_64 + NVIDIA GPU，Python 3.12**。

| 你的机器 / your machine | 怎么办 / what to do |
|---|---|
| Linux x86_64 + NVIDIA | ✅ 直接跑 / just run it |
| Windows + NVIDIA | ✅ 用 **WSL2 (Ubuntu)**；驱动装在 **Windows 侧**，不要装进 WSL |
| macOS（Intel / Apple Silicon） | ❌ 跑不了，需要一台 Linux 机器或远程服务器 |

先跑自检（任何机器上都能跑，只依赖标准库）：
Preflight first — stdlib only, safe to run anywhere:

```bash
python -m rfd4lab doctor
```

这台 WSL2 上的实测：驱动报告支持 CUDA 13，但 `torch 2.14.1+cu132` 在
`torch.cuda.is_available()` 里执行 `cuInit` 时会 `free(): invalid pointer` 并 abort。
同一块 RTX 5000 Ada 上，`torch 2.14.1+cu126` 可以做一次真实的 CUDA 加法。
因此官方环境用 CUDA 12 配置，而不是 `make setup` 默认的 CUDA 13：

Measured on this WSL2 host: the driver advertises CUDA 13, and
`torch 2.14.1+cu132` aborts inside `cuInit`. `torch 2.14.1+cu126` runs a real
CUDA kernel on the same RTX 5000 Ada, so the working install is the CUDA 12
profile rather than `make setup`'s CUDA 13 default.

```bash
# 已装好的环境 / the environment that ran
# $HOME/src/RFD4-Proteina/.venv   Python 3.12.3   torch 2.14.1+cu126
wsl.exe -- bash scripts/run_official_435m.sh
```

---

## 1. 推理：很宽裕 / Inference: comfortable

官方实测（BF16，60 步）/ official measurements:

| token 数 / tokens | 峰值显存 / peak VRAM |
|---|---|
| 250 | ≈ 1.4 GB |
| 1024 | ≈ 8.6 GB |

官方原话：「1024-token 设计也能装进 16 GB」。
Officially: a 1024-token design fits in 16 GB.

| 旋钮 / knob | 值 / value | 为什么 / why |
|---|---|---|
| `batch_size` | `1` | 峰值随 batch 近似线性 / peak scales ~linearly with batch |
| `compile_lengths` | `null` | 跳过 torch.compile 预热，避开编译期显存尖峰 |
| `precision` | `bf16-mixed` | Ada (sm_89) 原生支持 bf16 / native on Ada |
| `recycle_strategy` | `thinking_low` | 120 次 trunk 前向，而非默认 180 / 最高 300 |
| `~metrics` | — | 跳过打分，免装 AlphaFold2 / OpenFold3 容器 |

```bash
python -m rfd4lab spec monomer --length 100 -o specs/monomer.yaml
python -m rfd4lab infer --inputs specs/monomer.yaml --out runs/monomer -n 2
```

### ⚠️ 推理 OOM 只有一个办法：缩短设计长度

pair track 是 **O(N²)**，**长度**决定峰值。

`--recycle` 和 `--steps` 只影响**耗时**，**不影响峰值** —— 它们是顺序执行的
多次前向，每次的激活值算完就释放了。

The pair track is O(N²) and **length** sets the peak. `--recycle` and `--steps`
change runtime only: they are sequential passes whose activations are freed
in between.

---

## 2. 训练 / 微调：靠 LoRA + 小 token 维度

### ⚠️ 官方**没有**公布训练显存数字

下面是基于架构的保守配置。第一次跑请盯着 `nvidia-smi`。任何声称知道官方
训练显存数字的说法（包括本文件）都应该被当作估算，不是实测。

No official training-VRAM figures exist. What follows is an
architecture-based conservative configuration, not a measurement.

| 旋钮 / knob | 官方默认 | 本工具 | 为什么 / why |
|---|---|---|---|
| `lora.r` | `null`（全量） | **8** | 可训练参数 ~160M → 百万级，优化器状态几乎为零 |
| `collate_fn.fixed_dimensions.I` | 256 | **128** | ★ **唯一真正有效的显存旋钮** |
| `nn.attention_type` | `null` | **torch** | ★ **LoRA 的硬性前提**，见 §2.2 |
| `dataloaders.batch_size` | 4 | **1** | |
| `+single` | — | **true** | 单卡，不起 SLURM / DDP。笔记本必须加 |
| `nn.use_torch_compile` | — | **false** | 避开编译期显存尖峰 |
| `precision` | — | `bf16-mixed` | Ada 原生 |
| `log.log_wandb` | — | **false** | 否则要求登录 |

```bash
python -m rfd4lab finetune --smoke --crop 128 --lora-r 8 --print-only
```

### 2.1 ★ 要调的是 `fixed_dimensions.I`，不是 `crop_size`

`configs/datasets/train/pipeline_defaults.yaml` 里写着：

```yaml
crop_size: ${oc.select:dataloaders.train.dataloader_params.collate_fn.fixed_dimensions.I, 256}
```

`crop_size` 是**从 `I` 派生出来的**。只改 `crop_size`：

- collate 仍会把每个 batch 补齐回 `I=256`，显存一点都省不下来；
- 还破坏了「两者不能不一致」这个不变量。

改 `I` 会把 `crop_size` 一起带下去。

`crop_size` DERIVES from `I`. Lowering `crop_size` alone still lets collate pad
every batch back up to 256 — no memory saved, and the invariant broken.

> 开启 `torch.compile` 时 `I` 需要 **16 对齐**
> （`local_transformer` 会直接报错）。本工具默认关了 compile，所以是建议而非强制。

### 2.2 ★ `nn.attention_type=torch` 不是省显存选项，是 LoRA 的前提

`rfproteina/utils/lora.py` 里有显式检查，不是 `torch` 就直接抛错：
融合的 cuequivariance attention 会**绕过 adapter 的 forward**，
LoRA 根本不参与计算。官方发布的 LoRA 配置里也写死了 `attention_type: torch`。

An explicit check in `rfproteina/utils/lora.py` raises unless it is `torch`: the
fused kernel bypasses the adapter forward entirely.

### 2.3 OOM 时的决策顺序 / The OOM decision order

```
--crop 128  →  --crop 96  →  --crop 64
```

**只有 `--crop` 有效。** 其他三个都不是 OOM 对策：

- `--batch-size` 已经是 1，没有下调空间；
- `--accum` 在 batch=1 时**不改变峰值**，只影响优化器更新频率；
- `--lora-r` 从 8 降到 4 只省几 MB 的优化器状态。

Only `--crop` moves the needle. The other three do not.

---

## 3. 两条代码路径，别搞混 / Two code paths, do not mix them

```
┌─ A. 原生路径 rfproteina ─────────────────────────────────────┐
│  rfd4-train / rfd4-generate（Hydra CLI），功能最全            │
│  LoRA 目标: [to_qkv, to_out_node]                            │
└──────────────────────────────────────────────────────────────┘

┌─ B. Diffusers 路径 ──────────────────────────────────────────┐
│  RFD4ProteinaPipeline + PEFT + accelerate，安装轻             │
│  官方训练脚本: diffusers/examples/rfd4_proteina/              │
│                train_rfd4_proteina_lora.py                   │
│  LoRA 目标: [to_q, to_k, to_v, to_out]                       │
└──────────────────────────────────────────────────────────────┘
```

Diffusers 转换时把融合的 `to_qkv` 拆成了 `to_q/to_k/to_v/to_out`。
**用错一套，PEFT 会匹配到 0 个模块，而且不报错** —— 训练照跑，什么也没学到。

The wrong set matches **nothing**, silently.

### Diffusers 路径的 16 GB 旋钮

| 参数 | 官方默认 | 建议 | 为什么 |
|---|---|---|---|
| `--max_tokens` | 384 | **256** | ★ 每样本 token 上限，pair track O(N²) |
| `--gradient_checkpointing` | 关 | **开** | 用重算换显存 |
| `--rank` | 32 | **16** | |

pair bias 以**加性 mask** 进入 attention，所以只能用 dense-mask 后端
（`native` / `_native_cudnn` / `_native_efficient` / `_native_math` / `flex`）。
**FlashAttention 系后端会直接报错** —— 长序列少了一个常用的省显存手段，
所以 `--gradient_checkpointing` 在 16 GB 上几乎是必开的。

---

## 4. 自定义数据集 / Custom datasets

数据集后端是 `atomworks.ml.datasets.PandasDataset`。parquet 索引
**只有两列是必需的**：

| 列 / column | 要求 / requirement |
|---|---|
| `example_id` | **必须唯一**（`verify_integrity=True`，重复直接抛错） |
| `path` | 相对 `loader.base_path`，**必须自带 `.cif` 后缀** |

最终路径 = `base_path / path`，**逐字拼接**，不会自动补后缀，也不会转换格式。
其余列会被塞进 `extra_info`。**不需要** `assembly_id` 列。

```bash
python -m rfd4lab data --src ~/my_structures --name my_set --print-only
```

**只接受 CIF。** 有 PDB 先转换：

```bash
for f in *.pdb; do gemmi convert "$f" "${f%.pdb}.cif"; done
```

> ⚠️ 没有装配记录（assembly）的 CIF 可能解析失败 —— 加载器恒取 `assemblies["1"]`。
> AF2/AF3/Boltz 预测出来的结构属于高风险情况，先拿一个文件试跑一步。

---

## 5. 排查速查表 / Troubleshooting

| 症状 / symptom | 处理 / fix |
|---|---|
| `CUDA out of memory`（训练） | 只降 `--crop`（128 → 96 → 64）；其他旋钮无效 |
| `CUDA out of memory`（推理） | 缩短设计长度，这是唯一有效的办法 |
| override 名字报错 | `rfd4-train --cfg job` / `rfd4-generate --cfg job` 打印真实配置树 |
| 找不到权重 | `hf auth login`，或 `export HF_TOKEN=...` |
| 找不到数据集 | `./scripts/download_assets.sh "$DATA_PATH" --with-test-dataset --skip-of3` |
| 找不到 checkpoint | 在 `<out_dir>/checkpoints/` 下，**不是** `<out_dir>/last.ckpt` |
| wandb 要求登录 | `log.log_wandb=false`（本工具默认已加） |
| metrics 相关报错 | 默认已跳过；`--metrics` 只开 design 类指标 |
| LoRA 没有效果 | 查 `nn.attention_type=torch`，以及两条路径的目标模块名没搞混 |
| 选择器不生效但不报错 | `sel()` 是 4 段 `<chain>/<res_name>/<res_id>/<atom_name>`；残基号写错段=零匹配 |

### checkpoint 布局 / layout

```
<out_dir>/checkpoints/
  ├── last.ckpt                                  # 续训用（还可能有 last-v1.ckpt …）
  ├── chk_epoch_<8位>_step_<12位>.ckpt            # top-k
  └── chk_epoch_<8位>_step_<12位>-ema.ckpt        # EMA 版本
```

---

## 6. 安装 / Install

```bash
# ★ 克隆到脚本会去找的那个位置 ★ scripts/run_official_435m.sh 的默认 ROOT 是
#   $HOME/src/RFD4-Proteina。装到别处就 export RFD4_OFFICIAL_ROOT=<你的路径>，
#   否则脚本会 exit 2，并在消息里写明它找的是哪条路径。
mkdir -p "$HOME/src" && cd "$HOME/src"
git clone --depth 1 https://github.com/RosettaCommons/RFD4-Proteina.git
cd RFD4-Proteina && make setup && source .venv/bin/activate

# ⚠️ `make setup` 默认装 CUDA 13 的轮子，而本文 §0 的实测是：这台 WSL2 上
#    torch 2.14.1+cu132 会在 `cuInit` 里 `free(): invalid pointer` 然后 abort。
#    跑出本文全部数字的那套环境是 CUDA 12 的（Python 3.12.3 · torch 2.14.1+cu126）：
pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126

export DATA_PATH="$PWD/data_path"
./scripts/download_assets.sh "$DATA_PATH" --with-test-dataset --skip-of3
```

完整步骤（含 CUDA 12 / 13 的区别）：
Full recipe including the CUDA 12 vs 13 split:

```bash
python -m rfd4lab install
```

> ⚠️ 官方安装文档要求**先**把 pip 升级到 26.2.2（2026-10 的 CA 事件），
> 并给了一条带 sha256 校验的固定 wheel 地址。那一行请**直接从官方页面复制**，
> 不要从任何二手转述（包括本文件）复制：
> <https://rfd4-proteina.org/latest/installation.html>
>
> ⚠️ Copy the hash-pinned pip-upgrade line from the official page, never from a
> second-hand transcription — this file included.
