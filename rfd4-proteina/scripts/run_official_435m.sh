#!/usr/bin/env bash
# Run one official RFD4-Proteina design with the released 435M weights.
#
# This is the upstream model, not rfd4lab.model. The reference demo stays on
# its own laptop() weights. Torch 2.14.1+cu132 aborts in cuInit on this WSL
# driver, so the environment is the official CUDA 12 profile (torch 2.14.1+cu126).
set -euo pipefail

ROOT="${RFD4_OFFICIAL_ROOT:-$HOME/src/RFD4-Proteina}"
# 本仓库的位置从**脚本自己的位置**推出来，不写死。写死的话，克隆到别处的人跑这条
# 命令，产物会落到一个他机器上根本不存在的目录里 —— 而脚本不会报错。
# Derive the project from this script's own location; a hardcoded path sends a
# partner's output to a directory that does not exist on their machine.
PROJECT="${RFD4_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# ⚠️ 默认**不写进** outputs/official_435m/ ⚠️
# 那个目录装着入库的证据（per_example_metrics.csv · monomer-short_generated.cif ·
# weights_census.json），README 和 docs/ 都引它作出处。再往那里跑一次，生成器会在同一棵
# 树上另写文件，那个目录就不再是「那一次运行」的快照了。实际踩过：一次确认性的重跑在
# 里面留下了 per_example_metrics_reeval.csv。所以每次运行各自带时间戳，落在被
# .gitignore 的 `outputs/*` 挡住的 outputs/official_435m_runs/ 下。
# ⚠️ Do NOT default into outputs/official_435m/: it holds the committed evidence the docs
# cite as their source. Each run gets its own timestamped directory under
# outputs/official_435m_runs/, which `outputs/*` in .gitignore keeps out of the tree.
#
# 注意 RFD4_OFFICIAL_OUT 是在 **WSL 内部**读的。在 Windows 的 shell 里 export 它不会跨过
# 边界（实测：脚本照样用了默认值，输出落回了证据目录）。要覆盖就在 WSL 命令内部设置：
#   wsl.exe -- bash -lc 'RFD4_OFFICIAL_OUT=/tmp/x bash scripts/run_official_435m.sh'
# NOTE: RFD4_OFFICIAL_OUT is read INSIDE WSL. Exporting it from a Windows shell does not
# cross the boundary -- set it within the WSL command instead.
OUT="${RFD4_OFFICIAL_OUT:-${PROJECT}/outputs/official_435m_runs/$(date +%Y%m%d-%H%M%S)}"
PY="${ROOT}/.venv/bin/python"
GENERATE="${ROOT}/.venv/bin/rfd4-generate"

if [[ ! -x "${GENERATE}" ]]; then
  echo "Official environment is missing: ${GENERATE}" >&2
  echo "Install with the CUDA 12 profile into ${ROOT}." >&2
  exit 2
fi

unset LD_PRELOAD
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
export PYTHONUNBUFFERED=1
cd "${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/scripts/load_local_env.sh"

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "DATA_PATH=${DATA_PATH:-unset}"
"${PY}" - <<'PY'
import torch
print(f"torch {torch.__version__} cuda {torch.version.cuda}")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY

mkdir -p "${OUT}"
exec "${GENERATE}" \
  inference_experiment=quickstart \
  inputs=data/benchmarks/monomer \
  subset_to_examples=monomer-short \
  num_replicates=1 \
  seed=42 \
  recycle_strategy=thinking_low \
  precision=bf16-mixed \
  batch_size=1 \
  num_workers=0 \
  "out_dir=${OUT}"
