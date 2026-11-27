#!/usr/bin/env bash
# =============================================================================
# wsl_gpu.sh —— 在 WSL 的真实 GPU 上跑本项目 / run this project on the real GPU in WSL
# =============================================================================
#
# 为什么需要这个包装脚本 / Why this wrapper exists
# ------------------------------------------------
# Windows 侧 conda base 装的是 torch 2.10.0+**cpu**，跑不了 GPU。
# 带 CUDA 的 torch 在 WSL 的 bio_env 里：torch 2.10.0+cu126，CUDA 12.6。
# The Windows-side conda base has torch 2.10.0+CPU. The CUDA build lives in
# WSL's bio_env: torch 2.10.0+cu126.
#
# ⚠️ 从 Windows 用 `wsl.exe -- <python> ...` 直接调用 conda 里的 python 去 import
#    torch，会撞上动态链接器断言：
#      Inconsistency detected by ld.so: dl-setup_hash.c: 36: _dl_setup_hash
#    这是 WSL interop 的已知问题。解决办法是经由一层 bash，清掉 LD_* 再 exec。
#    本脚本就是那一层。
# ⚠️ Invoking the conda python directly through `wsl.exe` and importing torch
#    trips an ld.so assertion — a known WSL-interop issue. Going through a bash
#    layer that clears LD_* and then execs fixes it. This script is that layer.
#
# 用法 / Usage (从 Windows / from Windows):
#   wsl.exe -- bash /mnt/c/path/to/26-rfd4-proteina/scripts/wsl_gpu.sh run_demo.py
#   wsl.exe -- bash .../scripts/wsl_gpu.sh -m pytest tests -q -m gpu
#
# 用法 / Usage (从 WSL 内部 / from inside WSL):
#   bash scripts/wsl_gpu.sh run_demo.py --designs 6
# =============================================================================

set -euo pipefail

# 带 CUDA 的解释器 / the CUDA-enabled interpreter
PY="${RFD4_WSL_PYTHON:-$HOME/miniconda3/envs/bio_env/bin/python}"

# 项目根目录（本脚本的上一级）/ project root, one level up from this script
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

if [ ! -x "$PY" ]; then
  echo "找不到 WSL 解释器 / WSL interpreter not found: $PY" >&2
  echo "用 RFD4_WSL_PYTHON 指定 / override with RFD4_WSL_PYTHON=/path/to/python" >&2
  exit 2
fi

# ★ 关键一步 ★ 清掉从 Windows 继承来的动态链接器变量
# ★ The load-bearing line ★ drop the loader vars inherited from Windows interop.
unset LD_LIBRARY_PATH LD_PRELOAD

cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# 让 CPython 不要在 drvfs 上到处写 __pycache__ / keep drvfs clean and fast
export PYTHONDONTWRITEBYTECODE=1

exec "$PY" "$@"
