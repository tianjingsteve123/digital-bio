# Setup Guide

Complete instructions for setting up the NVIDIA Digital Biology model reproduction environment.

## Prerequisites

### Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA GPU (Compute Capability 7.0+) | NVIDIA A100 40GB+ |
| VRAM | 16 GB | 40-80 GB |
| System RAM | 32 GB | 64 GB+ |
| Storage | 100 GB SSD | 500 GB NVMe |
| CPU | 8 cores | 16+ cores |

### Software

- **OS**: Ubuntu 20.04+, Windows 10/11 with WSL2, or macOS (limited support)
- **Python**: 3.10 - 3.12
- **CUDA Toolkit**: 11.8 or 12.x
- **CUDA Driver**: 520+ (CUDA 11.8) or 560+ (CUDA 12.6)
- **Package Manager**: Conda or Mamba

## Installation

### Step 1: Clone Repositories

Use the setup script to clone all projects automatically:

```bash
python setup_and_validate.py --phase clone
```

Or clone manually into `projects/`:

```bash
cd projects/
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/nvMolKit.git 01-nvMolKit
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/genmol.git 02-genmol
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/ReaSyn.git 03-ReaSyn
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/la-proteina.git 04-la-proteina
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/RNAPro.git 05-RNAPro
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/CodonFM.git 06-CodonFM
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/KERMT.git 07-KERMT
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/avgflow.git 08-avgflow
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/dualbind.git 09-dualbind
git clone --depth 1 https://github.com/NVIDIA-Digital-Bio/cuik-molmaker.git 10-cuik-molmaker
```

### Step 2: Install Conda/Mamba

```bash
# Download Miniconda from https://docs.conda.io/en/latest/miniconda.html

# (Optional) Use libmamba for faster dependency resolution
conda install -n base conda-libmamba-solver
conda config --set solver libmamba
```

### Step 3: Create Project Environments

Each project has an isolated conda environment defined in `environments/`:

```bash
conda env create -f environments/genmol_env.yml
conda activate genmol
```

### Step 4: Download Pre-trained Weights

**NGC Catalog** (recommended):
```bash
# Install NGC CLI: https://ngc.nvidia.com/setup/installers/cli
ngc registry model download-version nvidia/clara/genmol_v1:1.0 --dest checkpoints/genmol/
```

**HuggingFace Hub**:
```bash
pip install huggingface_hub
huggingface-cli download nvidia/NV-GenMol-V1 --local-dir checkpoints/genmol/
```

### Step 5: Verify

```bash
python setup_and_validate.py --phase validate
```

## Project-Specific Setup

### genmol

```bash
conda env create -f environments/genmol_env.yml
conda activate genmol
cd projects/02-genmol && pip install -e .
```

### ReaSyn

```bash
conda env create -f environments/reasyn_env.yml
conda activate reasyn
cd projects/03-ReaSyn && pip install -e .
```

### avgflow

```bash
conda env create -f environments/avgflow_env.yml
conda activate avgflow
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

### la-proteina

```bash
mamba env create -f environments/laproteina_env.yml
conda activate laproteina
pip install torch_geometric torch_scatter torch_sparse torch_cluster \
    -f https://data.pyg.org/whl/torch-2.7.0+cu118.html
```

### RNAPro

```bash
# Option 1: Docker (recommended)
docker pull nvcr.io/nvidia/pytorch:25.09-py3
docker run --gpus all -it -v $(pwd):/workspace nvcr.io/nvidia/pytorch:25.09-py3

# Option 2: Local
conda env create -f environments/rnapro_env.yml
conda activate rnapro
pip install -e projects/05-RNAPro
```

### cuik-molmaker

```bash
conda env create -f environments/cuik_molmaker_env.yml
conda activate cuik_molmaker
pip install cuik_molmaker --index-url https://pypi.nvidia.com/
```

## Validation Checklist

```bash
nvidia-smi                                                          # GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')" # PyTorch+CUDA
python setup_and_validate.py --phase validate                       # All projects
conda env list                                                      # Environments
```

## Quick Reference

| Project | Environment | Checkpoint Source | Validation |
|---------|-------------|-------------------|------------|
| nvMolKit | nvmolkit | conda-forge | `python -c "import nvmolkit"` |
| genmol | genmol | NGC/HuggingFace | `python -c "import genmol"` |
| ReaSyn | reasyn | NGC/HuggingFace | `python -c "import reasyn"` |
| avgflow | avgflow | NGC | `python -c "import avgflow"` |
| la-proteina | laproteina | NGC | `python -c "from la_proteina import *"` |
| RNAPro | rnapro | NGC/HuggingFace | `python -c "import rnapro"` |
| CodonFM | codonfm | NGC/HuggingFace | `python -c "import codonfm"` |
| KERMT | kermt | NGC | `python -c "import kermt"` |
| dualbind | dualbind | Included | `python -c "import DualBind"` |
| cuik-molmaker | cuik_molmaker | NVIDIA PyPI | `python -c "import cuik_molmaker"` |
