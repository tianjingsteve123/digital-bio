# Troubleshooting Guide

A comprehensive guide for resolving common issues encountered when setting up and running NVIDIA Digital Biology models.

## Environment Configuration

### CUDA Version Conflicts

**Issue**: Different projects require different CUDA versions (e.g., 11.8 vs 12.6)

**Resolution**:

1. **Use Conda for CUDA version management** (Recommended)
   ```bash
   # Create isolated environments with specific CUDA versions
   conda create -n project_env python=3.10 cudatoolkit=11.8
   ```

2. **Verify CUDA Driver compatibility**
   ```bash
   nvidia-smi  # Check Driver Version
   ```
   - CUDA Drivers are backward compatible
   - Driver 560+ supports CUDA 12.6
   - Driver 520+ supports CUDA 11.8

3. **Project-specific requirements**:
   - nvMolKit: Requires CUDA 12.6+, Driver >= 560.28
   - Most other projects: CUDA 11.8 or 12.x compatible

### RDKit Installation Failures

**Issue**: `pip install rdkit` lacks development headers required for nvMolKit compilation

**Resolution**:
```bash
# Use conda-forge instead of pip
conda install -c conda-forge rdkit=2024.09.6 rdkit-dev=2024.09.6
# rdkit-dev provides headers for compilation
```

### PyTorch Version Compatibility

**Issue**: Project requires specific PyTorch version

**Resolution**:
```bash
# Check current version
python -c "import torch; print(torch.__version__)"

# Install specific version (CUDA 11.8)
pip install torch==2.0.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.x
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
```

### Slow Conda Environment Creation

**Issue**: Environment creation takes excessive time

**Resolution**:
```bash
# Option 1: Use mamba (recommended)
conda install mamba -n base -c conda-forge
mamba env create -f environment.yml

# Option 2: Use libmamba solver
conda install -n base conda-libmamba-solver
conda config --set solver libmamba
```

## Build and Compilation

### CMake Version Requirements

**Issue**: nvMolKit requires CMake >= 3.26

**Resolution**:
```bash
# Install via conda (recommended)
conda install -c conda-forge cmake

# Or via apt
sudo apt install cmake

# Verify version
cmake --version
```

### nvMolKit Compilation Failures

**Issue**: CUDA-related errors during compilation

**Common causes and solutions**:

1. **CUDA not found**
   ```bash
   # Check CUDA_HOME
   echo $CUDA_HOME

   # Set if not configured
   export CUDA_HOME=/usr/local/cuda-12.6
   ```

2. **Compute Capability mismatch**
   ```bash
   nvidia-smi --query-gpu=name,compute_cap --format=csv
   # nvMolKit requires CC 7.0+ (V100 or newer)
   ```

3. **Missing build tools**
   ```bash
   sudo apt install build-essential cmake
   ```

> **Windows note**: If building outside WSL, install Visual Studio 2019/2022
> with the "Desktop development with C++" workload and set `CUDA_HOME` via
> `set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6`.

### cuik-molmaker Installation

**Issue**: KERMT dependency cuik-molmaker fails to install

**Resolution**:
```bash
# Use NVIDIA PyPI index
pip install cuik_molmaker==0.1.1 --index-url https://pypi.nvidia.com/rdkit-2025.03.2_torch-2.7.1/

# Alternative: Build from source
cd projects/10-cuik-molmaker
pip install -e .
```

## Data and Model Downloads

### Slow NGC Downloads

**Issue**: Model weights download slowly from NGC Catalog

**Resolution**:
```bash
# Option 1: Use NGC CLI
# Install: https://ngc.nvidia.com/setup/installers/cli
ngc registry model download-version nvidia/clara/genmol_v1:1.0

# Option 2: Use HuggingFace Hub
pip install huggingface_hub
huggingface-cli download nvidia/NV-CodonFM-Encodon-80M-v1

# Option 3: Resume-capable download tools
aria2c -x 16 -s 16 <model_url>
wget -c <model_url>
```

### Kaggle Dataset Downloads (RNAPro)

**Issue**: RNAPro requires ~100GB data from Kaggle

**Resolution**:
```bash
# 1. Install Kaggle API
pip install kaggle

# 2. Configure API key
# Download kaggle.json from https://www.kaggle.com/settings/account
mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

# 3. Download dataset
kaggle datasets download -d rhijudas/stanford-rna-3d-folding-all-atom-train-data

# Resume interrupted downloads
wget -c <kaggle_download_url>
```

### Storage Space Requirements

**Issue**: Insufficient disk space

**Estimated requirements**:
- All GitHub repositories: ~5GB
- Pre-trained model weights: ~50GB
- RNAPro dataset: ~100GB
- Other datasets: ~20GB
- **Recommended total**: 200GB+

**Mitigation**:
- Clone only required projects
- Download model weights on-demand
- Use external storage or network drives

## Runtime Issues

### GPU Out of Memory (OOM)

**Issue**: `RuntimeError: CUDA out of memory`

**Resolution**:
```python
# 1. Reduce batch size
# In config file or command line
--batch_size 16  # Reduce to 8 or smaller

# 2. Enable gradient accumulation
--gradient_accumulation_steps 4

# 3. Enable mixed precision training
--fp16  # or --bf16
# Or in code:
with torch.cuda.amp.autocast():
    output = model(input)

# 4. Clear GPU cache
import torch
torch.cuda.empty_cache()

# 5. Monitor GPU usage
nvidia-smi -l 1  # Update every second
```

### Module Import Errors

**Issue**: `ImportError: No module named 'project_name'`

**Resolution**:
```bash
# Ensure project is installed in development mode
cd project_directory
pip install -e .

# Or set PYTHONPATH
export PYTHONPATH=/path/to/project:$PYTHONPATH
```

### Path Issues (Windows / WSL)

All scripts use `pathlib.Path` and resolve paths relative to their own
location, so hard-coded paths should never be necessary.  If you encounter
path problems:

```python
from pathlib import Path
data_path = Path(__file__).parent / "data"
```

> **Windows note**: When running outside WSL, prefer forward slashes
> (`c:/coding/...`) or raw strings (`r"c:\coding\..."`) instead of bare
> backslash literals.

### SAFE Molecular Representation Errors (genmol)

**Issue**: Import errors after installing safe package

**Resolution**:
```bash
# Run the fix script provided in genmol
bash env/fix_safe_imports.sh

# Or manually edit safe/__init__.py
# Comment out all lines, then add:
# from .converter import SAFEConverter, decode, encode
```

## Project-Specific Issues

### nvMolKit Test Failures

**Issue**: `pytest nvmolkit/tests` fails

**Common causes**:
1. GPU unavailable or Compute Capability < 7.0
2. RDKit version mismatch
3. Outdated CUDA driver

**Resolution**:
```bash
# Check GPU
nvidia-smi

# Verify PyTorch CUDA access
python -c "import torch; print(torch.cuda.is_available())"

# Run specific tests
pytest nvmolkit/tests/test_basic.py -v
```

### genmol Generation Failures

**Issue**: `python scripts/exps/denovo/run.py` errors

**Checklist**:
- [ ] Model weights downloaded to correct location
- [ ] Paths in configs/base.yaml are correct
- [ ] GPU available with sufficient memory
- [ ] SAFE package properly installed and fixed

### ReaSyn Slow Preprocessing

**Issue**: Building block preprocessing takes excessive time

**Optimization**:
```bash
# Use pre-processed data if available
# Or parallelize with multiple CPU cores
export OMP_NUM_THREADS=16

# Or use small-scale data for testing
```

### la-proteina Dependency Conflicts

**Issue**: PyTorch Geometric installation failures

**Resolution**:
```bash
# Install exact versions as specified in README
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu118
pip install graphein==1.7.7 --no-deps
pip install torch_geometric torch_scatter torch_sparse torch_cluster \
    -f https://data.pyg.org/whl/torch-2.7.0+cu118.html
```

### RNAPro Docker Requirements

**Issue**: Official recommendation is Docker, local setup is complex

**Resolution**:
```bash
# Option 1: Docker (recommended)
# Install Docker Engine: https://docs.docker.com/engine/install/ubuntu/
docker pull nvcr.io/nvidia/clara/rnapro:latest

# Option 2: Local installation
pip install -r requirements.txt
# May require additional build tools: sudo apt install build-essential
```

### CodonFM Memmap Dataset Issues

**Issue**: Pre-training requires special memmap format datasets

**Resolution**:
```bash
# Use provided data preparation scripts
jupyter notebook data_scripts/data_curation/download_cds_clean.ipynb

# Or use small-scale test data
# See tests/data/pretrain/ directory
```

## Performance Optimization

### Training Acceleration

```bash
# 1. Enable mixed precision
--fp16  # or --bf16

# 2. Increase batch size (if GPU memory allows)
--batch_size 128

# 3. Multi-GPU training
torchrun --nproc_per_node 2 train.py

# 4. Enable torch.compile (PyTorch 2.0+)
model = torch.compile(model)

# 5. Optimize data loading
--num_workers 8 --pin_memory
```

### Inference Acceleration

```python
# 1. Disable gradient computation
with torch.no_grad():
    output = model(input)

# 2. Set evaluation mode
model.eval()

# 3. Use half precision
model.half()

# 4. Batch inference
# Process multiple samples at once instead of one by one
```

## Getting Help

### Debug Information to Provide

When seeking help, include the following:

```bash
# Python version
python --version

# PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# GPU information
nvidia-smi

# Full error traceback
# Copy complete error message
```

### Support Resources

1. **GitHub Issues**: Search existing issues or create new ones with detailed information
2. **NVIDIA Developer Forums**: https://forums.developer.nvidia.com/
3. **Stack Overflow**: Tags: `nvidia`, `pytorch`, `bioinformatics`

---

**Last Updated**: March 2026  
**Document Version**: 1.1
