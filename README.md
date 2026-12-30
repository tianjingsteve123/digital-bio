# NVIDIA Digital Biology Research

Reproducing, benchmarking, and extending deep learning models from NVIDIA's
Digital Biology Research team.  This repository covers 12 projects spanning
computational chemistry, structural biology, genomics, and GPU molecular
dynamics -- each with a runnable example script, sample data, and an isolated
conda environment.

## Purpose

This repository exists to make NVIDIA's digital biology research
**reproducible and approachable**.  Every model ships with:

1. An **example script** that runs with the standard library alone (demo mode)
   or with the full conda environment (real inference).
2. **Sample data** small enough to version-control but representative enough
   to illustrate the model's domain.
3. A **conda environment YAML** pinning exact dependency versions.
4. **Architecture documentation** (in-code diagrams) explaining the model at
   the level of individual layers, loss functions, and training strategies.

The repository is also designed for **AI-assisted development** -- see
[AI_WORKFLOW.md](AI_WORKFLOW.md) for how Cursor, agent skills, and the
autoresearch loop drive development.

## Projects

### Molecular and Chemical Computing

| Project | Description | Architecture | Key Application |
|---------|-------------|--------------|-----------------|
| **nvMolKit** | GPU-accelerated molecular computing | CUDA/C++ | Molecular similarity, conformer generation, geometry optimization |
| **genmol** | Generative AI for molecular design | Masked Discrete Diffusion + BERT | De novo generation, fragment-constrained design |
| **ReaSyn** | Synthesizable chemical space exploration | Autoregressive + Edit Bridge | Retrosynthesis, synthesizable analog generation |
| **avgflow** | Molecular conformer generation | SO(3)-Averaged Flow Matching + DiT | 3D conformer prediction from SMILES |
| **KERMT** | Molecular property prediction | Pre-trained GNN (GROVER) | ADMET prediction, molecular fingerprinting |
| **dualbind** | Protein-ligand binding affinity | Dual-branch GNN | Binding affinity prediction, virtual screening |
| **cuik-molmaker** | High-performance molecular featurization | C++/Python hybrid | GNN input preparation, descriptor computation |

### Protein and RNA Modeling

| Project | Description | Architecture | Key Application |
|---------|-------------|--------------|-----------------|
| **la-proteina** | All-atom protein structure generation | Partially Latent Flow Matching | Unconditional generation, motif scaffolding |
| **RNAPro** | RNA 3D structure prediction | Protenix + RibonanzaNet2 | RNA folding, template-based modeling |
| **CodonFM** | Codon-resolution language models | Transformer (80M-1B params) | Variant effect prediction, codon optimization |
| **[RFD4-Proteina](rfd4-proteina/)** | De novo protein design reproduced on one 16 GB laptop GPU; [illustrated model guide](rfd4-proteina/docs/model-explained.md) · [cyclic peptide evidence](rfd4-proteina/docs/cyclic-peptide-evidence.md) | Dual-modality flow matching (denoiser + autoencoder) | De novo backbone design, denoising-trajectory visualization |

### Molecular Dynamics and Free Energy

| Project | Description | Architecture | Key Application |
|---------|-------------|--------------|-----------------|
| **cuPotential + OpenMM** | ON/OFF reproduction harness: stock OpenMM against the NVIDIA cuPotential OpenMM plugin (v0.3.5); code and a synthetic sample only, no measured results | OpenMM 8.4 CUDA platform + `nv-openmm-plugin` | MD throughput benchmark (JACS / FEP+ set), relative binding free energy (TYK2), interactive result page |

## Architecture

```
digital-bio/
├── README.md                    # This file
├── AI_WORKFLOW.md               # How AI agents interact with this repo
├── SETUP_GUIDE.md               # Detailed environment setup instructions
├── TROUBLESHOOTING.md           # Common issues and solutions
├── .gitignore
├── setup_and_validate.py        # Clone missing repos + validate installation
├── validate_projects.py         # Per-project dependency validation
├── run_all_examples.py          # Run all example scripts with live output
├── environments/                # Conda environment YAMLs (one per project)
│   ├── avgflow_env.yml
│   ├── codonfm_env.yml
│   └── ...                      # 12 total
├── examples/                    # Runnable example scripts (one per project)
│   ├── avgflow_conformer_example.py
│   ├── codonfm_example.py
│   └── ...                      # 12 total
├── data/                        # Sample datasets (see data/README.md)
│   ├── codonfm/
│   ├── colabdesign/
│   └── ...                      # 12 subdirectories
├── cupotential-openmm-md/       # Demos, tests, page and its own README (zh + EN)
├── rfd4-proteina/               # Own src/, tests/, benchmarks/, viz/ and pyproject
└── scripts/                     # Build and test helpers
    └── build/
```

## Quick Start

### 1. Clone and set up

```bash
cd /mnt/c/coding          # or wherever your workspace lives
cd digital-bio

# Clone any missing project repos into projects/
python setup_and_validate.py --phase clone

# Validate installation state
python setup_and_validate.py --phase validate
```

### 2. Create a project environment

Each project has an isolated conda environment in `environments/`:

```bash
conda env create -f environments/genmol_env.yml
conda activate genmol
```

### 3. Run an example

```bash
# With conda env (full inference)
conda activate avgflow
python examples/avgflow_conformer_example.py

# Without conda env (stdlib demo mode, 7 of 12 scripts)
python examples/codonfm_example.py
```

### 4. Run all examples at once

```bash
python run_all_examples.py             # create envs + run all
python run_all_examples.py --skip-envs # run with existing envs only
```

### 5. Download pre-trained weights

Checkpoints are available from:
- **NGC Catalog**: https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara
- **HuggingFace Hub**: https://huggingface.co/nvidia

See individual project READMEs for specific download instructions.

## Data

Sample datasets live in `data/` with one subdirectory per project.  See
[data/README.md](data/README.md) for format, record counts, sequence
lengths, and downstream applications for each file.

## System Requirements

### Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA CC 7.0+ (V100) | A100 40 GB+ |
| VRAM | 16 GB | 40-80 GB |
| RAM | 32 GB | 64 GB+ |
| Storage | 100 GB | 500 GB (with datasets) |

### Software

- **OS**: Linux (Ubuntu 20.04+) or Windows 10/11 with WSL2
- **Python**: 3.10 - 3.12
- **CUDA**: 11.8 or 12.x
- **Package Manager**: Conda or Mamba

## Project Details

### genmol -- Generative Molecular Design
- **Method**: Masked Discrete Latent Model (MDLM) with SAFE molecular representation
- **Checkpoints**: V1 (100M), V2 (100M with extended syntax)
- **Reference**: [arXiv:2501.06158](https://arxiv.org/abs/2501.06158)

### ReaSyn -- Synthesizable Molecule Generation
- **Method**: Iterative pathway refinement with bidirectional autoregressive decoding
- **Checkpoints**: AR Model (166M), Edit Bridge Model (174M)
- **Reference**: [arXiv:2509.16084](https://arxiv.org/abs/2509.16084)

### avgflow -- Conformer Generation
- **Method**: SO(3)-Averaged Flow Matching with Diffusion Transformer
- **Checkpoints**: 52M, 64M (with reflow and distillation variants)
- **Reference**: [arXiv:2507.09785](https://arxiv.org/abs/2507.09785)

### la-proteina -- Protein Structure Generation
- **Method**: Partially Latent Flow Matching with SE(3)-equivariant architecture
- **Checkpoints**: 7 variants (LD1-7 latent decoders, AE1-3 autoencoders)
- **Reference**: [Project Page](https://research.nvidia.com/labs/dbr/la-proteina)

### RNAPro -- RNA 3D Folding
- **Method**: Protenix backbone + RibonanzaNet2 + MSA/Template modeling
- **Checkpoints**: Public Best (500M), Private Best (500M)
- **Reference**: [bioRxiv](https://www.biorxiv.org/content/10.64898/2025.12.30.696949v1)

### CodonFM -- Codon Language Models
- **Method**: Transformer-based codon-resolution modeling
- **Checkpoints**: 80M, 600M, 1B, 1B-Cdwt

### cuPotential + OpenMM -- GPU Molecular Dynamics and FEP, ON vs OFF
- **What it is**: a self-contained project that runs stock OpenMM ("OFF") and the NVIDIA
  cuPotential OpenMM plugin v0.3.5 ("ON") through the same three demos -- same physics on
  TYK2, MD throughput on the JACS / FEP+ benchmark set, one relative binding free energy edge
  (TYK2 ejm_31 -> ejm_42) -- and draws figures, a report and an interactive page from your
  own runs
- Start with the [Chinese and English README](cupotential-openmm-md/README.md) in
  `cupotential-openmm-md/`. The project sets up its own environment with `setup_env.sh`.
- **Results**: none are published here. cuPotential is early-access software, and section
  2.12 of its licence does not allow its performance, benchmark, accuracy or functionality
  data to be distributed or disclosed to third parties without NVIDIA's prior written
  permission. The page ships with a synthetic sample; what you measure stays on your machine
- **Reference**: [NVIDIA/cuPotential](https://github.com/NVIDIA/cuPotential)

## Technical Stack

- **Deep Learning**: PyTorch 2.0+, PyTorch Lightning, PyTorch Geometric, JAX (avgflow), NeMo (CodonFM)
- **Computational Chemistry**: RDKit 2024.09+, OpenMM, SAFE
- **Acceleration**: CUDA 11.8/12.x, cuDNN, cuBLAS, Flash Attention

## Benchmarks

| Project | Benchmark | Metric | Performance |
|---------|-----------|--------|-------------|
| genmol | PMO | AUC Top-10 | State-of-the-art |
| ReaSyn | ZINC250k Reconstruction | Success Rate | 91.7% |
| avgflow | GEOM-Drugs | COV-R/MAT-R | Best-in-class |
| RNAPro | Kaggle RNA Competition | LDDT | Top 1% |

## Conventional Commits

This repository follows the [Conventional Commits](https://www.conventionalcommits.org/)
specification.  Every commit message uses the format `type: description`:

| Type | When to use |
|------|-------------|
| `feat` | New project, example, or data file |
| `fix` | Bug fix in an example or utility script |
| `docs` | Documentation-only changes (README, TROUBLESHOOTING, etc.) |
| `refactor` | Code restructuring without behavior change |
| `chore` | Cleanup, dependency updates, CI changes |
| `test` | Adding or updating tests |

Example messages:

```
feat: add dualbind binding-affinity example
fix: resolve WORKSPACE path in run_all_tests.py
docs: create data/README.md with dataset documentation
refactor: remove unused PROJECT_DIR from 5 examples
```

## Contributing

### Adding a new project

1. Clone the upstream repo into `projects/NN-project-name/`.
2. Create `environments/project_env.yml` with pinned dependencies.
3. Write `examples/project_example.py` following the existing pattern:
   module docstring with architecture diagram, Google-style function
   docstrings, stdlib demo fallback, `main() -> int` entry point.
4. Add sample data under `data/project/` and document it in
   `data/README.md`.
5. Add a validation function to `validate_projects.py`.
6. Update this README's project tables.

### Code quality standards

- Google-style docstrings (Args, Returns, Raises) on every function.
- Type hints on all parameters and return types.
- Import order: `from __future__` > stdlib > third-party > local.
- `pathlib.Path` for all file system operations.

## AI Workflow

This repository is designed for human-AI collaborative development using
Cursor IDE and agent skills.  See [AI_WORKFLOW.md](AI_WORKFLOW.md) for the
full workflow documentation.

## License

- **Source Code**: Apache-2.0 (most projects)
- **Model Weights**: [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)

See individual project LICENSE files for details.
`cupotential-openmm-md/` states its licences in section 14 of its README: its own
code, the vendored input data, and the separately licensed cuPotential runtime that you
install yourself.

## Links

- [NVIDIA Research - Digital Biology](https://research.nvidia.com/labs/dbr/)
- [GitHub Organization](https://github.com/NVIDIA-Digital-Bio)
