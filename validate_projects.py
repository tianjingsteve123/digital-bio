#!/usr/bin/env python3
"""
NVIDIA Digital Biology Models - Validation Script

This script validates the installation and basic functionality of each project.
Run after setting up the conda environment for each project.

Usage:
    conda activate <env_name>
    python validate_projects.py --project <project_name>
    
Available projects:
    - cuik_molmaker: Molecular featurization (CPU-based)
    - genmol: Molecular generation with MDLM
    - avgflow: Conformer generation with Flow Matching (JAX)
    - reasyn: Synthesizable molecule generation
    - kermt: Molecular property prediction
    - dualbind: Protein-ligand binding affinity
    - rnapro: RNA 3D structure prediction
    - codonfm: Codon language models
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

ValidatorFunc = Callable[[], bool]


def validate_cuik_molmaker() -> bool:
    """Validate ``cuik-molmaker`` imports and a minimal featurization call.

    Returns:
        True if all imports and the test featurization succeed.
    """
    print("=" * 60)
    print("Validating cuik-molmaker...")
    print("=" * 60)
    
    try:
        import cuik_molmaker
        print("[OK] cuik_molmaker imported successfully")
        
        # Test basic functionality
        import numpy as np
        
        # List available features
        atom_features = cuik_molmaker.list_all_atom_onehot_features()
        print(f"[OK] Available atom features: {len(atom_features)}")
        
        # Test featurization
        smiles = "CCO"  # ethanol
        atom_feature_array = cuik_molmaker.atom_onehot_feature_names_to_array(
            ['atomic-number', 'num-hydrogens', 'chirality']
        )
        bond_feature_array = cuik_molmaker.bond_feature_names_to_array(['bond-type-onehot'])
        
        features = cuik_molmaker.mol_featurizer(
            smiles, atom_feature_array, np.array([]), bond_feature_array,
            False, False, True, False
        )
        
        print(f"[OK] Featurized {smiles}:")
        print(f"     Atom features shape: {features[0].shape}")
        print(f"     Bond features shape: {features[1].shape}")
        print(f"     Edge indices shape: {features[2].shape}")
        
        print("\n[SUCCESS] cuik-molmaker validation passed!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        print("        Run: python scripts/check_and_install_cuik_molmaker.py")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_genmol() -> bool:
    """Validate ``genmol`` dependencies and optional local module import.

    Returns:
        True if core dependencies (PyTorch, transformers, bionemo, safe) import successfully.
    """
    print("=" * 60)
    print("Validating genmol...")
    print("=" * 60)
    
    try:
        # Test imports
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        
        from transformers import BertForMaskedLM
        print("[OK] transformers imported")
        
        from bionemo.moco.interpolants import MDLM
        print("[OK] bionemo-moco imported")
        
        import safe
        print("[OK] safe-mol imported")
        
        # Try importing genmol (requires proper PYTHONPATH)
        try:
            sys.path.insert(0, str(Path(__file__).parent / "projects/02-genmol"))
            from genmol.utils.utils_data import get_tokenizer
            tokenizer = get_tokenizer()
            print(f"[OK] SAFE tokenizer loaded, vocab size: {tokenizer.vocab_size}")
        except Exception as exc:
            print(f"[WARN] genmol module import failed: {exc}")
            print("       This is OK if just testing dependencies")
        
        print("\n[SUCCESS] genmol dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_avgflow() -> bool:
    """Validate avgflow installation (JAX-based).

    Returns:
        True if JAX, Flax, Equinox, Diffrax, and RDKit import successfully.
    """
    print("=" * 60)
    print("Validating avgflow...")
    print("=" * 60)
    
    try:
        import jax
        print(f"[OK] JAX {jax.__version__}")
        print(f"     Devices: {jax.devices()}")
        
        import jaxlib
        print(f"[OK] jaxlib {jaxlib.__version__}")
        
        import flax
        print(f"[OK] Flax {flax.__version__}")
        
        import equinox
        print(f"[OK] Equinox {equinox.__version__}")
        
        import diffrax
        print(f"[OK] Diffrax imported")
        
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCO")
        print(f"[OK] RDKit: parsed ethanol ({mol.GetNumAtoms()} atoms)")
        
        print("\n[SUCCESS] avgflow dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_reasyn() -> bool:
    """Validate ReaSyn installation.

    Returns:
        True if PyTorch, PyTorch Lightning, RDKit, scikit-learn, and PyTDC import successfully.
    """
    print("=" * 60)
    print("Validating ReaSyn...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        
        import pytorch_lightning
        print(f"[OK] PyTorch Lightning {pytorch_lightning.__version__}")
        
        from rdkit import Chem
        print("[OK] RDKit imported")
        
        import sklearn
        print(f"[OK] scikit-learn {sklearn.__version__}")
        
        from pytdc import Oracle
        print("[OK] PyTDC imported")
        
        print("\n[SUCCESS] ReaSyn dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_kermt() -> bool:
    """Validate KERMT installation.

    Returns:
        True if PyTorch, RDKit, Chemprop, and Optuna import successfully.
    """
    print("=" * 60)
    print("Validating KERMT...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        
        from rdkit import Chem
        print("[OK] RDKit imported")
        
        import chemprop
        print(f"[OK] Chemprop imported")
        
        import optuna
        print("[OK] Optuna imported")
        
        print("\n[SUCCESS] KERMT dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_dualbind() -> bool:
    """Validate DualBind installation.

    Returns:
        True if PyTorch, PyTorch Lightning, RDKit, Chemprop, and BioPython import successfully.
    """
    print("=" * 60)
    print("Validating DualBind...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        
        import pytorch_lightning
        print(f"[OK] PyTorch Lightning")
        
        from rdkit import Chem
        print("[OK] RDKit imported")
        
        import chemprop
        print("[OK] Chemprop imported")
        
        from Bio import PDB
        print("[OK] BioPython imported")
        
        print("\n[SUCCESS] DualBind dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_rnapro() -> bool:
    """Validate RNAPro installation.

    Returns:
        True if PyTorch, RDKit, BioPython, Biotite, and SciPy import successfully.
    """
    print("=" * 60)
    print("Validating RNAPro...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        
        from rdkit import Chem
        print("[OK] RDKit imported")
        
        from Bio import PDB
        print("[OK] BioPython imported")
        
        import biotite
        print(f"[OK] Biotite {biotite.__version__}")
        
        import scipy
        print(f"[OK] SciPy {scipy.__version__}")
        
        print("\n[SUCCESS] RNAPro dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_codonfm() -> bool:
    """Validate CodonFM installation.

    Returns:
        True if PyTorch, Lightning, Transformers, BioPython, and Datasets import successfully.
    """
    print("=" * 60)
    print("Validating CodonFM...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        
        import lightning
        print(f"[OK] Lightning {lightning.__version__}")
        
        import transformers
        print(f"[OK] Transformers {transformers.__version__}")
        
        from Bio import SeqIO
        print("[OK] BioPython imported")
        
        import datasets
        print(f"[OK] Datasets {datasets.__version__}")
        
        print("\n[SUCCESS] CodonFM dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_nvmolkit() -> bool:
    """Validate nvMolKit installation.

    Returns:
        True if PyTorch and RDKit work; nvmolkit optional (warn if missing).
    """
    print("=" * 60)
    print("Validating nvMolKit...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"     GPU: {torch.cuda.get_device_name(0)}")
        
        from rdkit import Chem
        mol = Chem.MolFromSmiles("CCO")
        print(f"[OK] RDKit: parsed ethanol ({mol.GetNumAtoms()} atoms)")
        
        try:
            from nvmolkit.fingerprints import MorganFingerprintGenerator
            print("[OK] nvmolkit.fingerprints imported")
            
            from nvmolkit.similarity import crossTanimotoSimilarity
            print("[OK] nvmolkit.similarity imported")
            
            from nvmolkit.embedMolecules import EmbedMolecules
            print("[OK] nvmolkit.embedMolecules imported")
            
            from nvmolkit.mmffOptimize import MMFFOptimizeMoleculesConfs
            print("[OK] nvmolkit.mmffOptimize imported")
            
            # Quick functional test
            mols = [Chem.MolFromSmiles(s) for s in ['CCO', 'c1ccccc1', 'CC(=O)O']]
            fpgen = MorganFingerprintGenerator(radius=2, fpSize=1024)
            fps = fpgen.GetFingerprints(mols)
            torch.cuda.synchronize()
            fps_tensor = fps.torch()
            print(f"[OK] Morgan fingerprints: {fps_tensor.shape}")
            
            sim = crossTanimotoSimilarity(fps, fps)
            torch.cuda.synchronize()
            sim_matrix = sim.torch()
            print(f"[OK] Tanimoto similarity: {sim_matrix.shape}")
            
        except ImportError as exc:
            print(f"[WARN] nvmolkit not installed: {exc}")
            print("       Install: conda install -c conda-forge nvmolkit")
            print("       Core dependencies (PyTorch, RDKit) are OK")
        
        print("\n[SUCCESS] nvMolKit validation passed!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


def validate_laproteina() -> bool:
    """Validate la-proteina installation.

    Returns:
        True if PyTorch, BioPython, SciPy, Einops, and Hydra import successfully.
    """
    print("=" * 60)
    print("Validating la-proteina...")
    print("=" * 60)
    
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"     GPU: {torch.cuda.get_device_name(0)}")
            print(f"     VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
        
        try:
            import torch_geometric
            print(f"[OK] PyTorch Geometric {torch_geometric.__version__}")
        except ImportError:
            print("[WARN] PyTorch Geometric not installed")
            print("       pip install torch_geometric -f https://data.pyg.org/whl/torch-2.7.0+cu118.html")
        
        from Bio import PDB
        print("[OK] BioPython imported")
        
        import scipy
        print(f"[OK] SciPy {scipy.__version__}")
        
        import einops
        print("[OK] Einops imported")
        
        import hydra
        print(f"[OK] Hydra imported")
        
        print("\n[SUCCESS] la-proteina dependencies validated!")
        return True
        
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}")
        return False
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}")
        return False


VALIDATORS: dict[str, ValidatorFunc] = {
    'nvmolkit': validate_nvmolkit,
    'laproteina': validate_laproteina,
    'cuik_molmaker': validate_cuik_molmaker,
    'genmol': validate_genmol,
    'avgflow': validate_avgflow,
    'reasyn': validate_reasyn,
    'kermt': validate_kermt,
    'dualbind': validate_dualbind,
    'rnapro': validate_rnapro,
    'codonfm': validate_codonfm,
}


def main() -> int:
    """Parse CLI args, run validation for selected project(s), and return exit code.

    Returns:
        Exit code: 0 if all validations pass, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Validate NVIDIA Digital Biology projects")
    parser.add_argument('--project', '-p', type=str, choices=list(VALIDATORS.keys()) + ['all'],
                        default='all', help="Project to validate")
    args = parser.parse_args()
    
    if args.project == 'all':
        projects = list(VALIDATORS.keys())
    else:
        projects = [args.project]
    
    results: dict[str, bool] = {}
    for project in projects:
        try:
            results[project] = VALIDATORS[project]()
        except Exception as exc:
            print(f"[ERROR] {project}: {exc}")
            results[project] = False
        print()
    
    # Summary
    print("=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    for project, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"  {project}: {status}")
    
    all_passed = all(results.values())
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
