#!/usr/bin/env python3
"""
nvMolKit GPU-only molecular computing example.

This script intentionally runs in GPU-only mode:
- no subprocess probe
- no hardcoded OS-specific paths
- no CPU fallback
"""

from __future__ import annotations

import sys
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def run_gpu_stage(
    stage_name: str,
    operation: Callable[[], T],
    torch_module: Any,
) -> tuple[T, float]:
    """Run one GPU stage, synchronize CUDA, and return result + elapsed seconds.

    Args:
        stage_name: Human-readable label for the stage (printed to stdout).
        operation: Callable with no args; runs the GPU stage and returns its result.
        torch_module: Torch module used for torch.cuda.synchronize() after the op.

    Returns:
        Tuple of (result from operation(), elapsed time in seconds). The first
        element has type T (return type of operation); the second is a float.
    """
    print(f"\n[STEP] {stage_name}")
    start = time.perf_counter()
    result = operation()
    torch_module.cuda.synchronize()
    elapsed_s = time.perf_counter() - start
    print(f"[OK] {stage_name}: {elapsed_s * 1000:.2f} ms")
    return result, elapsed_s


def import_mmff_optimizer() -> tuple[Callable[..., Any], str]:
    """Import MMFF optimizer with compatibility across nvMolKit module names.

    Returns:
        Tuple of (MMFFOptimizeMoleculesConfs callable, str module name used for import).
    """
    try:
        from nvmolkit.mmffOptimize import MMFFOptimizeMoleculesConfs

        return MMFFOptimizeMoleculesConfs, "nvmolkit.mmffOptimize"
    except ImportError:
        from nvmolkit.mmffOptimization import MMFFOptimizeMoleculesConfs

        return MMFFOptimizeMoleculesConfs, "nvmolkit.mmffOptimization"


def main() -> int:
    """Run nvMolKit end-to-end GPU pipeline and fail fast on any issue.

    Returns:
        Exit code: 0 on success, non-zero on failure.
    """
    print("=" * 70)
    print("nvMolKit - GPU-Only Validation")
    print("=" * 70)
    print("[INFO] This script does NOT run CPU fallback.")

    try:
        import torch
        from rdkit import Chem
        from rdkit.Chem import AddHs
        from rdkit.Chem.rdDistGeom import ETKDGv3
        from nvmolkit.embedMolecules import EmbedMolecules
        from nvmolkit.fingerprints import MorganFingerprintGenerator
        from nvmolkit.similarity import crossTanimotoSimilarity
    except ImportError as exc:
        print(f"\n[ERROR] Missing dependency: {exc}")
        print("        Activate environment: conda activate nvmolkit")
        return 1

    if not torch.cuda.is_available():
        print("\n[ERROR] CUDA is not available.")
        print("        This script is GPU-only and will not run CPU fallback.")
        return 2

    try:
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        gpu_name = "Unknown GPU"

    print(f"\n[OK] PyTorch: {torch.__version__}")
    print(f"[OK] CUDA available: {torch.cuda.is_available()}")
    print(f"[OK] GPU: {gpu_name}")

    # The first CUDA call can be slower because context and kernels are initialized.
    print("\n[INFO] Warming up CUDA context...")
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    print("[OK] CUDA context ready")

    smiles_list = [
        "CCO",                # ethanol
        "CCN",                # ethylamine
        "CC(=O)O",            # acetic acid
        "CC(C)O",             # isopropanol
        "CC(C)C(=O)O",        # isobutyric acid
        "CCOC(=O)C",          # ethyl acetate
        "CCN(CC)CC",          # triethylamine
        "CC(C)CO",            # 2-methyl-1-butanol
    ]

    mols = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"\n[ERROR] Failed to parse SMILES: {smi}")
            return 3
        mols.append(mol)
    print(f"\n[OK] Prepared {len(mols)} molecules")

    stage_times: dict[str, float] = {}

    print("\n[INFO] First nvMolKit GPU step may take longer (kernel compilation/init).")
    fpgen = MorganFingerprintGenerator(radius=2, fpSize=1024)
    fps, stage_times["fingerprints"] = run_gpu_stage(
        "Morgan fingerprint generation (GPU)",
        lambda: fpgen.GetFingerprints(mols),
        torch,
    )
    fps_tensor = fps.torch()
    print(f"      fingerprint tensor shape: {tuple(fps_tensor.shape)}")

    similarity, stage_times["similarity"] = run_gpu_stage(
        "Tanimoto similarity matrix (GPU)",
        lambda: crossTanimotoSimilarity(fps, fps),
        torch,
    )
    sim_matrix = similarity.torch()
    print(f"      similarity matrix shape: {tuple(sim_matrix.shape)}")

    mols_3d = [AddHs(Chem.MolFromSmiles(smi)) for smi in smiles_list[:5]]
    params = ETKDGv3()
    params.useRandomCoords = True
    _, stage_times["embed"] = run_gpu_stage(
        "ETKDG conformer generation (GPU)",
        lambda: EmbedMolecules(
            molecules=mols_3d,
            params=params,
            confsPerMolecule=10,
            maxIterations=-1,
        ),
        torch,
    )
    conf_counts = [mol.GetNumConformers() for mol in mols_3d]
    print(f"      conformers per molecule: {conf_counts}")
    if not all(count > 0 for count in conf_counts):
        print("\n[ERROR] At least one molecule has 0 generated conformers.")
        return 4

    try:
        mmff_optimize, mmff_module = import_mmff_optimizer()
    except ImportError as exc:
        print(f"\n[ERROR] MMFF module import failed: {exc}")
        return 5

    print(f"\n[OK] MMFF module: {mmff_module}")

    def run_mmff() -> Any:
        try:
            return mmff_optimize(molecules=mols_3d, maxIterations=200)
        except TypeError:
            # Keep compatibility with older bindings that only support positional args.
            return mmff_optimize(mols_3d, 200)

    _, stage_times["mmff"] = run_gpu_stage(
        "MMFF optimization (GPU)",
        run_mmff,
        torch,
    )

    total_ms = sum(stage_times.values()) * 1000.0

    print("\n" + "=" * 70)
    print("[SUCCESS] nvMolKit GPU pipeline completed.")
    print("Timings:")
    for name in ("fingerprints", "similarity", "embed", "mmff"):
        print(f"  - {name:12s}: {stage_times[name] * 1000.0:9.2f} ms")
    print(f"  - {'total':12s}: {total_ms:9.2f} ms")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
