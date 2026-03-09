#!/usr/bin/env python3
"""
DualBind - Protein-Ligand Binding Affinity Prediction Example

Predicts binding affinity (pKd) between proteins and small-molecule ligands
using a dual-encoder architecture.

Environment: conda activate dualbind
Data:        data/dualbind/protein_ligand_pairs.csv

Usage:
    python examples/dualbind_example.py
    python examples/dualbind_example.py --data data/dualbind/protein_ligand_pairs.csv
"""

# ============================================================
# Dual-Encoder Protein-Ligand Binding Affinity Prediction
# ============================================================
#
# Description:
#   A dual-encoder model that predicts protein-ligand binding affinity
#   (pKd) from 3D protein structure and ligand SMILES.
#
# ---------- Model Architecture Details ----------
#
#   Dual-Encoder Design:
#   - Protein and ligand are processed by separate encoders, not jointly
#   - Decoupled design allows independent pre-training on respective datasets
#
#   Protein Encoder (3D Equivariant GNN):
#   - Input: protein 3D atomic coordinates (from PDB or AlphaFold)
#   - k-NN graph: Ca atoms as nodes, k=10-30 nearest neighbors as edges
#   - Node features: residue type, secondary structure, solvent accessibility
#   - Edge features: distance, relative orientation, dihedrals (phi/psi)
#   - 3D equivariant GNN layers: message passing preserves SE(3) equivariance
#
#   Ligand Encoder (2D Message-Passing GNN):
#   - Input: molecular graph (atoms=nodes, bonds=edges) from SMILES
#   - Node features: atom type, charge, hybridization, H count, aromaticity
#   - Edge features: bond type, conjugation, stereochemistry
#   - Multi-layer MPNN: aggregate neighbor features, 3-5 layers
#   - Graph-level pooling: attention-weighted sum of node embeddings
#
#   Fusion and Prediction:
#   - Cross-attention: ligand atom embeddings query protein residue embeddings
#   - Or concatenation/bilinear: [protein_emb; ligand_emb] -> MLP -> pKd
#
#   Loss Function:
#   - MSE loss for affinity regression; optional auxiliary BCE for binding classification
#
#   Training Strategy:
#   - Protein encoder pre-trainable on PDB structures (residue type prediction)
#   - Ligand encoder pre-trainable on SMILES (contrastive learning / property pred)
#   - Fine-tuning: end-to-end on PDBbind or similar complex datasets
#
# ---------- Core Algorithm ----------
#
#   Core of dual-encoder affinity prediction:
#   - Protein encoder maps 3D binding pocket to fixed-dim vector h_prot
#   - Ligand encoder maps molecular graph to fixed-dim vector h_lig
#   - Affinity: pKd = MLP(CrossAttn(h_prot, h_lig)) or MLP(concat)
#
# ---------- Innovation ----------
#
#   - Decoupled encoders allow pre-training on protein and molecule data
#     separately, then joint fine-tuning -- dramatically improving data efficiency
#   - 3D protein encoder models binding pocket geometry directly,
#     capturing interactions more accurately than sequence-based methods
#   - Fast inference: no docking sampling needed, end-to-end pKd prediction
#
# ---------- Detailed Architecture Diagram ----------
#
#   +-------------------------+     +-------------------------+
#   | Protein 3D Structure    |     | Ligand SMILES           |
#   | (PDB / AlphaFold)       |     | (e.g. "CC(=O)Oc1ccccc1")|
#   +-------------------------+     +-------------------------+
#       |                               |
#       v                               v
#   +-------------------------+     +-------------------------+
#   | 3D k-NN Graph Builder   |     | 2D Mol Graph Builder    |
#   | Ca atoms -> k-NN edges  |     | atoms -> bonds -> graph |
#   +-------------------------+     +-------------------------+
#       |                               |
#       v                               v
#   +-------------------------+     +-------------------------+
#   | Protein Encoder         |     | Ligand Encoder          |
#   | (3D Equivariant GNN)    |     | (2D Message-Passing GNN)|
#   |  - SE(3) equivariant    |     |  - MPNN layers x 3-5    |
#   |  - node: residue type   |     |  - node: atom features  |
#   |  - edge: dist, angle    |     |  - edge: bond features  |
#   |  - L layers msg passing |     |  - graph-level pooling  |
#   +-------------------------+     +-------------------------+
#       |                               |
#       v                               v
#   h_prot (d-dim vector)         h_lig (d-dim vector)
#       |                               |
#       +----------- + ----------------+
#                     |
#                     v
#   +--------------------------------------+
#   | Cross-Attention / Concatenation      |
#   | Fusion Module                        |
#   +--------------------------------------+
#                     |
#                     v
#   +--------------------------------------+
#   | MLP Regressor                        |  Linear -> ReLU -> Linear -> pKd
#   +--------------------------------------+
#                     |
#                     v
#   Binding Affinity (pKd, continuous value, higher = tighter binding)
#
# ============================================================

import argparse
import csv
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "dualbind"


def load_pairs(filepath: str) -> list[dict[str, str]]:
    """Load protein-ligand pairs from CSV records.

    Args:
        filepath: Path to the CSV file with protein-ligand pair columns.

    Returns:
        List of dictionaries, one per row, with keys from CSV headers.
    """
    pairs: list[dict[str, str]] = []
    with open(filepath, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pairs.append(row)
    return pairs


def compute_molecular_descriptors(smiles: str) -> dict[str, float | int | bool]:
    """Compute basic molecular descriptors from SMILES (no RDKit needed).

    Args:
        smiles: SMILES string representation of the molecule.

    Returns:
        Dictionary with keys: heavy_atoms, ring_count, aromatic, hbd_est, hba_est, mw_est.
    """
    heavy_atoms = sum(1 for c in smiles if c.isalpha() and c.isupper())
    num_rings = smiles.count("1") + smiles.count("2") + smiles.count("3")
    has_aromatic = "c" in smiles.lower() and any(c.islower() for c in smiles if c.isalpha())
    hbd = smiles.count("O") + smiles.count("N") - smiles.count("(=O)")
    hba = smiles.count("O") + smiles.count("N")
    mw_estimate = heavy_atoms * 14.0 + num_rings * 2.0

    return {
        "heavy_atoms": heavy_atoms,
        "ring_count": num_rings,
        "aromatic": has_aromatic,
        "hbd_est": max(0, hbd),
        "hba_est": hba,
        "mw_est": round(mw_estimate, 1),
    }


def lipinski_check(desc: dict[str, float | int | bool]) -> dict[str, bool]:
    """Simple Lipinski Rule-of-Five check.

    Args:
        desc: Molecular descriptor dictionary from compute_molecular_descriptors.

    Returns:
        Dictionary with MW/HBD/HBA threshold checks and passes_ro5 key.
    """
    # Lipinski's Rule of Five predicts oral bioavailability: molecules must stay within
    # MW/HBD/HBA thresholds to be absorbed through the intestinal membrane.
    return {
        "MW <= 500": desc["mw_est"] <= 500,
        "HBD <= 5": desc["hbd_est"] <= 5,
        "HBA <= 10": desc["hba_est"] <= 10,
        "passes_ro5": (desc["mw_est"] <= 500 and desc["hbd_est"] <= 5 and desc["hba_est"] <= 10),
    }


def mock_binding_prediction(smiles: str, protein_name: str) -> float:
    """Mock binding affinity prediction (deterministic hash-based).

    Args:
        smiles: SMILES string of the ligand.
        protein_name: Name or identifier of the target protein.

    Returns:
        Predicted pKd value (higher = tighter binding), typically in range 4.0–10.0.
    """
    # pKd = -log10(Kd): higher values mean tighter binding. Drugs typically need
    # pKd >= 6 (nanomolar affinity) to be therapeutically effective.
    combined = smiles + protein_name
    h = sum(ord(c) * (i + 1) for i, c in enumerate(combined))
    return 4.0 + (h % 60) / 10.0  # pKd range 4.0–10.0


def main() -> int:
    """DualBind example main entry point.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(description="DualBind Binding Affinity Prediction")
    parser.add_argument("--data", type=str,
                        default=str(DATA_DIR / "protein_ligand_pairs.csv"),
                        help="Path to protein-ligand pairs CSV")
    args = parser.parse_args()

    print("=" * 70)
    print("DualBind - Protein-Ligand Binding Affinity Prediction")
    print("=" * 70)

    # ── 1. Load data ───────────────────────────────────────────────────
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] Data file not found: {data_path}")
        return 1

    pairs = load_pairs(str(data_path))
    print(f"\nLoaded {len(pairs)} protein-ligand pairs from {data_path.name}")

    # ── 2. Molecular analysis ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Ligand Molecular Analysis")
    print("=" * 70)

    for pair in pairs:
        smiles = pair["ligand_smiles"]
        name = pair["ligand_name"]
        desc = compute_molecular_descriptors(smiles)
        ro5 = lipinski_check(desc)

        print(f"\n  {name} ({pair['pdb_id']})")
        print(f"    SMILES       : {smiles}")
        print(f"    Heavy atoms  : {desc['heavy_atoms']}")
        print(f"    Rings        : {desc['ring_count']}")
        print(f"    Aromatic     : {'Yes' if desc['aromatic'] else 'No'}")
        print(f"    Est. MW      : {desc['mw_est']}")
        print(f"    Lipinski Ro5 : {'PASS' if ro5['passes_ro5'] else 'FAIL'}")

    # ── 3. Binding affinity prediction ─────────────────────────────────
    print("\n" + "=" * 70)
    print("Binding Affinity Predictions")
    print("=" * 70)
    print(f"\n  {'Ligand':<20} {'Protein':<20} {'True pKd':>10} {'Pred pKd':>10} {'Error':>8}")
    print(f"  {'-'*20} {'-'*20} {'-'*10} {'-'*10} {'-'*8}")

    total_error = 0.0
    for pair in pairs:
        true_pkd = float(pair["binding_affinity_pKd"])
        pred_pkd = mock_binding_prediction(pair["ligand_smiles"], pair["protein_name"])
        error = abs(true_pkd - pred_pkd)
        total_error += error

        print(f"  {pair['ligand_name']:<20} {pair['protein_name']:<20} "
              f"{true_pkd:>10.2f} {pred_pkd:>10.2f} {error:>8.2f}")

    mae = total_error / len(pairs) if pairs else 0.0
    print(f"\n  Mean Absolute Error (MAE): {mae:.2f} pKd units")
    print(f"  (Mock predictions – real model will be much better)")

    # ── 4. Binding classification ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("Binding Strength Classification")
    print("=" * 70)

    for pair in pairs:
        pkd = float(pair["binding_affinity_pKd"])
        if pkd >= 8.0:
            strength = "STRONG"
        elif pkd >= 6.0:
            strength = "MODERATE"
        else:
            strength = "WEAK"
        print(f"  {pair['ligand_name']:<20} -> {pair['protein_name']:<20} "
              f"pKd={pkd:.1f}  [{strength}]")

    # ── 5. Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  Pairs analyzed : {len(pairs)}")
    print(f"  Unique proteins: {len(set(p['protein_name'] for p in pairs))}")
    print(f"  Unique ligands : {len(set(p['ligand_name'] for p in pairs))}")

    print("\n[INFO] For full DualBind model inference:")
    print("  cd projects/06-dualbind")
    print("  python predict.py --pdb <pdb_file> --sdf <ligand_file>")
    print("  See project README for checkpoint downloads")

    print("\n[SUCCESS] DualBind example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
