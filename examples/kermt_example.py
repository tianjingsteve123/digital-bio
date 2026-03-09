#!/usr/bin/env python3
"""
KERMT - Molecular Property Prediction with Pre-trained GNN Example

Predicts molecular properties (logP, solubility, activity) using graph
neural networks with knowledge-enhanced representations.

Environment: conda activate kermt
Data:        data/kermt/molecular_properties.csv

Usage:
    python examples/kermt_example.py
    python examples/kermt_example.py --data data/kermt/molecular_properties.csv
"""

# ============================================================
# Knowledge-Enhanced GNN for Molecular Property Prediction
# (KERMT)
# ============================================================
#
# Description:
#   A knowledge-enhanced graph neural network that predicts molecular
#   properties (logP, solubility, activity) via message passing.
#
# ---------- Model Architecture Details ----------
#
#   Neural Network Architecture:
#   - Encoder: Message-Passing Neural Network (MPNN) on molecular graph
#   - Each MPNN layer: message, aggregate, update (L=3-5 layers)
#   - After L layers, each node embedding encodes L-hop substructure
#   - Readout: attention-weighted pooling h_G = sum(alpha_i * h_i)
#   - Prediction head: task-specific MLP from graph embedding to property
#
#   Knowledge Enhancement:
#   - Pre-training: contrastive learning on large unlabeled molecule datasets
#   - Contrastive: augmented views of same molecule should have similar embeddings
#   - Knowledge distillation: functional group frequencies, reaction rules as supervision
#
#   Loss Functions:
#   - Pre-training: InfoNCE contrastive loss
#   - Fine-tune regression: MSE for logP/solubility
#   - Fine-tune classification: BCE for active/inactive
#
#   Training Strategy:
#   - Two-stage: contrastive pre-training on millions of unlabeled molecules,
#     then fine-tuning on hundreds to thousands of labeled molecules
#   - Multi-task learning: predict multiple properties simultaneously
#
# ---------- Core Algorithm ----------
#
#   Core of message passing:
#   - Each atom i collects messages from neighbors: m_ij = phi(h_i, h_j, e_ij)
#   - Aggregate: M_i = AGG({m_ij}), AGG = sum/mean/max
#   - Update: h_i^(l+1) = psi(h_i^(l), M_i), psi = GRU or MLP
#   - After L layers, graph-level readout: h_G = READOUT({h_i^(L)})
#
#   Knowledge distillation for few-shot learning:
#   - Teacher trained on large data, student (KERMT) mimics teacher embeddings
#   - Effect: pre-trained KERMT achieves good accuracy even with 100 labeled samples
#
# ---------- Innovation ----------
#
#   - Knowledge distillation from large chemical databases enhances few-shot
#     learning: the model predicts well even with limited labeled data
#   - Dual enhancement: contrastive pre-training (topology) + knowledge
#     distillation (chemistry rules) provides stronger inductive bias
#   - Multi-task shared encoder: gradient signals from different tasks
#     complement each other, improving generalization across all tasks
#
# ---------- Detailed Architecture Diagram ----------
#
#   SMILES: "CC(=O)Oc1ccccc1"
#       |
#       v
#   +-------------------------------+
#   | Molecular Graph Builder       |  atoms -> nodes, bonds -> edges
#   | (RDKit or cuik-molmaker)      |  node_feats, edge_feats, edge_index
#   +-------------------------------+
#       |
#       v
#   +-------------------------------+
#   | Initial Node Embedding        |  Atom type/charge/hybrid -> d_model dim
#   | + Edge Embedding              |  Bond type/conjugation -> d_edge dim
#   +-------------------------------+
#       |
#       v
#   +-------------------------------+
#   | MPNN Layer 1                  |  m_ij = MLP(h_i || h_j || e_ij)
#   |  Message -> Aggregate -> Upd  |  M_i = SUM({m_ij})
#   +-------------------------------+  h_i = GRU(h_i, M_i)
#       |
#       v
#   +-------------------------------+
#   | MPNN Layer 2 ... L            |  Repeat L-1 more times
#   |  (L = 3-5 layers typically)   |  Each layer expands receptive field by 1 hop
#   +-------------------------------+
#       |
#       v
#   +-------------------------------+
#   | Knowledge-Enhanced Module     |  Inject pre-trained chemical knowledge
#   |  - Contrastive embeddings     |  (functional group / reaction patterns)
#   |  - Knowledge distillation     |  Teacher -> Student embedding alignment
#   +-------------------------------+
#       |
#       v
#   +-------------------------------+
#   | Attention Pooling (Readout)   |  alpha_i = softmax(MLP(h_i))
#   |                               |  h_G = sum(alpha_i * h_i)
#   +-------------------------------+
#       |
#       +------+------+------+
#       |      |      |      |
#       v      v      v      v
#   [logP]  [Sol]  [Tox]  [Activity]   Task-specific MLP heads
#   (reg)   (reg)  (cls)   (cls)        (regression or classification)
#
# ============================================================

import argparse
import csv
import math
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "kermt"


def load_molecules(filepath: str) -> list[dict[str, str]]:
    """Load molecular property records from a CSV file.

    Args:
        filepath: Path to the CSV file with molecular property columns.

    Returns:
        List of dictionaries, one per row, with keys from CSV headers.
    """
    molecules: list[dict[str, str]] = []
    with open(filepath, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            molecules.append(row)
    return molecules


def smiles_to_graph_stats(smiles: str) -> dict[str, int]:
    """Extract lightweight graph statistics from a SMILES string.

    Args:
        smiles: SMILES string representation of the molecule.

    Returns:
        Dictionary with keys: num_atoms, num_explicit_bonds, num_rings, num_branches, num_aromatic.
    """
    # Molecules are naturally graphs (atoms=nodes, bonds=edges); graph representation
    # preserves topological connectivity, making it ideal for message-passing GNNs.
    atoms = sum(1 for c in smiles if c.isalpha() and (c.isupper() or c in "cnos"))
    bonds_explicit = smiles.count("=") + smiles.count("#")
    rings = sum(1 for c in smiles if c.isdigit())
    branches = smiles.count("(")
    aromatic = sum(1 for c in smiles if c.islower() and c.isalpha())

    return {
        "num_atoms": atoms,
        "num_explicit_bonds": bonds_explicit,
        "num_rings": rings // 2,
        "num_branches": branches,
        "num_aromatic": aromatic,
    }


def mock_gnn_embedding(smiles: str, dim: int = 8) -> list[float]:
    """Generate a mock molecular embedding (deterministic hash-based).

    Args:
        smiles: SMILES string of the molecule.
        dim: Embedding dimension. Defaults to 8.

    Returns:
        List of floating-point values representing the mock embedding vector.
    """
    # GNN message passing aggregates neighbor features at each layer; after k layers,
    # each node's embedding encodes its k-hop neighborhood -- capturing molecular context.
    embedding = []
    for i in range(dim):
        val = sum(ord(c) * (i + 1 + j) for j, c in enumerate(smiles))
        embedding.append(math.sin(val * 0.01) * 0.5)
    return embedding


def mock_property_prediction(smiles: str, target: str) -> float:
    """Return deterministic mock predictions for educational output.

    Args:
        smiles: SMILES string of the molecule.
        target: Property name: ``"logP"``, ``"solubility"``, or ``"activity"``.

    Returns:
        Mock predicted value for the specified target property.
    """
    h = sum(ord(c) for c in smiles + target)
    if target == "logP":
        return -1.0 + (h % 80) / 10.0
    elif target == "solubility":
        return -6.0 + (h % 80) / 10.0
    elif target == "activity":
        return (h % 100) / 100.0
    return 0.0


def main() -> int:
    """KERMT property prediction main entry point.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(description="KERMT Molecular Property Prediction")
    parser.add_argument("--data", type=str,
                        default=str(DATA_DIR / "molecular_properties.csv"),
                        help="Path to molecular properties CSV")
    args = parser.parse_args()

    print("=" * 70)
    print("KERMT - Molecular Property Prediction with Pre-trained GNN")
    print("=" * 70)

    # ── 1. Load data ───────────────────────────────────────────────────
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] Data file not found: {data_path}")
        return 1

    molecules = load_molecules(str(data_path))
    print(f"\nLoaded {len(molecules)} molecules from {data_path.name}")

    # ── 2. Graph representation ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Molecular Graph Representation")
    print("=" * 70)

    for mol in molecules[:6]:
        stats = smiles_to_graph_stats(mol["smiles"])
        print(f"\n  {mol['smiles']:<35} (logP={mol['logP']})")
        print(f"    Atoms: {stats['num_atoms']:3d}  Rings: {stats['num_rings']}  "
              f"Aromatic: {stats['num_aromatic']}  Branches: {stats['num_branches']}")

    # ── 3. GNN embedding ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("GNN Molecular Embeddings (Mock)")
    print("=" * 70)
    print("\n  KERMT uses message-passing neural networks to encode")
    print("  molecular graphs into fixed-size vector representations.\n")

    for mol in molecules[:4]:
        emb = mock_gnn_embedding(mol["smiles"])
        emb_str = " ".join(f"{v:+.3f}" for v in emb)
        print(f"  {mol['smiles']:<30} -> [{emb_str}]")

    # ── 4. Property prediction ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Property Predictions")
    print("=" * 70)

    print(f"\n  {'SMILES':<35} {'True logP':>10} {'Pred logP':>10} {'Activity':>10}")
    print(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*10}")

    for mol in molecules:
        true_logp = float(mol["logP"])
        pred_logp = mock_property_prediction(mol["smiles"], "logP")
        activity = mol["activity"]

        print(f"  {mol['smiles']:<35} {true_logp:>10.2f} {pred_logp:>10.2f} {activity:>10}")

    # ── 5. Solubility classification ───────────────────────────────────
    print("\n" + "=" * 70)
    print("Solubility Classification")
    print("=" * 70)

    class_counts = {"soluble": 0, "moderate": 0, "insoluble": 0}
    for mol in molecules:
        sol = mol["solubility_class"]
        class_counts[sol] = class_counts.get(sol, 0) + 1
        symbol = {"soluble": "[+]", "moderate": "[~]", "insoluble": "[-]"}.get(sol, "[ ]")
        print(f"  {symbol} {mol['smiles']:<35} {sol}")

    print(f"\n  Distribution: {class_counts}")

    # ── 6. Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    active = sum(1 for m in molecules if m["activity"] == "active")
    print(f"  Total molecules : {len(molecules)}")
    print(f"  Active compounds: {active}")
    print(f"  Inactive        : {len(molecules) - active}")
    print(f"  Embedding dim   : 8 (mock)")

    print("\n[INFO] For full KERMT model training and inference:")
    print("  cd projects/09-kermt")
    print("  python train.py --config configs/default.yaml")
    print("  See project README for dataset downloads")

    print("\n[SUCCESS] KERMT example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
