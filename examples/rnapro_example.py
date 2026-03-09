#!/usr/bin/env python3
"""
RNAPro - RNA 3D Structure Prediction Example

Predicts 3D structures of RNA molecules from nucleotide sequences,
leveraging geometric deep learning and equivariant neural networks.

Environment: conda activate rnapro
Data:        data/rnapro/rna_sequences.fasta

Usage:
    python examples/rnapro_example.py
    python examples/rnapro_example.py --fasta data/rnapro/rna_sequences.fasta
"""

# ============================================================
# Equivariant Neural Network
# for RNA 3D Structure Prediction (RNAPro)
# ============================================================
#
# Description:
#   An equivariant neural network that predicts RNA 3D structures
#   from nucleotide sequences via distance/angle prediction.
#
# ---------- Model Architecture Details ----------
#
#   Neural Network Architecture:
#   - Input: RNA sequence one-hot (A/U/G/C) + MSA co-evolution features
#   - Equivariant network: SE(3)-equivariant layers (Tensor Field Networks variant)
#     Each layer processes scalar (l=0), vector (l=1), tensor (l=2) features
#   - Spherical harmonics tensor product: CG coupling of irreducible representations
#   - Output heads: distance matrix prediction + torsion angle prediction
#
#   SE(3)-Equivariant Operations:
#   - Equivariance: f(R*x) = D(R) * f(x), where D(R) is Wigner-D matrix
#   - Spherical harmonics Y_l^m: orthogonal basis on sphere
#   - Tensor product: CG coefficients couple two features
#
#   cuEquivariance GPU Acceleration:
#   - Tensor product is the computational bottleneck: O(L^3), L = max angular momentum
#   - cuEquivariance: CUDA kernels for tensor products, 10-100x faster than naive
#   - Optimizations: precomputed CG coefficients, fused ops, shared memory
#
#   All-Atom Prediction:
#   - Sugar atoms: C1'-C5', O2'-O5' (ribose ring)
#   - Base atoms: purines (A,G) ~9 heavy atoms, pyrimidines (U,C) ~6
#   - Phosphate: P, OP1, OP2
#   - ~20-23 heavy atoms per nucleotide (much more complex than protein residues)
#
#   Loss Functions:
#   - Distance loss: CE on binned inter-nucleotide distances
#   - Angle loss: MSE on backbone torsion angles
#   - FAPE loss: frame-aligned point error for 3D coordinate accuracy
#
#   Training Strategy:
#   - Data: high-resolution RNA structures from PDB (~3000+ structures)
#   - MSA: homolog search against Rfam/RNAcentral databases
#   - Augmentation: SE(3) equivariance provides automatic rotation augmentation
#   - Multi-scale: predict coarse-grained (P-P) distances first, then all-atom
#
# ---------- Core Algorithm ----------
#
#   From distance/angle to 3D coordinates:
#   - 1) Predict inter-nucleotide distance matrix D(i,j) and torsion angles
#   - 2) MDS or constraint satisfaction to get initial 3D coordinates
#   - 3) Refine with predicted torsion angle constraints
#   - 4) All-atom: reconstruct sugar + base atoms from backbone + ideal geometry
#
#   Message passing in equivariant network:
#   - Node features: scalars + vectors + higher-order tensors
#   - Messages: spherical tensor product coupling of neighbor features
#   - Aggregation: equivariant summation preserves symmetry
#
# ---------- Innovation ----------
#
#   - cuEquivariance provides massive speedup for equivariant operations:
#     custom CUDA kernels achieve 10-100x speedup over standard implementations,
#     enabling large-scale RNA structure prediction
#   - All-atom RNA prediction: unlike proteins where Ca suffices, RNA sugar
#     rings and bases require finer all-atom modeling (~20 atoms/nt vs ~8/residue)
#   - Complex tertiary structures: pseudoknots, three-way junctions, and other
#     non-nested motifs cannot be captured by 2D structure methods; 3D equivariant
#     network models them directly
#
# ---------- Detailed Architecture Diagram ----------
#
#   RNA Sequence: "GGGAAACCC..."
#       |
#       v
#   +-------------------------------+
#   | Input Encoding                |
#   |  - One-hot (A/U/G/C)         |  4-dim per nucleotide
#   |  - MSA co-evolution features  |  From Rfam/RNAcentral search
#   |  - Positional encoding        |  Sequence position
#   +-------------------------------+
#       |
#       v
#   +-------------------------------+
#   | SE(3)-Equivariant Network     |  Built with cuEquivariance library
#   |  +-------------------------+  |
#   |  | Layer 1: Tensor Product |  |  Y_l^m basis, CG coupling
#   |  | (l=0,1,2 features)     |  |  CUDA-accelerated kernel
#   |  +-------------------------+  |
#   |  | Layer 2: Message Pass   |  |  Aggregate neighbor features
#   |  | (equivariant agg)      |  |  SE(3)-equivariant summation
#   |  +-------------------------+  |
#   |  | ...                     |  |
#   |  +-------------------------+  |
#   |  | Layer N: Final features |  |  Per-nucleotide embeddings
#   |  +-------------------------+  |
#   +-------------------------------+
#       |
#       +----------+----------+
#       |                     |
#       v                     v
#   +-------------------+ +-------------------+
#   | Distance Head     | | Angle Head        |
#   | D(i,j) matrix     | | Backbone torsions |
#   | (binned CE loss)  | | (MSE loss)        |
#   +-------------------+ +-------------------+
#       |                     |
#       +----------+----------+
#                  |
#                  v
#   +-------------------------------+
#   | 3D Coordinate Optimization    |  MDS / constraint satisfaction
#   | (from D matrix + angles)      |  Iterative refinement
#   +-------------------------------+
#                  |
#                  v
#   +-------------------------------+
#   | All-Atom Reconstruction       |
#   |  - Phosphate: P, OP1, OP2    |  From backbone frames
#   |  - Sugar: C1'-C5', O2'-O5'   |  Ribose ring geometry
#   |  - Base: purine/pyrimidine   |  Planar base atoms
#   +-------------------------------+
#                  |
#                  v
#   RNA 3D Structure (PDB format, all heavy atoms, ~20 atoms/nt)
#
# ============================================================

import argparse
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "rnapro"

# Nucleotide properties
NT_PROPERTIES = {
    "A": {"name": "Adenine",  "type": "purine",     "mw": 347.2, "pairs_with": "U"},
    "U": {"name": "Uracil",  "type": "pyrimidine",  "mw": 324.2, "pairs_with": "A"},
    "G": {"name": "Guanine", "type": "purine",     "mw": 363.2, "pairs_with": "C"},
    "C": {"name": "Cytosine","type": "pyrimidine",  "mw": 323.2, "pairs_with": "G"},
}

# RNA secondary structure motifs
KNOWN_MOTIFS = {
    "GNRA": "tetraloop",
    "UNCG": "tetraloop",
    "CUUG": "tetraloop",
    "GAAA": "GNRA tetraloop",
    "GAGA": "GNRA tetraloop",
}


def parse_fasta(filepath: str) -> list[dict[str, str]]:
    """Parse FASTA file into records with header and sequence.

    Args:
        filepath: Path to FASTA file.

    Returns:
        List of dicts with "header" and "sequence" keys per record.
    """
    records: list[dict[str, str]] = []
    header, seq_parts = "", []
    with open(filepath, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append({"header": header, "sequence": "".join(seq_parts)})
                header = line[1:]
                seq_parts = []
            elif line:
                seq_parts.append(line.upper().replace("T", "U"))
    if header:
        records.append({"header": header, "sequence": "".join(seq_parts)})
    return records


def analyze_rna_sequence(seq: str) -> dict[str, int | float | dict[str, int]]:
    """Compute RNA sequence composition and stability-related properties.

    Args:
        seq: RNA nucleotide sequence string (A/U/G/C).

    Returns:
        Dict with length, composition, gc_content, purine_fraction, and mw_da.
    """
    # GC content reflects RNA thermostability: G-C pairs form 3 hydrogen bonds (vs 2 for A-U),
    # so higher GC means more stable secondary structures and higher melting temperature.
    comp = {nt: seq.count(nt) for nt in "AUGC"}
    gc_content = (comp.get("G", 0) + comp.get("C", 0)) / max(len(seq), 1)
    purine_frac = (comp.get("A", 0) + comp.get("G", 0)) / max(len(seq), 1)
    mw = sum(NT_PROPERTIES.get(nt, {}).get("mw", 0) for nt in seq)

    return {
        "length": len(seq),
        "composition": comp,
        "gc_content": round(gc_content, 3),
        "purine_fraction": round(purine_frac, 3),
        "mw_da": round(mw, 1),
    }


def predict_base_pairs(seq: str) -> list[tuple[int, int]]:
    """Predict base pairs using a greedy Nussinov-like heuristic.

    Args:
        seq: RNA nucleotide sequence string (A/U/G/C).

    Returns:
        Sorted list of (i, j) base-pair indices (0-based).
    """
    # Nussinov approach: maximize base pairs with min loop size >= 4 to avoid
    # steric clashes -- short hairpin loops are physically impossible in RNA.
    n = len(seq)
    pairs = []
    paired = set()
    complement = {"A": "U", "U": "A", "G": "C", "C": "G"}

    # Scan for stem regions (min loop size = 4)
    for gap in range(n - 5, 3, -1):
        for i in range(n - gap):
            j = i + gap
            if i not in paired and j not in paired:
                if seq[j] == complement.get(seq[i], ""):
                    pairs.append((i, j))
                    paired.add(i)
                    paired.add(j)

    return sorted(pairs)


def classify_rna_type(header: str, length: int) -> str:
    """Classify RNA type from header keywords and sequence length.

    Args:
        header: FASTA header or description string.
        length: Sequence length in nucleotides.

    Returns:
        One of: tRNA, rRNA, Ribozyme, Riboswitch, tmRNA, Small ncRNA,
        Medium ncRNA, or Long ncRNA.
    """
    h = header.lower()
    if "trna" in h:
        return "tRNA"
    elif "rrna" in h or "ribosomal" in h:
        return "rRNA"
    elif "ribozyme" in h:
        return "Ribozyme"
    elif "riboswitch" in h:
        return "Riboswitch"
    elif "tmrna" in h:
        return "tmRNA"
    elif length < 30:
        return "Small ncRNA"
    elif length < 200:
        return "Medium ncRNA"
    else:
        return "Long ncRNA"


def find_motifs(seq: str) -> list[dict[str, int | str]]:
    """Scan sequence for known short RNA structural motifs.

    Args:
        seq: RNA nucleotide sequence string (A/U/G/C).

    Returns:
        List of dicts with "motif", "name", and "position" keys.
    """
    found: list[dict[str, int | str]] = []
    for motif, name in KNOWN_MOTIFS.items():
        pos = 0
        while True:
            idx = seq.find(motif, pos)
            if idx == -1:
                break
            found.append({"motif": motif, "name": name, "position": idx})
            pos = idx + 1
    return found


def main() -> int:
    """Main entry point for RNAPro RNA 3D structure prediction.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(description="RNAPro RNA 3D Structure Prediction")
    parser.add_argument("--fasta", type=str,
                        default=str(DATA_DIR / "rna_sequences.fasta"),
                        help="Path to FASTA file with RNA sequences")
    args = parser.parse_args()

    print("=" * 70)
    print("RNAPro - RNA 3D Structure Prediction")
    print("=" * 70)

    # ── 1. Load sequences ──────────────────────────────────────────────
    fasta_path = Path(args.fasta)
    if not fasta_path.exists():
        print(f"[ERROR] FASTA file not found: {fasta_path}")
        return 1

    rnas = parse_fasta(str(fasta_path))
    print(f"\nLoaded {len(rnas)} RNA sequences from {fasta_path.name}")

    # ── 2. Sequence analysis ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RNA Sequence Analysis")
    print("=" * 70)

    for rna in rnas:
        name = rna["header"].split("|")[0].strip()
        seq = rna["sequence"]
        props = analyze_rna_sequence(seq)
        rna_type = classify_rna_type(rna["header"], len(seq))

        print(f"\n  {'-' * 60}")
        print(f"  {name}")
        print(f"    Type       : {rna_type}")
        print(f"    Length     : {props['length']} nt")
        print(f"    GC content : {props['gc_content']:.1%}")
        print(f"    Purine frac: {props['purine_fraction']:.1%}")
        print(f"    MW         : {props['mw_da']:,.1f} Da")
        print(f"    Composition: A={props['composition']['A']} "
              f"U={props['composition']['U']} "
              f"G={props['composition']['G']} "
              f"C={props['composition']['C']}")

    # ── 3. Secondary structure prediction ──────────────────────────────
    print("\n" + "=" * 70)
    print("Base Pair Prediction (Nussinov Heuristic)")
    print("=" * 70)

    for rna in rnas[:4]:
        name = rna["header"].split("|")[0].strip()
        seq = rna["sequence"]
        pairs = predict_base_pairs(seq)
        paired_frac = len(pairs) * 2 / max(len(seq), 1)

        print(f"\n  {name} ({len(seq)} nt)")
        print(f"    Base pairs   : {len(pairs)}")
        print(f"    Paired frac  : {paired_frac:.1%}")
        if pairs[:5]:
            print(f"    First 5 pairs: {pairs[:5]}")

    # ── 4. Structural motif scanning ───────────────────────────────────
    print("\n" + "=" * 70)
    print("Structural Motif Scanning")
    print("=" * 70)

    for rna in rnas:
        name = rna["header"].split("|")[0].strip()
        motifs = find_motifs(rna["sequence"])
        if motifs:
            print(f"\n  {name}:")
            for m in motifs:
                print(f"    [{m['position']:>3d}] {m['motif']} -> {m['name']}")
        else:
            print(f"\n  {name}: No known motifs found")

    # ── 5. 3D structure overview ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("RNAPro 3D Structure Prediction Overview")
    print("=" * 70)
    print("""
  RNAPro predicts RNA 3D structures by:

  1. Encoding sequence with equivariant neural network
  2. Predicting inter-nucleotide distances and angles
  3. Optimizing 3D coordinates via SE(3) equivariant layers
  4. Refining with physical energy minimization

  Key features:
  - Uses cuEquivariance for GPU-accelerated computations
  - Handles complex tertiary structures (pseudoknots, junctions)
  - Predicts all-atom coordinates (sugar, base, phosphate)
  - Trained on experimentally determined RNA structures
""")

    # ── 6. Summary ─────────────────────────────────────────────────────
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    total_nt = sum(len(r["sequence"]) for r in rnas)
    types = {}
    for r in rnas:
        t = classify_rna_type(r["header"], len(r["sequence"]))
        types[t] = types.get(t, 0) + 1

    print(f"  RNAs analyzed    : {len(rnas)}")
    print(f"  Total nucleotides: {total_nt}")
    print(f"  RNA types        : {types}")

    print("\n[INFO] For full RNAPro 3D prediction:")
    print("  cd projects/01-rnapro")
    print("  python predict.py --fasta <input.fasta> --output <output_dir>")
    print("  See project README for model checkpoints")

    print("\n[SUCCESS] RNAPro example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
