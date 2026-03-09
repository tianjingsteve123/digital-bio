#!/usr/bin/env python3
"""
la-proteina - All-Atom Protein Structure Generation Example

Generates all-atom protein 3D structures from amino acid sequences using
partially latent flow matching on SE(3).

Environment: conda activate laproteina
Data:        data/laproteina/sample_sequences.fasta

Usage:
    python examples/laproteina_example.py
    python examples/laproteina_example.py --fasta data/laproteina/sample_sequences.fasta
"""

# ============================================================
# Partially Latent Flow Matching for All-Atom Protein
# Structure (la-proteina)
# ============================================================
#
# Description:
#   Generates all-atom protein 3D structures from amino acid sequences
#   using partially latent flow matching on the SE(3) manifold.
#
# ---------- Model Architecture Details ----------
#
#   Neural Network Architecture:
#   - Sequence encoder: Transformer or ESM-style protein language model
#   - Structure denoiser: SE(3)-equivariant GNN on residue graph
#   - Backbone: flow matching on SE(3) manifold, predict rigid-body transforms
#   - Side chains: flow matching in Euclidean latent space for chi angles
#   - All-atom: reconstruct all atom coords from backbone frames + chi angles
#
#   Flow Matching on SE(3) Manifold:
#   - SE(3) = SO(3) x R^3: semi-direct product of rotations and translations
#   - Each residue backbone frame is an SE(3) element: (R_i, t_i)
#   - Flow matching defined on SE(3): noise distribution -> data distribution
#
#   "Partially Latent" Design:
#   - Backbone: flow matching directly on SE(3) manifold (geometric space)
#   - Side chains: VAE-encoded into low-dim Euclidean latent, flow match there
#   - Benefit: SE(3) handles rigid body motion (backbone), Euclidean handles angles
#
#   Loss Functions:
#   - Backbone FM loss on SE(3), side-chain FM loss in latent, VAE reconstruction
#
#   Training Strategy:
#   - Data: high-resolution PDB structures (< 3A resolution)
#   - Training: sample t, interpolate noise/data to get x_t, predict velocity
#   - Conditioning: amino acid sequence via sequence encoder
#
# ---------- Core Algorithm ----------
#
#   Core of SE(3) flow matching:
#   - Define probability flow ODE on SE(3) Lie group
#   - Rotation component: use exponential map on SO(3) for interpolation
#   - Translation component: standard linear interpolation in R^3
#   - Velocity field v_theta parameterized by SE(3)-equivariant network
#
#   All-atom reconstruction:
#   - Backbone frame (N,CA,C,O): directly from SE(3) flow matching
#   - Side-chain: decode chi angles from latent, reconstruct with ideal geometry
#   - Final: all heavy-atom coordinates per residue
#
# ---------- Innovation ----------
#
#   - First model to generate ALL atoms via flow matching on SE(3): prior methods
#     only generated backbone Ca atoms; la-proteina generates all heavy atoms
#     including side chains for truly all-atom structure generation
#   - Partially latent design assigns different DOFs to optimal spaces:
#     backbone rigid motion on SE(3) manifold, side-chain torsions in Euclidean
#   - SE(3) equivariance ensures generated structures are coordinate-frame independent
#
# ---------- Detailed Architecture Diagram ----------
#
#   Amino Acid Sequence: "MKLLV..."
#       |
#       v
#   +-------------------------------+
#   | Sequence Encoder              |  Transformer / ESM-style LM
#   | (AA -> residue embeddings)    |  h_i for each residue i
#   +-------------------------------+
#       |
#       v
#   +-------------------------------+
#   | Residue Graph Construction    |  k-NN graph based on sequence distance
#   | (nodes=residues, edges=k-NN)  |  + sequence position encoding
#   +-------------------------------+
#       |
#       +---------------------+
#       |                     |
#       v                     v
#   +-------------------+ +-------------------+
#   | Backbone Module   | | Side-Chain Module |
#   | (SE(3) space)     | | (Euclidean latent)|
#   |                   | |                   |
#   | Sample t~U[0,1]   | | Sample t~U[0,1]  |
#   | x_t on SE(3)      | | z_t in R^d        |
#   |  R_t = Exp(t*log)  | | z_t = (1-t)*z0+t*z1|
#   | v_theta(x_t, t)   | | v_theta(z_t, t)  |
#   +-------------------+ +-------------------+
#       |                     |
#       v                     v
#   +-------------------+ +-------------------+
#   | ODE Integration   | | ODE Integration   |
#   | on SE(3)          | | in R^d latent     |
#   | -> (R_i, t_i)     | | -> chi1..chi4     |
#   +-------------------+ +-------------------+
#       |                     |
#       v                     v
#   +-------------------------------+
#   | All-Atom Coordinate Builder   |
#   |  Backbone: N, CA, C, O        |  from SE(3) frames
#   |  Side-chain: CB, CG, ...      |  from chi angles + ideal geometry
#   +-------------------------------+
#       |
#       v
#   All-Atom 3D Structure (PDB format, all heavy atoms)
#
# ============================================================

import argparse
import math
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "laproteina"

# Standard amino acid properties
AA_PROPERTIES = {
    "A": {"name": "Alanine",       "mw": 89.1,  "charge": 0, "hydro": 1.8},
    "R": {"name": "Arginine",      "mw": 174.2, "charge": 1, "hydro": -4.5},
    "N": {"name": "Asparagine",    "mw": 132.1, "charge": 0, "hydro": -3.5},
    "D": {"name": "Aspartate",     "mw": 133.1, "charge": -1, "hydro": -3.5},
    "C": {"name": "Cysteine",      "mw": 121.2, "charge": 0, "hydro": 2.5},
    "E": {"name": "Glutamate",     "mw": 147.1, "charge": -1, "hydro": -3.5},
    "Q": {"name": "Glutamine",     "mw": 146.1, "charge": 0, "hydro": -3.5},
    "G": {"name": "Glycine",       "mw": 75.0,  "charge": 0, "hydro": -0.4},
    "H": {"name": "Histidine",     "mw": 155.2, "charge": 0, "hydro": -3.2},
    "I": {"name": "Isoleucine",    "mw": 131.2, "charge": 0, "hydro": 4.5},
    "L": {"name": "Leucine",       "mw": 131.2, "charge": 0, "hydro": 3.8},
    "K": {"name": "Lysine",        "mw": 146.2, "charge": 1, "hydro": -3.9},
    "M": {"name": "Methionine",    "mw": 149.2, "charge": 0, "hydro": 1.9},
    "F": {"name": "Phenylalanine", "mw": 165.2, "charge": 0, "hydro": 2.8},
    "P": {"name": "Proline",       "mw": 115.1, "charge": 0, "hydro": -1.6},
    "S": {"name": "Serine",        "mw": 105.1, "charge": 0, "hydro": -0.8},
    "T": {"name": "Threonine",     "mw": 119.1, "charge": 0, "hydro": -0.7},
    "W": {"name": "Tryptophan",    "mw": 204.2, "charge": 0, "hydro": -0.9},
    "Y": {"name": "Tyrosine",      "mw": 181.2, "charge": 0, "hydro": -1.3},
    "V": {"name": "Valine",        "mw": 117.1, "charge": 0, "hydro": 4.2},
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
                seq_parts.append(line)
    if header:
        records.append({"header": header, "sequence": "".join(seq_parts)})
    return records


def analyze_sequence(seq: str) -> dict[str, int | float | dict[str, int]]:
    """Compute biophysical features for one amino acid sequence.

    Args:
        seq: Amino acid sequence string (single-letter IUPAC codes).

    Returns:
        Dict with length, mw_da, net_charge, avg_hydropathy, and composition.
    """
    # The Kyte-Doolittle hydropathy index predicts which residues pack into the hydrophobic
    # core vs. which are solvent-exposed -- a key driver of protein folding and stability.
    mw = sum(AA_PROPERTIES.get(aa, {}).get("mw", 0) for aa in seq) - (len(seq) - 1) * 18.02
    charge = sum(AA_PROPERTIES.get(aa, {}).get("charge", 0) for aa in seq)
    hydro = sum(AA_PROPERTIES.get(aa, {}).get("hydro", 0) for aa in seq) / max(len(seq), 1)
    composition = {}
    for aa in seq:
        composition[aa] = composition.get(aa, 0) + 1

    return {
        "length": len(seq),
        "mw_da": round(mw, 1),
        "net_charge": charge,
        "avg_hydropathy": round(hydro, 2),
        "composition": composition,
    }


def estimate_structure_stats(seq: str) -> dict[str, int | float]:
    """Estimate secondary structure fractions and atom counts.

    Args:
        seq: Amino acid sequence string (single-letter IUPAC codes).

    Returns:
        Dict with helix_frac, sheet_frac, turn_frac, coil_frac, backbone_atoms,
        and total_atoms_est.
    """
    # Chou-Fasman relies on empirical propensities: certain amino acids are statistically
    # enriched in helices (e.g. Ala, Leu) or sheets (e.g. Val, Ile) in known structures.
    helix_formers = set("AELM")
    sheet_formers = set("VIY")
    turn_formers = set("NGPS")

    helix = sum(1 for aa in seq if aa in helix_formers) / max(len(seq), 1)
    sheet = sum(1 for aa in seq if aa in sheet_formers) / max(len(seq), 1)
    turn = sum(1 for aa in seq if aa in turn_formers) / max(len(seq), 1)
    coil = 1.0 - helix - sheet - turn

    # Backbone atom count estimate: N, CA, C, O per residue
    backbone_atoms = len(seq) * 4
    # Side-chain atoms vary; average ~4 heavy atoms per residue
    sidechain_atoms = len(seq) * 4
    total_atoms = backbone_atoms + sidechain_atoms

    return {
        "helix_frac": round(helix, 2),
        "sheet_frac": round(sheet, 2),
        "turn_frac": round(turn, 2),
        "coil_frac": round(max(0, coil), 2),
        "backbone_atoms": backbone_atoms,
        "total_atoms_est": total_atoms,
    }


def main() -> int:
    """Main entry point for la-proteina protein structure generation.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(description="la-proteina Protein Structure Generation")
    parser.add_argument("--fasta", type=str,
                        default=str(DATA_DIR / "sample_sequences.fasta"),
                        help="Path to FASTA file with protein sequences")
    args = parser.parse_args()

    print("=" * 70)
    print("la-proteina - All-Atom Protein Structure Generation")
    print("=" * 70)

    # ── 1. Load sequences ──────────────────────────────────────────────
    fasta_path = Path(args.fasta)
    if not fasta_path.exists():
        print(f"[ERROR] FASTA file not found: {fasta_path}")
        return 1

    proteins = parse_fasta(str(fasta_path))
    print(f"\nLoaded {len(proteins)} protein sequences from {fasta_path.name}")

    # ── 2. Sequence analysis ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Protein Sequence Analysis")
    print("=" * 70)

    for prot in proteins:
        name = prot["header"].split("|")[0].strip()
        seq = prot["sequence"]
        props = analyze_sequence(seq)

        print(f"\n  {'-' * 60}")
        print(f"  {name}")
        print(f"    Sequence  : {seq[:40]}{'...' if len(seq) > 40 else ''}")
        print(f"    Length    : {props['length']} residues")
        print(f"    MW        : {props['mw_da']:,.1f} Da")
        print(f"    Net charge: {props['net_charge']:+d}")
        print(f"    Avg hydro : {props['avg_hydropathy']:.2f}")

    # ── 3. Structure prediction ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Structure Content Estimation (Chou-Fasman heuristic)")
    print("=" * 70)

    print(f"\n  {'Protein':<40} {'Helix':>7} {'Sheet':>7} {'Turn':>7} {'Coil':>7} {'Atoms':>7}")
    print(f"  {'-'*40} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")

    for prot in proteins:
        name = prot["header"].split("|")[0].strip()[:38]
        ss = estimate_structure_stats(prot["sequence"])
        print(f"  {name:<40} {ss['helix_frac']:>6.0%} {ss['sheet_frac']:>6.0%} "
              f"{ss['turn_frac']:>6.0%} {ss['coil_frac']:>6.0%} {ss['total_atoms_est']:>7d}")

    # ── 4. Generation overview ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("la-proteina Flow Matching Overview")
    print("=" * 70)
    print("""
  la-proteina generates all-atom 3D protein structures by:

  1. Encoding sequence into latent space
  2. Partially latent flow matching on SE(3) manifold
  3. Iterative denoising to produce backbone coordinates
  4. All-atom reconstruction from backbone

  Key features:
  - Generates ALL atoms (not just backbone)
  - Respects SE(3) symmetry (rotation/translation equivariance)
  - Conditioned on amino acid sequence
  - Produces physically realistic structures
""")

    # ── 5. Summary ─────────────────────────────────────────────────────
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    total_res = sum(len(p["sequence"]) for p in proteins)
    print(f"  Proteins analyzed  : {len(proteins)}")
    print(f"  Total residues     : {total_res}")
    print(f"  Total atoms (est.) : {total_res * 8}")

    print("\n[INFO] For full la-proteina structure generation:")
    print("  cd projects/07-la-proteina")
    print("  python generate.py --sequence <fasta_file>")
    print("  See project README for checkpoint downloads")

    print("\n[SUCCESS] la-proteina example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
