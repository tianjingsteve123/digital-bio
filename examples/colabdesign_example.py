#!/usr/bin/env python3
"""
ColabDesign - Protein Design with AlphaFold/RoseTTAFold Example

Demonstrates computational protein design concepts: sequence optimization,
structure scoring, and design strategies using ColabDesign's framework.

Environment: conda activate colabdesign
Data:        data/colabdesign/design_targets.csv
             data/colabdesign/scaffold_sequences.fasta

Usage:
    python examples/colabdesign_example.py
"""

# ============================================================
# ColabDesign Protein Computational Design Platform
# AfDesign: Differentiable Protein Design through AlphaFold
# ============================================================
#
# Description:
#   ColabDesign is a protein design platform using AlphaFold,
#   RoseTTAFold, and ProteinMPNN. Makes protein design
#   accessible to all via Google Colab notebooks.
#
# ---------- Model Architecture Details ----------
#
#   AfDesign core: Differentiable structure prediction:
#   - AlphaFold as a differentiable module: sequence -> AF2 -> structure -> loss -> backprop
#   - Sequence represented as continuous "soft" amino acid probabilities (20-dim softmax)
#   - Gumbel-softmax or straight-through estimator enables differentiable discrete selection
#
#   Hallucination Mode:
#   - Start from random sequence, optimize so AlphaFold predicts a confident fold
#   - Loss: maximize pLDDT (predicted LDDT) + minimize pAE (predicted alignment error)
#
#   Fixed Backbone (Inverse Folding) Mode:
#   - Given target 3D structure, find optimal sequence that folds into it
#   - Loss: RMSD between AlphaFold-predicted structure and target backbone
#
#   ProteinMPNN / Message-Passing NN for Inverse Folding:
#   - Message-passing neural network on the 3D backbone coordinate graph
#   - Edge features: inter-residue distance, orientation, dihedral angles
#   - Output: per-position amino acid probability P(aa_i | structure)
#
#   Loss Functions:
#   - pLDDT loss: maximize per-residue confidence
#   - FAPE loss: frame-aligned point error
#   - pAE loss: minimize predicted alignment error
#   - MPNN loss: cross-entropy on amino acid prediction
#
#   Training/Optimization Strategy:
#   - Three-stage design: soft -> hard -> PSSM
#     Stage 1 (soft): continuous relaxation with temp annealing
#     Stage 2 (hard): Gumbel-softmax for discrete sampling
#     Stage 3 (PSSM): PSSM-constrained sequence refinement
#   - 100-300 Adam steps per stage
#
# ---------- Core Algorithm ----------
#
#   Core idea of differentiable design:
#   - Traditional design uses MCMC in discrete sequence space -- inefficient
#   - AfDesign relaxes sequence to continuous probabilities, computes gradients
#     through AlphaFold, and optimizes via gradient descent
#   - Key: AlphaFold's Evoformer and Structure Module must be fully differentiable
#
# ---------- Innovation ----------
#
#   - Makes AlphaFold differentiable for gradient-based design: first to "invert"
#     a structure prediction network for design purposes
#   - Three-stage annealing: gradually converges from continuous to discrete,
#     avoiding gradient vanishing and local optima
#   - Unified platform: single framework supports hallucination, fixbb, binder,
#     inverse folding, and more design protocols
#
# ---------- Detailed Architecture Diagram ----------
#
#   === Hallucination Mode ===
#
#   +-------------------+
#   | Random Sequence   |  20-dim soft probabilities per position
#   | (soft, continuous)|
#   +-------------------+
#       |
#       v
#   +-------------------+     +-----------------------+
#   | MSA Construction  | --> | Evoformer (48 blocks) |
#   | (single-seq MSA)  |     | row/col attention     |
#   +-------------------+     | pair representation   |
#                             +-----------------------+
#                                 |
#                                 v
#                             +-----------------------+
#                             | Structure Module      |  IPA attention
#                             | (8 blocks)            |  predict (N,CA,C,O) coords
#                             +-----------------------+
#                                 |
#                                 v
#                             +-----------------------+
#                             | Loss: pLDDT + pAE     |
#                             +-----------------------+
#                                 |
#                                 v (backprop gradient)
#                             +-----------------------+
#                             | Update Sequence       |  Adam optimizer on soft probs
#                             | (gradient ascent)     |  soft -> hard -> PSSM stages
#                             +-----------------------+
#
#   === Inverse Folding (ProteinMPNN) ===
#
#   +-------------------+
#   | Target Structure  |  (N, CA, C, O) coordinates from PDB
#   | (backbone coords) |
#   +-------------------+
#       |
#       v
#   +-------------------+
#   | k-NN Graph        |  k=30 nearest residues by CA distance
#   | Construction      |  Edges: distance, direction, dihedral
#   +-------------------+
#       |
#       v
#   +-------------------+
#   | MPNN Encoder      |  3 layers message passing
#   | (message passing) |  m_ij = MLP(h_i, h_j, e_ij)
#   +-------------------+
#       |
#       v
#   +-------------------+
#   | Autoregressive    |  P(aa_i | aa_<i, structure)
#   | Decoder           |  Sample or argmax per position
#   +-------------------+
#       |
#       v
#   Designed Sequence(s)
#
# ============================================================

import csv
import sys
from pathlib import Path
from collections import Counter

DATA_DIR = Path(__file__).parent.parent / "data" / "colabdesign"

AA_PROPERTIES = {
    "A": {"name": "Ala", "mw": 89.1,  "hydro": 1.8,  "ss_pref": "helix"},
    "R": {"name": "Arg", "mw": 174.2, "hydro": -4.5, "ss_pref": "helix"},
    "N": {"name": "Asn", "mw": 132.1, "hydro": -3.5, "ss_pref": "turn"},
    "D": {"name": "Asp", "mw": 133.1, "hydro": -3.5, "ss_pref": "turn"},
    "C": {"name": "Cys", "mw": 121.2, "hydro": 2.5,  "ss_pref": "coil"},
    "E": {"name": "Glu", "mw": 147.1, "hydro": -3.5, "ss_pref": "helix"},
    "Q": {"name": "Gln", "mw": 146.1, "hydro": -3.5, "ss_pref": "helix"},
    "G": {"name": "Gly", "mw": 75.0,  "hydro": -0.4, "ss_pref": "turn"},
    "H": {"name": "His", "mw": 155.2, "hydro": -3.2, "ss_pref": "coil"},
    "I": {"name": "Ile", "mw": 131.2, "hydro": 4.5,  "ss_pref": "sheet"},
    "L": {"name": "Leu", "mw": 131.2, "hydro": 3.8,  "ss_pref": "helix"},
    "K": {"name": "Lys", "mw": 146.2, "hydro": -3.9, "ss_pref": "helix"},
    "M": {"name": "Met", "mw": 149.2, "hydro": 1.9,  "ss_pref": "helix"},
    "F": {"name": "Phe", "mw": 165.2, "hydro": 2.8,  "ss_pref": "sheet"},
    "P": {"name": "Pro", "mw": 115.1, "hydro": -1.6, "ss_pref": "turn"},
    "S": {"name": "Ser", "mw": 105.1, "hydro": -0.8, "ss_pref": "turn"},
    "T": {"name": "Thr", "mw": 119.1, "hydro": -0.7, "ss_pref": "sheet"},
    "W": {"name": "Trp", "mw": 204.2, "hydro": -0.9, "ss_pref": "coil"},
    "Y": {"name": "Tyr", "mw": 181.2, "hydro": -1.3, "ss_pref": "coil"},
    "V": {"name": "Val", "mw": 117.1, "hydro": 4.2,  "ss_pref": "sheet"},
}


def parse_fasta(filepath: str) -> list[tuple[str, str]]:
    """Parse a FASTA file into (header, sequence) tuples.

    Args:
        filepath: Path to FASTA file.

    Returns:
        List of (header, sequence) tuples.
    """
    records = []
    header, seq_parts = "", []
    with open(filepath, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append((header, "".join(seq_parts)))
                header = line[1:]
                seq_parts = []
            elif line:
                seq_parts.append(line)
    if header:
        records.append((header, "".join(seq_parts)))
    return records


def load_targets(filepath: str) -> list[dict[str, str]]:
    """Load design targets from a CSV file.

    Args:
        filepath: Path to CSV file with design targets.

    Returns:
        List of dicts with column names as keys.
    """
    targets: list[dict[str, str]] = []
    with open(filepath, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            targets.append(row)
    return targets


def analyze_designability(sequence: str) -> dict[str, object]:
    """Estimate a simple designability score from sequence properties.

    Args:
        sequence: Amino acid sequence string (single-letter IUPAC codes).

    Returns:
        Dict with length, mw_kda, avg_hydropathy, core_ratio, net_charge,
        ss_composition, and design_score in [0, 1]. Empty dict if sequence is empty.
    """
    # Designability scoring rests on thermodynamic folding principles: core hydrophobic packing,
    # charge neutrality, and secondary-structure propensity together predict stable folding.
    if not sequence:
        return {}
    
    # Hydrophobicity profile
    hydro_values = [AA_PROPERTIES.get(aa, {}).get("hydro", 0) for aa in sequence]
    avg_hydro = sum(hydro_values) / len(hydro_values)
    
    # Core vs surface ratio (hydrophobic = core)
    core_residues = sum(1 for h in hydro_values if h > 0)
    surface_residues = len(sequence) - core_residues
    core_ratio = core_residues / len(sequence)
    
    # Secondary structure composition
    ss_counts = Counter(AA_PROPERTIES.get(aa, {}).get("ss_pref", "coil") for aa in sequence)
    
    # Charge balance
    pos_charge = sum(1 for aa in sequence if aa in "RKH")
    neg_charge = sum(1 for aa in sequence if aa in "DE")
    net_charge = pos_charge - neg_charge
    
    # Molecular weight
    mw = sum(AA_PROPERTIES.get(aa, {}).get("mw", 110) for aa in sequence)
    mw -= (len(sequence) - 1) * 18.02  # water loss
    
    # Design score (heuristic: good proteins have ~30-50% core, balanced charge)
    score = 0.0
    if 0.25 <= core_ratio <= 0.55:
        score += 0.3
    if abs(net_charge) <= len(sequence) * 0.15:
        score += 0.3
    if ss_counts.get("helix", 0) + ss_counts.get("sheet", 0) > len(sequence) * 0.4:
        score += 0.2
    if len(sequence) >= 10:
        score += 0.2
    
    return {
        "length": len(sequence),
        "mw_kda": round(mw / 1000, 2),
        "avg_hydropathy": round(avg_hydro, 2),
        "core_ratio": round(core_ratio, 2),
        "net_charge": net_charge,
        "ss_composition": dict(ss_counts),
        "design_score": round(score, 2),
    }


def mock_sequence_optimization(sequence: str, iterations: int = 5) -> str:
    """Simulate a tiny sequence optimization loop for educational output.

    Args:
        sequence: Initial amino acid sequence.
        iterations: Number of optimization steps.

    Returns:
        Optimized sequence string (may be identical if no improvements found).
    """
    # Mimics gradient descent on a protein fitness landscape: each step mutates one residue
    # and re-evaluates folding stability, analogous to AfDesign's differentiable optimization.
    print(f"\n  Optimizing sequence ({len(sequence)} residues)...")
    if not sequence:
        print("    Sequence is empty; skipping optimization.")
        return sequence

    current_seq = list(sequence)
    
    for i in range(iterations):
        # Mock: mutate one position per iteration
        pos = (i * 7) % len(current_seq)
        old_aa = current_seq[pos]
        # Pick a "better" amino acid (helix-former for stability)
        better = {"G": "A", "S": "T", "P": "A", "N": "Q", "D": "E"}.get(old_aa, old_aa)
        if better != old_aa:
            current_seq[pos] = better
        
        props = analyze_designability("".join(current_seq))
        print(f"    Iter {i+1}: score={props['design_score']:.2f} "
              f"core={props['core_ratio']:.2f} charge={props['net_charge']:+d}")
    
    return "".join(current_seq)


def main() -> int:
    """ColabDesign example main entry point.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    print("=" * 65)
    print("ColabDesign - Protein Design Platform")
    print("=" * 65)

    # -- 1. Load data --
    targets_path = DATA_DIR / "design_targets.csv"
    scaffolds_path = DATA_DIR / "scaffold_sequences.fasta"

    if not targets_path.exists():
        print(f"[ERROR] Data not found: {targets_path}")
        return 1

    targets = load_targets(str(targets_path))
    scaffolds = parse_fasta(str(scaffolds_path)) if scaffolds_path.exists() else []
    print(f"\nLoaded {len(targets)} design targets, {len(scaffolds)} scaffolds")

    # -- 2. Design target analysis --
    print("\n" + "=" * 65)
    print("Design Target Analysis")
    print("=" * 65)

    print(f"\n  {'Name':<18} {'Type':<18} {'Len':>5} {'MW(kDa)':>8} {'Score':>7}")
    print(f"  {'-'*18} {'-'*18} {'-'*5} {'-'*8} {'-'*7}")

    for target in targets:
        props = analyze_designability(target["sequence"])
        print(f"  {target['name']:<18} {target['design_type']:<18} "
              f"{props['length']:>5} {props['mw_kda']:>8.2f} {props['design_score']:>7.2f}")

    # -- 3. Scaffold biophysics --
    print("\n" + "=" * 65)
    print("Scaffold Biophysical Properties")
    print("=" * 65)

    for header, seq in scaffolds:
        name = header.split("|")[0].strip()
        props = analyze_designability(seq)
        ss = props["ss_composition"]

        print(f"\n  {name}")
        print(f"    Length     : {props['length']} residues")
        print(f"    MW         : {props['mw_kda']} kDa")
        print(f"    Hydropathy : {props['avg_hydropathy']:.2f}")
        print(f"    Core ratio : {props['core_ratio']:.0%}")
        print(f"    Net charge : {props['net_charge']:+d}")
        print(f"    SS content : helix={ss.get('helix',0)} sheet={ss.get('sheet',0)} "
              f"turn={ss.get('turn',0)} coil={ss.get('coil',0)}")

    # -- 4. Mock design optimization --
    print("\n" + "=" * 65)
    print("Sequence Optimization (Mock AfDesign)")
    print("=" * 65)

    for target in targets[:2]:
        print(f"\n  Target: {target['name']} ({target['design_type']})")
        print(f"  Original: {target['sequence'][:40]}...")
        optimized = mock_sequence_optimization(target["sequence"])
        mutations = sum(1 for a, b in zip(target["sequence"], optimized) if a != b)
        print(f"  Mutations: {mutations}")

    # -- 5. Design mode overview --
    print("\n" + "=" * 65)
    print("ColabDesign Modes Overview")
    print("=" * 65)
    print("""
  Mode              | Input              | Output            | Model
  ------------------|--------------------|-------------------|--------
  Hallucination     | Nothing            | New structure+seq | AfDesign
  Fixed Backbone    | Target structure   | Optimized seq     | AfDesign
  Binder Design     | Target protein     | Binder seq        | AfDesign
  Inverse Folding   | Structure          | Sequence(s)       | MPNN
  Diffusion         | Noise              | New structure     | RFdiff
""")

    # -- 6. Real ColabDesign usage --
    print("=" * 65)
    print("Real ColabDesign Usage")
    print("=" * 65)
    print("""
  # Install:
  pip install colabdesign

  # Hallucination (design from scratch):
  from colabdesign import mk_afdesign_model
  model = mk_afdesign_model(protocol="hallucination")
  model.prep_inputs(length=100)
  model.design_3stage()

  # Fixed backbone design:
  model = mk_afdesign_model(protocol="fixbb")
  model.prep_inputs(pdb_filename="target.pdb")
  model.design_3stage()

  # Binder design:
  model = mk_afdesign_model(protocol="binder")
  model.prep_inputs(pdb_filename="target.pdb", chain="A", binder_len=50)
  model.design_3stage()

  # ProteinMPNN inverse folding:
  from colabdesign.mpnn import mk_mpnn_model
  mpnn = mk_mpnn_model()
  mpnn.prep_inputs(pdb_filename="structure.pdb")
  mpnn.sample()
""")

    # -- 7. Summary --
    print("=" * 65)
    print("Summary")
    print("=" * 65)
    print(f"  Design targets : {len(targets)}")
    print(f"  Scaffolds      : {len(scaffolds)}")
    by_type = Counter(t["design_type"] for t in targets)
    for dt, count in by_type.items():
        print(f"    {dt}: {count}")

    print("\n[INFO] For full ColabDesign:")
    print("  https://github.com/sokrypton/ColabDesign")

    print("\n[SUCCESS] ColabDesign example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
