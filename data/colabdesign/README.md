# ColabDesign Sample Data

## What This Data Represents

Protein sequences used to benchmark **computational protein design** --
the inverse problem of structure prediction. Given a desired function or
fold, design an amino acid sequence that achieves it.

ColabDesign makes AlphaFold differentiable: it backpropagates through the
structure prediction network to optimize sequences via gradient descent,
replacing the traditional Monte Carlo sampling in discrete sequence space.

## Files

### scaffold_sequences.fasta

Five well-characterized miniproteins that serve as **design benchmarks**
in the protein engineering community:

| Protein | Residues | Fold | Why it matters |
|---------|----------|------|---------------|
| **Trp cage (TC5b)** | 20 | Compact cage | Smallest known protein that folds cooperatively. Gold standard for folding simulations and de novo design validation. |
| **Villin HP35** | 35 | Three-helix bundle | Fastest-folding natural protein (~5 us). Benchmark for both MD simulations and design: can you design a sequence that folds this fast? |
| **Chignolin** | 10 | Beta-hairpin | Designed 10-residue peptide that forms a stable hairpin. Tests minimal design: fewest residues, simplest fold. |
| **Protein G B1** | 56 | Alpha/beta | Immunoglobulin-binding domain from Streptococcus. Mixed alpha/beta topology tests design beyond all-helix targets. |
| **WW domain (YAP65)** | 32 | Three-strand beta-sheet | Recognizes proline-rich motifs in signaling. Tests design of protein-protein interaction interfaces. |

### design_targets.csv

Six design tasks spanning three ColabDesign protocols:

| Protocol | Concept | Example target |
|----------|---------|---------------|
| **Hallucination** | Start from random sequence; optimize until AlphaFold predicts a confident fold | trp_cage, chignolin |
| **Fixed backbone (fixbb)** | Given a target 3D structure, find the optimal sequence | villin_hp35, protein_g_b1, insulin_b |
| **Binder design** | Design a protein that binds a given target protein | ww_domain |

## Biological Significance

Protein design is the engineering counterpart of structure prediction.
Where AlphaFold answers "given a sequence, what structure does it fold into?",
ColabDesign answers the inverse: "given a desired structure or function,
what sequence should I make?"

This has direct applications in:

| Application | Impact |
|-------------|--------|
| **Therapeutic proteins** | Design enzymes, antibodies, and peptide drugs with tailored activity |
| **Vaccine antigens** | Stabilize viral spike proteins in pre-fusion conformation for better immune response |
| **Biosensors** | Design proteins that change fluorescence upon binding a target molecule |
| **Industrial enzymes** | Engineer thermostable enzymes for biofuel, detergent, or food processing |

## Why These Specific Proteins

These five miniproteins are the "MNIST of protein design" -- every new
design method is tested on them because:

1. They are small enough for rapid testing (10-56 residues).
2. Their structures are solved at high resolution (< 1.5 A).
3. They cover distinct fold classes (helix, sheet, mixed).
4. Extensive experimental data exists for validation.

## Source

Sequences from the Protein Data Bank (PDB). Design targets curated from the
ColabDesign and ProteinMPNN benchmark suites.
