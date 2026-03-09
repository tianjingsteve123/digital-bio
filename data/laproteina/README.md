# la-proteina Sample Sequences

## What This Data Represents

Seven protein sequences selected to benchmark **all-atom 3D structure
generation** -- the problem of producing physically realistic atomic
coordinates for every atom (backbone N, CA, C, O and all side-chain heavy
atoms) from sequence alone.

la-proteina uses **flow matching on the SE(3) manifold** -- a generative
model that learns to transform random coordinates into native-like structures
by integrating a learned velocity field over the space of rigid-body
transformations (rotations + translations).

## Sequences

| Protein | Residues | Fold | Biological role |
|---------|----------|------|-----------------|
| **Villin HP35** | 35 | Three-helix bundle | C-terminal headpiece of villin, an actin-bundling protein. Folds in ~5 us -- the fastest known natural folder. Benchmark for folding kinetics and structure prediction. |
| **Trp cage (TC5b)** | 20 | Compact cage | Designed miniprotein that buries a single tryptophan. 20 residues make it the smallest cooperatively folding protein, ideal for testing minimal structure generation. |
| **Chignolin** | 10 | Beta-hairpin | Designed 10-residue peptide (Honda et al. 2004). Smallest stable beta-structure; tests whether generators can produce hydrogen-bonded sheets at minimal size. |
| **Protein G B1** | 56 | Alpha/beta | Immunoglobulin-binding domain from Streptococcus. Mixed alpha-helix + beta-sheet topology -- harder to generate than all-helix proteins because sheet hydrogen bonds are long-range. |
| **Insulin chain A** | 21 | Two helices + disulfide | A-chain of human insulin. Stabilized by inter-chain disulfide bonds to the B-chain. Tests generation of cysteine-constrained conformations. |
| **Insulin chain B** | 30 | Helix + extended | B-chain of human insulin. Contains the receptor-binding surface. Together with chain A, insulin is the most commercially important recombinant protein. |
| **Ubiquitin** | 76 | Beta-grasp | Protein degradation tag. Conjugated to target proteins to signal proteasomal destruction. Its beta-grasp fold is one of the most conserved structures in eukaryotes. |
| **BPTI** | 58 | Disulfide-rich | Bovine pancreatic trypsin inhibitor. Three disulfide bonds create a rigid, knot-like topology. Classical test case for protein folding simulations since the 1970s. |

## Biological Significance

**All-atom structure generation** goes beyond backbone-only methods (Ca
trace) by predicting the positions of every heavy atom in each residue:

- **Backbone** (N, CA, C, O): defines the polypeptide chain path. 4 atoms
  per residue.
- **Side chains** (CB, CG, ...): determine chemical function. Average ~4
  heavy atoms per residue, but tryptophan has 10 and glycine has 0.

Why all-atom matters:

| Aspect | Backbone-only | All-atom |
|--------|--------------|----------|
| Drug binding site geometry | Approximate | Accurate -- can predict ligand contacts |
| Disulfide bonds | Cannot model | Correctly places CYS sulfur atoms |
| Enzyme active sites | Misses catalytic residues | Places catalytic atoms for mechanism studies |
| Molecular dynamics input | Requires reconstruction | Directly usable as MD starting structure |

## Downstream Applications

| Application | How la-proteina helps |
|-------------|----------------------|
| **De novo protein design** | Generate structures for novel sequences not in PDB |
| **Drug target modeling** | Produce all-atom binding pockets for docking |
| **Antibody engineering** | Generate CDR loop conformations with side-chain accuracy |
| **Conformational sampling** | Generate diverse conformers for ensemble docking |

## Why These Specific Proteins

They collectively test every challenge in structure generation:

- Helical bundles (villin, insulin A)
- Beta-sheets (chignolin, protein G B1)
- Disulfide bonds (insulin, BPTI)
- Minimal size (chignolin at 10 residues)
- Moderate size (ubiquitin at 76 residues)

## Source

Sequences from UniProt and the Protein Data Bank. High-resolution crystal
structures exist for all seven (resolution < 2.0 A), enabling direct
validation of generated coordinates.
