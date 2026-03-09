# ReaSyn Test Molecules

## What This Data Represents

Ten small organic molecules in SMILES notation used to demonstrate
**retrosynthetic analysis** -- the process of working backwards from a
target molecule to identify a sequence of chemical reactions that produce it
from commercially available building blocks.

ReaSyn uses a Transformer encoder-decoder to propose single-step
retrosynthetic disconnections, then iteratively refines the full synthesis
pathway via reaction-aware discrete diffusion.

## Molecules

| SMILES | Name | MW | Functional groups | Synthesis complexity |
|--------|------|----|-------------------|---------------------|
| CCO | Ethanol | 46 | Alcohol | Trivial -- purchasable building block |
| CC(=O)O | Acetic acid | 60 | Carboxylic acid | Trivial -- commodity chemical |
| c1ccccc1 | Benzene | 78 | Aromatic ring | Trivial -- petrochemical feedstock |
| CC(C)C(=O)O | Isobutyric acid | 88 | Branched acid | 1 step from isobutanol oxidation |
| CC(C)(C)O | tert-Butanol | 74 | Tertiary alcohol | 1 step from isobutylene hydration |
| CCC(=O)OCC | Ethyl propanoate | 102 | Ester | 1 step: Fischer esterification of propanoic acid + ethanol |
| c1ccc(O)cc1 | Phenol | 94 | Aromatic alcohol | Industrial: cumene process. 2-step from benzene. |
| CC(C)CC(=O)O | 3-Methylbutanoic acid | 102 | Branched acid | Oxidation of isovaleraldehyde |
| c1ccc(N)cc1 | Aniline | 93 | Aromatic amine | Reduction of nitrobenzene; key dye/pharmaceutical intermediate |
| CC(=O)Nc1ccccc1 | Acetanilide | 135 | Amide + aromatic | 1 step: acetylation of aniline. Historical antipyretic drug (1886). |

## Biological Significance

Retrosynthesis is the **planning problem** of chemistry. Given a desired
molecule (e.g., a drug candidate from GenMol), retrosynthesis answers:
"How do I actually make this in the lab?"

### The retrosynthesis tree

```
Target molecule (drug candidate)
    |
    v [disconnect amide bond]
Acid chloride + Amine          <- Step 1 (reverse)
    |              |
    v              v
Commercially     Commercially   <- Building blocks
available        available        (Sigma-Aldrich, Enamine)
```

Each step in the tree is a known chemical reaction run in reverse.
The search terminates when all leaf nodes are purchasable.

### Why this matters for drug development

| Problem | Without ReaSyn | With ReaSyn |
|---------|---------------|-------------|
| Synthesis feasibility | Discover molecule is unsynthesizable after months of design | Filter to synthesizable analogs before synthesis |
| Route planning | Expert chemist spends days/weeks per target | Propose routes in seconds |
| Cost estimation | Unknown until purchasing building blocks | Estimate from building block prices |
| Scale-up | Late discovery of scale-up bottlenecks | Identify problematic steps early |

## Why These Specific Molecules

The ten molecules are ordered by synthesis complexity:

1. **Trivial** (ethanol, acetic acid, benzene): purchasable directly; no
   retrosynthesis needed. Baseline test.
2. **One-step** (isobutyric acid, ethyl propanoate): single reaction from
   common reagents. Tests basic disconnection.
3. **Multi-step** (aniline from benzene: nitration then reduction, phenol
   via cumene process). Tests pathway planning.
4. **Drug-relevant** (acetanilide): historically the first synthetic
   antipyretic drug; demonstrates the amide disconnection strategy central
   to medicinal chemistry.

## File Format

Plain text, one SMILES string per line. SMILES (Simplified Molecular Input
Line Entry System) encodes molecular structure as a text string:

- Uppercase letters = atoms (C, N, O, etc.)
- Lowercase = aromatic atoms (c, n, o)
- Parentheses = branches
- `=` double bond, `#` triple bond
- Numbers = ring closures

## Source

Molecules selected from common organic chemistry textbook examples and the
ZINC building block catalog.
