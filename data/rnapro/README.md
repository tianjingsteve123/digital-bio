# RNAPro RNA Sequences

## What This Data Represents

Eight RNA molecules spanning every major functional class of non-coding RNA.
These sequences benchmark **RNA 3D structure prediction** -- a problem
fundamentally harder than protein structure prediction because RNA:

1. Has fewer sequence homologs (smaller databases for MSA).
2. Forms complex tertiary contacts (pseudoknots, kissing loops) that violate
   nested base-pairing assumptions.
3. Has ~20 heavy atoms per nucleotide (vs ~8 per protein residue), making
   all-atom modeling more expensive.

## Sequences

| RNA | Type | Length | Biological function | Structural challenge |
|-----|------|--------|--------------------|-----------------------|
| **tRNA-Phe (yeast)** | tRNA | 76 nt | Carries phenylalanine to the ribosome during translation | Classic L-shaped tertiary structure with D-loop/T-loop interaction. The first RNA crystal structure ever solved (1974). |
| **5S rRNA (E. coli)** | rRNA | 120 nt | Component of the large ribosomal subunit; structural scaffold for ribosome assembly | Five-helix junction; the largest RNA in this set. Tests multi-helix junction prediction. |
| **Hammerhead ribozyme** | Ribozyme | 43 nt | Self-cleaving catalytic RNA found in plant virus satellites | Requires a precise active-site geometry with a catalytic Mg2+ ion. Tests whether the predictor places catalytic residues correctly. |
| **Hairpin ribozyme** | Ribozyme | 50 nt | Self-cleaving RNA; one of the simplest known catalysts | Four-way junction with a loop-loop tertiary interaction critical for catalysis. |
| **Group I intron (partial)** | Ribozyme | 60 nt | Self-splicing RNA that removes itself from pre-mRNA | Complex tertiary fold with long-range base-triples. Tests deep tertiary structure prediction. |
| **tmRNA (E. coli, partial)** | tmRNA | 80 nt | Rescues stalled ribosomes; adds degradation tag to incomplete proteins | Dual function: acts as both tRNA and mRNA. Unusual structure tests generalization. |
| **HDV ribozyme** | Ribozyme | 85 nt | Self-cleaving RNA from hepatitis delta virus | Nested double pseudoknot -- one of the most topologically complex small RNAs. The hardest structure in this set. |
| **preQ1 riboswitch** | Riboswitch | 34 nt | Senses pre-queuosine (preQ1) and regulates gene expression | Ligand-binding aptamer domain. Tests whether the model can predict the binding pocket geometry. |

## Biological Significance

RNA is not just a messenger -- it catalyzes reactions (ribozymes), regulates
gene expression (riboswitches), and forms the structural core of the
ribosome. Understanding RNA 3D structure is essential for:

### Why RNA structure prediction is harder than protein structure prediction

| Challenge | Proteins | RNA |
|-----------|----------|-----|
| Database size | >200M sequences in UniRef | ~15M RNA sequences in Rfam/RNAcentral |
| MSA depth | Thousands of homologs typical | Often < 100 homologs |
| Contact types | Mostly local (helix/sheet) | Pseudoknots, long-range base-triples |
| Atoms per residue | ~8 heavy atoms | ~20 heavy atoms |
| Backbone flexibility | Semi-rigid (Ramachandran) | 6 backbone torsion angles (very flexible) |

### cuEquivariance acceleration

RNAPro uses SE(3)-equivariant neural networks where the computational
bottleneck is the **tensor product** of spherical harmonics. NVIDIA's
cuEquivariance library provides custom CUDA kernels that achieve 10-100x
speedup over naive implementations, making large-scale RNA prediction
feasible.

## Downstream Applications

| Application | How RNAPro helps |
|-------------|-----------------|
| **RNA drug design** | Predict 3D binding pockets of RNA targets for small-molecule drug design (e.g., risdiplam for SMA) |
| **mRNA vaccine engineering** | Model mRNA secondary/tertiary structure to optimize stability and translation |
| **CRISPR guide RNA design** | Predict guide RNA folding to avoid misfolded, inactive designs |
| **Riboswitch engineering** | Design synthetic riboswitches for gene circuit control |
| **Antibiotic targets** | Model bacterial ribosomal RNA for structure-based antibiotic design |

## Why These Specific RNAs

The eight sequences test progressive difficulty:

1. **Simple** (tRNA, preQ1): well-studied, many homologs, relatively rigid.
2. **Medium** (hammerhead, hairpin): catalytic RNAs requiring precise
   active-site geometry.
3. **Hard** (HDV, group I intron): nested pseudoknots and long-range
   contacts that break most secondary-structure-first methods.
4. **Unusual** (tmRNA): dual-function molecule that tests generalization
   beyond standard RNA families.

## Source

Sequences from Rfam (https://rfam.org/) and the RNA 3D structure database
(http://rna.bgsu.edu/). All have experimentally solved 3D structures for
validation.
