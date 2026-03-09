# Data Directory

Sample datasets used by the `digital_bio/examples/` scripts.  All files are
small enough to version-control and contain representative examples for each
NVIDIA Digital Biology model.

## Summary

| File | Format | Records | Size | Lengths (min/max/avg) | Project |
|------|--------|---------|------|-----------------------|---------|
| `codonfm/sample_sequences.fasta` | FASTA | 3 seqs | 1.6 kB | 330 / 717 / 534 bp | CodonFM |
| `colabdesign/scaffold_sequences.fasta` | FASTA | 5 seqs | 445 B | 10 / 56 / 31 aa | ColabDesign |
| `colabdesign/design_targets.csv` | CSV | 5 rows | 657 B | 10 / 56 / 31 aa | ColabDesign |
| `dualbind/protein_ligand_pairs.csv` | CSV | 6 rows | 473 B | 22 / 46 / 31 SMILES chars | DualBind |
| `kermt/molecular_properties.csv` | CSV | 11 rows | 759 B | 3 / 40 / 18 SMILES chars | KERMT |
| `laproteina/sample_sequences.fasta` | FASTA | 7 seqs | 487 B | 10 / 76 / 38 aa | la-proteina |
| `mmseqs2/query_sequences.fasta` | FASTA | 5 seqs | 520 B | 54 / 63 / 61 aa | MMseqs2 |
| `mmseqs2/target_database.fasta` | FASTA | 10 seqs | 1.0 kB | 54 / 63 / 63 aa | MMseqs2 |
| `rnapro/rna_sequences.fasta` | FASTA | 8 seqs | 992 B | 34 / 120 / 69 nt | RNAPro |
| `test_molecules/test_smiles.txt` | Text | 10 lines | 117 B | 3 / 16 / 11 SMILES chars | ReaSyn |

## File Details

### codonfm/sample_sequences.fasta

Codon-optimized DNA sequences (GFP, insulin, p53 partial) for the CodonFM
codon-resolution language model.  Three sequences covering a range of GC
content and codon usage bias.

### colabdesign/scaffold_sequences.fasta

Five miniprotein scaffolds (trp cage, villin HP35, chignolin, protein G B1,
WW domain) used as starting points for ColabDesign inverse-folding and
hallucination modes.

### colabdesign/design_targets.csv

| Column | Type | Description |
|--------|------|-------------|
| name | str | Target protein name |
| sequence | str | Amino acid sequence |
| design_type | str | Design mode (hallucination, fixbb, binder, etc.) |
| description | str | Free-text goal |

### dualbind/protein_ligand_pairs.csv

| Column | Type | Description |
|--------|------|-------------|
| pdb_id | str | PDB structure identifier |
| ligand_smiles | str | Ligand SMILES string |
| ligand_name | str | Common ligand name |
| binding_affinity_pKd | float | Experimental pKd value |
| protein_name | str | Target protein name |

Six protein-ligand complexes (aspirin, genistein, testosterone, etc.) with
experimentally measured binding affinities.

### kermt/molecular_properties.csv

| Column | Type | Description |
|--------|------|-------------|
| smiles | str | SMILES string |
| logP | float | Octanol-water partition coefficient |
| tPSA | float | Topological polar surface area |
| MolWt | float | Molecular weight (Da) |
| HBD | int | Hydrogen bond donors |
| HBA | int | Hydrogen bond acceptors |
| solubility_class | str | soluble / moderate / insoluble |
| activity | str | active / inactive |

Eleven small molecules spanning drug-like property space for KERMT
property-prediction GNN.

### laproteina/sample_sequences.fasta

Seven protein sequences (villin HP35, trp cage, chignolin, protein G B1,
insulin chains, ubiquitin, BPTI) for la-proteina all-atom structure
generation via SE(3) flow matching.

### mmseqs2/query_sequences.fasta

Five truncated protein sequences (insulin, GFP, ubiquitin, lysozyme,
hemoglobin beta) used as search queries against the target database.

### mmseqs2/target_database.fasta

Ten truncated sequences forming a small searchable database. Superset of the
query set plus cytochrome c, myoglobin, thioredoxin, calmodulin, and
14-3-3 protein.

### rnapro/rna_sequences.fasta

Eight RNA molecules covering major functional classes: tRNA-Phe, 5S rRNA
fragment, hammerhead ribozyme, hairpin ribozyme, tmRNA fragment, HDV
ribozyme, preQ1 riboswitch, and a group I intron fragment.

### test_molecules/test_smiles.txt

Ten SMILES strings (ethanol, acetic acid, benzene, ibuprofen-like, etc.)
used by the ReaSyn example for retrosynthesis concept demonstration.

## Per-Project Data

| Project | Files | Total Size |
|---------|-------|------------|
| CodonFM | 1 FASTA | 1.6 kB |
| ColabDesign | 1 FASTA + 1 CSV | 1.1 kB |
| DualBind | 1 CSV | 473 B |
| KERMT | 1 CSV | 759 B |
| la-proteina | 1 FASTA | 487 B |
| MMseqs2 | 2 FASTA | 1.5 kB |
| RNAPro | 1 FASTA | 992 B |
| ReaSyn | 1 TXT | 117 B |
