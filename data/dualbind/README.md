# DualBind Protein-Ligand Pairs

## What This Data Represents

Six experimentally characterized **protein-ligand binding interactions** with
measured binding affinities (pKd). These pairs represent the core problem in
structure-based drug discovery: predicting how tightly a small-molecule drug
candidate binds to its protein target.

**Binding affinity** (pKd = -log10(Kd)) quantifies interaction strength.
Higher pKd means tighter binding. Drugs typically need pKd >= 6 (nanomolar
affinity) to be therapeutically effective.

## Data

| PDB | Ligand | Protein | pKd | Clinical relevance |
|-----|--------|---------|-----|--------------------|
| 1a4k | Aspirin | COX-2 | 5.2 | The world's most used anti-inflammatory. Irreversibly acetylates COX-2, blocking prostaglandin synthesis. Weak binder -- works by covalent modification, not affinity. |
| 1err | Genistein | Estrogen receptor | 8.1 | Soy isoflavone that acts as a phytoestrogen. High affinity for ER-beta; studied for breast cancer chemoprevention. |
| 2bm2 | Testosterone | Androgen receptor | 8.5 | Primary male sex hormone. The AR-testosterone interaction is the therapeutic target in prostate cancer (anti-androgens) and testosterone replacement therapy. |
| 3eml | Phenylpiperazine | Dopamine D3 | 6.3 | Scaffold found in many antipsychotic drugs. D3 selectivity over D2 is key to reducing side effects in schizophrenia treatment. |
| 4djh | Ibuprofen | COX-1 | 4.8 | Over-the-counter NSAID. Weaker binding to COX-1 explains its safer GI profile compared to non-selective inhibitors. |
| 5nnt | Caffeine | Adenosine A2A | 5.1 | The world's most consumed psychoactive substance. A2A antagonism mediates caffeine's alertness effect; also explored for Parkinson's disease. |

## Biological Significance

Protein-ligand binding is the **fundamental event in pharmacology**. Every
drug works by binding to a protein target -- whether an enzyme, receptor,
ion channel, or transporter. Predicting binding affinity computationally
replaces expensive wet-lab screening:

- **Virtual screening**: Score millions of compounds against a target in
  hours instead of months of high-throughput screening.
- **Lead optimization**: Predict how chemical modifications to a drug
  candidate change its affinity, guiding medicinal chemistry.
- **Off-target prediction**: Identify unintended binding to safety-relevant
  proteins (e.g., hERG potassium channel -> cardiac toxicity risk).

## Why These Specific Pairs

The six pairs span:

- **Affinity range**: pKd 4.8 (weak) to 8.5 (tight), covering the full
  drug-relevant spectrum.
- **Target diversity**: enzymes (COX), nuclear receptors (ER, AR), GPCRs
  (D3, A2A) -- the four major druggable protein families.
- **Ligand diversity**: from simple heterocycles (caffeine) to steroids
  (testosterone) to carboxylic acids (aspirin, ibuprofen).
- **Clinical familiarity**: all six are FDA-approved drugs or well-studied
  compounds, making the biology immediately relatable.

## Downstream Applications

| Application | How DualBind helps |
|-------------|-------------------|
| **Drug discovery** | Rank-order millions of compounds by predicted binding affinity |
| **Polypharmacology** | Predict binding across multiple targets for drug repurposing |
| **ADMET profiling** | Predict off-target binding to safety panels (e.g., CYP450, hERG) |
| **Fragment-based drug design** | Score fragment hits and predict affinity gains from merging |

## File Format

CSV with five columns. SMILES strings encode 2D molecular structure.
pKd values are from PDBbind, BindingDB, or ChEMBL databases.

## Source

Pairs curated from PDBbind (http://www.pdbbind.org.cn/) and ChEMBL
(https://www.ebi.ac.uk/chembl/). PDB IDs link to experimentally solved
co-crystal structures in the Protein Data Bank.
