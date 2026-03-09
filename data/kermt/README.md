# KERMT Molecular Properties

## What This Data Represents

Eleven small molecules with experimentally measured **ADMET properties**
(Absorption, Distribution, Metabolism, Excretion, Toxicity) -- the
physicochemical features that determine whether a molecule can become a drug.

A molecule may bind its target perfectly (high affinity) yet fail as a drug
because it cannot be absorbed orally, is metabolized too quickly, or is
toxic. KERMT predicts these properties from molecular structure alone,
enabling early-stage filtering of drug candidates.

## Data

| SMILES | Name | logP | MW | Solubility | Activity | Why included |
|--------|------|------|----|------------|----------|--------------|
| CCO | Ethanol | -0.31 | 46 | Soluble | Inactive | Simplest alcohol; high solubility baseline |
| CC(=O)O | Acetic acid | -0.17 | 60 | Soluble | Inactive | Hydrophilic organic acid |
| c1ccccc1 | Benzene | 1.56 | 78 | Insoluble | Inactive | Hydrophobic aromatic ring; fails Lipinski |
| CC(=O)Nc1ccc(O)cc1 | Acetaminophen | 0.46 | 151 | Soluble | Active | OTC analgesic; balanced properties |
| CC(=O)Oc1ccccc1C(=O)O | Aspirin | 1.19 | 180 | Moderate | Active | Anti-inflammatory; moderate logP |
| CC(C)Cc1ccc(cc1)C(C)C(=O)O | Ibuprofen | 3.97 | 206 | Insoluble | Active | NSAID; high logP, poor solubility |
| Clc1ccc(cc1)C(...) | DDT | 6.91 | 354 | Insoluble | Active | Pesticide; extreme logP, bioaccumulation risk |

## Key Properties Explained

| Property | What it measures | Drug-relevance |
|----------|-----------------|----------------|
| **logP** | Octanol-water partition coefficient. Positive = hydrophobic, negative = hydrophilic. | Drugs need logP ~1-3 for oral absorption. Too low -> can't cross membranes. Too high -> binds plasma proteins, accumulates in fat. |
| **tPSA** | Topological polar surface area (A^2). Sum of polar atom surfaces. | tPSA < 140 A^2 for oral absorption. tPSA < 90 A^2 for CNS penetration (blood-brain barrier). |
| **MolWt** | Molecular weight (Daltons). | MW < 500 Da per Lipinski's Rule of Five. Larger molecules have worse oral bioavailability. |
| **HBD/HBA** | Hydrogen bond donors/acceptors. | HBD <= 5, HBA <= 10 per Lipinski. More H-bonds = harder to desolvate for membrane crossing. |
| **Solubility** | Aqueous solubility class. | Insoluble compounds cannot dissolve in GI fluid, so they are never absorbed. |
| **Activity** | Biological activity (active/inactive). | The endpoint we care about: does the molecule actually do something useful? |

## Biological Significance

**Lipinski's Rule of Five** (1997) was the first attempt to predict oral
druglikeness from simple molecular descriptors. It states that poor
absorption is likely when:

- MW > 500
- logP > 5
- HBD > 5
- HBA > 10

KERMT goes beyond Lipinski by learning non-linear property relationships
from millions of molecules via graph neural networks, capturing structural
patterns that simple cutoffs miss (e.g., macrocycles, prodrugs).

## Downstream Applications

| Application | How KERMT helps |
|-------------|-----------------|
| **Virtual screening triage** | Filter millions of generated molecules to drug-like subset |
| **ADMET prediction** | Predict solubility, permeability, metabolic stability, toxicity |
| **Multi-objective optimization** | Jointly optimize potency + ADMET in generative design loops |
| **Toxicity flagging** | Identify molecules with DDT-like logP or reactive substructures |

## Why These Specific Molecules

The 11 molecules span the full range from "ideal drug" to "fails every rule":

- **Ethanol/acetic acid**: too small and hydrophilic to be drugs, but
  establish the soluble/inactive baseline.
- **Acetaminophen/aspirin**: successful drugs with balanced properties.
- **Ibuprofen**: borderline logP, illustrating the solubility-lipophilicity
  tradeoff.
- **DDT**: extreme logP = 6.91, demonstrating what happens when
  hydrophobicity is unconstrained (bioaccumulation, environmental toxicity).

## Source

Properties from RDKit calculated descriptors and ChEMBL experimental data.
Solubility/activity labels curated from literature.
