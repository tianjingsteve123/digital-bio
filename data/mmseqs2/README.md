# MMseqs2 Sequence Search Data

## What This Data Represents

Two FASTA files forming a miniature **sequence homology search** benchmark:
5 query proteins searched against a database of 10 target proteins. This
mirrors the core bioinformatics task of finding evolutionary relatives of a
protein of interest in a large database.

MMseqs2 replaces BLAST as the standard tool for this task, achieving
**10,000x faster** search with nearly identical sensitivity through k-mer
prefiltering and SIMD-accelerated Smith-Waterman alignment.

## Files

### query_sequences.fasta -- 5 query proteins

| Protein | UniProt | Length | Why it's a good query |
|---------|---------|--------|----------------------|
| **Insulin** | INS_HUMAN | 53 aa | Small, well-characterized hormone. Expected to find itself in the database with 100% identity. |
| **GFP** | GFP_AEQUO | 60 aa (trunc.) | Jellyfish protein with no mammalian homologs. Tests specificity: should NOT match unrelated targets. |
| **Ubiquitin** | UBC_HUMAN | 61 aa (trunc.) | One of the most conserved proteins in eukaryotes (~96% identity from yeast to human). Thioredoxin is a known structural analog but not a true homolog -- tests whether the search correctly ranks homologs above structural mimics. |
| **Lysozyme** | LYSC_CHICK | 61 aa (trunc.) | Antibacterial enzyme found in tears, saliva, and egg white. Well-studied enzyme kinetics and evolution. |
| **Hemoglobin beta** | HBB_HUMAN | 61 aa (trunc.) | Oxygen transport. Myoglobin in the database is a known homolog (globin superfamily) -- tests detection of distant homologs. |

### target_database.fasta -- 10 target proteins

The database is a superset of the queries plus five additional proteins:

| Protein | Family | Relationship to queries |
|---------|--------|------------------------|
| Cytochrome c | Electron transport | Heme-binding like hemoglobin but distant; tests scoring specificity |
| Myoglobin | Globin family | True homolog of hemoglobin beta; should rank as top hit |
| Thioredoxin | Redox | Structural (but not sequence) similarity to ubiquitin fold |
| Calmodulin | Calcium signaling | EF-hand fold, unrelated to all queries |
| 14-3-3 protein | Signaling adapter | Large alpha-helical protein, no homologs in queries |

## Biological Significance

**Sequence homology search** is the most performed computation in
bioinformatics. When a new gene is sequenced, the first step is always:
"what is it similar to?" The answer reveals:

- **Function**: homologous proteins usually share function.
- **Evolution**: sequence similarity reflects common ancestry.
- **Structure**: > 30% sequence identity almost always means the same 3D
  fold (Chothia & Lesk, 1986).

### How MMseqs2 works

```
Query protein
    |
    v
+-------------------+
| k-mer prefilter   |  Extract all 6-mers, look up in hash table
| (O(n) per query)  |  ~99% of database eliminated
+-------------------+
    |
    v (candidates only)
+-------------------+
| Smith-Waterman    |  Full dynamic programming local alignment
| (SIMD / GPU)      |  Score + E-value for each hit
+-------------------+
    |
    v
Ranked hit list
```

- **Stage 1** (prefilter): reduces the database from millions to hundreds of
  candidates in O(n) time using k-mer index lookup.
- **Stage 2** (alignment): expensive but only runs on ~1% of the database.
- **Result**: BLAST-level sensitivity at 10,000x the speed.

## Downstream Applications

| Application | Scale | How MMseqs2 enables it |
|-------------|-------|----------------------|
| **Metagenomic annotation** | Billions of reads | Annotate all ORFs in a metagenome against UniProt in hours |
| **Protein family clustering** | Billions of sequences | Linclust: cluster UniRef100 (300M+ seqs) in linear time |
| **Structure prediction (MSA)** | Per-protein | Build multiple sequence alignments for AlphaFold/ESMFold input |
| **Taxonomy assignment** | Environmental DNA | Assign taxonomy to sequencing reads via LCA algorithm |

## Why These Specific Proteins

The 10+5 set creates testable expectations:

- **Self-hits** (insulin, GFP, ubiquitin, lysozyme, hemoglobin): exact match
  should always be top hit.
- **Known homolog** (hemoglobin -> myoglobin): distant homolog detection.
- **Structural analog** (ubiquitin vs thioredoxin): should NOT match by
  sequence even though structures look similar.
- **Unrelated** (calmodulin, 14-3-3): should produce no significant hits.

## Source

Sequences from UniProt (truncated to ~60 residues for compact examples).
Full-length versions are in UniProtKB.
