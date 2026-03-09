# CodonFM Sample Sequences

## What This Data Represents

Three codon-optimized DNA coding sequences chosen to illustrate how
**synonymous codon choice** -- selecting among the 1-6 codons that encode the
same amino acid -- dramatically affects gene expression levels.

The genetic code is *degenerate*: 61 sense codons map to only 20 amino acids.
Organisms exploit this redundancy. Highly expressed genes systematically
prefer codons whose cognate tRNAs are abundant (high tRNA adaptation index),
enabling faster ribosome decoding. This phenomenon is called **codon usage
bias (CUB)**, and it is the primary signal that CodonFM learns.

## Sequences

| Header | Gene | Length | GC% | Significance |
|--------|------|--------|-----|--------------|
| `gene_GFP_codon_optimized` | Green Fluorescent Protein | 717 bp | ~60% | The most widely used fluorescent reporter in biology. This variant is codon-optimized for mammalian expression, replacing rare codons with abundant ones to maximize protein yield. |
| `gene_insulin_human` | Human Insulin | 333 bp | ~55% | The first recombinant protein drug (Humulin, 1982). Its mRNA must be efficiently translated in pancreatic beta-cells; codon optimization is critical for biosimilar manufacturing in E. coli or yeast. |
| `gene_p53_partial` | Tumor Protein p53 (partial) | 534 bp | ~42% | The most frequently mutated gene in human cancers. Lower GC content and distinct codon preferences reflect its tissue-specific expression pattern. |

## Why These Were Chosen

- **GFP** provides a high-GC, heavily optimized benchmark -- the kind of
  sequence where CUB signals are strongest.
- **Insulin** is a real therapeutic target where codon optimization directly
  impacts manufacturing yield.
- **p53** has naturally lower expression and a different codon landscape,
  testing whether the model generalizes beyond synthetic high-expression genes.

## Biological Significance

Codon-level language models like CodonFM capture translational efficiency
signals that single-nucleotide models miss:

- **tRNA adaptation**: codons matched to abundant tRNAs translate faster.
  CodonFM learns this from pre-training on genomic data.
- **mRNA secondary structure**: codon choice affects local folding near the
  start codon, influencing ribosome loading.
- **Co-translational folding**: codon usage at domain boundaries can modulate
  translation speed, affecting protein folding in vivo.

## Downstream Applications

| Application | How CodonFM helps |
|-------------|-------------------|
| **Gene expression prediction** | Predict protein abundance from mRNA sequence alone |
| **Codon optimization** | Design synthetic genes with maximal expression in a target host |
| **Variant effect prediction** | Predict impact of synonymous mutations on expression |
| **mRNA vaccine design** | Optimize codon usage and secondary structure for mRNA stability |

## File Format

Standard FASTA. Each record has a header line starting with `>` followed by
the DNA coding sequence (A/T/G/C). Sequences are in the 5' -> 3' reading
frame starting from ATG (start codon).

## Source

Sample sequences curated from NCBI RefSeq and codon-optimization literature.
Representative of the pre-training domain used by CodonFM.
