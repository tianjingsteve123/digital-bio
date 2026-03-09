#!/usr/bin/env python3
"""
CodonFM - Codon-Resolution Language Model Example

Demonstrates codon-level tokenization and embedding of DNA/mRNA sequences
using the CodonFM transformer model for gene expression prediction.

Environment: conda activate codonfm
Data:        data/codonfm/sample_sequences.fasta

Usage:
    python examples/codonfm_example.py
    python examples/codonfm_example.py --fasta data/codonfm/sample_sequences.fasta
"""

# ============================================================
# Codon-Resolution Language Model
# for Gene Expression Prediction
# ============================================================
#
# Description:
#   A Transformer language model with codon-level tokenization
#   for predicting gene expression from DNA/mRNA sequences.
#
# ---------- Model Architecture Details ----------
#
#   Neural Network Architecture:
#   - Vocab: 64 codons (4^3) + special tokens ([CLS], [SEP], [MASK], [PAD])
#   - Embedding: codon embedding + positional encoding
#   - Encoder: multi-layer Transformer with multi-head self-attention + FFN + LayerNorm
#   - Supports bidirectional (MLM pre-training) and causal (autoregressive) attention
#
#   Loss Function:
#   - Pre-training: MLM loss, mask 15% of codons and predict them
#   - Fine-tuning: MSE for expression regression, BCE for high/low classification
#
#   Training Strategy:
#   - Two-stage: pre-train with MLM on large genomic databases (e.g. RefSeq),
#     then fine-tune on labeled expression data (e.g. protein abundance)
#
# ---------- Core Algorithm ----------
#
#   Why codon-level tokenization matters:
#   - The genetic code operates in triplets; codon tokenization preserves this boundary
#   - Synonymous codons (e.g. UUU vs UUC for Phe) translate at different rates
#     due to tRNA abundance differences -- codon models capture this
#   - Single-nucleotide models need 3 tokens per translational unit,
#     diluting codon usage bias (CUB) signals
#   - BPE tokenization may split across codon boundaries,
#     destroying biologically meaningful groupings
#
# ---------- Innovation ----------
#
#   - Codon-level tokenization captures translational efficiency signals lost by
#     single-nucleotide models: CUB is a key predictor of expression level
#   - Compact vocabulary (64 vs 4096+ for 6-mers): more parameter-efficient
#   - Naturally aligned to reading frame: no frameshift ambiguity
#
# ---------- Detailed Architecture Diagram ----------
#
#   DNA/mRNA Sequence: "ATGCAGTTCGAA..."
#       |
#       v
#   +----------------------------+
#   | Codon Tokenizer            |  Split into 3-mer: [ATG, CAG, TTC, GAA, ...]
#   | (3-nucleotide tokens)      |  Vocab size: 64 codons + special tokens
#   +----------------------------+
#       |
#       v
#   +----------------------------+
#   | Token Embedding            |  Codon ID -> dense vector (d_model=512)
#   | + Positional Encoding      |  Position -> sinusoidal or learned encoding
#   +----------------------------+
#       |
#       v
#   +----------------------------+
#   | Transformer Encoder x N    |  N = 6-12 layers
#   |  +----------------------+  |
#   |  | Multi-Head Attention |  |  h heads, d_k = d_model/h
#   |  | (bidirectional/causal)|  |  Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))V
#   |  +----------------------+  |
#   |  | Feed-Forward Network |  |  FFN(x) = GELU(xW1+b1)W2+b2
#   |  +----------------------+  |
#   |  | LayerNorm + Residual |  |
#   |  +----------------------+  |
#   +----------------------------+
#       |
#       +------+------+
#       |             |
#       v             v
#   [CLS] token    [MLM Head]     (pre-training: predict masked codons)
#       |
#       v
#   +----------------------------+
#   | Expression Regression Head |  Linear(d_model -> 1) + optional sigmoid
#   +----------------------------+
#       |
#       v
#   Gene Expression Level (continuous value or class)
#
# ============================================================

import argparse
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "codonfm"


def parse_fasta(filepath: str) -> list[dict[str, str]]:
    """Parse a FASTA file into ``{"header", "sequence"}`` records.

    Args:
        filepath: Path to the FASTA-formatted input file.

    Returns:
        List of dictionaries, each with ``"header"`` and ``"sequence"`` keys.
    """
    sequences: list[dict[str, str]] = []
    current_header = ""
    current_seq: list[str] = []

    with open(filepath, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if current_header:
                    sequences.append({
                        "header": current_header,
                        "sequence": "".join(current_seq)
                    })
                current_header = line[1:]
                current_seq = []
            elif line:
                current_seq.append(line)
    if current_header:
        sequences.append({
            "header": current_header,
            "sequence": "".join(current_seq)
        })
    return sequences


def split_codons(dna_sequence: str) -> list[str]:
    """Split a DNA sequence into codons (triplets).

    Args:
        dna_sequence: Raw DNA nucleotide sequence.

    Returns:
        List of 3-nucleotide codon strings.
    """
    # Codons are the fundamental units of the genetic code: every 3 nucleotides encode
    # 1 amino acid, so codon-level tokenization preserves translational semantics.
    seq = dna_sequence.upper().replace(" ", "")
    return [seq[i:i+3] for i in range(0, len(seq) - len(seq) % 3, 3)]


CODON_TABLE = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def translate_codons(codons: list[str]) -> str:
    """Translate DNA codons to amino acid sequence (T->U for lookup).

    Args:
        codons: List of 3-nucleotide codon strings.

    Returns:
        Amino acid sequence as a single-letter string.
    """
    protein = []
    for codon in codons:
        rna_codon = codon.replace("T", "U")
        aa = CODON_TABLE.get(rna_codon, "?")
        if aa == "*":
            break
        protein.append(aa)
    return "".join(protein)


def compute_codon_usage(codons: list[str]) -> dict[str, float]:
    """Compute codon usage frequencies.

    Args:
        codons: List of 3-nucleotide codon strings.

    Returns:
        Dictionary mapping each codon to its relative frequency (0.0–1.0).
    """
    # Codon usage bias (CUB) reflects translational efficiency: highly expressed genes
    # prefer codons matched by abundant tRNAs, enabling faster ribosome decoding.
    counts: dict[str, int] = {}
    for c in codons:
        counts[c] = counts.get(c, 0) + 1
    total = len(codons)
    if total == 0:
        return {}
    return {k: v / total for k, v in sorted(counts.items())}


def gc_content(sequence: str) -> float:
    """Calculate GC content of a DNA sequence.

    Args:
        sequence: DNA nucleotide sequence.

    Returns:
        Fraction of G+C bases (0.0–1.0), or 0.0 for empty sequence.
    """
    # GC content affects expression efficiency and mRNA stability: high-GC regions form
    # more stable structures but may impede translation initiation at the ribosome.
    seq = sequence.upper()
    gc = sum(1 for nt in seq if nt in "GC")
    return gc / len(seq) if seq else 0.0


def main() -> int:
    """CodonFM example main entry point.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(description="CodonFM Sequence Analysis")
    parser.add_argument("--fasta", type=str,
                        default=str(DATA_DIR / "sample_sequences.fasta"),
                        help="Path to FASTA file with DNA sequences")
    args = parser.parse_args()

    print("=" * 70)
    print("CodonFM - Codon-Resolution Language Model Example")
    print("=" * 70)

    # -- 1. Load sequences --
    fasta_path = Path(args.fasta)
    if not fasta_path.exists():
        print(f"[ERROR] FASTA file not found: {fasta_path}")
        return 1

    sequences = parse_fasta(str(fasta_path))
    print(f"\nLoaded {len(sequences)} sequences from {fasta_path.name}")

    # -- 2. Codon-level analysis --
    print("\n" + "=" * 70)
    print("Codon-Level Sequence Analysis")
    print("=" * 70)

    for seq_rec in sequences:
        name = seq_rec["header"].split()[0]
        dna = seq_rec["sequence"]
        codons = split_codons(dna)
        protein = translate_codons(codons)
        gc = gc_content(dna)

        print(f"\n{'-' * 60}")
        print(f"Gene: {name}")
        print(f"  DNA length   : {len(dna)} nt")
        print(f"  Codons       : {len(codons)}")
        print(f"  Protein len  : {len(protein)} aa")
        print(f"  GC content   : {gc:.1%}")
        print(f"  First 10 codons : {' '.join(codons[:10])}")
        print(f"  Protein (first 20 aa): {protein[:20]}...")

    # -- 3. Codon usage comparison --
    print("\n" + "=" * 70)
    print("Codon Usage Frequency (Top 10 per gene)")
    print("=" * 70)

    for seq_rec in sequences:
        name = seq_rec["header"].split()[0]
        codons = split_codons(seq_rec["sequence"])
        usage = compute_codon_usage(codons)
        top10 = sorted(usage.items(), key=lambda x: -x[1])[:10]

        print(f"\n  {name}:")
        for codon, freq in top10:
            rna = codon.replace("T", "U")
            aa = CODON_TABLE.get(rna, "?")
            bar = "#" * int(freq * 50)
            print(f"    {codon} ({aa}) : {freq:.3f} {bar}")

    # -- 4. Tokenization preview (CodonFM style) --
    print("\n" + "=" * 70)
    print("CodonFM-Style Tokenization Preview")
    print("=" * 70)
    print("\nCodonFM tokenizes DNA at the codon level (3-mer),")
    print("not single nucleotides, capturing translational information.\n")

    seq0 = sequences[0]
    codons = split_codons(seq0["sequence"])
    token_ids = [hash(c) % 64 + 1 for c in codons]  # mock token IDs

    print(f"  Sequence: {seq0['header'].split()[0]}")
    print(f"  Codons (first 15): {codons[:15]}")
    print(f"  Token IDs (mock) : {token_ids[:15]}")
    print(f"  Vocab size       : 64 codons + special tokens")

    # -- 5. Summary --
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  Sequences analyzed : {len(sequences)}")
    print(f"  Total codons       : {sum(len(split_codons(s['sequence'])) for s in sequences)}")

    print("\n[INFO] For full CodonFM model inference:")
    print("  cd projects/03-codonfm")
    print("  python train.py   # or inference script")
    print("  See project README for checkpoint downloads")

    print("\n[SUCCESS] CodonFM example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
