#!/usr/bin/env python3
"""
MMseqs2 - Ultra Fast Sequence Search and Clustering Example

Demonstrates protein sequence searching and clustering concepts
using k-mer based similarity, mimicking MMseqs2's approach.

Environment: conda activate mmseqs2
Data:        data/mmseqs2/query_sequences.fasta
             data/mmseqs2/target_database.fasta

Usage:
    python examples/mmseqs2_example.py
"""

# ============================================================
# MMseqs2 Ultra-Fast Sequence Search and Clustering
# ============================================================
#
# Description:
#   MMseqs2 is an ultra-fast protein and nucleotide sequence
#   search tool, 10000x faster than BLAST with nearly the
#   same sensitivity. Uses prefiltering with k-mer matching.
#
# ---------- Algorithm Architecture Details ----------
#
#   MMseqs2 is not a neural network; it is a high-performance search algorithm:
#
#   Two-Stage Search Strategy:
#   - Stage 1 - k-mer prefilter (fast): store all k-length subsequences from
#     target DB in a hash table for O(1) lookup per query k-mer
#   - k-mer index: for each k-mer, store list of (sequence_id, position)
#   - Double-diagonal scoring: k-mer hits on the same diagonal (same offset
#     in query and target) indicate continuous matches, not random noise
#
#   - Stage 2 - Smith-Waterman alignment (sensitive): full local alignment
#     only on candidates that pass the prefilter
#   - SIMD acceleration: SSE/AVX instructions parallelize DP matrix computation
#
#   Cascaded Clustering:
#   - Multi-round clustering with decreasing thresholds: 90% -> 70% -> 50% -> 30%
#   - Each round only compares representatives (not all seqs), near-linear O(n)
#   - Longest-first as cluster representative: usually the most complete sequence
#
#   GPU Acceleration:
#   - CUDA kernels: Smith-Waterman DP parallelized on GPU (Ampere+ GPUs)
#   - Batch alignment: hundreds of sequence DP matrices computed simultaneously
#
# ---------- Core Algorithm ----------
#
#   Prefilter Algorithm:
#   - 1) Index: scan target DB, extract all k-mers, store in inverted index
#   - 2) Query: look up each query k-mer in hash table, get hits
#   - 3) Diagonal filter: group hits by diagonal d = target_pos - query_pos
#   - 4) Score: targets with diagonal scores above threshold enter stage 2
#
#   Smith-Waterman Local Alignment:
#   - DP recurrence: H(i,j) = max(0, match, insert, delete)
#   - Traceback for optimal local alignment
#   - E-value via Karlin-Altschul statistics for significance assessment
#
# ---------- Innovation ----------
#
#   - 10000x faster than BLAST: k-mer prefiltering reduces to near-linear,
#     plus SIMD/GPU-accelerated Smith-Waterman for massive speedup
#   - Cascaded clustering achieves linear time: linclust clusters billions of
#     sequences in O(n) time
#   - Tunable sensitivity: -s parameter from 1 (fastest) to 7.5 (most sensitive)
#   - GPU support: CUDA-accelerated SW on Ampere+ GPUs for additional 10-100x speedup
#
# ---------- Detailed Architecture Diagram ----------
#
#   === Search Mode ===
#
#   Query Sequences                Target Database
#       |                               |
#       v                               v
#   +-------------------+     +-------------------+
#   | Extract k-mers    |     | Build k-mer Index |
#   | (k=6-7, protein)  |     | Hash: kmer -> [(seq_id, pos), ...]
#   +-------------------+     +-------------------+
#       |                               |
#       +---------------+---------------+
#                       |
#                       v
#   +--------------------------------------+
#   | Stage 1: k-mer Prefilter             |  O(n) per query
#   |  - Hash table lookup: O(1) per kmer  |
#   |  - Diagonal scoring: group by d      |
#   |  - Threshold filter -> candidates    |  ~1% of DB passes
#   +--------------------------------------+
#                       |
#                       v
#   +--------------------------------------+
#   | Stage 2: Smith-Waterman Alignment    |  Only on candidates
#   |  - Full DP local alignment           |
#   |  - SIMD (SSE4/AVX2) parallelism      |  16 cells per instruction
#   |  - GPU CUDA kernels (Ampere+)        |  Batch parallel on GPU
#   +--------------------------------------+
#                       |
#                       v
#   +--------------------------------------+
#   | E-value & Score Filtering            |  Karlin-Altschul statistics
#   +--------------------------------------+
#                       |
#                       v
#   Search Results (BLAST-tab m8 format)
#
#   === Clustering Mode (linclust) ===
#
#   All Sequences
#       |
#       v
#   +--------------------------------------+
#   | Round 1: Cluster at 90% identity     |  Longest-first representative
#   +--------------------------------------+
#       |
#       v
#   +--------------------------------------+
#   | Round 2: Cluster reps at 70%         |  Only compare representatives
#   +--------------------------------------+
#       |
#       v
#   +--------------------------------------+
#   | Round 3: Cluster reps at 50%         |  Cascaded refinement
#   +--------------------------------------+
#       |
#       v
#   Final Clusters (representative + members)
#
# ============================================================

import sys
from pathlib import Path
from collections import Counter

DATA_DIR = Path(__file__).parent.parent / "data" / "mmseqs2"


def parse_fasta(filepath: str) -> list[tuple[str, str]]:
    """Parse a FASTA file into (header, sequence) tuples.

    Args:
        filepath: Path to FASTA file.

    Returns:
        List of (header, sequence) tuples.
    """
    records = []
    header, seq_parts = "", []
    with open(filepath, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append((header, "".join(seq_parts)))
                header = line[1:]
                seq_parts = []
            elif line:
                seq_parts.append(line)
    if header:
        records.append((header, "".join(seq_parts)))
    return records


def extract_kmers(sequence: str, k: int = 3) -> list[str]:
    """Extract all contiguous k-mers from a sequence.

    Args:
        sequence: Input amino acid or nucleotide string.
        k: Length of each k-mer substring.

    Returns:
        List of overlapping k-mer substrings.
    """
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]


def kmer_similarity(seq1: str, seq2: str, k: int = 3) -> float:
    """Calculate k-mer Jaccard similarity between two sequences.

    Args:
        seq1: First sequence string.
        seq2: Second sequence string.
        k: Length of each k-mer substring.

    Returns:
        Jaccard similarity in [0, 1].
    """
    # k-mer Jaccard is a fast proxy for sequence homology -- shared short fragments
    # correlate with evolutionary relatedness without requiring costly alignment.
    kmers1 = set(extract_kmers(seq1, k))
    kmers2 = set(extract_kmers(seq2, k))
    if not kmers1 or not kmers2:
        return 0.0
    intersection = kmers1 & kmers2
    union = kmers1 | kmers2
    return len(intersection) / len(union)  # Jaccard similarity


def sequence_identity(seq1: str, seq2: str) -> float:
    """Calculate simple per-position identity on shared prefix length.

    Args:
        seq1: First sequence string.
        seq2: Second sequence string.

    Returns:
        Fraction of matching positions over min(len(seq1), len(seq2)).
    """
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0
    matches = sum(1 for a, b in zip(seq1[:min_len], seq2[:min_len]) if a == b)
    return matches / min_len


def amino_acid_composition(sequence: str) -> dict[str, float]:
    """Calculate amino acid frequency composition.

    Args:
        sequence: Amino acid sequence string.

    Returns:
        Dict mapping each amino acid to its frequency (0-1).
    """
    counts = Counter(sequence)
    total = len(sequence)
    if total == 0:
        return {}
    return {aa: count / total for aa, count in sorted(counts.items())}


def mock_mmseqs_search(
    queries: list[tuple[str, str]],
    targets: list[tuple[str, str]],
    k: int = 3,
    threshold: float = 0.1,
) -> list[dict[str, object]]:
    """Simulate MMseqs2 search with k-mer prefiltering and identity scoring.

    Args:
        queries: List of (header, sequence) tuples for query sequences.
        targets: List of (header, sequence) tuples for target database.
        k: k-mer length for prefiltering.
        threshold: Minimum k-mer similarity to pass prefilter.

    Returns:
        List of hit dicts with query, target, kmer_sim, identity, q_len, t_len.
    """
    # Two-stage search: k-mer prefilter reduces O(n*m) to O(n*k) candidates,
    # then expensive Smith-Waterman alignment runs only on the promising hits.
    results = []
    for q_header, q_seq in queries:
        q_name = q_header.split()[0]
        hits = []
        for t_header, t_seq in targets:
            t_name = t_header.split()[0]
            # Step 1: k-mer prefilter (fast)
            kmer_sim = kmer_similarity(q_seq, t_seq, k)
            if kmer_sim >= threshold:
                # Step 2: alignment (only for candidates passing prefilter)
                identity = sequence_identity(q_seq, t_seq)
                hits.append({
                    "query": q_name,
                    "target": t_name,
                    "kmer_sim": kmer_sim,
                    "identity": identity,
                    "q_len": len(q_seq),
                    "t_len": len(t_seq),
                })
        hits.sort(key=lambda x: -x["identity"])
        results.extend(hits)
    return results


def mock_linclust(
    sequences: list[tuple[str, str]],
    threshold: float = 0.3,
) -> dict[str, list[str]]:
    """Simulate MMseqs2 linclust-style longest-first greedy clustering.

    Args:
        sequences: List of (header, sequence) tuples.
        threshold: Minimum k-mer similarity for cluster membership.

    Returns:
        Dict mapping cluster representative name to list of member names.
    """
    # Longest-first greedy clustering: the longest sequence is most likely a full-length
    # gene and serves as the best representative for the cluster.
    clusters = {}
    assigned = set()
    
    # Sort by length (longest first = representative)
    sorted_seqs = sorted(sequences, key=lambda x: -len(x[1]))
    
    for header, seq in sorted_seqs:
        name = header.split()[0]
        if name in assigned:
            continue
        # This sequence becomes a cluster representative
        clusters[name] = [name]
        assigned.add(name)
        
        # Find members
        for other_header, other_seq in sorted_seqs:
            other_name = other_header.split()[0]
            if other_name in assigned:
                continue
            sim = kmer_similarity(seq, other_seq)
            if sim >= threshold:
                clusters[name].append(other_name)
                assigned.add(other_name)
    
    return clusters


def main() -> int:
    """Main entry point for MMseqs2 sequence search and clustering.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    print("=" * 65)
    print("MMseqs2 - Ultra Fast Sequence Search and Clustering")
    print("=" * 65)

    # -- 1. Load sequences --
    query_path = DATA_DIR / "query_sequences.fasta"
    target_path = DATA_DIR / "target_database.fasta"

    if not query_path.exists() or not target_path.exists():
        print(f"[ERROR] Data files not found in {DATA_DIR}")
        return 1

    queries = parse_fasta(str(query_path))
    targets = parse_fasta(str(target_path))
    print(f"\nLoaded {len(queries)} queries, {len(targets)} targets")

    # -- 2. Sequence statistics --
    print("\n" + "=" * 65)
    print("Sequence Statistics")
    print("=" * 65)
    print(f"\n  {'Name':<20} {'Length':>8} {'MW (kDa)':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*10}")
    for header, seq in queries:
        name = header.split()[0]
        mw = len(seq) * 0.11  # rough kDa estimate
        print(f"  {name:<20} {len(seq):>8} {mw:>10.1f}")

    # -- 3. k-mer analysis --
    print("\n" + "=" * 65)
    print("k-mer Analysis (k=3)")
    print("=" * 65)
    for header, seq in queries[:3]:
        name = header.split()[0]
        kmers = extract_kmers(seq, k=3)
        unique = len(set(kmers))
        print(f"\n  {name}: {len(kmers)} total k-mers, {unique} unique")
        top5 = Counter(kmers).most_common(5)
        print(f"  Top 5: {', '.join(f'{k}({c})' for k, c in top5)}")

    # -- 4. Prefilter + Search --
    print("\n" + "=" * 65)
    print("MMseqs2-Style Search (k-mer Prefilter + Alignment)")
    print("=" * 65)
    results = mock_mmseqs_search(queries, targets, k=3, threshold=0.05)

    print(f"\n  {'Query':<15} {'Target':<15} {'k-mer':>7} {'Identity':>10}")
    print(f"  {'-'*15} {'-'*15} {'-'*7} {'-'*10}")
    for hit in results[:15]:
        print(f"  {hit['query']:<15} {hit['target']:<15} "
              f"{hit['kmer_sim']:>7.3f} {hit['identity']:>9.1%}")

    # -- 5. Clustering --
    print("\n" + "=" * 65)
    print("MMseqs2 linclust-Style Clustering")
    print("=" * 65)
    clusters = mock_linclust(targets, threshold=0.15)
    for rep, members in clusters.items():
        print(f"\n  Cluster [{rep}]: {len(members)} members")
        for m in members:
            print(f"    - {m}")

    # -- 6. Real MMseqs2 commands --
    print("\n" + "=" * 65)
    print("Real MMseqs2 Commands")
    print("=" * 65)
    print("""
  # Install:
  conda install -c conda-forge -c bioconda mmseqs2

  # Search:
  mmseqs easy-search query.fasta targetDB result.m8 tmp

  # Cluster:
  mmseqs easy-cluster input.fasta clusterRes tmp --min-seq-id 0.5

  # GPU-accelerated search (NVIDIA Ampere+):
  mmseqs easy-search query.fasta targetDB result.m8 tmp --gpu 1

  # Taxonomy assignment:
  mmseqs easy-taxonomy query.fasta targetDB taxResult tmp
""")

    # -- 7. Summary --
    print("=" * 65)
    print("Summary")
    print("=" * 65)
    print(f"  Queries searched : {len(queries)}")
    print(f"  Targets in DB    : {len(targets)}")
    print(f"  Total hits       : {len(results)}")
    print(f"  Clusters formed  : {len(clusters)}")

    print("\n[INFO] For full MMseqs2:")
    print("  https://github.com/soedinglab/MMseqs2")

    print("\n[SUCCESS] MMseqs2 example completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
