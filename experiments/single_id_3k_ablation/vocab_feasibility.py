"""Feasibility numbers for a fixed-size vocabulary (e.g., 1500).

Computes, from the real corpus:
  - occurrence coverage of the top-K fragment types (K = 1500 / 3000 / 8000 / 16000)
  - molecule-level exact coverage (fraction of molecules whose EVERY token is in
    the top-K set)
  - the size of the minimal fallback needed: how many additional sub-pieces would
    be required if rare fragments were decomposed greedily (approximated here by
    the frequency of single-purpose rare fragments)
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    seqs = []
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)[1])
    freq = Counter()
    for s in seqs:
        freq.update(s)
    total_pos = sum(freq.values())
    ranked = [t for t, _ in freq.most_common()]

    print(f"corpus: {len(seqs)} molecules, {total_pos} fragment occurrences, "
          f"{len(freq)} distinct fragment types")
    print()
    print(f"{'K':>6} | {'pos coverage':>12} | {'molecule exact':>14} | "
          f"{'mean len':>8} | {'p90 len':>7} | {'max len':>7}")
    for K in (1500, 3000, 8000, 16000, 30291):
        keep = set(ranked[:K])
        cov = sum(c for t, c in freq.items() if t in keep) / total_pos
        exact = 0
        lens = []
        for s in seqs:
            inlen = sum(1 for t in s if t in keep)
            outlen = len(s) - inlen
            # fallback cost model: each out-of-vocab occurrence replaced by 4
            # pieces (conservative greedy-decomposition estimate)
            newlen = inlen + outlen * 4
            lens.append(newlen)
            if outlen == 0:
                exact += 1
        lens.sort()
        mean = sum(lens) / len(lens)
        p90 = lens[int(len(lens) * 0.9)]
        print(f"{K:>6} | {cov*100:>11.1f}% | {exact/len(seqs)*100:>13.1f}% | "
              f"{mean:>8.2f} | {p90:>7d} | {max(lens):>7d}")
    print()
    print("note: fallback cost model = each out-of-vocab fragment position is")
    print("re-encoded as 4 vocabulary pieces (assumes greedy longest-match over")
    print("a sub-fragment closure; real number depends on the closure set).")

if __name__ == "__main__":
    main()
