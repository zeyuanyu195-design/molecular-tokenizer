"""Count the distinct connection-template IDs (t) and motif IDs (a) in the
full-cohort sequences — the two-channel vocabulary feasibility check."""
import json
import sys
from collections import Counter
from pathlib import Path

src = Path("/root/rivermind-data/mol/stage0/full_npe_full_templates/sequences.jsonl.gz")
if not src.exists():
    src = Path("/root/rivermind-data/mol/tokenizers/npe/sequences.jsonl.gz")

a_count = Counter()
t_count = Counter()
joint = Counter()
n = 0
frags = 0
with gzip.open(src, "rt", encoding="utf-8") if False else open(src, "rt", encoding="utf-8") as f:
    for line in f:
        cid, seq = json.loads(line)
        n += 1
        for a, t in seq:
            a_count[a] += 1
            t_count[t] += 1
            joint[(a, t)] += 1
            frags += 1

print(json.dumps({
    "file": str(src),
    "molecules": n,
    "fragment_occurrences": frags,
    "distinct_motif_ids": len(a_count),
    "distinct_templates": len(t_count),
    "distinct_joint_pairs": len(joint),
    "two_channel_vocab": len(a_count) + len(t_count),
    "joint_vocab": len(joint),
}, indent=1))
