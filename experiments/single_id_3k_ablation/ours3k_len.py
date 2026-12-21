"""Measure token-length change when the 30k vocab is capped at 3k
with atom-level fallback for unhit fragments.

Fallback cost model:
  - fragment token in top-3k -> 1 token
  - fragment token not in top-3k -> base-piece tokens of its motif
    (#SSSR rings + #non-ring atoms -- the NPE base decomposition)
Reports exact per-molecule length distributions.
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3000

raw = json.loads((HERE / "data" / "dictionary.json").read_text(encoding="utf-8"))
entries = raw["entries"]
motifs = raw["motifs"]
is_list = isinstance(entries, list)
n_entries = len(entries) if is_list else len(entries)

a_of = {}
for eid in (range(n_entries) if is_list else [int(k) for k in entries.keys()]):
    e = entries[eid] if is_list else entries[str(eid)]
    a_of[eid] = e["a"]

seqs = []
freq = Counter()
with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        ids = json.loads(line)[1]
        if i < N:
            seqs.append(ids)
        freq.update(ids)
        if i >= N + 100000:
            break

ranked = [eid for eid, _ in freq.most_common() if eid in a_of] if not is_list else \
         [eid for eid, _ in freq.most_common()][:K]
# ensure all single-atom motifs are in the top-k (base alphabet closure)
single_atoms = {eid for eid in a_of
                if str(a_of[eid]) in motifs and len(motifs[str(a_of[eid])]["graph"]["z"]) == 1}
topk = list(dict.fromkeys(ranked[:K] + sorted(single_atoms)))
topk_set = set(topk)

# base-piece count per motif: #SSSR rings + #atoms not in any SSSR ring
piece_count = {}
n_motifs_measured = 0
for eid in ranked[K:]:
    a = a_of.get(eid)
    g = motifs.get(str(a))
    if g is None:
        piece_count[eid] = 8
        continue
    mm = Chem.RWMol()
    for z in g["z"]:
        mm.AddAtom(Chem.Atom(int(z)))
    for i, j, t in g["edges"]:
        mm.AddBond(int(i), int(j), Chem.BondType.values[int(t)])
    try:
        ri = Chem.GetSymmSSSR(mm)
        ring_atoms = set()
        for r in ri:
            ring_atoms.update(r)
        non_ring = mm.GetNumAtoms() - len(ring_atoms)
        piece_count[eid] = len(ri) + non_ring
    except Exception:
        piece_count[eid] = min(8, mm.GetNumAtoms())
    n_motifs_measured += 1

new_lens = []
mols_with_fallback = 0
mols_with_unencodable = 0
orig_lens = []
fallback_tokens = 0

for ids in seqs:
    orig = len(ids)
    new = 0
    fb = False
    unenc = False
    for t in ids:
        if t in topk_set:
            new += 1
        else:
            pc = piece_count.get(t)
            if pc is None:
                # unknown motif, fallback to atom count of its graph if known
                g = motifs.get(str(a_of.get(t)))
                if g is not None:
                    pc = len(g.get('z', [])) or 4
                else:
                    pc = 4
            new += pc
            fallback_tokens += pc - 1
            fb = True
    orig_lens.append(orig)
    new_lens.append(new)
    if fb:
        mols_with_fallback += 1
    if unenc:
        mols_with_unencodable += 1

orig_sorted = sorted(orig_lens)
new_sorted = sorted(new_lens)
n = len(new_lens)


def pct(lst, q):
    return lst[int(len(lst) * q)]


res = {
    "K": K,
    "n_molecules": n,
    "orig_tokens_mean": round(sum(orig_lens) / n, 3),
    "orig_tokens_median": pct(orig_sorted, 0.5),
    "orig_tokens_p90": pct(orig_sorted, 0.9),
    "orig_tokens_max": max(orig_lens),
    "new_tokens_mean": round(sum(new_lens) / n, 3),
    "new_tokens_median": pct(new_sorted, 0.5),
    "new_tokens_p90": pct(new_sorted, 0.9),
    "new_tokens_max": max(new_lens),
    "inflation_ratio": round(sum(new_len_stats) / max(sum(orig_lens), 1), 3) if False else
                       round(sum(new_lens) / max(sum(orig_lens), 1), 3),
    "molecules_using_fallback_pct": round(mols_with_fallback / n * 100, 1),
    "fallback_tokens_total": fallback_tokens,
    "total_vocab_strict": len(topk),
}
print(json.dumps(res, indent=1))
