"""Generate the condition file for run_compare: top-5 enriched fragments,
5 frequency-matched random fragments (seeded), and the no-conditioning control."""
import argparse
import gzip
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--oracle", default="qed")
ap.add_argument("--pct", default="1")
args = ap.parse_args()
ORC = args.oracle

mined = json.loads((HERE / "data" / f"mined_{ORC}_top{args.pct}pct.json").read_text())
index = json.loads((HERE / "data" / "frag_index.json").read_text())
tok2smi = {}
for smi, ws in index.items():
    for w in ws:
        tok2smi[int(w)] = smi

enr = [r["token"] for r in mined["fragments"][:200]]
top5 = [r for r in mined["fragments"][:5]]
lo = min(r["glob_count"] for r in top5)
hi = max(r["glob_count"] for r in top5)

freq = Counter()
with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        freq.update(json.loads(line)[1])

rng = random.Random(7)
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
cand = []
for t, c in freq.items():
    if lo <= c <= hi * 1.5 and t not in enr and t in tok2smi:
        fm = Chem.MolFromSmiles(tok2smi[t])
        if fm is not None and 4 <= fm.GetNumAtoms() <= 10:
            cand.append(t)
rnd5 = rng.sample(cand, 5)

conds = []
for r in top5:
    conds.append({"name": f"enr_{r['token']}", "tokens": [r["token"]]})
for t in rnd5:
    conds.append({"name": f"rnd_{t}", "tokens": [t]})
conds.append({"name": "none", "tokens": None})

print("enriched:", [(c["name"], tok2smi[c["tokens"][0]]) for c in conds[:5]])
print("random:  ", [(f"rnd_{t}", tok2smi[t], freq[t]) for t in rnd5])
(HERE / "data" / f"conds_{ORC}.json").write_text(json.dumps(conds, indent=1))
print("conditions written:", len(conds))
