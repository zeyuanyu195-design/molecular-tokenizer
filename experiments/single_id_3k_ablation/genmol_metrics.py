"""Compute GenMol-defined de novo metrics for our run2 model:
Validity / Uniqueness / Quality (QED>=0.6 & SA<=4) / Diversity (mean pairwise
Tanimoto of Morgan fingerprints). Same n=1000 protocol as the GenMol paper."""
import json
import random
import sys
import time
from pathlib import Path

import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.QED import qed as _qed

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "codec"))

MAX_LEN = 66


def sascorer(m):
    try:
        from sascorer import calculateScore
        return calculateScore(m)
    except Exception as e:
        raise SystemExit(f"SA score unavailable: {e}")


def main():
    from train import Model
    from guided import fill, rows_to_tokens  # reuse generation loop
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(1)

    run = HERE / "run2"
    vocab = json.loads((run / "vocab.json").read_text())
    specials = {"<pad>", "<mask>", "<bos>", "<eos>"}
    stoi = {k if k in specials else int(k): v for k, v in vocab["stoi"].items()}
    itos = {v: (k if k in specials else int(k)) for k, v in vocab["stoi"].items()}
    pad = stoi["<pad>"]

    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    a = ckpt["args"]
    model = Model(ckpt["vocab"], a["dim"], a["layers"], a["heads"], 0.0, MAX_LEN)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    seqs = []
    import gzip
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)[1])
    n = 1000
    lengths = torch.tensor([min(len(seqs[rng.randrange(len(seqs))]), MAX_LEN - 2)
                            for _ in range(n)], device=device)
    x = torch.full((n, MAX_LEN), stoi["<mask>"], dtype=torch.long)
    x[:, 0] = stoi["<bos>"]
    ar = torch.arange(MAX_LEN)
    for r in range(n):
        x[r][ar >= (lengths[r].item() + 1)] = pad
    x = x.to(device)
    fill(model, stoi, x, device, steps=32, temperature=1.0)
    toks_list = rows_to_tokens(x, stoi, itos)

    from decode_api import Book
    book = Book(str(HERE / "data" / "dictionary.json"))
    smiles = []
    for toks in toks_list:
        s = book.decode(toks)
        if s is None:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None or "." in s:
            continue
        smiles.append(Chem.MolToSmiles(m))

    uniq = sorted(set(smiles))
    # Quality: QED>=0.6 and SA<=4 (GenMol definition, following Jin et al. 2020)
    qed_vals, sa_vals = [], []
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        qed_vals.append(_qed(m))
        sa_vals.append(sascorer(m))
    quality = sum(1 for q, s in zip(qed_vals, sa_vals) if q >= 0.6 and s <= 4)
    # Diversity: mean pairwise Tanimoto distance on 2048-bit Morgan fingerprints
    mols = [Chem.MolFromSmiles(s) for s in uniq]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    sim_sum = 0.0
    for i in range(len(fps) - 1):
        sim_sum += sum(1 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
    n_pairs = len(fps) * (len(fps) - 1) / 2
    diversity = sim_sum / max(n_pairs, 1)
    res = {
        "n_generated": n,
        "valid": len(smiles), "validity": round(len(smiles) / n, 4),
        "unique": len(uniq), "uniqueness": round(len(uniq) / max(len(smiles), 1), 4),
        "quality": round(quality / max(len(uniq), 1), 4),
        "qed_ge_0.6": round(sum(1 for q in qed_vals if q >= 0.6) / max(len(uniq), 1), 4),
        "sa_le_4": round(sum(1 for s in sa_vals if s <= 4) / max(len(uniq), 1), 4),
        "diversity": round(diversity, 4),
    }
    (HERE / "results" / "denovo_genmol_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
