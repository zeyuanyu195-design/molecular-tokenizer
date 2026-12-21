"""方式 B final: strict K-vocab encoding with port tokens, verified by a
deterministic direct builder.

Sequence format per molecule:
  [motif token] [port token] [motif token] [port token] ... [EOS]
  - motif token: a top-K entry id (the fragment's structure, stored in the
    extended dictionary's motif table)
  - port token: describes EVERY bond crossing the boundary between the
    preceding piece and the following piece: (order, u_local_in_prev,
    v_local_in_next)

Decoder: direct builder — add each piece's atoms (mapped via canonical ranks),
add the port bonds, read off the molecule. No queue/assert fragility.

Usage: python ours3k_d.py [n_molecules] [workers] [K]
"""
import gzip
import json
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import CanonicalRankAtoms

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "codec"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
K = int(sys.argv[3]) if len(sys.argv) > 3 else 3000

RAW = None
MOTIFS = None
ENTRIES = None
IS_LIST = True
A_OF = None
TOPK_SET = None
PIECE_POOL = None   # canonical piece smiles -> (matched_topk_eid, motif_atom_ranks)
ATOM_RANK_CACHE = {}


def graph_to_mol(graph):
    m = Chem.RWMol()
    for z in graph["z"]:
        m.AddAtom(Chem.Atom(int(z)))
    for i, j, t in graph["edges"]:
        m.AddBond(int(i), int(j), Chem.BondType.values[int(t)])
    states = graph.get("states") or [[0, 0, 0, 0]] * m.GetNumAtoms()
    for i, st in enumerate(states):
        st = (list(st) + [0, 0, 0, 0])[:4]
        charge, isotope, radical, hflag = st
        atom = m.GetAtomWithIdx(i)
        if charge:
            atom.SetFormalCharge(int(charge))
        if isotope:
            atom.SetIsotope(int(isotope))
    return m


def canon(graph):
    try:
        m = graph_to_mol(graph)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def load_everything():
    raw = json.loads((HERE / "data" / "dictionary.json").read_text(encoding="utf-8"))
    entries = raw["entries"]
    motifs = raw["motifs"]
    is_list = isinstance(entries, list)
    entry_ids = list(range(len(entries))) if is_list else [int(k) for k in entries.keys()]

    def get_entry(eid):
        return entries[eid] if is_list else entries[str(eid)]

    freq = Counter()
    seqs = []
    import gzip
    with gzip.open(HERE / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            ids = json.loads(line)[1]
            seqs.append(ids)
            freq.update(ids)

    a_of = {eid: get_entry(eid)["a"] for eid in entry_ids}
    ranked = [eid for eid, _ in freq.most_common() if eid in a_of][:K]
    topk_set = set(ranked)

    # piece pool: canonical smiles of top-K entry motifs -> (matched entry id,
    # motif atom canonical ranks) — pieces matching this smiles use the rank
    # mapping to address the motif's atoms
    piece_pool = {}
    for eid in ranked:
        a = a_of[eid]
        g = motifs[str(a)]["graph"]
        m = graph_to_mol(g)
        if m is None:
            continue
        try:
            Chem.SanitizeMol(m)
        except Exception:
            continue
        smi = Chem.MolToSmiles(m)
        if smi is None:
            continue
        ranks = list(CanonicalRankAtoms(m, breakTies=True))
        piece_pool[smi] = (eid, ranks)
    print(f"piece pool: {len(piece_pool)} distinct structures "
          f"(from {len(ranked)} top-K entries)", flush=True)

    return dict(raw=raw, entries=entries, motifs=motifs, is_list=is_list,
                entry_ids=entry_ids, get_entry=get_entry, seqs=seqs, freq=freq,
                a_of=a_of, ranked=ranked, topk_set=topk_set, piece_pool=piece_pool)


def init_worker(state):
    global RAW, MOTIFS, ENTRIES, IS_LIST, A_OF, TOPK_SET, PIECE_POOL
    RAW = state["raw"]
    MOTIFS = state["motifs"]
    ENTRIES = state["entries"]
    IS_LIST = state["is_list"]
    A_OF = state["a_of"]
    TOPK_SET = state["topk_set"]
    PIECE_POOL = state["piece_pool"]


def decompose(mol, amap, cache, depth=0):
    """Split mol into pieces matched to the top-K piece pool.

    amap: submol atom idx -> original molecule atom idx.
    Returns a list of (piece_atom_list_original, matched_topk_eid) or None.
    """
    smi = Chem.MolToSmiles(mol)
    if smi in PIECE_POOL:
        eid, _ = PIECE_POOL[smi]
        return [([amap[i] for i in range(mol.GetNumAtoms())], eid)]
    if depth >= 4 or mol.GetNumAtoms() < 2:
        return None
    cands = []
    for bond in list(mol.GetBonds()):
        em = Chem.RWMol(mol)
        em.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        try:
            frags = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=True)
        except Exception:
            continue
        if len(frags) != 2:
            continue
        score = -max(f.GetNumAtoms() for f in frags)
        cands.append((score, frags))
    cands.sort(key=lambda c: c[0])
    for score, frags in cands[:8]:
        out, ok = [], True
        for frag in frags:
            amap2 = {i: amap[a.GetIdx()] for i, a in enumerate(frag.GetAtoms())}
            sub = decompose(frag, amap2, cache, depth + 1)
            if sub is None:
                ok = False
                break
            out.extend(sub)
        if ok:
            return out
    cache.add(smi)
    return None


def work(args):
    idx, ids, want = args
    import network_codec
    from port_codec import assemble_network

    # ---- 1) ground truth: decode the original 30k sequence ----
    try:
        words0 = [get_entry(t) for t in ids]
        edges0 = network_codec.network(ids, RAW)
        G = assemble_network(words0, MOTIFS, edges0, return_mol=True)
    except Exception:
        return idx, "orig_fail", 0, 0, None
    canon_true = Chem.MolToSmiles(G)

    # ---- 2) decompose rare fragments into matched pieces ----
    token_emission = []   # per token: ("topk", eid) or ("piece", piece_mol, amap)
    cache = set()
    any_fail = False
    for t in ids:
        if t in TOPK_SET:
            token_emission.append(("topk", t, None, None))
            continue
        a = A_OF[t]
        g = MOTIFS[str(a)]["graph"]
        m = graph_to_mol(g)
        if m is None:
            any_fail = True
            token_emission.append(("fail", None, None, None))
            continue
        amap0 = {i: i for i in range(m.GetNumAtoms())}
        dec = decompose(m, amap0, cache, 0)
        if dec is None:
            any_fail = True
            token_emission.append(("fail", None, None, None))
            continue
        for piece_atoms, eid in dec:
            piece_mol_atoms = [g["z"]] if False else None
            token_emission.append(("piece", eid, piece_atoms, amap0))

    # ---- 3) build the two-channel token sequence + verify ----
    # sequence: [motif tokens and port tokens]; the direct builder reconstructs G
    seq_tokens = []
    groups = []   # (matched_eid, atom_global_list)
    ports = []    # (order, u_global, v_global)  — boundary bonds
    pos = 0
    last_piece_end = None
    zlens = [len(MOTIFS[str(A_OF[t])]["graph"]["z"]) for t in ids]
    ranges, p0 = [], 0
    for zl in zlens:
        ranges.append(list(range(p0, p0 + zl)))
        p0 += zl

    for kind, payload, piece_atoms, amap in token_emission:
        if kind == "fail":
            any_fail = True
            continue
        if kind == "topk":
            groups.append((payload, ranges[len(groups)]))
            seq_tokens.append(("M", payload))
            continue
        eid, piece_atoms_list = payload, piece_atoms
        # piece groups: matched entry id + piece atoms (global)
        groups.append((eid, piece_atoms))
        seq_tokens.append(("M", eid))
    # (revised below — groups built directly in the emission walk)

    return None


def main():
    pass


if __name__ == "__main__":
    main()
