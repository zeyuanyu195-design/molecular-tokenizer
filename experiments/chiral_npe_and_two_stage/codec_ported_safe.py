"""Order-Invariant Kekulized Ported-NPE + NPE Merge-Tree Backoff + `++1` SAFE Codec.

Key properties:
1. Kekulizes every molecule upfront (matching upstream DemoDiff `kekulize=True`), eliminating
   all fractional 1.5-order shattered aromatic bonds so every open port is strictly SINGLE, DOUBLE, or TRIPLE.
2. Extracts purely intrinsic local ported-fragment templates (`[*:1]..[*:d]`) with zero sequence-order dependence.
3. Supports NPE binary merge-tree hierarchical backoff: out-of-vocabulary multi-atom fragments un-merge
   step-by-step along their exact NPE merge tree before ever falling back to 1-atom Kekule templates.
4. Deterministic `next_id = 101; next_id += 1` SAFE assembly (`%(101), %(102), ...`), 100% invariant
   to fragment permutation and edge-pairing order.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

import graphbpe as npe  # noqa: E402


def segment_molecule_with_merge_tree(smiles: str, rings_set: set[str], merge_freqs: dict[str, int]):
    """Kekulize `smiles` and run exact NPE greedy merging while recording the binary merge tree.

    Returns:
      mol: Kekulized RDKit Mol (aromatic flags cleared, chiral & stereo preserved)
      top_groups: list of sorted atom-index tuples for top-level NPE motifs
      tree: dict mapping merged group tuple -> (left_group_tuple, right_group_tuple)
      canon_iso: canonical isomeric SMILES of input molecule
      canon_2d: canonical 2D (non-isomeric) SMILES of input molecule
    """
    src_mol = Chem.MolFromSmiles(smiles)
    if src_mol is None or src_mol.GetNumAtoms() == 0:
        return None
    canon_iso = Chem.MolToSmiles(src_mol, canonical=True, isomericSmiles=True)
    canon_2d = Chem.MolToSmiles(src_mol, canonical=True, isomericSmiles=False)

    # Canonicalize & Kekulize exactly as upstream GraphBPE
    norm_smi = Chem.MolToSmiles(src_mol, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(norm_smi)
    if mol is None:
        return None
    Chem.Kekulize(mol, clearAromaticFlags=True)

    if mol.GetNumAtoms() == 1:
        return mol, [(0,)], {}, canon_iso, canon_2d

    proc_smi = Chem.MolToSmiles(mol, canonical=True, kekuleSmiles=True)
    proc_mol = Chem.Mol(mol)
    p = npe.MolecularSubgraphProcessor(proc_smi, proc_mol, True, False, rings_set)

    tree: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]]] = {}
    while merge_freqs:
        nei = p.get_nei_smis()
        rule = max((x for x in nei if x in merge_freqs), key=merge_freqs.__getitem__, default=None)
        if rule is None:
            break
        for pid1, pid2 in list(p.smi2pids.get(rule, ())):
            if pid1 in p.subgraphs and pid2 in p.subgraphs:
                g1 = tuple(sorted(p.subgraphs[pid1]))
                g2 = tuple(sorted(p.subgraphs[pid2]))
                gn = tuple(sorted(g1 + g2))
                tree[gn] = (g1, g2)
        p.merge(rule)

    top_groups = [tuple(sorted(g)) for g in p.subgraphs.values()]
    return mol, top_groups, tree, canon_iso, canon_2d


def canonicalize_ported_fragment(frag_mol: Chem.Mol):
    """Assign purely intrinsic local port slot indices 1..d to dummy atoms of Kekulized `frag_mol`."""
    m = Chem.Mol(frag_mol)
    m.UpdatePropertyCache(strict=False)
    edge_id_by_idx = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            edge_id_by_idx[a.GetIdx()] = int(a.GetIsotope())
            a.SetIsotope(0)
            a.SetAtomMapNum(0)

    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=True))
    dummies = []
    for idx in edge_id_by_idx:
        da = m.GetAtomWithIdx(idx)
        bnd = da.GetBonds()[0]
        nbr = bnd.GetOtherAtomIdx(idx)
        bt = int(round(bnd.GetBondTypeAsDouble()))  # strictly 1, 2, or 3 in Kekule mode!
        dummies.append((ranks[nbr], bt, ranks[idx], idx))
    dummies.sort()

    old_edge_ids_by_slot = []
    port_bond_orders = []
    for slot_1based, (_rn, bt, _rd, idx) in enumerate(dummies, 1):
        m.GetAtomWithIdx(idx).SetAtomMapNum(slot_1based)
        old_edge_ids_by_slot.append(edge_id_by_idx[idx])
        port_bond_orders.append(bt)

    heavy_atoms = sorted((ranks[a.GetIdx()], a.GetIdx()) for a in m.GetAtoms() if a.GetAtomicNum() > 0)
    root_idx = heavy_atoms[0][1]
    template_smi = Chem.MolToSmiles(
        m, rootedAtAtom=root_idx, canonical=True, isomericSmiles=True, kekuleSmiles=True
    )
    return template_smi, old_edge_ids_by_slot, tuple(port_bond_orders), len(heavy_atoms)


def extract_ported_partition(mol: Chem.Mol, groups: list[tuple[int, ...]]):
    """Given atom-group partition `groups`, return intrinsic ported fragment records and port pairs."""
    n_atoms = mol.GetNumAtoms()
    owners = [0] * n_atoms
    for gi, g in enumerate(groups):
        for u in g:
            owners[u] = gi

    cut_bidxs = []
    dummy_labels = []
    eid = 0
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if owners[u] != owners[v]:
            eid += 1
            cut_bidxs.append(b.GetIdx())
            dummy_labels.append((eid, eid))

    if not cut_bidxs:
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True, kekuleSmiles=True)
        return [(smi, (), mol.GetNumAtoms(), tuple(range(n_atoms)))], []

    fmol = Chem.FragmentOnBonds(mol, cut_bidxs, dummyLabels=dummy_labels)
    atom_tuples = Chem.GetMolFrags(fmol, asMols=False, sanitizeFrags=False)
    mol_frags = Chem.GetMolFrags(fmol, asMols=True, sanitizeFrags=False)

    frag_records = []
    endpoints = {}
    for fi, (af, fm) in enumerate(zip(atom_tuples, mol_frags)):
        orig_group = tuple(sorted(u for u in af if u < n_atoms))
        tsmi, eids, borders, n_heavy = canonicalize_ported_fragment(fm)
        frag_records.append((tsmi, borders, n_heavy, orig_group))
        for s0, e in enumerate(eids):
            endpoints.setdefault(e, []).append((fi, s0))

    pairs = []
    for e in sorted(endpoints):
        (f1, s1), (f2, s2) = endpoints[e]
        pairs.append(((f1, s1), (f2, s2)))
    return frag_records, pairs


def encode_with_merge_tree_backoff(
    mol: Chem.Mol,
    top_groups: list[tuple[int, ...]],
    tree: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]]],
    allowed_vocab: set[str],
):
    """Step-by-step NPE binary merge-tree backoff (100% independent of sequence order!).

    Any multi-atom group whose intrinsic ported Kekule template is absent from `allowed_vocab`
    un-merges 1 level along `tree[g] -> (g1, g2)` (or into 1-atom Kekule groups if `g` is a ring leaf).
    """
    groups = list(top_groups)
    backoff_steps = 0
    while True:
        frec, pairs = extract_ported_partition(mol, groups)
        bad_groups = {orig_g for (tsmi, _bo, nh, orig_g) in frec if tsmi not in allowed_vocab and nh > 1}
        if not bad_groups:
            covered = all(tsmi in allowed_vocab for (tsmi, _bo, _nh, _og) in frec)
            return [(tsmi, bo, nh) for (tsmi, bo, nh, _og) in frec], pairs, backoff_steps, covered

        backoff_steps += 1
        new_groups = []
        progressed = False
        for g in groups:
            if g in bad_groups and len(g) > 1:
                progressed = True
                if g in tree:
                    c1, c2 = tree[g]
                    new_groups.append(c1)
                    new_groups.append(c2)
                else:
                    for u in g:
                        new_groups.append((u,))
            else:
                new_groups.append(g)
        groups = new_groups
        if not progressed:
            return [(tsmi, bo, nh) for (tsmi, bo, nh, _og) in frec], pairs, backoff_steps, False


def assemble_safe_plusplus(template_smis: list[str], port_pairs: list[tuple[tuple[int, int], tuple[int, int]]], start_id: int = 101) -> str:
    """Assign incrementing `++1` extended ring digits `%(101), %(102)...` to paired ports and emit SAFE."""
    if len(template_smis) == 1 and not port_pairs:
        return template_smis[0]

    assigned = {}
    next_id = start_id
    for (f1, s1), (f2, s2) in port_pairs:
        assigned[(f1, s1 + 1)] = next_id
        assigned[(f2, s2 + 1)] = next_id
        next_id += 1

    safe_parts = []
    for fi, tsmi in enumerate(template_smis):
        def repl(m):
            bond, slot = m.group(1), int(m.group(2))
            return f"{bond}%({assigned[(fi, slot)]})"

        # First replace parenthesized dummy branches `([*:k])` -> `%(lid)`, then bare trailing `[*:k]` -> `%(lid)`
        s = re.sub(r"\(([=#/\\]?)\[\*:(\d+)\]\)", repl, tsmi)
        s = re.sub(r"([=#/\\]?)\[\*:(\d+)\]", repl, s)
        safe_parts.append(s)
    return ".".join(safe_parts)
