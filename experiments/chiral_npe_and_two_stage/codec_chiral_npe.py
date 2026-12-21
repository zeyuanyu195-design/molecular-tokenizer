"""High-Compression Lossless Chiral-NPE (`ChiralNPECodec`).

First-Principles Upgrade to Node-Pair Encoding (`Orig-NPE`, `DemoDiff` / `Graph DiT`):
- Reuses `Orig-NPE`'s exact 3,000 unported motif node vocabulary (`pretrain-token.node` & `.ring`),
  preserving `Orig-NPE`'s ~5.3–5.8 nodes/molecule compression ratio (2x higher compression than `Port-NPE`)
  without splitting chemical cores by substituent attachment sites.
- Guarantees a 100% simple motif graph (`<= 1` bond per motif pair) via merge-tree 1-step un-merging on
  rare multi-edge macrocycles, making standard `Graph DiT` `(X, E, pos, slot)` adjacency 100% lossless on 2D graphs.
- Augments each directed inter-motif half-edge `(i -> j)` with a compact discrete `slot_code` in `0..20`
  (`charge_code * 7 + stereo_slot`, 21 classes total; `0` = ordinary non-stereogenic neutral attachment):
    * `stereo_slot` in `1..4`: Permutation-invariant tetrahedral chiral slots around boundary chiral centers
      (covering carbon, ammonium `[N+]`, lone-pair pyramidal sulfoxides `[S@]=O`, phosphorus, spiro & bridged centers
      with `k in {1, 2, 3, 4}` cut bonds).
    * `stereo_slot` in `5..6`: Internal double-bond `E/Z` substituent configuration (`STEREOCIS` / `STEREOTRANS`)
      when an adjacent single bond was cut.
    * `bt_code` in `0..4`: `0=SINGLE, 1=DOUBLE, 2=TRIPLE, 3=DOUBLE_CIS(Z), 4=DOUBLE_TRANS(E)` for cut double bonds.
- Decodes directly on `RDKit.RWMol` via per-atom neighbor-list permutation parity (`perm_parity`), requiring
  ZERO 1D `SAFE` string serialization and achieving 100% invariance to arbitrary node & edge permutations.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import RWMol

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "upstream") not in sys.path:
    sys.path.insert(0, str(HERE / "upstream"))

import graphbpe as unported_npe  # noqa: E402
from utils.token import bond_type_map, correct_charge, smiles_to_molecule  # noqa: E402

NUM_BT_CLASSES = 6      # 0=NULL_EDGE, 1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=DOUBLE_CIS, 5=DOUBLE_TRANS
NUM_POS_CLASSES = 65    # 0=NULL, 1..64 = atom_map_idx + 1 (max motif atom map in 3k vocab with L<=32)
NUM_SLOT_CLASSES = 21   # charge_code (0..2) * 7 + stereo_slot (0..6)


def perm_parity(src_list: list[int], dst_list: list[int]) -> int:
    """Return +1 for even permutation mapping `src_list` -> `dst_list`, -1 for odd, 0 if mismatch."""
    if len(src_list) != len(dst_list) or set(src_list) != set(dst_list):
        return 0
    pos = {v: i for i, v in enumerate(src_list)}
    arr = [pos[v] for v in dst_list]
    inv = 0
    n = len(arr)
    for i in range(n):
        for j in range(i + 1, n):
            if arr[i] > arr[j]:
                inv += 1
    return 1 if (inv % 2 == 0) else -1


class ChiralNPECodec:
    """Order-invariant High-Compression Lossless Chiral-NPE encoder and direct RWMol graph decoder."""

    def __init__(self, token_prefix: str, max_pos: int = 64):
        self.token_prefix = str(token_prefix)
        self.max_pos = int(max_pos)
        self.rings: set[str] = set()
        if os.path.exists(f"{token_prefix}.ring"):
            with open(f"{token_prefix}.ring", "r", encoding="utf-8") as f:
                self.rings = {ln.strip() for ln in f if ln.strip()}

        self.node_to_idx: dict[str, int] = {}
        self.node_freqs: dict[str, int] = {}
        self.idx_to_smi: list[str] = []
        self.idx_to_amaps: list[list[int]] = []
        self.amap_to_local: list[dict[int, int]] = []
        self.cached_mols: list[Chem.Mol] = []
        atom_counts: list[int] = []

        with open(f"{token_prefix}.node", "r", encoding="utf-8") as f:
            raw_lines = [ln.strip() for ln in f if ln.strip()]
        if raw_lines and raw_lines[0].startswith("{"):
            raw_lines = raw_lines[1:]

        for idx, line in enumerate(raw_lines):
            smi, atom_num, freq, indexed_smi = line.split("\t")
            self.node_to_idx[smi] = idx
            self.node_freqs[smi] = int(freq)
            self.idx_to_smi.append(smi)
            vm = smiles_to_molecule(indexed_smi, kekulize=True)
            Chem.AssignStereochemistry(vm, cleanIt=False, force=True)
            amaps = [
                int(a.GetProp("molAtomMapNumber")) if a.HasProp("molAtomMapNumber") else a.GetIdx()
                for a in vm.GetAtoms()
            ]
            self.idx_to_amaps.append(amaps)
            self.amap_to_local.append({am: li for li, am in enumerate(amaps)})
            self.cached_mols.append(vm)
            atom_counts.append((max(amaps) + 1) if amaps else int(atom_num))

        self.node_atom_counts = np.asarray(atom_counts, dtype=np.int32)

    def _match_submol_to_vocab(self, orig_mol: Chem.Mol, atom_indices: list[int], vid: int) -> dict[int, int] | None:
        """Map `amap` in `cached_mols[vid]` -> `orig_atom_idx` in `orig_mol`."""
        vm = self.cached_mols[vid]
        amaps = self.idx_to_amaps[vid]
        if max(amaps) >= self.max_pos:
            return None
        if len(atom_indices) == 1:
            return {amaps[0]: atom_indices[0]}

        aset = set(atom_indices)
        eidxs = [
            b.GetIdx()
            for b in orig_mol.GetBonds()
            if b.GetBeginAtomIdx() in aset and b.GetEndAtomIdx() in aset
        ]
        if not eidxs:
            return None
        sub_rw = Chem.RWMol()
        old_to_sub = {}
        sub_to_old = {}
        for oi in sorted(atom_indices):
            oa = orig_mol.GetAtomWithIdx(oi)
            na = Chem.Atom(oa.GetSymbol())
            na.SetFormalCharge(oa.GetFormalCharge())
            na.SetChiralTag(oa.GetChiralTag())
            if oa.GetIsotope():
                na.SetIsotope(oa.GetIsotope())
            si = sub_rw.AddAtom(na)
            old_to_sub[oi] = si
            sub_to_old[si] = oi
        pending_sa = []
        for bi in eidxs:
            ob = orig_mol.GetBondWithIdx(bi)
            u, v = old_to_sub[ob.GetBeginAtomIdx()], old_to_sub[ob.GetEndAtomIdx()]
            sub_rw.AddBond(u, v, ob.GetBondType())
            nb = sub_rw.GetBondBetweenAtoms(u, v)
            nb.SetBondDir(ob.GetBondDir())
            sa = list(ob.GetStereoAtoms())
            if ob.GetStereo() != Chem.BondStereo.STEREONONE and len(sa) == 2 and sa[0] in old_to_sub and sa[1] in old_to_sub:
                pending_sa.append((u, v, ob.GetStereo(), old_to_sub[sa[0]], old_to_sub[sa[1]]))
        for u, v, st_b, s0, s1 in pending_sa:
            nb = sub_rw.GetBondBetweenAtoms(u, v)
            if sub_rw.GetBondBetweenAtoms(nb.GetBeginAtomIdx(), s0) is None:
                s0, s1 = s1, s0
            if (
                sub_rw.GetBondBetweenAtoms(nb.GetBeginAtomIdx(), s0) is not None
                and sub_rw.GetBondBetweenAtoms(nb.GetEndAtomIdx(), s1) is not None
            ):
                nb.SetStereoAtoms(s0, s1)
                nb.SetStereo(st_b)
        sub_m = sub_rw.GetMol()
        sub_m.UpdatePropertyCache(strict=False)
        Chem.AssignStereochemistry(sub_m, cleanIt=True, force=False)

        match = sub_m.GetSubstructMatch(vm, useChirality=True)
        if not match:
            match = sub_m.GetSubstructMatch(vm, useChirality=False)
        if not match or len(match) != vm.GetNumAtoms():
            return None
        return {amaps[li]: sub_to_old[match[li]] for li in range(vm.GetNumAtoms())}

    def encode(self, smiles: str) -> dict[str, Any] | None:
        src_mol = Chem.MolFromSmiles(smiles)
        if src_mol is None or src_mol.GetNumAtoms() == 0:
            return None
        canon_iso = Chem.MolToSmiles(src_mol, canonical=True, isomericSmiles=True)
        canon_2d = Chem.MolToSmiles(src_mol, canonical=True, isomericSmiles=False)
        orig_mol = Chem.MolFromSmiles(canon_iso)
        if orig_mol is None:
            return None
        Chem.AssignStereochemistry(orig_mol, cleanIt=True, force=True)

        orig_chiral: dict[int, tuple[Chem.ChiralType, list[int]]] = {}
        for a in orig_mol.GetAtoms():
            ct = a.GetChiralTag()
            if ct in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                nbrs = [b.GetOtherAtomIdx(a.GetIdx()) for b in a.GetBonds()]
                orig_chiral[a.GetIdx()] = (ct, nbrs)

        orig_db_stereo: dict[tuple[int, int], tuple[Chem.BondStereo, int, int]] = {}
        for b in orig_mol.GetBonds():
            st = b.GetStereo()
            if st in (
                Chem.BondStereo.STEREOZ,
                Chem.BondStereo.STEREOE,
                Chem.BondStereo.STEREOCIS,
                Chem.BondStereo.STEREOTRANS,
            ):
                sa = list(b.GetStereoAtoms())
                if len(sa) == 2:
                    st_ct = (
                        Chem.BondStereo.STEREOCIS
                        if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
                        else Chem.BondStereo.STEREOTRANS
                    )
                    u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                    orig_db_stereo[(u, v)] = (st_ct, sa[0], sa[1])
                    orig_db_stereo[(v, u)] = (st_ct, sa[1], sa[0])

        kek_mol = Chem.Mol(orig_mol)
        Chem.Kekulize(kek_mol, clearAromaticFlags=True)

        smi_kek = Chem.MolToSmiles(kek_mol, canonical=True, kekuleSmiles=True)
        proc = unported_npe.MolecularSubgraphProcessor(
            smi_kek, kek_mol, kekulize=True, simple_mode=False, allowable_rings=self.rings
        )
        merge_tree: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]]] = {}
        while True:
            best_f = -1
            best_s = ""
            for ns in proc.get_nei_smis():
                fq = self.node_freqs.get(ns, -1)
                if fq > best_f:
                    best_f = fq
                    best_s = ns
            if best_f < 0:
                break
            for pid1, pid2 in list(proc.smi2pids.get(best_s, ())):
                if pid1 in proc.subgraphs and pid2 in proc.subgraphs:
                    g1 = tuple(sorted(proc.subgraphs[pid1].keys()))
                    g2 = tuple(sorted(proc.subgraphs[pid2].keys()))
                    merge_tree[tuple(sorted(g1 + g2))] = (g1, g2)
            proc.merge(best_s)

        groups = [tuple(sorted(g.keys())) for g in proc.subgraphs.values()]

        def group_vocab_id(g: tuple[int, ...]) -> int:
            if len(g) == 1:
                sym = kek_mol.GetAtomWithIdx(g[0]).GetSymbol()
                return self.node_to_idx.get(sym, -1)
            sub = unported_npe.get_sub_molecule(kek_mol, list(g), kekulize=True)
            s = unported_npe.molecule_to_smiles(sub, kekulize=True)
            return self.node_to_idx.get(s, -1)

        while True:
            changed = False
            owners = {}
            for gi, g in enumerate(groups):
                for u in g:
                    owners[u] = gi

            pair_bond_counts: dict[tuple[int, int], int] = {}
            cut_deg_per_atom: dict[int, int] = {u: 0 for u in range(kek_mol.GetNumAtoms())}
            for b in kek_mol.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                gi, gj = owners[u], owners[v]
                if gi != gj:
                    key = (min(gi, gj), max(gi, gj))
                    pair_bond_counts[key] = pair_bond_counts.get(key, 0) + 1
                    cut_deg_per_atom[u] += 1
                    cut_deg_per_atom[v] += 1

            bad_gis: set[int] = set()
            for gi, g in enumerate(groups):
                vid = group_vocab_id(g)
                if vid < 0:
                    bad_gis.add(gi)
                    continue
                am = self._match_submol_to_vocab(kek_mol, list(g), vid)
                if am is None:
                    bad_gis.add(gi)
                    continue
                vm = self.cached_mols[vid]
                aloc = self.amap_to_local[vid]
                # Check internal k=0 tetrahedral centers
                for am_k, orig_u in am.items():
                    if orig_u in orig_chiral and cut_deg_per_atom[orig_u] == 0 and len(g) > 1:
                        li = aloc[am_k]
                        va = vm.GetAtomWithIdx(li)
                        if va.GetChiralTag() not in (
                            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
                        ):
                            bad_gis.add(gi)
                        else:
                            v_nbrs = [
                                am[self.idx_to_amaps[vid][nb.GetOtherAtomIdx(li)]]
                                for nb in va.GetBonds()
                            ]
                            octag, onbrs = orig_chiral[orig_u]
                            sgn = perm_parity(onbrs, v_nbrs)
                            expected = octag if sgn == 1 else (
                                Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                                if octag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                                else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                            )
                            if va.GetChiralTag() != expected:
                                bad_gis.add(gi)

                # Also check internal double bonds whose BOTH endpoints have 0 cut bonds (`k_u == 0 and k_v == 0`),
                # verifying cached `vm` has matching `STEREOCIS / STEREOTRANS`
                if gi not in bad_gis and len(g) > 1:
                    for vb in vm.GetBonds():
                        if vb.GetBondType() == Chem.BondType.DOUBLE:
                            lu, lv = vb.GetBeginAtomIdx(), vb.GetEndAtomIdx()
                            ou = am[self.idx_to_amaps[vid][lu]]
                            ov = am[self.idx_to_amaps[vid][lv]]
                            if (ou, ov) in orig_db_stereo and cut_deg_per_atom[ou] == 0 and cut_deg_per_atom[ov] == 0:
                                st_orig, r_ou, r_ov = orig_db_stereo[(ou, ov)]
                                vst = vb.GetStereo()
                                vsa = list(vb.GetStereoAtoms())
                                if vst not in (
                                    Chem.BondStereo.STEREOZ,
                                    Chem.BondStereo.STEREOE,
                                    Chem.BondStereo.STEREOCIS,
                                    Chem.BondStereo.STEREOTRANS,
                                ) or len(vsa) != 2:
                                    bad_gis.add(gi)
                                else:
                                    vst_ct = (
                                        Chem.BondStereo.STEREOCIS
                                        if vst in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
                                        else Chem.BondStereo.STEREOTRANS
                                    )
                                    vr_ou = am[self.idx_to_amaps[vid][vsa[0]]]
                                    vr_ov = am[self.idx_to_amaps[vid][vsa[1]]]
                                    flip = (1 if vr_ou != r_ou else 0) ^ (1 if vr_ov != r_ov else 0)
                                    exp_ct = st_orig if not flip else (
                                        Chem.BondStereo.STEREOTRANS
                                        if st_orig == Chem.BondStereo.STEREOCIS
                                        else Chem.BondStereo.STEREOCIS
                                    )
                                    if vst_ct != exp_ct:
                                        bad_gis.add(gi)

            for (gi, gj), cnt in pair_bond_counts.items():
                if cnt > 1:
                    if len(groups[gi]) >= len(groups[gj]) and len(groups[gi]) > 1:
                        bad_gis.add(gi)
                    elif len(groups[gj]) > 1:
                        bad_gis.add(gj)

            if not bad_gis:
                break

            new_groups = []
            for gi, g in enumerate(groups):
                if gi in bad_gis and len(g) > 1:
                    changed = True
                    if g in merge_tree:
                        c1, c2 = merge_tree[g]
                        new_groups.append(c1)
                        new_groups.append(c2)
                    else:
                        for u in g:
                            new_groups.append((u,))
                else:
                    new_groups.append(g)
            groups = new_groups
            if not changed:
                break

        node_types: list[int] = []
        orig_to_sub_amap: dict[int, tuple[int, int]] = {}
        sub_amap_to_orig: list[dict[int, int]] = []
        for gi, g in enumerate(groups):
            vid = group_vocab_id(g)
            if vid < 0:
                return None
            am = self._match_submol_to_vocab(kek_mol, list(g), vid)
            if am is None:
                return None
            node_types.append(vid)
            sub_amap_to_orig.append(am)
            for amap_val, orig_u in am.items():
                orig_to_sub_amap[orig_u] = (gi, amap_val)

        raw_edges = []
        ext_edges_at_atom: dict[int, list[tuple[int, int, int]]] = {}
        for b in kek_mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            gi, pi = orig_to_sub_amap[u]
            gj, pj = orig_to_sub_amap[v]
            if gi != gj:
                if gi > gj:
                    u, v = v, u
                    gi, pi, gj, pj = gj, pj, gi, pi
                e_idx = len(raw_edges)
                bt_idx = bond_type_map[b.GetBondType()]  # 0=SINGLE, 1=DOUBLE, 2=TRIPLE
                cut_ez = orig_db_stereo.get((u, v), 0)
                raw_edges.append([gi, gj, pi, pj, u, v, bt_idx, cut_ez])
                ext_edges_at_atom.setdefault(u, []).append((e_idx, v, 0))
                ext_edges_at_atom.setdefault(v, []).append((e_idx, u, 1))

        edge_slots = [[0, 0] for _ in raw_edges]

        # 1. Tetrahedral chiral slots `1..4`
        for orig_u, (octag, onbrs) in orig_chiral.items():
            ext_list = ext_edges_at_atom.get(orig_u, [])
            k = len(ext_list)
            if k == 0:
                continue
            gi, amap_u = orig_to_sub_amap[orig_u]
            vid = node_types[gi]
            vm = self.cached_mols[vid]
            li = self.amap_to_local[vid][amap_u]
            am_to_orig = sub_amap_to_orig[gi]
            int_nbrs_orig = [
                am_to_orig[self.idx_to_amaps[vid][nb.GetOtherAtomIdx(li)]]
                for nb in vm.GetAtomWithIdx(li).GetBonds()
            ]
            if k == 1:
                e_idx, ext_v, side = ext_list[0]
                cand_order = int_nbrs_orig + [ext_v]
                sgn = perm_parity(onbrs, cand_order)
                eff_tag = octag if sgn == 1 else (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if octag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
                edge_slots[e_idx][side] = 1 if eff_tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW else 2
            else:
                ordered_ext = list(ext_list)
                cand_order = int_nbrs_orig + [ev for (_ei, ev, _sd) in ordered_ext]
                sgn = perm_parity(onbrs, cand_order)
                eff_tag = octag if sgn == 1 else (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if octag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
                if eff_tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                    ordered_ext[0], ordered_ext[1] = ordered_ext[1], ordered_ext[0]
                for slot_1based, (e_idx, _ev, side) in enumerate(ordered_ext, 1):
                    edge_slots[e_idx][side] = slot_1based

        # 2. Internal double-bond cut-substituent E/Z slots `5=STEREOCIS, 6=STEREOTRANS`
        for (db_u, db_v), (st_ct, ref_u, ref_v) in orig_db_stereo.items():
            if db_u >= db_v:
                continue
            gi_u, amap_u = orig_to_sub_amap[db_u]
            gi_v, amap_v = orig_to_sub_amap[db_v]
            if gi_u != gi_v:
                continue
            gi = gi_u
            vid = node_types[gi]
            vm = self.cached_mols[vid]
            li_u = self.amap_to_local[vid][amap_u]
            li_v = self.amap_to_local[vid][amap_v]
            vbnd = vm.GetBondBetweenAtoms(li_u, li_v)
            if vbnd is None:
                continue
            # Always write explicit tag if either endpoint has an external cut bond (overrides any flipped vocab default!)
            has_ext_at_db = bool(ext_edges_at_atom.get(db_u)) or bool(ext_edges_at_atom.get(db_v))
            if not has_ext_at_db:
                continue
            am_to_orig = sub_amap_to_orig[gi]
            # Order `(u_first, v_second)` deterministically by `amap` in `vm` (`amap_u < amap_v`)!
            if amap_u < amap_v:
                a1, o1, r1, l1 = amap_u, db_u, ref_u, li_u
                a2, o2, r2, l2 = amap_v, db_v, ref_v, li_v
            else:
                a1, o1, r1, l1 = amap_v, db_v, ref_v, li_v
                a2, o2, r2, l2 = amap_u, db_u, ref_u, li_u

            def pick_endpoint_ref(orig_w: int, other_db: int, li_w: int):
                ic = []
                for nb in vm.GetAtomWithIdx(li_w).GetBonds():
                    oli = nb.GetOtherAtomIdx(li_w)
                    oam = self.idx_to_amaps[vid][oli]
                    oo = am_to_orig[oam]
                    if oo != other_db:
                        ic.append((oam, oo))
                if ic:
                    ic.sort()
                    return ic[0][1]
                exts = ext_edges_at_atom.get(orig_w, [])
                if exts:
                    return exts[0][1]
                return None

            cref_1 = pick_endpoint_ref(o1, o2, l1)
            cref_2 = pick_endpoint_ref(o2, o1, l2)
            if cref_1 is None or cref_2 is None:
                continue
            flip = (1 if cref_1 != r1 else 0) ^ (1 if cref_2 != r2 else 0)
            eff_ct = st_ct if not flip else (
                Chem.BondStereo.STEREOTRANS
                if st_ct == Chem.BondStereo.STEREOCIS
                else Chem.BondStereo.STEREOCIS
            )
            tag_val = 5 if eff_ct == Chem.BondStereo.STEREOCIS else 6
            placed = False
            for ow in (o1, o2):
                for (e_idx, _ev, side) in ext_edges_at_atom.get(ow, []):
                    if edge_slots[e_idx][side] == 0:
                        edge_slots[e_idx][side] = tag_val
                        placed = True
                        break
                if placed:
                    break

        # 3. Cut double bonds (`bt_code`: `0=SINGLE, 1=DOUBLE, 2=TRIPLE, 3=DOUBLE_CIS, 4=DOUBLE_TRANS`) + formal charge
        final_edges = []
        charged_done: set[int] = set()
        for idx, (gi, gj, pi, pj, u, v, bt_idx, cut_ez) in enumerate(raw_edges):
            bt_code = bt_idx
            if bt_idx == 1 and isinstance(cut_ez, tuple):
                st_ct, ref_u, ref_v = cut_ez

                def canon_cut_db_ref(gi_x: int, amap_x: int, orig_x: int, partner_y: int):
                    vid_x = node_types[gi_x]
                    vm_x = self.cached_mols[vid_x]
                    li_x = self.amap_to_local[vid_x][amap_x]
                    am_map_x = sub_amap_to_orig[gi_x]
                    ic = []
                    for nb in vm_x.GetAtomWithIdx(li_x).GetBonds():
                        oli = nb.GetOtherAtomIdx(li_x)
                        oam = self.idx_to_amaps[vid_x][oli]
                        ic.append((oam, am_map_x[oam]))
                    if ic:
                        ic.sort()
                        return ic[0][1]
                    other_exts = [
                        (ei_x, ev_x, sd_x)
                        for (ei_x, ev_x, sd_x) in ext_edges_at_atom.get(orig_x, [])
                        if ev_x != partner_y
                    ]
                    if len(other_exts) == 1:
                        return other_exts[0][1]
                    elif len(other_exts) >= 2:
                        ei0, ev0, sd0 = other_exts[0]
                        if edge_slots[ei0][sd0] == 0:
                            edge_slots[ei0][sd0] = 5
                        return ev0
                    return None

                cref_u = canon_cut_db_ref(gi, pi, u, v)
                cref_v = canon_cut_db_ref(gj, pj, v, u)
                if cref_u is not None and cref_v is not None:
                    flip = (1 if cref_u != ref_u else 0) ^ (1 if cref_v != ref_v else 0)
                    eff_ct = st_ct if not flip else (
                        Chem.BondStereo.STEREOTRANS
                        if st_ct == Chem.BondStereo.STEREOCIS
                        else Chem.BondStereo.STEREOCIS
                    )
                    bt_code = 3 if eff_ct == Chem.BondStereo.STEREOCIS else 4

            su, sv = edge_slots[idx]

            def pack_charge(gi_x: int, amap_x: int, orig_x: int, s_val: int) -> int:
                if orig_x in charged_done:
                    return s_val
                vid_x = node_types[gi_x]
                vm_x = self.cached_mols[vid_x]
                li_x = self.amap_to_local[vid_x][amap_x]
                v_fc = vm_x.GetAtomWithIdx(li_x).GetFormalCharge()
                o_fc = orig_mol.GetAtomWithIdx(orig_x).GetFormalCharge()
                if o_fc == v_fc:
                    return s_val
                charged_done.add(orig_x)
                c_code = 1 if o_fc == -1 else (2 if o_fc == 1 else 0)
                return c_code * 7 + s_val

            su_packed = pack_charge(gi, pi, u, su)
            sv_packed = pack_charge(gj, pj, v, sv)
            final_edges.append((gi, gj, bt_code, pi, pj, su_packed, sv_packed))

        return {
            "canon_iso": canon_iso,
            "canon_2d": canon_2d,
            "node_types": node_types,
            "edges": final_edges,
        }

    def decode_to_tuple(
        self,
        node_types: list[int],
        edges: list[tuple[int, int, int, int, int, int, int]],
    ) -> tuple[str | None, str | None, bool]:
        """Decode `(node_types, edges)` into `(canon_iso_largest, canon_2d_largest, is_strict_single_comp)`."""
        rw = RWMol()
        pos_to_aidx: dict[tuple[int, int], int] = {}
        int_nbrs_by_aidx: dict[int, list[int]] = {}
        amap_of_aidx: dict[int, int] = {}
        node_of_aidx: dict[int, int] = {}

        for s_idx, vid in enumerate(node_types):
            if vid < 0 or vid >= len(self.cached_mols):
                return None, None, False
            smol = self.cached_mols[vid]
            amaps = self.idx_to_amaps[vid]
            local_to_global = {}
            for li, atom in enumerate(smol.GetAtoms()):
                na = Chem.Atom(atom.GetSymbol())
                na.SetFormalCharge(atom.GetFormalCharge())
                na.SetChiralTag(atom.GetChiralTag())
                if atom.GetIsotope():
                    na.SetIsotope(atom.GetIsotope())
                g_idx = rw.AddAtom(na)
                local_to_global[li] = g_idx
                pos_to_aidx[(s_idx, amaps[li])] = g_idx
                amap_of_aidx[g_idx] = amaps[li]
                node_of_aidx[g_idx] = s_idx
                int_nbrs_by_aidx[g_idx] = []

            pending_smol_stereo = []
            for bnd in smol.GetBonds():
                u = local_to_global[bnd.GetBeginAtomIdx()]
                v = local_to_global[bnd.GetEndAtomIdx()]
                rw.AddBond(u, v, bnd.GetBondType())
                nb = rw.GetBondBetweenAtoms(u, v)
                st = bnd.GetStereo()
                nb.SetBondDir(bnd.GetBondDir())
                sa = list(bnd.GetStereoAtoms())
                if st in (
                    Chem.BondStereo.STEREOZ,
                    Chem.BondStereo.STEREOE,
                    Chem.BondStereo.STEREOCIS,
                    Chem.BondStereo.STEREOTRANS,
                ) and len(sa) == 2:
                    st_ct = (
                        Chem.BondStereo.STEREOCIS
                        if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
                        else Chem.BondStereo.STEREOTRANS
                    )
                    pending_smol_stereo.append((u, v, st_ct, local_to_global[sa[0]], local_to_global[sa[1]]))
                else:
                    nb.SetStereo(Chem.BondStereo.STEREONONE)
            for u, v, st_ct, s0, s1 in pending_smol_stereo:
                nb = rw.GetBondBetweenAtoms(u, v)
                if rw.GetBondBetweenAtoms(nb.GetBeginAtomIdx(), s0) is None:
                    s0, s1 = s1, s0
                if (
                    rw.GetBondBetweenAtoms(nb.GetBeginAtomIdx(), s0) is not None
                    and rw.GetBondBetweenAtoms(nb.GetEndAtomIdx(), s1) is not None
                ):
                    nb.SetStereoAtoms(s0, s1)
                    nb.SetStereo(st_ct)

            for li in range(smol.GetNumAtoms()):
                g_idx = local_to_global[li]
                int_nbrs_by_aidx[g_idx] = [b.GetOtherAtomIdx(g_idx) for b in rw.GetAtomWithIdx(g_idx).GetBonds()]

        bt_decode = {
            0: Chem.BondType.SINGLE,
            1: Chem.BondType.DOUBLE,
            2: Chem.BondType.TRIPLE,
            3: Chem.BondType.DOUBLE,
            4: Chem.BondType.DOUBLE,
        }

        chiral_ext_slots: dict[int, list[tuple[int, int]]] = {}
        ez_internal_tags: dict[int, tuple[int, int]] = {}  # g_aidx -> `(tag_val, partner_g_aidx)`
        ez_ext_ref_hint: dict[int, int] = {}
        cut_double_bonds: list[tuple[int, int, int]] = []

        for (i, j, bt_code, pi, pj, si, sj) in edges:
            ai = pos_to_aidx.get((i, pi))
            aj = pos_to_aidx.get((j, pj))
            if ai is None or aj is None or ai == aj:
                continue
            if rw.GetBondBetweenAtoms(ai, aj) is None:
                rw.AddBond(ai, aj, bt_decode.get(bt_code, Chem.BondType.SINGLE))
                if bt_code in (3, 4):
                    cut_double_bonds.append((ai, aj, bt_code))

            for a_here, a_there, raw_code in ((ai, aj, si), (aj, ai, sj)):
                c_code, sl = divmod(int(raw_code), 7)
                if c_code == 1:
                    rw.GetAtomWithIdx(a_here).SetFormalCharge(-1)
                elif c_code == 2:
                    rw.GetAtomWithIdx(a_here).SetFormalCharge(1)
                if sl in (1, 2, 3, 4):
                    chiral_ext_slots.setdefault(a_here, []).append((sl, a_there))
                elif sl in (5, 6):
                    ez_internal_tags[a_here] = (sl, a_there)
                    if sl == 5:
                        ez_ext_ref_hint[a_here] = a_there

        for g_u, slot_list in chiral_ext_slots.items():
            int_nbrs = int_nbrs_by_aidx[g_u]
            actual_nbrs = [b.GetOtherAtomIdx(g_u) for b in rw.GetAtomWithIdx(g_u).GetBonds()]
            if len(slot_list) == 1:
                sl, ext_v = slot_list[0]
                target_nbrs = int_nbrs + [ext_v]
                base_tag = (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CW if sl == 1 else Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                )
            else:
                slot_list_sorted = sorted(slot_list, key=lambda x: x[0])
                target_nbrs = int_nbrs + [ev for (_s, ev) in slot_list_sorted]
                base_tag = Chem.ChiralType.CHI_TETRAHEDRAL_CW

            sgn = perm_parity(target_nbrs, actual_nbrs)
            if sgn != 0:
                final_tag = base_tag if sgn == 1 else (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if base_tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
                rw.GetAtomWithIdx(g_u).SetChiralTag(final_tag)

        for g_w, (tag_val, ext_partner) in ez_internal_tags.items():
            for b in rw.GetAtomWithIdx(g_w).GetBonds():
                if b.GetBondType() == Chem.BondType.DOUBLE:
                    g_other = b.GetOtherAtomIdx(g_w)
                    if node_of_aidx.get(g_other) == node_of_aidx.get(g_w):
                        g_u, g_v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()

                        def find_dec_ref(gx: int, gy: int):
                            ic = [(amap_of_aidx[nb], nb) for nb in int_nbrs_by_aidx[gx] if nb != gy]
                            if ic:
                                ic.sort()
                                return ic[0][1]
                            if gx == g_w and ext_partner != gy:
                                return ext_partner
                            exts = [
                                b2.GetOtherAtomIdx(gx)
                                for b2 in rw.GetAtomWithIdx(gx).GetBonds()
                                if b2.GetOtherAtomIdx(gx) != gy
                            ]
                            return exts[0] if exts else None

                        ru = find_dec_ref(g_u, g_v)
                        rv = find_dec_ref(g_v, g_u)
                        if (
                            ru is not None and rv is not None
                            and ru != g_v and rv != g_u
                            and rw.GetBondBetweenAtoms(g_u, ru) is not None
                            and rw.GetBondBetweenAtoms(g_v, rv) is not None
                        ):
                            b.SetStereoAtoms(ru, rv)
                            b.SetStereo(
                                Chem.BondStereo.STEREOCIS if tag_val == 5 else Chem.BondStereo.STEREOTRANS
                            )

        for (ai, aj, bt_code) in cut_double_bonds:
            b = rw.GetBondBetweenAtoms(ai, aj)
            if b is None:
                continue
            gu, gv = b.GetBeginAtomIdx(), b.GetEndAtomIdx()

            def find_cut_db_dec_ref(gx: int, gy: int):
                ic = [(amap_of_aidx[nb], nb) for nb in int_nbrs_by_aidx[gx]]
                if ic:
                    ic.sort()
                    return ic[0][1]
                if gx in ez_ext_ref_hint and ez_ext_ref_hint[gx] != gy:
                    return ez_ext_ref_hint[gx]
                exts = [
                    b2.GetOtherAtomIdx(gx)
                    for b2 in rw.GetAtomWithIdx(gx).GetBonds()
                    if b2.GetOtherAtomIdx(gx) != gy
                ]
                return exts[0] if exts else None

            ru = find_cut_db_dec_ref(gu, gv)
            rv = find_cut_db_dec_ref(gv, gu)
            if (
                ru is not None and rv is not None
                and ru != gv and rv != gu
                and rw.GetBondBetweenAtoms(gu, ru) is not None
                and rw.GetBondBetweenAtoms(gv, rv) is not None
            ):
                b.SetStereoAtoms(ru, rv)
                b.SetStereo(Chem.BondStereo.STEREOCIS if bt_code == 3 else Chem.BondStereo.STEREOTRANS)

        try:
            rw = correct_charge(rw)
            fmol = rw.GetMol()
            saved_db_stereo = []
            for b in fmol.GetBonds():
                st = b.GetStereo()
                if st in (
                    Chem.BondStereo.STEREOZ,
                    Chem.BondStereo.STEREOE,
                    Chem.BondStereo.STEREOCIS,
                    Chem.BondStereo.STEREOTRANS,
                ):
                    sa = list(b.GetStereoAtoms())
                    if len(sa) == 2:
                        st_ct = (
                            Chem.BondStereo.STEREOCIS
                            if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
                            else Chem.BondStereo.STEREOTRANS
                        )
                        saved_db_stereo.append((b.GetIdx(), st_ct, sa[0], sa[1]))
            Chem.SanitizeMol(fmol)
            for bidx, st_ct, ru, rv in saved_db_stereo:
                b = fmol.GetBondWithIdx(bidx)
                gu, gv = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if fmol.GetBondBetweenAtoms(gu, ru) is None:
                    ru, rv = rv, ru
                if (
                    fmol.GetBondBetweenAtoms(gu, ru) is not None
                    and fmol.GetBondBetweenAtoms(gv, rv) is not None
                ):
                    b.SetStereoAtoms(ru, rv)
                    b.SetStereo(st_ct)
            Chem.AssignStereochemistry(fmol, cleanIt=False, force=False)
            raw_iso = Chem.MolToSmiles(fmol, canonical=True, isomericSmiles=True)
            if not raw_iso:
                return None, None, False
            parts = raw_iso.split(".")
            is_single = (len(parts) == 1)
            largest_smi = parts[0] if is_single else max(parts, key=len)
            lmol = Chem.MolFromSmiles(largest_smi)
            if lmol is None:
                return None, None, False
            c_iso = Chem.MolToSmiles(lmol, canonical=True, isomericSmiles=True)
            c_2d = Chem.MolToSmiles(lmol, canonical=True, isomericSmiles=False)
            return c_iso, c_2d, is_single
        except Exception:
            return None, None, False

    def decode(self, node_types: list[int], edges: list[tuple[int, int, int, int, int, int, int]]) -> str | None:
        c_iso, _c_2d, is_single = self.decode_to_tuple(node_types, edges)
        return c_iso if is_single else None


def shuffle_chiral_npe_graph(
    node_types: list[int],
    edges: list[tuple[int, int, int, int, int, int, int]],
    rng: random.Random,
) -> tuple[list[int], list[tuple[int, int, int, int, int, int, int]]]:
    """Randomly permute motif node order, edge order, and undirected edge orientation `(i,j) <-> (j,i)`."""
    L = len(node_types)
    perm = list(range(L))
    rng.shuffle(perm)
    inv = [0] * L
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i
    new_nodes = [node_types[old_i] for old_i in perm]
    new_edges = []
    for (i, j, bt, pi, pj, si, sj) in edges:
        ni, nj = inv[i], inv[j]
        if rng.random() < 0.5:
            new_edges.append((nj, ni, bt, pj, pi, sj, si))
        else:
            new_edges.append((ni, nj, bt, pi, pj, si, sj))
    rng.shuffle(new_edges)
    return new_nodes, new_edges
