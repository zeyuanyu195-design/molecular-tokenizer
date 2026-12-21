"""Recover tetrahedral orientation after connecting the numbered fragment graphs."""
import json
import sys
from pathlib import Path
from collections import defaultdict

from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from network_codec import network, assemble_network

ORDERS = ("numbered", "chemical_rank", "inside_first", "element_then_rank")
# Each recipe stores a tag relative to an explicit order of bonded neighbors.
RECIPES = [(False, "numbered", 0)] + [
    (guard, order, tag) for guard in (False, True) for order in ORDERS for tag in (1, 2)]


def append_atoms(rw, graph, states):
    off = rw.GetNumAtoms()
    for z, (charge, isotope, radical, hydrogen) in zip(graph["z"], states, strict=True):
        atom = Chem.Atom(z)
        atom.SetFormalCharge(charge)
        atom.SetIsotope(isotope)
        if radical:
            atom.SetNumRadicalElectrons(radical)
            atom.SetNoImplicit(True)
        if hydrogen:
            atom.SetNumExplicitHs(hydrogen - 1)
            atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    for u, v, order in graph["edges"]:
        rw.AddBond(off + u, off + v, Chem.BondType.values[order])
    return off


def symmetry(mol):
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False,
                                        includeIsotopes=True, includeAtomMaps=False))


def ref_classes(graph):
    rw = Chem.RWMol()
    append_atoms(rw, graph, graph["states"])
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)
    return symmetry(mol)


def parity(indices):
    return sum(a > b for pos, a in enumerate(indices) for b in indices[pos + 1:]) % 2


class StereoFrame:
    def __init__(self, words, motifs, edges):
        rw = Chem.RWMol()
        self.offsets = []
        for w in words:
            graph = motifs[str(w["a"])]["graph"]
            states = list(graph["states"])
            for field, atom, value in w["chemistry"]:
                if field == "states":
                    states[atom] = value
            self.offsets.append(append_atoms(rw, graph, states))
        self.offsets.append(rw.GetNumAtoms())
        for src, dst, order, u, v, _ in edges:
            rw.AddBond(self.offsets[src] + u, self.offsets[dst] + v, Chem.BondType.values[order])
        self.mol = rw.GetMol()
        Chem.SanitizeMol(self.mol)
        self.ranks = symmetry(self.mol)
        self.potential = {s.centeredOn for s in Chem.FindPotentialStereo(self.mol)
                          if s.type == Chem.StereoType.Atom_Tetrahedral}

    def slots(self, pos, classes, mode):
        if mode == "local":
            return range(len(classes))
        off = self.offsets[pos]
        by_class = defaultdict(list)
        for index, label in enumerate(classes):
            by_class[label].append(index)
        mapping = list(range(len(classes)))
        for sites in by_class.values():
            for idx, site in zip(sites, sorted(sites, key=lambda s: (self.ranks[off+s], s))):
                mapping[idx] = site
        return mapping

    def field(self, pos, local):
        off, end = self.offsets[pos:pos+2]
        atom = self.mol.GetAtomWithIdx(off + local)
        neighbors = sorted(n.GetIdx() for n in atom.GetNeighbors())
        def rank(i):
            return self.ranks[i]
        def internal(i):
            return (0, i-off) if off <= i < end else (1, rank(i))
        def element(i):
            n = self.mol.GetAtomWithIdx(i)
            return n.GetAtomicNum(), n.GetIsotope(), rank(i)
        flags = [0]
        for key in (rank, internal, element):
            # Do not treat arbitrary assignments to chemically tied neighbors as evidence.
            keys = [key(i) for i in neighbors]
            flags.append(parity(sorted(neighbors, key=key)) if len(set(keys)) == len(keys) else 0)
        return flags, off + local in self.potential


def evaluate(recipe, field):
    guarded, order, tag = recipe
    parities, potential = field
    if not tag or (guarded and not potential):
        return 0
    return 3-tag if parities[ORDERS.index(order)] else tag


def resolve(words, book, edges):
    """Words and their reconstructed graph are the only inputs to the orientation rules."""
    if not any("stereo" in w for w in words):
        return words
    frame = StereoFrame(words, book["motifs"], edges)
    result = []
    for pos, word in enumerate(words):
        if "stereo" not in word:
            result.append(word)
            continue
        key = str(word["a"])
        ref = book["motifs"][key]["graph"]["chi"]
        mode, recipes = word["stereo"]
        slots = frame.slots(pos, book["site_classes"][key], mode)
        # Unlisted slots default to zero in a pooled word. Legacy singleton words
        # continue using their reference graph and explicit overrides.
        tags = [0] * len(ref)
        for slot, guard, order, orientation in recipes:
            local = slots[slot]
            tags[local] = evaluate((guard, order, orientation), frame.field(pos, local))
        chemistry = word["chemistry"] + [["chi", i, t] for i, t in enumerate(tags) if t != ref[i]]
        result.append(dict(word, chemistry=chemistry))
    return result


def decode(ids, book):
    words = [book["entries"][i] for i in ids]
    edges = network(ids, book)
    return assemble_network(resolve(words, book, edges), book["motifs"], edges)


if __name__ == "__main__":
    print(decode(json.loads(sys.argv[2]), json.loads(Path(sys.argv[1]).read_bytes())))
