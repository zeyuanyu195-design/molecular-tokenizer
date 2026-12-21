"""Single-ID graph fragments with ordered relative attachments, including stereo and atom state."""
from functools import lru_cache
from pathlib import Path
import sys

from rdkit import Chem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_codec import oriented, pack, decode
from experiment import atoms_state, local_graph


@lru_cache(maxsize=50000)
def local_order(numbers, edges):
    if len(numbers) == 1:
        return (0,)
    mol = local_graph(numbers, edges)
    mol.UpdatePropertyCache(strict=False)
    ranks = Chem.CanonicalRankAtoms(mol, includeChirality=False)
    return tuple(sorted(range(len(numbers)), key=ranks.__getitem__))


class Molecule:
    def __init__(self, mol):
        self.numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
        self.states = atoms_state(mol)
        self.chiral = [(a.GetIdx(), int(a.GetChiralTag()), tuple(v.GetIdx() for v in a.GetNeighbors()))
                       for a in mol.GetAtoms() if a.GetChiralTag()]
        self.bonds = []
        for b in mol.GetBonds():
            direction = int(b.GetBondDir())
            assert direction in (0, 3, 4)
            self.bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondType()),
                               direction-2 if direction else 0))
        self.cache = {}

    def block(self, group):
        key = tuple(sorted(group))
        if key not in self.cache:
            loc = {a: i for i, a in enumerate(key)}
            edges = [(u,v,t,d) for u,v,t,d in self.bonds if u in loc and v in loc]
            topology = tuple(sorted((min(loc[u],loc[v]), max(loc[u],loc[v]), t) for u,v,t,_ in edges))
            order = local_order(tuple(self.numbers[i] for i in key), topology)
            atoms = tuple(key[k] for k in order)
            pos = {a: k for k,a in enumerate(atoms)}
            bonds = sorted((pos[u],pos[v],t,d) if pos[u]<pos[v] else
                           (pos[v],pos[u],t,3-d if d else 0) for u,v,t,d in edges)
            base = (tuple(self.numbers[a] for a in atoms),tuple(x[:3] for x in bonds),
                    tuple(self.states[a] for a in atoms),tuple(x[3] for x in bonds))
            self.cache[key] = atoms, base
        return self.cache[key]

    def encode(self, groups, reverse=False, return_anchors=False, keep_input_order=False):
        blocks = [self.block(g) for g in groups]
        if not keep_input_order:
            blocks.sort(key=lambda x:min(x[0]))
        loc = {a:(i,k) for i,(atoms,_) in enumerate(blocks) for k,a in enumerate(atoms)}
        assert len(loc) == len(self.numbers) == sum(len(b[0]) for b in blocks)
        links = [[] for _ in blocks]
        for edge,(u,v,t,d) in enumerate(self.bonds):
            (i,k),(j,l) = loc[u],loc[v]
            if i!=j:
                links[i].append((k,j,l,edge,t,3-d if d else 0))
                links[j].append((l,i,k,edge,t,d))
        # At each step prefer an adjacent fragment leaving the fewest open bonds.
        degree = list(map(len,links))
        shared = [0]*len(blocks)
        todo = set() if keep_input_order else set(range(len(blocks)))
        order = list(range(len(blocks))) if keep_input_order else []
        while todo:
            i = min(todo,key=lambda j:(not shared[j],degree[j]-2*shared[j],j))
            order.append(i)
            todo.remove(i)
            for _,j,*_ in links[i]:
                shared[j] += 1
        if reverse:
            order.reverse()
        pos = {i:k for k,i in enumerate(order)}
        chi = [[0]*len(b[0]) for b in blocks]
        for a,tag,neighbors in self.chiral:
            i,k = loc[a]
            chi[i][k] = oriented(tag,[(pos[loc[n][0]],loc[n][1]) for n in neighbors])
        queue, words = [], []
        for i in order:
            events, external = [], []
            for k,j,l,e,t,d in sorted(links[i],key=lambda x:(pos[x[1]]>pos[i],x[0],pos[x[1]],x[2])):
                if pos[j]<pos[i]:
                    rank = queue.index(e)
                    queue.pop(rank)
                    if d:
                        external.append((len(events),d))
                    events.append((k,rank+1,t))
                else:
                    queue.append(e)
                    events.append((k,0,0))
            words.append((blocks[i][1],tuple(chi[i]),tuple(events),tuple(external)))
        assert not queue
        if return_anchors:
            return tuple(words), tuple(blocks[i][0][0] for i in order)
        return tuple(words)


def entry(word):
    (z,edges,states,dirs),chi,events,external = word
    return dict(z=z,edges=edges,states=states,dirs=dirs,chi=chi,events=events,external=external)


def bits(e):
    return pack(e,e["events"],[(2,i,d) for i,d in e["external"]])


def reconstruct(ids, book, payloads):
    return decode([(i,payloads[i]) for i in ids],book,allow_state=True)
