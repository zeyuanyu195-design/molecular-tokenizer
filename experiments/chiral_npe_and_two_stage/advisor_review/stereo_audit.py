"""Audit the archived test split only. Run from D:/molecule or any working directory."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib, json, pickle, random, sys
from pathlib import Path
from rdkit import Chem, rdBase

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / "server_results/sc01_30740_step1_rebuild"
sys.path.insert(0, str(ROOT / "two_stage_safe_experiment"))
from codec_ported_safe import assemble_safe_plusplus
V = [x["template_smiles"] for x in json.loads((DATA/"vocab_3k.json").read_bytes())]
SEED = 20261212

class PlainOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Only data records accepted")

def iso(m):
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)

def has_ez(m):
    return any(b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ,
             Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS)
             for b in m.GetBonds() if b.GetBondType()==Chem.BondType.DOUBLE)

def without_bond_stereo(m):
    x=Chem.Mol(m)
    for b in x.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
        b.SetBondDir(Chem.BondDir.NONE)
    return iso(x)

def without_atom_stereo(m):
    x=Chem.Mol(m)
    for a in x.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return iso(x)

def block(item):
    start, rows=item
    c=Counter()
    for i,r in enumerate(rows,start):
        c['n']+=1
        x=Chem.MolFromSmiles(r['smiles_iso'])
        assert x is not None
        gt=iso(x)
        c['gt_recanonicalized']+=int(gt!=r['smiles_iso'])
        tetra=any(a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CCW,Chem.ChiralType.CHI_TETRAHEDRAL_CW) for a in x.GetAtoms())
        ez=has_ez(x)
        c['n_tetra']+=tetra
        c['n_ez']+=ez
        c['n_both']+=tetra and ez
        ids=r['tids']
        pairs=r['pairs']
        a=Chem.MolFromSmiles(assemble_safe_plusplus([V[j] for j in ids],pairs))
        rng=random.Random(SEED+i)
        perm=list(range(len(ids)))
        rng.shuffle(perm)
        inv={j:k for k,j in enumerate(perm)}
        sp=[((inv[j],u),(inv[k],v)) for (j,u),(k,v) in pairs]
        rng.shuffle(sp)
        b=Chem.MolFromSmiles(assemble_safe_plusplus([V[ids[j]] for j in perm],sp))
        orig=iso(a) if a is not None else None
        shuf=iso(b) if b is not None else None
        c['original_exact']+=orig==gt
        c['original_shuffled_agree']+=orig==shuf and orig is not None
        if b is None:
            c['invalid']+=1
            continue
        same=gt==shuf
        c['shuffled_exact']+=same
        c['shuffled_topology']+=same or Chem.MolToSmiles(x,isomericSmiles=False)==Chem.MolToSmiles(b,isomericSmiles=False)
        if tetra:
            c['tetra_exact_ignoring_bond_stereo']+=same or without_bond_stereo(x)==without_bond_stereo(b)
        if ez:
            c['ez_exact_ignoring_atom_stereo']+=same or without_atom_stereo(x)==without_atom_stereo(b)
            c['ez_full_exact']+=same
            c['ez_lost_all_annotations']+=not has_ez(b)
        if not same:
            c['mismatches_without_input_ez']+=not ez
            c['mismatches_resolved_by_removing_bond_stereo']+=without_bond_stereo(x)==without_bond_stereo(b)
    return c

if __name__=="__main__":
    with (DATA/"encoded_test.pkl").open("rb") as f:
        rows=PlainOnly(f).load()
    c=Counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(block,((i,rows[i:i+500]) for i in range(0,len(rows),500))):
            c.update(part)
    assert c["n"]==len(rows)
    data={"input":str(DATA.relative_to(ROOT)),"rdkit":rdBase.rdkitVersion,"seed_plus_index":SEED,
          "records":"All archived encoded test molecules with true links. One joint shuffle of motifs and edge order per molecule.",
          "comparison":"Molecule-level canonical SMILES. E/Z-only compares after clearing atom chirality. Tetrahedral-only compares after clearing bond stereo. Topology omits stereochemistry.",
          "sha256":{n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in ("encoded_test.pkl","vocab_3k.json")},
          "counts":dict(c)}
    (OUT/"stereo_audit.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    print(json.dumps(data,indent=2))
