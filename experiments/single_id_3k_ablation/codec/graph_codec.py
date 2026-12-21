"""Fixed local atom numbers; independent decoder from a graph book and ordered [a,b] pairs."""
from rdkit import Chem


def gamma(n):
    digits = format(n, 'b')
    return '0' * (len(digits)-1) + digits


def width(n):
    return (n-1).bit_length()


def fixed(i,n):
    assert 0 <= i < n
    return format(i, f'0{width(n)}b') if n>1 else ''


def pack(graph, events, updates):
    if not events and not updates:
        return 0
    n=len(graph['z'])
    fields=[gamma(len(events)+1)]
    for site,rank,bond in events:
        fields += [fixed(site,n), str(int(rank>0))]
        if rank:
            fields += [gamma(rank),gamma(bond)]
    for kind,i,value in updates:
        fields.append(format(kind,'02b'))
        if kind==0: fields += [fixed(i,n),format(value,'02b')]
        elif kind==1: fields += [fixed(i,len(graph['edges'])),format(value,'02b')]
        elif kind==2: fields += [fixed(i,len(events)),format(value,'02b')]
        else:  # Optional atom-state control, prohibited in the strict experiment.
            charge,iso,rad,h=value
            signed=2*abs(charge)-int(charge<0)
            fields += [fixed(i,n),gamma(1+signed),gamma(1+iso),gamma(1+rad),gamma(1+h)]
    return int('1'+''.join(fields),2)-1


def unpack(graph,b):
    if b==0: return [],[]
    bits=iter(format(b+1,'b')[1:])
    def take(n):
        return int(''.join(next(bits) for _ in range(n)) or '0',2)
    def positive():
        zeros=0
        while next(bits)=='0': zeros+=1
        return (1<<zeros)+take(zeros)
    n=len(graph['z'])
    events=[]
    for _ in range(positive()-1):
        site=take(width(n))
        if next(bits)=='1': events.append([site,positive(),positive()])
        else: events.append([site,0,0])
    updates=[]
    for high in bits:
        kind=2*int(high)+take(1)
        limit=len(graph['edges']) if kind==1 else len(events) if kind==2 else n
        i=take(width(limit))
        if kind==3:
            s=positive()-1
            val=[-(s//2+1) if s%2 else s//2,positive()-1,positive()-1,positive()-1]
        else: val=take(2)
        updates.append([kind,i,val])
    return events,updates


def odd_order(neighbors):
    return sum(u>v for j,u in enumerate(neighbors) for v in neighbors[j+1:])%2


def oriented(tag,neighbors):
    return 3-tag if tag and odd_order(neighbors) else tag


def decode(seq,book,allow_state=False,*,return_mol=False):
    rw=Chem.RWMol()
    pending=[]; tags=[]
    def add(u,v,t,d):
        rw.AddBond(u,v,Chem.BondType.values[t])
        if d: rw.GetBondBetweenAtoms(u,v).SetBondDir(Chem.BondDir.values[2+d])
    for a,b in seq:
        g=book[str(a)]
        events,updates=unpack(g,int(b))
        chi=list(g['chi']); dirs=list(g['dirs']); states=list(g['states']); external={}
        for kind,i,value in updates:
            if kind==0: chi[i]=value
            elif kind==1: dirs[i]=value
            elif kind==2: external[i]=value
            elif allow_state: states[i]=value
            else: raise ValueError('atom-state field in strict codec')
        off=rw.GetNumAtoms()
        for z,(chg,iso,rad,h) in zip(g['z'],states,strict=True):
            atom=Chem.Atom(z);atom.SetFormalCharge(chg);atom.SetIsotope(iso)
            if rad: atom.SetNumRadicalElectrons(rad);atom.SetNoImplicit(True)
            if h: atom.SetNumExplicitHs(h-1);atom.SetNoImplicit(True)
            rw.AddAtom(atom)
        tags.extend(chi)
        for (u,v,t),d in zip(g['edges'],dirs,strict=True): add(off+u,off+v,t,d)
        for i,(site,rank,t) in enumerate(events):
            if rank: add(pending.pop(rank-1),off+site,t,external.get(i,0))
            else: pending.append(off+site)
    if pending: raise ValueError('unpaired sites')
    mol=rw.GetMol()
    for i,tag in enumerate(tags):
        if tag:
            atom=mol.GetAtomWithIdx(i)
            atom.SetChiralTag(Chem.ChiralType.values[oriented(tag,[v.GetIdx() for v in atom.GetNeighbors()])])
    Chem.SanitizeMol(mol)
    Chem.SetBondStereoFromDirections(mol)
    Chem.AssignStereochemistry(mol,cleanIt=True,force=True)
    # Compare with the source RDKit convention for removable explicit hydrogen atoms.
    recovered=Chem.RemoveHs(mol)
    return recovered if return_mol else Chem.MolToSmiles(recovered,isomericSmiles=True)


if __name__=='__main__':
    import argparse,gzip,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description='Decode one molecule using only the graph dictionary and its token sequence.')
    parser.add_argument('mode',choices=['strict','state_control'])
    parser.add_argument('chembl_id')
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    book=json.loads((folder/'dictionary.json').read_bytes())
    with gzip.open(folder/(args.mode+'_pairs.jsonl.gz'),'rt') as records:
        for cid,seq in map(json.loads,records):
            if cid==args.chembl_id:
                print(decode(seq,book,allow_state=args.mode=='state_control'));break
        else:
            raise SystemExit('Molecule not found')
