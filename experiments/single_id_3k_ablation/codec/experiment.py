"""Build a graph book on the exact cohort, then audit two separately saved streams."""
import csv
import gzip
import json
import math
import sys
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from rdkit import Chem,RDLogger
from graph_codec import decode,oriented,pack

OUT=Path(__file__).resolve().parent
PAIR=OUT.parent/'chembl35_50k_under100_smiles_items/whole_motif_pairing'
NODE=PAIR/'exact45402/node_variant'
PARAMS=Chem.SmilesParserParams()
PARAMS.removeHs=False
RDLogger.DisableLog('rdApp.*')


def compressed(path):
    with gzip.open(path,'rt') as stream:
        yield from map(json.loads,stream)


def dump(row):
    return json.dumps(row,separators=(',',':'))


def atoms_state(mol):
    # Infer ordinary implicit hydrogen count from the fully connected graph.
    auto=Chem.Mol(mol)
    for atom in auto.GetAtoms():
        atom.SetNumExplicitHs(0);atom.SetNoImplicit(bool(atom.GetNumRadicalElectrons()))
    auto.UpdatePropertyCache(strict=False)
    states=[]
    for atom,other in zip(mol.GetAtoms(),auto.GetAtoms(),strict=True):
        h=atom.GetTotalNumHs()
        states.append((atom.GetFormalCharge(),atom.GetIsotope(),atom.GetNumRadicalElectrons(),
                       0 if h==other.GetTotalNumHs() else 1+h))
    return states


def local_graph(z,edges):
    mol=Chem.RWMol()
    for number in z:
        atom=Chem.Atom(number);atom.SetNoImplicit(True);mol.AddAtom(atom)
    for i,j,t in edges: mol.AddBond(i,j,Chem.BondType.values[t])
    return mol.GetMol()


class Graphs:
    def __init__(self):
        self.book={};self.query={};self.cache={}

    def align(self,a,z,edges,states):
        key=(a,z,edges,states)
        if key in self.cache: return self.cache[key]
        mol=local_graph(z,edges)
        if a not in self.book:
            self.book[a]=dict(z=z,edges=edges)
            self.query[a]=mol
        base=self.book[a]
        assert len(z)==len(base['z']) and len(edges)==len(base['edges']),('topology size',a)
        # Same elements and internal bond types; break symmetry by stable atom state,
        # then source order. No source indices are written into the pair stream.
        if len(z)==1:
            assert z==base['z']
            mapping=(0,)
        else:
            matches=mol.GetSubstructMatches(self.query[a],uniquify=False,maxMatches=512)
            if not matches: raise ValueError(('no graph alignment',a,z,edges))
            mapping=min(matches,key=lambda ix:(tuple(states[k] for k in ix),ix))
        self.cache[key]=mapping
        return mapping


def measure(record, trace, seq, graph):
    cid=record['chembl_id']
    assert cid==trace[0]==seq['chembl_id']
    mol=Chem.MolFromSmiles(record['indexed_source_smiles'],PARAMS)
    src={}
    for atom in mol.GetAtoms():
        src[atom.GetAtomMapNum()-1]=atom.GetIdx()
        atom.SetAtomMapNum(0)
    Chem.Kekulize(mol,clearAromaticFlags=True)
    states=atoms_state(mol)
    groups=record['safe_groups']
    owner={j:i for i,g in enumerate(groups) for j in g}
    sizes=list(map(len,groups))
    for u,v in record['used_cuts']: sizes[owner[u]]+=1;sizes[owner[v]]+=1
    original=sorted(range(len(groups)),key=sizes.__getitem__,reverse=True)
    groups=[[src[j] for j in sorted(groups[original[i]])] for i in trace[1]]
    ids=[a for a,_ in seq['pairs']]
    bygroup={tuple(sorted(src[j] for j in g)):a for g,a in zip(record['bpe_groups'],record['bpe_node_ids'],strict=True)}
    assert [bygroup[tuple(sorted(g))] for g in groups]==ids
    indices={j:(i,k) for i,g in enumerate(groups) for k,j in enumerate(g)}
    bonds=[];internal=[[] for _ in ids]
    for bond in mol.GetBonds():
        u,v=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        t=int(bond.GetBondType());d=int(bond.GetBondDir())
        assert t in (1,2,3,12) and d in (0,3,4),(cid,t,d)
        bonds.append((u,v,t,d-2 if d else 0))
        (i,k),(j,l)=indices[u],indices[v]
        if i==j: internal[i].append((min(k,l),max(k,l),t))
    loc={}; offset={}; flat=0
    for i,(a,g,edges) in enumerate(zip(ids,groups,internal,strict=True)):
        mapping=graph.align(a,tuple(mol.GetAtomWithIdx(k).GetAtomicNum() for k in g),
                            tuple(sorted(edges)),tuple(states[k] for k in g))
        groups[i]=[g[j] for j in mapping]
        for k,j in enumerate(groups[i]):loc[j]=(i,k);offset[j]=flat+k
        flat+=len(g)
    directions={}; cross=[[] for _ in ids]
    for u,v,t,d in bonds:
        (i,k),(j,l)=loc[u],loc[v]
        if offset[u]>offset[v]:
            i,j,k,l=j,i,l,k
            if d:d=3-d
        if i==j: directions[i,k,l]=d
        else:
            cross[i].append((k,j,l,t,d))
            cross[j].append((l,i,k,t,d))
    pending=[]; records=[];stats=[]
    for i,(a,g,links) in enumerate(zip(ids,groups,cross,strict=True)):
        events=[];crossdirs=[]
        for k,j,l,t,d in sorted(links,key=lambda e:(e[1]>i,e[0],e[1],e[2])):
            if j<i:
                rank=pending.index((j,l,i,k))+1;pending.pop(rank-1)
                if d: crossdirs.append((len(events),d))
                events.append((k,rank,t))
            else:
                pending.append((i,k,j,l));events.append((k,0,0))
        chi=[]
        for j in g:
            atom=mol.GetAtomWithIdx(j);tag=int(atom.GetChiralTag())
            assert tag in (0,1,2)
            chi.append(oriented(tag,[offset[v.GetIdx()] for v in atom.GetNeighbors()]))
        ds=tuple(directions[i,k,l] for k,l,t in graph.book[a]['edges'])
        st=tuple(states[j] for j in g)
        pattern=(st,tuple(chi),ds)
        stats.append((a,pattern))
        records.append((a,events,crossdirs,pattern))
    assert not pending
    return records,stats


def build():
    graph=Graphs();counts=defaultdict(Counter);targets={}
    trace=compressed(PAIR/'reordered/trace.jsonl.gz');seq=compressed(NODE/'sequences.jsonl.gz')
    with (PAIR/'pipeline/records.jsonl').open() as stream,gzip.open(OUT/'stage.jsonl.gz','wt',compresslevel=1) as spool:
        for r,t in zip(map(json.loads,stream),trace,strict=True):
            if r['status']!='ok' or not r['bpe_boundary_exact']:continue
            cid=r['chembl_id']
            row,stats=measure(r,t,next(seq),graph)
            for a,pattern in stats:counts[a][pattern]+=1
            targets[cid]=r['canonical_smiles']
            spool.write(dump([cid,row])+'\n')
            if len(targets)%10000==0: print('aligned',len(targets),flush=True)
    assert next(seq,None) is None and len(targets)==45402 and len(graph.book)==2666
    for a,g in graph.book.items():
        states,chi,dirs=min(counts[a],key=lambda k:(-counts[a][k],k))
        g.update(states=states,chi=chi,dirs=dirs)
    (OUT/'dictionary.json').write_text(dump(graph.book))
    (OUT/'reference_targets.json').write_text(dump(targets))


def encode():
    book=json.loads((OUT/'dictionary.json').read_bytes())
    kinds=Counter();example={};changes=Counter()
    with gzip.open(OUT/'strict_pairs.jsonl.gz','wt') as strict,gzip.open(OUT/'state_control_pairs.jsonl.gz','wt') as control:
        for cid,row in compressed(OUT/'stage.jsonl.gz'):
            seq=[];opt=[]
            for a,events,crossdirs,(states,chi,dirs) in row:
                graph=book[str(a)]
                delta=[[0,i,v] for i,v in enumerate(chi) if v!=graph['chi'][i]]
                delta.extend([1,i,v] for i,v in enumerate(dirs) if v!=graph['dirs'][i])
                delta.extend([2,i,v] for i,v in crossdirs)
                state=[[3,i,v] for i,v in enumerate(states) if v!=graph['states'][i]]
                for _,i,v in state:
                    for j,label in enumerate(['charge','isotope','radical','H']):
                        if v[j]!=graph['states'][i][j]: kinds[label]+=1
                    changes[a]+=1
                b=pack(graph,events,delta)
                seq.append([a,str(b)]);opt.append([a,str(pack(graph,events,delta+state))])
                if cid=='CHEMBL43382' and a==0:
                    example=dict(chembl_id=cid,a=a,position=len(seq),atoms=len(graph['z']),events=events,
                                 stereo=delta,state=state,b=str(b),binary=format(b,'b'),bits=max(1,b.bit_length()))
            strict.write(dump([cid,seq])+'\n');control.write(dump([cid,opt])+'\n')
    (OUT/'encoding_summary.json').write_text(dump(dict(changed_fields=kinds,affected_ids=changes,example=example)))


def verify():
    book=json.loads((OUT/'dictionary.json').read_bytes()); targets=json.loads((OUT/'reference_targets.json').read_bytes())
    report={}
    for mode in ['strict','state_control']:
        lens=[];counts=Counter(); failures=[];seen=set();cache=set();correct_bits=[]
        with (OUT/(mode+'_failures.csv')).open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream);writer.writerow(['chembl_id','reason','source','decoded'])
            for cid,seq in compressed(OUT/(mode+'_pairs.jsonl.gz')):
                assert cid not in seen;seen.add(cid)
                lengths=[max(1,int(b).bit_length()) for a,b in seq];lens.extend(lengths)
                cache.update((a,int(b)) for a,b in seq)
                try:
                    sm=decode(seq,book,allow_state=mode=='state_control')
                    reason='ok' if sm==targets[cid] else 'structure mismatch'
                except (ValueError,RuntimeError) as exc:
                    reason=type(exc).__name__;sm=str(exc)
                counts[reason]+=1
                if reason=='ok':correct_bits.extend(lengths)
                else:
                    writer.writerow([cid,reason,targets[cid],sm])
                    if len(failures)<5: failures.append([cid,targets[cid],sm])
        assert seen==targets.keys() and len(lens)==291852
        arr=sorted(lens)
        report[mode]=dict(counts=counts,positions=len(lens),pairs=len(cache),bits_mean=sum(lens)/len(lens),
                          median=median(lens),p95=arr[math.ceil(.95*len(arr))-1],p99=arr[math.ceil(.99*len(arr))-1],
                          maximum=arr[-1],bits_valid_mean=sum(correct_bits)/len(correct_bits),examples=failures)
        with (OUT/(mode+'_bits.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['bits','positions']);w.writerows(sorted(Counter(lens).items()))
        print(mode,report[mode],flush=True)
    (OUT/'verification.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    for stage in sys.argv[1:] or ['build','encode','verify']:
        {'build':build,'encode':encode,'verify':verify}[stage]()
