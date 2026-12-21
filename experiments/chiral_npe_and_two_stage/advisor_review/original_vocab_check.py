"""Re-evaluate the original 3k vocabulary on held-out data. No weights or training."""
import stereo_audit as check
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib,json,zlib
import step1_prepare_data as prep
from rdkit import rdBase
data=check.ROOT/"server_results/run_full/vocab_3k.json"
vocab=json.loads(data.read_bytes())
check.V=[e['template_smiles'] for e in vocab]
cfg=check.ROOT/'two_stage_safe_experiment/config'
rings=(cfg/'trained-token.ring').read_text(encoding='utf8').splitlines()[:300]
rules=[json.loads(s) for s in (cfg/'merges.jsonl').read_text(encoding='utf8').splitlines()[:2663]]
prep._init_worker(rings,{r:int(f) for _,r,f,_ in rules},[(v,None,None) for v in check.V])
def run(arg):
    start, inp = arg
    encoded=prep._encode_worker(inp)
    rows=[dict(smiles_iso=s,tids=ids,pairs=p) for sp,ok,cid,s,_,ids,p,_ in encoded if ok]
    c=check.block((start,rows))
    c.update({'source_test':len(inp),'eligible':len(encoded)})
    return c
if __name__=='__main__':
    src=next((check.ROOT/'molecular-handoff-20261129').glob('**/boundary_exact_894326/sources.jsonl.gz'))
    test=[r for r in prep.stream_input_molecules(src,max_heavy_atoms=72) if zlib.crc32(r[0].encode())%10==9]
    print('held-out rows',len(test),flush=True)
    total=Counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,c in enumerate(pool.map(run,((i,test[i:i+250]) for i in range(0,len(test),250)))):
            total.update(c)
            if i%60==59:print('processed',total['source_test'],flush=True)
    report={'rdkit':rdBase.rdkitVersion,'vocab':str(data.relative_to(check.ROOT)),'source':str(src.relative_to(check.ROOT)),
        'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [data,src,cfg/'trained-token.ring',cfg/'merges.jsonl']},
        'counts':dict(total),'method':'Same molecule-level metrics as stereo_audit.py. Shuffle seeds 20261212 + block start + covered index in the block (size 250). Includes only encodable test-set molecules.'}
    (check.OUT/'original_vocab_check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
