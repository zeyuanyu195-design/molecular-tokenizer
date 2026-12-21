"""Count exact and non-stereochemical overlap in rebuilt archive. No raw structures exported."""
from stereo_audit import DATA, OUT, PlainOnly, ROOT
import json
def read(split):
    with (DATA/f'encoded_{split}.pkl').open('rb') as f:
        return PlainOnly(f).load()
if __name__=='__main__':
    test=read('test')
    train=read('train')
    results={'n_test':len(test),'n_train':len(train)}
    for k in ['cid','smiles_iso','smiles_2d']:
        lookup={r[k] for r in train}
        hits=[t for t in test if t[k] in lookup]
        results[k]={'overlap_unique':len({t[k] for t in hits}), 'overlap_rows':len(hits), 'overlap_rows_with_at':sum('@' in t['smiles_iso'] for t in hits)}
    results['n_test_with_at']=sum('@' in t['smiles_iso'] for t in test)
    a,b=[json.loads((folder/'vocab_3k.json').read_bytes()) for folder in [ROOT/'server_results/run_full',DATA]]
    results['vocabulary']={'same_id_and_entry':sum(x==y for x,y in zip(a,b)),'unique_templates':[len(set(x['template_smiles'] for x in data)) for data in (a,b)],'equal_sorted_templates':sorted(x['template_smiles'] for x in a)==sorted(x['template_smiles'] for x in b)}
    print(results)
    (OUT/'split_check.json').write_text(json.dumps(results,indent=2),encoding='utf8')
