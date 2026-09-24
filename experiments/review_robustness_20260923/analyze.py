"""Reconstruct descriptive paired sensitivity results from saved user arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluate import sha, atomic_json, metrics


def load(path):
    summary=json.loads((path/'summary.json').read_text())
    if sha(path/'per_user.npz')!=summary['receipt_sha256']:
        raise ValueError('result hash mismatch')
    with np.load(path/'per_user.npz',allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    for row in summary['arms']:
        j=summary['contract']['sigmas'].index(row['sigma'])
        s=summary['contract']['scorers'].index(row['scorer'])
        actual=metrics(arrays['dominators'][:,j],arrays['ranks'][:,s])
        for key,value in actual.items():
            if value is None:
                assert row[key] is None
            elif not np.isclose(value,row[key],rtol=0,atol=1e-14):
                raise ValueError('summary reconstruction failed: '+key)
    return summary,arrays


def paired(a,b):
    n=len(a)
    return dict(n=n,label_agreement=float((a==b).mean()),
                reachable_jaccard=float((a&b).sum()/(a|b).sum()),
                B_to_B=int((~a&~b).sum()),B_to_R=int((~a&b).sum()),
                R_to_B=int((a&~b).sum()),R_to_R=int((a&b).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--minilm',type=Path,required=True)
    p.add_argument('--bge',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();s,a=load(args.minilm)
    base=a['dominators'][:,1]<10
    result=dict(minilm_summary_sha256=sha(args.minilm/'summary.json'),arms=s['arms'],
                paired={str(sig):paired(base,a['dominators'][:,j]<10) for j,sig in enumerate(s['contract']['sigmas'])})
    if args.bge:
        t,b=load(args.bge)
        for key in ('user_ids','target_indices'):
            assert np.array_equal(a[key],b[key]),key
        result['bge_summary_sha256']=sha(args.bge/'summary.json')
        result['bge_arms']=t['arms'];result['paired']['bge']=paired(base,b['dominators'][:,0]<10)
    atomic_json(args.out,result)
    print(json.dumps(result,indent=2))
