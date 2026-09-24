"""Fixed-arm full-catalog sensitivity with resumable, source-bound outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp
from provenance import REVISION, MODEL, MANIFEST_SHA, TEXT_MANIFEST_SHA, frozen_json


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def atomic_npz(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **value)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def rank(score, target):
    key = np.rint(score * np.float32(1e6)).astype(np.int64)
    return 1 + np.count_nonzero(key > key[target]) + np.count_nonzero(
        (key == key[target]) & (np.arange(len(key)) < target))


def compute(history, catalog, counts, target, sigmas):
    centroid = history.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    c = np.clip(centroid @ catalog.T, -1, 1)
    anchors = np.clip(history @ catalog.T, -1, 1)
    p = (np.log1p(counts.astype(np.float64)) / np.log1p(counts.max())).astype(np.float32)
    popularity = (counts / counts.max()).astype(np.float32)
    topn = min(3, len(history))
    top3 = np.partition(anchors, len(history) - topn, axis=0)[-topn:].mean(axis=0)
    ranks = [rank(.5 * anchors.max(axis=0) + .5 * popularity, target),
             rank(.5 * top3 + .5 * popularity, target)]
    doms, coords = [], []
    for sigma in sigmas:
        votes = -((1 - anchors) ** 2) / (2 * sigma ** 2)
        log_density = logsumexp(votes, axis=0) - np.log(np.float32(len(history)))
        d = 1 - sigma * np.sqrt(np.maximum(-2 * log_density, 0))
        v = np.stack([c, d, p], axis=1)
        if not np.isfinite(v).all():
            raise ValueError('nonfinite coordinates')
        key = np.rint(v * np.float32(1e6)).astype(np.int64)
        doms.append(np.count_nonzero((key >= key[target]).all(axis=1) & (key > key[target]).any(axis=1)))
        coords.append(v[target])
    return np.asarray(doms), np.asarray(ranks), np.asarray(coords)


def metrics(dom, ranks):
    if (ranks < 1).any() or (dom < 0).any():
        raise ValueError('invalid completed metrics rows')
    reachable, hit = dom < 10, ranks <= 10
    return dict(n=len(dom), blocked=int((~reachable).sum()), blocked_share=float((~reachable).mean()),
                hit10=float(hit.mean()), ndcg10=float(np.where(hit, 1/np.log2(ranks+1), 0).mean()),
                hits=int(hit.sum()), blocked_hits=int((hit & ~reachable).sum()),
                hit_capture=float((hit & reachable).sum()/hit.sum()) if hit.any() else None,
                reachable_hit10=float(hit[reachable].mean()) if reachable.any() else None,
                blocked_hit10=float(hit[~reachable].mean()) if (~reachable).any() else None,
                reachable_miss=float((~hit[reachable]).mean()) if reachable.any() else None)


def evaluate(args):
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sigmas = [.125, .25, .5] if args.arm == 'minilm' else [.25]
    manifest = frozen_json(args.bundle.parent/'manifest.json', MANIFEST_SHA)
    if sha(args.bundle) != manifest['bundle_sha256']:
        raise ValueError('frozen bundle identity mismatch')
    embedding_hash = sha(args.embeddings)
    if args.arm == 'minilm':
        if embedding_hash != manifest['embedding_sha256']:
            raise ValueError('MiniLM embedding identity mismatch')
    else:
        tm = frozen_json(args.bundle.parent/'texts_manifest.json', TEXT_MANIFEST_SHA)
        receipt = json.loads(args.embeddings.with_name('summary.json').read_text())
        ec = receipt['contract']
        if (receipt['embeddings_sha256'] != embedding_hash or receipt['encoded_items'] != tm['n']
                or ec['model'] != MODEL or ec['revision'] != REVISION
                or ec['texts_sha256'] != tm['texts_sha256'] or ec['max_items'] is not None
                or ec['text_manifest_sha256'] != TEXT_MANIFEST_SHA
                or ec['code_sha256'] != sha(Path(__file__).with_name('encode.py'))
                or ec['provenance_code_sha256'] != sha(Path(__file__).with_name('provenance.py'))):
            raise ValueError('BGE encoder provenance mismatch')
    contract = dict(bundle_sha256=sha(args.bundle), embeddings_sha256=sha(args.embeddings),
                    provenance_code_sha256=sha(Path(__file__).with_name('provenance.py')),
                    code_sha256=sha(__file__), arm=args.arm, sigmas=sigmas, max_users=args.max_users,
                    scorers=['max_anchor_pop', 'top3_anchor_pop'], quantization=1e6,
                    tie_order='catalog index ascending')
    cp = out / 'contract.json'
    if cp.exists():
        if json.loads(cp.read_text()) != contract or not args.resume:
            raise ValueError('existing output: resume with identical contract required')
    else:
        atomic_json(cp, contract)
    with np.load(args.bundle, allow_pickle=False) as z:
        b = {k:z[k] for k in z.files}
    if len(b['user_ids']) != 19444 or len(b['catalog_rows']) != 40860:
        raise ValueError('OHNC_FIXED_SEPTEMBER cohort/catalog mismatch')
    n = min(len(b['user_ids']), args.max_users or len(b['user_ids']))
    emb = np.asarray(np.load(args.embeddings), dtype=np.float32)
    used = np.unique(np.r_[b['catalog_rows'], b['history_rows']])
    if emb.shape != (91512,384):
        raise ValueError('embedding shape mismatch')
    if args.arm == 'bge' and not np.array_equal(np.sort(receipt['encoded_rows']), used):
        raise ValueError('BGE encoded row coverage mismatch')
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if not np.isfinite(emb[used]).all() or np.any(norms[used] <= 1e-10):
        raise ValueError('invalid used embedding rows')
    emb /= np.where(norms > 1e-10, norms, 1)
    catalog = emb[b['catalog_rows']]
    checkpoint = out / 'checkpoint.npz'
    if args.resume and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as z:
            state = {k:z[k] for k in z.files}
        if str(state['contract_sha256'].item()) != sha(cp):
            raise ValueError('checkpoint contract mismatch')
    else:
        state = dict(user_ids=b['user_ids'][:n], target_indices=b['target_indices'][:n],
                     dominators=np.full((n,len(sigmas)), -1, np.int32),
                     ranks=np.full((n,2), -1, np.int32),
                     target_coordinates=np.zeros((n,len(sigmas),3), np.float32),
                     done=np.array(0), contract_sha256=np.array(sha(cp)))
    done = int(state['done'])
    if not 0 <= done <= n or not np.array_equal(state['user_ids'], b['user_ids'][:n]):
        raise ValueError('invalid resume identity/cursor')
    validate_state(state,b,n,len(sigmas),done)
    for i in range(done,n):
        h = emb[b['history_rows'][b['history_offsets'][i]:b['history_offsets'][i+1]]]
        state['dominators'][i], state['ranks'][i], state['target_coordinates'][i] = compute(
            h, catalog, b['counts'], int(b['target_indices'][i]), sigmas)
        if (i+1) % 128 == 0 or i+1 == n or args.stop_after == i+1:
            state['done'] = np.array(i+1)
            atomic_npz(checkpoint,state)
            progress = dict(done=i+1,n=n,elapsed_s=time.monotonic()-start,arm=args.arm)
            atomic_json(out/'progress.json',progress)
            print(json.dumps(progress),flush=True)
            if args.stop_after == i+1:
                return
    receipt = out/'per_user.npz'
    validate_state(state,b,n,len(sigmas),n)
    atomic_npz(receipt,{k:v for k,v in state.items() if k not in ('done','contract_sha256')})
    summary = dict(contract=contract, receipt_sha256=sha(receipt),elapsed_s=time.monotonic()-start, arms=[])
    for j,sigma in enumerate(sigmas):
        for s,scorer in enumerate(contract['scorers']):
            summary['arms'].append(dict(sigma=sigma,scorer=scorer,**metrics(state['dominators'][:,j],state['ranks'][:,s])))
    if args.arm == 'minilm':
        dom = state['dominators'][:,sigmas.index(.25)]
        summary['baseline_reconciliation'] = dict(blocked_label_mismatches=int(((dom>=10)!=(b['original_dominators'][:n]>=10)).sum()),
            hit_mismatches=int(((state['ranks'][:,0]<=10)!=(b['original_ranks'][:n]<=10)).sum()),
            rank_mismatches=int((state['ranks'][:,0]!=b['original_ranks'][:n]).sum()),
            dominator_count_mismatches=int((dom!=b['original_dominators'][:n]).sum()))
        if summary['baseline_reconciliation']['blocked_label_mismatches'] or summary['baseline_reconciliation']['hit_mismatches']:
            raise ValueError('baseline label/hit reconciliation failed')
    atomic_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


def validate_state(state,b,n,ns,done):
    if not np.array_equal(state['target_indices'],b['target_indices'][:n]):
        raise ValueError('checkpoint target identity mismatch')
    for name,shape,low,high in [('ranks',(n,2),1,len(b['catalog_rows'])),
                                ('dominators',(n,ns),0,len(b['catalog_rows'])-1)]:
        a=state[name]
        if a.shape!=shape or a.dtype.kind not in 'iu' or (a[:done]<low).any() or (a[:done]>high).any():
            raise ValueError('invalid completed checkpoint '+name)
    a=state['target_coordinates']
    if a.shape!=(n,ns,3) or not np.isfinite(a[:done]).all():
        raise ValueError('invalid checkpoint coordinates')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--embeddings',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=['minilm','bge'],required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--max-users',type=int)
    p.add_argument('--stop-after',type=int)
    evaluate(p.parse_args())
