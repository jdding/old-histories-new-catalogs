"""Encode the fixed product texts with a pinned BGE model, with chunk resume."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from evaluate import sha, atomic_json, atomic_npz
from provenance import REVISION, MODEL, TEXT_MANIFEST_SHA, frozen_json, verify_model


def encode(args):
    manifest=frozen_json(args.texts.parent/'texts_manifest.json', TEXT_MANIFEST_SHA)
    if sha(args.texts)!=manifest['texts_sha256']:
        raise ValueError('text identity mismatch')
    model_hashes=verify_model(args.model_path,args.model_tree,args.revision)
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(20260923)
    texts=json.loads(args.texts.read_text())
    if args.max_items:
        texts=texts[:args.max_items]
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    contract=dict(texts_sha256=sha(args.texts),model=MODEL,revision=args.revision,
                  model_hashes=model_hashes,text_manifest_sha256=TEXT_MANIFEST_SHA,
                  provenance_code_sha256=sha(Path(__file__).with_name('provenance.py')),
                  code_sha256=sha(__file__),max_items=args.max_items,batch_size=args.batch_size,
                  device=args.device,max_length=512,prefix='',dtype='float32',chunk_size=args.chunk_size)
    cp=out/'contract.json'
    if cp.exists():
        if not args.resume or json.loads(cp.read_text())!=contract:
            raise ValueError('encoder resume contract mismatch')
    else:
        atomic_json(cp,contract)
    marker=out/'checkpoint.json'
    checkpoint=json.loads(marker.read_text()) if marker.exists() else dict(done=0,chunks={})
    if marker.exists() and checkpoint['contract_sha256']!=sha(cp):
        raise ValueError('encoder checkpoint contract mismatch')
    for name,expected in checkpoint['chunks'].items():
        if sha(out/name)!=expected:
            raise ValueError('encoder checkpoint chunk hash mismatch')
    done=checkpoint['done']
    if not 0 <= done <= len(texts):
        raise ValueError('invalid encoder cursor')
    start=time.monotonic()
    model=SentenceTransformer(str(args.model_path),device=args.device,local_files_only=True)
    model.eval()
    model.max_seq_length=512
    if done != len(texts) and done % args.chunk_size:
        raise ValueError('invalid encoder chunk cursor')
    for offset in range(done,len(texts),args.chunk_size):
        part=texts[offset:offset+args.chunk_size]
        vectors=model.encode([x['text'] for x in part],batch_size=args.batch_size,convert_to_numpy=True,
                             normalize_embeddings=True,show_progress_bar=False).astype(np.float32)
        if vectors.shape!=(len(part),384) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=2e-5):
            raise ValueError('invalid encoder output')
        chunk=out/f'chunk_{offset:06d}.npz'
        atomic_npz(chunk,dict(rows=np.asarray([x['row'] for x in part]),vectors=vectors))
        done=offset+len(part)
        checkpoint['chunks'][chunk.name]=sha(chunk)
        checkpoint.update(done=done,contract_sha256=sha(cp))
        atomic_json(marker,checkpoint)
        print(json.dumps(dict(done=done,total=len(texts),elapsed_s=time.monotonic()-start)),flush=True)
        if args.stop_after and done>=args.stop_after:
            return
    matrix=np.zeros((91512,384),np.float32)
    seen=[]
    for offset in range(0,len(texts),args.chunk_size):
        with np.load(out/f'chunk_{offset:06d}.npz',allow_pickle=False) as z:
            expected=np.asarray([x['row'] for x in texts[offset:offset+args.chunk_size]])
            if not np.array_equal(expected,z['rows']):
                raise ValueError('encoder chunk identity mismatch')
            matrix[z['rows']]=z['vectors'];seen.extend(z['rows'].tolist())
    assert len(seen)==len(set(seen))==len(texts)
    temp=out/'embeddings.tmp'
    with temp.open('wb') as f:
        np.save(f,matrix)
    os.replace(temp,out/'embeddings.npy')
    atomic_json(out/'summary.json',dict(contract=contract,encoded_items=len(texts),elapsed_s=time.monotonic()-start,
        encoded_rows=seen,
        embeddings_sha256=sha(out/'embeddings.npy'),torch_version=torch.__version__,device=args.device))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--texts',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--revision',required=True);p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--resume',action='store_true');p.add_argument('--max-items',type=int);p.add_argument('--stop-after',type=int)
    p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--model-tree',type=Path,default=Path(__file__).with_name('model_tree.json'))
    p.add_argument('--chunk-size',type=int,default=1024)
    encode(p.parse_args())
