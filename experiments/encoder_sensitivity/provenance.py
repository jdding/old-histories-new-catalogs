"""Frozen identities for the prespecified September representation comparison."""
import hashlib
import json
from pathlib import Path

REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
MODEL = 'BAAI/bge-small-en-v1.5'
MANIFEST_SHA = 'eec194991ca560249f98c8d1a383e96448414068e2eb2caa739b8e6db1a497ff'
TEXT_MANIFEST_SHA = '675c29a247784f51c5a8e5efebc61004816a5d083ef0a3cae470aa36a7fcc465'
TREE_SHA = '290381ee5fb86f400244f7bff1f50378c6eb2e79e90e5ad89c0c65853727ef62'
MODEL_FILES = ['model.safetensors', 'config.json', 'modules.json',
               '1_Pooling/config.json', 'config_sentence_transformers.json',
               'sentence_bert_config.json', 'special_tokens_map.json',
               'tokenizer.json', 'tokenizer_config.json', 'vocab.txt']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def frozen_json(path, expected):
    if digest(path) != expected:
        raise ValueError('frozen manifest identity mismatch')
    return json.loads(Path(path).read_text())


def verify_model(path, tree, revision):
    if revision != REVISION:
        raise ValueError('unapproved model revision')
    entries = {x['path']: x for x in frozen_json(tree, TREE_SHA)}
    hashes = {}
    for name in MODEL_FILES:
        data = (Path(path) / name).read_bytes()
        entry = entries[name]
        actual = hashlib.sha256(data).hexdigest()
        if 'lfs' in entry:
            valid = actual == entry['lfs']['oid']
        else:
            blob = b'blob ' + str(len(data)).encode() + b'\0' + data
            valid = hashlib.sha1(blob).hexdigest() == entry['oid']
        if not valid or len(data) != entry['size']:
            raise ValueError('model asset identity mismatch: ' + name)
        hashes[name] = actual
    # No unverified loader configuration or alternative weights may intervene.
    extras = [p.relative_to(path).as_posix() for p in Path(path).rglob('*')
              if p.is_file() and '.cache' not in p.parts
              and p.suffix in ('.json', '.bin', '.safetensors', '.py', '.txt')
              and p.relative_to(path).as_posix() not in MODEL_FILES]
    if extras:
        raise ValueError('unapproved model files: ' + str(extras))
    return hashes
