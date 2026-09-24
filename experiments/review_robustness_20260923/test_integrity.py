"""Independent integrity regressions; fixtures are not real encoder smoke evidence."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import encode
import evaluate
import provenance


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return provenance.digest(path)


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='ohnc_integrity_')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def patch(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value


class ModelIntegrityTests(TemporaryCase):
    def setUp(self):
        super().setUp()
        self.model = self.root / 'model'
        self.tree = self.root / 'tree.json'
        self.entries = []
        self.hashes = {}
        for name in provenance.MODEL_FILES:
            data = ('fixture for ' + name).encode()
            path = self.model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            sha256 = hashlib.sha256(data).hexdigest()
            blob = b'blob ' + str(len(data)).encode() + b'\0' + data
            entry = dict(path=name, size=len(data), oid=hashlib.sha1(blob).hexdigest())
            if name.endswith('.safetensors'):
                entry['lfs'] = dict(oid=sha256)
            self.entries.append(entry)
            self.hashes[name] = sha256
        # Replace only the fixture trust anchor; run the real verification logic.
        self.patch(provenance, 'TREE_SHA', write_json(self.tree, self.entries))

    def verify(self, revision=None):
        return provenance.verify_model(self.model, self.tree, revision or provenance.REVISION)

    def test_valid_git_blob_and_lfs_assets(self):
        self.assertEqual(self.verify(), self.hashes)

    def test_wrong_revision_rejected_before_model_load(self):
        with self.assertRaisesRegex(ValueError, 'unapproved model revision'):
            self.verify('main')

    def test_changed_lfs_weights_rejected_even_at_same_size(self):
        path = self.model / 'model.safetensors'
        path.write_bytes(b'X' * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'model asset identity mismatch'):
            self.verify()

    def test_changed_git_blob_rejected_even_at_same_size(self):
        path = self.model / '1_Pooling/config.json'
        path.write_bytes(b'X' * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'model asset identity mismatch'):
            self.verify()

    def test_missing_model_asset_rejected(self):
        (self.model / 'tokenizer.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.verify()

    def test_changed_official_tree_rejected(self):
        self.tree.write_bytes(self.tree.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'frozen manifest identity mismatch'):
            self.verify()

    def test_declared_asset_size_is_checked(self):
        self.entries[0]['size'] += 1
        with mock.patch.object(provenance, 'TREE_SHA', write_json(self.tree, self.entries)):
            with self.assertRaisesRegex(ValueError, 'model asset identity mismatch'):
                self.verify()

    def test_unverified_alternative_weights_or_loader_configuration_rejected(self):
        for name in ('pytorch_model.bin', 'adapter_config.json', 'custom_model.py'):
            with self.subTest(name=name):
                path = self.model / name
                path.write_bytes(b'unverified')
                try:
                    with self.assertRaisesRegex(ValueError, 'unapproved model files'):
                        self.verify()
                finally:
                    path.unlink()

    def test_encoder_rechecks_assets_before_resuming(self):
        texts = self.root / 'texts.json'
        text_hash = write_json(texts, [dict(row=1, text='product: fixture')])
        manifest_hash = write_json(self.root / 'texts_manifest.json', dict(texts_sha256=text_hash))
        args = SimpleNamespace(texts=texts, model_path=self.model, model_tree=self.tree,
                               revision=provenance.REVISION, resume=True)
        (self.model / 'model.safetensors').write_bytes(b'changed checkpoint model')
        with mock.patch.object(encode, 'TEXT_MANIFEST_SHA', manifest_hash):
            with self.assertRaisesRegex(ValueError, 'model asset identity mismatch'):
                encode.encode(args)


class EvaluationInputIntegrityTests(TemporaryCase):
    def setUp(self):
        super().setUp()
        self.bundle = self.root / 'prepared/september.npz'
        self.bundle.parent.mkdir()
        self.bundle.write_bytes(b'fixture bundle; np.load is isolated below')
        self.embeddings = self.root / 'encoder/embeddings.npy'
        self.embeddings.parent.mkdir()
        self.embeddings.write_bytes(b'fixture embeddings; np.load is isolated below')
        self.manifest_path = self.bundle.with_name('manifest.json')
        self.manifest = dict(bundle_sha256=provenance.digest(self.bundle),
                             embedding_sha256=provenance.digest(self.embeddings))
        manifest_hash = write_json(self.manifest_path, self.manifest)
        self.patch(evaluate, 'MANIFEST_SHA', manifest_hash)
        self.tm_path = self.bundle.with_name('texts_manifest.json')
        self.tm = dict(n=40860, texts_sha256='fixture-text-identity')
        tm_hash = write_json(self.tm_path, self.tm)
        self.patch(evaluate, 'TEXT_MANIFEST_SHA', tm_hash)
        self.receipt_path = self.embeddings.with_name('summary.json')
        self.receipt = dict(
            embeddings_sha256=provenance.digest(self.embeddings), encoded_items=self.tm['n'],
            encoded_rows=list(range(1, 40861)),
            contract=dict(model=provenance.MODEL, revision=provenance.REVISION,
                          texts_sha256=self.tm['texts_sha256'], max_items=None,
                          text_manifest_sha256=tm_hash,
                          code_sha256=provenance.digest(Path(encode.__file__)),
                          provenance_code_sha256=provenance.digest(Path(provenance.__file__))),
        )
        write_json(self.receipt_path, self.receipt)
        self.args = SimpleNamespace(bundle=self.bundle, embeddings=self.embeddings,
                                    out=self.root / 'out', arm='bge', max_users=1,
                                    resume=False, stop_after=None)

    def reject(self, message, exception=ValueError):
        with mock.patch.object(evaluate, 'compute') as compute:
            with self.assertRaisesRegex(exception, message):
                evaluate.evaluate(self.args)
            compute.assert_not_called()
        self.assertFalse((self.args.out / 'per_user.npz').exists())
        self.assertFalse((self.args.out / 'summary.json').exists())

    def test_changed_frozen_manifest_rejected(self):
        write_json(self.manifest_path, dict(self.manifest, n=1))
        self.reject('frozen manifest identity mismatch')

    def test_changed_bundle_rejected(self):
        self.bundle.write_bytes(b'wrong cohort, same command')
        self.reject('frozen bundle identity mismatch')

    def test_wrong_minilm_embeddings_rejected(self):
        self.args.arm = 'minilm'
        self.embeddings.write_bytes(b'wrong representation')
        self.reject('MiniLM embedding identity mismatch')

    def test_minilm_as_bge_without_encoder_receipt_rejected(self):
        self.receipt_path.unlink()
        self.reject('summary.json', FileNotFoundError)

    def test_minilm_as_bge_with_minilm_receipt_rejected(self):
        self.receipt['contract']['model'] = 'sentence-transformers/all-MiniLM-L6-v2'
        write_json(self.receipt_path, self.receipt)
        self.reject('BGE encoder provenance mismatch')

    def test_changed_text_manifest_rejected(self):
        write_json(self.tm_path, dict(self.tm, n=1))
        self.reject('frozen manifest identity mismatch')

    def test_wrong_bge_receipt_output_hash_or_item_count_rejected(self):
        for key, value in [('embeddings_sha256', 'wrong'), ('encoded_items', 8)]:
            with self.subTest(field=key):
                receipt = copy.deepcopy(self.receipt)
                receipt[key] = value
                write_json(self.receipt_path, receipt)
                self.reject('BGE encoder provenance mismatch')

    def test_wrong_bge_contract_fields_rejected(self):
        replacements = dict(revision='main', texts_sha256='wrong', max_items=8,
                            text_manifest_sha256='wrong', code_sha256='old-encoder',
                            provenance_code_sha256='old-provenance')
        for key, value in replacements.items():
            with self.subTest(field=key):
                receipt = copy.deepcopy(self.receipt)
                receipt['contract'][key] = value
                write_json(self.receipt_path, receipt)
                self.reject('BGE encoder provenance mismatch')

    def test_valid_input_contract_reaches_bundle_loading(self):
        class ReachedBundle(Exception):
            pass
        with mock.patch.object(evaluate.np, 'load', side_effect=ReachedBundle) as load:
            with self.assertRaises(ReachedBundle):
                evaluate.evaluate(self.args)
            load.assert_called_once_with(self.bundle, allow_pickle=False)

    def test_missing_duplicate_or_substituted_bge_rows_rejected(self):
        arrays = dict(user_ids=np.arange(19444), catalog_rows=np.arange(1, 40861),
                      history_rows=np.array([1]))

        class Bundle:
            files = list(arrays)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def __getitem__(self, key):
                return arrays[key]

        # A read-only broadcast is sufficient: rejection must precede normalization.
        embeddings = np.broadcast_to(np.zeros(384, np.float32), (91512, 384))
        expected = self.receipt['encoded_rows']
        for rows in (expected[:-1], expected[:-1] + [1], expected[:-1] + [90000]):
            with self.subTest(last_rows=rows[-2:]):
                receipt = copy.deepcopy(self.receipt)
                receipt['encoded_rows'] = rows
                write_json(self.receipt_path, receipt)
                with mock.patch.object(evaluate.np, 'load', side_effect=[Bundle(), embeddings]):
                    self.reject('BGE encoded row coverage mismatch')
                # Each invalid-input attempt must use its own output contract.
                self.args.out = self.root / ('out_' + str(len(rows)) + '_' + str(rows[-1]))


class CheckpointIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.n, self.ns, self.done = 3, 3, 2
        self.bundle = dict(target_indices=np.array([2, 5, 1]), catalog_rows=np.arange(12))
        self.state = dict(target_indices=self.bundle['target_indices'].copy(),
                          ranks=np.array([[1, 12], [10, 11], [-1, -1]], np.int32),
                          dominators=np.array([[0, 11, 2], [3, 4, 5], [-1, -1, -1]], np.int32),
                          target_coordinates=np.zeros((3, 3, 3), np.float32))

    def validate(self, state=None, done=None):
        evaluate.validate_state(self.state if state is None else state, self.bundle,
                                self.n, self.ns, self.done if done is None else done)

    def test_valid_completed_prefix_allows_uncomputed_suffix(self):
        self.validate()

    def test_uncomputed_suffix_cannot_be_published_as_complete(self):
        with self.assertRaisesRegex(ValueError, 'invalid completed checkpoint'):
            self.validate(done=self.n)

    def test_changed_target_rejected_including_future_targets(self):
        for index in (0, 2):
            with self.subTest(index=index):
                state = copy.deepcopy(self.state)
                state['target_indices'][index] += 1
                with self.assertRaisesRegex(ValueError, 'checkpoint target identity mismatch'):
                    self.validate(state)

    def test_sentinel_zero_or_out_of_catalog_rank_rejected(self):
        for value in (-1, 0, 13):
            with self.subTest(value=value):
                state = copy.deepcopy(self.state)
                state['ranks'][0, 0] = value
                with self.assertRaisesRegex(ValueError, 'invalid completed checkpoint ranks'):
                    self.validate(state)

    def test_negative_or_out_of_catalog_dominators_rejected(self):
        for value in (-1, 12):
            with self.subTest(value=value):
                state = copy.deepcopy(self.state)
                state['dominators'][0, 0] = value
                with self.assertRaisesRegex(ValueError, 'invalid completed checkpoint dominators'):
                    self.validate(state)

    def test_completed_integer_fields_reject_float_and_bool_arrays(self):
        for name in ('ranks', 'dominators'):
            for dtype in (np.float32, np.bool_):
                with self.subTest(name=name, dtype=dtype):
                    state = copy.deepcopy(self.state)
                    state[name] = state[name].astype(dtype)
                    with self.assertRaisesRegex(ValueError, 'invalid completed checkpoint'):
                        self.validate(state)

    def test_wrong_array_shapes_rejected(self):
        for name in ('ranks', 'dominators', 'target_coordinates'):
            with self.subTest(name=name):
                state = copy.deepcopy(self.state)
                state[name] = state[name][:-1]
                with self.assertRaises(ValueError):
                    self.validate(state)

    def test_nonfinite_completed_coordinates_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                state = copy.deepcopy(self.state)
                state['target_coordinates'][0, 0, 0] = value
                with self.assertRaisesRegex(ValueError, 'invalid checkpoint coordinates'):
                    self.validate(state)

    def test_metrics_refuses_sentinel_rank_or_dominator(self):
        for dom, ranks in [(np.array([0]), np.array([-1])),
                           (np.array([-1]), np.array([1])),
                           (np.array([0]), np.array([0]))]:
            with self.subTest(dom=dom.tolist(), ranks=ranks.tolist()):
                with self.assertRaisesRegex(ValueError, 'invalid completed metrics rows'):
                    evaluate.metrics(dom, ranks)


if __name__ == '__main__':
    unittest.main()
