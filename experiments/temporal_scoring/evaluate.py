"""Compare kNN and equal fusion under three popularity and catalog protocols."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.anchor_inclusive_rebuild.run_frozen_rebuild import (
    atomic_json, atomic_npz, padded_history as frozen_history, semantic_scores, sha256_file,
)
from experiments.anchor_inclusive_neural_retrain_20260912.evaluate import (
    load_model_module, padded_history as learned_history, resolve_checkpoint, validate_training_lineage,
)

ARMS = ("window", "prior_pop", "prior_seen")
SCORERS = ("knn", "cdp")
WINDOWS = ("2020-05", "2020-07", "2020-09")
SEEDS = (42, 43, 44)
Q = 1_000_000.0


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def popularity(counts):
    if counts.ndim != 2 or np.any(counts < 0):
        raise ValueError("counts must be a nonnegative batch-by-catalog matrix")
    maximum = counts.max(axis=1, keepdims=True)
    linear = counts.astype(np.float32) / np.maximum(maximum, 1).astype(np.float32)
    logarithmic = np.log1p(counts.astype(np.float64)) / np.log1p(np.maximum(maximum, 1))
    return linear.astype(np.float32), logarithmic.astype(np.float32)


def outranking(keys, target_keys, candidate_ids, target_ids, eligible):
    return (eligible & ((keys > target_keys[:, None]) |
            ((keys == target_keys[:, None]) & (candidate_ids[None] < target_ids[:, None])))).sum(1)


def evaluate_batch(history, valid, catalog, targets, count_arms, eligibility, chunk_size, baseline_pop=None):
    device, n = history.device, len(targets)
    n_catalog = len(catalog)
    pop_arms = {}
    for arm, counts in count_arms.items():
        linear, logarithmic = popularity(counts)
        if arm == "window" and baseline_pop is not None:
            linear[:] = baseline_pop[None]
        pop_arms[arm] = (torch.as_tensor(linear, device=device),
                         torch.as_tensor(logarithmic, device=device))
    target_semantic = torch.empty((n, 3), dtype=torch.float32, device=device)
    seen = torch.zeros(n, dtype=torch.bool, device=device)
    for start in range(0, n_catalog, chunk_size):
        stop = min(start + chunk_size, n_catalog)
        inside = (targets >= start) & (targets < stop)
        if inside.any():
            scores, c, d = semantic_scores(history, valid, catalog[start:stop])
            row = torch.nonzero(inside, as_tuple=False).squeeze(1)
            column = targets[row] - start
            target_semantic[row] = torch.stack((c[row, column], d[row, column], scores["knn"][row, column]), 1)
            seen[row] = True
    if not seen.all() or not torch.isfinite(target_semantic).all():
        raise ValueError("target missing from fixed source catalog or nonfinite")
    target_cd = torch.round(target_semantic[:, :2] * Q).to(torch.int64)
    accum = {arm: {"dom": torch.zeros(n, dtype=torch.int64, device=device),
                   "knn": torch.zeros(n, dtype=torch.int64, device=device),
                   "cdp": torch.zeros(n, dtype=torch.int64, device=device)} for arm in count_arms}
    for start in range(0, n_catalog, chunk_size):
        stop = min(start + chunk_size, n_catalog)
        scores, c, d = semantic_scores(history, valid, catalog[start:stop])
        if not torch.isfinite(c).all() or not torch.isfinite(d).all() or not torch.isfinite(scores["knn"]).all():
            raise ValueError("nonfinite similarity")
        c_key, d_key = (torch.round(v * Q).to(torch.int64) for v in (c, d))
        cd_weak = (c_key >= target_cd[:, 0, None]) & (d_key >= target_cd[:, 1, None])
        cd_strict = (c_key > target_cd[:, 0, None]) | (d_key > target_cd[:, 1, None])
        ids = torch.arange(start, stop, device=device)
        row = torch.arange(n, device=device)
        for arm, (linear, logarithmic) in pop_arms.items():
            p = torch.round(logarithmic[:, start:stop] * Q).to(torch.int64)
            target_p = torch.round(logarithmic[row, targets] * Q).to(torch.int64)
            eligible = torch.as_tensor(eligibility[arm][:, start:stop], device=device)
            dominance = eligible & cd_weak & (p >= target_p[:, None]) & (cd_strict | (p > target_p[:, None]))
            accum[arm]["dom"] += dominance.sum(1)
            knn = torch.round((.5 * scores["knn"] + .5 * linear[:, start:stop]) * Q).to(torch.int64)
            target_knn = torch.round((.5 * target_semantic[:, 2] + .5 * linear[row, targets]) * Q).to(torch.int64)
            accum[arm]["knn"] += outranking(knn, target_knn, ids, targets, eligible)
            cdp = c_key + d_key + p
            target_cdp = target_cd.sum(1) + target_p
            accum[arm]["cdp"] += outranking(cdp, target_cdp, ids, targets, eligible)
    result = {}
    target_np = targets.cpu().numpy()
    for arm, counts in count_arms.items():
        target_present = eligibility[arm][np.arange(n), target_np]
        dom = accum[arm]["dom"].cpu().numpy().astype(np.int32)
        ranks = np.stack([accum[arm][s].cpu().numpy() + 1 for s in SCORERS], axis=1).astype(np.int32)
        if np.any(ranks[target_present, 1] <= dom[target_present]):
            raise AssertionError("equal positive fusion violates dominance order")
        ranks[~target_present] = n_catalog + 1
        dom[~target_present] = -1
        result[arm] = {"ranks": ranks, "dominators": dom, "target_present": target_present,
                       "candidate_n": eligibility[arm].sum(1).astype(np.int32),
                       "zero_count": (counts.max(1) == 0)}
    return result


def score_window(bundle, embeddings, model, prefixes, canary=False, batch_size=16, chunk_size=4096):
    n, m = len(bundle["user_ids"]), len(bundle["catalog_rows"])
    arms = ("window",) if canary else ARMS
    catalog_np = np.asarray(embeddings[bundle["catalog_rows"]], np.float32)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if not np.isfinite(catalog_np).all() or np.any(np.linalg.norm(catalog_np, axis=1) <= 1e-10):
        raise ValueError("invalid catalog embeddings")
    catalog = torch.as_tensor(catalog_np, device=device)
    if model is None:
        catalog = torch.as_tensor(catalog_np / np.linalg.norm(catalog_np, axis=1, keepdims=True), device=device)
    else:
        catalog = model.project_items(catalog)
    indices = list(range(min(n, 8))) if canary else list(range(n))
    order_prefix = "full_history" if model is None else "last50_history"
    indices.sort(key=lambda i: int(bundle[f"{order_prefix}_offsets"][i + 1] - bundle[f"{order_prefix}_offsets"][i]))
    output = {arm: {"ranks": np.full((n, 2), -1, np.int32), "dominators": np.full(n, -2, np.int32),
                    "target_present": np.zeros(n, bool), "candidate_n": np.zeros(n, np.int32),
                    "zero_count": np.zeros(n, bool)} for arm in arms}
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        history_fn = frozen_history if model is None else learned_history
        history, valid = history_fn(bundle["last50_history_rows"], bundle["last50_history_offsets"], embeddings, idx, device)
        if model is not None:
            history = model.project_items(history).masked_fill(~valid[:, :, None], 0.)
        counts = {"window": np.broadcast_to(bundle["counts"], (len(idx), m))}
        if not canary:
            offset = bundle["return_days"][idx].astype(int) - int(prefixes["start_day"])
            if np.any(offset < 0) or np.any(offset >= len(prefixes["prefix"])):
                raise ValueError("return-day prefix index out of range")
            prior = prefixes["prefix"][offset]
            counts.update(prior_pop=prior, prior_seen=prior)
        eligible = {arm: (c > 0 if arm == "prior_seen" else np.ones_like(c, bool)) for arm, c in counts.items()}
        result = evaluate_batch(history, valid, catalog, torch.as_tensor(bundle["target_indices"][idx], dtype=torch.int64, device=device),
                                counts, eligible, chunk_size, bundle["popularity"])
        for arm in arms:
            for key in output[arm]:
                output[arm][key][idx] = result[arm][key]
        if start % 512 == 0:
            print(json.dumps({"users": start + len(idx), "total": len(indices)}), flush=True)
    return output, np.asarray(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--prefix-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("canary", "frozen", "learned"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This remote batch requires CUDA; no silent CPU fallback")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workspace = args.workspace.resolve()
    staging = json.loads((workspace / "STAGING_MANIFEST.json").read_text())
    base = workspace / "experiments/anchor_inclusive_rebuild"
    manifest_path = base / "prepared_v2/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    embedding_path = Path(next(r["remote_path"] for r in staging["reused_existing_assets"] if r["role"] == "frozen_embeddings"))
    if sha256_file(embedding_path) != manifest["sources"]["embeddings_sha256"]:
        raise ValueError("embedding hash mismatch")
    embeddings = np.load(embedding_path, mmap_mode="r")
    input_hashes = {"data_manifest": sha256_file(manifest_path), "embeddings": sha256_file(embedding_path),
                    "frozen_helper": sha256_file(ROOT / "experiments/anchor_inclusive_rebuild/run_frozen_rebuild.py")}
    prefix_manifest = None
    if args.mode != "canary":
        prefix_manifest = json.loads((args.prefix_dir / "manifest.json").read_text())
        if prefix_manifest["manifest_sha256"] != sha256_file(manifest_path):
            raise ValueError("time prefixes use another data manifest")
    models = [(0, None)]
    if args.mode in ("learned", "canary"):
        neural = workspace / "experiments/anchor_inclusive_neural_retrain_20260912"
        module = load_model_module(neural / "model.py")
        em = workspace / "experiments/rich_text_representation_sensitivity/assets/r006_rich_reserialized_embeddings.json"
        for seed in SEEDS:
            receipt_path = neural / f"results/train/seed{seed}/gru4rec_sbert_seed{seed}.json"
            receipt = json.loads(receipt_path.read_text())
            checkpoint_path = resolve_checkpoint(receipt_path, receipt)
            if sha256_file(checkpoint_path) != receipt["checkpoint_sha256"]:
                raise ValueError("checkpoint hash mismatch")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            validate_training_lineage(checkpoint, receipt, sha256_file(em), sha256_file(neural / "model.py"), True)
            if checkpoint["seed"] != seed or checkpoint["model_family"] != "gru4rec-sbert":
                raise ValueError("unexpected selected checkpoint identity")
            input_hashes[f"checkpoint_{seed}"] = sha256_file(checkpoint_path)
            input_hashes[f"training_receipt_{seed}"] = sha256_file(receipt_path)
            input_hashes["model_py"] = sha256_file(neural / "model.py")
            input_hashes["embedding_manifest"] = sha256_file(em)
            model = module.build_model(checkpoint["model_family"], **checkpoint["model_config"])
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
            if model.training:
                raise ValueError("learned representation must be evaluated in eval mode")
            models.append((seed, model))
    if args.mode == "learned":
        models = models[1:]
    source_bundles = {w: load_npz(base / "prepared_v2" / manifest["windows"][w]["bundle"]) for w in WINDOWS}
    selection = set(source_bundles["2020-05"]["user_ids"]) | set(source_bundles["2020-07"]["user_ids"])
    report = {"schema": "ohnc.time_scorer_evaluation.v1", "mode": args.mode,
              "scorers": list(SCORERS), "arms": ["window"] if args.mode == "canary" else list(ARMS),
              "manifest_sha256": sha256_file(manifest_path), "code_sha256": sha256_file(Path(__file__)),
              "inputs_sha256": input_hashes, "reference_reconciliation": [], "rows": []}
    started = time.monotonic()
    with torch.inference_mode():
        for seed, model in models:
            for w in (WINDOWS if seed == 0 and args.mode != "canary" else ("2020-09",)):
                path = base / "prepared_v2" / manifest["windows"][w]["bundle"]
                if sha256_file(path) != manifest["windows"][w]["bundle_sha256"]:
                    raise ValueError("bundle hash mismatch")
                bundle = source_bundles[w]
                prefixes = None
                if args.mode != "canary":
                    p = args.prefix_dir / prefix_manifest["windows"][w]["path"]
                    if sha256_file(p) != prefix_manifest["windows"][w]["sha256"]:
                        raise ValueError("time prefix hash mismatch")
                    prefixes = load_npz(p)
                    if not np.array_equal(prefixes["catalog_articles"], bundle["catalog_articles"]):
                        raise ValueError("prefix catalog identity mismatch")
                output, evaluated = score_window(bundle, embeddings, model, prefixes, args.mode == "canary")
                mask = np.array([u not in selection for u in bundle["user_ids"]]) if w == "2020-09" else np.ones(len(bundle["user_ids"]), bool)
                if args.mode == "canary":
                    mask = np.zeros(len(mask), bool)
                    mask[evaluated] = True
                elif mask.sum() != {"2020-05": 18437, "2020-07": 27774, "2020-09": 19444}[w]:
                    raise ValueError("reporting cohort mismatch")
                identity = {k: bundle[k][mask] for k in ("user_ids", "target_indices")}
                if seed == 0:
                    ref_path = base / f"results/remote_20260813/results/frozen/frozen_{w}.npz"
                    summary = json.loads((base / "results/remote_20260813/results/frozen_summary.json").read_text())
                    expected_hash = summary["windows"][w]["receipt_sha256"]
                else:
                    ref_path = workspace / f"experiments/anchor_inclusive_neural_retrain_20260912/results/eval/learned_seed{seed}_{w}.npz"
                    summary = json.loads((ref_path.parent / "learned_summary.json").read_text())
                    expected_hash = summary["seeds"][str(seed)]["windows"][w]["receipt_sha256"]
                if sha256_file(ref_path) != expected_hash:
                    raise ValueError("reference receipt hash mismatch")
                reference = load_npz(ref_path)
                for key in ("user_ids", "target_indices", "catalog_articles"):
                    if not np.array_equal(reference[key], bundle[key]):
                        raise ValueError("reference identity mismatch")
                old_rank = reference["matched_knn_ranks" if seed == 0 else "geometry_ranks"][mask]
                old_dom = reference["dominators"][:, reference["subset_names"].tolist().index("CDP")][mask] if seed == 0 else reference["dominators"][mask]
                new_rank = output["window"]["ranks"][mask, 0]
                new_dom = output["window"]["dominators"][mask]
                checks = {"seed": seed, "window": w, "reference_sha256": expected_hash,
                          "rank_mismatches": int((old_rank != new_rank).sum()),
                          "dominator_count_mismatches": int((old_dom != new_dom).sum()),
                          "blocked_label_mismatches": int(((old_dom >= 10) != (new_dom >= 10)).sum()),
                          "hit_mismatches": int(((old_rank <= 10) != (new_rank <= 10)).sum()),
                          "hit_rank_mismatches": int(((old_rank != new_rank) & ((old_rank <= 10) | (new_rank <= 10))).sum())}
                report["reference_reconciliation"].append(checks)
                for arm, values in output.items():
                    target = args.output / f"seed{seed}_{w}_{arm}.npz"
                    selected = {k: v[mask] for k, v in values.items()}
                    if np.any(selected["ranks"] < 1) or np.any(selected["dominators"] < -1):
                        raise ValueError("incomplete evaluation")
                    atomic_npz(target, **identity, catalog_articles=bundle["catalog_articles"], **selected)
                    report["rows"].append({"seed": seed, "window": w, "arm": arm,
                                           "path": target.name, "sha256": sha256_file(target), "n": int(mask.sum())})
    report["elapsed_seconds"] = time.monotonic() - started
    report["reference_admission_pass"] = all(r["blocked_label_mismatches"] == r["hit_mismatches"] == r["hit_rank_mismatches"] == 0 for r in report["reference_reconciliation"])
    atomic_json(args.output / "summary.json", report)
    print(json.dumps(report), flush=True)
    if not report["reference_admission_pass"]:
        raise RuntimeError("Recomputed blockage labels or hit ranks differ from the reference results")


if __name__ == "__main__":
    main()
