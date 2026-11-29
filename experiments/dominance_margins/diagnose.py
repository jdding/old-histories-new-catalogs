"""Frozen September dominance decomposition; no training or paper admission."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.anchor_inclusive_rebuild.run_frozen_rebuild import (
    atomic_json, atomic_npz, padded_history, semantic_scores, sha256_file,
)
from experiments.temporal_scoring.evaluate import load_model_module, popularity

Q = 1_000_000
K = 10
TOLERANCES = (0, 100, 1000, 10000)
PATTERNS = ("C", "D", "CD", "P", "CP", "DP", "CDP")
REFERENCE_SHA = "ba153205002bbb96185e692f7d18652f0ed69f180212ee5f61ad48e14b6e6c60"
EXPECTED_BINDINGS = {
    "manifest": "bd2f9933e4ca8fb40c33a88f2307991970cd4d95b45eb23ee1e3b62376e26537",
    "frozen_helper": "5d23adcd00822bdb5a6089054b6922d6336f640b0f1d1c0591901f2a099cd6ce",
    "popularity_helper": "bd08c332b9fe0f24e33f5ccf63f27bc12735a28759210360f00e14c89594f9ff",
    "neural_eval_dependency": "fc5306b535888fe4f94c769d6ce22cd782a8880f0d937cd6c71bda9d9fbf0212",
}


def require_hash(path, expected):
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"Reviewed source identity mismatch: {path}")
    return observed


def popularity_keys(counts, device):
    if counts.ndim != 1 or not np.issubdtype(counts.dtype, np.integer) or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Counts must be finite nonnegative integers")
    _, p = popularity(counts[None])
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite popularity before quantization")
    return torch.round(torch.as_tensor(p[0], device=device) * Q).long()


def decompose_keys(keys, target):
    if keys.ndim != 3 or keys.shape[2] != 3 or target.shape != (len(keys), 3):
        raise ValueError("Expected batch-by-candidate-by-3 and batch-by-3 keys")
    if keys.dtype != torch.int64 or target.dtype != torch.int64:
        raise ValueError("Coordinate keys must be int64")
    delta = keys - target[:, None, :]
    weak = (delta >= 0).all(2)
    bits = (delta[:, :, 0] > 0).long() + 2 * (delta[:, :, 1] > 0).long() + 4 * (delta[:, :, 2] > 0).long()
    dominant = weak & (bits > 0)
    patterns = torch.stack([(dominant & (bits == bit)).sum(1) for bit in range(1, 8)], 1)
    near = torch.stack([
        (dominant & (delta[:, :, 2] > 0) & (delta[:, :, 0] <= tol) & (delta[:, :, 1] <= tol)).sum(1)
        for tol in TOLERANCES
    ], 1)
    total = dominant.sum(1)
    if not torch.equal(patterns.sum(1), total) or not torch.equal(near[:, 0], patterns[:, 3]):
        raise AssertionError("Dominance partition or exact-P identity failed")
    return total, patterns, near


def evaluate_batch(history, valid, catalog, targets, p_keys, chunk_size):
    n, m = len(targets), len(catalog)
    target_cd = torch.empty((n, 2), dtype=torch.int64, device=history.device)
    found = torch.zeros(n, dtype=torch.bool, device=history.device)
    for start in range(0, m, chunk_size):
        stop = min(start + chunk_size, m)
        inside = (targets >= start) & (targets < stop)
        if inside.any():
            _, c, d = semantic_scores(history, valid, catalog[start:stop])
            if not torch.isfinite(c).all() or not torch.isfinite(d).all():
                raise ValueError("Nonfinite target similarity before quantization")
            row = torch.nonzero(inside, as_tuple=False).squeeze(1)
            col = targets[row] - start
            target_cd[row] = torch.round(torch.stack((c[row, col], d[row, col]), 1) * Q).long()
            found[row] = True
    if not found.all():
        raise ValueError("Target outside catalog")
    target = torch.cat((target_cd, p_keys[targets, None]), 1)
    totals = torch.zeros(n, dtype=torch.int64, device=history.device)
    patterns = torch.zeros((n, 7), dtype=torch.int64, device=history.device)
    near = torch.zeros((n, len(TOLERANCES)), dtype=torch.int64, device=history.device)
    for start in range(0, m, chunk_size):
        stop = min(start + chunk_size, m)
        _, c, d = semantic_scores(history, valid, catalog[start:stop])
        if not torch.isfinite(c).all() or not torch.isfinite(d).all():
            raise ValueError("Nonfinite similarity")
        keys = torch.stack((torch.round(c * Q).long(), torch.round(d * Q).long(),
                            p_keys[start:stop][None].expand(n, -1)), 2)
        inside = (targets >= start) & (targets < stop)
        row = torch.nonzero(inside, as_tuple=False).squeeze(1)
        if not torch.equal(keys[row, targets[row] - start], target[row]):
            raise AssertionError("Target coordinate replay changed")
        dt, dp, dn = decompose_keys(keys, target)
        totals += dt
        patterns += dp
        near += dn
    return {"dominators": totals.cpu().numpy(), "strict_patterns": patterns.cpu().numpy(),
            "near_p_advantage": near.cpu().numpy()}


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def profile(arrays):
    total, patterns, near = (arrays[k] for k in ("dominators", "strict_patterns", "near_p_advantage"))
    if not np.array_equal(patterns.sum(1), total) or not np.array_equal(near[:, 0], patterns[:, 3]):
        raise AssertionError("Saved dominance partition failed")
    if np.any(near < 0) or np.any(near > total[:, None]) or np.any(np.diff(near, axis=1) < 0):
        raise AssertionError("Tolerance nesting failed")
    blocked = total >= K
    nb, pairs = int(blocked.sum()), int(total[blocked].sum())
    result = {"users": len(total), "blocked_users": nb, "blocked_percent": 100 * ratio(nb, len(total)),
              "dominator_pairs_on_blocked": pairs, "strict_patterns": {}, "near_p_advantage": []}
    for col, name in enumerate(PATTERNS):
        count = int(patterns[blocked, col].sum())
        result["strict_patterns"][name] = {"pairs": count, "pair_fraction": ratio(count, pairs)}
    for col, tolerance in enumerate(TOLERANCES):
        count = near[:, col]
        result["near_p_advantage"].append({
            "epsilon": tolerance / Q,
            "interpretation": "exact P-only" if tolerance == 0 else "P-strict dominators with small nonnegative C/D advantages",
            "pairs_on_blocked": int(count[blocked].sum()),
            "pair_fraction_on_blocked": ratio(count[blocked].sum(), pairs),
            "mean_per_blocked_target_fraction": float(np.mean(count[blocked] / total[blocked])) if nb else None,
            "blocked_targets_with_any": int((blocked & (count > 0)).sum()),
            "blocked_target_fraction_with_any": ratio((blocked & (count > 0)).sum(), nb),
            "blocked_targets_with_at_least_K": int((blocked & (count >= K)).sum()),
            "blocked_target_fraction_with_at_least_K": ratio((blocked & (count >= K)).sum(), nb),
            "blocked_targets_below_K_after_removing_these_pairs": int((blocked & (total - count < K)).sum()),
            "blocked_target_fraction_below_K_after_removal": ratio((blocked & (total - count < K)).sum(), nb),
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workspace", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("canary", "full"), required=True)
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.chunk_size <= 0:
        raise RuntimeError("Valid chunk size and CUDA required; no silent heavy CPU fallback")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = args.source_workspace.resolve()
    base = source / "experiments/anchor_inclusive_rebuild"
    manifest_path = base / "prepared_v2/manifest.json"
    bindings = {"manifest": manifest_path,
                "frozen_helper": Path(semantic_scores.__code__.co_filename),
                "popularity_helper": Path(popularity.__code__.co_filename),
                "neural_eval_dependency": Path(load_model_module.__code__.co_filename)}
    for role, path in bindings.items():
        require_hash(path, EXPECTED_BINDINGS[role])
    manifest = json.loads(manifest_path.read_text())
    bundle_path = base / "prepared_v2" / manifest["windows"]["2020-09"]["bundle"]
    reference_path = source / "results/time_scorer_20261008/frozen/seed0_2020-09_window.npz"
    if sha256_file(args.embeddings) != manifest["sources"]["embeddings_sha256"]:
        raise ValueError("Embedding identity mismatch")
    if sha256_file(bundle_path) != manifest["windows"]["2020-09"]["bundle_sha256"]:
        raise ValueError("Bundle identity mismatch")
    if sha256_file(reference_path) != REFERENCE_SHA:
        raise ValueError("Reference identity mismatch")
    with np.load(bundle_path, allow_pickle=False) as f:
        bundle = {k: f[k] for k in f.files}
    with np.load(reference_path, allow_pickle=False) as f:
        reference = {k: f[k] for k in f.files}
    by_uid = {uid: i for i, uid in enumerate(bundle["user_ids"].tolist())}
    if len(by_uid) != len(bundle["user_ids"]) or len(set(reference["user_ids"].tolist())) != 19444:
        raise ValueError("Unexpected or duplicate reporting cohort")
    selected = np.array([by_uid[uid] for uid in reference["user_ids"].tolist()])
    for key in ("user_ids", "target_indices"):
        if not np.array_equal(bundle[key][selected], reference[key]):
            raise ValueError("Reporting identity mismatch")
    if not np.array_equal(bundle["catalog_articles"], reference["catalog_articles"]):
        raise ValueError("Catalog identity mismatch")
    embeddings = np.load(args.embeddings, mmap_mode="r")
    vectors = np.asarray(embeddings[bundle["catalog_rows"]], np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms <= 1e-10):
        raise ValueError("Invalid catalog embeddings")
    catalog = torch.as_tensor(vectors / norms, device="cuda")
    p_keys = popularity_keys(bundle["counts"], "cuda")
    n = len(bundle["user_ids"])
    order = sorted(range(n), key=lambda i: int(bundle["full_history_offsets"][i + 1] - bundle["full_history_offsets"][i]))
    if args.mode == "canary":
        order = order[:64]
    arrays = {"dominators": np.full(n, -1, np.int64), "strict_patterns": np.full((n, 7), -1, np.int64),
              "near_p_advantage": np.full((n, len(TOLERANCES)), -1, np.int64)}
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            indices = order[start:start + 16]
            history, valid = padded_history(bundle["last50_history_rows"], bundle["last50_history_offsets"],
                                            embeddings, indices, torch.device("cuda"))
            result = evaluate_batch(history, valid, catalog,
                                    torch.as_tensor(bundle["target_indices"][indices], dtype=torch.int64, device="cuda"),
                                    p_keys, args.chunk_size)
            for key in arrays:
                arrays[key][indices] = result[key]
            if start % 512 == 0:
                print(json.dumps({"processed": start + len(indices), "full_bundle_users": len(order)}), flush=True)
    keep = np.isin(selected, order)
    indices = selected[keep]
    output = {k: v[indices] for k, v in arrays.items()}
    if len(indices) == 0 or np.any(output["dominators"] < 0):
        raise ValueError("Empty or incomplete reporting cohort")
    old = reference["dominators"][keep]
    labels_differ = int(((old >= K) != (output["dominators"] >= K)).sum())
    counts_differ = int((old != output["dominators"]).sum())
    report = {
        "schema": "ohnc.popularity_dominance_diagnosis.v1", "status": "INTERNAL_DIAGNOSIS_ONLY",
        "mode": args.mode, "window": "2020-09", "protocol": "completed-window", "K": K, "sigma": 0.25,
        "quantization": 1 / Q, "epsilon_primary": .001, "batch_size": 16, "chunk_size": args.chunk_size,
        "profile": profile(output), "baseline_count_mismatches": counts_differ,
        "baseline_blocked_label_mismatches": labels_differ, "elapsed_seconds": time.monotonic() - started,
        "source_hashes": {"manifest": sha256_file(manifest_path), "bundle": sha256_file(bundle_path),
                         "embeddings": sha256_file(args.embeddings), "reference": sha256_file(reference_path),
                         "diagnose": sha256_file(Path(__file__)), "frozen_helper": sha256_file(Path(semantic_scores.__code__.co_filename)),
                         "popularity_helper": sha256_file(Path(popularity.__code__.co_filename)),
                         "neural_eval_dependency": sha256_file(Path(load_model_module.__code__.co_filename))},
        "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                        "gpu": torch.cuda.get_device_name(0)},
        "scope": "Observed frozen September cohort. Fractions describe dominator pairs or blocked targets, not causal popularity effects. Removing specified pairs is certificate accounting, not a new scorer or a no-P ablation. Manuscript admission deferred."
    }
    for role, path in bindings.items():
        require_hash(path, EXPECTED_BINDINGS[role])
    atomic_npz(args.output / "per_target.npz", user_ids=reference["user_ids"][keep],
               target_indices=reference["target_indices"][keep], catalog_articles=reference["catalog_articles"],
               **output)
    report["per_target_sha256"] = sha256_file(args.output / "per_target.npz")
    atomic_json(args.output / "summary.json", report)
    print(json.dumps(report), flush=True)
    if labels_differ or (args.mode == "full" and report["profile"]["blocked_users"] != 18076):
        raise RuntimeError("Primary frozen certificate labels did not replay; no admission")


if __name__ == "__main__":
    main()
