"""Reconstruct matched differences and intervals from aggregate pair counts."""
import json
from pathlib import Path

import numpy as np


def paired_summary(n, long_only, short_only, draws=2000, seed=20260912):
    if n <= 0 or min(long_only, short_only) < 0 or long_only + short_only > n:
        raise ValueError("Invalid discordant pair counts")
    cells = np.array([short_only, n - long_only - short_only, long_only])
    samples = np.random.default_rng(seed).multinomial(n, cells / n, size=draws)
    delta = 100 * (long_only - short_only) / n
    ci = np.quantile(100 * (samples[:, 2] - samples[:, 0]) / n, [.025, .975])
    return delta, ci


def check(path):
    report = json.loads(Path(path).read_text())
    checked = 0
    for window, summary in report["windows"].items():
        for seed, row in summary["pairings"].items():
            n = row["n"]
            delta, ci = paired_summary(n, row["discordant_long_only"], row["discordant_short_only"])
            assert np.isclose(row["blocked_long_percent"], 100 * row["blocked_long_n"] / n)
            assert np.isclose(row["blocked_short_percent"], 100 * row["blocked_short_n"] / n)
            assert row["blocked_long_n"] - row["blocked_short_n"] == row["discordant_long_only"] - row["discordant_short_only"]
            assert row["concordant"] + row["discordant_long_only"] + row["discordant_short_only"] == n
            assert np.isclose(row["retained_long_fraction"], n / summary["dormant_cohort_n"])
            assert np.isclose(delta, row["delta_pp"], rtol=0, atol=1e-12), (window, seed)
            # NumPy versions can change a seeded discrete draw at a boundary.
            # Check the published two-decimal interval, retaining full-precision inputs.
            assert [f"{v:.2f}" for v in ci] == [f"{v:.2f}" for v in row["paired_bootstrap_ci95_pp"]], (window, seed)
            checked += 1
    return checked


if __name__ == "__main__":
    n = check(Path(__file__).with_name("matched_summary.json"))
    print(f"PASS: {n} aggregate matched comparisons; intervals agree at paper precision")
