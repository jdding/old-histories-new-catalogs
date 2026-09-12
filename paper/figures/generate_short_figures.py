#!/usr/bin/env python3
"""Generate the data-bound WSDM short-paper response figure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_data"
BLUE = "#176B87"
GRAY = "#737A80"
GRID = "#D9DEE2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 6.5,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.9,
        "figure.dpi": 180,
        "savefig.dpi": 320,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_pdf(fig: plt.Figure, name: str) -> None:
    fig.savefig(
        ROOT / name,
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={
            "Creator": "WSDM short-paper figure generator",
            "Producer": "Matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )


def intervention_figure() -> None:
    effect_rows = list(
        csv.DictReader((SOURCE / "fig2_target_reachability_intervention.csv").open())
    )
    response_rows = list(
        csv.DictReader((SOURCE / "fig2_transition_contributions.csv").open())
    )
    windows = ["2020-05", "2020-07", "2020-09"]
    labels = ["May", "Jul", "Sep"]

    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(3.35, 3.30),
        gridspec_kw={"height_ratios": [0.90, 1.20], "hspace": 0.82},
    )

    y = np.arange(3)[::-1]
    frozen = np.array([100 * float(row["frozen_rate"]) for row in effect_rows])
    learned = np.array([100 * float(row["learned_rate"]) for row in effect_rows])
    for yi, frozen_value, learned_value in zip(y, frozen, learned):
        top.plot(
            [learned_value, frozen_value],
            [yi, yi],
            color="#9AA1A6",
            linewidth=1.1,
            zorder=1,
        )
    top.scatter(
        frozen,
        y,
        s=24,
        facecolor="white",
        edgecolor=GRAY,
        linewidth=0.9,
        marker="o",
        label="frozen",
        zorder=3,
    )
    top.scatter(
        learned,
        y,
        s=25,
        color=BLUE,
        edgecolor="white",
        linewidth=0.4,
        marker="D",
        label="learned",
        zorder=4,
    )
    for yi, frozen_value, learned_value in zip(y, frozen, learned):
        top.text(
            (frozen_value + learned_value) / 2,
            yi + 0.14,
            f"{learned_value - frozen_value:+.2f} pp",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color="#4D5459",
        )
    top.set_yticks(y, labels)
    top.set_xlim(89.4, 93.35)
    top.set_ylim(-0.30, 2.32)
    top.set_xlabel("Blocked targets (%)")
    top.grid(axis="x", color=GRID, linestyle="--", linewidth=0.55, zorder=0)
    top.spines[["top", "right"]].set_visible(False)
    top.legend(
        frameon=False,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.19),
        columnspacing=0.9,
        handletextpad=0.35,
    )
    top.text(
        -0.16,
        1.20,
        "(a)",
        transform=top.transAxes,
        fontsize=6.7,
        fontweight="bold",
    )
    top.set_title(
        "Blocked targets decrease under learned geometry",
        loc="left",
        fontsize=6.5,
        fontweight="bold",
        pad=12,
    )

    x = np.arange(3)
    styles = [("B->B", GRAY, "s"), ("B->R", BLUE, "o"),
              ("R->B", "#A24C64", "v"), ("R->R", "#327D58", "D")]
    for offset, (group, color, marker) in zip([-0.24, -0.08, 0.08, 0.24], styles):
        rows = [next(r for r in response_rows if r["window"] == w and r["group"] == group) for w in windows]
        values = np.array([float(r["contribution_pp"]) for r in rows])
        low = np.array([float(r["ci_low_pp"]) for r in rows])
        high = np.array([float(r["ci_high_pp"]) for r in rows])
        bottom.errorbar(x + offset, values, yerr=[values - low, high - values],
                        fmt=marker, markersize=3.5, color=color, capsize=2,
                        linewidth=0.8, markeredgewidth=0.6,
                        label=group.replace("->", r"$\to$"), zorder=3)
    bottom.set_xticks(x, labels)
    bottom.set_ylabel(r"Contribution to $\Delta$ Hit@10 (pp)")
    bottom.set_xlim(-0.48, 2.48)
    bottom.set_ylim(-0.30, 0.72)
    bottom.axhline(0, color="#444444", linewidth=0.65, zorder=2)
    bottom.grid(axis="y", color=GRID, linestyle="--", linewidth=0.55, zorder=0)
    bottom.spines[["top", "right"]].set_visible(False)
    bottom.legend(
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.0),
        columnspacing=0.8,
        handletextpad=0.30,
    )
    bottom.text(
        -0.16,
        1.27,
        "(b)",
        transform=bottom.transAxes,
        fontsize=6.7,
        fontweight="bold",
    )
    bottom.set_title(
        "Gain contributions by reachability transition",
        loc="left",
        fontsize=6.5,
        fontweight="bold",
        pad=20,
    )

    save_pdf(fig, "fig2_reachability_response.pdf")
    plt.close(fig)


if __name__ == "__main__":
    intervention_figure()
