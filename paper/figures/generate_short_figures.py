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
        csv.DictReader((SOURCE / "fig2_reachability_response.csv").open())
    )
    windows = ["2020-05", "2020-07", "2020-09"]
    labels = ["May", "Jul", "Sep"]

    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(3.35, 3.30),
        gridspec_kw={"height_ratios": [0.90, 1.20], "hspace": 0.68},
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

    crossed = []
    stayed = []
    for window in windows:
        current = [row for row in response_rows if row["window"] == window]
        crossed.append([float(row["crossed_hit_delta_pp"]) for row in current])
        stayed.append([float(row["stay_dominated_hit_delta_pp"]) for row in current])

    x = np.array([0.0, 1.20, 2.40])
    offsets = np.array([-0.055, 0.0, 0.055])
    for seed_index in range(3):
        bottom.scatter(
            x - 0.13 + offsets[seed_index],
            [crossed[w][seed_index] for w in range(3)],
            s=19,
            marker="o",
            color=BLUE,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        bottom.scatter(
            x + 0.13 + offsets[seed_index],
            [stayed[w][seed_index] for w in range(3)],
            s=18,
            marker="s",
            color=GRAY,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
    bottom.set_xticks(x, labels)
    bottom.set_ylabel(r"$\Delta$ Hit@10 (pp)")
    bottom.set_xlim(-0.42, 2.82)
    bottom.set_ylim(-0.18, 5.85)
    bottom.grid(axis="y", color=GRID, linestyle="--", linewidth=0.55, zorder=0)
    bottom.spines[["top", "right"]].set_visible(False)
    bottom.scatter([], [], s=19, marker="o", color=BLUE, label="crossed boundary")
    bottom.scatter([], [], s=18, marker="s", color=GRAY, label="remained blocked")
    bottom.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.52, 0.49),
        columnspacing=0.75,
        handletextpad=0.30,
    )
    bottom.text(
        -0.16,
        1.12,
        "(b)",
        transform=bottom.transAxes,
        fontsize=6.7,
        fontweight="bold",
    )
    bottom.set_title(
        "Boundary crossing predicts Hit@10 gains",
        loc="left",
        fontsize=6.5,
        fontweight="bold",
        pad=12,
    )

    save_pdf(fig, "fig2_reachability_response.pdf")
    plt.close(fig)


if __name__ == "__main__":
    intervention_figure()
