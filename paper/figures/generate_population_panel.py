"""Render the source-bound fifth step, following the unchanged schematic."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.text import Text
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source_data/fig1_population_partition.csv"
windows = ["2020-05", "2020-07", "2020-09"]
with SOURCE.open(newline="") as source_file:
    rows = list(csv.DictReader(source_file))
for row in rows:
    for key in ("n", "blocked", "reachable_miss", "reachable_hit", "blocked_hit", "all_hits"):
        row[key] = int(row[key])
assert [row["window"] for row in rows] == windows
assert all(row["blocked"] + row["reachable_miss"] + row["reachable_hit"] == row["n"] for row in rows)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.linewidth": .6})
NAVY = "#06496B"
fig = plt.figure(figsize=(7, 1.08))
ax = fig.add_axes([.065, .17, .715, .43])
y = np.arange(3)[::-1]
left = np.zeros(3)
colors = ["#C7DDE8", "#669AB5", NAVY]
names = ["Blocked", "Reachable miss", "Reachable hit"]
for key, label, color in zip(("blocked", "reachable_miss", "reachable_hit"), names, colors):
    values = np.array([100 * r[key] / r["n"] for r in rows])
    ax.barh(y, values, left=left, height=.60, color=color, edgecolor="white", linewidth=.35, label=label)
    if key == "blocked":
        for yi, value in zip(y, values):
            ax.text(47, yi, f"{value:.2f}%", ha="center", va="center", fontsize=6.4, color=NAVY)
    left += values
ax.set_yticks(y, ["May", "July", "Sept."])
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
ax.set_xlim(0, 100)
ax.tick_params(length=0, labelsize=6)
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.04),
          borderaxespad=0, handlelength=1.2, columnspacing=1.8, fontsize=6.6)
fig.add_artist(Ellipse((.027, .905), width=.020, height=.020 * 7 / 1.08,
                       transform=fig.transFigure, facecolor=NAVY, edgecolor="none"))
fig.text(.027, .902, "5", ha="center", va="center", color="white", fontsize=7.8)
fig.text(.050, .905, "Population diagnosis", va="center", fontsize=7.8, color="#092D76")
fig.text(.805, .68, "Hits in reachable set", fontsize=6.7, color=NAVY)
for yi, row in zip(y, rows):
    data_y = ax.transData.transform((0, yi))[1] / fig.bbox.height
    capture = 100 * row["reachable_hit"] / row["all_hits"]
    fig.text(.88, data_y, f"{capture:.2f}%", ha="center", va="center", fontsize=7, color=NAVY)

metadata = {"Creator": "OHNC source-bound population panel", "CreationDate": None, "ModDate": None}
fig.savefig(HERE / "fig1_population_panel.pdf", metadata=metadata)
fig.savefig(HERE / "fig1_population_panel.svg")
fig.savefig(HERE / "fig1_population_panel.png", dpi=300)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
boxes = []
for artist in fig.findobj(Text):
    if not artist.get_visible() or not artist.get_text().strip():
        continue
    bounds = artist.get_window_extent(renderer)
    if bounds.width > 0 and bounds.height > 0:
        boxes.append({"id": f"text_{len(boxes)}", "kind": "text", "text": artist.get_text(),
                      "bbox_pt": [float(v * 72 / fig.dpi) for v in bounds.extents]})
for patch in ax.patches:
    bounds = patch.get_window_extent(renderer)
    boxes.append({"id": f"bar_{len(boxes)}", "kind": "bar",
                  "bbox_pt": [float(v * 72 / fig.dpi) for v in bounds.extents]})
(HERE / "PDF_GEOMETRY_LAYOUT.json").write_text(json.dumps({
    "schema": "axiomdesk.paper_figure_pdf_geometry_manifest.v1",
    "scope": "Figure 1 step 5 only; steps 1-4 and Figure 2 unchanged",
    "artifact": "fig1_population_panel.pdf", "backend": "matplotlib Agg artist extents, same physical PDF size",
    "page": {"width_pt": 504, "height_pt": 77.76}, "boxes": boxes
}, indent=2) + "\n")
(HERE / "source_data/fig1_population_provenance.json").write_text(json.dumps({
    "source": "figures/source_data/fig1_population_partition.csv",
    "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "rows": rows, "all_categories_sum_to_n": True,
    "note": "Reviewer-package aggregate derived from the audited population result; blocked is a certificate category, not an external-scorer miss category."
}, indent=2) + "\n")
plt.close(fig)
