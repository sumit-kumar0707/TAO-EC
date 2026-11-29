"""Simple TAO-EC architecture figure (one straight chain) -> outputs/report/fig_architecture_simple.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "outputs" / "report"
OUT.mkdir(parents=True, exist_ok=True)

STEPS = [
    ("Input video", "CCTV clip + short normal-behaviour clip", "#FFFFFF"),
    ("1. Object detection", "Mask R-CNN finds every object (boxes)", "#E4F0EF"),
    ("2. Anomaly scoring", "motion + appearance vs. normal clip\nscore > tau  ->  anomalous object", "#E4F0EF"),
    ("3. Segmentation + tracking", "SAM2 gives a pixel mask and an id\nto each anomalous object", "#E4F0EF"),
    ("4. Event classification", "X-CLIP zero-shot: fall / fight / accident\n(TAO-EC addition)", "#FDF3D7"),
    ("Output", "mask + track id + event label + score\nper object, annotated video", "#D9EAE8"),
]

fig, ax = plt.subplots(figsize=(6.2, 9.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, len(STEPS) * 1.55 + 0.3)
ax.axis("off")

for i, (title, sub, fc) in enumerate(STEPS):
    y = (len(STEPS) - 1 - i) * 1.55 + 0.9
    ax.add_patch(FancyBboxPatch((1.2, y - 0.55), 7.6, 1.1, boxstyle="round,pad=0.06", facecolor=fc,
                                edgecolor="#333333", linewidth=1.3))
    ax.text(5, y + 0.22, title, ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(5, y - 0.22, sub, ha="center", va="center", fontsize=8.8, color="#333333", linespacing=1.25)
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((5, y - 0.55), (5, y - 1.0), arrowstyle="-|>", mutation_scale=16,
                                     linewidth=1.4, color="#333333"))

ax.text(0.3, 0.12, "white: data    teal: TAO pipeline (pretrained models, no training)    yellow: TAO-EC addition",
        fontsize=7.5, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "fig_architecture_simple.png", dpi=170)
print(OUT / "fig_architecture_simple.png")
