"""Draw the TAO-EC system architecture flowchart -> outputs/report/fig_architecture.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "outputs" / "report"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8.5, 11.5))
ax.set_xlim(0, 10)
ax.set_ylim(-0.4, 23)
ax.axis("off")

BOX = dict(boxstyle="round,pad=0.08", linewidth=1.2)
C_IN, C_TAO, C_NEW, C_OUT = "#FFFFFF", "#E4F0EF", "#FDF3D7", "#D9EAE8"


def box(x, y, w, h, text, fc=C_TAO, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, facecolor=fc, edgecolor="#333333", **BOX))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2, text=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#333333"))
    if text:
        ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2, text, fontsize=8, color="#555555", va="center")


box(5, 22.2, 4.2, 0.9, "Input CCTV video\n+ normal-behaviour reference video", fc=C_IN, bold=True)
arrow(5, 21.75, 5, 21.15)
box(5, 20.6, 4.2, 0.9, "Frame extraction (OpenCV)", fc=C_IN)
arrow(3.3, 20.15, 2.6, 19.45)
arrow(6.7, 20.15, 7.4, 19.45)
box(2.6, 18.9, 4.2, 1.0, "Object detector\nMask R-CNN R50-FPN (COCO, frozen)")
box(7.4, 18.9, 4.2, 1.0, "Optical flow\nRAFT-small (frozen)")
arrow(2.6, 18.4, 2.6, 17.7)
arrow(7.4, 18.4, 7.4, 17.7)
box(2.6, 17.1, 4.2, 1.1, "Per-box CLIP ViT-B/16\nappearance feature (512-d)")
box(7.4, 17.1, 4.2, 1.1, "Per-box velocity histogram\n(+ provided pose features on Ped2)")
arrow(2.6, 16.55, 4.0, 15.85)
arrow(7.4, 16.55, 6.0, 15.85)
box(5, 15.3, 6.4, 1.1, "Attribute anomaly scorer (AI-VAD): GMM on velocity + kNN distance\nto normal-reference features, min-max normalised; s_i = A(b_i)")
arrow(5, 14.75, 5, 14.05)
box(5, 13.5, 6.4, 1.0, "Anomalous boxes:  B = { b_i | s_i > tau },  overlapping boxes merged")
arrow(5, 13.0, 5, 12.3)
box(5, 11.6, 6.4, 1.3, "Robust filtering (TAO Algorithm 1: persist in >= m of k frames)\n+ gap-scaled identity association  [TAO-EC]", fc=C_NEW)
arrow(5, 10.95, 5, 10.25)
box(5, 9.5, 6.4, 1.4, "SAM2 video predictor (Hiera, frozen): box + centre-point prompts,\nforward propagation + backward propagation + entry filter  [TAO-EC]", fc=C_NEW)
arrow(5, 8.8, 5, 8.1)
box(5, 7.4, 6.4, 1.3, "Per-object clip: context-padded crops of the tracked mask\nacross all its frames")
arrow(5, 6.75, 5, 6.05)
box(5, 5.3, 6.4, 1.4, "X-CLIP zero-shot video-text classifier (Kinetics-400, frozen)\nprompt ensemble per class -> label + confidence  [TAO-EC]", fc=C_NEW)
arrow(5, 4.6, 5, 3.9)
box(5, 3.2, 6.4, 1.3, "Zero-shot label rejection: tracks labelled as normal activity\n(e.g. \"walking\") are discarded  [TAO-EC]", fc=C_NEW)
arrow(5, 2.55, 5, 1.85)
box(5, 1.1, 7.6, 1.3, "Output per frame / object: pixel mask, track id, event label, confidence,\nanomaly flag, timing & FPS -> annotated video + results.json", fc=C_OUT, bold=True)

ax.text(0.3, -0.25, "white: data   teal: reproduced TAO stage   yellow: TAO-EC addition", fontsize=8, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "fig_architecture.png", dpi=170)
print(OUT / "fig_architecture.png")
