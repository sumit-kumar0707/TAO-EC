"""Render a few frames of a Stage-6 run with SAM2 masks (coloured per object id) next to the GT mask."""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2
from scripts.stage7_metrics import load_clip
run, clip, frames = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
segs = load_clip(OUTPUTS / "sam2" / "ped2" / run / f"clip_{clip:02d}.npz")
COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]
rows = []
for fi in frames:
    img = cv2.imread(str(PED2 / "testing/frames" / f"{clip:02d}" / f"{fi}.jpg"))
    gt = cv2.imread(str(PED2 / "testing/gt_masks" / f"{clip:02d}" / f"{fi}.png"), 0)
    pred = img.copy()
    for oid, logits in segs.get(fi, {}).items():
        m = logits > 0
        pred[m] = (0.5 * pred[m] + 0.5 * np.array(COLORS[oid % 4])).astype(np.uint8)
        cv2.putText(pred, f"id{oid}", (5, 15 + 15 * oid), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[oid % 4], 1)
    g = img.copy(); g[gt > 0] = (0.5 * g[gt > 0] + np.array([0, 127, 127])).astype(np.uint8)
    cv2.putText(pred, f"frame {fi} pred", (5, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(g, "GT", (5, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    rows.append(np.concatenate([pred, g], axis=1))
out = OUTPUTS / f"viz_{run}_clip{clip:02d}.jpg"
cv2.imwrite(str(out), np.concatenate(rows, axis=0)); print(out)
