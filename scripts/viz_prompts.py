"""Show the first prompt box of every object id the planner creates for a clip (what each id actually is)."""
import pickle, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2
from tao_ec.sam2_track import plan_prompts
run, clip = sys.argv[1], int(sys.argv[2])
bd = pickle.load(open(OUTPUTS / "anomalous_boxes" / "ped2" / run / f"video_segment_{clip}" / f"video_segment_{clip}_data.pkl", "rb"))
prompts, n = plan_prompts(bd)
first = {}
for f, oid, box in sorted(prompts):
    first.setdefault(oid, (f, box))
tiles = []
for oid, (f, box) in sorted(first.items()):
    img = cv2.imread(str(PED2 / "testing/frames" / f"{clip:02d}" / f"{f}.jpg"))
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.circle(img, (cx, cy), 3, (0, 255, 0), -1)
    cv2.putText(img, f"id{oid} frame {f}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    gt = cv2.imread(str(PED2 / "testing/gt_masks" / f"{clip:02d}" / f"{f}.png"), 0)
    img[gt > 0] = (0.6 * img[gt > 0] + np.array([0, 100, 100])).astype(np.uint8)
    tiles.append(img)
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)]
out = OUTPUTS / f"viz_prompts_{run}_clip{clip:02d}.jpg"
cv2.imwrite(str(out), np.concatenate(rows, 0)); print(out, "objects", n)
