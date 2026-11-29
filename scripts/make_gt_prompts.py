"""Build Stage-5-format prompt files from the Ped2 GT masks (oracle prompts) - used to smoke-test SAM2 tracking and
to measure an upper bound for the segmentation/tracking stage independent of the anomaly scorer."""
import pickle, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2
run = OUTPUTS / "anomalous_boxes" / "ped2" / "gtmask_oracle"
for mask_dir in sorted((PED2 / "testing/gt_masks").iterdir()):
    c = int(mask_dir.name)
    data = {}
    for f in sorted(mask_dir.glob("*.png"), key=lambda p: int(p.stem)):
        m = (cv2.imread(str(f), 0) > 0).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        boxes = [((float(x), float(y), float(x + w), float(y + h)), 1.0) for x, y, w, h, a in stats[1:] if a >= 20]
        if boxes:
            data[int(f.stem)] = boxes
    seg = run / f"video_segment_{c}"; seg.mkdir(parents=True, exist_ok=True)
    with open(seg / f"video_segment_{c}_data.pkl", "wb") as fh:
        pickle.dump(data, fh)
    print(f"clip {c:02d}: {len(data)} frames with GT boxes")
print("GT PROMPTS DONE")
