"""Compare the authors' pre-computed Ped2 boxes with our torchvision detector on the smoke-test frames."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import PED2, DATA
from tao_ec.sam2_track import calculate_iou
A = np.load(DATA / "authors_boxes/data/ped2/ped2_bboxes_test.npy", allow_pickle=True)
T = np.load(DATA / "authors_boxes/data/ped2/ped2_bboxes_train.npy", allow_pickle=True)
O = np.load(PED2 / "ped2_bboxes_test_limit.npy", allow_pickle=True)
print(f"authors: test frames {len(A)}, train frames {len(T)}; boxes/frame authors {np.mean([len(b) for b in A]):.2f} "
      f"vs ours(30 frames) {np.mean([len(b) for b in O]):.2f}")
hit = tot = 0
for i in range(len(O)):
    for a in np.asarray(A[i]):
        tot += 1
        hit += any(calculate_iou(a, b) > 0.5 for b in O[i])
print(f"authors' boxes matched by ours (IoU>0.5) on {len(O)} frames: {hit}/{tot} = {100*hit/tot:.1f}%")
