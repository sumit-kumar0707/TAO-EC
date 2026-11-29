"""Smoke test the zero-shot classifiers on the ground-truth anomalous object of Ped2 test clip 01 (a cyclist)."""
import sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import PED2
from tao_ec.events import PROMPTS_PED2, ClipFrameAverage, XClipZeroShot, class_probs, crop_with_context, prompt_lists
labels, prompts, owner = prompt_lists(PROMPTS_PED2)
frames = []
for i in range(60, 180, 4):
    m = cv2.imread(str(PED2 / "testing/gt_masks/01" / f"{i}.png"), 0)
    ys, xs = np.where(m > 0)
    if len(xs) < 20: continue
    img = cv2.imread(str(PED2 / "testing/frames/01" / f"{i}.jpg"))
    frames.append(crop_with_context(img, (xs.min(), ys.min(), xs.max(), ys.max()), context=1.0))
print("clip frames:", len(frames), "crop shape", frames[0].shape)
cv2.imwrite("outputs/smoke_xclip_montage.jpg", np.concatenate(frames[::4][:8], axis=1)[..., ::-1])
x = XClipZeroShot(); t = time.time(); p = class_probs(x(frames, prompts), owner, len(labels)); print(f"X-CLIP ({x.num_frames} frames) {time.time()-t:.2f}s:", dict(zip(labels, p.round(3))))
b = ClipFrameAverage(); t = time.time(); p = class_probs(b(frames, prompts), owner, len(labels)); print(f"CLIP-avg {time.time()-t:.2f}s:", dict(zip(labels, p.round(3))))
print("SMOKE XCLIP DONE")
