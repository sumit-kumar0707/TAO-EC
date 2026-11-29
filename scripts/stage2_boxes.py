"""Stage 2: per-frame object boxes for Ped2 with torchvision Mask R-CNN R50-FPN (CPU).

Writes data/ped2/ped2_bboxes_{train,test}.npy and ..._classes.npy in the exact format of the original
pre_processing/bboxes.py (object array, one (N,4) float array per frame), plus a few overlay images.
Run:  .venv\\Scripts\\python scripts\\stage2_boxes.py --split test [--limit 50] [--threads 12]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2  # noqa: E402
from tao_ec.boxes import DATASET_CFGS, TorchvisionPredictor, boxes_for_frame  # noqa: E402


def frame_list(split):
    root = PED2 / ("training" if split == "train" else "testing") / "frames"
    frames = []
    for clip in sorted(root.iterdir()):
        files = sorted(clip.glob("*.jpg"), key=lambda p: int(p.stem))
        frames += [(clip.name, i, f) for i, f in enumerate(files)]
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N frames (smoke test)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    frames = frame_list(args.split)
    if args.limit:
        frames = frames[:args.limit]
    predictor = TorchvisionPredictor(DATASET_CFGS["ped2"]["confidence_threshold"])
    overlay_dir = OUTPUTS / "stage2_overlays" / args.split
    overlay_dir.mkdir(parents=True, exist_ok=True)

    all_boxes, all_classes, prev = [], [], None
    t0 = time.time()
    for k, (clip, idx, f) in enumerate(tqdm(frames, desc=f"boxes {args.split}")):
        cur = cv2.imread(str(f))
        if idx == 0:
            prev = cur                      # same padding rule as VideoDataset (first frame paired with itself)
        boxes, classes = boxes_for_frame(prev, cur, predictor, "ped2")
        all_boxes.append(boxes)
        all_classes.append(classes)
        prev = cur
        if idx % 60 == 0:                   # a few overlays per clip for eyeballing
            vis = cur.copy()
            for b in boxes.astype(int):
                cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 1)
            cv2.imwrite(str(overlay_dir / f"{clip}_{idx}.jpg"), vis)
    dt = time.time() - t0

    suffix = "_limit" if args.limit else ""
    out_b = PED2 / f"ped2_bboxes_{args.split}{suffix}.npy"
    out_c = PED2 / f"ped2_bboxes_{args.split}_classes{suffix}.npy"
    np.save(out_b, np.array(all_boxes, dtype=object), allow_pickle=True)
    np.save(out_c, np.array(all_classes, dtype=object), allow_pickle=True)
    n = [len(b) for b in all_boxes]
    print(f"frames: {len(frames)}  boxes/frame mean {np.mean(n):.2f} min {min(n)} max {max(n)}  "
          f"time {dt:.1f}s ({dt / len(frames):.2f} s/frame)")
    print(f"saved {out_b}\nsaved {out_c}\nSTAGE 2 DONE ({args.split})")


if __name__ == "__main__":
    main()
