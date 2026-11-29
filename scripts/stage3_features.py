"""Stage 3: optical flow + velocity histograms + CLIP ViT-B/16 features per box, PER CLIP (resumable).

Outputs
  outputs/features/ped2/<split>/clip_<nn>.pkl   {"clip", "n_frames", "velocity": [per-frame (n_boxes,1)],
                                                  "deep": [per-frame (n_boxes,512)]}
  outputs/features/ped2/<split>/pose.npy         copied from the official repo (AlphaPose features, all clips)
  data/ped2/<training|testing>/flows/<clip>/<i>.jpg.npy   flow fields (float16), cached
Run:  .venv\\Scripts\\python scripts\\stage3_features.py --split test --clips 1,2,3,4 [--flow raft|dis]
      (no --clips = all clips; clips already done are skipped)
"""
import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2, TAO_REPO  # noqa: E402
from tao_ec.features import ClipEncoder, deep_features, make_flow, velocity_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--clips", default="", help="comma list of clip numbers (1-based); default all")
    ap.add_argument("--flow", choices=["raft", "dis"], default="raft")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    split_dir = "training" if args.split == "train" else "testing"
    frames_root = PED2 / split_dir / "frames"
    flows_root = PED2 / split_dir / "flows"
    all_boxes = np.load(PED2 / f"ped2_bboxes_{args.split}.npy", allow_pickle=True)
    lengths = np.load(PED2 / f"{args.split}_clip_lengths.npy")
    offsets = np.concatenate([[0], lengths[:-1]])
    clips = [int(c) for c in args.clips.split(",")] if args.clips else list(range(1, len(lengths) + 1))

    out_dir = OUTPUTS / "features" / "ped2" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    pose_src = TAO_REPO / "extract_anomalous_boxes" / "extracted_features" / "ped2" / args.split / "pose.npy"
    if pose_src.exists() and not (out_dir / "pose.npy").exists():
        shutil.copy(pose_src, out_dir / "pose.npy")

    flow_fn = make_flow(args.flow)
    clip_enc = ClipEncoder()
    for c in clips:
        out_file = out_dir / f"clip_{c:02d}.pkl"
        if out_file.exists():
            print(f"clip {c:02d}: exists, skipping")
            continue
        clip_dir = frames_root / f"{c:02d}"
        files = sorted(clip_dir.glob("*.jpg"), key=lambda p: int(p.stem))
        velocity, deep, prev = [], [], None
        t0 = time.time()
        for i, f in enumerate(files):
            cur = cv2.imread(str(f))
            if i == 0:
                prev = cur
            flow_file = flows_root / f"{c:02d}" / f"{f.name}.npy"
            if flow_file.exists():
                flow = np.load(flow_file).astype(np.float32)
            else:
                flow = flow_fn(prev, cur)
                flow_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(flow_file, flow.astype(np.float16))
            boxes = all_boxes[offsets[c - 1] + i]
            velocity.append(velocity_features(flow, boxes, bins=1))
            deep.append(deep_features(clip_enc, cur, boxes))
            prev = cur
            if i % 30 == 0:
                print(f"  clip {c:02d} frame {i}/{len(files)}  {(time.time() - t0) / (i + 1):.2f} s/frame", flush=True)
        with open(out_file, "wb") as fh:
            pickle.dump({"clip": c, "n_frames": len(files), "velocity": velocity, "deep": deep}, fh)
        print(f"clip {c:02d}: {len(files)} frames in {time.time() - t0:.0f}s -> {out_file.name}", flush=True)
    print(f"STAGE 3 DONE ({args.split}, clips {clips})")


if __name__ == "__main__":
    main()
