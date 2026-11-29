"""Stage 8: zero-shot event/object-type classification of every tracked anomalous object on Ped2.

For each object id tracked by SAM2 (Stage 6) we build a clip of context-padded crops (box = mask extent per frame),
run X-CLIP zero-shot with the Ped2 prompt set, and the non-temporal CLIP frame-average baseline for comparison.
Writes outputs/events/ped2/<run>/predictions.csv, predictions.json and one montage image per object (for manual
ground-truth labelling and the report).
Run:  .venv\\Scripts\\python scripts\\stage8_events_ped2.py --run gt_tau1.5_tiny [--context 1.0]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2  # noqa: E402
from tao_ec.events import PROMPTS_PED2, ClipFrameAverage, XClipZeroShot, class_probs, crop_with_context, prompt_lists  # noqa: E402
from scripts.stage7_metrics import load_clip  # noqa: E402


def object_tracks(segs, min_pixels=20):
    """{obj_id: [(frame_idx, (x1,y1,x2,y2)), ...]} from mask logits."""
    tracks = {}
    for fi in sorted(segs):
        for oid, logits in segs[fi].items():
            ys, xs = np.where(logits > 0)
            if len(xs) >= min_pixels:
                tracks.setdefault(oid, []).append((fi, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--context", type=float, default=1.0)
    ap.add_argument("--xclip", default="microsoft/xclip-base-patch32")
    ap.add_argument("--min-frames", type=int, default=4)
    args = ap.parse_args()

    seg_root = OUTPUTS / "sam2" / "ped2" / args.run
    out_dir = OUTPUTS / "events" / "ped2" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    labels, prompts, owner = prompt_lists(PROMPTS_PED2)
    xclip = XClipZeroShot(args.xclip)
    base = ClipFrameAverage()
    print(f"X-CLIP {args.xclip}: {xclip.num_frames} frames per clip; prompts: {prompts}")

    rows = []
    for npz in sorted(seg_root.glob("clip_*.npz")):
        c = int(npz.stem.split("_")[1])
        frames_dir = PED2 / "testing" / "frames" / f"{c:02d}"
        tracks = object_tracks(load_clip(npz))
        for oid, tr in tracks.items():
            if len(tr) < args.min_frames:
                continue
            frames = []
            for fi, box in tr:
                img = cv2.imread(str(frames_dir / f"{fi}.jpg"))
                frames.append(crop_with_context(img, box, context=args.context))
            t0 = time.time()
            p_x = class_probs(xclip(frames, prompts), owner, len(labels))
            t_x = time.time() - t0
            t0 = time.time()
            p_b = class_probs(base(frames, prompts), owner, len(labels))
            t_b = time.time() - t0
            row = {"clip": c, "object": oid, "frames": len(tr), "first_frame": tr[0][0], "last_frame": tr[-1][0],
                   "xclip_label": labels[int(p_x.argmax())], "xclip_conf": float(p_x.max()),
                   "clip_label": labels[int(p_b.argmax())], "clip_conf": float(p_b.max()),
                   "xclip_probs": [float(v) for v in p_x], "clip_probs": [float(v) for v in p_b],
                   "xclip_seconds": t_x, "clip_seconds": t_b}
            rows.append(row)
            idx = np.linspace(0, len(frames) - 1, num=min(8, len(frames))).round().astype(int)
            montage = np.concatenate([frames[i] for i in idx], axis=1)[..., ::-1]
            cv2.imwrite(str(out_dir / f"clip{c:02d}_obj{oid}_{row['xclip_label']}.jpg"), montage)
            print(f"clip {c:02d} obj {oid:2d} frames {len(tr):4d}  X-CLIP {row['xclip_label']:<10} "
                  f"{row['xclip_conf']:.2f}   CLIP-avg {row['clip_label']:<10} {row['clip_conf']:.2f}")

    with open(out_dir / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if not k.endswith("probs")] if rows else ["clip"])
        w.writeheader()
        for r in rows:
            w.writerow({k: v for k, v in r.items() if not k.endswith("probs")})
    (out_dir / "predictions.json").write_text(json.dumps({"labels": labels, "prompts": prompts, "rows": rows},
                                                         indent=2))
    if rows:
        print(f"objects {len(rows)}  mean X-CLIP time {np.mean([r['xclip_seconds'] for r in rows]):.2f}s  "
              f"mean CLIP-avg time {np.mean([r['clip_seconds'] for r in rows]):.2f}s")
    print("STAGE 8 DONE")


if __name__ == "__main__":
    main()
