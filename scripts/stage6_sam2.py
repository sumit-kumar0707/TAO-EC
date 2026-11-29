"""Stage 6: robust filtering + SAM2 segmentation/tracking on Ped2 test clips (CPU).

Reads  outputs/anomalous_boxes/ped2/<run>/video_segment_<n>/video_segment_<n>_data.pkl   (Stage 5)
Writes outputs/sam2/ped2/<run>_<model>/clip_<nn>.npz   (per frame, per object mask logits, float16)
       outputs/sam2/ped2/<run>_<model>/info.json       (objects, prompts, seconds per clip)
Run:   .venv\\Scripts\\python scripts\\stage6_sam2.py --run gt_tau1.5 --model tiny [--clips 1,2] [--threads 12]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import CHECKPOINTS, OUTPUTS, PED2  # noqa: E402
from tao_ec.sam2_track import load_predictor, track_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="gt_tau1.5", help="Stage 5 output folder name")
    ap.add_argument("--model", default="tiny", choices=["tiny", "small", "base_plus", "large"])
    ap.add_argument("--clips", default="", help="comma list of clip numbers (1-based); default all")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--interval", type=int, default=5)
    ap.add_argument("--image-size", type=int, default=1024, help="SAM2 input size; 512 is ~4x cheaper on CPU")
    ap.add_argument("--tag", default="", help="suffix for the output folder name")
    ap.add_argument("--no-reuse", action="store_true", help="disable long-memory id reuse (original Alg. 1)")
    ap.add_argument("--no-bidir", action="store_true", help="disable backward propagation (original)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    in_root = OUTPUTS / "anomalous_boxes" / "ped2" / args.run
    size_tag = "" if args.image_size == 1024 else f"_{args.image_size}"
    out_root = OUTPUTS / "sam2" / "ped2" / f"{args.run}_{args.model}{size_tag}{args.tag}"
    out_root.mkdir(parents=True, exist_ok=True)
    test_len = np.load(PED2 / "test_clip_lengths.npy")
    clips = [int(c) for c in args.clips.split(",")] if args.clips else list(range(1, len(test_len) + 1))

    predictor = load_predictor(args.model, CHECKPOINTS, image_size=args.image_size)
    info_path = out_root / "info.json"
    info_all = json.loads(info_path.read_text()) if info_path.exists() else {}
    for c in clips:
        out_file = out_root / f"clip_{c:02d}.npz"
        if out_file.exists():
            print(f"clip {c:02d}: exists, skipping")
            continue
        with open(in_root / f"video_segment_{c}" / f"video_segment_{c}_data.pkl", "rb") as f:
            box_data = pickle.load(f)
        print(f"clip {c:02d}: {len(box_data)} prompt frames")
        segments, info = track_clip(predictor, PED2 / "testing" / "frames" / f"{c:02d}", box_data,
                                    k=args.k, m=args.m, frame_interval=args.interval,
                                    reuse_ids=not args.no_reuse, bidirectional=not args.no_bidir)
        arrays = {f"f{fi}_o{oid}": logits for fi, objs in segments.items() for oid, logits in objs.items()}
        np.savez_compressed(out_file, **arrays)
        info_all[str(c)] = info
        info_path.write_text(json.dumps(info_all, indent=2))
    total = sum(v["seconds"] for v in info_all.values())
    frames = sum(v["n_frames"] for v in info_all.values())
    print(f"done {len(info_all)} clips, {frames} frames, {total:.0f}s total ({frames / max(total, 1e-9):.2f} FPS)")
    print("STAGE 6 DONE")


if __name__ == "__main__":
    main()
