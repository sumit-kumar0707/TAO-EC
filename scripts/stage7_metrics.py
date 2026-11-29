"""Stage 7: pixel-level (AUROC / AP / PR-AUC / F1) and object-level (RBDC / TBDC) metrics on Ped2.

Pixel level follows TAO/Benchmark_Metrics/pixel_level/pixle_level_evaluate.py exactly: per frame, the prediction map is
the max over object mask logits divided by its max; metrics are averaged over frames whose GT mask is non-empty
(normal frames are NOT scored at pixel level, as in the original); F1 uses map > 0.5. Note their "AUPRO" is the area
under the precision-recall curve, not the per-region-overlap AUPRO; we keep their name but say so in the report.
Object level reuses the authors' compute_tbdc_rbdc.py unmodified (run as a subprocess with a headless backend);
GT tracks are built here from the Ped2 pixel masks (connected components linked by IoU).
Run:  .venv\\Scripts\\python scripts\\stage7_metrics.py --run gt_tau1.5_tiny
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import auc, average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2, TAO_REPO  # noqa: E402
from tao_ec.sam2_track import calculate_iou, plan_prompts  # noqa: E402
import pickle  # noqa: E402


def load_clip(npz_path):
    segs = {}
    if not npz_path.exists():
        return segs
    with np.load(npz_path) as z:
        for key in z.files:
            fi, oid = re.match(r"f(\d+)_o(\d+)", key).groups()
            segs.setdefault(int(fi), {})[int(oid)] = z[key].astype(np.float32)
    return segs


def pixel_metrics(gt_mask, objs):
    if gt_mask.sum() == 0:
        return None
    if not objs:
        return 0.0, 0.0, 0.0, 0.0
    combined = np.max(np.stack(list(objs.values())), axis=0)
    pred = combined / combined.max() if combined.max() > 0 else combined
    if (pred > 0).sum() == 0:
        return 0.0, 0.0, 0.0, 0.0
    g, p = gt_mask.ravel(), pred.ravel()
    auroc = roc_auc_score(g, p)
    ap = average_precision_score(g, p)
    pr, rc, _ = precision_recall_curve(g, p)
    prauc = auc(rc, pr)
    f1 = f1_score(g, (p > 0.5).astype(np.uint8))
    return auroc, ap, prauc, f1


def gt_tracks_for_clip(mask_dir, iou_link=0.3):
    """Connected components per frame -> boxes; greedy IoU linking across consecutive frames -> track ids."""
    frames = sorted(mask_dir.glob("*.png"), key=lambda p: int(p.stem))
    tracks, active = [], {}        # active: track_id -> last box
    for f in frames:
        fi = int(f.stem)
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        n, _, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
        boxes = [(x, y, x + w - 1, y + h - 1) for x, y, w, h, a in stats[1:] if a >= 20]
        new_active = {}
        for b in boxes:
            best, best_iou = None, iou_link
            for tid, last in active.items():
                i = calculate_iou(b, last)
                if i > best_iou and tid not in new_active:
                    best, best_iou = tid, i
            if best is None:
                best = len(tracks)
                tracks.append([])
            tracks[best].append((fi + 1, *b))
            new_active[best] = b
        active = new_active
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Stage 6 output folder name, e.g. gt_tau1.5_tiny")
    ap.add_argument("--score", choices=["const", "logit"], default="const",
                    help="detection score written for RBDC/TBDC: const 1 (authors' protocol) or mean mask logit")
    ap.add_argument("--clips", default="", help="comma list of clip numbers to evaluate (default: all 12)")
    ap.add_argument("--drop-labels", default="",
                    help="comma list of Stage-8 labels whose tracks are rejected (e.g. walking,normal) - uses "
                         "outputs/events/ped2/<run>/predictions.json")
    ap.add_argument("--entry-filter", type=int, default=-1,
                    help="border margin in px: objects first prompted within it (entering the scene) keep no masks "
                         "before their first prompt frame; -1 = off")
    ap.add_argument("--prompts-run", default="", help="Stage-5 folder used for --entry-filter (default: derived)")
    ap.add_argument("--min-area", type=int, default=30, help="ignore masks smaller than this many pixels")
    ap.add_argument("--suffix", default="", help="metrics file name suffix, e.g. _final")
    ap.add_argument("--dedup-iou", type=float, default=0.5,
                    help="suppress boxes of different object ids in the same frame overlapping more than this (0 = off)")
    args = ap.parse_args()

    seg_root = OUTPUTS / "sam2" / "ped2" / args.run
    rejected = {}
    if args.drop_labels:
        pred = json.loads((OUTPUTS / "events" / "ped2" / args.run / "predictions.json").read_text())
        drop = set(args.drop_labels.split(","))
        for r in pred["rows"]:
            if r["xclip_label"] in drop:
                rejected.setdefault(r["clip"], set()).add(r["object"])
        print("rejected tracks by label:", {c: sorted(v) for c, v in rejected.items()})
    out_dir = OUTPUTS / "metrics" / "ped2" / args.run
    tracks_dir, anoms_dir = out_dir / "gt_tracks", out_dir / "detections"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    anoms_dir.mkdir(parents=True, exist_ok=True)
    for stale in list(tracks_dir.glob("*.txt")) + list(anoms_dir.glob("*.txt")):
        stale.unlink()                       # the authors' metric script reads every file in these folders
    test_len = np.load(PED2 / "test_clip_lengths.npy")
    n_clips = len(test_len)

    per_clip, agg = {}, {"auroc": [], "ap": [], "prauc": [], "f1": []}
    n_frames_total = 0
    clip_ids = [int(c) for c in args.clips.split(",")] if args.clips else list(range(1, n_clips + 1))
    for c in clip_ids:
        segs = load_clip(seg_root / f"clip_{c:02d}.npz")
        if args.entry_filter >= 0 and segs:
            base_run = args.prompts_run or re.split(r"_(tiny|small|base_plus|large)", args.run)[0]
            with open(OUTPUTS / "anomalous_boxes" / "ped2" / base_run / f"video_segment_{c}" /
                      f"video_segment_{c}_data.pkl", "rb") as fh:
                prompts, _ = plan_prompts(pickle.load(fh))
            first = {}
            for f0, oid, box in sorted(prompts):
                first.setdefault(oid, (f0, box))
            H, W = next(iter(next(iter(segs.values())).values())).shape
            mg = args.entry_filter
            entering = {oid for oid, (f0, (x1, y1, x2, y2)) in first.items()
                        if x1 <= mg or y1 <= mg or x2 >= W - 1 - mg or y2 >= H - 1 - mg}
            for fi in list(segs):
                for oid in list(segs[fi]):
                    if oid in entering and fi < first[oid][0]:
                        del segs[fi][oid]
        if args.min_area > 0:
            segs = {fi: {o: m for o, m in objs.items() if (m > 0).sum() >= args.min_area} for fi, objs in segs.items()}
        if c in rejected:
            segs = {fi: {o: m for o, m in objs.items() if o not in rejected[c]} for fi, objs in segs.items()}
        mask_dir = PED2 / "testing" / "gt_masks" / f"{c:02d}"
        n_frames = len(list(mask_dir.glob("*.png")))
        n_frames_total += n_frames
        vals = {"auroc": [], "ap": [], "prauc": [], "f1": []}
        det_lines = []
        for fi in tqdm(range(n_frames), desc=f"clip {c:02d}", leave=False, disable=not sys.stderr.isatty()):
            gt = (cv2.imread(str(mask_dir / f"{fi}.png"), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
            objs = segs.get(fi, {})
            r = pixel_metrics(gt, objs)
            if r is not None:
                for k, v in zip(vals, r):
                    vals[k].append(v)
            dets = []
            for oid, logits in objs.items():
                ys, xs = np.where(logits > 0)
                if len(xs):
                    score = 1.0 if args.score == "const" else float(logits[logits > 0].mean())
                    dets.append((score, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
            kept = []
            for score, box in sorted(dets, key=lambda d: -d[0]):          # duplicate-track suppression
                if args.dedup_iou <= 0 or all(calculate_iou(box, kb) <= args.dedup_iou for _, kb in kept):
                    kept.append((score, box))
            for score, (x1, y1, x2, y2) in kept:
                det_lines.append(f"{fi + 1},{x1},{y1},{x2},{y2},{score:.4f}")
        per_clip[c] = {k: float(np.mean(v)) if v else None for k, v in vals.items()}
        for k in agg:
            agg[k] += vals[k]
        (anoms_dir / f"{c:02d}.txt").write_text("\n".join(det_lines) + ("\n" if det_lines else ""))
        tracks = gt_tracks_for_clip(mask_dir)
        lines = [f"{tid},{fr},{x1},{y1},{x2},{y2}" for tid, tr in enumerate(tracks) for fr, x1, y1, x2, y2 in tr]
        (tracks_dir / f"{c:02d}.txt").write_text("\n".join(lines) + "\n")

    pixel = {k: 100 * float(np.mean(v)) for k, v in agg.items()}
    print("pixel-level (mean over GT-anomalous frames, %):", {k: round(v, 2) for k, v in pixel.items()})
    print("paper (TAO, Ped2): AUROC 75.11  AP 50.78  'AUPRO' 72.97  F1 64.12")

    # object level: run the authors' script unmodified, headless
    for f in anoms_dir.glob("*.txt"):        # np.loadtxt needs at least one row
        if f.stat().st_size == 0:
            f.write_text("1,0,0,0,0,0\n")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "run_tbdc_rbdc.py"),
           f"--tracks-path={tracks_dir}", f"--anomalies-path={anoms_dir}", f"--num-frames={n_frames_total}"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr[-2000:])
    obj = {}
    for key in ("tbdc", "rbdc"):
        mm = re.search(rf"{key} = ([0-9.]+)", res.stdout)
        obj[key] = 100 * float(mm.group(1)) if mm else None
    print("object-level (%):", obj, " paper: RBDC 83.6  TBDC 93.2")
    (out_dir / f"metrics{args.suffix}.json").write_text(json.dumps({"pixel": pixel, "object": obj, "per_clip": per_clip,
                                                      "detection_score": args.score, "dedup_iou": args.dedup_iou, "drop_labels": args.drop_labels, "entry_filter": args.entry_filter, "min_area": args.min_area}, indent=2))
    print("STAGE 7 DONE")


if __name__ == "__main__":
    main()
