"""TAO-EC end-to-end demo: any video in -> anomalous objects (boxes, SAM2 masks, track ids), zero-shot event label +
confidence per object, timing / FPS, and an annotated output video. CPU-only, inference-only.

Normal-behaviour reference: TAO's scorer needs features of NORMAL footage from the same camera. Give one with
--normal <video> (recommended), otherwise the first --calib-fraction of the input video is assumed normal.
Run:  .venv\\Scripts\\python scripts\\demo.py --video my.mp4 --out outputs/demo_my [--normal normal.mp4]
      [--prompts events|ped2] [--flow dis|raft] [--sam2 tiny] [--tau 1.5] [--width 640] [--max-frames 600]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import CHECKPOINTS  # noqa: E402
from tao_ec.boxes import TorchvisionPredictor, boxes_for_frame  # noqa: E402
from tao_ec.features import ClipEncoder, deep_features, make_flow, velocity_features  # noqa: E402
from tao_ec.scoring import AttributeScorer, calibration_scores  # noqa: E402
from tao_ec.sam2_track import load_predictor, track_clip  # noqa: E402
from tao_ec.export import transcode_h264, write_h264_from_frames, write_overlays  # noqa: E402
from tao_ec.events import PROMPTS_EVENTS, PROMPTS_PED2, XClipZeroShot, class_probs, crop_with_context, prompt_lists  # noqa: E402
from scripts.stage5_anomalous_boxes import merge_overlapping  # noqa: E402

COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 200, 0)]


def extract_frames(video, out_dir, width, max_frames):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        if width and frame.shape[1] > width:
            h = int(frame.shape[0] * width / frame.shape[1])
            frame = cv2.resize(frame, (width, h))
        cv2.imwrite(str(out_dir / f"{i}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        i += 1
    cap.release()
    return i, fps


def per_frame_features(frames_dir, n, predictor, flow_fn, clip_enc, dataset_cfg, desc):
    boxes, vel, deep, prev = [], [], [], None
    t0 = time.time()
    for i in range(n):
        cur = cv2.imread(str(frames_dir / f"{i}.jpg"))
        if i == 0:
            prev = cur
        b, _ = boxes_for_frame(prev, cur, predictor, dataset_cfg)
        flow = flow_fn(prev, cur)
        boxes.append(b)
        vel.append(velocity_features(flow, b, bins=1))
        deep.append(deep_features(clip_enc, cur, b))
        prev = cur
        if i % 25 == 0:
            print(f"  {desc}: frame {i}/{n}  ({(time.time() - t0) / (i + 1):.2f} s/frame)", flush=True)
    return boxes, np.array(vel, dtype=object), np.array(deep, dtype=object), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--normal", default="", help="video of normal behaviour from the same camera")
    ap.add_argument("--calib-fraction", type=float, default=0.3)
    ap.add_argument("--prompts", choices=["events", "ped2"], default="events")
    ap.add_argument("--flow", choices=["dis", "raft"], default="dis")
    ap.add_argument("--sam2", default="tiny")
    ap.add_argument("--sam2-size", type=int, default=1024, help="SAM2 input size; 512 is ~4x cheaper on CPU")
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--dataset-cfg", default="generic")
    ap.add_argument("--context", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    T0 = time.time()

    # 1. frames
    frames_dir = out / "frames"
    n, fps = extract_frames(args.video, frames_dir, args.width, args.max_frames)
    sample = cv2.imread(str(frames_dir / "0.jpg"))
    H, W = sample.shape[:2]
    print(f"input: {n} frames @ {fps:.1f} fps, {W}x{H}")
    if args.normal:
        normal_dir = out / "frames_normal"
        n_norm, _ = extract_frames(args.normal, normal_dir, args.width, args.max_frames)
    else:
        normal_dir, n_norm = frames_dir, max(10, int(n * args.calib_fraction))
        print(f"no --normal video: assuming the first {n_norm} frames are normal (calibration period)")

    # 2. boxes + features (normal reference, then the input video)
    predictor = TorchvisionPredictor(0.5)
    flow_fn = make_flow(args.flow)
    clip_enc = ClipEncoder()
    _, vel_n, deep_n, t_norm = per_frame_features(normal_dir, n_norm, predictor, flow_fn, clip_enc,
                                                  args.dataset_cfg, "normal ref")
    boxes, vel, deep, t_feat = per_frame_features(frames_dir, n, predictor, flow_fn, clip_enc,
                                                  args.dataset_cfg, "input")
    timing["features_normal_s"], timing["features_input_s"] = t_norm, t_feat

    # 3. scoring (fit on normal: GMM + kNN; leave-one-chunk-out calibration over 4 chunks)
    t0 = time.time()
    chunks = np.linspace(0, n_norm, num=5).astype(int)[1:]
    deep_cal = calibration_scores(deep_n, chunks)
    scorer = AttributeScorer("ped2").fit(vel_n, deep_n, None, deep_cal, None)
    anomalous = {}
    for i in range(n):
        if len(boxes[i]) == 0:
            continue
        norm = scorer.normalise(scorer.object_scores(vel[i], deep[i]))
        total = norm["velocity"] + norm["deep"]
        keep = np.where(total > args.tau)[0]
        if len(keep):
            anomalous[i] = merge_overlapping(boxes[i][keep], total[keep])
    timing["scoring_s"] = time.time() - t0
    print(f"anomalous boxes in {len(anomalous)}/{n} frames (tau={args.tau})")

    # 4. robust filtering + SAM2
    sam = load_predictor(args.sam2, CHECKPOINTS, image_size=args.sam2_size)
    segs, info = track_clip(sam, frames_dir, anomalous)
    timing["sam2_s"] = info["seconds"]

    # 5. per-object clips -> zero-shot event classification
    labels, prompts, owner = prompt_lists(PROMPTS_EVENTS if args.prompts == "events" else PROMPTS_PED2)
    xclip = XClipZeroShot()
    tracks = {}
    for fi in sorted(segs):
        for oid, logits in segs[fi].items():
            ys, xs = np.where(logits > 0)
            if len(xs) >= 20:
                tracks.setdefault(oid, []).append((fi, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
    t0 = time.time()
    events = {}
    for oid, tr in tracks.items():
        crops = [crop_with_context(cv2.imread(str(frames_dir / f"{fi}.jpg")), b, args.context) for fi, b in tr]
        p = class_probs(xclip(crops, prompts), owner, len(labels))
        events[oid] = {"label": labels[int(p.argmax())], "confidence": float(p.max()),
                       "probs": dict(zip(labels, [float(v) for v in p])),
                       "first_frame": tr[0][0], "last_frame": tr[-1][0], "frames": len(tr)}
        print(f"object {oid}: {events[oid]['label']} ({events[oid]['confidence']:.2f}), frames {tr[0][0]}-{tr[-1][0]}")
    timing["events_s"] = time.time() - t0

    # 6. annotated video
    t0 = time.time()
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(n):
        img = cv2.imread(str(frames_dir / f"{i}.jpg"))
        for oid, logits in segs.get(i, {}).items():
            col = COLORS[oid % len(COLORS)]
            m = logits > 0
            if m.any():
                img[m] = (0.55 * img[m] + 0.45 * np.array(col)).astype(np.uint8)
                ys, xs = np.where(m)
                cv2.rectangle(img, (xs.min(), ys.min()), (xs.max(), ys.max()), col, 1)
                ev = events.get(oid)
                txt = f"id {oid}: {ev['label']} {ev['confidence']:.2f}" if ev else f"id {oid}"
                cv2.putText(img, txt, (int(xs.min()), max(12, int(ys.min()) - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {i}  anomaly: {'YES' if segs.get(i) else 'no'}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(img)
    writer.release()
    # web-dashboard exports: real per-frame boxes + mask polygons, and H.264 copies browsers can play
    try:
        write_overlays(segs, events, out / "overlays.json", fps, (W, H))
        write_h264_from_frames(frames_dir, fps, out / "input_h264.mp4")
        transcode_h264(out / "annotated.mp4", out / "annotated_h264.mp4")
    except Exception as e:  # never fail the demo because of the optional exports
        print(f"export warning: {e}")
    timing["render_s"] = time.time() - t0
    timing["total_s"] = time.time() - T0
    timing["pipeline_fps"] = n / (timing["total_s"] - timing["features_normal_s"])

    result = {"video": args.video, "frames": n, "fps": fps, "size": [W, H], "tau": args.tau, "normal": args.normal, "prompts": prompts, "labels": labels,
              "anomalous_frames": sorted(anomalous), "objects": events, "sam2": {k: v for k, v in info.items()},
              "timing": timing, "cuda": torch.cuda.is_available()}
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(timing, indent=2))
    print(f"annotated video: {out / 'annotated.mp4'}\nDEMO DONE")


if __name__ == "__main__":
    main()
