"""Stage 5: anomalous-box extraction on the Ped2 test clips scored in Stage 4 (paper Sec. 3.1, Eq. 3: s_i > tau).

Per-object score s_i = normalised velocity score + normalised CLIP score (the released getbox_ped2.py uses the same
two terms; pose is not used for boxes). Normalisation uses the training score ranges (as evaluate.py), so the paper
value tau = 1.5 is meaningful here. Overlapping anomalous boxes in a frame are merged (as in getbox_ped2.py).

Modes
  --gate gt    : only frames whose frame-level ground truth is anomalous (this is what the released code does)
  --gate none  : every frame (blind mode, what a real deployment must do)
Writes outputs/anomalous_boxes/ped2/<gate>_tau<tau>/video_segment_<n>/video_segment_<n>_data.pkl
       {relative_frame_index: [((x1,y1,x2,y2), score), ...]}   <- exactly what robust_filtering.py reads
Run:   .venv\\Scripts\\python scripts\\stage5_anomalous_boxes.py --tau 1.5 --gate gt
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2  # noqa: E402


def boxes_overlap(a, b):
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def merge_overlapping(boxes, scores):
    """Union overlapping boxes; merged score = mean of the members (getbox_ped2.py behaviour)."""
    items = [([float(v) for v in b], [float(s)]) for b, s in zip(boxes, scores)]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if boxes_overlap(items[i][0], items[j][0]):
                    a, b = items[i][0], items[j][0]
                    items[i] = ([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
                                items[i][1] + items[j][1])
                    items.pop(j)
                    changed = True
                    break
            if changed:
                break
    return [(tuple(b), float(np.mean(s))) for b, s in items]


def nms_overlapping(boxes, scores):
    """Keep the highest-scoring box of every overlapping group (alternative to union merging)."""
    order = np.argsort(-np.asarray(scores))
    kept = []
    for i in order:
        b = [float(v) for v in boxes[i]]
        if all(not boxes_overlap(b, kb) for kb, _ in kept):
            kept.append((tuple(b), float(scores[i])))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--gate", choices=["gt", "none"], default="gt")
    ap.add_argument("--overlays", type=int, default=3, help="overlay images per clip")
    ap.add_argument("--merge", choices=["union", "nms"], default="union",
                    help="union = merge overlapping boxes (released code); nms = keep the highest-scoring one")
    args = ap.parse_args()

    with open(OUTPUTS / "scores" / "ped2" / "test_object_scores.pkl", "rb") as f:
        S = pickle.load(f)
    scores, clips, lengths, gidx = S["per_frame"], S["test_clips"], S["clip_lengths"], np.array(S["global_idx"])
    all_boxes = np.load(PED2 / "ped2_bboxes_test.npy", allow_pickle=True)
    gt_all = np.load(PED2 / "test_frame_gt.npy")

    out_root = OUTPUTS / "anomalous_boxes" / "ped2" / (f"{args.gate}_tau{args.tau:g}" + ("_nms" if args.merge == "nms" else ""))
    n_frames_with_boxes = n_boxes = 0
    prev = 0
    for seg, cur in zip(clips, lengths):
        seg_dir = out_root / f"video_segment_{seg}"
        seg_dir.mkdir(parents=True, exist_ok=True)
        data, written, n_gt = {}, 0, 0
        for li in range(prev, cur):
            rel, g = li - prev, gidx[li]
            n_gt += int(gt_all[g])
            if args.gate == "gt" and gt_all[g] != 1:
                continue
            norm = scores[li]["norm"]
            boxes = all_boxes[g]
            if len(boxes) == 0 or len(norm["velocity"]) != len(boxes):
                continue
            total = norm["velocity"] + norm["deep"]
            keep = np.where(total > args.tau)[0]
            if len(keep) == 0:
                continue
            merged = (merge_overlapping(boxes[keep], total[keep]) if args.merge == "union"
                      else nms_overlapping(boxes[keep], total[keep]))
            data[rel] = merged
            n_frames_with_boxes += 1
            n_boxes += len(merged)
            if written < args.overlays:
                img = cv2.imread(str(PED2 / "testing" / "frames" / f"{seg:02d}" / f"{rel}.jpg"))
                for (x1, y1, x2, y2), s in merged:
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
                    cv2.putText(img, f"{s:.2f}", (int(x1), max(10, int(y1) - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.35, (0, 0, 255), 1)
                cv2.imwrite(str(seg_dir / f"anomalous_frame_{rel + 1}.png"), img)
                written += 1
        with open(seg_dir / f"video_segment_{seg}_data.pkl", "wb") as f:
            pickle.dump(data, f)
        print(f"clip {seg:02d}: {len(data):4d} frames with anomalous boxes (GT anomalous frames: {n_gt}/{cur - prev})")
        prev = cur
    print(f"total frames with boxes {n_frames_with_boxes}, boxes {n_boxes}, tau={args.tau}, gate={args.gate}")
    print(f"saved under {out_root}\nSTAGE 5 DONE")


if __name__ == "__main__":
    main()
