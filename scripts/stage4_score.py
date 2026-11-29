"""Stage 4: score calibration + frame-level anomaly scoring on Ped2 (CPU, no training), on whatever clips Stage 3
has produced (or an explicit subset).

Reads  outputs/features/ped2/{train,test}/clip_<nn>.pkl (+ pose.npy)          (Stage 3)
Writes outputs/scores/ped2/train_{deep,pose}_scores.npy, test_object_scores.pkl, test_frame_scores_*.npy, metrics.json
Run:   .venv\\Scripts\\python scripts\\stage4_score.py [--train-clips 1,2,3,4] [--test-clips 1,2,3,4] [--sigma 3]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS, PED2  # noqa: E402
from tao_ec.scoring import AttributeScorer, calibration_scores, gaussian_video, macro_auc  # noqa: E402


def load_split(split, clips_arg):
    feat = OUTPUTS / "features" / "ped2" / split
    avail = sorted(int(p.stem.split("_")[1]) for p in feat.glob("clip_*.pkl"))
    clips = [int(c) for c in clips_arg.split(",")] if clips_arg else avail
    missing = [c for c in clips if c not in avail]
    assert not missing, f"{split}: Stage 3 output missing for clips {missing}"
    lengths = np.load(PED2 / f"{split}_clip_lengths.npy")
    offsets = np.concatenate([[0], lengths[:-1]])
    pose_all = np.load(feat / "pose.npy", allow_pickle=True) if (feat / "pose.npy").exists() else None
    vel, deep, pose, local_lengths, global_idx = [], [], [], [], []
    for c in clips:
        with open(feat / f"clip_{c:02d}.pkl", "rb") as f:
            d = pickle.load(f)
        vel += d["velocity"]
        deep += d["deep"]
        n = d["n_frames"]
        assert n == lengths[c - 1] - offsets[c - 1]
        rng = range(offsets[c - 1], offsets[c - 1] + n)
        global_idx += list(rng)
        if pose_all is not None:
            pose += [pose_all[i] for i in rng]
        local_lengths.append(len(vel))
    return {"clips": clips, "velocity": np.array(vel, dtype=object), "deep": np.array(deep, dtype=object),
            "pose": np.array(pose, dtype=object) if pose_all is not None else None,
            "lengths": np.array(local_lengths), "global_idx": np.array(global_idx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-clips", default="")
    ap.add_argument("--test-clips", default="")
    ap.add_argument("--sigma", type=int, default=3)
    ap.add_argument("--no-pose", action="store_true")
    args = ap.parse_args()

    tr = load_split("train", args.train_clips)
    te = load_split("test", args.test_clips)
    use_pose = (not args.no_pose) and tr["pose"] is not None and te["pose"] is not None
    gt_all = np.load(PED2 / "test_frame_gt.npy")
    gt = gt_all[te["global_idx"]]
    out = OUTPUTS / "scores" / "ped2"
    out.mkdir(parents=True, exist_ok=True)
    print(f"train clips {tr['clips']} ({len(tr['velocity'])} frames), test clips {te['clips']} "
          f"({len(te['velocity'])} frames, {int(gt.sum())} GT anomalous), pose={use_pose}")

    print("calibration: leave-one-video-out kNN on training features ...")
    tr_deep_scores = calibration_scores(tr["deep"], tr["lengths"])
    np.save(out / "train_deep_scores.npy", tr_deep_scores)
    tr_pose_scores = None
    if use_pose:
        tr_pose_scores = calibration_scores(tr["pose"], tr["lengths"])
        np.save(out / "train_pose_scores.npy", tr_pose_scores)
    scorer = AttributeScorer("ped2").fit(tr["velocity"], tr["deep"], tr["pose"] if use_pose else None,
                                         tr_deep_scores, tr_pose_scores)

    terms = {"velocity": [], "deep": [], "pose": []}
    per_frame = []
    for i in tqdm(range(len(te["velocity"])), desc="scoring test frames"):
        raw = scorer.object_scores(te["velocity"][i], te["deep"][i], te["pose"][i] if use_pose else None)
        norm = scorer.normalise(raw)
        per_frame.append({"raw": raw, "norm": norm})
        terms["velocity"].append(norm["velocity"].max() if len(norm["velocity"]) else 0.0)
        terms["deep"].append(norm["deep"].max() if len(norm["deep"]) else 0.0)
        if use_pose:
            terms["pose"].append(norm["pose"].max() if len(norm["pose"]) else
                                 (0.0 - scorer.min_pose) / (scorer.max_pose - scorer.min_pose))
    with open(out / "test_object_scores.pkl", "wb") as f:
        pickle.dump({"per_frame": per_frame, "use_pose": use_pose, "test_clips": te["clips"],
                     "clip_lengths": te["lengths"].tolist(), "global_idx": te["global_idx"].tolist(),
                     "train_clips": tr["clips"]}, f)

    combos = {"velocity+deep": np.array(terms["velocity"]) + np.array(terms["deep"])}
    if use_pose:
        combos["velocity+pose+deep"] = combos["velocity+deep"] + np.array(terms["pose"])
    metrics = {"train_clips": tr["clips"], "test_clips": te["clips"]}
    for name, s in combos.items():
        sm = gaussian_video(s, te["lengths"], sigma=args.sigma)
        metrics[name] = {"micro_auc": 100 * roc_auc_score(gt, sm), "macro_auc": 100 * macro_auc(sm, gt, te["lengths"])}
        np.save(out / f"test_frame_scores_{name.replace('+', '_')}.npy", sm)
        print(f"{name:<20} micro AUC {metrics[name]['micro_auc']:.2f}   macro AUC {metrics[name]['macro_auc']:.2f}")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("reference (AI-VAD, FlowNet2 + AlphaPose, all 12 clips): ~99.1 frame AUC")
    print("STAGE 4 DONE")


if __name__ == "__main__":
    main()
