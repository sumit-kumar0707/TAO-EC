"""Stage 9b: evaluate the zero-shot event classifier on the labelled mini-set (clip-level labels).

data/events/<class>/*.mp4 with class in {fall, fight, accident, normal_adl, normal}. Each video is scanned with
sliding windows (default 32 frames, stride 16, frames resized to 320 px wide); per-window X-CLIP probabilities are
averaged over the clip (and the max event probability is also recorded). Metrics: accuracy, per-class precision /
recall / F1, confusion matrix (png + json). The CLIP frame-average baseline is evaluated the same way.
This measures the CLASSIFIER on whole clips (the supervision these datasets provide); the per-object evaluation
lives in Stage 8 / the demo, because these datasets have no boxes or masks.
Run:  .venv\\Scripts\\python scripts\\stage9_eval_events.py [--window 32] [--stride 16] [--max-windows 12]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import DATA, OUTPUTS  # noqa: E402
from tao_ec.events import PROMPTS_EVENTS, ClipFrameAverage, XClipZeroShot, class_probs, prompt_lists  # noqa: E402

CLASS_MAP = {"fall": "fall", "fight": "fight", "accident": "accident", "normal_adl": "normal", "normal": "normal"}


def read_frames(path, width=320, max_frames=2000):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] > width:
            f = cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])))
        frames.append(f[..., ::-1].copy())
    cap.release()
    return frames


def windows(n, size, stride, max_windows):
    starts = list(range(0, max(1, n - size + 1), stride))
    if len(starts) > max_windows:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).round().astype(int)]
    return [(s, min(n, s + size)) for s in starts]


def plot_confusion(cm, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=12)
    ap.add_argument("--xclip", default="microsoft/xclip-base-patch32")
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    labels, prompts, owner = prompt_lists(PROMPTS_EVENTS)
    videos = []
    for d in sorted((DATA / "events").iterdir()):
        if d.is_dir() and d.name in CLASS_MAP:
            videos += [(CLASS_MAP[d.name], p) for p in sorted(d.glob("*.mp4"))]
    print(f"{len(videos)} videos; classes: {sorted({c for c, _ in videos})}; prompts: {prompts}")
    models = {"xclip": XClipZeroShot(args.xclip), "clip_avg": ClipFrameAverage()}
    out = OUTPUTS / "events" / ("miniset_v2" if args.tag == "v2" else "miniset")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for true, path in videos:
        frames = read_frames(path)
        wins = windows(len(frames), args.window, args.stride, args.max_windows)
        row = {"video": path.name, "true": true, "frames": len(frames), "windows": len(wins)}
        for name, model in models.items():
            t0 = time.time()
            probs = np.stack([class_probs(model(frames[s:e], prompts), owner, len(labels)) for s, e in wins])
            mean_p, max_p = probs.mean(0), probs.max(0)
            row[f"{name}_pred"] = labels[int(mean_p.argmax())]
            row[f"{name}_conf"] = float(mean_p.max())
            row[f"{name}_pred_max"] = labels[int(max_p.argmax())]
            row[f"{name}_probs_mean"] = [float(v) for v in mean_p]
            row[f"{name}_seconds"] = time.time() - t0
        rows.append(row)
        print(f"{true:<9} {path.name:<32} X-CLIP {row['xclip_pred']:<9} {row['xclip_conf']:.2f} | "
              f"CLIP-avg {row['clip_avg_pred']:<9} {row['clip_avg_conf']:.2f}   ({row['frames']} frames)")

    metrics = {}
    y_true = [r["true"] for r in rows]
    for name in models:
        for agg in ("pred", "pred_max"):
            y_pred = [r[f"{name}_{agg}"] for r in rows]
            p, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            key = f"{name}_{'mean' if agg == 'pred' else 'max'}"
            metrics[key] = {"accuracy": accuracy_score(y_true, y_pred),
                            "per_class": {l: {"precision": float(p[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                              "support": int(sup[i])} for i, l in enumerate(labels)},
                            "macro_f1": float(np.mean(f1)), "confusion": cm.tolist()}
            plot_confusion(cm, labels, key, out / f"confusion_{key}.png")
            print(f"{key:<16} accuracy {metrics[key]['accuracy']:.3f}  macro-F1 {metrics[key]['macro_f1']:.3f}")
    (out / "results.json").write_text(json.dumps({"labels": labels, "prompts": prompts, "rows": rows,
                                                 "metrics": metrics}, indent=2))
    print("STAGE 9b DONE")


if __name__ == "__main__":
    main()
