"""Ingest TAO-EC_results.zip downloaded from the Colab notebook.

  python scripts/ingest_colab.py  [path/to/TAO-EC_results.zip]      (default: Desktop)
Unzips to outputs/colab/, prints every metrics block found, writes outputs/colab/summary.json (rows for the slide
table), copies the v2 event-miniset results so make_slides.py uses them, and re-encodes the Colab demo videos to the
Desktop with the bundled ffmpeg.
"""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
zip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.path.expanduser("~/Desktop")) / "TAO-EC_results.zip"
dst = ROOT / "outputs" / "colab"
dst.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
    z.extractall(dst)
base = dst / "TAO-EC" / "outputs"
print("unzipped to", dst)

rows, summary = [], {}
for mfile in sorted((base / "metrics" / "ped2").glob("*/metrics.json")):
    run = mfile.parent.name
    m = json.loads(mfile.read_text())
    p, o = m.get("pixel", {}), m.get("object", {})
    f = lambda d, k: (f"{d[k]:.1f}" if d.get(k) is not None else "-")
    label = {"gt_tau1.5_base_plus": "TAO-EC v1, GT-gated, 12 clips, Colab Base+",
             "none_tau1.5_base_plus": "TAO-EC v1, blind, 12 clips, Colab Base+",
             "none_tau1_base_plus": "TAO-EC v1, blind tau 1.0, 12 clips, Colab Base+",
             "gtmask_oracle_base_plus": "Oracle prompts, 12 clips, Colab Base+",
             "gt_tau1.5_base_plus_v2": "TAO-EC v2 tracker, 12 clips, Colab Base+"}.get(run, run)
    row = [label, f(p, "auroc"), f(p, "ap"), f(p, "f1"), f(o, "rbdc"), f(o, "tbdc")]
    rows.append(row)
    summary[run] = {"pixel": p, "object": o, "detection_score": m.get("detection_score")}
    print(f"{label:<48} AUROC {row[1]:>5} AP {row[2]:>5} F1 {row[3]:>5} | RBDC {row[4]:>5} TBDC {row[5]:>5}")
(dst / "summary.json").write_text(json.dumps({"rows": rows, "runs": summary}, indent=2))

sfile = base / "scores" / "ped2" / "metrics.json"
if sfile.exists():
    s = json.loads(sfile.read_text())
    for k, v in s.items():
        if isinstance(v, dict):
            print(f"frame AUC {k:<22} micro {v['micro_auc']:.2f} macro {v['macro_auc']:.2f}")

ev = base / "events" / "miniset_v2" / "results.json"
if not ev.exists():
    ev = base / "events" / "miniset" / "results.json"
if ev.exists():
    out = ROOT / "outputs" / "events" / "miniset_v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(ev.read_text())
    for png in ev.parent.glob("*.png"):
        (out / png.name).write_bytes(png.read_bytes())
    m = json.loads(ev.read_text())["metrics"]
    for k, v in m.items():
        print(f"events {k:<16} accuracy {100 * v['accuracy']:.1f}  macro-F1 {v['macro_f1']:.3f}")

pred = base / "events" / "ped2"
for pj in sorted(pred.glob("*/predictions.json")):
    d = json.loads(pj.read_text())
    labels = [r["xclip_label"] for r in d["rows"]]
    print(f"stage 8 {pj.parent.name}: {len(labels)} objects, labels {dict((l, labels.count(l)) for l in set(labels))}")

try:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    desk = Path(os.path.expanduser("~/Desktop"))
    for name in ("demo_fall", "demo_ped2"):
        src = base / name / "annotated.mp4"
        if src.exists():
            o = desk / f"TAO-EC_colab_{name}.mp4"
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(o)])
            print("video ->", o)
except Exception as e:  # noqa: BLE001
    print("video re-encode skipped:", e)
print("INGEST DONE - now: update docs/REPORT.md 5.2, then  python scripts/make_slides.py  and copy the pptx to the Desktop")
