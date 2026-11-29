"""TAO-EC results dashboard - FastAPI backend.

Run:  .venv\\Scripts\\python web\\server.py   ->  http://127.0.0.1:8000

The server never runs models itself: an analysis job launches `scripts/demo.py` as a subprocess (the unchanged
inference-only pipeline) and the API only reads the files that script writes (results.json, overlays.json, videos).
Finished runs under outputs/demo_* (local CPU and ingested Colab runs) are registered as read-only history records.
"""
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
WEB_OUT = OUT / "web"
JOBS = WEB_OUT / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
HIDDEN = WEB_OUT / "hidden.json"
PY = sys.executable
sys.path.insert(0, str(ROOT))
from tao_ec.export import transcode_h264, write_h264_from_frames  # noqa: E402

app = FastAPI(title="TAO-EC dashboard")

# ----------------------------------------------------------------------------------------------- known finished runs
KNOWN_RUNS = {
    "demo_fall_web": ("Fall clip 01 - UR Fall cam0 (CPU, overlay export)", "CPU (Ryzen 5 5625U)", "SAM2 Tiny @512, DIS flow"),
    "demo_fall02_web": ("Fall clip 02 - UR Fall cam0 (CPU, overlay export)", "CPU (Ryzen 5 5625U)", "SAM2 Tiny @512, DIS flow"),
    "demo_fall_rgb": ("Fall - UR Fall cam0 RGB (CPU)", "CPU (Ryzen 5 5625U)", "SAM2 Tiny @512, DIS flow"),
    "demo_fall": ("Fall - UR Fall cam0 RGB+depth (CPU)", "CPU (Ryzen 5 5625U)", "SAM2 Tiny @512, DIS flow"),
    "demo_ped2": ("UCSD Ped2 test clip 01 (CPU)", "CPU (Ryzen 5 5625U)", "SAM2 Tiny @512, ped2 prompts"),
    "colab_demo_fall": ("Fall - UR Fall cam0 (Colab T4)", "GPU (Colab Tesla T4)", "SAM2 Base+ @1024"),
    "colab_demo_ped2": ("UCSD Ped2 test clip 01 (Colab T4)", "GPU (Colab Tesla T4)", "SAM2 Base+ @1024, ped2 prompts"),
}
EVENT_NAMES = {"fall": "Person Falling", "fight": "Fighting", "accident": "Road Accident", "normal": "Normal Activity",
               "walking": "Normal Walking", "bicycle": "Cycling on Walkway", "skateboard": "Skateboarding on Walkway",
               "vehicle": "Vehicle on Walkway"}
NORMAL_LABELS = {"normal", "walking"}
UNCERTAIN_BELOW = 0.5
SCORE_NOTE = ("Zero-shot score: softmax over X-CLIP video-text similarities, summed over the prompts of each class. "
              "It is a relative similarity, not a calibrated probability.")


def read_json(p):
    return json.loads(Path(p).read_text())


def hidden_ids():
    return set(read_json(HIDDEN)) if HIDDEN.exists() else set()


def discover_runs():
    """outputs/demo_* and outputs/colab/TAO-EC/outputs/demo_* folders that hold a finished results.json."""
    found = {}
    for d in sorted(OUT.glob("demo_*")):
        if (d / "results.json").exists():
            found[d.name] = d
    for d in sorted((OUT / "colab" / "TAO-EC" / "outputs").glob("demo_*")):
        if (d / "results.json").exists():
            found["colab_" + d.name] = d
    return found


def video_fps(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    return fps


def ensure_media(out_dir, res):
    """Create the browser-playable copies once (H.264). Overlays exist only for runs made after the export change."""
    out_dir = Path(out_dir)
    try:
        if not (out_dir / "annotated_h264.mp4").exists() and (out_dir / "annotated.mp4").exists():
            transcode_h264(out_dir / "annotated.mp4", out_dir / "annotated_h264.mp4")
        if not (out_dir / "input_h264.mp4").exists():
            fps = res.get("fps") or video_fps(out_dir / "annotated.mp4") or 25.0
            if (out_dir / "frames" / "0.jpg").exists():
                write_h264_from_frames(out_dir / "frames", fps, out_dir / "input_h264.mp4")
            else:
                src = ROOT / res.get("video", "")
                if src.exists():
                    W, H = res["size"]
                    cmd = [sys.executable, "-c", "import sys;from tao_ec.export import ffmpeg_exe;import subprocess;"
                           f"subprocess.run([ffmpeg_exe(),'-y','-loglevel','error','-i',sys.argv[1],'-frames:v',"
                           f"'{res['frames']}','-vf','scale={W}:{H}','-c:v','libx264','-pix_fmt','yuv420p','-crf','20',"
                           "'-movflags','+faststart',sys.argv[2]],check=True)", str(src), str(out_dir / "input_h264.mp4")]
                    subprocess.run(cmd, check=True, cwd=ROOT)
    except Exception as e:  # media is optional; the record still shows numbers
        print("media warning:", out_dir, e)


def refresh_orphan(m):
    """A job started by a previous server process: its demo.py subprocess keeps running on its own, so follow it
    through its log file. Done when results.json appears; failed if the log went quiet for 15 min or has a traceback."""
    if m.get("status") != "running" or m["id"] in RUNNING:
        return m
    out_dir, log = Path(m["out_dir"]), JOBS / m["id"] / "log.txt"
    if (out_dir / "results.json").exists():
        m["status"], m["progress"], m["stage"] = "done", 1.0, "Done"
        ensure_media(out_dir, read_json(out_dir / "results.json"))
        (JOBS / m["id"] / "meta.json").write_text(json.dumps(m, indent=2))
        return m
    job = Job(m, [])
    job.parse()
    quiet = time.time() - log.stat().st_mtime if log.exists() else 1e9
    if job.error or quiet > 900:
        m["status"], m["error"] = "failed", job.error or "No progress for 15 minutes (the process was probably killed)."
        (JOBS / m["id"] / "meta.json").write_text(json.dumps(m, indent=2))
    else:
        m.update({"progress": round(job.progress, 3), "stage": job.stage,
                  "elapsed_s": round(time.time() - datetime.fromisoformat(m["created"]).timestamp(), 1)})
    return m


def register_existing():
    for rid, d in discover_runs().items():
        meta_p = JOBS / rid / "meta.json"
        if meta_p.exists():
            continue
        res = read_json(d / "results.json")
        name, device, note = KNOWN_RUNS.get(rid, (rid.replace("_", " "), "GPU" if res.get("cuda") else "CPU", ""))
        meta = {"id": rid, "name": name, "source": "imported", "status": "done", "device": device, "note": note,
                "created": datetime.fromtimestamp((d / "results.json").stat().st_mtime).isoformat(timespec="seconds"),
                "out_dir": str(d), "video": res.get("video", ""), "normal": res.get("normal", ""),
                "options": {"tau": res.get("tau"), "prompts": "ped2" if "walking" in res.get("labels", []) else "events"}}
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.write_text(json.dumps(meta, indent=2))


# ------------------------------------------------------------------------------------------------------ derived views
def fmt_t(frame, fps):
    s = frame / fps if fps else 0
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


def describe_event(ev):
    label, conf = ev["label"], float(ev["confidence"])
    if label in NORMAL_LABELS:
        kind, name = "normal", f"{EVENT_NAMES.get(label, label)} (rejected)"
    elif conf < UNCERTAIN_BELOW:
        kind, name = "uncertain", "Unknown / Uncertain Event"
    else:
        kind, name = "event", EVENT_NAMES.get(label, label)
    return kind, name


def build_timeline(res, fps):
    n, anom, objs, tau = res["frames"], res.get("anomalous_frames", []), res.get("objects", {}), res.get("tau")
    ev = []

    def add(frame, kind, text, obj=None):
        ev.append({"frame": int(frame), "t": round(frame / fps, 2) if fps else 0, "time": fmt_t(frame, fps),
                   "kind": kind, "text": text, "object": obj})

    if not anom or anom[0] > 0:
        add(0, "normal", "Normal activity")
    if anom:
        add(anom[0], "anomaly", f"Anomaly detected: attribute score above tau = {tau} ({len(anom)} flagged frames)")
    for oid, o in sorted(objs.items(), key=lambda kv: (kv[1]["first_frame"], int(kv[0]))):
        kind, name = describe_event(o)
        add(o["first_frame"], "track", f"Object {oid} tracked by SAM2", int(oid))
        add(o["first_frame"], "classify" if kind == "event" else kind,
            f"Object {oid} classified: {name} (score {o['confidence']:.2f})", int(oid))
    for oid, o in objs.items():
        add(o["last_frame"], "end", f"Object {oid} track ends ({o['frames']} frames)", int(oid))
    if anom and anom[-1] < n - 1:
        add(anom[-1] + 1, "normal", "No more anomalous frames")
    ev.sort(key=lambda e: e["frame"])
    return ev


def record_detail(meta):
    out_dir = Path(meta["out_dir"])
    det = dict(meta)
    if meta["status"] != "done" or not (out_dir / "results.json").exists():
        det["media"] = {}
        return det
    res = read_json(out_dir / "results.json")
    ensure_media(out_dir, res)
    fps = res.get("fps") or (video_fps(out_dir / "annotated_h264.mp4") if (out_dir / "annotated_h264.mp4").exists() else 25.0)
    overlays_p = out_dir / "overlays.json"
    overlays = read_json(overlays_p) if overlays_p.exists() else None
    objs = res.get("objects", {})
    tracks = []
    for oid, o in sorted(objs.items(), key=lambda kv: int(kv[0])):
        kind, name = describe_event(o)
        tr = {"id": int(oid), "label": o["label"], "display": name, "kind": kind, "confidence": o["confidence"],
              "probs": o.get("probs", {}), "first_frame": o["first_frame"], "last_frame": o["last_frame"],
              "frames": o["frames"], "start": fmt_t(o["first_frame"], fps), "end": fmt_t(o["last_frame"], fps),
              "duration_s": round((o["last_frame"] - o["first_frame"] + 1) / fps, 2) if fps else None,
              "mask_available": bool(overlays), "box_first": None, "box_last": None, "mean_area": None}
        if overlays:
            boxes = [(int(f), it) for f, items in overlays["frames"].items() for it in items if it["id"] == int(oid)]
            if boxes:
                boxes.sort()
                tr["box_first"], tr["box_last"] = boxes[0][1]["box"], boxes[-1][1]["box"]
                tr["mean_area"] = int(sum(it["area"] for _, it in boxes) / len(boxes))
        tracks.append(tr)
    det.update({
        "results": res, "fps": fps, "frames": res["frames"], "size": res["size"], "duration_s": round(res["frames"] / fps, 2),
        "anomalous_frames": res.get("anomalous_frames", []), "labels": res.get("labels", []), "prompts": res.get("prompts", []),
        "timing": res.get("timing", {}), "sam2": res.get("sam2", {}), "tracks": tracks, "timeline": build_timeline(res, fps),
        "score_note": SCORE_NOTE, "cuda": res.get("cuda", False),
        "media": {k: (out_dir / f).exists() for k, f in [("input", "input_h264.mp4"), ("annotated", "annotated_h264.mp4"),
                                                          ("overlays", "overlays.json"), ("preview", "preview_grid.jpg")]},
    })
    return det


def all_meta():
    register_existing()  # picks up runs that finished on disk since the server started (cheap glob)
    recs = []
    hid = hidden_ids()
    for p in sorted(JOBS.glob("*/meta.json")):
        m = read_json(p)
        if m["id"] in hid:
            continue
        if m["id"] in RUNNING:
            m.update(RUNNING[m["id"]].public())
        else:
            m = refresh_orphan(m)
        recs.append(m)
    recs.sort(key=lambda m: m.get("created", ""), reverse=True)
    return recs


def record_summary(meta):
    s = {k: meta.get(k) for k in ["id", "name", "source", "status", "device", "note", "created", "video", "normal", "options",
                                  "progress", "stage", "error"]}
    out_dir = Path(meta["out_dir"])
    if meta["status"] == "done" and (out_dir / "results.json").exists():
        res = read_json(out_dir / "results.json")
        objs = res.get("objects", {})
        kinds = [describe_event(o) for o in objs.values()]
        s.update({"frames": res["frames"], "n_anomalous_frames": len(res.get("anomalous_frames", [])),
                  "n_objects": len(objs), "events": [n for k, n in kinds if k == "event"],
                  "n_events": sum(k == "event" for k, _ in kinds), "total_s": res.get("timing", {}).get("total_s"),
                  "pipeline_fps": res.get("timing", {}).get("pipeline_fps"), "cuda": res.get("cuda", False),
                  "overlays": (out_dir / "overlays.json").exists(),
                  "mean_conf": (sum(o["confidence"] for o in objs.values()) / len(objs)) if objs else None})
    return s


# ------------------------------------------------------------------------------------------------------------- jobs
STAGE_RE = [
    (re.compile(r"normal ref: frame (\d+)/(\d+)"), "Normal reference: detector + flow + CLIP features", 0.0, 0.42),
    (re.compile(r"input: frame (\d+)/(\d+)"), "Input video: detector + flow + CLIP features", 0.42, 0.84),
    (re.compile(r"anomalous boxes in"), "Attribute scoring (GMM + kNN) and thresholding", 0.85, 0.86),
    (re.compile(r"objects \d+, prompts"), "SAM2 segmentation + tracking", 0.95, 0.95),
    (re.compile(r"^object \d+:"), "X-CLIP zero-shot event classification", 0.97, 0.97),
    (re.compile(r"annotated video:"), "Rendering + export", 0.99, 0.99),
]


class Job:
    def __init__(self, meta, cmd):
        self.meta, self.cmd = meta, cmd
        self.dir = JOBS / meta["id"]
        self.log = self.dir / "log.txt"
        self.proc = None
        self.started = time.time()
        self.progress, self.stage, self.error = 0.0, "Queued", None

    def start(self):
        self.proc = subprocess.Popen(self.cmd, cwd=ROOT, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        threading.Thread(target=self._wait, daemon=True).start()

    def _wait(self):
        code = self.proc.wait()
        self.parse()
        if code == 0 and (Path(self.meta["out_dir"]) / "results.json").exists():
            self.meta["status"], self.progress, self.stage = "done", 1.0, "Done"
            ensure_media(self.meta["out_dir"], read_json(Path(self.meta["out_dir"]) / "results.json"))
        else:
            self.meta["status"] = "failed"
            tail = self.log.read_text(errors="ignore").strip().splitlines()[-15:] if self.log.exists() else []
            self.error = "\n".join(tail) or f"exit code {code}"
            self.meta["error"] = self.error
        self.meta["finished"] = datetime.now().isoformat(timespec="seconds")
        self.meta["elapsed_s"] = round(time.time() - self.started, 1)
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        RUNNING.pop(self.meta["id"], None)

    def parse(self):
        if not self.log.exists():
            return
        text = self.log.read_text(errors="ignore")
        if "SAM2 segmentation" not in self.stage:
            pass
        for line in text.splitlines():
            for rx, name, lo, hi in STAGE_RE:
                m = rx.search(line)
                if m:
                    frac = int(m.group(1)) / max(1, int(m.group(2))) if m.groups() else 1.0
                    self.progress, self.stage = lo + (hi - lo) * frac, name
            if line.startswith("input:") and "frames @" in line:
                self.stage = "Frames extracted: " + line
        if "DEMO DONE" in text:
            self.progress = 1.0
        if "Traceback" in text:
            self.error = text[text.index("Traceback"):][-1500:]

    def public(self):
        self.parse()
        return {"status": self.meta["status"], "progress": round(self.progress, 3), "stage": self.stage,
                "elapsed_s": round(time.time() - self.started, 1), "error": self.error}


RUNNING = {}


def sample_videos():
    out = []
    for p in sorted(ROOT.glob("data/*.mp4")) + sorted(ROOT.glob("data/events/*.mp4")) + sorted(ROOT.glob("data/events/*/*.mp4")):
        out.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "name": p.name,
                    "group": p.parent.name if p.parent != ROOT / "data" else "ped2"})
    return out


# ------------------------------------------------------------------------------------------------------------- API
@app.get("/api/jobs")
def api_jobs():
    return [record_summary(m) for m in all_meta()]


@app.get("/api/jobs/{rid}")
def api_job(rid):
    p = JOBS / rid / "meta.json"
    if not p.exists() or rid in hidden_ids():
        raise HTTPException(404, "no such record")
    m = read_json(p)
    if rid in RUNNING:
        m.update(RUNNING[rid].public())
        m["log_tail"] = RUNNING[rid].log.read_text(errors="ignore")[-4000:] if RUNNING[rid].log.exists() else ""
    else:
        m = refresh_orphan(m)
        if (JOBS / rid / "log.txt").exists():
            m["log_tail"] = (JOBS / rid / "log.txt").read_text(errors="ignore")[-4000:]
    return record_detail(m)


@app.delete("/api/jobs/{rid}")
def api_delete(rid):
    p = JOBS / rid / "meta.json"
    if not p.exists():
        raise HTTPException(404, "no such record")
    if rid in RUNNING:
        raise HTTPException(409, "job is still running")
    m = read_json(p)
    if m["source"] == "upload":
        shutil.rmtree(JOBS / rid, ignore_errors=True)
    else:  # imported runs: hide the record, never delete the original pipeline outputs
        hid = hidden_ids() | {rid}
        HIDDEN.write_text(json.dumps(sorted(hid)))
    return {"ok": True}


@app.post("/api/jobs")
async def api_create(video: UploadFile = File(None), normal: UploadFile = File(None), sample: str = Form(""),
                     normal_sample: str = Form(""), name: str = Form(""), prompts: str = Form("events"),
                     tau: float = Form(1.5), sam2_size: int = Form(512), flow: str = Form("dis"),
                     width: int = Form(640), max_frames: int = Form(0)):
    rid = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
    jd = JOBS / rid
    (jd / "upload").mkdir(parents=True)
    if video is not None and video.filename:
        vpath = jd / "upload" / Path(video.filename).name
        vpath.write_bytes(await video.read())
    elif sample:
        vpath = ROOT / sample
        if not vpath.exists():
            raise HTTPException(400, "unknown sample video")
    else:
        raise HTTPException(400, "upload a video or choose a sample")
    npath = ""
    if normal is not None and normal.filename:
        npath = jd / "upload" / ("normal_" + Path(normal.filename).name)
        npath.write_bytes(await normal.read())
    elif normal_sample:
        npath = ROOT / normal_sample
    out_dir = jd / "run"
    cmd = [PY, "scripts/demo.py", "--video", str(vpath), "--out", str(out_dir), "--prompts", prompts, "--tau", str(tau),
           "--sam2", "tiny", "--sam2-size", str(sam2_size), "--flow", flow, "--width", str(width),
           "--max-frames", str(max_frames)]
    if npath:
        cmd += ["--normal", str(npath)]
    meta = {"id": rid, "name": name or Path(str(vpath)).name, "source": "upload", "status": "running",
            "device": "GPU" if _cuda() else "CPU (Ryzen 5 5625U)", "note": f"SAM2 Tiny @{sam2_size}, {flow} flow",
            "created": datetime.now().isoformat(timespec="seconds"), "out_dir": str(out_dir),
            "video": str(vpath.relative_to(ROOT)).replace("\\", "/") if str(vpath).startswith(str(ROOT)) else str(vpath),
            "normal": str(npath), "options": {"prompts": prompts, "tau": tau, "sam2_size": sam2_size, "flow": flow,
                                              "width": width, "max_frames": max_frames}, "cmd": " ".join(cmd)}
    (jd / "meta.json").write_text(json.dumps(meta, indent=2))
    job = Job(meta, cmd)
    RUNNING[rid] = job
    job.start()
    return record_summary({**meta, **job.public()})


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@app.get("/api/samples")
def api_samples():
    return sample_videos()


@app.get("/api/summary")
def api_summary():
    recs = [record_summary(m) for m in all_meta()]
    done = [r for r in recs if r["status"] == "done"]
    cats, events_by_cat = Counter(), Counter()
    confs = []
    for m in all_meta():
        if m["status"] != "done":
            continue
        res = read_json(Path(m["out_dir"]) / "results.json")
        for o in res.get("objects", {}).values():
            kind, name = describe_event(o)
            cats[name] += 1
            if kind == "event":
                events_by_cat[name] += 1
                confs.append(o["confidence"])
    times = [r["total_s"] for r in done if r.get("total_s")]
    return {
        "videos": len(done), "running": sum(r["status"] == "running" for r in recs),
        "objects": sum(r["n_objects"] for r in done), "events": sum(r["n_events"] for r in done),
        "most_frequent": events_by_cat.most_common(1)[0][0] if events_by_cat else None,
        "avg_total_s": sum(times) / len(times) if times else None,
        "avg_conf": sum(confs) / len(confs) if confs else None,
        "categories": cats, "events_by_category": events_by_cat,
        "per_video": [{"id": r["id"], "name": r["name"], "frames": r["frames"], "anomalous": r["n_anomalous_frames"],
                       "normal": r["frames"] - r["n_anomalous_frames"], "objects": r["n_objects"], "events": r["n_events"],
                       "total_s": r["total_s"], "device": r["device"], "created": r["created"]} for r in done],
        "score_note": SCORE_NOTE,
    }


def _metric_row(name, setting, path, prompts, clips):
    d = read_json(path)
    return {"name": name, "setting": setting, "prompts": prompts, "clips": clips,
            "auroc": d["pixel"]["auroc"], "ap": d["pixel"]["ap"], "f1": d["pixel"]["f1"],
            "rbdc": d["object"]["rbdc"], "tbdc": d["object"]["tbdc"], "score": d.get("detection_score", "const"),
            "source": str(Path(path).relative_to(ROOT)).replace("\\", "/")}


@app.get("/api/benchmarks")
def api_benchmarks():
    M, CM = OUT / "metrics" / "ped2", OUT / "colab" / "TAO-EC" / "outputs" / "metrics" / "ped2"
    rows = [{"name": "TAO paper (reported)", "setting": "FlowNet2 + Detectron2, SAM2 Base+ @1024", "prompts": "released scorer",
             "clips": "12", "auroc": None, "ap": None, "f1": None, "rbdc": 83.6, "tbdc": 93.2, "score": "-", "source": "Huang et al., CVPR 2025"}]
    spec = [
        ("Oracle prompts (GT masks -> SAM2)", "Colab T4, Base+ @1024", CM / "gtmask_oracle_base_plus" / "metrics.json", "oracle", "12"),
        ("TAO-EC v1 (Algorithm 1 as released)", "Colab T4, Base+ @1024", CM / "gt_tau1.5_base_plus" / "metrics.json", "tau 1.5", "12"),
        ("Oracle prompts (GT masks -> SAM2)", "CPU, Tiny @512", M / "gtmask_oracle_tiny_512" / "metrics.json", "oracle", "9"),
        ("v1: released tracker", "CPU, Tiny @512, logit scores", M / "gt_tau1.5_tiny_512" / "metrics.json", "tau 1.5", "1-4"),
        ("+ gap-scaled id reuse", "CPU, Tiny @512, logit scores", M / "gt_tau1.5_tiny_512_v2nobidir" / "metrics.json", "tau 1.5", "1-4"),
        ("+ backward propagation", "CPU, Tiny @512, logit scores", M / "gt_tau1.5_tiny_512_v2" / "metrics_plain.json", "tau 1.5", "1-4"),
        ("+ entry filter", "CPU, Tiny @512, logit scores", M / "gt_tau1.5_tiny_512_v2" / "metrics_entry.json", "tau 1.5", "1-4"),
        ("+ zero-shot label rejection (TAO-EC final)", "CPU, Tiny @512, logit scores", M / "gt_tau1.5_tiny_512_v2" / "metrics.json", "tau 1.5", "1-4"),
    ]
    for name, setting, path, prompts, clips in spec:
        if path.exists():
            rows.append(_metric_row(name, setting, path, prompts, clips))
    frame = [{"name": "AI-VAD paper (reported)", "clips": "12", "micro": 99.1, "macro": None}]
    for label, p in [("TAO-EC scorer, Colab (16 train / 12 test clips)", OUT / "colab" / "TAO-EC" / "outputs" / "scores" / "ped2" / "metrics.json"),
                     ("TAO-EC scorer, CPU (4 train / 4 test clips)", OUT / "scores" / "ped2" / "metrics.json")]:
        if p.exists():
            d = read_json(p)
            for key in ["velocity+deep", "velocity+pose+deep"]:
                if key in d:
                    frame.append({"name": f"{label}: {key}", "clips": f"{len(d['test_clips'])}", "micro": d[key]["micro_auc"], "macro": d[key]["macro_auc"]})
    events = None
    ev_p = OUT / "events" / "miniset_v2" / "results.json"
    if ev_p.exists():
        d = read_json(ev_p)
        events = {"labels": d["labels"], "n_clips": len(d["rows"]), "metrics": d["metrics"], "prompts": d["prompts"],
                  "images": {k: f"outputs/events/miniset_v2/confusion_{k}.png" for k in ["xclip_mean", "xclip_max", "clip_avg_mean", "clip_avg_max"]
                             if (OUT / "events" / "miniset_v2" / f"confusion_{k}.png").exists()},
                  "rows": [{"video": r["video"], "true": r["true"], "xclip": r["xclip_pred"], "xclip_conf": r["xclip_conf"],
                            "clip_avg": r["clip_avg_pred"], "clip_avg_conf": r["clip_avg_conf"], "frames": r["frames"]} for r in d["rows"]]}
    stage8 = []
    for label, p in [("CPU Tiny@512 v2, clips 1-4", OUT / "events" / "ped2" / "gt_tau1.5_tiny_512_v2" / "predictions.json"),
                     ("Colab Base+, 12 clips", CM.parent.parent / "events" / "ped2" / "gt_tau1.5_base_plus" / "predictions.json")]:
        if p.exists():
            d = read_json(p)
            stage8.append({"name": label, "counts": Counter(r["xclip_label"] for r in d["rows"]), "n": len(d["rows"]),
                           "labels": d["labels"], "mean_conf": sum(r["xclip_conf"] for r in d["rows"]) / max(1, len(d["rows"])),
                           "mean_seconds": sum(r["xclip_seconds"] for r in d["rows"]) / max(1, len(d["rows"]))})
    timings = [  # measured values, see docs/DEVLOG.md
        {"stage": "Mask R-CNN R50-FPN detector", "cpu": "3.0 s / frame", "gpu": "0.30 s / frame (with flow + CLIP)"},
        {"stage": "Optical flow RAFT-small / DIS", "cpu": "0.29 s / 0.008 s per frame", "gpu": "included above"},
        {"stage": "CLIP ViT-B/16 per crop", "cpu": "~0.2 s", "gpu": "0.15 s / frame (all crops)"},
        {"stage": "SAM2 Tiny @512 / @1024 (CPU), Base+ @1024 (T4)", "cpu": "3 s / 25 s per frame", "gpu": "1.18 FPS"},
        {"stage": "X-CLIP per object", "cpu": "0.5-0.9 s", "gpu": "0.07 s"},
        {"stage": "Fall demo end-to-end (160 + 150 frames)", "cpu": "2028 s (0.11 FPS)", "gpu": "142 s (1.4 FPS)"},
        {"stage": "Ped2 demo end-to-end (180 + 120 frames)", "cpu": "5723 s", "gpu": "475 s"},
    ]
    return {"ped2": rows, "frame_auc": frame, "events": events, "stage8": stage8, "timings": timings,
            "notes": ["Pixel AUROC / AP / F1 are computed over the ground-truth anomalous frames, as in the authors' code.",
                      "RBDC / TBDC use the authors' compute_tbdc_rbdc.py.",
                      "Benchmark values come from evaluation runs with ground truth; they are not computed from uploaded videos."]}


PIPELINE_STEPS = [
    {"title": "1. Input video", "img": "outputs/demo_fall_rgb/frames/110.jpg",
     "text": "Any CCTV-style clip plus a short normal-behaviour reference from the same camera. Frames are extracted with OpenCV.",
     "tag": "data"},
    {"title": "2. Object detection", "img": "outputs/stage2_overlays/test/01_0.jpg",
     "text": "Mask R-CNN R50-FPN (COCO weights, frozen) proposes boxes on every frame. Substitutes Detectron2 in the released code.",
     "tag": "TAO stage (reproduced)"},
    {"title": "3. Anomaly scoring (AI-VAD attributes)", "img": "outputs/stage5_overlay_grid.jpg",
     "text": "Per box: velocity histogram from optical flow + CLIP ViT-B/16 appearance feature. GMM and kNN distance to the normal reference give s_i; boxes with s_i > tau are anomalous. No training: only fitting on normal footage.",
     "tag": "TAO stage (reproduced)"},
    {"title": "4. Robust filtering (Algorithm 1)", "img": "outputs/viz_prompts_gt_tau1.5_clip02.jpg",
     "text": "A box must persist in at least m of k frames to become a SAM2 prompt; TAO-EC adds gap-scaled identity association so a fast object keeps one id.",
     "tag": "TAO + TAO-EC"},
    {"title": "5. SAM2 segmentation + tracking", "img": "outputs/viz_gt_tau1.5_tiny_512_v2_clip02.jpg",
     "text": "Box + centre prompts into the SAM2 video predictor (frozen). Forward propagation, plus TAO-EC backward propagation and an entry filter.",
     "tag": "TAO + TAO-EC"},
    {"title": "6. Event classification (X-CLIP zero-shot)", "img": "outputs/smoke_xclip_montage.jpg",
     "text": "Context-padded crops of each tracked object are sampled to 8 frames and compared with text prompts per class (prompt ensemble). Output is a similarity score, not a calibrated probability.",
     "tag": "TAO-EC addition"},
    {"title": "7. Final result", "img": "outputs/demo_fall_rgb/preview_grid.jpg",
     "text": "Per frame and object: pixel mask, track id, event label, score, anomaly flag; timings; annotated video and results.json.",
     "tag": "output"},
]


@app.get("/api/pipeline")
def api_pipeline():
    steps = [dict(s, available=(ROOT / s["img"]).exists()) for s in PIPELINE_STEPS]
    return {"steps": steps, "architecture": "outputs/report/fig_architecture.png"}


MEDIA_FILES = {"input": "input_h264.mp4", "annotated": "annotated_h264.mp4", "overlays": "overlays.json",
               "preview": "preview_grid.jpg", "results": "results.json"}


@app.get("/media/{rid}/{kind}")
def media(rid, kind):
    p = JOBS / rid / "meta.json"
    if not p.exists() or kind not in MEDIA_FILES:
        raise HTTPException(404)
    f = Path(read_json(p)["out_dir"]) / MEDIA_FILES[kind]
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/outputs/{path:path}")
def outputs_file(path):
    f = (OUT / path).resolve()
    if not str(f).startswith(str(OUT.resolve())) or not f.exists() or f.suffix.lower() not in {".png", ".jpg", ".jpeg", ".json"}:
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/health")
def health():
    return {"ok": True, "cuda": _cuda(), "running": list(RUNNING)}


app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")

if __name__ == "__main__":
    register_existing()
    print("TAO-EC dashboard -> http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
