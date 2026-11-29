"""Build the presentation deck docs/TAO-EC_slides.pptx from the current results (re-run after new numbers arrive).
Run with the system python (has python-pptx):  python scripts/make_slides.py
"""
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TEAL, DARK, GRAY, WHITE = RGBColor(0x15, 0x6E, 0x6C), RGBColor(0x30, 0x30, 0x30), RGBColor(0x80, 0x80, 0x80), RGBColor(255, 255, 255)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(33.867), Cm(19.05)
BLANK = prs.slide_layouts[6]


def jload(p, default=None):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else default


def textbox(slide, x, y, w, h, lines, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT, bullets=False):
    tb = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        b = bold
        if isinstance(ln, tuple):
            ln, b = ln
        r = p.add_run()
        r.text = ("• " if bullets and ln else "") + ln
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), b, color
        p.space_after = Pt(6)
    return tb


def header(slide, title, sub=None):
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Cm(2.2))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()
    textbox(slide, 0.8, 0.35, 32, 1.5, title, size=26, bold=True, color=WHITE)
    if sub:
        textbox(slide, 0.8, 2.4, 32, 1.0, sub, size=14, color=GRAY)
    textbox(slide, 0.8, 18.2, 32, 0.6, "TAO-EC  |  Sumit Kumar (2301220), IIIT Guwahati", size=10, color=GRAY)


def table(slide, x, y, w, rows, col_w=None, size=12, bold_rows=()):
    n_r, n_c = len(rows), len(rows[0])
    gf = slide.shapes.add_table(n_r, n_c, Cm(x), Cm(y), Cm(w), Cm(0.75 * n_r))
    t = gf.table
    if col_w:
        for i, cw in enumerate(col_w):
            t.columns[i].width = Cm(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = t.cell(ri, ci)
            c.text = str(val)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name = Pt(size), FONT
                    r.font.bold = ri == 0 or ri in bold_rows
            c.fill.solid()
            c.fill.fore_color.rgb = RGBColor(0xD9, 0xEA, 0xE8) if ri == 0 else (RGBColor(0xF1, 0xF8, 0xF7) if ri % 2 else WHITE)
    return gf


def picture(slide, path, x, y, w=None, h=None):
    p = ROOT / path
    if p.exists():
        kw = {"width": Cm(w)} if w else {"height": Cm(h)}
        slide.shapes.add_picture(str(p), Cm(x), Cm(y), **kw)
    else:
        textbox(slide, x, y, 10, 1, f"[missing image: {path}]", size=10, color=GRAY)


# ---------------------------------------------------------------- numbers
s4 = jload("outputs/scores/ped2/metrics.json", {})
vd = s4.get("velocity+deep", {})
m_v1 = jload("outputs/metrics/ped2/gt_tau1.5_tiny_512/metrics.json", {})
m_v2 = jload("outputs/metrics/ped2/gt_tau1.5_tiny_512_v2/metrics.json", {})          # final: entry filter + label rejection
m_v2p = jload("outputs/metrics/ped2/gt_tau1.5_tiny_512_v2/metrics_plain.json", {})   # logit scores only
m_v2e = jload("outputs/metrics/ped2/gt_tau1.5_tiny_512_v2/metrics_entry.json", {})   # + entry filter
m_or = jload("outputs/metrics/ped2/gtmask_oracle_tiny_512/metrics.json", {})
ev1 = jload("outputs/events/miniset/results.json", {})
ev2 = jload("outputs/events/miniset_v2/results.json", {})
colab = jload("outputs/colab/summary.json", {})


def pix(m):
    p = m.get("pixel", {})
    o = m.get("object", {})
    f = lambda k, d: f"{d.get(k):.1f}" if d.get(k) is not None else "-"
    return [f("auroc", p), f("ap", p), f("f1", p), f("rbdc", o), f("tbdc", o)]


def acc(ev, key):
    m = ev.get("metrics", {}).get(key)
    return f"{100 * m['accuracy']:.1f} / {m['macro_f1']:.2f}" if m else "-"


# ---------------------------------------------------------------- slides
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = TEAL; bg.line.fill.background()
textbox(s, 2, 5, 30, 3, "TAO-EC: Event-Aware Granular Video Anomaly Detection and Classification", size=34, bold=True, color=WHITE)
textbox(s, 2, 9.5, 30, 2, "Inference-only, CPU-first re-implementation of Track Any Anomalous Object (CVPR 2025) + zero-shot event labels per tracked object", size=18, color=WHITE)
textbox(s, 2, 13, 30, 2, ["Sumit Kumar (2301220)  |  Indian Institute of Information Technology Guwahati",
                          "Base paper: Huang et al., CVPR 2025  |  github.com/yu2hi13/TAO"], size=14, color=WHITE)

s = prs.slides.add_slide(BLANK)
header(s, "Problem and idea")
textbox(s, 0.8, 3.2, 32, 12, [
    ("Video anomaly detection (VAD) tells WHEN something unusual happens.", True),
    "Object-centric VAD adds WHICH object; TAO (CVPR 2025) adds WHERE, down to the pixel, by turning anomaly scores into SAM2 segmentation + tracking prompts.",
    "None of them say WHAT the anomaly is.",
    ("TAO-EC: every SAM2-tracked anomalous object gets a zero-shot event label (fall / fight / road accident / normal; bicycle / skateboard / vehicle on Ped2) from X-CLIP, a temporal video-text model - with no training or fine-tuning of any model, on a laptop without a GPU.", True),
    "Final output per object: pixel mask + track id + event label + confidence (+ timing / FPS).",
], size=18, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "The TAO pipeline (what we reproduce)")
textbox(s, 0.8, 3.2, 20, 12, [
    "1. Object boxes from a COCO Mask R-CNN (frozen).",
    "2. Attribute anomaly score per box vs. normal footage: velocity (optical flow), pose, CLIP appearance - Gaussian mixture + nearest-neighbour distance; keep boxes with score > tau.",
    "3. Robust filtering (Algorithm 1): a box must persist over k = 5 frames (IoU-matched in >= 3) to become a tracked object; re-prompt every 5 frames.",
    "4. SAM2: box + centre-point prompts -> masks propagated through the clip.",
    ("Paper, UCSD Ped2: pixel AUROC 75.1, AP 50.8, F1 64.1; RBDC 83.6, TBDC 93.2.", True),
], size=16, bullets=True)
picture(s, "outputs/stage5_overlay_grid.jpg", 21.5, 3.5, w=11.5)
textbox(s, 21.5, 11.3, 11.5, 1, "Anomalous boxes (stage 2-3 output) on four Ped2 test clips", size=11, color=GRAY)

s = prs.slides.add_slide(BLANK)
header(s, "What the official code actually contains")
textbox(s, 0.8, 3.2, 32, 12, [
    "\"Partial fine-tuning\" = fitting a 2-component GMM and kNN indexes on normal-video features. No gradient training anywhere -> fully reproducible inference-only.",
    "CUDA-only pieces: FlowNet2 custom ops, faiss-GPU. Hard-coded server paths and GPU ids (cuda:5, cuda:6, cuda:8).",
    "Two helper files missing (pixel-level dataset class, GT track generation); the README's threshold (code: 9) differs from the paper's tau = 1.5.",
    "The released box-extraction script only processes frames the ground truth marks anomalous - we run that mode AND a blind mode.",
    "Authors' pre-computed Ped2 boxes are on Google Drive: our torchvision detector reproduces 97.7 % of them (IoU > 0.5).",
], size=17, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Our implementation: CPU laptop (Ryzen 5 5625U, 15 GB RAM, no NVIDIA GPU) + free Colab T4")
table(s, 0.8, 3.3, 32, [
    ["Component", "Paper", "Ours", "Why"],
    ["Optical flow", "FlowNet2 @1024x768 (CUDA)", "RAFT-small @360x240 (0.29 s/frame CPU)", "FlowNet2 needs CUDA kernels"],
    ["Detector", "Detectron2 R50-FPN", "authors' boxes / torchvision R50-FPN", "pip-only, same architecture"],
    ["kNN", "faiss-GPU", "faiss-cpu (exact)", "identical results"],
    ["SAM2", "Hiera Base+ @1024", "Tiny @512 on CPU (3 s/frame); Base+ @1024 on T4", "25 s/frame at 1024 on CPU"],
    ["tau", "1.5", "1.5 (parameter); 1.0 ablation", "paper formulation"],
    ["Event classifier (new)", "-", "X-CLIP base/32, prompt ensembling; CLIP frame-average baseline", "temporal, zero-shot"],
], col_w=[5, 7, 12, 8], size=12)
textbox(s, 0.8, 10.5, 32, 6, [
    "One venv (torch 2.7 CPU, transformers 5, sam2 1.1, faiss-cpu). Every stage is a script; per-clip, resumable outputs.",
    "Paper Fig. 6 shows SAM2 size barely matters -> Tiny on CPU is a legitimate choice; 512-px input is our own cost cut.",
], size=15, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Results on UCSD Ped2 (paper protocol: pixel metrics over GT-anomalous frames)")
rows = [["Run", "Pixel AUROC", "AP", "F1", "RBDC", "TBDC"],
        ["Paper (12 clips, GPU)", "75.1", "50.8", "64.1", "83.6", "93.2"],
        ["Oracle prompts (GT boxes -> SAM2), clips 1-4+9, CPU Tiny@512"] + pix(m_or),
        ["TAO-EC v1 (Alg. 1 as released; logit scores), clips 1-4, CPU Tiny@512"] + pix(m_v1),
        ["+ gap-scaled id reuse only (no backward propagation)"] + pix(jload("outputs/metrics/ped2/gt_tau1.5_tiny_512_v2nobidir/metrics.json", {})),
        ["TAO-EC v2 (gap-scaled id reuse + backward propagation)"] + pix(m_v2p),
        ["v2 + entry filter (no masks before a border-entering object's first prompt)"] + pix(m_v2e),
        ["v2 + entry filter + zero-shot label rejection (\"walking\" tracks dropped)"] + pix(m_v2)]
if colab.get("rows"):
    rows += colab["rows"]
table(s, 0.8, 3.3, 32, rows, col_w=[14, 3.6, 3.6, 3.6, 3.6, 3.6], size=12, bold_rows=(1,))
fa = f"{vd.get('micro_auc', 0):.1f} / {vd.get('macro_auc', 0):.1f}" if vd else "-"
textbox(s, 0.8, 10.2, 32, 7, [
    f"Frame-level AUC of the anomaly scorer: full 12 clips on GPU 95.6 micro / 96.2 macro (AI-VAD with FlowNet2: 99.1 -> cost of the flow substitution); 4-clip CPU subset {fa}.",
    "With correct prompts (oracle) the SAM2 stage is near-perfect at region/track level; pixel F1 stays ~65 because the Ped2 GT masks are coarse blobs while SAM2 masks are tight - the paper sits at the same ceiling (64.1).",
    "Object-level scores use the mean mask logit per detection; the authors' export writes a constant 1 (v1: RBDC 38.3 -> 49.2, TBDC 55.5 -> 75.9 from ranking alone).",
], size=14, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Failure analysis -> two fixes to the tracker (TAO-EC additions)")
picture(s, "outputs/viz_prompts_gt_tau1.5_clip02.jpg", 0.8, 3.2, w=15)
textbox(s, 0.8, 13.3, 15, 1, "Clip 02: the SAME cyclist re-created as ids 0-3 at frames 99 / 101 / 106 / 118", size=11, color=GRAY)
textbox(s, 16.8, 3.2, 16.5, 14, [
    ("Duplicate ids.", True), "A cyclist moves 5-8 px/frame; after a prompt gap of a few frames it is > 20 px from its last box, so Algorithm 1 declares a new target. Fix: scale the allowed distance with the frame gap (20 px/frame, cap 80 px). Planner objects on clips 1-4: 2/4/5/2 -> 1/3/3/2 (GT 1/1/2/2).",
    ("No masks before the first prompt.", True), "SAM2 propagates forward from the first prompt only (same in the released code); clips 03/04 have ~30 GT frames before it. Fix: also propagate backwards.",
    ("Remaining errors are the scorer's:", True), "pedestrians walking beside a cyclist whose detector box contains part of the bicycle get anomalous scores -> extra tracks (false positives for RBDC).",
], size=14)

s = prs.slides.add_slide(BLANK)
header(s, "Zero-shot event classification on a 40-clip labelled mini-set (clip-level labels)")
table(s, 0.8, 3.3, 20, [
    ["Classifier (window aggregation)", "Prompt set", "Accuracy % / macro-F1"],
    ["X-CLIP (mean)", "v1: one phrase per class", acc(ev1, "xclip_mean") if ev1 else "57.5 / 0.58"],
    ["X-CLIP (max)", "v1", acc(ev1, "xclip_max") if ev1 else "60.0 / 0.62"],
    ["CLIP frame-average (mean)", "v1", acc(ev1, "clip_avg_mean") if ev1 else "50.0 / 0.53"],
    ["X-CLIP (mean / max)", "v2: 2-4 phrases per class (ensemble)", acc(ev2, "xclip_mean") if ev2 else "75.0 / 0.71  (72.5 / 0.68)"],
    ["CLIP frame-average (mean / max)", "v2", acc(ev2, "clip_avg_mean") if ev2 else "75.0 / 0.76  (77.5 / 0.78)"],
], col_w=[7, 8, 5], size=12)
picture(s, "outputs/events/miniset/confusion_xclip_mean.png", 22, 3.3, w=10.5)
textbox(s, 0.8, 9.0, 20, 8, [
    "Data: UR Fall (falls + normal daily activity, CC BY-NC-SA) and UCF-Crime clips (fight, road accident, normal) pulled out of 5-7 GB archives with HTTP range requests - 97 MB total.",
    "Accidents and falls ~8/8 each; fights are the weak class (3-4/8: long clips with a short fight); \"normal\" was fixed by the prompt ensemble.",
    "Honest reading: Kinetics-400 has no fall / fight / accident class, so this is true zero-shot; the non-temporal baseline gains as much from ensembling, so the temporal model's edge is not demonstrated on 40 clips.",
], size=13, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Per-object labels and end-to-end demos")
picture(s, "outputs/demo_fall_rgb/preview_grid.jpg", 0.8, 3.2, w=15.5)
picture(s, "outputs/demo_ped2/preview_grid.jpg", 17, 3.2, w=15.5)
textbox(s, 0.8, 12.0, 32, 6, [
    "UR Fall clip with its normal-activity clip as reference: anomalous boxes only inside the fall segment; the falling person is tracked and labelled \"fall\" 0.94.",
    "Ped2 test clip 01 with training clip 01 as reference: anomaly flagged from frame 60 (GT 61-180); cyclist tracked, \"bicycle\" 0.96.",
    "Ped2 tracks (clips 1-4): 12/13 ids \"bicycle\" (0.52-0.96), the cart in clip 04 \"vehicle\" - every label matches the visible object type; X-CLIP 0.9 s/object on CPU.",
], size=13, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Cost: seconds per frame, CPU laptop vs. free Colab T4")
table(s, 0.8, 3.3, 22, [
    ["Component (pretrained, inference)", "CPU (6 cores)", "T4 GPU"],
    ["Mask R-CNN R50-FPN detector", "3.0 s", "~0.05 s"],
    ["RAFT-small optical flow", "0.29 s", "~0.01 s"],
    ["CLIP ViT-B/16, ~17 crops/frame", "2-4 s", "0.3 s incl. flow"],
    ["SAM2 Tiny @512 / Base+ @1024", "3 s / 25 s", "- / 0.3-1.7 s"],
    ["X-CLIP per tracked object (8 frames)", "0.6-0.9 s", "< 0.1 s"],
    ["End-to-end demo, 160-frame clip", "~35-40 min", "~2 min"],
], col_w=[11, 5.5, 5.5], size=13)
textbox(s, 0.8, 10.0, 32, 6, [
    "The method is \"no training\" but not \"no compute\": the authors used an RTX 4090. The same scripts run unchanged on CPU or GPU (device auto-selected).",
    "CPU tricks that kept it feasible: authors' released boxes for the benchmark, SAM2-Tiny at 512 px, per-clip resumable stages, 4-clip subset first.",
], size=14, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Limitations (stated up front)")
textbox(s, 0.8, 3.2, 32, 14, [
    "Not real-time on CPU; a different optical-flow network than the paper; CPU numbers on a 4-clip subset with a 4-clip normal reference.",
    "The scorer needs normal footage from the same camera; pedestrians next to cyclists are a systematic false positive.",
    "SAM2 cannot drop an object that has left the frame -> occasional stale masks; the authors' \"AUPRO\" is actually PR-AUC (we keep their name and say so).",
    "No dataset has both pixel masks and event types, so the two halves are evaluated on different data; the 40-clip event set gives small-sample numbers.",
    "Nothing here is a reproduction of the paper's exact figures - every deviation is listed in docs/DEVLOG.md.",
], size=17, bullets=True)

s = prs.slides.add_slide(BLANK)
header(s, "Novelty statement and conclusion")
textbox(s, 0.8, 3.2, 32, 14, [
    "Closest prior work categorises anomalies zero-shot with image-CLIP on whole frames (anonymised crowd monitoring, YOLO-pose + CLIP) or with large VLMs at clip level (Unified Reasoning Framework, AnyAnomaly, ASK-HINT); TAO localises but never names the anomaly.",
    ("TAO-EC attaches a temporal zero-shot label to each SAM2-tracked anomalous object - an incremental integration, not a new model.", True),
    "Delivered: a CPU/GPU-agnostic, inference-only TAO re-implementation with measured deviations, two tracker fixes motivated by failure analysis, a labelled event mini-set and classifier evaluation, and an end-to-end demo (video in -> masks, ids, event label, confidence, FPS).",
    "Next: full-dataset v2 numbers on GPU, a stricter scorer for adjacent pedestrians, SAM2 object removal, more event clips.",
], size=16, bullets=True)

out = ROOT / "docs" / "TAO-EC_slides.pptx"
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
