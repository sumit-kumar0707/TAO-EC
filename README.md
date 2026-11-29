# TAO-EC: Event-Aware Granular Video Anomaly Detection and Classification

CPU-only, inference-only re-implementation of **Track Any Anomalous Object (TAO, CVPR 2025)** extended with a
**zero-shot event classifier** (X-CLIP) that names *what* each tracked anomalous object is doing. No model is trained
or fine-tuned anywhere in this project.

* `docs/ROADMAP.md` - paper / repo analysis, feasibility, design decisions, novelty check, hardware budget.
* `docs/DEVLOG.md`  - what was actually run, measured timings, and every deviation from the paper.
* `TAO/`            - the official code, untouched (reference only).
* `tao_ec/`         - our modules (boxes, features, scoring, sam2_track, events, paths).
* `scripts/`        - one script per stage; run them in order from this folder with `.venv\Scripts\python`.

## Setup (Windows, Python 3.10, no GPU)
```
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1      # venv + pinned CPU deps + check
```

## Pipeline on UCSD Ped2 (benchmark)
| # | Command | Produces |
|---|---------|----------|
| 1 | `scripts\stage1_prepare_ped2.py` (needs `data\UCSD_Anomaly_Dataset.tar.gz`) | frames, GT masks, clip lengths, frame GT |
| 2 | `scripts\stage2_boxes.py --split test` / `--split train` (optional: authors' boxes are used if present) | `data\ped2\ped2_bboxes_*.npy` |
| 3 | `scripts\stage3_features.py --split test` / `--split train` | RAFT flow, velocity + CLIP features |
| 4 | `scripts\stage4_score.py` | calibration, frame-level AUC |
| 5 | `scripts\stage5_anomalous_boxes.py --tau 1.5 --gate gt` (or `--gate none`) | anomalous boxes per clip |
| 6 | `scripts\stage6_sam2.py --run gt_tau1.5 --model tiny` | SAM2 masks per object per frame |
| 7 | `scripts\stage7_metrics.py --run gt_tau1.5_tiny` | pixel AUROC/AP/PR-AUC/F1, RBDC/TBDC |
| 8 | `scripts\stage8_events_ped2.py --run gt_tau1.5_tiny` | zero-shot label per tracked object + montages |

Oracle reference: `scripts\make_gt_prompts.py` builds prompts from the GT masks (`--run gtmask_oracle`) to measure the
segmentation/tracking stage independently of the anomaly scorer.

## Event classification mini-set
```
scripts\stage9_fetch_events.py --list        # inspect remote archives (no video download)
scripts\stage9_fetch_events.py               # UR Fall (falls, normal ADL) + partial UCF-Crime (fight, accident)
scripts\stage9_eval_events.py                # accuracy / precision / recall / F1 / confusion matrix
```

## Demo on any video
```
scripts\demo.py --video my_cctv.mp4 --out outputs\demo_my --normal normal_footage.mp4 --prompts events
```
Outputs `annotated.mp4` (boxes, masks, track ids, event label + confidence, per-frame anomaly flag) and
`results.json` (per-object labels, probabilities, timings, FPS), plus for the dashboard `overlays.json` (per-frame
boxes + mask polygons per object) and H.264 copies `input_h264.mp4` / `annotated_h264.mp4`.

## Results dashboard (web UI)
```
start_dashboard.bat            (or:  .venv\Scripts\python web\server.py)   ->  http://127.0.0.1:8000
```
FastAPI backend (`web/server.py`) + static single-page frontend (`web/static/`, Chart.js vendored, no build step).
Pages: Dashboard (aggregate stats and charts over all finished runs), Video Analysis (upload or pick a sample video,
runs `scripts/demo.py` as a subprocess with live progress), Results (original video with live SAM2 mask / box / id
overlays drawn from `overlays.json`, annotated render, event cards with zero-shot scores, clickable timeline,
tracking table, timings), Results History (every run under `outputs/demo_*` and the ingested Colab runs, delete =
hide for imported runs), Research Results (Ped2 pixel/object metrics, ablation, frame AUC, event mini-set metrics +
confusion matrices, measured timings; read from `outputs/metrics`, `outputs/scores`, `outputs/events`),
Pipeline Demo (stage-by-stage walkthrough with real intermediate images). Records live in `outputs/web/jobs/`.
Runs made before the overlay export have no `overlays.json`; for them only the rendered video is shown.

## Analysis / presentation helpers
```
scripts\check_plan.py <run>                      object & prompt counts of the robust-filtering planner (no SAM2)
scripts\viz_prompts.py <run> <clip>              first prompt box of every object id, over the GT mask
scripts\viz_masks.py <run_model> <clip> f1,f2,f3 SAM2 masks vs GT for chosen frames
scripts\stage6_sam2.py ... --tag _v2             v2 tracker = gap-scaled id reuse + backward propagation (default on;
                                                 --no-reuse / --no-bidir give the released Algorithm 1 behaviour)
scripts\stage7_metrics.py ... --score logit      mean mask logit as detection score (authors' export writes 1)
python scripts\make_slides.py                    rebuilds docs\TAO-EC_slides.pptx from outputs/
```

## Honesty notes
* Numbers are **not** a reproduction of the paper's: FlowNet2 -> RAFT-small, Detectron2 -> torchvision (benchmark uses
  the authors' released boxes), SAM2 Base+ -> SAM2.1 Tiny on CPU, tau exposed as a parameter. See `docs/DEVLOG.md`.
* The released `getbox_ped2.py` only processes GT-anomalous frames; we report both that mode and blind mode.
* The event datasets provide clip-level labels only (no masks / boxes), so classifier metrics are clip-level; pixel and
  track metrics exist only on Ped2.
