# HANDOFF PROMPT - paste this whole file into a new chat (updated 11 Nov ~21:00)

You are continuing a college computer-vision project with me (Sumit Kumar, IIIT Guwahati). The demo is TOMORROW.
Everything lives in `C:\Users\SUMIT\TAO-EC` on a Windows 11 laptop WITHOUT an NVIDIA GPU. Use `.venv\Scripts\python`
(torch 2.7 CPU, transformers 5, sam2 1.1, faiss-cpu); system `python` has python-pptx for the slides. Never train or
fine-tune anything. Read `docs/HANDOFF.md`, `docs/DEVLOG.md` (every measurement + deviation), `docs/REPORT.md`,
`docs/PRESENTATION.md`, `docs/COLAB_NEXT.md`, `README.md` first. Be honest in all numbers; never invent results.

## Project
TAO-EC = inference-only re-implementation of *Track Any Anomalous Object* (CVPR 2025, github.com/yu2hi13/TAO, clone in
`TAO/`) + zero-shot event labels per SAM2-tracked object (X-CLIP, prompt ensembling). Code in `tao_ec/`, one script per
stage in `scripts/` (stage1 data ... stage9 events, demo.py, make_slides.py, viz_*.py, check_plan.py).

## Deliverables already on the Desktop
`TAO-EC_slides.pptx` (12 slides, rebuilt by `python scripts/make_slides.py`), `TAO-EC_demo_fall.mp4` ("fall 0.94"),
`TAO-EC_demo_ped2_cyclist.mp4` ("bicycle 0.96"), `TAO_EC_colab.ipynb`, `TAO-EC_code.zip` (latest code).

## Results (real, measured)
- Frame AUC: 12 clips on GPU 95.6 / 96.2 (AI-VAD 99.1); 4-clip CPU subset 98.6 / 99.5.
- Oracle prompts -> SAM2: CPU Tiny@512 clips 1-4+9 pixel 99.4 / 90.9 / F1 64.8, RBDC 98.9 / TBDC 99.2;
  Colab Base+ 12 clips RBDC 92.4 / TBDC 93.4 (paper 83.6 / 93.2).
- Full pipeline v1 (Alg. 1 as released), clips 1-4, CPU: pixel 88.8 / 57.5 / F1 35.5; RBDC 49.2 / TBDC 75.9 with
  logit scores (38.3 / 55.5 with score = 1). Duplicate-suppression at export: no effect. NMS in stage 5: no effect.
- Root cause of extra ids: fast cyclists leave the 20-px association radius between sparse prompts -> fix = gap-scaled
  id reuse (deviation 9) + backward propagation (deviation 10). Planner objects 2/4/5/2 -> 1/3/3/2 (GT 1/1/2/2).
- Event mini-set (40 clips): X-CLIP v1 prompts 57.5 %, v2 ensemble 75.0 % / macro-F1 0.71; CLIP-avg 75-77.5 %.
- Stage 8 on Ped2 tracks: 12/13 "bicycle", the cart "vehicle"; 0.9 s/object CPU.

## Local ablation complete (clips 1-4, logit scores): see DEVLOG "Ablation" table
v1 88.8/57.5/35.5 RBDC 49.2 TBDC 75.9 | +id reuse 88.7/62.3/37.8 49.8/72.0 | +bidir 98.3/65.8/39.8 34.2/54.0 |
+entry filter 97.7/67.7/40.4 49.2/69.3 | +label rejection 93.0/71.8/45.2 60.6/72.2. Deck + report carry these rows.
Colab 12-clip v1 (score 1): pixel 52.8/32.2, RBDC 35.5/TBDC 50.1; oracle 12 clips: 97.1/83.2, 92.4/93.4.

## 12 Nov: results dashboard added - `start_dashboard.bat` -> http://127.0.0.1:8000 (web/server.py + web/static).
Demo moved to 14 Nov. demo.py now also exports overlays.json + H.264 videos (tao_ec/export.py). See DEVLOG last section.

## FINAL STATE (11 Nov 21:35): Colab results ingested, nothing running, deck/report/videos final on the Desktop.
Desktop: TAO-EC_slides.pptx, TAO-EC_demo_fall.mp4, TAO-EC_demo_ped2_cyclist.mp4 (CPU, v1 tracker),
TAO-EC_colab_demo_fall.mp4, TAO-EC_colab_demo_ped2.mp4 (GPU, v1 tracker), TAO_EC_colab.ipynb, TAO-EC_code.zip.
Optional only: the v2 Colab pass in docs/COLAB_NEXT.md. Colab session may have expired; re-running the notebook
from scratch takes ~1 h on a T4.

## Running / pending at hand-off (historical, 22:05)
- CPU: nothing running; all local runs finished. (Old note, done:) `stage6_sam2.py ... --tag _v2` then
  `stage7_metrics.py --run gt_tau1.5_tiny_512_v2 --clips 1,2,3,4 --score logit` then
  `stage8_events_ped2.py --run gt_tau1.5_tiny_512_v2` (started ~20:50, ~1 h). If it was interrupted, re-run the same
  three commands (finished clips are skipped). Then: fill the v2 row in docs/REPORT.md, re-run make_slides.py, copy
  the pptx to the Desktop, and `python scripts/viz_masks.py gt_tau1.5_tiny_512_v2 3 30,70,110` to eyeball it.
- Colab: the user's notebook is running the v1 runs (gt_tau1.5, none_tau1.5, oracle) on all 12 clips with Base+;
  docs/COLAB_NEXT.md has the exact cell to add for the v2 run + logit metrics. When `TAO-EC_results.zip` lands on the
  Desktop: unzip to outputs/colab/, write outputs/colab/summary.json with {"rows": [[run, auroc, ap, f1, rbdc, tbdc]]}
  (make_slides.py appends it to the results table), update REPORT.md section 5.2 and DEVLOG.md.
- Optional if time: re-run the Ped2 demo with the v2 tracker (`scripts/demo.py ... --out outputs/demo_ped2_v2`,
  ~1.5 h CPU) so the cyclist has a single id; re-encode with the imageio-ffmpeg binary (see DEVLOG) to the Desktop.

## Known caveats to state
FlowNet2->RAFT, Detectron2->torchvision (authors' boxes for the benchmark), SAM2 Tiny@512 on CPU, 4-clip normal
reference on CPU runs, released code scores only GT-anomalous frames (we run gated + blind; identical at tau 1.5),
authors' "AUPRO" is PR-AUC, event datasets have clip-level labels only, stale SAM2 masks, pedestrians beside cyclists
are scorer false positives.
