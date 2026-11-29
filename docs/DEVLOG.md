# TAO-EC development log (what was actually run, measured, and deviated)

Machine: AMD Ryzen 5 5625U (6C/12T), 15.3 GB RAM, no NVIDIA GPU, Windows 11, Python 3.10.0, torch 2.7.0+cpu.

## Stage 0 - environment (done)
- Single venv `.venv`; `scripts/check_env.py` -> ENV OK (torch 2.7.0+cpu, torchvision 0.22.0+cpu, transformers 5.20.2,
  sam2 1.1.0, faiss-cpu 1.16.0, opencv 5.0.0, scikit-learn 1.7.2).
- PowerShell/Git-Bash command length limit (~8 KB) on this machine: long files are written with an editor tool, not heredocs.

## Stage 1 - data
- UCSD_Anomaly_Dataset.tar.gz: 706 MB from svcl.ucsd.edu (verified reachable).

## Deviations from the paper / official code (running list)
1. FlowNet2 (CUDA-only custom ops) replaced by torchvision RAFT-small at native 360x240 (paper: FlowNet2 at 1024x768).
2. Detectron2 Mask R-CNN R50-FPN replaced by torchvision Mask R-CNN R50-FPN (same architecture, different COCO weights).
3. faiss-GPU replaced by faiss-cpu (exact search, identical numbers).
4. SAM2.1 Hiera-Tiny used for CPU runs (paper: SAM2 Hiera Base+; paper Fig. 6 shows all sizes work).
5. Anomalous-box score = normalised velocity + normalised CLIP kNN score with tau as a parameter (paper tau = 1.5);
   the released getbox_ped2.py instead thresholds at 9 after normalising by the raw feature range.
6. Released getbox_ped2.py processes only GT-anomalous frames; we run both that mode ("gt") and blind mode ("none").

## Stage 1 - data (done)
- 16 train clips / 2550 frames, 12 test clips / 2010 frames (1648 GT-anomalous), 240x360. Pixel GT masks for all
  test frames; frame GT parsed from UCSDped2.m; ped2.mat regenerated. Authors' pose.npy matches (2550 / 2010 frames, 34-d).

## Stage 2 - boxes (validated, authors' boxes adopted for the benchmark)
- torchvision Mask R-CNN R50-FPN on CPU: 3.0 s/frame (800 px upscaling, same as Detectron2 default), ~19 boxes/frame.
- The authors' pre-computed Ped2 boxes were fetched from their Google Drive folder (gdown): 2550 / 2010 frames,
  16.5 boxes/frame. On 30 smoke frames, 97.7 % of the authors' boxes have an IoU > 0.5 match in ours.
- Decision: benchmark uses the authors' boxes (closest to the paper); our detector is used for new videos / demo.

## Stage 3 - features (timings, 6 torch threads)
- DIS flow 0.008 s/frame, RAFT-small 0.29 s/frame (chosen), CLIP ViT-B/16 ~0.2 s/crop -> ~2-4 s/frame for ~17-19 crops.
  Full Ped2 (4560 frames) runs in the background; this is the slowest stage on CPU.
- transformers 5.x returns BaseModelOutputWithPooling from get_image_features; `pooler_output` is the 512-d embedding.

## Stage 8 smoke - X-CLIP on the GT cyclist of test clip 01 (30 crops, context 1.0)
- X-CLIP (8 frames, 0.6 s): bicycle 0.93, walking 0.04, vehicle 0.03, skateboard 0.01
- CLIP frame-average baseline (1.9 s): bicycle 0.77, skateboard 0.19 -> the temporal model is more decisive here.

## Stage 9a - event mini-set (done, ~97 MB total, data/events/)
- fall (8) + normal_adl (8): UR Fall Detection, cam0 MP4s via direct HTTP (Kwolek & Kepski 2014, CC BY-NC-SA 4.0).
- fight (8, 54 MB), accident (8, 9 MB), normal (8, 14 MB): UCF-Crime (Sultani et al. 2018) via the Hugging Face mirror
  jinmang2/ucf_crime; only the needed .mp4 entries were pulled out of the 5-7 GB zips with HTTP range requests
  (zip central directory read remotely), choosing the smallest clips per class.
- Labels are CLIP-LEVEL only (the video's folder/category). No boxes or masks exist for these clips.

## Decision (16:40, demo is tomorrow): Ped2 subset first
- Full Stage 3 would take ~4 h alone on this CPU (and was crawling at ~13 s/frame with three jobs sharing 6 cores).
- Stages 3-5 rewritten to be per-clip / resumable. Tonight: train clips 1-4 (600 frames) + test clips 1-4 (690 frames).
  More clips can be appended later without recomputing anything (per-clip feature files, cached flows).
- Deviation 7: normal reference = 4 of the 16 training clips (fewer normal samples for the GMM / kNN).

## Stage 9b - event classifier on the 40-clip mini-set, prompt set v1 (one prompt per class), CPU
- X-CLIP (8 frames, windows of 32, stride 16): accuracy 57.5 % (mean over windows) / 60.0 % (max), macro-F1 0.58 / 0.62.
  CLIP frame-average baseline: 50.0 % / 52.5 %, macro-F1 0.53 / 0.55.
- Per class (X-CLIP, mean): accident 8/8, fall 8/8, fight 3/8, normal 4/16.
- Failure analysis: the 8 UR-Fall "ADL" clips (chores in a room, lying on a bed) were all labelled "fall" because the
  only normal prompt was "people walking normally"; UCF fight clips are long (800-1800 frames) with short fights, so the
  mean over windows dilutes them (max aggregation helps). -> prompt ensembling (v2: 2-4 prompts per class) implemented.

## Stage 6 - SAM2 on CPU (measured)
- SAM2.1-Tiny at the official 1024 px input: ~25 s/frame on this CPU (120-frame clip not finished after 50 min).
- Deviation 8: SAM2 input size 512 instead of 1024 for CPU runs (`--image-size 512`; Hiera position embeddings are
  interpolated by SAM2). Clip 09 (120 frames, 2 objects, 33 prompts): 365 s = 3.0 s/frame while sharing the CPU.
- Oracle-prompt reference (GT-mask boxes as prompts, i.e. perfect anomaly scorer), clip 09, Tiny@512:
  pixel AUROC 99.83 / AP 87.20 / PR-AUC 87.18 / F1 66.51; RBDC 90.58 / TBDC 99.58 (authors' metric script, score=1).
  Visual check (outputs/viz_gtmask_oracle_tiny_512_clip09.jpg): masks tighter than the GT blobs; one stale mask
  lingers at the frame border after an object leaves (TAO's re-prompting cannot remove objects).
- Oracle-prompt reference over test clips 1-4 + 9 (810 frames, Tiny@512, CPU, 2034 s = 0.40 FPS):
  pixel AUROC 99.35 / AP 90.90 / PR-AUC 90.90 / F1 64.75; RBDC 98.94 / TBDC 99.24.
  Reading: with correct prompts the SAM2 stage is near-perfect at region/track level; pixel F1 stays ~65 because the
  Ped2 GT masks are coarse blobs while SAM2 masks are tight - the paper's F1 of 64.12 sits at the same ceiling.

## Demo 1 - UR Fall fall-01 (160 frames, 640x480) with adl-01 as the normal reference, CPU
- Detector + DIS flow + CLIP: 5.7-6.4 s/frame (Mask R-CNN dominates); SAM2-Tiny@512: 147 s for 160 frames;
  X-CLIP: 2.4 s for 2 objects; total 2028 s (0.13 FPS end-to-end, 0.16 FPS excluding the normal-reference pass).
- Anomalous boxes in 20/160 frames (tau 1.5), all inside the fall segment (frames 104-159).
- Tracked object 0 -> "fall" 0.79 (correct); object 1 -> "normal" 0.76 (a second box in the same frames).

## Stage 4 - scorer on the subset (train clips 1-4 = 600 frames, test clips 1-4 = 690 frames, 502 GT-anomalous)
- Frame-level AUC: velocity+deep 98.64 micro / 99.46 macro; velocity+pose+deep (paper combination) 98.19 / 99.67.
  AI-VAD reports ~99.1 on all 12 clips with FlowNet2 -> the RAFT substitution and the 4-clip normal reference cost
  essentially nothing at frame level.

## Stage 5 - anomalous boxes, subset (tau = 1.5)
- GT-gated and blind modes give IDENTICAL output: 307 frames / 408 boxes, zero boxes on normal frames (no false
  positives at tau 1.5), coverage inside anomalous segments partial (clip 01: 30/120, 02: 75/86, 03: 56/146, 04: 146/150).
- Overlays (outputs/stage5_overlay_grid.jpg): boxes sit on the cyclists / skater / cart; a second cyclist in clip 03
  is missed in some frames -> relies on SAM2 propagation / later prompts.
- tau = 1.0 (blind): 410 frames / 573 boxes; GT-gated 407 / 570 -> only 3 normal frames get a box (3/188 normal frames),
  while anomalous-frame coverage rises from 307 to 407 of 502. Both tau values are kept as runs (1.5 = paper, 1.0 = tuned).

## Colab GPU run #1 (T4, SAM2 Base+ @1024, 11 Nov 18:45-19:05)
- Stage 3 crashed on Colab's numpy 2.4 (assigning a 1x1 array into a scalar slot in extract_velocity) -> fixed.
- The authors' compute_tbdc_rbdc.py crashes when a detections file has one row (np.loadtxt returns 1-D) -> wrapper
  scripts/run_tbdc_rbdc.py forces ndmin=2 and a headless backend; stage7 now clears stale per-clip files first.
- SAM2 init_state offloaded video/state to CPU even on GPU -> 0.58 FPS on T4; now offload only on CPU.
- Oracle prompts, ALL 12 clips, Base+@1024: RBDC 92.36 / TBDC 93.36 (paper TAO: 83.6 / 93.2).
- Event mini-set, prompt set v2 (ensemble), GPU: X-CLIP 75.0 % acc / macro-F1 0.708 (mean), 72.5 % (max);
  CLIP frame-average 75.0 % / 0.757 (mean), 77.5 % / 0.782 (max). v1 -> v2: +17.5 points for X-CLIP; the
  non-temporal baseline benefits as much, so the temporal model's edge is not demonstrated on this 40-clip set.

## Colab GPU run #2 (T4), full Ped2: 16 train / 12 test clips, RAFT flow, authors' boxes
- Stage 3 on GPU: 0.30 s/frame test, 0.15 s/frame train (CLIP crops dominate), 28 clips in 17 min.
- Frame-level AUC (all clips): velocity+deep 95.62 micro / 96.21 macro; velocity+pose+deep 95.14 / 96.76.
  AI-VAD (FlowNet2): 99.1 -> ~3-point cost attributable to the flow substitution. The CPU 4-clip subset (98.6) was
  optimistic because clips 1-4 are the easy ones.
- Stage 5, tau 1.5: GT-gated 612 frames / 757 boxes; blind 615 / 762 -> 3 false frames out of 362 normal frames.
  Per-clip coverage: 01 33/120, 02 76/86, 03 62/146, 04 146/150, 05 62/129, 06 118/159, 07 30/135, 08 29/180,
  09 39/120, 10 11/150, 11 6/180, 12 0-1/93. Clips 10-12 are under-prompted -> SAM2 propagation and tau 1.0 matter.

## Stage 6-8 - full TAO-EC pipeline (our prompts, tau 1.5, SAM2-Tiny@512, CPU) on test clips 1-4
- SAM2: clip 03 1415 s (5 objects), clip 04 1048 s (2 objects); 690 frames in 3297 s (0.21 FPS).
- Pixel (mean over GT-anomalous frames): AUROC 88.79 / AP 57.54 / PR-AUC 57.50 / F1 35.52.
  Paper (12 clips): 75.11 / 50.78 / 72.97 / 64.12. Oracle prompts on the same clips: 99.35 / 90.90 / 90.90 / 64.75.
- Object level (authors' script, score = 1): RBDC 38.29 / TBDC 55.48 (paper 83.6 / 93.2; oracle 98.9 / 99.2).
- Objects per clip 2 / 4 / 5 / 2 vs. 1 / 1 / 2 / 2 anomalies -> suspected duplicate tracks of the same object (new id
  created after a prompt gap > k frames); duplicates do not hurt pixel metrics (max over objects) but are false
  positives for RBDC/TBDC. Under investigation (mask visualisations, per-object montages).
- Stage 8 (X-CLIP, prompt ensemble v2): 12/13 tracked objects -> "bicycle", clip 04 obj 0 -> "vehicle" (the cart,
  correct); 0.92 s per object on CPU vs 2.87 s for the CLIP-average baseline, which also labels 4 objects "walking".
- Object-level levers on the same masks (clips 1-4): detection score = mean mask logit instead of the constant 1 the
  authors' export writes -> RBDC 38.3 -> 49.2, TBDC 55.5 -> 75.9. Duplicate-track suppression at export (IoU > 0.5
  between ids in a frame): no effect (49.4 / 76.0) -> the extra ids are distinct regions, not stacked masks.
  NMS instead of union merging in Stage 5 does not reduce planner object counts either (clip 03: 6 vs 5).
- Planner analysis (scripts/check_plan.py): long-memory id reuse removes one duplicate (clip 03: 5 -> 4 objects);
  first prompt frames 70 / 99 / 32 / 33 while GT anomalies in clips 03-04 start at frame 1 -> backward propagation
  (TAO-EC addition) should recover ~30 frames per clip. v2 run launched: reuse + bidirectional, tau 1.5, Tiny@512.

## Demo 2 - Ped2 test clip 01 (180 frames) with training clip 01 as normal reference, CPU (shared with SAM2 job)
- Anomaly flagged in 57 frames starting at frame 60 (GT: 61-180); 5 tracked ids, all "bicycle" (0.91-0.96) - again
  several ids on the same cyclist; SAM2 734 s; features 4952 s because two CPU jobs ran concurrently.
- Root cause of duplicate ids (outputs/viz_prompts_gt_tau1.5_clip02.jpg): the same cyclist re-created at frames
  99 / 101 / 106 / 118 - a cyclist moves 5-8 px per frame, so after a prompt gap of a few frames it is > 20 px from
  its last box with IoU < 0.3 and Algorithm 1 declares a new target. Fix (TAO-EC, deviation 9): when matching a box
  to an existing object's last box, scale the allowed centre distance with the frame gap (20 px/frame, cap 80 px).
  Planner objects clips 1-4: 2/4/5/2 -> 1/3/3/2 (GT: 1/1/2/2; oracle prompts unchanged). Remaining extras are
  pedestrians walking beside cyclists whose detector box includes part of the bicycle (scorer false positives).

## v2 tracker (gap-scaled id reuse + backward propagation), clips 1-4, Tiny@512, CPU (1316 s, 0.52 FPS)
- Objects 1 / 3 / 3 / 2 (v1: 2 / 4 / 5 / 2). Pixel AUROC 98.28 / AP 65.84 / PR-AUC 65.81 / F1 39.75
  (v1: 88.79 / 57.54 / 57.50 / 35.52) - backward propagation recovers the frames before the first prompt.
- Object level dropped: RBDC 33.1 / TBDC 52.9 (v1 with logit: 49.2 / 75.9). Two causes seen in the masks:
  (a) the two pedestrian tracks of clip 03 now span 150 / 122 frames; (b) objects first prompted at the frame border
  (clip 02: cyclist entering from the left) were propagated backwards into frames where they do not exist -> junk
  masks at the image edge (outputs/viz_gt_tau1.5_tiny_512_v2_clip02.jpg).
- TAO-EC label rejection: X-CLIP labels clip 03's pedestrian tracks "walking" (0.46 / 0.51) while every cyclist /
  cart track is "bicycle" / "vehicle". Dropping tracks labelled "walking" (stage7 --drop-labels walking):
  RBDC 33.1 -> 52.1, TBDC 52.9 -> 63.0, AP 65.8 -> 71.8, F1 39.8 -> 44.6 (AUROC 98.3 -> 93.8: frames whose only
  mask was a rejected track become empty). The zero-shot label doubles as a false-positive filter - no training.
- Entry filter (stage7 --entry-filter 4): objects whose first prompt box touches the frame border keep no masks
  before their first prompt frame (deviation 11, applied at export; results below).
- v2 variants (clips 1-4, logit scores): plain RBDC 34.2 / TBDC 54.0, AUROC 98.3 / AP 65.8 / F1 39.8;
  + entry filter: 49.2 / 69.3, 97.7 / 67.7 / 40.4;  + entry filter + "walking" rejection: 60.6 / 72.2,
  93.0 / 71.8 / 45.2.  Released configuration (v1, score = 1): 38.3 / 55.5, 88.8 / 57.5 / 35.5.  Paper: 83.6 / 93.2.

## Colab GPU run #2, Stage 6-7 (v1 tracker, score = 1, SAM2 Base+@1024, ALL 12 clips)
- SAM2: 12 clips in 1707 s (1.18 FPS on the T4 after the offload fix); objects per clip 2/4/5/2/1/4/3/3/3/1/0/0.
- GT-gated and blind runs identical. Pixel AUROC 52.79 / AP 32.15; RBDC 35.5 / TBDC 50.1 (paper 75.1 / 50.8; 83.6 / 93.2).
  Clips 10-12 have 0-1 tracks at tau 1.5, and the paper protocol scores a GT-anomalous frame without prediction as 0,
  which pulls the 12-clip mean far below the 4-clip CPU figure (88.8). The v2 pass (logit scores, id reuse, backward
  propagation, entry filter, label rejection) and a tau 1.0 run are the planned remedies on Colab.
- Oracle prompts, 12 clips, Base+@1024 (pixel line now printed): AUROC 97.11 / AP 83.17; RBDC 92.36 / TBDC 93.36.
- Stage 8 on the 12-clip v1 run: 28 tracks, 0.07 s/object on T4; labels bicycle (most), skateboard (clip 08 x2,
  clip 07 x1), vehicle (clip 04 cart), walking (3: clips 02 and 10 = pedestrian false positives). Confirms the label
  set generalises to clips never seen on the laptop.
- Event mini-set v2 on GPU: X-CLIP 75.0 / 0.708 (mean), 72.5 / 0.678 (max); CLIP-avg 75.0 / 0.757, 77.5 / 0.782 -
  identical to the first GPU run (deterministic).

## Ablation: v2 without backward propagation (id reuse only), clips 1-4, Tiny@512, CPU (977 s, 0.71 FPS)
- Objects 1 / 3 / 3 / 2 (same as v2). Pixel AUROC 88.72 / AP 62.30 / F1 37.80; RBDC 49.8 / TBDC 72.0 (logit).
- Reading of the full ablation (clips 1-4, logit scores unless stated):
    released Alg. 1 (v1, score 1)      88.8 / 57.5 / 35.5   38.3 / 55.5
    v1 + logit scores                  88.8 / 57.5 / 35.5   49.2 / 75.9
    + gap-scaled id reuse (no bidir)   88.7 / 62.3 / 37.8   49.8 / 72.0   <- fewer duplicate ids: AP +4.8
    + backward propagation             98.3 / 65.8 / 39.8   34.2 / 54.0   <- pixel AUROC +9.6, but border junk
    + entry filter                     97.7 / 67.7 / 40.4   49.2 / 69.3   <- junk removed, object level restored
    + zero-shot label rejection        93.0 / 71.8 / 45.2   60.6 / 72.2   <- pedestrian tracks dropped
  Backward propagation is worth it for pixel metrics only together with the entry filter; label rejection is the
  single largest object-level gain and costs nothing (labels are computed anyway).
- Label interaction: without backward propagation the clip-03 pedestrian tracks are short (118 / 90 frames) and X-CLIP
  calls them "bicycle" at 0.55 / 0.60 (a cyclist is in the crop context); with backward propagation they span
  150 / 122 frames and are called "walking" (0.46 / 0.51) -> label rejection only fires on the bidirectional run.
  Confidence < 0.65 marks every doubtful track in both runs; a confidence threshold is a possible second filter.

## Colab results ingested (outputs/colab/, TAO-EC_results (2).zip)
- 12-clip v1 pixel F1 16.7, oracle F1 54.3 (not visible in the notebook grep). All other numbers as logged above.
- GPU demos (SAM2 Base+@1024): fall clip 160 frames in 142 s total (1.42 FPS;
  SAM2 65 s), object 0 "fall" 0.86; Ped2 clip 01 180 frames in 475 s
  (0.43 FPS), 7 ids on one cyclist with the v1 tracker (labels bicycle x5, skateboard 0.35, walking 0.49).
  CPU equivalents: 2028 s / 0.13 FPS and 5723 s. Videos re-encoded to Desktop: TAO-EC_colab_demo_{fall,ped2}.mp4.

## 12 Nov - results dashboard (web UI), no pipeline change
- Added `tao_ec/export.py` + 6 lines in `scripts/demo.py`: after the annotated render the demo now also writes
  `overlays.json` (per frame, per object: bbox, mask area, mask polygons from cv2.findContours), `input_h264.mp4`
  and `annotated_h264.mp4` (imageio-ffmpeg libx264; OpenCV's mp4v is not playable in browsers) and `fps` / `normal`
  in results.json. Detection, scoring, filtering, SAM2 and X-CLIP are untouched.
- `web/server.py` (FastAPI + uvicorn + python-multipart, installed in .venv) and `web/static/` (vanilla JS, Chart.js
  vendored). Start: `start_dashboard.bat` -> http://127.0.0.1:8000. Analyses run `scripts/demo.py` as a subprocess;
  progress is parsed from its stdout. Finished runs under outputs/demo_* and outputs/colab/.../demo_* are registered
  as read-only history records (H.264 copies created lazily on first open; runs older than today have no overlays,
  so only the rendered video is shown for them). Benchmarks page reads outputs/metrics, outputs/scores,
  outputs/events (local + Colab) and the authors' / AI-VAD reported numbers; timings table is the DEVLOG values.
- Verified: all pages rendered in headless Chrome (outputs/web/shots/*.png); end-to-end upload of
  fall-01-cam0-rgb.mp4 with --max-frames 20 through the UI -> done in 283 s, overlays drawn live on the original
  video (4 tracks, 12 prompts); record then deleted via the API. A 20-frame normal reference flags every frame, as
  expected - the upload test only validated the plumbing.
- `outputs/demo_fall_web`: full fall demo re-run (same args as demo_fall_rgb) with the overlay export, so the
  dashboard has one real record with live masks. Event scores are labelled as zero-shot similarities everywhere.
