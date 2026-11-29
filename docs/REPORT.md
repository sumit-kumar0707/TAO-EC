# TAO-EC: Event-Aware Granular Video Anomaly Detection and Classification
### Project report (draft - numbers marked [TBD] are filled from outputs/ as runs complete)

Sumit Kumar (2301220), IIIT Guwahati. Base paper: Huang et al., *Track Any Anomalous Object: A Granular Video Anomaly
Detection Pipeline*, CVPR 2025. Official code: github.com/yu2hi13/TAO.

## 1. Problem and objective
Video anomaly detection (VAD) models say *when* something unusual happens; object-centric ones add *which object*; TAO
adds *which pixels* by linking anomaly scores to SAM2 segmentation and tracking. None of them say *what* the anomaly
is. TAO-EC reproduces TAO inference-only on a CPU laptop and adds a zero-shot temporal event classifier (X-CLIP) on
every tracked anomalous object, with no training or fine-tuning of any model.

## 2. Method
**TAO stages (reproduced).** (1) object boxes from a COCO Mask R-CNN; (2) attribute-based anomaly score per box
(velocity from optical flow, pose, CLIP appearance features) against normal footage - Gaussian mixture for velocity,
nearest-neighbour distance for the others; keep boxes with score > tau; (3) robust filtering: boxes must persist across
k = 5 frames (IoU > 0.2 in >= 3 of them) to become tracked objects, re-prompted every 5 frames; (4) SAM2 propagates
box + centre-point prompts into pixel masks for the whole clip.
**Extension.** Each tracked object yields a sequence of context-padded crops; X-CLIP (Kinetics-400 pre-trained,
8 frames) scores the sequence against text prompts for the event vocabulary (prompt ensembling, 2-4 phrases per class);
the class with the largest probability mass is the event label, its mass the confidence. Baseline: CLIP image-text
similarity averaged over the same frames (no temporal modelling).

## 3. What the official code actually contains (findings)
* "Partial fine-tuning" = fitting GMM + kNN indexes on normal-video features; no gradient training exists.
* CUDA-only dependencies (FlowNet2 custom ops, faiss-GPU), hard-coded server paths and GPU ids, missing helper files
  (`UCSDped_dataset.py`, GT track generation), and a box-extraction script that only processes GT-anomalous frames.
* Authors' pre-computed Ped2 boxes are available (Google Drive) - used here for the benchmark; our torchvision detector
  reproduces 97.7 % of them (IoU > 0.5) and is used for new videos.

## 4. Implementation (CPU-only laptop: Ryzen 5 5625U, 15 GB RAM, no NVIDIA GPU)
| Component | Paper | Ours | Why |
|---|---|---|---|
| Optical flow | FlowNet2 @1024x768 | RAFT-small @360x240 (0.29 s/frame) | FlowNet2 needs CUDA kernels |
| Detector | Detectron2 R50-FPN | authors' boxes / torchvision R50-FPN | pip-only; same architecture |
| kNN | faiss-GPU | faiss-cpu | identical exact search |
| SAM2 | Hiera Base+ @1024 | Hiera Tiny @512 on CPU; Base+ @1024 on Colab GPU | 25 s/frame -> 3 s/frame |
| tau | 1.5 (code: 9 on a different scale) | 1.5, parameter | paper formulation |
| Normal reference | 16 training clips | 4 training clips (CPU run) / 16 (GPU run) | time |

## 5. Results
### 5.1 Ped2 anomaly scorer (frame-level AUC, sanity check)
Subset (train clips 1-4, test clips 1-4, CPU, RAFT flow): velocity+deep 98.64 micro / 99.46 macro; velocity+pose+deep 98.19 / 99.67. AI-VAD (FlowNet2, all clips) reports ~99.1.
### 5.2 Ped2 pixel- and object-level (paper protocol: metrics over GT-anomalous frames)
| Run | Pixel AUROC | AP | PR-AUC ("AUPRO" in the paper's script) | F1 | RBDC | TBDC |
|---|---|---|---|---|---|---|
| Paper (12 clips, GPU) | 75.11 | 50.78 | 72.97 | 64.12 | 83.6 | 93.2 |
| Oracle prompts (GT boxes -> SAM2 Tiny@512), clip 09 | 99.83 | 87.20 | 87.18 | 66.51 | 90.6 | 99.6 |
| Oracle prompts, clips 1-4 + 9 (CPU, Tiny@512) | 99.35 | 90.90 | 90.90 | 64.75 | 98.9 | 99.2 |
| TAO-EC GT-gated, tau 1.5, clips 1-4 (CPU, Tiny@512, v1 tracker) | 88.79 | 57.54 | 57.50 | 35.52 | 49.2 (38.3 with score=1) | 75.9 (55.5) |
| v1 + gap-scaled id reuse only (no backward propagation), logit scores | 88.72 | 62.30 | 37.80 | 49.8 | 72.0 |
| TAO-EC v2 tracker (gap-scaled id reuse + backward propagation), logit scores | 98.28 | 65.84 | 39.75 | 34.2 | 54.0 |
| v2 + entry filter (no pre-prompt masks for border-entering objects) | 97.74 | 67.67 | 40.36 | 49.2 | 69.3 |
| v2 + entry filter + zero-shot label rejection (tracks labelled "walking" dropped) | 93.02 | 71.80 | 45.18 | 60.6 | 72.2 |
| TAO-EC blind, tau 1.5, clips 1-4 | identical prompts to GT-gated (0 false boxes on normal frames) | | | | | |
| Oracle prompts, all 12 clips (Colab T4, Base+@1024) | 97.11 | 83.17 | 54.3 | 92.4 | 93.4 |
| TAO-EC v1 (released Alg. 1, score = 1), all 12 clips, Colab Base+, GT-gated = blind | 52.79 | 32.15 | 16.7 | 35.5 | 50.1 |
### 5.3 Event classification, 40-clip mini-set (clip-level labels)
| Classifier | Prompts | Accuracy | Macro-F1 | accident | fall | fight | normal |
|---|---|---|---|---|---|---|---|
| X-CLIP (mean over windows) | v1 (1/class) | 57.5 | 0.58 | 8/8 | 8/8 | 3/8 | 4/16 |
| X-CLIP (max over windows) | v1 | 60.0 | 0.62 | | | | |
| CLIP frame-average | v1 | 50.0 | 0.53 | | | | |
| X-CLIP (mean / max) | v2 (ensemble, GPU) | 75.0 / 72.5 | 0.71 / 0.68 | 7/8 | 8/8 | 3/8 | 15/16 |
| CLIP frame-average (mean / max) | v2 | 75.0 / 77.5 | 0.76 / 0.78 | | | | |
### 5.4 Per-object labels on Ped2 tracks (clips 1-4, v1 tracker)
13 tracked ids: 12 labelled "bicycle" (0.52-0.96), the cart in clip 04 labelled "vehicle" (0.60) - every label matches the object's visible type; X-CLIP 0.92 s/object on CPU vs 2.87 s for the CLIP-average baseline, which mislabels 4 ids as "walking".
### 5.4b Demo on UR Fall fall-01 (RGB view) with adl-01 as normal reference, CPU
Anomalous boxes only inside the fall segment (26/160 frames); the falling person is tracked and labelled "fall" with 0.94 / 0.91 confidence; 2554 s total on CPU (Mask R-CNN dominates).
### 5.5 Timings (measured)
| Component | CPU laptop (6 cores) | Colab T4 |
|---|---|---|
| Mask R-CNN R50-FPN detector | 3.0 s/frame | ~0.05 s/frame |
| RAFT-small flow | 0.29 s/frame | included below |
| Flow + velocity + CLIP features (~17 crops/frame) | 2-4 s/frame | 0.30 s/frame (test), 0.15 (train) |
| SAM2 Tiny@512 / Base+@1024 | 3 s/frame / 25 s/frame | - / 0.85 s/frame (1.18 FPS over 12 clips) |
| X-CLIP per tracked object | 0.5-0.9 s | 0.07 s |
| End-to-end demo, 160-frame clip (640x480) | 2028 s (0.13 FPS) | ~2 min |
Stage 3 for all 28 Ped2 clips: 17 min on the T4 (the CPU estimate was ~4 h).

## 6. Discussion
* Where the paper's gap comes from: with oracle prompts the SAM2 stage reaches RBDC 92.4 / TBDC 93.4 on 12 clips, above
  the paper; the full pipeline's object-level numbers are limited by prompt coverage (clips 10-12 get 0-1 tracks at
  tau 1.5) and by scorer false positives (pedestrians beside cyclists), not by segmentation or tracking.
* The ablation on clips 1-4 isolates each change: id reuse raises AP (+4.8), backward propagation raises pixel AUROC
  (+9.6) but needs the entry filter, and zero-shot label rejection is the largest object-level gain (RBDC 49 -> 61).
* Separation of supervision: Ped2 has masks but no event names; UCF-Crime / UR Fall have event names but no masks, so
  the two halves are evaluated on different data. No existing dataset supports a joint metric.
* Failure modes seen: single-prompt "normal" class, long clips with short events (mean pooling dilutes), stale SAM2
  masks after an object leaves the frame, CPU cost.
## 7. Novelty statement
Prior zero-shot anomaly categorisation uses image-CLIP on whole frames or large VLMs at clip level; TAO-EC attaches a
temporal zero-shot label to each SAM2-tracked anomalous object. Incremental integration; no new model.
## 8. Reproducibility
`README.md` lists every command; `docs/DEVLOG.md` lists every deviation and measurement; `notebooks/TAO_EC_colab.ipynb`
runs the full benchmark on a free GPU.
