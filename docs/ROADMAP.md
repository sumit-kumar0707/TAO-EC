# TAO-EC: Event-Aware Granular Video Anomaly Detection and Classification
## Analysis and Implementation Roadmap

Project folder: `C:\Users\SUMIT\TAO-EC`
Base paper: Huang et al., *Track Any Anomalous Object: A Granular Video Anomaly Detection Pipeline*, CVPR 2025 (arXiv 2506.05175).
Official code: https://github.com/yu2hi13/TAO (cloned, untouched, in `TAO/`).

---

## 0. Verdicts up front

| Question | Answer |
|---|---|
| Does TAO need gradient training / fine-tuning? | **No.** The paper's "partial fine-tuning" is fitting a 2-component Gaussian Mixture on normal-video velocity features and building nearest-neighbour (kNN) indexes over normal-video CLIP / pose features. No optimizer, no loss, no backward pass anywhere in the code. |
| Can it run inference-only on this CPU-only laptop? | **Yes, with three substitutions** (FlowNet2 -> RAFT/OpenCV flow, Detectron2 -> torchvision Mask R-CNN R50-FPN, faiss-GPU -> faiss-cpu). Everything else (CLIP ViT-B/16, GMM, kNN, SAM2) runs on CPU. |
| Will we reproduce the paper's exact numbers? | **No, and we will not claim to.** The optical flow network differs, the repo's box-extraction threshold (9 on a 2-term sum) differs from the paper (tau = 1.5), and the pixel/object evaluation helpers they used (`UCSDped_dataset.py`, GT track files) are not in the repo. We will report our own numbers next to the paper's with the deviations listed. |
| Zero-shot video classifier | **X-CLIP** (`microsoft/xclip-base-patch32`, Kinetics-400, 8 frames @ 224x224, ~0.2 B params) as primary; `microsoft/xclip-base-patch16-zero-shot` (32 frames) as an ablation. No training. Capability on "falling / fighting / road accident" is **unverified** and will be measured, not assumed. |
| Hardware | AMD Ryzen 5 5625U (6C/12T), 15.3 GB RAM, **no NVIDIA GPU** (AMD iGPU unusable by PyTorch on Windows), 157 GB free. Python 3.10.0, torch 2.7.0+cpu already present. |

---

## 1. Paper analysis (what TAO actually does)

Four stages, Fig. 2 / Sec. 3 of the paper:

1. **Bounding-box extraction** - a pre-trained object detector `D(f)` gives boxes `b_i` for every frame (Eq. 1).
2. **Anomalous-box extraction** - an object-centric VAD scorer gives `s_i = A(b_i)` from velocity, pose and deep (CLIP) features; keep `B_anomaly = { b_i | s_i > tau }` (Eq. 2-3). The scorer is the attribute-based method of Reiss & Hoshen (AI-VAD, ref [43]).
3. **Robust filtering (Algorithm 1)** - a true anomalous box must re-appear (IoU > h) in at least `m` of the surrounding `k` frames; boxes inherit object labels from the previous `k` frames or get a new label if confirmed by the next `k` frames; prompts are saved every `l` frames. Paper values: k = 5, m = 3, h = 0.2, l = 5 (Ped2) / 15 (ShanghaiTech), tau = 1.5 (Ped2) / 1.6 (ShanghaiTech).
4. **SAM2 inference** - box + centre point prompts `I = {(c_j, b_j, f_i)}` go to SAM2 (Hiera Base+ weights, frozen), which propagates masks over the whole clip: `S = M(I)` (Eq. 4-5).

Paper results to compare against (UCSD Ped2): Pixel-AUROC 75.11, Pixel-AP 50.78, Pixel-AUPRO 72.97, Pixel-F1 64.12, RBDC 83.6, TBDC 93.2. ShanghaiTech: RBDC 62.1, TBDC 85.4. Ablation without tracking + filtering: Pixel-AUROC 41.72.

Things the paper states that matter for us: SAM2 Tiny/Small/Base+/Large all work ("effectiveness is not dependent on backbone capacity", Fig. 6) - so SAM2 **Tiny** is a legitimate CPU choice. Performance is stable for tau in [1.0, 1.9] (Fig. 5).

---

## 2. Official repository inspection (verified by reading the code)

```
TAO/
  README.md                       two-environment setup: Py3.7 + torch 1.12 cu102, and a SAM2 env
  data/extract_frames.py          video -> jpg frames; HARD-CODED absolute path to the authors' server
  data/count_frames.py            cumulative frame counts -> train/test_clip_lengths.npy
  pre_processing/flows.py         FlowNet2 optical flow  (CUDA-only custom ops: correlation, resample2d, channelnorm)
  pre_processing/bboxes.py        Detectron2 Mask R-CNN R50-FPN boxes -> ped2_bboxes_{train,test}.npy
  pre_processing/video_dataset    dataset class (file has no .py extension; it is AI-VAD's video_dataset.py)
  extract_anomalous_boxes/
    models/models.py              OpenAI CLIP ViT-B/16 image encoder (clip.load("ViT-B/16"))
    feature_extraction.py         per-box CLIP features + per-box flow "velocity" histogram (bins=1 for Ped2)
    score_calibration.py          leave-one-video-out kNN distances on training set (faiss GPU)
    evaluate.py                   GMM(2) on velocity + kNN on CLIP/pose -> frame-level AUC (faiss GPU, cuda:5)
    getbox_ped2.py                writes anomalous boxes per test clip to pkl (faiss GPU, cuda:6)
    extracted_features/ped2/{train,test}/pose.npy   PROVIDED pose features (AlphaPose) for Ped2
  robust_filtering.py             Algorithm 1 AND SAM2 prompting/propagation (sam2_hiera_base_plus, cuda:5)
  sam2_inference.py               simpler SAM2 script: all anomalies as one object id (sam2_hiera_large, cuda:8)
  Benchmark_Metrics/pixel_level/  pixel AUROC/AP/AUPRO/F1 (needs UCSDped_dataset.py - NOT in repo)
  Benchmark_Metrics/object_level/ RBDC/TBDC (needs GT track csv produced by a notebook)
```

Findings that are not in the README:

* **No TAO-specific trained weights exist, because there is nothing trained.** `evaluate.py` fits `GaussianMixture(n_components=2)` on training velocity features and uses `faiss.IndexFlatL2` nearest-neighbour search for CLIP and pose features. That is the whole "partial fine-tuning".
* **External weights needed:** FlowNet2 checkpoint (Google Drive), Detectron2 `mask_rcnn_R_50_FPN_3x` COCO weights, OpenAI CLIP ViT-B/16 (auto-download), SAM2 checkpoints (official SAM2 repo). Pose features for Ped2 are shipped in the repo.
* **Pre-computed Ped2 detections** are offered on Google Drive (folder `1BnjzuwxyXio2sNU_4w7rlTw4PcURlq_R`, same folder AI-VAD uses). If reachable they let us skip running a detector on the benchmark; we will still run our own detector for the demo on new videos.
* **Hard-coded paths and GPUs everywhere**: `/data/cxli/yuzhi/...`, `cuda:5`, `cuda:6`, `cuda:8`, `CUDA_VISIBLE_DEVICES="5"`. Every script must be adapted.
* **`getbox_ped2.py` only emits boxes on frames whose ground-truth frame label is anomalous** (`if test_dataset.all_gt[i] == 1`). In other words the released box-extraction step uses frame-level GT to decide *which frames* to process. We will implement both modes (GT-gated, to match the released code; and fully blind, which is what a real deployment needs) and report both.
* **Threshold mismatch**: the paper says tau = 1.5; the code uses `threshold = 9` on `norm_velocity + norm_deep_features` (pose is *not* used in the box score). We will expose the threshold as a parameter.
* **`robust_filtering.py` is the real pipeline**: it implements Algorithm 1 *and* calls the SAM2 video predictor (box + centre point prompts, global re-prompt every 5 frames). `sam2_inference.py` is a cruder alternative. We will port `robust_filtering.py`.
* **Missing modules**: `UCSDped_dataset.py` (pixel-level evaluation) and the GT track generation are not provided; we must write them from the UCSD Ped2 ground-truth masks (`Test*_gt/*.bmp`) and `ped2.mat`.
* Repo targets **Python 3.7 / torch 1.12**. We will use one modern environment (Python 3.10, torch 2.7 CPU) because the only reason for the old environment was FlowNet2, which we are replacing.

---

## 3. Inference-only, CPU-only implementation plan (component by component)

| Stage | Original | Our implementation | CUDA? | Deviation from paper |
|---|---|---|---|---|
| Frames | OpenCV frame dump | same (`cv2`) | no | none |
| Object boxes | Detectron2 Mask R-CNN R50-FPN (COCO) | **torchvision `maskrcnn_resnet50_fpn` (COCO)** - same architecture family, pip-only; plus the authors' pre-computed Ped2 boxes if the Drive link works | no (slow: ~1-2 s/frame at 360x240) | detector weights differ from Detectron2's -> boxes differ slightly |
| Optical flow | FlowNet2 (custom CUDA ops) | **torchvision RAFT-small** (CPU, ~0.3-0.5 s/frame) with **OpenCV DIS/Farneback** as a fast fallback | no | **different flow network** -> velocity feature values differ (same histogram definition) |
| Deep features | OpenAI CLIP ViT-B/16 | **`openai/clip-vit-base-patch16` via transformers** (same weights) | no | none |
| Pose features | AlphaPose (not in repo) | use the **provided `pose.npy`** for Ped2; **omit pose for new videos** (the released box score already ignores pose) | - | pose unavailable on new videos |
| Scoring | GMM + faiss-GPU kNN | GMM (sklearn) + **faiss-cpu** (exact L2, identical results) | no | none |
| Robust filtering | Algorithm 1 | port of `robust_filtering.py` logic | no | none |
| Segmentation + tracking | SAM2 Hiera Base+ (frozen) | **SAM2.1 Hiera Tiny** on CPU (paper shows all sizes work); Base+ for the final numbers if time allows | no (~1-3 s/frame Tiny) | smaller backbone |
| Pixel metrics | their script (helper missing) | our `UCSDped_dataset` + same sklearn metrics | no | none |
| RBDC/TBDC | their `compute_tbdc_rbdc.py` | reuse it; write GT-track extraction from Ped2 masks | no | none |
| **Event classification (new)** | - | **X-CLIP zero-shot** on per-object clips | no (~1-2 s/clip) | new module |

Install profile: one venv, `torch==2.7.0+cpu`, `torchvision==0.22.0+cpu`, `transformers`, `sam2` (PyPI 1.1.0, CUDA extension skipped), `faiss-cpu`, `opencv-python`, `scikit-learn`, `scipy`, `av`, `huggingface_hub`.

---

## 4. Zero-shot event classifier

**Choice: X-CLIP (Microsoft, ECCV 2022) via transformers.**
* `microsoft/xclip-base-patch32`: Kinetics-400, 8 frames @ 224x224, ~0.2 B params (about 800 MB fp32 download). Top-1 80.4 on K400 (supervised).
* `microsoft/xclip-base-patch16-zero-shot`: 32 frames; reported zero-shot top-1 44.6 (HMDB-51), 72.0 (UCF-101), 65.2 (Kinetics-600). Heavier (32 frames) - ablation only.
* Usage (from the HF docs, verbatim pattern): `processor(text=[prompts], videos=list(frames), return_tensors="pt", padding=True)` -> `model(**inputs).logits_per_video.softmax(dim=1)`.
* It is temporal (cross-frame attention + video-specific prompting), which satisfies the "multiple consecutive frames, not a single image" requirement.

**Honest capability notes (to verify in Stage 8, not assume):**
* Kinetics-400 has no "falling down", "fighting", or "road accident" class. Zero-shot works through the text encoder, so prompts like "a person falling down", "two people fighting", "a car crash" are *plausible* but their accuracy must be measured on labelled clips.
* Ped2 anomalies are bikers, skateboarders and small vehicles on a walkway, at 240x360 resolution; a tracked-object crop can be ~30x60 px. We will classify (a) the object crop with context padding and (b) the whole frame region, and report which works.
* Baseline for comparison: per-frame CLIP (`openai/clip-vit-base-patch16`) with averaged image embeddings - non-temporal, so it shows what the temporal model adds.

Prompt sets:
* Ped2 set: "a person walking", "a person riding a bicycle", "a person skateboarding", "a small vehicle driving".
* Event set: "a person falling down", "people fighting", "a road accident", "a person walking normally", plus "something else".

---

## 5. Datasets and supervision

* **UCSD Ped2** - `http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz`, verified reachable, **706 MB** (contains Ped1 + Ped2). 16 train / 12 test clips, 240x360, with per-frame **pixel masks** for the test anomalies (`Test*_gt/*.bmp`) and frame labels (`ped2.mat`, shipped with AI-VAD; we will regenerate from the dataset's own `.m` file if missing).
* **Event-classification test set** - UCF-Crime (full ~128 GB) and XD-Violence (~ tens of GB) are far too large. Recommendation:
  1. A **curated mini-set of 5-10 short clips per class** (fall, fight, road accident, normal), taken from UCF-Crime's per-class folders (official distribution is split per category, so only the needed categories are fetched) - target < 2 GB. Exact sizes to be checked at download time.
  2. **UR Fall Detection Dataset** (small, tens of fall / ADL sequences) for the "person falling" class if UCF-Crime falls are too few.
  3. Optionally RWF-2000 for fights (two classes, ~2000 clips) - only if a bigger fight set is needed.
* **Supervision mismatch (important for the report):** Ped2 gives *where* and *when* (pixel masks + frame labels) but never *what kind* of event; UCF-Crime / XD-Violence give a *video-level* (weak) event label but **no pixel masks and no boxes**. Therefore: pixel/RBDC/TBDC metrics are computed only on Ped2; event accuracy / precision / recall / F1 / confusion matrix are computed only on the event set against its clip-level label. No single dataset can score both halves of TAO-EC jointly.

---

## 6. Hardware and storage budget (CPU-only)

Rough CPU times for Ped2 (2010 train + 2010 test frames, 360x240), estimates to be replaced by real timings:
* Frame extraction: < 1 min. RAFT-small flow: ~20-40 min for both splits (OpenCV DIS: ~1 min).
* torchvision Mask R-CNN boxes: ~1-2 h for both splits (skip for the benchmark if pre-computed boxes download).
* CLIP ViT-B/16 on ~10-15k object crops: ~10-20 min. GMM + kNN: seconds.
* SAM2.1 Tiny propagation over 12 test clips (2010 frames): ~1-1.5 h. Base+: ~3-4 h.
* X-CLIP on a few hundred object clips: minutes.
Storage: dataset 0.7 GB (+ ~0.5 GB frames/flows), CLIP 0.6 GB, SAM2 Tiny 0.15 GB / Base+ 0.3 GB, Mask R-CNN 0.17 GB, X-CLIP 0.8 GB, event mini-set <= 2 GB. **Total ~5 GB** of 157 GB free. RAM: 15 GB is enough; SAM2 video state for a 180-frame 240x360 clip is small.

---

## 7. Novelty check (literature found so far)

Closest existing work (none combines object-centric VAD -> SAM2 pixel tracking -> per-tracked-object *temporal* zero-shot classification):
* Guided Zero-Shot Anomaly Explanation for Anonymized Crowd Video Monitoring (arXiv 2610.32073) - SAM2 + Grounding DINO for anonymisation, **CLIP (image) zero-shot categorisation on whole frames**.
* Real-Time VAD Using YOLO Pose and CLIP-Based Semantic Scoring (arXiv 2608.31074) - pose detector + **image-CLIP** prompt scoring.
* A Unified Reasoning Framework for Holistic Zero-Shot Video Anomaly Analysis (NeurIPS 2025, arXiv 2511.00962) - VLM (Qwen2.5-VL) does detection + anomaly-type + **temporal** localisation; no pixel masks, no object tracking.
* AnyAnomaly (arXiv 2503.04504), ASK-HINT (WACV 2026), LAVIDA, NOVA, Probe-VAD - training-free / zero-shot VAD with VLMs; none produce per-object pixel tracks with a per-track event label.
* TAO itself (CVPR 2025) - localises and tracks anomalous objects but never says *what* the anomaly is.

Position to defend (incremental, not a new model): "TAO-EC attaches a *what* to TAO's *where/when* by classifying each tracked anomalous object's clip with a temporal zero-shot video-text model, with no training." Claim strength depends on Stage 8 measurements. This check used two web searches; a fuller search (arXiv listing for "SAM2 anomaly" and "X-CLIP anomaly") is scheduled before the report.

---

## 8. Implementation roadmap (small stages, each runnable and verifiable)

```
TAO-EC/
  TAO/            official clone (read-only reference)
  tao_ec/         our package: adapted, path-free, CPU-safe modules
  scripts/        one script per stage, run in order
  data/           datasets (data/ped2/...)
  checkpoints/    downloaded weights
  outputs/        features, boxes, masks, metrics, demo videos
  docs/           this roadmap, report notes
  requirements.txt
  .venv/
```

| Stage | What | Verifies |
|---|---|---|
| 0 | venv + pinned CPU dependencies, `scripts/check_env.py` | all imports load, CPU thread count |
| 1 | download Ped2 (706 MB), extract frames, clip-length files, frame GT from the dataset | folder layout identical to what `TAO/` scripts expect |
| 2 | boxes: try the authors' pre-computed `ped2_bboxes_*.npy`; else torchvision Mask R-CNN | box count per frame, overlay images |
| 3 | optical flow (RAFT-small / DIS) + CLIP ViT-B/16 per-box features + velocity histograms | `extracted_features/ped2/{train,test}/{velocity,deep_features}.npy` |
| 4 | score calibration + GMM/kNN scoring (faiss-cpu) -> frame-level AUC (sanity: AI-VAD reports ~99 on Ped2 with FlowNet2) | our AUC vs 99.1 |
| 5 | anomalous-box extraction (GT-gated mode and blind mode), threshold as parameter | per-clip pkl like `getbox_ped2.py` |
| 6 | robust filtering (Algorithm 1) + SAM2.1 Tiny propagation on CPU | masks per frame per object id |
| 7 | pixel metrics (AUROC/AP/AUPRO/F1) + RBDC/TBDC via their script | our table vs paper table |
| 8 | per-object clip extraction + X-CLIP zero-shot (+ CLIP frame-average baseline) on Ped2 object types | accuracy vs the visually obvious Ped2 classes |
| 9 | event mini-set download + evaluation (accuracy/P/R/F1/confusion) | honest capability numbers |
| 10 | demo: video in -> boxes, masks, ids, event label + confidence, time/FPS -> annotated mp4 | instructor demo |
| 11 | report: deviations, timings, results, novelty statement | final write-up |

---

## 9. Known risks

* `pip install sam2` on Windows may try to build the optional CUDA extension; it is allowed to fail (fallback: `transformers` Sam2 video model).
* The authors' Google Drive box files may be unreachable without a browser; fallback is running torchvision Mask R-CNN (1-2 h CPU).
* Without FlowNet2 the velocity feature changes; frame-level AUC may drop below AI-VAD's 99.1. That is a reportable deviation, not a failure.
* Tiny Ped2 objects may be too small for X-CLIP; the context-padded crop variant exists for this reason.
