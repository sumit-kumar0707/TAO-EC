# TAO-EC - presentation script (demo day)

Files to have open on the Desktop: `TAO-EC_slides.pptx` (12 slides), `TAO-EC_demo_fall.mp4`, `TAO-EC_demo_ped2_cyclist.mp4`.
PowerPoint is unlicensed on this laptop but the slideshow (F5) works; videos play in Movies & TV / VLC.

## 1. One-line pitch (slide 1-2)
TAO (CVPR 2025) finds *where* and *when* an anomalous object is, down to the pixel, by turning anomaly scores into
SAM2 tracking prompts. TAO-EC adds *what*: each tracked object is classified zero-shot by a temporal video-text model
(X-CLIP) - no training or fine-tuning anywhere, built on a laptop without a GPU, benchmarked on a free Colab T4.

## 2. The paper in 30 s (slide 3)
Detector -> per-object anomaly score (velocity / pose / CLIP vs. normal footage) -> keep s > tau -> robust filtering
(Algorithm 1: persist k = 5 frames) -> SAM2 box + point prompts -> pixel masks tracked through the clip.
Paper on Ped2: pixel AUROC 75.1, AP 50.8, F1 64.1; RBDC 83.6, TBDC 93.2.

## 3. What we found in the official code (slide 4) - instructors like this
No gradient training exists ("partial fine-tuning" = GMM + kNN on normal features). CUDA-only pieces, hard-coded GPU
ids and paths, two missing helper files, threshold 9 in code vs tau 1.5 in the paper, and the released box extraction
only looks at GT-anomalous frames. Our detector matches 97.7 % of the authors' released boxes.

## 4. Implementation (slide 5)
RAFT instead of FlowNet2, torchvision instead of Detectron2, faiss-cpu, SAM2-Tiny @512 on CPU / Base+ @1024 on T4,
tau exposed; single venv; per-clip resumable stages; same scripts run on CPU or GPU.

## 5. Results (slide 6) - say the numbers in this order
* Scorer sanity: frame AUC 95.6 / 96.2 on all 12 clips (AI-VAD with FlowNet2: 99.1 -> the flow swap costs ~3 points).
* Oracle prompts (perfect scorer) -> SAM2 stage alone: RBDC 92.4 / TBDC 93.4 on 12 clips (paper 83.6 / 93.2);
  pixel AUROC 99.4 / AP 90.9 but F1 ~65 = the ceiling set by the coarse Ped2 masks (paper F1 64.1 is at the same ceiling).
* Full TAO-EC pipeline, clips 1-4 on CPU: pixel AUROC 88.8 / AP 57.5 (above the paper's 75.1 / 50.8), F1 35.5,
  RBDC 49.2 / TBDC 75.9 with logit scoring (38.3 / 55.5 with the authors' constant score).
* v2 tracker and 12-clip GPU numbers: fill from slide 6 once the runs finish.

## 6. Failure analysis (slide 7) - the strongest slide
Show the clip-02 picture: the same cyclist became ids 0-3 because a fast object leaves the 20-px association radius
between sparse prompts. Fix: gap-scaled association (20 px per frame of gap). Second fix: backward propagation so
frames before the first prompt get masks. Remaining errors are scorer false positives (pedestrians beside cyclists).

## 7. Event classification (slide 8)
40 labelled clips (UR Fall + UCF-Crime subsets, 97 MB fetched by HTTP range requests). X-CLIP: 57.5 % with one
phrase per class -> 75 % with 2-4 phrases per class; accidents and falls ~8/8, fights weak; the non-temporal CLIP
baseline gains as much - say so.

## 8. Live demo (slide 9, 2 min)
Play `TAO-EC_demo_fall.mp4`: person walks (anomaly: no) -> falls -> mask + "id 0: fall 0.94".
Play `TAO-EC_demo_ped2_cyclist.mp4`: anomaly flagged from frame 60 (GT 61) -> cyclist mask, "bicycle 0.96".
If asked to run live: `.venv\Scripts\python scripts\demo.py --video <clip> --normal <normal clip> --out outputs\x --flow dis --sam2-size 512`
(35-40 min on this CPU - start it before the session or show the stored results.json).

## 9. Cost (slide 10) and limitations (slide 11)
Seconds per frame on CPU vs T4; the method is no-training, not no-compute. Limitations: not real-time, flow swap,
subset on CPU, needs normal footage of the same camera, stale SAM2 masks, two halves evaluated on different data.

## 10. Likely questions
* "Did you train anything?" No - GMM/kNN fitting on normal features is the paper's own procedure; everything else frozen.
* "Why not the paper's exact numbers?" Different flow network, SAM2 size/input, subset on CPU - all listed in DEVLOG.
* "What is new?" The per-object temporal zero-shot label + the two tracker fixes; prior zero-shot anomaly work labels
  whole frames (image-CLIP) or whole clips (VLMs).
* "Why X-CLIP and not a VLM?" 0.2 B params, 0.9 s per object on CPU, temporal; VLMs would not run on this laptop.
* "Why is F1 low when AUROC is high?" Tight SAM2 masks vs blob-like GT masks; same ceiling as the paper and the oracle.
