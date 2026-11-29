# Measured results (copied from outputs/)

- `ped2_metrics/`: pixel AUROC/AP/F1 + RBDC/TBDC per run on UCSD Ped2 (CPU, SAM2 Tiny@512, clips 1-4).
  `gt_tau1.5_tiny_512` = released tracker (v1); `_v2nobidir` = + id reuse; `_v2/metrics_plain` = + backward
  propagation; `_v2/metrics_entry` = + entry filter; `_v2/metrics` = + label rejection (TAO-EC final).
  `frame_auc_cpu_4clips.json`: frame-level AUC of the attribute scorer.
- `colab/`: the same metrics on all 12 clips with SAM2 Base+@1024 on a Colab T4 (oracle prompts, released tracker)
  and the 12-clip frame AUC.
- `events/`: 40-clip event mini-set results (X-CLIP vs CLIP baseline) with confusion matrices, zero-shot labels
  of the Ped2 tracks, and the per-video `results.json` of the demo runs (fall clips, Ped2 clip 01).
- `figures/`: architecture figures, anomalous-box grid, SAM2 mask visualisations vs ground truth, X-CLIP montage.
- `dashboard/`: screenshots of the web dashboard.

All numbers are discussed in `docs/DEVLOG.md` and `docs/TAO-EC_Project_Report.docx`.
