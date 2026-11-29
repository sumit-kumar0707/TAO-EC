# Colab: final GPU pass (after the current "Run cell and below" finishes and cell 11 downloads TAO-EC_results.zip)

The runs executing on Colab now use the OLD tracker (v1) and the OLD metric export (score = 1). The code zip on the
Desktop now contains the v2 tracker (gap-scaled id reuse, backward propagation, entry filter), mean-logit detection
scores, and zero-shot label rejection. To get the final numbers:

1. Re-run **cell 2** and upload the NEW `TAO-EC_code.zip` from the Desktop (it only replaces code; data and all
   finished outputs stay).
2. Add a new code cell after cell 6 (click "+ Code") and paste (order matters: stage 8 before stage 7, because the
   label rejection reads stage 8's predictions):
```
# v2 tracker on all 12 clips (GPU, Base+), per-object labels, then metrics for every run with logit scores
!python scripts/stage6_sam2.py --run gt_tau1.5 --model base_plus --tag _v2 2>&1 | grep -E 'clip|objects|done|Error'
!python scripts/stage8_events_ped2.py --run gt_tau1.5_base_plus_v2 2>&1 | grep -E '^clip|objects|STAGE'
for run in ['gt_tau1.5_base_plus', 'none_tau1.5_base_plus', 'gtmask_oracle_base_plus']:
    print('=====', run)
    !python scripts/stage7_metrics.py --run {run} --score logit 2>&1 | grep -E 'pixel-level|object-level|Error'
print('===== gt_tau1.5_base_plus_v2 (plain)')
!python scripts/stage7_metrics.py --run gt_tau1.5_base_plus_v2 --score logit --suffix _plain 2>&1 | grep -E 'pixel-level|object-level|Error'
print('===== gt_tau1.5_base_plus_v2 (final: label rejection)')
!python scripts/stage7_metrics.py --run gt_tau1.5_base_plus_v2 --score logit --drop-labels walking 2>&1 | grep -E 'rejected|pixel-level|object-level|Error'
```
3. Run that cell (~25-30 min), then run **cell 11** again to download a fresh `TAO-EC_results.zip`. Put it on the
   Desktop and say "colab done".

Expected output lines: `objects N, prompts M, frames 180, ...s` per clip, the stage-8 label lines, then metric blocks.

Optional extra (another ~30 min of GPU) if time allows - tau 1.0 so clips 10-12 get prompts:
```
!python scripts/stage5_anomalous_boxes.py --tau 1.0 --gate none | tail -2
!python scripts/stage6_sam2.py --run none_tau1 --model base_plus --tag _v2 2>&1 | grep -E 'clip|objects|done|Error'
!python scripts/stage8_events_ped2.py --run none_tau1_base_plus_v2 2>&1 | grep -E 'objects|STAGE'
!python scripts/stage7_metrics.py --run none_tau1_base_plus_v2 --score logit --drop-labels walking 2>&1 | grep -E 'rejected|pixel-level|object-level|Error'
```
