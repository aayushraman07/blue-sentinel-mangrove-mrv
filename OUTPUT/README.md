# Archived Kaggle output

This directory stores the downloaded artifacts for the Kaggle kernel that produced the v11.8.3 run. The subdirectory `kaggle downloads` is that bundle. Checksums are in `SHA256SUMS.txt`. The front page of the repository explains which file to load and how.

The kernel log records the dataset mount path in full, including the Kaggle slug. That path is kept in the log so the run can be matched to the upload. It is an identifier, not a name to repeat.

## Run record

- Dataset attached to the run: aayushraman07/fuckkn/mangrove-v11.
- Split: five training AOIs, two validation AOIs, one reserved test AOI.
- Run target: eight epochs. Six completed; the log records the start of epoch 7 and ends during it.
- Best checkpoint: best_v11.pt, selected at epoch 5 by validation mIoU (0.329).
- Latest resume checkpoint: last_v11.pt.
- Epoch 5 training loss is NaN. No held-out test evaluation is recorded. The saved training_curves.png displays a finite-looking point for epoch 5; use training_log.csv and the raw log as canonical.
- The confusion matrix and change diagnostics reflect the last recorded validation diagnostics (epoch 6); they do not describe the best checkpoint from epoch 5.

## Contents

| File | Description |
|---|---|
| best_v11.pt | Full training checkpoint selected by validation mIoU at epoch 5 |
| last_v11.pt | Full training state for continuation; run stopped partway through epoch 7 |
| training_log.csv | One row per completed epoch, including losses and validation metrics |
| epoch_metrics.jsonl | Per-epoch metrics, class IoUs/support, task weights, and change diagnostics |
| confusion_val.csv, confusion_val.png | Validation confusion matrix from the last recorded validation |
| change_diagnostics.json, change_diagnostics.png | Validation change threshold and score-distribution diagnostics |
| training_curves.png | Training/validation curves for the six completed epochs |
| diagnostic_curves.png | Task losses, class IoUs, auxiliary errors, and change metrics |
| dataset_overview.png | Example scenes, labels, and overlays |
| label_coverage.json, label_coverage.png | Label support by AOI and split |
| norm_stats_v11_8ee15a0c9821cd0b_p192_t3.npz | Normalization statistics for the run fingerprint |
| mangrove-sentinental-final.log | Captured Kaggle run log |

Use the root MODEL_CARD.md for the full split, metrics, and limitations. Do not interpret the best validation result as test performance.
