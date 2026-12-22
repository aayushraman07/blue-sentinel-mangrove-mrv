# Model card: Blue Sentinel v11.8.3

This card follows the short form used by model cards for research releases. The architecture is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The sensors and the label counts are in [docs/DATA.md](docs/DATA.md). How to load the checkpoint is on the [front page](README.md).

## Summary

Blue Sentinel is a research prototype for multi-task analysis of multi-temporal satellite scenes. The Kaggle script accepts 25-channel input cubes with three temporal steps by default and contains a six-class land-cover segmentation head plus auxiliary heads.

This card describes the archived Kaggle run in `OUTPUT/kaggle downloads`. The weights are a training checkpoint selected by validation mIoU, not a field-validated map.

## Intended use

Use the code and archived run for research, debugging, and reproducibility work. Do not use this checkpoint as a source of field-validated mangrove extent, carbon credits, restoration success, or operational alerts. The archived run has no reported evaluation on its reserved test AOI.

## Data and split

The run log identifies the attached Kaggle dataset as `mangrove-v11` (eight AOIs, 25 NPZ files). The full mount path is in `mangrove-sentinental-final.log`.

| Split | AOIs |
|---|---|
| Train | borneo_kalimantan, gulf_guayaquil, irrawaddy_mm, mekong_vn, papua_id |
| Validation | rufiji_tz, sundarbans_bd |
| Reserved test | zambezi_mz |

The coverage report shows zero mangrove pixels and zero positive change pixels for Gulf Guayaquil and Mekong in the training split. Check these against source labels and preprocessing before another run.

The run uses remote-sensing labels. This artifact bundle does not include independent field-survey ground truth or a complete external dataset citation and licensing record. Validation therefore measures agreement with the supplied labels, not field accuracy.

## Training configuration recorded in the logs

- Software: Blue Sentinel v11.8.3; PyTorch 2.11.0+cu128; mamba_ssm=True.
- Hardware: two Tesla T4 devices visible; the log says training selected one T4.
- Batch size 2; gradient accumulation 2; effective batch size 4.
- Scheduled training: 8 epochs. Six completed; epoch 7 began and the log ends during it.
- Epoch 5 training loss is NaN. The best validation mIoU checkpoint was saved at epoch 5.
- Active heads reported by the run: segmentation, change, change year, recovery, quality, boundary, carbon, eco, hydro, canopy.
- Species, damage, and risk heads were disabled because required labels were unavailable.

## Results recorded

| Epoch | Train loss | Val loss | Val mIoU | Best change F1 on validation |
|---:|---:|---:|---:|---:|
| 1 | 3.422 | 3.296 | 0.239 | -- |
| 2 | 1.972 | 3.175 | 0.299 | -- |
| 3 | 7.999 | 3.840 | 0.308 | 0.0228 at 0.025 |
| 4 | 2.980 | 2.895 | 0.308 | 0.0272 at 0.05 |
| 5 | NaN | 3.114 | 0.329 | 0.0331 at 0.40 |
| 6 | 11.168 | 10.385 | 0.286 | 0.0257 at 0.025 |

At epoch 5, validation IoU by class was 0.6659 (Bare/Built/Agri), 0.2859 (Tidal/Seasonal Water), 0.9129 (Permanent Water), 0.0007 (Degraded Mangrove), 0.0144 (Dense Mangrove), and 0.0941 (Other Tree Cover).

At epoch 6, change diagnostics report 116,104 positive and 11,311,732 negative validation pixels. The best tested threshold was 0.025, with F1 0.0257, precision 0.0130, recall 0.8816, and 7,742,506 false positives. At threshold 0.5, F1 was 0.0091. Threshold selection used validation data.

No metrics for the reserved test AOI are present in the run artifacts. best_v11.pt was selected on validation mIoU; last_v11.pt is a training-resume checkpoint, not the model-selection checkpoint. The saved training-curves PNG shows a finite-looking epoch 5 train-loss point although the CSV records NaN; treat the CSV and raw log as canonical.

## Known limitations

- Incomplete training and a non-finite loss.
- Very low IoU for both mangrove classes at the selected checkpoint.
- Very low change precision/F1 and a large false-positive count.
- Zero positive mangrove/change labels in two training AOIs.
- Two validation AOIs and no reported held-out test evaluation.
- No independent field validation or documented uncertainty intervals.
- Auxiliary regression targets are proxies from the input dataset, not validated biomass or bathymetry measurements.
- Metrics and thresholds are exploratory and should not be presented as independent generalization estimates.

## Files

The run bundle, all generated PNG figures, CSV/JSON diagnostics, and both checkpoints are under OUTPUT/kaggle downloads. SHA256SUMS.txt records hashes for integrity checks.
