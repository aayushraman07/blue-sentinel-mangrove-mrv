# Blue Sentinel

A PyTorch research prototype for multi-temporal mangrove mapping from satellite data. The v11.8.3 experiment uses 25-channel, three-step image cubes and six-class land-cover segmentation, with additional task heads enabled when labels are available.

[![Version](https://img.shields.io/badge/version-11.8.3-blue)](https://github.com/aayushraman07/blue-sentinel-mangrove-mrv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Research status:** experimental. The archived Kaggle run stopped during epoch 7 of 8, recorded a NaN training loss in epoch 5, and has no reported held-out test results. These artifacts support reproduction and diagnosis; they do not establish field accuracy or operational readiness.

## Repository contents

- **blue_sentinel_v11_kaggle.py** — Kaggle-ready training, evaluation, and export entry point.
- **gee_dataset_builder_v11.py** — packs raw GEE raster exports into the model's NPZ scene format.
- **OUTPUT/kaggle downloads/** — downloaded run, checkpoints, logs, metrics, and all six PNG figures.
- **MODEL_CARD.md** — intended use, data split, results, and known limitations.
- **CHANGELOG.md** — dates supported by author report or Git history.
- **CITATION.cff** — software citation metadata.

The run reports 25.3 million parameters. Its log says two Tesla T4 devices were visible, while training used one T4 with batch size 2 and gradient accumulation 2. The run disabled species, damage, and risk heads because their labels were absent.

## Project timeline

| Month/date | Repository milestone |
|---|---|
| February 2026 | Project work began (author-reported; no dated Git commit from February is preserved). |
| 2026-11-09 | Earliest commit currently in Git history: v11.6.2. |
| 2026-12-18 | v11.8.3 source and README snapshot committed. |
| 2026-12-19 | The Kaggle output bundle was added to the repository. |

Earlier v11.x version labels have no corresponding dated commits or release tags in this repository, so their dates are left unspecified.

## Archived run

Dataset attached to the Kaggle kernel: **aayushraman07/fuckkn/mangrove-v11**. Eight AOIs were split geographically: five for training, two for validation, and one reserved test AOI. The artifacts contain validation metrics only; the reserved Zambezi test AOI has no reported evaluation.

| Epoch | Train loss | Val loss | Val mIoU | Best change F1 on validation |
|---:|---:|---:|---:|---:|
| 1 | 3.422 | 3.296 | 0.239 | -- |
| 2 | 1.972 | 3.175 | 0.299 | -- |
| 3 | 7.999 | 3.840 | 0.308 | 0.0228 at threshold 0.025 |
| 4 | 2.980 | 2.895 | 0.308 | 0.0272 at threshold 0.05 |
| 5 | NaN | 3.114 | **0.329** | 0.0331 at threshold 0.40 |
| 6 | 11.168 | 10.385 | 0.286 | 0.0257 at threshold 0.025 |

The best checkpoint was saved after epoch 5 by validation mIoU. Best-threshold F1 was selected on validation and is not an independent test estimate. At epoch 6, threshold-0.5 change F1 was 0.0091; the validation-selected threshold 0.025 gave F1 0.0257, precision 0.0130, and 7,742,506 false positives. The CSV marks epoch 5 train loss as NaN, while the saved training-curves PNG draws a finite-looking point there. The original PNG is preserved; use the CSV and raw log as the canonical values.

The label report shows zero mangrove pixels and zero positive change labels for Gulf Guayaquil and Mekong in the training split. At the best-mIoU epoch, validation IoU was 0.0007 for degraded mangrove and 0.0144 for dense mangrove. See **MODEL_CARD.md** before interpreting the checkpoint.

## Figures from the archived run

The images are the generated run outputs. They describe the supplied data and validation diagnostics; they do not demonstrate generalization.

### Dataset and labels

![Dataset overview across four AOIs](OUTPUT/kaggle%20downloads/dataset_overview.png)

![Class and change-label coverage by AOI](OUTPUT/kaggle%20downloads/label_coverage.png)

### Training and validation diagnostics

![Training and validation curves for six completed epochs](OUTPUT/kaggle%20downloads/training_curves.png)

![Per-task losses, class IoU, physical-unit errors, and change metrics](OUTPUT/kaggle%20downloads/diagnostic_curves.png)

![Validation confusion matrix saved after epoch 6](OUTPUT/kaggle%20downloads/confusion_val.png)

![Change precision-recall and score distributions from the final diagnostics](OUTPUT/kaggle%20downloads/change_diagnostics.png)

## Download and use the model

Install Git LFS before cloning so GitHub retrieves the checkpoint contents rather than only LFS pointer files.

~~~bash
git lfs install
git clone https://github.com/aayushraman07/blue-sentinel-mangrove-mrv.git
cd blue-sentinel-mangrove-mrv
git lfs pull
~~~

Install a PyTorch build compatible with your Python/CUDA environment, then the remaining packages:

~~~bash
python -m pip install -r requirements.txt
~~~

The archived run used PyTorch 2.11.0+cu128 with mamba_ssm available. For other CUDA/PyTorch combinations, install the matching PyTorch build first; the script's optional scan-kernel setup depends on the environment.

Evaluate the best checkpoint on a prepared test split in the model's scene format. Each AOI directory should contain dated step_YYYY.npz files.

~~~bash
python blue_sentinel_v11_kaggle.py eval --ckpt "OUTPUT/kaggle downloads/best_v11.pt" --test-dir /path/to/test-scenes
~~~

Export predictions for a prepared scene by supplying a reference GeoTIFF with the target georeferencing.

~~~bash
python blue_sentinel_v11_kaggle.py export /path/to/scene /path/to/reference.tif OUTPUT/runs/predictions --ckpt "OUTPUT/kaggle downloads/best_v11.pt"
~~~

The export path expects the same input channels and preprocessing as training. For raw Earth Engine exports, use the dataset builder and build mode first. An export completing successfully is not evidence of accuracy; compare predictions with an independent, documented test set.

For Kaggle, attach the matching dataset and run the smoke mode before training. A smoke test checks code paths, not scientific validity. Diagnose the non-finite loss and data-label issues before resuming or presenting this checkpoint as a final model.

## Reproducibility and paper readiness

The repository records the split and current metrics, but this run has no field-validated ground truth, no evaluated held-out test AOI, and no complete successful training schedule. Before making performance claims in a paper:

1. Verify label provenance and correct the zero-positive AOIs.
2. Diagnose the non-finite loss and complete a stable, fully logged rerun.
3. Evaluate the untouched Zambezi test AOI using a predeclared threshold; report per-class IoU, precision, recall, F1, and uncertainty intervals.
4. Compare against baselines and ablations; use independent validation where available.
5. Record dataset licenses, product versions, preprocessing, seeds, and environment details.

See **CHANGELOG.md** for the project timeline. Dates for old version labels are not inferred from the version numbers.
