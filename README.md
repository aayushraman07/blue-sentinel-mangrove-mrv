# Blue Sentinel

### Flagship research project · Multi-sensor mangrove monitoring

Blue Sentinel v11.8.3 is a PyTorch research codebase for multi-temporal mangrove mapping and change analysis. Its shared spatio-temporal state-space encoder brings optical, radar, climate, and terrain inputs together across three dates. Segmentation and change decoders connect the shared representation to land-cover and change outputs. The repository brings together the Earth Engine dataset builder, training and export code, archived run artifacts, and documentation for the research workflow.

[![version](https://img.shields.io/badge/version-11.8.3-1f6f5b)](https://github.com/aayushraman07/blue-sentinel-mangrove-mrv)
[![release type](https://img.shields.io/badge/release-research%20prototype-8a5a12)](#evaluation-status)
[![pytorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)](requirements.txt)
[![license](https://img.shields.io/badge/license-MIT-8a5a12)](LICENSE)
[![lfs](https://img.shields.io/badge/weights-Git%20LFS-1d4e89)](#get-the-weights)

**Project lead & maintainer:** Ayush Ashutosh Raman · CSE — Data Science, SRM Institute of Science and Technology, Kattankulathur

[Architecture](docs/ARCHITECTURE.md) · [Data and labels](docs/DATA.md) · [Model card](MODEL_CARD.md) · [Run archive](OUTPUT/README.md) · [Manuscript](papers/README.md)

---

## Research contributions

- **Multi-sensor temporal encoding:** a shared representation for 25-channel optical, radar, climate, and terrain inputs across three dates.
- **Multi-task mapping:** land-cover segmentation and change analysis, with auxiliary heads for quality, boundaries, hydro, canopy, carbon, and ecology.
- **End-to-end research workflow:** Earth Engine data export, model training and evaluation, georeferenced exports, and an archived experiment with logs, metrics, figures, and checksums.

## Research overview

The research question is how a shared representation can combine multi-date optical, radar, and environmental inputs for land-cover mapping and change analysis. Fourteen output heads are defined in the architecture; ten task groups were active in the archived run. Species, damage, and risk were disabled because their required labels were unavailable. The data documentation records the five training AOIs, two validation AOIs, label coverage by region, and the reserved test area.

## System

| | |
|---|---|
| Parameters | 25.3 million, counted at the start of the archived run |
| Input | `(T, 25, 192, 192)`, `T = 3` dates |
| Encoder | 4 stages, widths 96 / 192 / 384 / 768, two state-space blocks each |
| Scan | 4 spatial directions, plus time forward and backward |
| Classes | Bare/built/agriculture, tidal water, permanent water, degraded mangrove, dense mangrove, other tree cover |
| Defined heads | Segmentation (main + deep supervision), species, change, change year, recovery, damage, quality, boundary, carbon, eco, risk, hydro, canopy |
| Active in archived run | 10 task groups: segmentation, change, change year, recovery, quality, boundary, carbon, eco, hydro, canopy |
| Disabled in archived run | species, damage, and risk (required labels unavailable) |
| Schedule that was run | 8 epochs planned, curriculum phases ending at epochs 2 and 5, batch 2, gradient accumulation 2, one Tesla T4 |
| Selection | highest validation mIoU, EMA weights |

![Three stems, a four-stage state-space encoder, and two decoders](docs/figures/architecture.svg)

The tensor-level account is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The Earth Engine sources, the eight boxes, and the label counts are [docs/DATA.md](docs/DATA.md).

## What changed, and when

Project notes place the start in February 2026. The oldest retained file is dated 6 August 2026, so the verifiable source timeline begins there. August records an architecture search from a Keras U-Net to a PyTorch selective scan; October combines that scan with the wider monitoring suite; December brings the Kaggle trainer, regression tests, and archived run.

![Development record from August to December 2026](docs/figures/lineage.svg)

| When | Milestone |
|---|---|
| 6–10 Aug 2026 | v3 dual-branch U-Net, v4 Swin, v5–v8 multi-task Blue Sentinel in Keras, v9 selective scan in PyTorch. Converters for the GeoTIFF exports. |
| 26 Oct 2026 | v11. The v8 product surface on the v9 core. 25 channels, labels outside the cube, 14 heads. |
| 9 Nov 2026 | First git snapshot, v11.6.2, already writing training curves and a dataset figure. |
| 6–13 Dec 2026 | Resume, OOM, and label tests. Earth Engine dataset builder for the eight deltas. |
| 18–19 Dec 2026 | v11.8.3 Kaggle edition. Six-class labels, geographic 5/2/1 split, archived run published with Git LFS. |

The file-by-file account, including the v11.4–v11.8 ladder that never received its own commits, is [docs/LINEAGE.md](docs/LINEAGE.md). Predecessors live in [archive/](archive/).

## Evaluation status

v11.8.3 is a research prototype. The archived run completed six of eight planned epochs. The selected checkpoint reached validation mIoU **0.329** at epoch 5; IoU for degraded and dense mangrove was **0.0007** and **0.0144**. The reserved Zambezi test area has not been evaluated, so field accuracy and generalization remain unestablished. The detailed run record below separates validation results from training and change-head diagnostics.

## Evaluation and archived run

Hardware recorded in the log: PyTorch 2.11.0+cu128, `mamba_ssm` present, two Tesla T4 GPUs visible, training pinned to one. About 110 minutes per epoch. Six epochs finished. The log opens epoch 7 and stops inside it. `best_v11.pt` is the epoch-5 EMA checkpoint. `last_v11.pt` is the resume state from inside epoch 7.

| Epoch | Phase | Train loss | Val loss | Val mIoU | Change F1 at the best validation threshold |
|---:|---:|---:|---:|---:|---|
| 1 | 1 | 3.422 | 3.296 | 0.239 | change head not trained yet |
| 2 | 1 | 1.972 | 3.175 | 0.299 | change head not trained yet |
| 3 | 2 | 7.999 | 3.840 | 0.308 | 0.0228 at 0.025 |
| 4 | 2 | 2.980 | 2.895 | 0.308 | 0.0272 at 0.050 |
| 5 | 2 | NaN | 3.114 | **0.329** | 0.0331 at 0.40 |
| 6 | 3 | 11.168 | 10.385 | 0.286 | 0.0257 at 0.025 |

Per-class validation IoU at epoch 5, the selected checkpoint:

| Bare / built / agri | Tidal water | Permanent water | Degraded mangrove | Dense mangrove | Other tree |
|---:|---:|---:|---:|---:|---:|
| 0.666 | 0.286 | 0.913 | 0.0007 | 0.014 | 0.094 |

At epoch 6 the change head, scored on validation, sees 116,104 positive pixels and 11.3 million negatives. The threshold with the highest F1 on that same validation set is 0.025, with precision 0.013, recall 0.882, and 7.7 million false positives. A threshold chosen on the validation set is not a test result. Zambezi has no row in `epoch_metrics.jsonl`.

The training-curve PNG shipped by the run draws a finite-looking train-loss marker at epoch 5. The CSV and the log both say NaN. Use the table.

### Figures

Dataset, four of the eight deltas, Sentinel-2 true colour against the six-class map. Gulf of Guayaquil, second row, has no mangrove class in the export.

![Sentinel-2 true colour, class maps, and overlays for four deltas](OUTPUT/kaggle%20downloads/dataset_overview.png)

Where the labels actually are. Irrawaddy carries almost all training mangrove. Sundarbans carries almost all validation mangrove. Two training deltas contribute none.

![Label support by area of interest](OUTPUT/kaggle%20downloads/label_coverage.png)

Loss, mIoU, learning rate, and the auxiliary errors. Shaded bands are the curriculum phases.

![Training and validation curves](OUTPUT/kaggle%20downloads/training_curves.png)

Per-task losses, per-class IoU, physical-unit errors, and the change curve.

![Diagnostic curves](OUTPUT/kaggle%20downloads/diagnostic_curves.png)

Confusion matrix written after epoch 6, which is not the selected checkpoint.

![Validation confusion matrix](OUTPUT/kaggle%20downloads/confusion_val.png)

Change precision–recall across thresholds, and the score histograms. The positive mass sits on top of a much larger negative mass at low scores.

![Change diagnostics](OUTPUT/kaggle%20downloads/change_diagnostics.png)

## Get the weights

Both checkpoints are Git LFS objects, about 388 MB each. They are full training states: model, EMA, optimizer, scheduler, AMP scaler, task weights, RNG, and the micro-batch cursor. `load_checkpoint` prefers the EMA shadow.

Install Git LFS before the clone. A clone without it succeeds and leaves pointer files where the weights should be.

```bash
git lfs install
git clone https://github.com/aayushraman07/blue-sentinel-mangrove-mrv.git
cd blue-sentinel-mangrove-mrv
git lfs pull
```

Check the archive against the sums that shipped with the run:

```bash
cd "OUTPUT/kaggle downloads"
sha256sum -c SHA256SUMS.txt
```

`best_v11.pt` is the checkpoint to evaluate. `last_v11.pt` is the checkpoint to resume.

## Run it

Python 3.10 or newer, PyTorch 2.1 or newer. The archived run used 2.11.0+cu128. Install a CUDA build of PyTorch that matches the machine first, then:

```bash
python -m pip install -r requirements.txt
```

A full-size CUDA run expects `mamba-ssm` and will try to install a matching wheel the first time `train` is called. Set `BS11_NO_AUTO_MAMBA=1` to refuse that. Rasterio is required for GeoTIFF export. Matplotlib is required for the figures.

### Smoke test

Builds a tiny synthetic scene and walks the training, evaluation, and export paths. This checks the install. It does not check the science.

```bash
python blue_sentinel_v11_kaggle.py smoke
```

### Train

Point the script at scene folders of `step_YYYY.npz` files. On a GPU without `mamba-ssm`, the pure PyTorch scan is refused at production size unless you pass `--allow-slow-scan`.

```bash
python blue_sentinel_v11_kaggle.py train \
  --train-dir /path/to/train \
  --val-dir /path/to/val \
  --epochs 8 \
  --batch-size 2 \
  --grad-accum 2
```

Resume continues at the next micro-batch, not the next epoch:

```bash
python blue_sentinel_v11_kaggle.py train --resume --ckpt "OUTPUT/kaggle downloads/last_v11.pt"
```

### Evaluate

```bash
python blue_sentinel_v11_kaggle.py eval \
  --ckpt "OUTPUT/kaggle downloads/best_v11.pt" \
  --test-dir /path/to/test
```

Prints per-class IoU, mIoU, change F1, and writes a confusion matrix beside the working directory.

### Export a scene

Needs a reference GeoTIFF for the georeferencing. The scene must be the same 25-channel schema the model trained on.

```bash
python blue_sentinel_v11_kaggle.py export \
  /path/to/scene \
  /path/to/reference.tif \
  OUTPUT/runs/scene_name \
  --ckpt "OUTPUT/kaggle downloads/best_v11.pt"
```

The folder receives class GeoTIFFs, probabilities, a change GeoJSON, `mrv_summary.csv`, a STAC item, and an HTML dashboard. Add `--gradcam` for a class activation figure. `--sar-only` and `--optical-only` zero the other modality at export time.

### Build a dataset from Earth Engine

```bash
# Colab, after earthengine authenticate:
#     gee_export_all(project="YOUR_GCLOUD_PROJECT")   inside gee_dataset_builder_v11.py

python blue_sentinel_v11_kaggle.py build --raw-dir /path/to/geotiffs --out data/
```

### On Kaggle

Paste the file into a notebook cell. Nothing runs on paste. In the next cell:

```python
main("smoke")
main("train")
main(["train", "--resume"])
main(["eval", "--test-dir", "/kaggle/input/mangrove-v11/test"])
main(["export", "/path/to/scene", "/path/to/ref.tif", "/kaggle/working/out"])
```

Or upload the file and call it as a script. Zip datasets under `/kaggle/input` are unpacked automatically. A flat directory of eight AOI folders is split 5/2/1 alphabetically into train, val, and test.

Other modes: `benchmark`, `pretrain` (masked reconstruction of the encoder), `migrate-change-year`, `export-edge` (ONNX), `smooth` (Viterbi smoothing of a class-probability series). `--mirror` opts into DataParallel. The supported Kaggle path is one GPU.

### Tests

Five regression tests use synthetic scenes and a tiny width. They need the same PyTorch install. From the repository root:

```bash
python test_v11_targets.py
python test_v11_memory.py
python test_v11_oom.py
python test_v11_resume.py
python test_v11_epoch_resume.py
```

## Repository

| Path | Role |
|---|---|
| `blue_sentinel_v11_kaggle.py` | Trainer, evaluator, exporter. Version 11.8.3. |
| `gee_dataset_builder_v11.py` | Earth Engine export and NPZ packing. |
| `OUTPUT/kaggle downloads/` | The run: both checkpoints, six figures, the CSV, the JSONL, the log, the normalization stats, the checksums. |
| `docs/ARCHITECTURE.md` | Stems, scan, decoders, heads, losses. |
| `docs/DATA.md` | Sensors, boxes, splits, label counts. |
| `docs/LINEAGE.md` | August through December, file by file. |
| `archive/` | v3 through the October v11 merge. |
| `MODEL_CARD.md` | Intended use and the limits of this checkpoint. |
| `CITATION.cff` | Citation metadata. |

## Manuscript

A faculty-review draft, dated 19 December 2026, audits this same run for Dr. Elumalaivasan P at SRM Institute of Science and Technology, Kattankulathur. It transcribes the tables above, separates the epoch-5 checkpoint from the epoch-6 diagnostics, and lists the label, optimization, and held-out-test work still required before a performance claim.

[Blue Sentinel for Multi-Sensor Mangrove Monitoring (PDF)](papers/Blue_Sentinel_Preliminary_Research_Draft.pdf) · [Word](papers/Blue_Sentinel_Preliminary_Research_Draft.docx)

The draft is a preliminary evaluation. It is not a journal submission, and it does not add a test result the run does not contain.

## Citation

```bibtex
@software{raman2026bluesentinel,
  author  = {Raman, Ayush Ashutosh},
  title   = {Blue Sentinel: a multi-temporal mangrove mapping research prototype},
  year    = {2026},
  version = {11.8.3},
  url     = {https://github.com/aayushraman07/blue-sentinel-mangrove-mrv},
  license = {MIT}
}
```

If you report a number from this repository, report the split, the epoch, and the fact that Zambezi was not evaluated.

## Scope

This checkpoint is a research artifact. It is not a source of field-validated mangrove extent, a biomass inventory, a carbon-credit methodology, or an alerting system. Auxiliary targets are proxies from the export, not plot networks. Two training areas contain no positive mangrove or change labels. The selected epoch has a non-finite training loss. Change thresholds in the table were chosen on the validation deltas.

The honest next run is a finite loss, a corrected look at Guayaquil and the Mekong, and a predeclared threshold scored once on Zambezi.

MIT. See [LICENSE](LICENSE).
