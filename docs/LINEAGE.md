# Development record

This page is the dated history of Blue Sentinel. Dates come from file modification times and from `git log`. Version numbers inside `blue_sentinel_v11_kaggle.py` document engineering steps whose individual days were not committed separately. Those steps are listed as a ladder, without invented calendar dates.

Project notes place the start of the work in February 2026. No source from February through July is present in this repository. The dated record below starts at the oldest retained file.

## August 2026 — five architectures in five days

| Date | File | What it changed |
|---|---|---|
| 6 Aug | `archive/conv.py` | Windowed, resumable GeoTIFF to NPZ converter. One NPZ per window, so a FUSE-mounted drive stops drowning in tiny chip files. |
| 7 Aug | `archive/mangrove-swin-v4.py` | Dual-branch Swin U-Net. Shared encoders for two dates, cross-attention fusion, a change decoder, and six task heads. |
| 7 Aug | `archive/mangrove-ecomonitor-v5.py` | The name Blue Sentinel. Pluggable heads that shut off when their labels are missing. Swin-V2 buffers stored as weights so Keras 3 does not drop them. |
| 7 Aug | `archive/mangrove-enrich-v6.py` | A temporal transformer over a stack of composites. Change-year, recovery, and damage heads. Conformal change thresholds. SimMIM-style pretraining. |
| 7 Aug | `archive/mangrove-fusion-v3.py` | The earlier dual-branch U-Net, revised the same day: in-model spectral indices, dilated SCL masking, Sentinel-1 temporal standard deviation, Sen1Floods11 pretraining. |
| 7 Aug | `archive/mangrove-ecomonitor-v7.py` | Multi-temporal loading, gated fusion, FiLM time conditioning, Kendall task weighting, EMA. |
| 8 Aug | `archive/mangrove-ecomonitor-v8.py` | The losses and metrics v7 called but did not define. Grad-CAM, a calibration certificate, TFLite export, fault-isolated post-training. |
| 8 Aug | `archive/band_slicing.py` | 38-band pair GeoTIFF to the v8 NPZ schema, with overlap padding so tiles stay seamless. |
| 10 Aug | `archive/blue-sentinel-v9.py` | The stack leaves TensorFlow. A PyTorch selective-scan core, four-direction spatial scans plus forward and backward time, three heads, and a three-phase curriculum. |

The move that matters is 10 August: the same mangrove problem, rewritten around a state-space scan instead of Swin windows.

## 26 October 2026 — one model

`archive/blue-sentinel-v11.py` merges the v8 product surface with the v9 scan. The input becomes a 25-channel cube. Labels move out of the cube. Fourteen heads share one encoder: segmentation with deep supervision, species, change, change year, recovery, damage, quality, boundary, carbon, ecosystem variables, risk, water depth, and canopy height.

## 9 November 2026 — first commit

Git history begins at v11.6.2 (`031de7d`). That snapshot already draws training curves and a dataset overview, and it is the base of everything currently on `main`.

## December 2026 — make a T4 finish an epoch, then publish the run

| Date | What landed |
|---|---|
| 6 Dec | `test_v11_memory.py`, `test_v11_oom.py`. Host-RAM growth across epochs, and OOM retries that restore the epoch-start snapshot instead of repeating a partial update. |
| 8 Dec | `test_v11_targets.py`, `test_v11_resume.py`, `test_v11_epoch_resume.py`. Nodata labels, and a resume that continues at the next micro-batch. |
| 13 Dec | `gee_dataset_builder_v11.py`. Earth Engine exports for eight deltas, then the NPZ packing the trainer expects. |
| 18–19 Dec | `blue_sentinel_v11_kaggle.py` at v11.8.3. The archived Kaggle run, both checkpoints, and the six figures, stored with Git LFS. |

## Inside v11, undated except by the source notes

These are the steps the Kaggle file records between the October merge and the December run. They are real code changes. They do not each have their own commit.

| Label | Engineering change |
|---|---|
| v11.4 – v11.5 | GPU calibration crash, DataParallel as an explicit option, atomic checkpoints, and the long diagnosis of host-RAM growth on Kaggle. |
| v11.6.0 – v11.6.2 | Early stopping that waits for EMA warmup. The 100-epoch plan compressed to a weekly GPU budget. Training curves and the dataset figure. |
| v11.7.0 – v11.7.1 | Single-GPU by default. Exact micro-batch resume. Measured T4 throughput: 192 px, three dates, 600 patches, eight epochs, batch 2 with accumulation 2. |
| v11.8.0 | Six classes, including Other Tree Cover, so WorldCover forest is no longer forced into Bare or Agriculture. Full-AOI label coverage. Per-epoch diagnostics. |
| v11.8.1 – v11.8.3 | Zip extraction that cannot loop forever, and an automatic 5/2/1 geographic split when each AOI folder is itself a scene. |

The archived run is that last configuration. Its measurements are in the [README](../README.md) and the [model card](../MODEL_CARD.md).
