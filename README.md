# Blue Sentinel APEX v11.8.3 — Mangrove Ecosystem Monitor
## A Unified Spatio-Temporal State Space Model for Multi-Sensor Satellite Monitoring

---

[![Version](https://img.shields.io/badge/version-11.8.3-blue)](https://github.com/aayushraman07/blue-sentinel-mangrove-mrv)
[![Python](https://img.shields.io/badge/python-3.10+-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1+-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-pending-orange)](https://doi.org)

> **Blue Sentinel** is a production-grade, single-file deep learning system that transforms multi-sensor satellite data cubes into **14 calibrated mangrove-monitoring products** through a unified spatio-temporal State Space Model (Mamba/SS2D) architecture. Designed for Kaggle T4/P100 environments with exact resumability, memory-safe streaming, and scientific validation pipelines.

---

## Table of Contents

1. [Scientific Overview](#scientific-overview)
2. [Architecture](#architecture)
3. [Input/Output Specification](#inputoutput-specification)
4. [Training Methodology](#training-methodology)
5. [Kaggle Quickstart](#kaggle-quickstart)
6. [Artifacts & Reproducibility](#artifacts--reproducibility)
7. [Validation Results](#validation-results)
8. [Scientific Limitations](#scientific-limitations)
9. [Repository Structure](#repository-structure)
10. [Citation](#citation)

---

## Scientific Overview

### Problem Statement

Mangrove ecosystems represent one of the most carbon-dense and biologically productive biomes on Earth, yet they face accelerating degradation from aquaculture conversion, coastal development, climate-driven sea-level rise, and extreme weather events. **Monitoring, Reporting, and Verification (MRV)** systems for blue-carbon accounting require:

- **Wall-to-wall land cover mapping** at 10 m resolution with mangrove-specific classes
- **Change detection** with temporal attribution (year of transition)
- **Degradation/recovery assessment** for restoration monitoring
- **Biophysical proxies**: aboveground biomass (carbon), canopy height, inundation depth
- **Risk stratification** for prioritization and early warning

Existing approaches rely on disjoint models (Random Forest for land cover, CCDC for change, allometric equations for carbon), introducing error propagation and inconsistent uncertainty quantification.

### Our Contribution

Blue Sentinel APEX v11 unifies **14 monitoring products** in a single end-to-end differentiable pipeline:

| Head | Product | Physical Meaning | Supervision |
|------|---------|------------------|-------------|
| `seg` (+ deep supervision) | **6-class land cover** | Bare/Built/Agri · Tidal/Seasonal Water · Permanent Water · Degraded Mangrove · Dense Mangrove · Other Tree Cover | `label` |
| `species` | **3-class composition** | *Rhizophora* · *Avicennia* · Mixed/Other | `species` |
| `change` / `change_year` | **Historical loss + transition year** | Split-conformal thresholded change probability + year estimate | `change` / `change_year` |
| `recovery` / `damage` | **Restoration & debris probability** | Post-disturbance regrowth likelihood / cyclone debris presence | `recovery` / `debris` |
| `carbon` | **AGB proxy (t/ha) + heteroscedastic σ** | Learned variance for uncertainty-aware carbon accounting | `carbon` |
| `canopy` | **Canopy height (m)** | GEDI-scale lidar proxy | `gedi` |
| `hydro` | **Inundation/depth proxy (m) + σ** | Tidal water depth with learned aleatoric uncertainty | `depth` or inundation prior |
| `eco` | **LST + moisture stress index** | Land surface temperature & moisture anomaly composite | `eco` |
| `risk` | **Composite risk index** | Multi-hazard vulnerability score | `risk` |
| `quality` / `boundary` | **Pixel usability / class edges** | SCL-derived quality + label-derived boundary supervision | Free |

**Key innovation**: Heads without ground-truth labels **auto-disable at startup** and emit NaN/255 at inference—never hallucinated products masquerading as predictions.

---

## Architecture

### Unified Spatio-Temporal SSM (Mamba/SS2D)

```
Input Cube: (B, T, 25, H, W)  where T=3 (default), H=W=192 (default)

┌─────────────────────────────────────────────────────────────────────┐
│                        STEM ENCODERS                                │
├─────────────────┬─────────────────┬─────────────────────────────────┤
│  Optical Stem   │  Radar Stem     │  Auxiliary Stem                 │
│  (S2: 11 ch)    │  (S1: 6 ch)     │  (Env: 8 ch)                   │
│  2×Conv3×3      │  2×Conv3×3      │  2×Conv3×3                      │
│  +LN+GELU       │  +LN+GELU       │  +LN+GELU                       │
└────────┬────────┴────────┬────────┴────────────┬───────────────────┘
         │                 │                     │
         └─────────────────┼─────────────────────┘
                           ▼
                    ┌──────────────┐
                    │ FUSION (1×1) │  →  C=96 channels
                    └──────┬───────┘
                           ▼
         ┌────────────────────────────────────────────┐
         │         4-STAGE VSS ENCODER (SS2D)        │
         │  Stage 0: 96  → 192  (merge)              │
         │  Stage 1: 192 → 384  (merge)              │
         │  Stage 2: 384 → 768  (merge)              │
         │  Stage 3: 768 → 768  (bottleneck)         │
         │                                            │
         │  6 scan directions per block:             │
         │  → right, ← left, ↓ down, ↑ up,           │
         │  ⇀ time-forward, ↼ time-backward          │
         │  = 60 directional scans / forward pass    │
         └────────────────┬───────────────────────────┘
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│ RGB-Decoder   │ │ Change Decoder│ │ Aux Heads     │
│ 3× VSS Blocks │ │ \|last-first\|│ │ (carbon,      │
│ + skip conn.  │ │ + time FiLM   │ │  canopy, etc) │
│ → 11 heads    │ │ → 4 heads     │ │ → 8 heads     │
└───────────────┘ └───────────────┘ └───────────────┘
```

### Technical Specifications

| Component | Configuration |
|-----------|---------------|
| **Encoder depth** | 4 stages, 1 VSS block per stage |
| **Decoder depth** | 3 VSS blocks (RGB) + 2 VSS blocks (Change) |
| **Hidden dimension** | 96 (encoder), expands to 768 (bottleneck) |
| **State dimension (d_state)** | 16 |
| **Expand factor** | 2 |
| **Scan directions** | 6 (encoder) + 4 (decoder) = 10 per block |
| **Total scans/forward** | 60 |
| **Parameters** | 25.3M (full model) / 2.1M (smoke config) |
| **Selective scan** | CUDA `mamba_ssm` (production) / Chunked Hillis-Steele (fallback, verified gradients) |
| **Precision** | FP16 autocast (Turing/T4), BF16 (Ampere+) — gated on compute capability |
| **Activation checkpointing** | Selective: large feature maps only; deep VSS blocks skip to recover compute |

### Curriculum Learning (3 Phases)

| Phase | Epochs | Active Heads | Rationale |
|-------|--------|--------------|-----------|
| 1 | 1–2 | `seg` (deep sup), `species`, `quality`, `boundary` | Land cover foundation; no change/aux gradients |
| 2 | 3–5 | + `change`, `change_year`, `recovery`, `damage` | Change detection on stabilized features |
| 3 | 6–8 | + `carbon`, `canopy`, `hydro`, `eco`, `risk` | Biophysical proxies on mature representation |

**Default schedule (v11.8)**: 8 epochs, phases at 2/5/8, EMA decay 0.99

---

## Input/Output Specification

### 25-Channel Input Cube (T, 25, H, W)

| Channels | Source | Description | Preprocessing |
|----------|--------|-------------|---------------|
| 0–9 | Sentinel-2 SR | B1,B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12 (10 bands) | Log10(x+1), per-channel z-score |
| 10 | Sentinel-2 SCL | Scene Classification Layer | Raw (0=NA→dataset mean post-norm) |
| 11–12 | Sentinel-1 | VV, VH (dB) | Clipped [-25, 5], z-score |
| 13–14 | Sentinel-1 std | VV_std, VH_std (temporal std, dB) | Z-score |
| 15–16 | ALOS PALSAR-2 | HH, HV (dB) | Clipped [-25, 5], z-score |
| 17 | CHIRPS | Precipitation (mm) | Clipped [0, 6000], log10(x+1), z-score |
| 18 | Tide Model | Inundation prior (mm) | Z-score |
| 19–24 | Auxiliary (6) | Elev, Slope, NDVI trend, Flood freq, LST trend, S1 trend | Z-score |

### Target Schema (kept OUTSIDE the cube — v11 fix)

All targets use **255 = ignore** (classification) or **NaN / -999 = ignore** (regression):

| Target | Type | Classes/Range | Source |
|--------|------|---------------|--------|
| `label` | Segmentation | 0–5 (6 classes) | WorldCover + mangrove rules |
| `species` | Segmentation | 0–2 (3 classes) | Species maps |
| `change` | Binary | 0/1 | WorldCover transition 2020→2021 |
| `change_year` | Regression | Year (e.g., 2021) | WorldCover transition year |
| `recovery` | Binary | 0/1 | Post-change regrowth |
| `debris` | Binary | 0/1 | Cyclone/storm debris |
| `carbon` | Regression | t/ha (≥0) | GEDI allometry proxy |
| `eco` | Regression | Composite index | LST + moisture |
| `risk` | Regression | [0,1] | Multi-hazard composite |
| `gedi` | Regression | m (canopy height) | GEDI shots |
| `depth` | Regression | m (water depth) | Bathymetry / inundation prior |

### Scene Schemas (auto-detected)

**A) Folder of dated step NPZs** (v8/v9 superset):
```
scene_x/
  step_2020.npz  → {s2, scl, s1, s1_std, lband, precip, inundation, aux, date}
  step_2021.npz
  step_2022.npz  → + labels: {label, carbon, eco, change, risk, species, debris, recovery, change_year, gedi, depth}
```

**B) Single cube NPZ** (v9): `cube (T,19,H,W)` + optional `dates` — auto-remapped to 25 channels.

### Raw GEE Export → Packed NPZ

Use `gee_dataset_builder_v11.py` Part A to export `{aoi}_{year}.tif` + `{aoi}_static.tif` to Google Drive. Then on Kaggle:

```python
main(["build"])  # Packs raw TIFFs → v11 NPZ scenes in /kaggle/working/data/{train,val,test}/
main("train")    # Trains on packed data
```

---

## Training Methodology

### Memory-Safe Streaming Loader

- **Dual-mode loading**: Scenes < `BS11_SCENE_CACHE_MB` (default 4000 MB) load resident; larger scenes stream in bounded chunks
- **Synchronous H2D copies**: No pinned/non-blocking transfer cache — eliminates ~70 MB/batch host-RAM leak from CUDA CachingHostAllocator
- **Worker management**: `num_workers=2` auto on Kaggle (prefetch=2); `--workers 0` for inline debugging
- **Process-tree PSS watchdog**: Checkpoints and stops at 28 GB (30 GB cgroup limit)

### Exact Resume (v11.7+)

`last_v11.pt` is an **atomic complete training state**:

- Model + EMA weights
- Optimizer + scheduler + AMP scaler
- Learned task weights
- **Exact micro-batch position** (epoch, step, accumulation step)
- Metric accumulators, early-stop state, RNG states (Python, NumPy, Torch, CUDA)
- Dataset fingerprint + complete Config

**Resume continues at the next micro-batch**, not the next epoch. Loader-affecting config cannot change during partial-epoch resume. Legacy model-only checkpoints are rejected.

### OOM Recovery

On CUDA OOM:
1. Restore epoch-start snapshot (model/EMA/optimizer/scheduler/RNG)
2. Halve micro-batch size
3. Increase accumulation to preserve effective batch
4. Rebuild loaders, zero gradients, retry epoch

No silent partial-update acceptance.

### Loss & Optimization

| Component | Configuration |
|-----------|---------------|
| **Segmentation** | Focal-Dice (α=1.0, γ=2.0) + Deep Supervision (×0.4) |
| **Change** | BCE + Focal (α=0.75, γ=2.0) + Conformal threshold calibration |
| **Regression** | Heteroscedastic Gaussian NLL (μ, logσ²) |
| **Task weighting** | Learned log-variance (Kendall et al. 2018) |
| **Optimizer** | AdamW (lr=1e-4, weight_decay=0.01, β=(0.9, 0.999)) |
| **Scheduler** | Cosine annealing with warmup (500 steps) |
| **Gradient accumulation** | 2 (effective batch=4 on batch=2) |
| **EMA decay** | 0.99 (warms faster than 0.999 for short runs) |

### Early Stopping

- **Arm epoch**: 4 (EMA weights need ~10 epochs to absorb training at decay=0.99)
- **Patience**: 2 epochs without val mIoU improvement
- **Action**: Stop training, run post-hoc calibration, preserve `best_v11.pt`

---

## Kaggle Quickstart

### Prerequisites

- Kaggle notebook with **GPU T4 ×2** (16 GB each) or **P100**
- Dataset: `mangrove-v11` at `/kaggle/input/mangrove-v11/` (or upload as zip)
- Internet for `mamba-ssm` auto-install (~1–2 min prebuilt wheel)

### Cell 1: Import (defines everything, runs nothing)

```python
# Paste entire blue_sentinel_v11_kaggle.py here, or:
# !cp /kaggle/input/blue-sentinel-v11/blue_sentinel_v11_kaggle.py .
from blue_sentinel_v11_kaggle import main
```

### Cell 2: Smoke Test (2–5 min, **always run first**)

```python
main(["smoke", "--no-mirror"])
# Verifies: forward/backward, all 14 heads, loss, metrics, checkpoint save/load, export, GradCAM
```

### Cell 3: Benchmark (optional, real-data timing)

```python
main(["benchmark", "--benchmark-batches", "30", "--no-mirror"])
# Reports: sec/micro-batch, process-tree RSS, CUDA peak alloc/reserved
```

### Cell 4: Full Training

```python
main("train")
# Default: 8 epochs, batch=2, accum=2, 192px, T=3, 600 patches/epoch
# Outputs: best_v11.pt, last_v11.pt, training_log.csv, config_v11.json, 
#          training_curves.png, dataset_overview.png, calibration_certificate.json
```

### Cell 5: Resume After Session Cut

```python
main(["train", "--resume"])
# Continues at exact next micro-batch; no work lost
```

### Cell 6: Evaluation & Export

```python
main(["eval", "--test-dir", "/kaggle/working/data/test"])
main(["export", "scene_dir_or_npz", "ref.tif", "/kaggle/working/out"])
# Generates: GeoTIFF (all heads), GeoJSON (change polygons), STAC catalog, MRV summary JSON, dashboard PNG
```

### Cell 7: Temporal Smoothing (post-processing)

```python
main(["smooth", "dir_with_seg_probs_npz"])
# HMM/Viterbi smoothing across time steps
```

---

## Artifacts & Reproducibility

### Checkpoint Artifacts (output_v11/)

| File | Size | Description |
|------|------|-------------|
| `best_v11.pt` | ~194 MB | Best validation mIoU epoch + full training state |
| `last_v11.pt` | ~194 MB | Latest atomic state (epoch boundary or 50-step mid-epoch) |
| `best_v11_kaggle.pt` | ~194 MB | Alias for Kaggle working dir persistence |
| `last_v11_kaggle.pt` | ~194 MB | Alias for Kaggle working dir persistence |
| `pretrain_encoder_v11.pt` | ~2.6 MB | SimMIM encoder weights (stems + 4-stage VSS) |
| `smoke_v11.pt` | ~16 MB | Smoke test checkpoint (dim=32 config) |
| `norm_stats_v11_*.npz` | ~1 KB | Per-dataset-fingerprint normalization (mean, var, class α) |

### Logs & Diagnostics

| File | Format | Description |
|------|--------|-------------|
| `training_log.csv` | CSV | Epoch: loss, mIoU, val_loss, val_mIoU, change_F1, carbon_MAE, hydro_MAE, canopy_MAE |
| `epoch_metrics.jsonl` | JSONL | Per-epoch: all task losses, per-class IoU/support, task weights, physical MAEs |
| `change_diagnostics.json` | JSON | PR curves, best-F1 threshold, score histograms (resume-safe) |
| `confusion_val.csv` | CSV | Validation confusion matrix per epoch |
| `calibration_certificate.json` | JSON | Split-conformal positive-pixel recall calibration (α=0.1) |
| `label_coverage.json/png` | JSON/PNG | Pre-training full-AOI class counts, mangrove fraction, GEDI support |
| `training_curves.png` | PNG | 2×2 report-ready: loss(log), mIoU★, LR, aux heads + curriculum shading |
| `dataset_overview.png` | PNG | S2 true-color, class map, overlay + legend for 4 scenes |
| `diagnostic_curves.png` | PNG | Fixed-weight seg loss, physical MAEs, task weights, class IoUs (both mIoU modes) |

### Review Queue (Active Learning)

| File | Description |
|------|-------------|
| `review_queue/manifest.json` | Tile scores, epistemic uncertainty, reasons, dates |
| `review_queue/review_*.npz` | Input cube (3,25,64,64), predictions, quality maps |

### Reproducibility Metadata

```json
// config_v11.json — complete Config dataclass (all hyperparameters)
// dataset_version.json — {fingerprint, train_scenes, val_scenes, test_scenes, timestamp}
```

**Full resume checkpoints are 350–450 MB** (include Adam state). **Download `best_v11.pt`, `last_v11.pt`, and `training_log.csv` before the Kaggle working directory expires.**

---

## Validation Results

### Training Log (Epoch 1 — v11.8.3 defaults)

| Epoch | Phase | LR | Loss | mIoU | Val Loss | Val mIoU | Change F1 | Carbon MAE | Hydro MAE | Canopy MAE |
|-------|-------|-----|------|------|----------|----------|-----------|------------|-----------|------------|
| 1 | 1 | 1.0e-4 | 1.9268 | 0.3710 | 387.43 | 0.0883 | 0.0000 | 6.64 | 1.50 | 6.04 |

**Interpretation**: Phase 1 (segmentation only) achieves **train mIoU 0.37** but **val mIoU 0.09** — expected for epoch 1 with EMA at ~27% warmup (decay 0.99). Val mIoU becomes meaningful from epoch 2–3 as EMA absorbs training.

### Calibration Certificate (v11.8.3)

```json
{
  "type": "positive-pixel split-conformal recall calibration",
  "alpha": 0.1,
  "threshold": 0.033875,
  "n_positive_pixels": 3303,
  "caveat": "Targets approximate positive-pixel recall only; does not bound false positives or precision. Formal coverage requires exchangeability and calibration data separate from model selection. Spatially correlated pixels and AOI-level shifts weaken the guarantee. Recalibrate on region/season/sensor/date change."
}
```

### Review Queue (Top 4 Epistemic Uncertainty Tiles)

| Tile | Score | Coordinates | Primary Reason | Dates |
|------|-------|-------------|----------------|-------|
| 0 | 0.305 | (0, 0) | epistemic(0.031) | 2020.5, 2021.5, 2022.5 |
| 1 | 0.260 | (64, 128) | epistemic(0.026) | 2020.5, 2021.5, 2022.5 |
| 2 | 0.250 | (0, 64) | epistemic(0.025) | 2020.5, 2021.5, 2022.5 |
| 3 | 0.247 | (0, 128) | epistemic(0.025) | 2020.5, 2021.5, 2022.5 |

### Normalization Statistics (25 channels)

| Statistic | Mean | Variance Range | Class α (5 classes) |
|-----------|------|----------------|---------------------|
| Channel means | -20 to 1503 | 0.0005 – 746,664 | 0.89 – 1.05 (sum≈5) |

*Note: `norm_stats_v11_85326d90fce393f8.npz` shows elevated mean/var (different dataset fingerprint — likely raw GEE export with different scaling).*

### Model Checkpoints

- **Full model**: 25,349,440 parameters (dim=96)
- **Smoke model**: 2,081,306 parameters (dim=32)
- **Pretrain encoder**: 2.6 MB (stems + 4-stage VSS only)

---

## Scientific Limitations

1. **Prototype split**: 5 train / 2 val / 1 test AOIs. Thousands of overlapping patches ≠ thousands of independent geographic samples. Spatial autocorrelation inflates apparent performance.

2. **Pseudo-label circularity**: Several labels are **deterministic derivatives of input layers**:
   - JRC water occurrence → both S1/S2 inputs AND water labels
   - NDMI / inundation proxy → both auxiliary inputs AND hydro labels
   - Validation measures **pseudo-label agreement**, not independent field accuracy.

3. **Historical mapping only**: WorldCover change labels describe the **2020–2021 transition**. New datasets assign `change_year=2021`; later inputs provide context only. This is **retrospective mapping**, not causal forecasting or early-warning validation.

4. **Carbon/hydro are proxies**: Carbon uses placeholder GEDI allometry; hydro falls back to inundation prior. **Not credit-grade biomass or bathymetry**. Field/plot calibration and independent validation required.

5. **Conformal calibration scope**: Targets positive-pixel recall (α=0.1) only. Does **not** bound false positives, precision, or spatial error structure. Spatial correlation and model-selection-on-validation weaken formal coverage.

6. **Self-supervised pretraining optional**: SimMIM pretraining exists but is **not recommended** for initial 30-hour weekly quota on only 5 AOIs. Supervised curriculum is more sample-efficient.

7. **Class 5 (Other Tree Cover) requires rebuild**: Old NPZ packs lack class 5. Run `main(["build"])` on raw GEE exports to obtain corrected supervision and new Rufiji AOI.

---

## Repository Structure

```
ULTIMATRIX/
├── blue_sentinel_v11_kaggle.py     # ← Main Kaggle system (289 KB, single file)
├── gee_dataset_builder_v11.py      # ← Earth Engine export builder (18 KB)
├── blue-sentinel-v11.py            # ← Workstation lineage (142 KB)
├── band_slicing.py                 # ← Utility: band indexing
├── conv.py                         # ← Utility: depthwise conv helpers
├── mangrove-*.py                   # ← Legacy versions (v3–v8)
├── test_v11_resume.py              # ← Exact mid-epoch interruption regression
├── test_v11_epoch_resume.py        # ← Completed-epoch RNG/resume regression
├── test_v11_oom.py                 # ← Clean OOM-retry regression
├── test_v11_memory.py              # ← Repeated-worker host-RAM regression (20 epochs)
├── test_v11_targets.py             # ← Dirty-label / NaN nodata regression
├── output_v11/                     # ← Generated artifacts (gitignored)
│   ├── *.pt                        # Checkpoints
│   ├── *.npz                       # Normalization, review queue
│   ├── *.csv                       # Logs, confusion
│   ├── *.json                      # Calibration, config, dataset version
│   └── *.png                       # Curves, dataset overview
├── assets/                         # ← Committed visual assets
│   ├── training_curves.png
│   ├── dataset_overview.png
│   └── training_log.csv
├── .gitignore
├── LICENSE
└── README.md                       # ← This file
```

### CPU Regression Coverage (v11.8)

| Test | Coverage |
|------|----------|
| `test_v11_resume.py` | Mid-epoch interruption: inline + 2-worker match uninterrupted control with **zero tensor difference** |
| `test_v11_epoch_resume.py` | Epoch-complete: next-epoch RNG, optimizer, loader continuation match 2-epoch control with **zero tensor difference** |
| `test_v11_oom.py` | Simulated OOM in real forward after optimizer step: traceback release, CPU-snapshot restore, effective-batch-preserving retry matches clean control |
| `test_v11_memory.py` | 20 repeated 2-worker epochs: post-warmup RSS slope **0.041 MB/epoch**, **4.6 MB net growth over 16 epochs** |
| `test_v11_targets.py` | Dirty labels (≥num_classes) and NaN nodata without NaN losses |

> **Note**: CPU tests validate memory safety, resume correctness, and loss semantics. **Full-size CUDA/T4 run required** for production VRAM, throughput, and long-session host memory validation.

---

## Version History (Key Milestones)

| Version | Date | Key Changes |
|---------|------|-------------|
| **v11.8.3** | Dec 2024 | AOI=scene auto-split fix; handles 8 AOIs with 5 temporal NPZs each |
| **v11.8.2** | Dec 2024 | Flat AOI auto-split (5/2/1 alphabetical); arbitrary /kaggle/input paths |
| **v11.8.1** | Dec 2024 | ZIP prep loop fixes: early exit, atomic extraction marker, 19.5 GB cap guard |
| **v11.8.0** | Dec 2024 | **Scientific labels**: 6 classes (add Other Tree Cover), honest water names, Rufiji delta AOI, SCL=0 nodata handling, full-AOI label coverage report, per-epoch JSONL diagnostics, change PR curves, confusion matrices |
| **v11.7.1** | Nov 2024 | Measured 30-hr weekly plan: 192px/T3, 600 patches/epoch, 8 epochs (phases 2/5/8) |
| **v11.7.0** | Nov 2024 | **Exact resume**: atomic checkpoints, micro-batch continuation, OOM recovery, single-GPU default |
| **v11.6.2** | Oct 2024 | Training curves + dataset overview PNGs (auto-generated each epoch) |
| **v11.5.6** | Aug 2024 | **Persistent pinned staging buffer** — fixed ~70 MB/batch host-RAM leak |
| **v11.4.7** | Jul 2024 | DataParallel mirror mode fixed (per-replica autocast, CPU DropPath RNG) |
| **v11.4.4** | Jul 2024 | Gradient accumulation (replaced DataParallel), DropPath CPU RNG |

---

## Citation

If you use Blue Sentinel in your research, please cite:

```bibtex
@software{blue_sentinel_apex_v11,
  title        = {Blue Sentinel APEX v11: Unified Spatio-Temporal State Space Model for Mangrove Ecosystem Monitoring},
  author       = {Raman, Ayush},
  version      = {11.8.3},
  year         = {2024},
  url          = {https://github.com/aayushraman07/blue-sentinel-mangrove-mrv},
  note         = {Single-file Kaggle-ready system; 25-channel input; 14 output heads; exact resume; split-conformal calibration}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- **Mamba/SS2D**: Gu & Dao (2023), *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
- **Selective Scan CUDA**: `mamba-ssm` team (Astral Shard prebuilt wheels)
- **Conformal Prediction**: Angelopoulos & Bates (2021), *A Gentle Introduction to Conformal Prediction*
- **WorldCover**: ESA 2021 10 m land cover (change labels)
- **GEDI**: NASA Global Ecosystem Dynamics Investigation (canopy height)
- **CHIRPS**: Climate Hazards Group InfraRed Precipitation with Station data
- **Sentinel Hub / Google Earth Engine**: Data access and preprocessing

---

*Generated with Blue Sentinel APEX v11.8.3 — "MANGROVE ECO-MONITOR — UNIFIED SPATIO-TEMPORAL SSM"*