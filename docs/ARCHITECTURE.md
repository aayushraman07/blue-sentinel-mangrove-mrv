# Architecture

Blue Sentinel v11.8.3 is a hierarchical state-space U-Net with a second, time-conditioned decoder for change. The implementation is `BlueSentinelV11` in `blue_sentinel_v11_kaggle.py`. The figure on the front page is the same design, drawn to scale of the ideas rather than the tensors.

## Input

A training sample is a float cube `(T, 25, H, W)`. The archived run uses `T = 3` (first, middle, and last year of a five-year stack) and `H = W = 192`.

| Channels | Sensor | Notes |
|---|---|---|
| 0–9 | Sentinel-2 surface reflectance | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 |
| 10 | Scene classification layer | SCL 0 is nodata. After normalization those pixels are filled with the dataset mean so a black export border cannot become a site cue. |
| 11–14 | Sentinel-1 GRD | VV, VH, and the temporal standard deviation of each, in dB |
| 15–16 | ALOS-2 / PALSAR-2 yearly mosaic | HH, HV, in dB |
| 17 | CHIRPS | Precipitation, millimetres, clipped |
| 18 | Tide-model inundation prior | Millimetres |
| 19–24 | Static context | Elevation, slope, NDVI trend, flood frequency, LST trend, Sentinel-1 trend |

Labels are not channels. They live on the last time step of a scene folder, or they are read out of a legacy cube and remapped. See [DATA.md](DATA.md).

Per-channel mean and variance are computed on the training scenes, stored in `norm_stats_*.npz`, and frozen into the checkpoint as buffers.

## Stems

Three convolutions see disjoint channel groups, each mapping to width `D = 96`:

- optical, channels 0–10
- radar, channels 11–16
- context, channels 17–24

A 1×1 convolution mixes the three feature maps. Weights are shared across time.

## Encoder

Four stages, depths `(2, 2, 2, 2)`, widths `96, 192, 384, 768`. Patch merging concatenates each 2×2 neighbourhood and projects it with a linear layer.

Every stage is a stack of visual state-space blocks.

1. Layer-norm and a linear expansion (`expand = 2`).
2. A depthwise 3×3, with a one-shot cuDNN fallback if the grouped convolution finds no engine.
3. A selective scan. State size `d_state = 16`, chunk length 512. On CUDA, `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` is required for a full-size run. A chunked PyTorch scan exists for tiny diagnostics and is refused at production size unless `--allow-slow-scan` is passed.
4. Four spatial directions: rows, flipped rows, columns, flipped columns. When `T > 1`, two more scans walk time forward and backward at each pixel.
5. The six outputs are summed, gated, and projected back to the stage width. Drop-path rises linearly to 0.1. Blocks whose token count is at least 4096 are activation-checkpointed during training.

## Decoders

The segmentation decoder upsamples the last date, concatenates the matching skip, and runs a single-date state-space block. A deep-supervision head reads the stride-2 map.

The change decoder never sees the raw cube. It sees the absolute difference between the last and first features at every scale. A sinusoidal embedding of the year gap, plus a pooled bottleneck context, produces a FiLM scale and shift at each change stage.

Phase 1 (`epochs 1–2` in the archived schedule) returns after the segmentation heads and does not build the change branch. Phase 2 ramps auxiliary loss. Phase 3 trains the full objective. `set_phase` freezes the unused parameters rather than hoping a zero weight is enough.

## Heads

| Head | Tensor | Supervision in the archived run |
|---|---|---|
| `seg`, `seg_deep` | 6-class logits | WorldCover-derived labels. Symmetric cross-entropy, label smoothing 0.05, ignore index 255. |
| `species` | 3-class logits | Disabled. No `species` key. Names reserved: Avicennia, Rhizophora, Other. |
| `quality`, `boundary` | 1 logit each | Derived from the label geometry. Always available. |
| `carbon` | mean and log-variance | Present. Heteroscedastic Gaussian NLL. Scale 100 t/ha. |
| `eco` | 2 channels | Present. LST and a moisture index. |
| `risk` | 1 logit | Disabled. No `risk` key. |
| `hydro_mu`, `hydro_var` | softplus mean and variance | Pseudo-label from the inundation prior when `depth` is absent. |
| `canopy` | metres, via a scale of 30 | Sparse GEDI footprints. Masked L1. |
| `change`, `change_year`, `recovery` | logits / year | Present. |
| `damage` | 1 logit | Disabled. The file key it expects is `debris`. |

Task weights are either fixed or learned as Kendall uncertainties (`task_weighting = "learned"`). The diagnostic log stores both the weighted total and a fixed-weight segmentation loss so epochs stay comparable when the learned weights move.

## Why a scan, after Swin

v4 through v8 attend inside shifted windows. v9 replaces that with a selective scan because a mangrove pixel is a short time series sitting in a long spatial transect: tidal creeks, a seaward edge, a landward ecotone. A scan walks those axes at linear cost. v11 keeps the scan and puts the v8 product heads back on top, which is the whole point of the October merge.

## What a forward pass returns

`forward(x, dates)` expects `x` as `(B, T, 25, H, W)` and `dates` as decimal years `(B, T)`. During phase-1 training the dictionary holds `seg`, `seg_deep`, `quality`, and `boundary`. Otherwise it also holds the change and regression heads. Inference loads the EMA shadow when the checkpoint has one (`load_checkpoint`).

Export (`export_products`) tiles a scene with overlap and a Hann window, optionally with test-time flips, and writes class maps, probabilities, change alerts, an MRV table (area, aboveground biomass, CO₂e with a reported interval), a STAC item, GeoJSON change polygons, and a small HTML dashboard. Those products inherit every limitation of the checkpoint that produced them.
