# Data

No public benchmark ships the 25-channel scene schema this model trains on. `gee_dataset_builder_v11.py` builds it.

## Eight deltas

Part A of the builder exports one GeoTIFF per area of interest per year, plus a static stack, from the public Earth Engine catalogue. Centres and half-widths are in the script. The half-width is in degrees, so a 0.10° box is about 11 km on a side and about a thousand pixels at 10 m.

| AOI | Region | Split in the archived run |
|---|---|---|
| `borneo_kalimantan` | Kalimantan, Borneo | train |
| `gulf_guayaquil` | Gulf of Guayaquil | train |
| `irrawaddy_mm` | Ayeyarwady, Myanmar | train |
| `mekong_vn` | Mekong, Vietnam | train |
| `papua_id` | Papua, Indonesia | train |
| `rufiji_tz` | Rufiji, Tanzania | validation |
| `sundarbans_bd` | Sundarbans | validation |
| `zambezi_mz` | Zambezi, Mozambique | reserved test |

The split is alphabetical, five, two, and one. It is geographic: an AOI never appears in two splits. It is not a spatial block design inside an AOI, and the two validation deltas are not a sample of the world's mangroves. Zambezi was held out and has no metrics in this repository.

The Rufiji centre was moved to 39.30° E, 8.00° S after an earlier box landed on inland savanna.

## Sensors

| Product | Earth Engine id | Role |
|---|---|---|
| Sentinel-2 SR Harmonized | `COPERNICUS/S2_SR_HARMONIZED` | 10 reflectance bands + SCL |
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | VV, VH mean and standard deviation |
| ALOS-2 / PALSAR-2 mosaic | `JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH` | HH, HV |
| CHIRPS daily | `UCSB-CHG/CHIRPS/DAILY` | rain |
| Global Surface Water | `JRC/GSW1_4/GlobalSurfaceWater` | occurrence, used with the tide prior |
| NASADEM | `NASA/NASADEM_HGT/001` | elevation and slope |
| MODIS LST | `MODIS/061/MOD11A2` | thermal trend |
| ESA WorldCover | `ESA/WorldCover/v100` (2020), `v200` (2021) | class 95 is the mangrove extent used to build labels |
| GEDI L2A | `LARSE/GEDI/GEDI02_A_002_MONTHLY` | `rh98` canopy height, sparse |

Years requested by the builder: 2019, 2020, 2021, 2022, 2023. The trainer keeps three of them.

## Scene layout

```
train/<aoi>/step_2019.npz
train/<aoi>/step_2020.npz
...
val/<aoi>/step_YYYY.npz
test/<aoi>/step_YYYY.npz
```

A step file carries `s2`, `scl`, `s1`, `s1_std`, `lband`, `precip`, `inundation`, `aux`, and `date`. The last step also carries `label` (0–5, 255 ignore), `change`, `recovery`, `change_year`, `gedi`, `carbon`, and `eco`. Species, debris, risk, and measured depth are omitted on purpose. The trainer disables any head whose key is missing, and it falls back to the inundation prior for the hydro head.

A legacy single-file cube `(T, 19, H, W)` is still accepted and remapped.

## Labels in the archived run

Counts are pixels inside each AOI, from `label_coverage.json`. Mangrove means classes 3 and 4 together.

| Scene | Split | Valid px | Mangrove | Mangrove fraction | Change + | Recovery + | GEDI px |
|---|---|---:|---:|---:|---:|---:|---:|
| borneo_kalimantan | train | 4,923,901 | 16,772 | 0.34% | 9,369 | 887 | 44,706 |
| gulf_guayaquil | train | 3,150,592 | 0 | 0 | 0 | 0 | 17,742 |
| irrawaddy_mm | train | 4,847,579 | 2,235,314 | 46.11% | 263,184 | 80,996 | 95,722 |
| mekong_vn | train | 3,136,360 | 0 | 0 | 0 | 0 | 67,123 |
| papua_id | train | 7,130,383 | 25,945 | 0.36% | 45,689 | 9,682 | 47,355 |
| rufiji_tz | val | 3,127,582 | 114,946 | 3.68% | 35,078 | 28,451 | 58,983 |
| sundarbans_bd | val | 6,770,556 | 4,425,613 | 65.37% | 48,604 | 4,685 | 187,336 |

Gulf of Guayaquil and the Mekong export contain no mangrove pixels and no positive change pixels. Irrawaddy dominates the mangrove signal in training. Sundarbans dominates it in validation. Any mIoU from this split is an agreement with these maps, on these boxes.

Class ids:

| Id | Name | Colour in the figures |
|---|---|---|
| 0 | Bare / Built / Agriculture | `#8B4513` |
| 1 | Tidal / Seasonal water | `#00BFFF` |
| 2 | Permanent water | `#191970` |
| 3 | Degraded mangrove | `#90EE90` |
| 4 | Dense mangrove | `#006400` |
| 5 | Other tree cover | `#9ACD32` |
| 255 | Ignore | drawn grey |

Class 5 exists so ordinary WorldCover forest is not pushed into class 0. Rare-class sampling boosts classes 1, 3, and 4. Permanent water is common and is not boosted.

## What the labels are

WorldCover class 95, the 2020 to 2021 transition, GEDI along its tracks, and proxies built in the export for carbon and the eco head. This bundle does not include a field inventory, a biomass plot network, or a tide-gauge depth survey. Validation measures agreement with the supplied maps.

Carbon, hydro, and canopy numbers that leave the export script are functions of those proxies and of a checkpoint that has not been tested on Zambezi. Treat the MRV table as a schema the code can fill, and treat the filled numbers from this checkpoint as experimental.

## Build it again

Part A runs in Colab, with Earth Engine authenticated against a Google Cloud project:

```bash
python gee_dataset_builder_v11.py
```

The module documents `gee_export_all(project="YOUR_GCLOUD_PROJECT")`. Part B, locally, packs Drive GeoTIFFs into step NPZs. On Kaggle the same packing is `main(["build"])` inside the trainer, which shells out to the same logic and skips scenes that already exist.

The Kaggle edition also unpacks zip datasets and, when it finds eight AOI folders of `step_*.npz` with no `train/` directory, symlinks them into the 5/2/1 split above.
