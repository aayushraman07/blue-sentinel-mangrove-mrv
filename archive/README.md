# Archive

These files are the road to v11.8.3. None of them is the model to train or cite. The trainer, the evaluator, and the exporter are `blue_sentinel_v11_kaggle.py` at the repository root. The dataset builder is `gee_dataset_builder_v11.py`.

| File | Lineage | Stack |
|---|---|---|
| `conv.py` | 6 Aug 2026 | GeoTIFF windows to NPZ for the early fusion net |
| `mangrove-fusion-v3.py` | revised 7 Aug 2026 | Keras dual-branch U-Net, five classes, spectral indices |
| `mangrove-swin-v4.py` | 7 Aug 2026 | Siamese Swin, cross-attention, six heads |
| `mangrove-ecomonitor-v5.py` | 7 Aug 2026 | First file to carry the name Blue Sentinel |
| `mangrove-enrich-v6.py` | 7 Aug 2026 | Temporal transformer, change dating, conformal alerts |
| `mangrove-ecomonitor-v7.py` | 7 Aug 2026 | Multi-temporal core, Kendall weighting, EMA |
| `mangrove-ecomonitor-v8.py` | 8 Aug 2026 | Full loss layer and the GIS export suite |
| `band_slicing.py` | 8 Aug 2026 | 38-band pair converter for the v8 schema |
| `blue-sentinel-v9.py` | 10 Aug 2026 | First PyTorch selective-scan model |
| `blue-sentinel-v11.py` | 26 Oct 2026 | Desktop merge of v8 and v9, parent of the Kaggle edition |

Read [the development record](../docs/LINEAGE.md) for what each step was for. The Kaggle file's own header is the changelog of v11.4 through v11.8.3.
