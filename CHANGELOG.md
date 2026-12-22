# Changelog

Dates are git commit timestamps, or file modification times when a file predates the repository. Version labels inside the source are not assigned calendar days unless a file or a commit supports that day.

## 2026-12-19

- Reorganized the tree into a research release: architecture, data, and lineage documents, an archive of v3–v11, and a front page that carries the run figures, the weight files, and the commands.
- Added the 19 December 2026 faculty-review manuscript under `papers/`. It reports the archived run and does not add a held-out test result.
- The development record runs from the oldest retained file (6 August 2026) through the archived v11.8.3 run. February 2026 is the author's stated start. No source from February through July is in the tree, and none was added.

## 2026-12-18

- Kaggle artifacts for v11.8.3 committed with Git LFS: `best_v11.pt`, `last_v11.pt`, six figures, training log, epoch diagnostics, normalization stats, and checksums.

## 2026-11-09

- First commit. Blue Sentinel v11.6.2.

## Retained source from before the first commit

File modification times, collected in [docs/LINEAGE.md](docs/LINEAGE.md).

- 6–10 August 2026: converters, the Keras lineage (v3–v8), and the first PyTorch selective-scan model (v9).
- 26 October 2026: `blue-sentinel-v11.py`, the merge that the Kaggle edition descends from.
- 6–13 December 2026: resume and memory tests, then `gee_dataset_builder_v11.py`.
