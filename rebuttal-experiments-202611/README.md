# Rebuttal experiment record for ICLR 2027 #12558

This directory contains source scripts, protocols and raw output arrays for the November 2026 rebuttal of *Do Time Series Foundation Models Use Imputed Values?*. It is an auditable result/code record, not a self-contained offline training environment.

## Experiment map

- **Augmentation-matched Chronos-Bolt CPT, three native/dual pairs:** `evidence/mac-evidence/native_cpt_20261107/`, `evidence/a100-40gb/`, and `evidence/mac-evidence/followup_20261108/`. Seeds are 20260826, 20260827 and 20260828. The records include training protocols, 5,000-update results, evaluation summaries, paired cells and saved per-window errors where retained by the original evaluators.
- **Exact-count missingness and Figure 3 controls:** `evidence/a100-80gb/s12558_rate/` and `evidence/mac-fig3-equal-rate/`.
- **Fixed normalization and full-channel adapter evaluation:** `evidence/mac-evidence/rebuttal_20261107/` and `evidence/old-a100-coverage/`.
- **Recorded gaps, native paths and validation-selected conventions:** `evidence/a100-80gb/s12558_gift/` and `evidence/mac-evidence/gift_replay_20261107/`.
- **Final-CPT SAITS/BRITS evaluation:** `evidence/a100-80gb/s12558_imputer_20261107/` and `evidence/mac-evidence/imputer_20261107/`.

Historical experiment identities are preserved. The new rebuttal runs are not substitutes for unavailable original S23 imputer weights, original S37 per-window forecasts or the historical pre-submission corpus cache.

## Table 3 own-clean reanalysis

Run from the repository root:

```bash
python3 rebuttal-experiments-202611/analysis/compute_table3_ownclean.py \
  --output rebuttal-experiments-202611/analysis/table3_ownclean.json
```

The script uses only the Python standard library. For each seed and arm, it takes the median of four mechanism-specific per-window median own-clean relMSE values within each dataset, then the median across nine datasets. This reproduces the stock anchors 3.507705, 1.570712 and 1.505243 for zero, linear and oracle fills, matching the manuscript's rounded 3.51, 1.57 and 1.51. Clean change uses the median of nine per-dataset mean clean-MSE ratios against stock. Three-seed summaries use the mean and sample standard deviation; no checkpoint or fill is selected from test outcomes.

## Data boundaries

Input datasets, training corpora/caches, model and adapter weights, optimizer states and virtual environments are not included. CPT synthetic and imputer NPZ files contain saved per-window errors, not forecast tensors. Full-channel `ids.npz` files contain window/channel indices. Some original evaluators did not save forecast tensors or every generated mask bitmap; the retained code, seeds and indices are documented separately.

## Integrity and provenance

This public copy was curated from archive commit `3e97704fc5d0820975631c0b4e3e431c7d970398`. Internal response-writing workbench scripts, the full local-path manifest and machine-specific connection details are excluded. Runtime input locations are represented by `/path/to/...` placeholders. Scientific result values are unchanged.

`result-verification.json` records the original archive's scope checks. After making the public copy, all Python files were parsed and all JSON files were decoded successfully. `SMALL_FILE_SHA256SUMS` covers every file in this public directory except the checksum file itself; verify from this directory with:

```bash
shasum -a 256 -c SMALL_FILE_SHA256SUMS
```
