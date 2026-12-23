# Matched native / restored-interface CPT

One paired training seed (20260826), 5,000 updates per arm, same stock initialization, corpus reconstruction, sampled windows, augmentation, optimizer and actual S53 mode schedule. These are newly trained paired models, not a comparison against historical P8 alone.

Ratios below are dual/native; below 1 favors dual. Synthetic ratios first compare mean absolute MSE within each dataset × mechanism × rate cell, then take the median across 72 cells. Window rows may be dependent; they are not independent training replications.

| CPT weight fraction | Fill | Median cell dual/native | Dual cell wins | Native/stock | Dual/stock |
|---|---|---:|---:|---:|---:|
| mix1 | zero | 1.049495 | 19/72 | 0.811372 | 0.832502 |
| mix1 | alpha0 | 0.996343 | 38/72 | 1.019567 | 0.992838 |
| mix1 | alpha0.5 | 0.950543 | 51/72 | 1.062450 | 0.986162 |
| mix1 | alpha1 | 0.981936 | 44/72 | 1.096484 | 1.087889 |
| mix0.5 | zero | 1.079444 | 12/72 | 0.830155 | 0.914771 |
| mix0.5 | alpha0 | 0.988174 | 39/72 | 0.983697 | 0.972321 |
| mix0.5 | alpha0.5 | 0.952937 | 49/72 | 0.994506 | 0.941882 |
| mix0.5 | alpha1 | 0.973042 | 45/72 | 1.001463 | 0.974546 |

Clean mean-MSE ratios are computed per dataset relative to stock and then summarized by the median over nine datasets.

| Model | Clean ratio | Mean permutation rho (9 cells) |
|---|---:|---:|
| stock | 1.000000 | 1.56102e-06 |
| native_s20260826_mix1 | 1.103130 | 2.33003e-06 |
| dual_s20260826_mix1 | 1.074511 | 0.689355 |
| native_s20260826_mix0.5 | 1.032298 | 2.0603e-06 |
| dual_s20260826_mix0.5 | 1.031968 | 0.682602 |

Fill-quality response uses each model's absolute MSE with oracle fills divided by its MSE with linear fills, summarized across the same 72 cells. Native fills still affect full-context normalization, so this ratio alone does not establish position-specific use.

| Model | Oracle/linear MSE | Oracle cell wins |
|---|---:|---:|
| stock | 0.977634 | 56/72 |
| native_s20260826_mix1 | 1.004696 | 24/72 |
| dual_s20260826_mix1 | 0.984818 | 47/72 |
| native_s20260826_mix0.5 | 0.987723 | 49/72 |
| dual_s20260826_mix0.5 | 0.950813 | 56/72 |

The GIFT results use the previously fixed source-row split and preserve all four fills in the machine-readable report. Fill choice uses validation rows only. The native numeric-fill comparison here retains observation flags to isolate the interface intervention; it differs from the earlier released-stock values-only deployment replay.

| CPT weight fraction | Validation-selected native fill | Dual fill | Native test median MASE | Dual test median MASE | Dual/native |
|---|---|---|---:|---:|---:|
| 1 | nan | linear | 0.832494 | 0.837811 | 1.006386 |
| 0.5 | linear | linear | 0.793618 | 0.799830 | 1.007827 |

Full per-cell errors, clean costs, recorded-gap fixed fills, permutation responses and reconstructed corpus counts are in [summary.json](summary.json) and [paired_cells.csv](paired_cells.csv). Negative cases remain included. This single training pair does not estimate variation across training seeds.
