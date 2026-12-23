# 12558: augmentation-matched CPT across three pairs

The two new native/dual pairs use the same reconstructed corpus, released stock checkpoint, augmentation, and 5,000 finite optimizer updates per arm. The historical pair was trained on A100-80GB / PyTorch 2.13; the two new pairs were trained on A100-40GB / PyTorch 2.11, with the same Chronos and Transformers versions. All evaluated weights were scored on the new environment with identical input files, and the historical prediction summaries were cross-checked. The comparison is paired within each seed, and the across-pair dispersion includes the historical runtime change. Ratios below 1 favor dual.

| CPT fraction | Fill | Original pair | New pair 27 | New pair 28 | Mean across pairs |
|---:|---|---:|---:|---:|---:|
| 1 | zero | 1.049495 | 1.066809 | 1.075723 | 1.064009 |
| 1 | alpha0 | 0.996343 | 1.001360 | 1.004022 | 1.000575 |
| 1 | alpha0.5 | 0.950543 | 0.963696 | 0.946260 | 0.953500 |
| 1 | alpha1 | 0.981936 | 0.970189 | 0.954696 | 0.968940 |
| 0.5 | zero | 1.079444 | 1.063049 | 1.098107 | 1.080200 |
| 0.5 | alpha0 | 0.988174 | 0.992766 | 0.998175 | 0.993038 |
| 0.5 | alpha0.5 | 0.952937 | 0.938285 | 0.959176 | 0.950133 |
| 0.5 | alpha1 | 0.973042 | 0.954744 | 0.982993 | 0.970260 |

Synthetic risk is the median of 72 fixed cell ratios; cell risk is absolute mean MSE. See cells.csv for every pair and condition, including stock comparisons and own-clean risks. GIFT fill selection uses the same fixed source-row split and does not inspect test scores.

| CPT fraction | Seed | Native chosen fill | Dual chosen fill | Stock test MASE | Native test MASE | Dual test MASE | Dual/native |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 20260826 | nan | linear | 0.772774 | 0.832494 | 0.837811 | 1.006386 |
| 0.5 | 20260826 | linear | linear | 0.772774 | 0.793618 | 0.799830 | 1.007827 |
| 1 | 20260827 | nan | linear | 0.772774 | 0.827016 | 0.848450 | 1.025918 |
| 0.5 | 20260827 | nan | linear | 0.772774 | 0.796659 | 0.805421 | 1.010998 |
| 1 | 20260828 | nan | ffill | 0.772774 | 0.831800 | 0.837191 | 1.006482 |
| 0.5 | 20260828 | nan | linear | 0.772774 | 0.797527 | 0.802998 | 1.006860 |

The fixed-fill random and last-window sensitivities, per-dataset clean risk, location-permutation probes, and historical replay differences are in [summary.json](summary.json).

### Same-linear GIFT comparison on the source-row disjoint test

The missingness strata are the ones used in the prior report. The cells below are dual/native median MASE ratios at half interpolation on common test rows. The [complete table](gift_strata.csv) also reports stock and both arm errors, all fixed fills, raw weights, and both window protocols.

| Missing fraction | Rows | Original pair | New pair 27 | New pair 28 |
|---|---:|---:|---:|---:|
| all | 4880 | 1.007827 | 1.013809 | 1.005557 |
| 0–1% | 2618 | 1.020257 | 1.029379 | 1.024698 |
| 1–5% | 1555 | 1.003672 | 0.998016 | 0.993055 |
| 5–15% | 413 | 1.018316 | 1.006828 | 1.008707 |
| 15–30% | 126 | 1.106339 | 1.095685 | 1.118764 |
| 30–100% | 168 | 1.094032 | 1.073127 | 1.093485 |
