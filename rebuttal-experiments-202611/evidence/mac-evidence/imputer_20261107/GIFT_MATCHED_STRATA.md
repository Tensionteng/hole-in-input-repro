# Matched-CPT GIFT missing-rate strata

Positive values mean a lower median MASE for dual relative to the same-augmentation native arm. Fixed 50% interpolation, linear fill. All original strata are retained.

| Population | Missing fraction | Finite pairs | Native median MASE | Dual median MASE | Reduction | Source-row 95% interval |
|---|---|---:|---:|---:|---:|---|
| full | all | 7437 | 0.789122 | 0.796927 | -0.989% | [-1.883, -0.499] |
| full | 0.00-0.01 | 4041 | 0.686961 | 0.700304 | -1.942% | [-2.976, -1.034] |
| full | 0.01-0.05 | 2316 | 0.852133 | 0.855853 | -0.437% | [-1.620, +0.407] |
| full | 0.05-0.15 | 625 | 1.224758 | 1.270448 | -3.731% | [-9.712, -0.089] |
| full | 0.15-0.30 | 207 | 1.339723 | 1.459674 | -8.953% | [-14.177, -2.374] |
| full | 0.30-1.01 | 248 | 1.324736 | 1.411648 | -6.561% | [-12.001, -0.048] |
| row_disjoint_test | all | 4880 | 0.793618 | 0.799830 | -0.783% | [-1.951, -0.117] |
| row_disjoint_test | 0.00-0.01 | 2618 | 0.676560 | 0.690265 | -2.026% | [-3.336, -0.935] |
| row_disjoint_test | 0.01-0.05 | 1555 | 0.899656 | 0.902959 | -0.367% | [-1.653, +0.829] |
| row_disjoint_test | 0.05-0.15 | 413 | 1.226525 | 1.248990 | -1.832% | [-8.565, +1.229] |
| row_disjoint_test | 0.15-0.30 | 126 | 1.342632 | 1.485405 | -10.634% | [-17.422, -3.368] |
| row_disjoint_test | 0.30-1.01 | 168 | 1.279020 | 1.399289 | -9.403% | [-14.901, +0.367] |

This is an incremental training-attribution comparison, separate from the published retrofit-versus-stock real-gap gains. The complete CSV also retains raw checkpoints, every fixed fill and last-window sensitivity. The intervals condition on the fitted models and source-row resampling within the observed datasets.
