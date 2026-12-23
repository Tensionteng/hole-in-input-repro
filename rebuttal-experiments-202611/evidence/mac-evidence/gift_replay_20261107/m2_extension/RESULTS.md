# Recovered GIFT paired evaluation

All values below use strict FP32. Positive improvement means lower median MASE; the ratio of medians differs from the median paired relative change.

| Family | Random-pool missingness | Same-linear median-MASE improvement | Series-cluster 95% interval | Retrofit linear vs stock NaN |
|---|---|---:|---|---:|
| m2 | all | -0.9237% | [-1.7245, 0.2325] | -2.0782% |
| m2 | 0.00-0.01 | -1.3079% | [-2.7275, -0.4611] | -1.2579% |
| m2 | 0.01-0.05 | 2.0878% | [0.7173, 3.9468] | -0.9265% |
| m2 | 0.05-0.15 | 4.5748% | [-0.5813, 8.8864] | 1.6348% |
| m2 | 0.15-0.30 | 14.0605% | [4.8756, 20.1507] | 13.2103% |
| m2 | 0.30-1.01 | 7.3756% | [0.1814, 16.0901] | 21.0199% |

## Row-disjoint validation choice

| Family | Stock fill | Retrofit fill | Test finite pairs | Median-MASE improvement | Row-cluster 95% interval |
|---|---|---|---:|---:|---|
| m2 | nan | nan | 4880 | -1.9020% | [-2.7889, -0.4906] |

The complete CSV/JSON outputs retain every fixed fill, both original window protocols, all three supplied retrofit checkpoints, dataset results, leave-one-dataset-out sensitivity, and source-row clustered intervals. The validation/test rows are disjoint, but this retrospective split is not independent of prior method development. Jena has one multivariate source row and is retained in the full pool but excluded from fill selection. Uncertainty is conditional on the saved models and observed dataset pool.

Historical numerical anchors are recorded per model; any precision discrepancy is documented separately rather than replacing the original aggregates.
