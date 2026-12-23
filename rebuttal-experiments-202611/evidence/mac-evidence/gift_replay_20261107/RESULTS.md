# Recovered GIFT paired evaluation

All values below use strict FP32. Positive improvement means lower median MASE; the ratio of medians differs from the median paired relative change.

| Family | Random-pool missingness | Same-linear median-MASE improvement | Series-cluster 95% interval | Retrofit linear vs stock NaN |
|---|---|---:|---|---:|
| bolt | all | -2.4414% | [-3.5105, -1.4255] | -4.2696% |
| bolt | 0.00-0.01 | -5.7084% | [-7.4061, -4.4181] | -5.6755% |
| bolt | 0.01-0.05 | -0.1435% | [-1.2487, 1.4483] | -1.5144% |
| bolt | 0.05-0.15 | 6.7291% | [0.2160, 11.0433] | -11.2797% |
| bolt | 0.15-0.30 | 17.7206% | [11.3063, 23.4517] | -18.4746% |
| bolt | 0.30-1.01 | 16.4594% | [8.9903, 23.9115] | -23.7631% |
| c2 | all | -0.4957% | [-1.3540, 0.3614] | -3.2747% |
| c2 | 0.00-0.01 | 0.3655% | [-1.3878, 1.1132] | 0.2069% |
| c2 | 0.01-0.05 | 0.0165% | [-2.3890, 0.9360] | -4.1204% |
| c2 | 0.05-0.15 | 5.0373% | [-2.0490, 9.6791] | -27.8478% |
| c2 | 0.15-0.30 | 16.1471% | [7.9747, 22.0774] | -44.9075% |
| c2 | 0.30-1.01 | 17.9404% | [8.0501, 27.9268] | -38.4988% |

## Row-disjoint validation choice

| Family | Stock fill | Retrofit fill | Test finite pairs | Median-MASE improvement | Row-cluster 95% interval |
|---|---|---|---:|---:|---|
| bolt | nan | ffill | 4880 | -4.5831% | [-5.8557, -3.1216] |
| c2 | nan | ffill | 4880 | -3.4859% | [-4.9740, -1.7277] |

The complete CSV/JSON outputs retain every fixed fill, both original window protocols, all three supplied retrofit checkpoints, dataset results, leave-one-dataset-out sensitivity, and source-row clustered intervals. The validation/test rows are disjoint, but this retrospective split is not independent of prior method development. Jena has one multivariate source row and is retained in the full pool but excluded from fill selection. Uncertainty is conditional on the saved models and observed dataset pool. Moirai-2 public weights have now been recovered after correcting an incomplete server download; its new paired analysis is reported separately in m2_extension.

Historical numerical anchors are recorded per model; any precision discrepancy is documented separately rather than replacing the original aggregates.
