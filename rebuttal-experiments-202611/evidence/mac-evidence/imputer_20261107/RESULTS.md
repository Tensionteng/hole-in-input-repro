# Actual imputers with final CPT: complete fixed-panel results

All 18 imputer fits and nine five-forecaster evaluations are complete. This is a new training protocol, rather than a reconstruction of the unavailable historical imputer weights. See [protocol](PROTOCOL.md).

Each table first averages forecast risk over the three imputer seeds within a dataset × mechanism × nominal-rate cell, then reports the median relative MSE reduction over all 24 cells. Positive means lower MSE for the named model. The imputer-seed variation is not independent CPT-training replication.

## Same-fill forecaster comparisons

| Comparison | Fill | Median MSE reduction | Wins / 24 | Conditional block interval |
|---|---|---:|---:|---|
| matched dual vs matched native | linear | +0.370% | 12 | [-2.235, +2.411]% |
| published Q50 vs stock_native | linear | -3.094% | 11 | [-5.688, +0.775]% |
| published Q50 vs stock_plain | linear | -2.170% | 11 | [-5.552, +0.897]% |
| matched dual vs matched native | saits | -5.154% | 3 | [-7.199, -2.670]% |
| published Q50 vs stock_native | saits | -7.475% | 6 | [-10.207, -4.113]% |
| published Q50 vs stock_plain | saits | -7.843% | 8 | [-12.355, -1.778]% |
| matched dual vs matched native | brits | -2.451% | 9 | [-5.152, -0.104]% |
| published Q50 vs stock_native | brits | -9.724% | 8 | [-10.719, -3.011]% |
| published Q50 vs stock_plain | brits | -4.645% | 7 | [-8.840, -0.925]% |
| matched dual vs matched native | oracle | -4.216% | 8 | [-6.477, -1.318]% |
| published Q50 vs stock_native | oracle | -9.159% | 6 | [-11.924, -4.149]% |
| published Q50 vs stock_plain | oracle | -34.589% | 0 | [-43.324, -18.993]% |

Stock native declares the original observation mask; stock plain presents a numeric filled series without flags. Native NaN and dual zero-content references are retained in the full table. The published Q50 model and the newly matched CPT pair belong to different training lineages.

## Learned fill versus linear in the same fixed forecaster

| Forecaster | Fill | Median MSE reduction | Wins / 24 | Imputer-seed SD, points |
|---|---|---:|---:|---:|
| stock_native | saits | +0.381% | 14 | 0.098 |
| stock_native | brits | +1.226% | 20 | 0.221 |
| stock_native | oracle | +1.079% | 16 | 0.000 |
| stock_plain | saits | +3.575% | 13 | 1.358 |
| stock_plain | brits | +4.464% | 14 | 0.878 |
| stock_plain | oracle | +15.903% | 22 | 0.000 |
| published_Q50 | saits | -1.507% | 8 | 1.792 |
| published_Q50 | brits | +0.560% | 14 | 0.782 |
| published_Q50 | oracle | +1.506% | 15 | 0.000 |
| matched_native | saits | +0.085% | 12 | 0.073 |
| matched_native | brits | +0.291% | 16 | 0.183 |
| matched_native | oracle | +0.644% | 15 | 0.000 |
| matched_dual | saits | -0.469% | 11 | 0.897 |
| matched_dual | brits | +2.023% | 16 | 0.442 |
| matched_dual | oracle | +1.999% | 15 | 0.000 |

Oracle restores true historical values as a diagnostic and is never selected as a practical imputer. Under stock plain, oracle forecasts reproduce clean-input forecasts, which was checked from saved per-window losses.

## Reconstruction and forecasting

| Imputer | Median standardized reconstruction-MSE reduction vs linear | Cells improved / 24 |
|---|---:|---:|
| saits | -11.051% | 11 |
| brits | +13.453% | 14 |

The following descriptive relationship retains both learned imputers, giving 48 paired cells. The subset with better reconstruction is identified retrospectively for diagnosis, not for model selection.

| Forecaster | Pearson correlation of reconstruction/forecast gains | Better reconstruction and better forecast | Better reconstruction but worse forecast |
|---|---:|---:|---:|
| stock_native | 0.3599 | 20 / 25 | 5 / 25 |
| stock_plain | 0.7506 | 24 / 25 | 1 / 25 |
| published_Q50 | 0.6235 | 21 / 25 | 4 / 25 |
| matched_native | 0.3935 | 18 / 25 | 7 / 25 |
| matched_dual | 0.6311 | 23 / 25 | 2 / 25 |

All channels stay together within each forecast window. Paired intervals use 2,000 shared-calendar block resamples with width 576 (context plus horizon); widths 288 and 1152 are retained in the interval table. Each draw is shared across every mechanism, imputer and model. The intervals condition on these three datasets and all fitted models, and do not estimate CPT-training or cross-dataset uncertainty. Actual block-mask rates are retained in the cell table.

Recorded natural missingness and the original published-model improvements are a separate panel. The [matched-CPT GIFT strata](GIFT_MATCHED_STRATA.md) keep every rate stratum, including the adverse dual/native contrasts. These three dataset-specific imputers have not been evaluated as universal GIFT imputers.

[Forecast cells](forecast_cells.csv) · [Reconstruction/forecast pairs](quality_forecast_cells.csv) · [Paired intervals](paired_intervals.csv) · [Training records](training.csv) · [Summary](summary.json)
