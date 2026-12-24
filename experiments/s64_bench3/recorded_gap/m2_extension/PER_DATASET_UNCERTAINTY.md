# Per-dataset paired uncertainty

Positive values are reductions in median MASE. Intervals resample whole source rows (all variates and windows together), 2,000 replicates. Series-level sensitivity and both original window protocols are retained in the CSV/JSON. A single source row cannot supply a row-cluster interval.

| Dataset | Moirai-2 same-linear change (95% interval) |
|---|---|
| bitbrains_fast_storage/5T | -3.509% [-5.260, -1.293] |
| bitbrains_rnd/5T | -4.753% [-8.416, -0.656] |
| electricity/H | -0.383% [-1.869, +0.519] |
| hierarchical_sales/D | +0.065% [-0.684, +0.861] |
| jena_weather/H | -0.526% [not estimable: one source row] |
| kdd_cup_2018_with_missing/H | +4.882% [+1.210, +6.975] |
| temperature_rain_with_missing | +4.926% [+1.771, +6.931] |
