# Per-dataset paired uncertainty

Positive values are reductions in median MASE. Intervals resample whole source rows (all variates and windows together), 2,000 replicates. Series-level sensitivity and both original window protocols are retained in the CSV/JSON. A single source row cannot supply a row-cluster interval.

| Dataset | Bolt same-linear change (95% interval) | Chronos-2 same-linear change (95% interval) |
|---|---|---|
| bitbrains_fast_storage/5T | -2.627% [-4.996, +0.088] | -0.685% [-2.173, +2.105] |
| bitbrains_rnd/5T | -0.857% [-3.810, +0.216] | -2.185% [-4.737, +1.524] |
| electricity/H | -11.479% [-14.601, -9.346] | +0.043% [-1.992, +0.929] |
| hierarchical_sales/D | -0.146% [-1.117, +0.765] | +0.399% [-0.410, +1.784] |
| jena_weather/H | -3.132% [not estimable: one source row] | +9.341% [not estimable: one source row] |
| kdd_cup_2018_with_missing/H | +4.915% [+2.378, +7.071] | +0.658% [-2.626, +4.604] |
| temperature_rain_with_missing | +1.054% [-1.153, +2.621] | +0.881% [-1.001, +1.883] |
