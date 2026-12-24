# Figure 3 left panel: separate exact-count sensitivity analysis

Evaluate the exact-count comparison alongside the submitted nominal-mask
result without changing the frozen
Chronos-Bolt-base checkpoint, S5's 300 starts per dataset, channel order,
`L=512/H=96`, point-forecast median, linear interpolation, two random mask
seeds, one deterministic censor mask, clean denominator, or S5's averaging
within and across datasets. Datasets: ETTh1, ETTm1, Weather.

For each nominal rate `r` in `{.1,.3,.5,.7}`, use exactly `ceil(r*512)` masked
positions per channel for all four mechanisms. MCAR samples a fixed-size
uniform subset. Blocks use random 24-point placements, add uncovered points
until the target count, then truncate the final addition. This fixes cardinality
while retaining block geometry; it is not a claim that placements never overlap.
High-value and extreme-value censoring use the original S5 top-K masks, which
already have exact cardinality. The existing S5 `run_config` calculates
forecasts and MSE; the runner divides by S5 clean MSE for relMSE. Check original clean and four original-mask anchors
against the submitted result before running the new masks.

The comparison is descriptive across three fixed datasets and sampled windows.
Matching missing-point counts does not make mechanism-specific target subsets
identical and does not establish a causal information-theoretic ordering.
