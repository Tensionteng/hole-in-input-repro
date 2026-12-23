# Figure 3 left panel: a separate exact-count sensitivity analysis

Completed 2026-11-08. This is **new frozen-checkpoint forecasting inference**, not
the earlier 13-layer linear representation probe. It reproduces the submitted
Figure 3 left-panel model, windows, fills and scoring, while using a different
mask-generation protocol: exactly `K=ceil(r*512)` missing positions per
channel. Three datasets (ETTh1, ETTm1,
Weather) each retain their original 300 window starts, channel order, linear
fill, `L=512/H=96`, Chronos-Bolt-base median forecasts, S5 clean denominator,
and 2 random-mask seeds / 1 deterministic censor mask. As in the submitted
plot, each dataset's MSE is divided by its own clean MSE and the three relMSEs
are averaged equally. The 48 dataset × mechanism × rate cells and all
per-window outputs are in the three JSON files here.

Before changing masks, all five original-mask anchors were replayed per
dataset. The largest relative MSE discrepancy from the saved submitted S5
results was `2.06e-8`; original achieved rates also matched. Every new cell
has 300 per-window scores and every scored window has exactly the requested
rate (averaged over channels; the fixed-count helper also asserts K for each
channel). The local JSON SHA-256 values match the completed remote outputs.

| requested setting | mechanism | original-protocol realized rate | exact-count realized rate | original-protocol relMSE | exact-count relMSE |
|---:|---|---:|---:|---:|---:|
| .1 | scattered | .100119 | .101562 | 1.0008 | 1.0001 |
| .1 | block | .091419 | .101562 | .9943 | .9833 |
| .1 | high-value censor | .101562 | .101562 | .9972 | .9972 |
| .1 | extreme-value censor | .101562 | .101562 | 1.0098 | 1.0098 |
| .3 | scattered | .300341 | .300781 | .9928 | .9936 |
| .3 | block | .249869 | .300781 | 1.0476 | 1.0530 |
| .3 | high-value censor | .300781 | .300781 | 1.1187 | 1.1187 |
| .3 | extreme-value censor | .300781 | .300781 | 1.1930 | 1.1930 |
| .5 | scattered | .499898 | .500000 | .9972 | .9950 |
| .5 | block | .406777 | .500000 | 1.1796 | 1.3132 |
| .5 | high-value censor | .500000 | .500000 | 1.3639 | 1.3639 |
| .5 | extreme-value censor | .500000 | .500000 | 1.3131 | 1.3131 |
| .7 | scattered | .699612 | .701172 | 1.0723 | 1.0738 |
| .7 | block | .509154 | .701172 | 1.3601 | 2.0712 |
| .7 | high-value censor | .701172 | .701172 | 2.1738 | 2.1738 |
| .7 | extreme-value censor | .701172 | .701172 | 1.5804 | 1.5804 |

Under the exact-count protocol at `359/512` missing positions, the three-domain average is high-value
censor `2.1738`, block `2.0712`, extreme-value censor `1.5804`, and scattered
`1.0738`. The original protocol compares mechanisms at a common requested
setting; the exact-count protocol independently shows that **even the same
realized missing fraction does not determine forecast damage**. They answer
different comparisons: the high-value-censor minus block average gap is
`0.8137` under the original nominal-mask protocol and `0.1026` under this
exact-count protocol. At the requested `.7` setting, the original block
generator produces `0.5092` realized missingness, while the new construction
produces `0.7012`; the block layouts can differ as well. The
extreme-value-censor curve does not share the same
ordering: at `.7` it is below equal-rate block, and at `.5` it is approximately
tied with equal-rate block.

| dataset at actual 359/512 | scattered | block | high-value censor | extreme-value censor |
|---|---:|---:|---:|---:|
| ETTh1 | 1.2606 | 2.0964 | 2.5185 | 1.9291 |
| ETTm1 | 1.0734 | 2.0857 | 2.6741 | 1.7968 |
| Weather | .8874 | 2.0314 | 1.3289 | 1.0153 |

Weather reverses the high-value-censor/block ordering. The result supports a
comparison among the **displayed three-domain means at this rate**, not one
mechanism ranking for every dataset or all rates. Censor masks were already
exact-count and therefore are unchanged; the MCAR mask is now fixed-size.
The block process preserves 24-step placements but adds only previously
unmasked positions until K is reached, truncating the last addition. That is
a specified equal-count block geometry, not a pure numerical correction to
the original masks: the layout of missing positions can also change. Results
are descriptive for these fixed datasets/windows; no cross-dataset confidence
claim or information-theoretic ordering is inferred.

**Paper implication:** Retain Figure 3 as the result under its original
nominal-mask protocol; this experiment is a separate sensitivity analysis,
not a correction or replacement of that figure. Clarify that the original
horizontal setting is nominal/requested and state the block generator's
realized rates when comparing mechanisms. The original `2.17×` versus `1.07×`
high-value-censor/scattered contrast is nearly rate-matched already. Under
the new exact-count protocol, report the smaller high-value-censor/block
average gap and the Weather reversal rather than claiming one universal
mechanism ranking.

Artifacts: [protocol](PROTOCOL.md), [runner](run_equal_rate.py),
[summary check](summarize.py), per-dataset [ETTh1](ETTh1.json),
[ETTm1](ETTm1.json), [Weather](weather.json), and the corresponding logs.
The submitted manuscript, GitHub repository, Overleaf project, and OpenReview
were not changed by this experiment.
