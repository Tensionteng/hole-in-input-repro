# Recovered GIFT pool: paired uncertainty and independent fill choice

Declared before new model inference on 2026-11-07. This restores evidence missing from the saved aggregates; it does not replace the final-CPT native-interface/same-augmentation training control or the learned-imputer experiment.

## Data and identity recovery

Use the nine subsets used by the original S32/S64 code, from official Salesforce/GiftEval revision 30841734ac5cfddbd0c3bad6d09d2b6b32becbb0. Keep the exact file ordering, per-variate interpretation, max250-series selection with RNG0, per-dataset random-window sampling with RNG1, six windows per series, L512/H64, and finite-point filters. Retain file/row/variate/start identities. The original functions are executed unchanged by extracting their definitions; the identity-aware collector must yield identical ctx/tgt/ok/src arrays and reproduce reported pool size/missingness and all five bin counts. Random and last-window pools remain separate.

## Model scope and original numerical anchors

Primary replay: stock Chronos-Bolt and provided Q50-base; stock Chronos-2 and provided W50. Additionally report the other two provided training-seed weights for each retrofit separately, without selecting the best seed. Moirai-2 is added with its stock model and all three released W50 seeds under the same fixed-fill and row-disjoint protocol (see the correction below). An available seed is not substituted for the reported primary checkpoint.

Use the released native stock semantics and original dual interfaces, FP32 with TF32 disabled. Original fixed fills are NaN, linear, zero and forward-fill, and model-specific routing is unchanged. Original batch256 for native Bolt/C2 and the released Q50 median wrapper's own batch setting. Save every forecast and per-window MASE, and compare the reported primary stock and retrofit bin medians before calling this a numerical replay. Compare the provided half-stock/half-CPT weight mixture against the stock checkpoint where CPT is available. If a numerical anchor disagrees, report the discrepancy and investigate rather than replace the original result silently.

MASE follows the original definition: observed-target absolute error divided by the naive-1 absolute differences across observed context values. Undefined scale remains undefined; do not impute an arbitrary epsilon. Same-finite-pair counts and exclusions accompany every pair. The formal full-pool ratio of median MASE values is retained. Median paired relative change, paired wins, and per-dataset results are additional estimands and explicitly separate.

## Uncertainty

Within each dataset, resample whole univariate source-series clusters, carrying all sampled overlapping windows and both methods together; 2,000 resamples, seed20261107. Report percentile95% intervals for the ratio of medians and median paired relative change. Dataset-level summaries and leave-one-dataset-out sensitivity accompany pooled estimates. Source-row dependence (multiple variates belonging to one row) is recorded, and a row-cluster sensitivity is also reported. These intervals describe the observed evaluation pool conditional on fitted checkpoints. Three retrofit seeds describe training variation separately; individual windows are not independent training replications. Few dataset/row clusters limit population interpretation.

## Independent fill-choice analysis

For each dataset, split source rows deterministically into validation/test with RNG20261107 and an approximate one-third validation share (at least one row on each side if at least two exist); never split variates or overlapping windows from the same row. A single-source-row dataset cannot support this split and is excluded from this analysis, while retained in the full-pool replay. Record all exclusions and counts. Only random-window pool supplies this extra analysis.

For each model checkpoint, choose one global fixed fill from the four original fills by validation median MASE on the common finite set; ties use declared order NaN/linear/zero/ffill. Apply that choice unchanged to test rows. Also report NaN and linear separately on exactly the same test pool, and each missingness bin without reselecting fills by test/bin. No mixture coefficient, checkpoint or model is selected on these test rows. This is a new retrospective, row-disjoint comparison using fixed released models, not a prospective holdout for the original method development and not a claim that pretraining excluded all GIFT entities.

## Resource boundary

Reuse existing stock Bolt and supplied weights; new inference may use only verified-idle A100-80GB GPU3/5/7. The separate all-channel adapter evaluation retains old-A100 GPU2–7. No original results or training weights are overwritten.

## Numerical follow-up after the first primary replay

All eight prespecified model conditions completed in strict FP32. The supplied primary Q50 and W50 tensors exactly equal 0.5*CPT+0.5*the available official stock weights (271/271 and170/170 state tensors). Stock Bolt/C2 and primary C2-W50 reproduce saved bin medians with maximum relative differences 2.1e-7, 6.7e-7, and1.93e-7 respectively. Primary Bolt-Q50 differs by at most1.36e-4 relative in the random pool and4.62e-5 in the last-window pool. This is a bounded numerical reproduction, not byte-identical restoration of the original predictions.

The original Q50 wrapper imports train_s45, whose module-level settings enable TF32. A separate TF32-enabled primary-Q50 diagnostic was therefore run after the main panel; it leaves the strict-FP32 panel untouched. Its maximum relative deviations are9.21e-5/4.49e-5 (random/last), so TF32 alone does not explain away all historical differences. The new paired comparison uses the same strict precision for all models, while historical aggregates and both numerical modes remain retained. No model, fill or test sample was selected based on this discrepancy.

## Moirai-2 recovery correction and extension (7 November, before M2 inference)

The initial statement that Moirai-2 weights were absent from the supplied inventory was incorrect. The unchanged public revision 5e77c91b0d8510bec8ce8274752e0cff7708371a and the originally saved file tree both contain m2/arm_CPT.pt, m2/arm_W50.pt and the two additional seed pairs. The server snapshot download had stopped on a mirror HTTP503 after 69 of123 files, leaving54 files (1,798,332,493 bytes) incomplete. All missing files are being recovered from the official source, retaining the original completed files. No scientific exclusion of this family is made.

M2 uses the original S61 m2_iface and S64 routing verbatim: stock fixed fills use all-observed flags; stock NaN and every retrofit fill use the original observed flags, with content zeroed only for the NaN endpoint. The native median forecast uses batch512, L512/H64 and strictFP32/TF32off. Stock model revision is30f43ff08c8494f4943ae1521e9d4e94a0fbb389 (Salesforce/moirai-2.0-R-small); official uni2ts code commitcfd46d4510ed8896f263116f32928eede05b0a75 is saved locally. Primary W50 will be checked against0.5*CPT+0.5*stock, and all available historical stock/primary bins will be compared before interpreting new results.

The existing pools, source-row split, fill order, seed handling and statistical definitions are unchanged. M2 bootstrap results are written into m2_extension to preserve the already-reported Bolt/Chronos-2 random resamples. M2 validation fill selection is performed only on the same predeclared validation rows; no model or seed is selected by its test results. The GPU7 lane is used only after the running1615 candidate has finished and the training owner confirms release.
