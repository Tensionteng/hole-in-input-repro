# Actual imputers with final CPT: a new fixed training protocol

Declared 2026-11-07 before imputer training and forecast evaluation.

Question: do the final forecast models turn actual imputation quality into forecast improvements, and does restored content access change this relationship? This complements the existing real-gap GIFT gains and the matched-augmentation native/dual CPT experiment. It does not reconstruct unavailable S23 imputer weights.

## Imputer training

Use the PyPOTS 1.3 public SAITS and BRITS implementations. SAITS has two layers, d_model=256, four heads, d_k=d_v=64, d_ffn=256 and dropout=.1, matching the architecture recorded by the original S42 loader. BRITS uses rnn_hidden_size=256. Standard implementation losses are retained. Both use Adam lr=.001, batch64, maximum30 epochs, patience5, no model-specific search. Fit three seeds20261107/20261108/20261109 for each of ETTh1, ETTm1 and Weather:18 fits.

Context length512, forecast horizon64. The first70% of each raw dataset supplies imputer training contexts and channel normalization statistics. Validation contexts lie between the70% boundary and512 steps before the80% boundary; this purge keeps even the earliest test history disjoint from imputer validation. Draw2048 distinct training starts and512 validation starts (or all available when fewer), fixed independently of the imputer seed. Cycle equally through the original four S25 mechanisms and nominal rates.3/.7, using the same original mask function for both methods. Original block masks can overlap, so their actual missing rate is measured and is not relabeled as exactly.7. Imputer training inputs contain NaNs; held-out original values are given only to the standard validation interface. The models see no forecasting target and no test context during fitting. SAITS retains its implementation's additional masked-imputation training.

Use public API semantics and inspect the installed version rather than assuming current docs exactly match: https://pypi.org/project/pypots/1.3/ and https://docs.pypots.com/en/latest/pypots.imputation.html . Record actual versions and selected validation reconstruction loss. Early stopping can produce different realized epoch counts; the common cap does not mean equal realized time.

## Fixed downstream evaluation

Use the same150 test windows, channel order, four mechanisms and two rates as the completed matched-CPT panel, using its unchanged loader and mask functions. Forecast futures begin in the final20%; test history can precede that boundary as in the original forecast evaluation. The imputer validation contexts end before this forecast test boundary. Save window starts, channel IDs and actual masks. For each imputer, preserve all observed entries exactly and replace only missing values.

Fills: linear, trained SAITS, trained BRITS and oracle true-context values as a diagnostic. Include a native NaN reference without assigning it an imputation MSE. Oracle fills are never available to a learned decision or deployment recommendation. Report masked reconstruction MSE standardized by training-only channel scales; use raw forecast MSE/MAE and per-model own-clean ratios as distinct metrics.

Frozen forecasters:

* stock native with the original observation mask;
* stock plain numeric input without a missingness flag (the practical filled-input convention, separate from the declared-mask diagnostic);
* published Q50 dual checkpoint;
* new matched-augmentation native CPT, fixed50% stock interpolation;
* new matched-augmentation dual CPT, fixed50% stock interpolation.

All numeric comparisons explicitly record whether the original mask is declared. For a native NaN input, missingness is conveyed by NaNs. All models use strict FP32, TF32 off, and the same supplied fills. Each imputer seed is evaluated under every forecaster and every cell. The two new CPT arms have one common training seed; variation over imputer seeds is not called independent CPT-training replication. Original published Q50 and new matched CPT are separate model lineages.

The primary comparisons are (a) matched dual versus matched native at the same learned fill, (b) learned fill versus linear within each fixed model, and (c) published Q50 versus each explicitly specified stock convention. Keep all24 dataset/mechanism/rate cells, all seeds, and both accuracy and reconstruction metrics. Relate reconstruction changes to forecast changes descriptively, with context-window aggregation preserving all channels in a window. Do not choose the best imputer on test. Any reliability-based routing is a separate validation-only selection experiment and is not inferred from these tables.

This panel uses artificial missingness on real series with known missing-value truth. Naturally recorded missingness is analyzed separately using the existing GIFT score arrays and original missing-rate strata; the multivariate dataset-specific imputers are not silently treated as cross-dataset GIFT imputers.

## Execution and uncertainty

File locks prevent duplicate fitting across workers. Every fit retains the original architecture, data, seed, 30-epoch cap and patience of five. Observed training durations are execution records, not a controlled imputer-speed comparison.

Forecast uncertainty is summarized using 2,000 shared-calendar block resamples within each of the three datasets. The main block width is 576 raw time steps (context plus forecast horizon), with widths 288 and 1152 retained. All channels, mechanisms, fills and forecasters share each resampled set of windows. Risks first average over the three fitted imputer seeds within a cell; cell ratios are then summarized by their median. These intervals condition on the available datasets, fixed missingness realizations and fitted forecasters/imputers. They do not estimate new-CPT-training or cross-dataset uncertainty. This uncertainty analysis was specified during the execution of the panel; the training and primary comparisons were fixed before fitting.

## Runtime inputs

Pass the repository's `experiments/` directory as `--base`. Set `TSLIB` to the forecasting dataset root, `BOLT_STOCK` to the stock Bolt-base checkpoint and `BOLT_Q50` to the published Q50 state dict. Matched-CPT weights are expected under `experiments/s45_pretrain/matched_cpt/runs/native_s20260826/cpt.pt` and the corresponding dual directory. Imputer weights are not bundled; `train.py` fits them under the protocol above. Saved fills and forecast-error arrays support the reported analyses without retraining.
