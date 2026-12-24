"""Report the completed matched pair without selecting a checkpoint or test fill."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
GIFT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent.parent / "s64_bench3" / "recorded_gap"
FILLS = ("zero", "alpha0", "alpha0.5", "alpha1")
METHODS = ["stock", "native_s20260826_mix1", "dual_s20260826_mix1", "native_s20260826_mix0.5", "dual_s20260826_mix0.5"]
results = {}
arrays = {}
for method in METHODS:
    directory = ROOT / "evaluation" / method
    assert (directory / "COMPLETE.json").exists(), method
    results[method] = json.loads((directory / "summary.json").read_text())
    arrays[method] = {ds:np.load(directory / f"synthetic_{ds}.npz") for ds in results[method]["synthetic"]}
datasets = list(results["stock"]["synthetic"])
summary = dict(training_pairs=1, seed=20260826, corpus=json.loads((ROOT/"corpus_summary.json").read_text()),
               estimand="Each synthetic cell uses mean absolute per-window MSE; relative-MSE closure is reported separately.",
               scope="Descriptive results conditional on one trained pair; no training-seed confidence interval.",
               clean={}, comparisons={}, probe={}, quality_response={}, gift={})
rows = []
for method in METHODS:
    clean_ratios = []
    for ds in datasets:
        z, ref = arrays[method][ds], arrays["stock"][ds]
        for identity in ("window_start", "channel_id"):
            assert np.array_equal(z[identity], ref[identity]), (method, ds, identity)
        clean_ratios.append(float(z["clean"].mean()/ref["clean"].mean()))
    summary["clean"][method] = dict(median_dataset_mean_mse_ratio=float(np.median(clean_ratios)),
                                    by_dataset=dict(zip(datasets, clean_ratios)))
    probes = results[method]["probe"]
    rho = [x["rho"] for x in probes.values() if x["rho"] is not None]
    summary["probe"][method] = dict(mean_rho=float(np.mean(rho)), cells=len(rho),
                                     mean_permutation_response=float(np.mean([x["perm"] for x in probes.values()])),
                                     mean_redraw_response=float(np.mean([x["redraw"] for x in probes.values()])))
    quality_ratios = []
    for ds in datasets:
        cells = results[method]["synthetic"][ds]["cells"]
        for key, value in cells.items():
            if key.endswith("|alpha0"):
                oracle = cells[key.rsplit("|", 1)[0] + "|alpha1"]
                quality_ratios.append(oracle["absolute_mean"] / value["absolute_mean"])
    summary["quality_response"][method] = dict(
        median_cell_oracle_over_linear=float(np.median(quality_ratios)),
        oracle_cell_wins=int((np.asarray(quality_ratios) < 1).sum()),
        cells=len(quality_ratios),
        note="Within-model absolute mean-MSE ratio; native fills can still affect normalization. Position-specific response is measured separately by permutation.")
for mix in (1, .5):
    native, dual = f"native_s20260826_mix{mix:g}", f"dual_s20260826_mix{mix:g}"
    block = {}
    for fill in FILLS:
        ratios, native_stock, dual_stock, native_closure, dual_closure = [], [], [], [], []
        paired_wins, paired_total = 0, 0
        per_dataset = {}
        for ds in datasets:
            dsratios = []
            for key, nrow in results[native]["synthetic"][ds]["cells"].items():
                if key.rsplit("|", 1)[1] != fill:
                    continue
                drow = results[dual]["synthetic"][ds]["cells"][key]
                srow = results["stock"]["synthetic"][ds]["cells"][key]
                n, d, s = nrow["absolute_mean"], drow["absolute_mean"], srow["absolute_mean"]
                ratio = d/n
                ratios.append(ratio); dsratios.append(ratio)
                native_stock.append(n/s); dual_stock.append(d/s)
                ne, de = arrays[native][ds][key], arrays[dual][ds][key]
                assert ne.shape == de.shape
                paired_wins += int((de < ne).sum()); paired_total += len(ne)
                mech, rate, _ = key.split("|")
                rows.append(dict(cpt_fraction=mix, dataset=ds, mechanism=mech, rate=float(rate), fill=fill,
                                 stock_mean_mse=s, native_mean_mse=n, dual_mean_mse=d,
                                 dual_over_native=ratio, native_over_stock=n/s, dual_over_stock=d/s,
                                 native_own_clean_relative_median=nrow["relative_median"],
                                 dual_own_clean_relative_median=drow["relative_median"],
                                 stock_own_clean_relative_median=srow["relative_median"],
                                 paired_rows=len(ne), dual_window_wins=int((de < ne).sum())))
                if fill == "alpha1" and srow["relative_median"] - 1 > .02:
                    e = srow["relative_median"]
                    native_closure.append((e-nrow["relative_median"])/(e-1))
                    dual_closure.append((e-drow["relative_median"])/(e-1))
            per_dataset[ds] = dict(median_cell_dual_over_native=float(np.median(dsratios)), dual_cell_wins=int((np.array(dsratios)<1).sum()), cells=len(dsratios))
        entry = dict(cells=len(ratios), median_cell_dual_over_native=float(np.median(ratios)),
                     median_cell_native_over_stock=float(np.median(native_stock)),
                     median_cell_dual_over_stock=float(np.median(dual_stock)),
                     dual_cell_wins=int((np.array(ratios)<1).sum()),
                     dual_window_wins=paired_wins, paired_rows=paired_total,
                     by_dataset=per_dataset)
        if fill == "alpha1":
            entry["relative_closure"] = dict(eligible_cells=len(native_closure), native=float(np.median(native_closure)), dual=float(np.median(dual_closure)), note="Own-clean degradation closure, not absolute-risk reduction")
        block[fill] = entry
    summary["comparisons"][f"mix{mix:g}"] = block
pool = np.load(GIFT / "pool/random_pool.npz")
split = np.load(GIFT / "pool/fill_selection_split.npy")
scores = {method:np.load(ROOT / "evaluation" / method / "gift_random_scores.npz") for method in METHODS}
candidate_fills = ("nan", "linear", "zero", "ffill")
common = np.logical_and.reduce([np.isfinite(scores[m][f]) for m in METHODS for f in candidate_fills])
validation, test = common & (split == "validation"), common & (split == "test")
choices = {m:min(candidate_fills, key=lambda f:np.median(scores[m][f][validation])) for m in METHODS}
summary["gift"]["selection"] = dict(choices=choices, validation_rows=int(validation.sum()), test_rows=int(test.sum()),
                                       convention="Native numerical fills retain flags; native NaN uses observed-only normalization. Dual NaN is its zero-content declaration endpoint.")
for mix in (1, .5):
    native, dual = f"native_s20260826_mix{mix:g}", f"dual_s20260826_mix{mix:g}"
    comparisons = {}
    for label, nf, df in [(f, f, f) for f in candidate_fills] + [("validation_selected", choices[native], choices[dual])]:
        use = test if label == "validation_selected" else common
        n, d = scores[native][nf][use], scores[dual][df][use]
        comparisons[label] = dict(native_fill=nf, dual_fill=df, rows=len(n),
                                 native_median_mase=float(np.median(n)), dual_median_mase=float(np.median(d)),
                                 ratio_of_medians=float(np.median(d)/np.median(n)),
                                 paired_dual_win_fraction=float(np.mean(d<n)))
    summary["gift"][f"mix{mix:g}"] = comparisons
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
with (ROOT / "paired_cells.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
lines = ["# Matched native / restored-interface CPT", "", "One paired training seed (20260826), 5,000 updates per arm, same stock initialization, corpus reconstruction, sampled windows, augmentation, optimizer and actual S53 mode schedule. These are newly trained paired models, not a comparison against historical P8 alone.", "", "Ratios below are dual/native; below 1 favors dual. Synthetic ratios first compare mean absolute MSE within each dataset × mechanism × rate cell, then take the median across 72 cells. Window rows may be dependent; they are not independent training replications.", "", "| CPT weight fraction | Fill | Median cell dual/native | Dual cell wins | Native/stock | Dual/stock |", "|---|---|---:|---:|---:|---:|"]
for mix, block in summary["comparisons"].items():
    for fill, x in block.items():
        lines.append(f"| {mix} | {fill} | {x['median_cell_dual_over_native']:.6f} | {x['dual_cell_wins']}/{x['cells']} | {x['median_cell_native_over_stock']:.6f} | {x['median_cell_dual_over_stock']:.6f} |")
lines += ["", "Clean mean-MSE ratios are computed per dataset relative to stock and then summarized by the median over nine datasets.", "", "| Model | Clean ratio | Mean permutation rho (9 cells) |", "|---|---:|---:|"]
for method in METHODS:
    lines.append(f"| {method} | {summary['clean'][method]['median_dataset_mean_mse_ratio']:.6f} | {summary['probe'][method]['mean_rho']:.6g} |")
lines += ["", "Fill-quality response uses each model's absolute MSE with oracle fills divided by its MSE with linear fills, summarized across the same 72 cells. Native fills still affect full-context normalization, so this ratio alone does not establish position-specific use.", "", "| Model | Oracle/linear MSE | Oracle cell wins |", "|---|---:|---:|"]
for method in METHODS:
    x = summary["quality_response"][method]
    lines.append(f"| {method} | {x['median_cell_oracle_over_linear']:.6f} | {x['oracle_cell_wins']}/{x['cells']} |")
lines += ["", "The GIFT results use the previously fixed source-row split and preserve all four fills in the machine-readable report. Fill choice uses validation rows only. The native numeric-fill comparison here retains observation flags to isolate the interface intervention; it differs from the earlier released-stock values-only deployment replay.", "", "| CPT weight fraction | Validation-selected native fill | Dual fill | Native test median MASE | Dual test median MASE | Dual/native |", "|---|---|---|---:|---:|---:|"]
for mix in (1, .5):
    x=summary["gift"][f"mix{mix:g}"]["validation_selected"]
    lines.append(f"| {mix} | {x['native_fill']} | {x['dual_fill']} | {x['native_median_mase']:.6f} | {x['dual_median_mase']:.6f} | {x['ratio_of_medians']:.6f} |")
lines += ["", "Full per-cell errors, clean costs, recorded-gap fixed fills, permutation responses and reconstructed corpus counts are in [summary.json](summary.json) and [paired_cells.csv](paired_cells.csv). Negative cases remain included. This single training pair does not estimate variation across training seeds."]
(ROOT / "RESULTS.md").write_text("\n".join(lines)+"\n")
print(json.dumps(summary["comparisons"], indent=2))
