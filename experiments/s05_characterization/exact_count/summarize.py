#!/usr/bin/env python3
"""Print the original and equal-count Figure 3 left-panel values side by side."""

import json
import math
import pathlib

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parent
ORIGINAL = (ROOT.parent.parent / "time-series-llm-missing-value-solution" /
            "tsfm_missing/experiments/s05_characterization/s5_missing_results.json")
DATASETS = ("ETTh1", "ETTm1", "weather")
MECHANISMS = ("mcar", "block", "mnar_high", "mnar_extreme")
RATES = (0.1, 0.3, 0.5, 0.7)


def main():
    old = json.loads(ORIGINAL.read_text())["bolt"]
    new = {dataset: json.loads((ROOT / f"{dataset}.json").read_text())
           for dataset in DATASETS}
    for dataset, result in new.items():
        assert len(result["anchors"]) == 5, dataset
        assert len(result["cells"]) == 16, dataset
        assert max(anchor["relative_difference"] for anchor in result["anchors"].values()) < 5e-4
        for rate in RATES:
            for mechanism in MECHANISMS:
                cell = result["cells"][f"{mechanism}:linear:{rate}"]
                realized = math.ceil(rate * 512) / 512
                assert cell["n_windows"] == len(cell["mse_per_window"]) == 300
                assert np.isfinite(cell["mse"]) and cell["mse"] > 0
                assert all(abs(value - realized) < 1e-10
                           for value in cell["achieved_rate_per_window"])
                assert abs(cell["relmse_vs_clean"] - cell["mse"] / result["clean"]) < 1e-10
    print("| rate | mechanism | old realized rate | matched rate | old mean relMSE | matched mean relMSE | change |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for rate in RATES:
        for mechanism in MECHANISMS:
            key = f"{mechanism}:linear:{rate}"
            old_rate = np.mean([old[dataset][key]["achieved_rate"] for dataset in DATASETS])
            new_rate = np.mean([new[dataset]["cells"][key]["achieved_rate"] for dataset in DATASETS])
            old_rel = np.mean([old[dataset][key]["mse"] / old[dataset]["clean:none:0.0"]["mse"]
                               for dataset in DATASETS])
            new_rel = np.mean([new[dataset]["cells"][key]["relmse_vs_clean"]
                               for dataset in DATASETS])
            print(f"| {rate:.1f} | {mechanism} | {old_rate:.6f} | {new_rate:.6f} | "
                  f"{old_rel:.4f} | {new_rel:.4f} | {new_rel-old_rel:+.4f} |")
    print("\nPer-dataset r=0.7 matched relMSE:")
    print("| dataset | mcar | block | high censor | extreme censor |")
    print("|---|---:|---:|---:|---:|")
    for dataset in DATASETS:
        vals = [new[dataset]["cells"][f"{m}:linear:0.7"]["relmse_vs_clean"]
                for m in MECHANISMS]
        print(f"| {dataset} | " + " | ".join(f"{value:.4f}" for value in vals) + " |")


if __name__ == "__main__":
    main()
