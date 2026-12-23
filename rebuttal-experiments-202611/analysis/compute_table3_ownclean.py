"""Recompute matched-CPT own-clean summaries used by the manuscript Table 3."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

SEEDS = (20260826, 20260827, 20260828)
DATASETS = ("ETTh1", "ETTm1", "weather", "ETTh2", "ETTm2", "electricity", "traffic", "exchange", "illness")
MECHANISMS = ("mcar", "block", "mnar_high", "mnar_extreme")
FILLS = {"zero": "zero", "alpha0": "linear", "alpha1": "oracle"}
ARMS = ("native", "dual", "stock")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    archive = Path(__file__).resolve().parents[1]
    evidence = archive / "evidence" / "mac-evidence" / "followup_20261108"
    with (evidence / "cells.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((evidence / "summary.json").read_text())
    clean_rows = summary["clean_by_seed"]

    values = defaultdict(dict)
    clean_changes = defaultdict(dict)
    for seed in SEEDS:
        for arm in ARMS:
            for fill, label in FILLS.items():
                per_dataset = []
                for dataset in DATASETS:
                    selected = [
                        float(row[f"{arm}_own_clean_median"])
                        for row in rows
                        if int(row["seed"]) == seed
                        and float(row["mix"]) == 0.5
                        and row["dataset"] == dataset
                        and row["mechanism"] in MECHANISMS
                        and float(row["rate"]) == 0.7
                        and row["fill"] == fill
                    ]
                    assert len(selected) == len(MECHANISMS), (seed, arm, dataset, fill)
                    per_dataset.append(statistics.median(selected))
                values[(seed, arm)][label] = statistics.median(per_dataset)
            ratios = [
                row["ratio_over_stock"]
                for row in clean_rows
                if row["seed"] == seed and row["mix"] == 0.5 and row["arm"] == arm
            ]
            if arm != "stock":
                assert len(ratios) == len(DATASETS)
                clean_changes[(seed, arm)]["clean_change_pct"] = 100 * (statistics.median(ratios) - 1)

    for fill in FILLS.values():
        anchor = {values[(seed, "stock")][fill] for seed in SEEDS}
        assert len(anchor) == 1, (fill, anchor)

    models = {}
    for arm in ("native", "dual"):
        per_seed = {
            str(seed): {
                "clean_change_pct": clean_changes[(seed, arm)]["clean_change_pct"],
                **{label: values[(seed, arm)][label] for label in FILLS.values()},
            }
            for seed in SEEDS
        }
        metrics = ("clean_change_pct", *FILLS.values())
        models[arm] = {
            "per_seed": per_seed,
            "mean": {
                metric: statistics.mean(per_seed[str(seed)][metric] for seed in SEEDS)
                for metric in metrics
            },
            "sample_sd": {
                metric: statistics.stdev(per_seed[str(seed)][metric] for seed in SEEDS)
                for metric in metrics
            },
        }

    result = {
        "protocol": {
            "mix": 0.5,
            "nominal_rate": 0.7,
            "datasets": list(DATASETS),
            "mechanisms": list(MECHANISMS),
            "own_clean_aggregation": "Per dataset: median of four mechanism-specific per-window median own-clean relMSE values; overall: median of nine dataset values.",
            "clean_change_aggregation": "Median of nine per-dataset mean clean-MSE ratios against stock, reported as percentage change.",
            "seed_summary": "Mean and sample standard deviation across three paired training seeds.",
        },
        "stock_anchor": {label: values[(SEEDS[0], "stock")][label] for label in FILLS.values()},
        "models": models,
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
