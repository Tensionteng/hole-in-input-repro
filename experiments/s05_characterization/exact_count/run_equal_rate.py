#!/usr/bin/env python3
"""Re-evaluate the submitted Figure 3 left panel at matched realized rates.

Run beside the saved S5 and S8 helpers; the original S5 scoring code supplies
the windows, fills, model, forecasts, and per-window outputs. Only masks change.
"""

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import torch


DATASETS = {
    "ETTh1": "ETT-small/ETTh1.csv",
    "ETTm1": "ETT-small/ETTm1.csv",
    "weather": "weather/weather.csv",
}
MECHANISMS = ("mcar", "block", "mnar_high", "mnar_extreme")
RATES = (0.1, 0.3, 0.5, 0.7)
ANCHORS = ("clean:none:0.0", "mcar:linear:0.3", "block:linear:0.7",
           "mnar_high:linear:0.7", "mnar_extreme:linear:0.7")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source-dir", type=pathlib.Path, required=True,
                        help="Directory containing saved run_s5_missing.py and run_s8_masktoken.py")
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--original", type=pathlib.Path, required=True,
                        help="Submitted s5_missing_results.json, used only for anchors")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.source_dir.resolve()))
    import run_s5_missing as s5
    import run_s8_masktoken as s8

    data_path = args.data_root / DATASETS[args.dataset]
    source_path = args.source_dir / "run_s5_missing.py"
    mask_path = args.source_dir / "run_s8_masktoken.py"
    original = json.loads(args.original.read_text())["bolt"][args.dataset]
    torch.manual_seed(s5.SEED)
    np.random.seed(s5.SEED)
    torch.set_num_threads(8)
    model = s5.BoltModel("cuda")
    model.pipe.model.eval()
    X, starts = s5.load_windows(str(data_path), 300, s5.SEED)
    if len(starts) != 300:
        raise RuntimeError(f"Expected the original 300 windows, found {len(starts)}")

    result = {
        "meta": {
            "dataset": args.dataset, "channels": int(X.shape[1]), "windows": 300,
            "context": s5.L, "horizon": s5.H, "mask_seeds": 2,
            "rates": list(RATES), "mechanisms": list(MECHANISMS), "fill": "linear",
            "checkpoint": "amazon/chronos-bolt-base", "point_forecast": "q0.5",
            "mask_rule": "Exactly ceil(rate*512) missing positions per channel. "
                         "MCAR uses uniform fixed-size sampling; block places random "
                         "24-point blocks and adds only uncovered positions until K is "
                         "reached (last addition truncated); censor masks retain S5 top-K rules.",
            "source_sha256": digest(source_path), "mask_helper_sha256": digest(mask_path),
            "data_sha256": digest(data_path), "original_sha256": digest(args.original),
            "torch": torch.__version__,
        },
        "anchors": {}, "clean": None, "cells": {},
    }
    if args.out.exists():
        previous = json.loads(args.out.read_text())
        if previous["meta"] != result["meta"]:
            raise RuntimeError("Existing output has a different protocol; refusing to mix runs")
        result = previous

    # These checks use the original S5 masks, before installing the fixed-K rule.
    for key in ANCHORS:
        if key in result["anchors"]:
            continue
        mech, fill, rate = key.split(":")
        measured = s5.run_config(model, X, starts,
                                 {"mech": mech, "fill": fill, "rate": float(rate)}, 2)
        expected = original[key]
        rel = abs(measured["mse"] / expected["mse"] - 1)
        result["anchors"][key] = {
            "original_mse": expected["mse"], "replayed_mse": measured["mse"],
            "relative_difference": rel,
            "original_achieved_rate": expected["achieved_rate"],
            "replayed_achieved_rate": measured["achieved_rate"],
        }
        s5.save_results(result, str(args.out))
        print("ANCHOR", args.dataset, key, rel, flush=True)
        if rel > 5e-4 or abs(measured["achieved_rate"] - expected["achieved_rate"]) > 1e-10:
            raise RuntimeError(f"Original S5 anchor failed: {args.dataset} {key}")

    if result["clean"] is None:
        result["clean"] = result["anchors"]["clean:none:0.0"]["replayed_mse"]
        s5.save_results(result, str(args.out))

    original_mask = s5.make_mask

    def equal_count_mask(mech, rate, window_idx, mask_seed, channels, x=None):
        if mech in ("mnar_high", "mnar_extreme"):
            return original_mask(mech, rate, window_idx, mask_seed, channels, x=x)
        return s8.fixed_mask(mech, rate, window_idx, mask_seed, channels, x)

    s5.make_mask = equal_count_mask
    for rate in RATES:
        for mech in MECHANISMS:
            key = f"{mech}:linear:{rate}"
            if key in result["cells"]:
                continue
            cell = s5.run_config(model, X, starts,
                                 {"mech": mech, "fill": "linear", "rate": rate}, 2)
            realized = math.ceil(rate * s5.L) / s5.L
            if abs(cell["achieved_rate"] - realized) > 1e-10 or any(
                abs(value - realized) > 1e-10 for value in cell["achieved_rate_per_window"]
            ):
                raise RuntimeError(f"Count mismatch: {args.dataset} {key}")
            cell["relmse_vs_clean"] = cell["mse"] / result["clean"]
            result["cells"][key] = cell
            s5.save_results(result, str(args.out))
            print("CELL", args.dataset, key, "rate", realized,
                  "relMSE", cell["relmse_vs_clean"], flush=True)
    print("COMPLETE", args.dataset, len(result["cells"]), flush=True)


if __name__ == "__main__":
    main()
