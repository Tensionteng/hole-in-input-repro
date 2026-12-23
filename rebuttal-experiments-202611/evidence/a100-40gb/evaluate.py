"""Paired synthetic-grid and recorded-gap evaluation of matched CPT arms."""
import argparse
import fcntl
import ast
import json
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source/experiments/s45_pretrain"))
import train_s53 as t53
from chronos.chronos_bolt import ChronosBoltModelForForecasting

DS9 = ("ETTh1", "ETTm1", "weather", "ETTh2", "ETTm2", "electricity", "traffic", "exchange", "illness")


def extract(path, names, env):
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert len(nodes) == len(names), (path, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)


def helpers(data_root):
    env = dict(np=np, pd=pd, os=os, torch=torch, s25=t53.s25, t45=t53.t45,
               L=512, H=64, TSLIB=str(data_root))
    path = ROOT / "source/run_s35_breadth.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "DATASETS" for x in node.targets):
            env["DATASETS"] = ast.literal_eval(node.value)
    extract(path, ["load"], env)
    extract(ROOT / "source/eval_s45.py", ["median_fwd", "conv_ctx", "perm_probe_iface"], env)
    extract(ROOT / "source/run_s32_gifteval.py", ["fill", "mase"], env)
    return env


def describe(errors, clean):
    good = np.isfinite(errors) & np.isfinite(clean) & (clean > 1e-12)
    ratio = errors[good] / clean[good]
    return dict(rows=len(errors), valid_relative_rows=int(good.sum()),
                absolute_mean=float(np.mean(errors)), absolute_median=float(np.median(errors)),
                absolute_q95=float(np.quantile(errors, .95)), absolute_max=float(np.max(errors)),
                relative_mean=float(np.mean(ratio)), relative_median=float(np.median(ratio)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["stock", "native", "dual"], required=True)
    p.add_argument("--mix", type=float, choices=[0., .5, 1.], required=True)
    p.add_argument("--seed", type=int, default=20260826)
    p.add_argument("--stock", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--gift-root", type=Path, required=True)
    a = p.parse_args()
    assert (a.arm == "stock") == (a.mix == 0.)
    torch.set_num_threads(4)
    torch.manual_seed(t53.s25.SEED)
    np.random.seed(t53.s25.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = helpers(a.data_root)
    tag = "stock" if a.arm == "stock" else f"{a.arm}_s{a.seed}_mix{a.mix:g}"
    iface = "native" if a.arm == "stock" else a.arm
    out = ROOT / "evaluation" / tag
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if (out / "COMPLETE.json").exists():
        print("EXISTING_COMPLETE", tag, flush=True)
        return
    m = ChronosBoltModelForForecasting.from_pretrained(a.stock, local_files_only=True, torch_dtype=torch.float32)
    if a.arm != "stock":
        trained = torch.load(ROOT / "runs" / f"{a.arm}_s{a.seed}" / "cpt.pt", map_location="cpu", weights_only=True)
        original = m.state_dict()
        assert set(original) == set(trained)
        state = {k:a.mix*trained[k] + (1-a.mix)*v for k, v in original.items()}
        m.load_state_dict(state, strict=True)
        del trained, original, state
    m = m.to("cuda").eval().requires_grad_(False)
    pred = lambda ctx, obs: env["median_fwd"](m, ctx, obs, iface, batch=256)
    started = time.monotonic()
    result = dict(tag=tag, iface=iface, seed=a.seed, cpt_fraction=a.mix,
                  precision="float32, TF32 disabled", batch=256,
                  convention="numeric fills plus original observation mask; own-clean ratios",
                  synthetic={}, probe={}, gift={})
    for ds in DS9:
        data, starts = env["load"](ds, 150)
        assert data is not None, ds
        _, clean, _, target = t53.s25.build_eval_batch(data, starts, "clean", 0., 64)
        assert np.isfinite(clean).all() and np.isfinite(target).all(), ds
        clean_error = ((pred(clean, np.ones_like(clean)) - target)**2).mean(1)
        raw = {"clean":clean_error, "window_start":np.repeat(starts, data.shape[1])}
        rel, cap = env["DATASETS"][ds]
        columns = [c for c in pd.read_csv(a.data_root/rel, nrows=0).columns if c.lower() not in ("date", "unnamed: 0")]
        channels = np.arange(len(columns))
        if cap is not None and len(columns) > cap:
            channels = np.sort(np.random.default_rng(t53.s25.SEED).choice(len(columns), cap, replace=False))
        assert len(channels) == data.shape[1]
        raw["channel_id"] = np.tile(channels, len(starts))
        summary = dict(clean=describe(clean_error, clean_error), cells={}, n_windows=len(starts), channels=channels.tolist())
        for mech in t53.s25.MECHS:
            for rate in (.3, .7):
                context, linear, mask, target = t53.s25.build_eval_batch(data, starts, mech, rate, 64, fill="linear")
                obs = (~mask).astype(np.float32)
                for fill in ("zero", "alpha0", "alpha0.5", "alpha1"):
                    if fill == "zero":
                        x = t53.s25.fill_context(context, mask, "zero")
                    else:
                        alpha = float(fill[5:])
                        x = linear.copy()
                        x[mask] = (1-alpha)*linear[mask] + alpha*context[mask]
                    errors = ((pred(x, obs) - target)**2).mean(1)
                    assert np.isfinite(errors).all(), (tag, ds, mech, rate, fill)
                    key = f"{mech}|{rate}|{fill}"
                    raw[key] = errors
                    summary["cells"][key] = describe(errors, clean_error)
        np.savez_compressed(out / f"synthetic_{ds}.npz", **raw)
        result["synthetic"][ds] = summary
        (out / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
        print("SYNTHETIC_COMPLETE", tag, ds, len(summary["cells"]), flush=True)
    # Original permutation probe: three datasets, three mechanisms, 60 windows.
    for ds in ("ETTh1", "ETTm1", "weather"):
        data, starts = env["load"](ds, 60)
        for mech in ("mcar", "block", "mnar_high"):
            _, linear, mask, _ = t53.s25.build_eval_batch(data, starts, mech, .3, 64)
            probe = env["perm_probe_iface"](m, linear, mask, "declared", iface, np.random.default_rng(t53.s25.SEED))
            if probe["redraw"] <= 1e-15:
                probe["rho"] = None
            result["probe"][f"{ds}|{mech}"] = probe
    for protocol in ("random", "last"):
        pool = np.load(a.gift_root / f"pool/{protocol}_pool.npz")
        context, target, valid = pool["ctx"], pool["tgt"], pool["ok"]
        scores = {}
        for fill in ("nan", "linear", "zero", "ffill"):
            filled, missing = env["fill"](context, fill)
            if fill == "nan":
                filled = context.astype(np.float32) if iface == "native" else np.nan_to_num(context).astype(np.float32)
            forecast = pred(filled.astype(np.float32), (~missing).astype(np.float32))
            assert forecast.shape == target.shape and np.isfinite(forecast).all(), (tag, protocol, fill)
            scores[fill] = env["mase"](forecast, target, valid, context)
            np.save(out / f"gift_{protocol}_{fill}_pred.npy", forecast)
        np.savez_compressed(out / f"gift_{protocol}_scores.npz", **scores)
        result["gift"][protocol] = {fill:dict(median=float(np.nanmedian(s)), finite=int(np.isfinite(s).sum())) for fill, s in scores.items()}
    result["elapsed_seconds"] = time.monotonic()-started
    (out / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    (out / "COMPLETE.json").write_text(json.dumps(dict(tag=tag, datasets=len(result["synthetic"]), cells=sum(len(x["cells"]) for x in result["synthetic"].values())))+"\n")
    print("EVALUATION_COMPLETE", tag, result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
