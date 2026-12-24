"""Native and dual stock-initialized CPT, calling the original S53 training loop."""
import argparse
import importlib.metadata
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("S45_CACHE", str(ROOT / "corpus_cache"))
sys.path.insert(0, str(ROOT / "source/experiments/s45_pretrain"))
import numpy as np
import torch
import train_s53 as t53
from chronos.chronos_bolt import ChronosBoltModelForForecasting


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iface", choices=["native", "dual"], required=True)
    p.add_argument("--stock", required=True)
    p.add_argument("--seed", type=int, default=20260826)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    out = ROOT / "runs" / f"{a.iface}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not a.check and (out / "result.json").is_file() and (out / "cpt.pt").is_file():
        print("EXISTING_COMPLETE", out, flush=True)
        return
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = ChronosBoltModelForForecasting.from_pretrained(
        a.stock, torch_dtype=torch.float32, local_files_only=True).to("cuda")
    model.requires_grad_(True)
    # Preserve S53's actual mode schedule: from_pretrained starts in eval mode;
    # the original quick_eval switches to train after the first 1,000 steps.
    # Both paired arms use that same schedule and the same Torch seed.
    check = t53.t45.gate_g2(model, "cuda")
    if a.check:
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.normal(size=(1024, 512)).astype(np.float32)).cuda()
        obs = torch.from_numpy((rng.random((1024, 512)) > .3).astype(np.float32)).cuda()
        model.eval()
        with torch.no_grad():
            native = t53.t45.quantiles_fwd(model, x[:8], obs[:8], "native")
            official = model(context=x[:8], mask=obs[:8]).quantile_preds
            native_diff = float((native - official).abs().max())
        assert native_diff < 1e-3, native_diff
        model.train()
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
        begin = time.monotonic()
        for _ in range(3):
            opt.zero_grad()
            q = t53.t45.quantiles_fwd(model, x, obs, a.iface)[:, :, :64]
            loss = t53.t45.pinball(q, x[:, :64], model.chronos_config.quantiles)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            assert torch.isfinite(loss) and torch.isfinite(gn)
            opt.step()
        torch.cuda.synchronize()
        report = dict(native_vs_official_max_abs=native_diff, clean_forward_max_abs=check,
                      batch=1024, updates=3, finite_loss=float(loss),
                      peak_memory_gb=torch.cuda.max_memory_allocated()/1e9,
                      seconds_per_step=(time.monotonic()-begin)/3,
                      purpose="Runtime and native-interface verification only; not an experimental result")
        (out / "runtime_check.json").write_text(json.dumps(report, indent=2)+"\n")
        print("RUNTIME_CHECK_COMPLETE", json.dumps(report), flush=True)
        return
    if (out / "cpt.pt").exists():
        raise RuntimeError(f"Refusing to overwrite existing training: {out}")
    corpus = json.loads((ROOT / "corpus_summary.json").read_text())
    meta = dict(iface=a.iface, seed=a.seed, init=a.stock, size="base", steps=5000,
                effective_batch=1024, lr=1e-4, warmup=100, weight_decay=.01,
                regime="mechdiv", clean_probability=.5, precision="fp32, TF32 enabled",
                mode_schedule="eval for steps 1-1000; train for 1001-5000, as released S53 code",
                paired_torch_seed=True, corpus=corpus, clean_forward_max_abs=check,
                versions={name:importlib.metadata.version(name)
                          for name in ["torch", "transformers", "chronos-forecasting", "numpy"]})
    (out / "protocol.json").write_text(json.dumps(meta, indent=2)+"\n")
    sampler = t53.t45.Sampler(seed=a.seed+1)
    begin = time.monotonic()
    print("CPT_START", json.dumps(meta), flush=True)
    result = t53.stage2_cpt(model, sampler, "cuda", a.seed+1, "mechdiv", a.iface)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, out / "cpt.pt")
    result.update(seconds=time.monotonic()-begin, attempted_steps=5000,
                  optimizer_updates=5000-result["n_skip"])
    (out / "result.json").write_text(json.dumps(result, indent=2)+"\n")
    print("CPT_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
