"""Complete corpus reconstruction, then run the two matched CPT/evaluation lanes."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
STOCK = BASE / "s12558_rate/hf_cache/hub/models--amazon--chronos-bolt-base/snapshots/5d9f166d69f47aef3401367a7b842e78fe97b121"
DATA = BASE.parent / "Time-Series-Library/dataset"
GIFT = BASE / "s12558_gift"


def run(command, log, gpu=None):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    if gpu is not None:
        while subprocess.check_output([
            "nvidia-smi", "-i", str(gpu),
            "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
            print("WAIT_GPU", gpu, flush=True)
            time.sleep(30)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with (ROOT / log).open("a") as stream:
        subprocess.run([sys.executable, "-u", *map(str, command)],
                       cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def lane(iface, gpu):
    target = ROOT / "runs" / f"{iface}_s20260826"
    if not (target / "result.json").exists():
        run(["run_cpt.py", "--iface", iface, "--stock", STOCK], f"train-{iface}.log", gpu)
    result = json.loads((target / "result.json").read_text())
    if result["optimizer_updates"] != 5000:
        raise RuntimeError(f"{iface}: only {result['optimizer_updates']} finite optimizer updates; inspect before reporting matched results")
    for mix in (1., .5):
        run(["evaluate.py", "--arm", iface, "--mix", mix, "--stock", STOCK,
             "--data-root", DATA, "--gift-root", GIFT], f"eval-{iface}-{mix:g}.log", gpu)
    print("LANE_COMPLETE", iface, flush=True)


def main():
    manifest = json.loads((ROOT / "corpus_files.json").read_text())
    last = None
    while True:
        missing = [x for x in manifest["files"] if not (ROOT/"corpus_raw"/x["path"]).exists()
                   or (ROOT/"corpus_raw"/x["path"]).stat().st_size != x["size"]]
        if len(missing) != last:
            print("CORPUS_WAIT", len(missing), "files", sum(x["size"] for x in missing), "bytes", flush=True)
            last = len(missing)
        if not missing:
            break
        time.sleep(20)
    if not (ROOT / "corpus_summary.json").exists():
        run(["prepare_corpus.py"], "prepare-corpus.log")
    print("CORPUS_READY", (ROOT/"corpus_summary.json").read_text(), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        tasks = [executor.submit(lane, "native", 3), executor.submit(lane, "dual", 5)]
        for task in concurrent.futures.as_completed(tasks):
            task.result()
    (ROOT / "PAIR_COMPLETE.json").write_text(json.dumps(dict(completed_unix=time.time(), seed=20260826, arms=["native", "dual"]))+"\n")
    print("PAIR_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
