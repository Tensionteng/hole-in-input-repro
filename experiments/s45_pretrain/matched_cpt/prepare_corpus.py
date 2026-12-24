"""Rebuild the released S45 cache from a pinned public dataset snapshot."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "prep_corpus", ROOT / "source/experiments/s45_pretrain/prep_corpus.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
manifest = json.loads((ROOT / "corpus_files.json").read_text())
for item in manifest["files"]:
    path = ROOT / "corpus_raw" / item["path"]
    if not path.exists() or path.stat().st_size != item["size"]:
        raise RuntimeError(f"Incomplete corpus download: {item['path']}")
cache = ROOT / "corpus_cache"
cache.mkdir(exist_ok=True)
prep.CACHE = str(cache)
stats = prep.build_cache(str(ROOT / "corpus_raw"))
real = {k: v for k, v in stats.items() if k != "training_corpus"}
summary = dict(
    repo=manifest["repo"], revision=manifest["revision"],
    retained_subsets=len(stats), real_subsets=len(real),
    real_series=sum(x["series"] for x in real.values()),
    real_points=sum(x["points"] for x in real.values()),
    synthetic=stats.get("training_corpus"),
    historical_cache_available=False,
    interpretation="New paired reconstruction; matching counts do not establish historical byte identity.")
(ROOT / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("CORPUS_COMPLETE", json.dumps(summary), flush=True)
