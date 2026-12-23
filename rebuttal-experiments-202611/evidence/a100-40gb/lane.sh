#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
dir=$PWD
arm=$1
export CUDA_VISIBLE_DEVICES="$2"
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$dir/incoming/runtime"
export TMPDIR="$dir/tmp" XDG_CACHE_HOME="$dir/cache" HF_HOME="$dir/cache/hf"
export S45_CACHE="$dir/mounted/s12558_native_cpt/corpus_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python=python3
stock="$dir/incoming/stock"
gift="$dir/mounted/s12558_gift"
data=/path/to/time-series/dataset
mountpoint -q "$dir/mounted"
for seed in 20260827 20260828; do
  printf '%s START %s %s\n' "$(date -Is)" "$arm" "$seed"
  result="runs/${arm}_s${seed}/result.json"
  if [[ ! -f "$result" ]]; then
    "$python" -B -u run_cpt.py --iface "$arm" --seed "$seed" --stock "$stock" >"logs/train-${arm}-${seed}.log" 2>&1
  fi
  "$python" -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["attempted_steps"]==d["optimizer_updates"]==5000,d' "$result"
  for mix in 1 0.5; do
    "$python" -B -u evaluate.py --arm "$arm" --seed "$seed" --mix "$mix" --stock "$stock" \
      --data-root "$data" --gift-root "$gift" >"logs/eval-${arm}-${seed}-${mix}.log" 2>&1
  done
  printf '%s COMPLETE %s %s\n' "$(date -Is)" "$arm" "$seed"
done
