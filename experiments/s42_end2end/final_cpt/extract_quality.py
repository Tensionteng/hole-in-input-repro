"""Copy compact reconstruction scores from completed, fixed imputer outputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
a = p.parse_args()
root = Path(__file__).resolve().parent
cpt = a.base / 's45_pretrain/matched_cpt'
sys.path.insert(0, str(cpt))
spec = importlib.util.spec_from_file_location('matched_cpt_evaluate', cpt / 'evaluate.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
env = ev.helpers(Path(os.environ.get('TSLIB', '/path/to/time-series/dataset')))
s25 = ev.t53.s25
out = root / 'quality'
out.mkdir(exist_ok=True)
for dataset in ['ETTh1', 'ETTm1', 'weather']:
    data, starts = env['load'](dataset, 150)
    meta = json.loads((root / 'data' / dataset / 'metadata.json').read_text())
    c = meta['channels']
    scale = np.tile(np.asarray(meta['sd'], np.float32), len(starts))[:, None]
    linear = {'starts': starts, 'channels': np.arange(c)}
    for mechanism in s25.MECHS:
        for rate in [.3, .7]:
            truth, filled, mask, _ = s25.build_eval_batch(data, starts, mechanism, rate, 64, fill='linear')
            key = f'{mechanism}|{rate:g}'
            count = mask.sum(1)
            errors = (((filled - truth) / scale) ** 2 * mask).sum(1)
            linear[key + '|masked_mse'] = np.divide(errors, count, out=np.zeros(len(count)), where=count > 0)
            linear[key + '|missing_count'] = count
    np.savez_compressed(out / f'{dataset}_linear.npz', **linear)
    for folder in sorted((root / 'imputers').glob(dataset + '_*')):
        if not (folder / 'result.json').exists():
            continue
        values = {'starts': starts, 'channels': np.arange(c)}
        for mechanism in s25.MECHS:
            for rate in [.3, .7]:
                z = np.load(folder / f'{mechanism}_{rate:g}.npz')
                assert np.array_equal(z['starts'], starts)
                for metric in ['masked_mse', 'missing_count']:
                    values[f'{mechanism}|{rate:g}|{metric}'] = z[metric]
        np.savez_compressed(out / (folder.name + '.npz'), **values)
print('Completed compact quality files:', len(list(out.glob('*.npz'))))
