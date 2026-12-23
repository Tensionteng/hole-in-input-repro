"""Retain every original GIFT stratum for the completed matched-CPT pair."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
paper=root.parent
gift=paper/'gift_replay_20261107'
cpt=paper/'native_cpt_20261107/evaluation'
spec=importlib.util.spec_from_file_location('gift_aggregate',gift/'aggregate.py')
ag=importlib.util.module_from_spec(spec);spec.loader.exec_module(ag)
rows=[];intervals=[]
for protocol in ['random','last']:
    pool=dict(np.load(gift/'pool'/f'{protocol}_pool.npz'))
    groups=pool['source_row_id'];dataset=pool['src'];missing=pool['nan_fraction']
    split=np.load(gift/'pool/fill_selection_split.npy') if protocol=='random' else None
    for mix in ['0.5','1']:
        native=dict(np.load(cpt/f'native_s20260826_mix{mix}'/f'gift_{protocol}_scores.npz'))
        dual=dict(np.load(cpt/f'dual_s20260826_mix{mix}'/f'gift_{protocol}_scores.npz'))
        populations=[('full',np.ones(len(missing),bool))]
        if split is not None:populations.append(('row_disjoint_test',split=='test'))
        for population,mask in populations:
            for fill in ['nan','linear','zero','ffill']:
                for label,lo,hi in ag.BINS:
                    take=mask&(missing>=lo)&(missing<hi)
                    meta=dict(protocol=protocol,population=population,cpt_fraction=mix,fill=fill,bin=label)
                    point=ag.summarize_pair(native[fill][take],dual[fill][take]);rows.append(dict(meta,**point))
                    if protocol=='random' and mix=='0.5' and fill=='linear':
                        interval=ag.bootstrap_case((native[fill][take],dual[fill][take],dataset[take],groups[take],20261107+len(intervals)))
                        intervals.append(dict(meta,**interval))
ag.write_csv(root/'gift_matched_strata.csv',rows)
ag.write_csv(root/'gift_matched_strata_intervals.csv',intervals)
summary=dict(status='completed_saved_score_reanalysis',sign='positive = dual lowers median MASE relative to matched native',
             models='same augmentation, same stock, same corpus, 5000 steps, seed20260826; raw and fixed half interpolation',
             scope='Original rate strata and original pools; retrospective to earlier method development. One CPT training pair. Native NaN versus dual zero-content declaration is a separate convention, not equal numeric content.',
             rows=rows,source_row_intervals=intervals)
(root/'gift_matched_strata.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Matched-CPT GIFT missing-rate strata','',
       'Positive values mean a lower median MASE for dual relative to the same-augmentation native arm. Fixed 50% interpolation, linear fill. All original strata are retained.','',
       '| Population | Missing fraction | Finite pairs | Native median MASE | Dual median MASE | Reduction | Source-row 95% interval |',
       '|---|---|---:|---:|---:|---:|---|']
for r in rows:
    if r['protocol']=='random' and r['cpt_fraction']=='0.5' and r['fill']=='linear':
        ci=next(t for t in intervals if all(t[k]==r[k] for k in ['protocol','population','cpt_fraction','fill','bin']))
        bounds=ci['median_ratio_improvement_pct_ci95']
        lines.append(f'| {r["population"]} | {r["bin"]} | {r["n"]} | {r["base_median"]:.6f} | {r["corrected_median"]:.6f} | {r["median_ratio_improvement_pct"]:+.3f}% | [{bounds[0]:+.3f}, {bounds[1]:+.3f}] |')
lines+=['','This is an incremental training-attribution comparison, separate from the published retrofit-versus-stock real-gap gains. The complete CSV also retains raw checkpoints, every fixed fill and last-window sensitivity. The intervals condition on the fitted models and source-row resampling within the observed datasets.']
(root/'GIFT_MATCHED_STRATA.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines),flush=True)
