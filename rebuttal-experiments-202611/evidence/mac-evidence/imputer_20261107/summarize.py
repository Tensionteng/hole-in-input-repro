"""Verify and summarize every learned-imputer and fixed-forecaster cell."""
import csv
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
datasets=['ETTh1','ETTm1','weather']
seeds=[20261107,20261108,20261109]
mechanisms=['mcar','block','mnar_high','mnar_extreme']
rates=[.3,.7]
arms=['stock_native','stock_plain','published_Q50','matched_native','matched_dual']
fills=['linear','saits','brits','oracle','nan']
rows=[]
values={}
starts={}
quality={}
training=[]
for dataset in datasets:
    meta=json.loads((root/'data'/dataset/'metadata.json').read_text())
    c=meta['channels']
    for method in ['saits','brits']:
        for seed in seeds:
            t=json.loads((root/'imputers'/f'{dataset}_{method}_s{seed}'/'result.json').read_text())
            assert t['seed']==seed and t['dataset']==dataset and t['pypots']=='1.3'
            training.append({k:t[k] for k in ['dataset','model','seed','train_seconds','best_loss','pypots','torch']})
    for seed in seeds:
        folder=root/'evaluation'/f'{dataset}_s{seed}'
        result=json.loads((folder/'result.json').read_text())
        assert result['channels']==c and result['windows']==150
        for arm in arms:
            z=np.load(folder/(arm+'.npz'))
            if dataset in starts:assert np.array_equal(starts[dataset],z['starts'])
            starts[dataset]=z['starts']
            assert np.array_equal(z['channels'],np.arange(c))
            clean=z[arm+'|clean|mse'].reshape(150,c).mean(1)
            values[dataset,seed,arm,'clean']=clean
            for mechanism in mechanisms:
                for rate in rates:
                    for fill in fills:
                        key=f'{mechanism}|{rate:g}|{fill}'
                        r=result['models'][arm][key]
                        loss=z[arm+'|'+key+'|mse'].reshape(150,c).mean(1)
                        mae=z[arm+'|'+key+'|mae'].reshape(150,c).mean(1)
                        assert np.isfinite(loss).all() and np.isfinite(mae).all()
                        assert np.isclose(loss.mean(),r['mean_mse'],rtol=2e-6,atol=1e-5)
                        assert np.isclose(mae.mean(),r['mean_mae'],rtol=2e-6,atol=1e-6)
                        values[dataset,seed,arm,mechanism,rate,fill]=loss
                        if arm=='stock_plain' and fill=='oracle':
                            assert np.allclose(loss,clean,rtol=2e-6,atol=1e-6)
                        rows.append(dict(dataset=dataset,seed=seed,arm=arm,mechanism=mechanism,
                            nominal_rate=rate,fill=fill,mean_mse=float(loss.mean()),mean_mae=float(mae.mean()),
                            masked_standardized_mse=r['masked_standardized_mse'],
                            actual_missing_rate=r['actual_missing_rate']))
        for mechanism in mechanisms:
            for rate in rates:
                for fill in ['linear','saits','brits']:
                    file=f'{dataset}_linear.npz' if fill=='linear' else f'{dataset}_{fill}_s{seed}.npz'
                    z=np.load(root/'quality'/file)
                    assert np.array_equal(z['starts'],starts[dataset])
                    key=f'{mechanism}|{rate:g}'
                    counts=z[key+'|missing_count'].reshape(150,c)
                    err=z[key+'|masked_mse'].reshape(150,c)*counts
                    quality[dataset,seed,mechanism,rate,fill]=float(err.sum()/counts.sum())
                    recorded=result['models']['stock_native'][key+'|'+fill]['masked_standardized_mse']
                    assert np.isclose(recorded,quality[dataset,seed,mechanism,rate,fill],rtol=2e-5,atol=1e-6)
cells=[(d,m,r) for d in datasets for m in mechanisms for r in rates]

def risk(dataset,arm,mechanism,rate,fill,seed=None):
    chosen=seeds if seed is None else [seed]
    return float(np.mean([values[dataset,s,arm,mechanism,rate,fill].mean() for s in chosen]))

def compare(label, arm, fill, reference_arm, reference_fill=None):
    reference_fill=fill if reference_fill is None else reference_fill
    gains=np.array([100*(1-risk(d,arm,m,r,fill)/risk(d,reference_arm,m,r,reference_fill)) for d,m,r in cells])
    seed_effects=[float(np.median([100*(1-risk(d,arm,m,r,fill,s)/risk(d,reference_arm,m,r,reference_fill,s)) for d,m,r in cells])) for s in seeds]
    return dict(label=label,arm=arm,fill=fill,reference_arm=reference_arm,reference_fill=reference_fill,
        median_cell_mse_gain_pct=float(np.median(gains)),mean_cell_mse_gain_pct=float(gains.mean()),
        wins=int((gains>1e-8).sum()),losses=int((gains < -1e-8).sum()),ties=int((np.abs(gains)<=1e-8).sum()),
        imputer_seed_median_gains_pct=seed_effects,imputer_seed_sd=float(np.std(seed_effects,ddof=1)),
        per_dataset={d:dict(median_cell_mse_gain_pct=float(np.median(gains[i*8:(i+1)*8])),
                           mean_cell_mse_gain_pct=float(np.mean(gains[i*8:(i+1)*8]))) for i,d in enumerate(datasets)},
        cell_gains_pct=gains.tolist())

contrasts=[]
for fill in ['linear','saits','brits','oracle']:
    contrasts.append(compare('matched dual vs matched native', 'matched_dual',fill,'matched_native'))
    for stock in ['stock_native','stock_plain']:
        contrasts.append(compare('published Q50 vs '+stock,'published_Q50',fill,stock))
for arm in arms:
    for fill in ['saits','brits','oracle']:
        contrasts.append(compare(fill+' vs linear',arm,fill,arm,'linear'))

# Resample contiguous calendar blocks, sharing each draw across all mechanisms,
# channels, imputers and models. Trained models and the three datasets stay fixed.
interval_rows=[]
for width in [288,576,1152]:
    rng=np.random.default_rng(20261107+width)
    weights={}
    block_counts={}
    for d in datasets:
        labels=((starts[d]-starts[d].min())//width).astype(int)
        unique,labels=np.unique(labels,return_inverse=True)
        block_counts[d]=len(unique)
        sampled=rng.integers(0,len(unique),size=(2000,len(unique)))
        counts=np.zeros((2000,len(unique)))
        for i,draw in enumerate(sampled):counts[i]=np.bincount(draw,minlength=len(unique))
        w=counts[:,labels]
        weights[d]=w/w.sum(1,keepdims=True)
    for contrast in contrasts:
        resampled=[]
        for d in datasets:
            arrays=[]
            for arm,fill in [(contrast['arm'],contrast['fill']),
                             (contrast['reference_arm'],contrast['reference_fill'])]:
                x=np.stack([np.mean([values[d,s,arm,m,r,fill] for s in seeds],axis=0)
                            for m in mechanisms for r in rates])
                arrays.append(weights[d]@x.T)
            domain_gains=100*(1-arrays[0]/arrays[1])
            resampled.append(domain_gains)
            if width==576:
                contrast['per_dataset'][d]['conditional_calendar_block_95_interval_pct']=np.quantile(np.median(domain_gains,axis=1),[.025,.975]).tolist()
        distribution=np.median(np.concatenate(resampled,axis=1),axis=1)
        lo,hi=np.quantile(distribution,[.025,.975])
        interval_rows.append(dict(label=contrast['label'],arm=contrast['arm'],fill=contrast['fill'],
            reference_arm=contrast['reference_arm'],reference_fill=contrast['reference_fill'],
            block_width=width,replicates=2000,lower_pct=float(lo),upper_pct=float(hi),
            blocks_ETTh1=block_counts['ETTh1'],blocks_ETTm1=block_counts['ETTm1'],blocks_weather=block_counts['weather']))
        if width==576:
            contrast['conditional_calendar_block_95_interval_pct']=[float(lo),float(hi)]
            contrast['cell_conditional_calendar_block_95_intervals_pct']=np.quantile(np.concatenate(resampled,axis=1),[.025,.975],axis=0).T.tolist()

quality_rows=[]
for d,m,r in cells:
    qlinear=np.mean([quality[d,s,m,r,'linear'] for s in seeds])
    for fill in ['saits','brits']:
        qfill=np.mean([quality[d,s,m,r,fill] for s in seeds])
        row=dict(dataset=d,mechanism=m,nominal_rate=r,fill=fill,linear_masked_mse=float(qlinear),
            learned_masked_mse=float(qfill),reconstruction_gain_pct=float(100*(1-qfill/qlinear)))
        for arm in arms:
            row[arm+'_forecast_gain_pct']=100*(1-risk(d,arm,m,r,fill)/risk(d,arm,m,r,'linear'))
        quality_rows.append(row)
quality_relationship=[]
for arm in arms:
    x=np.array([r['reconstruction_gain_pct'] for r in quality_rows])
    y=np.array([r[arm+'_forecast_gain_pct'] for r in quality_rows])
    quality_relationship.append(dict(arm=arm,paired_cells=len(x),
        pearson_reconstruction_forecast_gain=float(np.corrcoef(x,y)[0,1]),
        better_reconstruction_cells=int((x>0).sum()),
        better_reconstruction_and_forecast_cells=int(((x>0)&(y>0)).sum()),
        better_reconstruction_but_worse_forecast_cells=int(((x>0)&(y<0)).sum())))

summary=dict(status='complete',imputer_fits=len(training),evaluation_jobs=9,forecaster_checkpoints=5,
    dataset_mechanism_rate_cells=24,imputer_seeds=seeds,forecast_training_pair_seed=20260826,
    forecast_rows=len(rows),contrasts=contrasts,quality_relationship=quality_relationship,
    quality_by_imputer={fill:dict(median_reconstruction_gain_pct=float(np.median([r['reconstruction_gain_pct'] for r in quality_rows if r['fill']==fill])),
                               wins=sum(r['reconstruction_gain_pct']>0 for r in quality_rows if r['fill']==fill)) for fill in ['saits','brits']},
    scope='New artificial-gap panel on three real datasets. Seed-mean risk is computed within each cell before ratios; '
          'the primary aggregate is median over all 24 dataset/mechanism/rate cells. '
          'Imputer-seed SD does not estimate CPT-training variability. Reconstruction/forecast association is descriptive; '
          'it is not a test-selected routing rule. GIFT recorded-gap comparisons are separate.')
for filename,data in [('forecast_cells.csv',rows),('quality_forecast_cells.csv',quality_rows),('training.csv',training),('paired_intervals.csv',interval_rows)]:
    with (root/filename).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Actual imputers with final CPT: complete fixed-panel results', '',
    'All 18 imputer fits and nine five-forecaster evaluations are complete. This is a new training protocol, rather than a reconstruction of the unavailable historical imputer weights. See [protocol](PROTOCOL.md).', '',
    'Each table first averages forecast risk over the three imputer seeds within a dataset × mechanism × nominal-rate cell, then reports the median relative MSE reduction over all 24 cells. Positive means lower MSE for the named model. The imputer-seed variation is not independent CPT-training replication.', '',
    '## Same-fill forecaster comparisons', '',
    '| Comparison | Fill | Median MSE reduction | Wins / 24 | Conditional block interval |','|---|---|---:|---:|---|']
for c in contrasts[:12]:
    ci=c['conditional_calendar_block_95_interval_pct']
    lines.append(f"| {c['label']} | {c['fill']} | {c['median_cell_mse_gain_pct']:+.3f}% | {c['wins']} | [{ci[0]:+.3f}, {ci[1]:+.3f}]% |")
lines+=['', 'Stock native declares the original observation mask; stock plain presents a numeric filled series without flags. Native NaN and dual zero-content references are retained in the full table. The published Q50 model and the newly matched CPT pair belong to different training lineages.', '',
    '## Learned fill versus linear in the same fixed forecaster', '',
    '| Forecaster | Fill | Median MSE reduction | Wins / 24 | Imputer-seed SD, points |','|---|---|---:|---:|---:|']
for c in contrasts[12:]:
    lines.append(f"| {c['arm']} | {c['fill']} | {c['median_cell_mse_gain_pct']:+.3f}% | {c['wins']} | {c['imputer_seed_sd']:.3f} |")
lines+=['', 'Oracle restores true historical values as a diagnostic and is never selected as a practical imputer. Under stock plain, oracle forecasts reproduce clean-input forecasts, which was checked from saved per-window losses.', '',
    '## Reconstruction and forecasting', '',
    '| Imputer | Median standardized reconstruction-MSE reduction vs linear | Cells improved / 24 |','|---|---:|---:|']
for fill,q in summary['quality_by_imputer'].items():
    lines.append(f"| {fill} | {q['median_reconstruction_gain_pct']:+.3f}% | {q['wins']} |")
lines+=['', 'The following descriptive relationship retains both learned imputers, giving 48 paired cells. The subset with better reconstruction is identified retrospectively for diagnosis, not for model selection.', '',
    '| Forecaster | Pearson correlation of reconstruction/forecast gains | Better reconstruction and better forecast | Better reconstruction but worse forecast |','|---|---:|---:|---:|']
for r in quality_relationship:
    lines.append(f"| {r['arm']} | {r['pearson_reconstruction_forecast_gain']:.4f} | {r['better_reconstruction_and_forecast_cells']} / {r['better_reconstruction_cells']} | {r['better_reconstruction_but_worse_forecast_cells']} / {r['better_reconstruction_cells']} |")
lines+=['', 'All channels stay together within each forecast window. Paired intervals use 2,000 shared-calendar block resamples with width 576 (context plus horizon); widths 288 and 1152 are retained in the interval table. Each draw is shared across every mechanism, imputer and model. The intervals condition on these three datasets and all fitted models, and do not estimate CPT-training or cross-dataset uncertainty. Actual block-mask rates are retained in the cell table.', '',
    'Recorded natural missingness and the original published-model improvements are a separate panel. The [matched-CPT GIFT strata](GIFT_MATCHED_STRATA.md) keep every rate stratum, including the adverse dual/native contrasts. These three dataset-specific imputers have not been evaluated as universal GIFT imputers.', '',
    '[Forecast cells](forecast_cells.csv) · [Reconstruction/forecast pairs](quality_forecast_cells.csv) · [Paired intervals](paired_intervals.csv) · [Training records](training.csv) · [Summary](summary.json)']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2))
