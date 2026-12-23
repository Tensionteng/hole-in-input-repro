"""Describe the observed Electricity censoring tail from the retained raw MSE arrays."""
import argparse,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['electricity','traffic'],default='electricity')
args=parser.parse_args();OUT=ROOT/'all_channels'/args.dataset
ids=np.load(OUT/'ids.npz');ok=np.load(OUT/'eligible.npy');keep=ids['keep']
window=ids['window_id'][keep][ok];channel=ids['channel_id'][keep][ok]
values={i:np.load(OUT/f'mnar_high_0.7_1.0_{i}_mse.npy')[ok].astype(float) for i in ['native','dual','dual_obsnorm']}
clean={i:np.load(OUT/f'own_clean_{i}.npy')[ok].astype(float) for i in values}
report=dict(dataset=args.dataset,cell='mnar_high|0.7|1.0',eligible_rows=len(window),
    unique_window_channel_pairs=len(np.unique(np.stack([window,channel],1),axis=0)),
    finite={i:bool(np.isfinite(v).all()) for i,v in values.items()},
    negative_mse={i:int((v<0).sum()) for i,v in values.items()},
    raw_mse={i:dict(mean=float(v.mean()),median=float(np.median(v)),q90=float(np.quantile(v,.9)),
        q95=float(np.quantile(v,.95)),q99=float(np.quantile(v,.99)),q999=float(np.quantile(v,.999)),max=float(v.max())) for i,v in values.items()},
    clean_denominator={i:dict(min=float(v.min()),zero=int((v==0).sum()),negative=int((v<0).sum()),
        nonfinite=int((~np.isfinite(v)).sum())) for i,v in clean.items()})
delta=values['dual_obsnorm']-values['native'];positive=delta.clip(min=0);rank=np.argsort(delta)[::-1]
report['obsnorm_minus_native']=dict(raw_mean_difference=float(delta.mean()),
    mean_relative_percent=float(100*delta.mean()/values['native'].mean()),paired_win_rate=float((delta<0).mean()),
    median_paired_delta=float(np.median(delta)),top10_positive_delta_share=float(positive[rank[:10]].sum()/positive.sum()),
    top1pct_positive_delta_share=float(positive[rank[:int(np.ceil(.01*len(window)))]].sum()/positive.sum()))
report['top10_by_positive_delta']=[dict(window_ordinal=int(window[k]),timeline_start=int(ids['starts'][window[k]]),
    channel_id=int(channel[k]),native_mse=float(values['native'][k]),dual_mse=float(values['dual'][k]),
    obsnorm_mse=float(values['dual_obsnorm'][k]),obsnorm_clean_mse=float(clean['dual_obsnorm'][k]),
    native_clean_mse=float(clean['native'][k]),delta=float(delta[k])) for k in rank[:10]]
shares=np.bincount(channel,weights=positive)/positive.sum()
report['top5_channels_positive_delta_share']=[dict(channel_id=int(i),share=float(shares[i]),
    eligible_windows=int((channel==i).sum())) for i in np.argsort(shares)[::-1][:5]]
report['scope']='raw per-window/channel squared-error averages; no clean denominator is used in mean-MSE contrasts; repeated values are allowed, but identities are unique; overlapping windows are not independent'
(ROOT/('ecl_obsnorm_tail.json' if args.dataset=='electricity' else 'traffic_obsnorm_tail.json')).write_text(json.dumps(report,indent=2)+'\n')
print('COMPLETE',report['eligible_rows'],'rows; raw MSE tail retained')
