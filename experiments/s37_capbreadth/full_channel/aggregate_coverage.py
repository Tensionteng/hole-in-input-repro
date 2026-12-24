"""Full fixed-interface summaries and paired time-block uncertainty."""
import json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
ALL=[]
for ds in ['electricity','traffic']:
    out=ROOT/'all_channels'/ds
    result=json.loads((out/'result.json').read_text());assert result['status']=='complete' and len(result['cells'])==160
    ids=np.load(out/'ids.npz');keep=ids['keep'];ok=np.load(out/'eligible.npy')
    window=ids['window_id'][keep][ok];starts=ids['starts'];n=len(starts)
    assert np.all(np.diff(starts)>0), 'time-block resampling requires chronological starts'
    counts=np.bincount(window,minlength=n)
    span=int(starts[-1]-starts[0]+1)
    block=min(n,max(1,math.ceil(n*(512+64)/span)))
    rng=np.random.default_rng(20261107)
    indices=np.concatenate([(rng.integers(n,size=(2000,1))+np.arange(block)[None])%n for _ in range(math.ceil(n/block))],axis=1)[:,:n]
    old=json.loads((ROOT/f'own_held_{"b" if ds=="electricity" else "c"}.json').read_text())
    stock_clean=np.load(out/'base_mse.npy')[ok].astype(float)
    clean_absolute={}
    for iface in ['plain','native','dual','dual_obsnorm']:
        own=np.load(out/f'own_clean_{iface}.npy')[ok].astype(float)
        clean_absolute[iface]=dict(mean_mse=float(own.mean()),median_mse=float(np.median(own)),
            mean_mse_change_percent_vs_stock=float(100*(own.mean()/stock_clean.mean()-1)),
            paired_win_rate_vs_stock=float((own<stock_clean).mean()))
    rows=[]
    for mech in ['mcar','block','mnar_high','mnar_extreme']:
     for rate in [.3,.7]:
      for alpha in [0.,.25,.5,.75,1.]:
        prefix=f'{ds}|{mech}|{rate}|{alpha}|'
        native=np.load(out/f'{mech}_{rate}_{alpha}_native_mse.npy')[ok].astype(float)
        assert np.isfinite(native).all() and (native>=0).all()
        row=dict(dataset=ds,mechanism=mech,rate=rate,alpha=alpha,interfaces={},contrasts={})
        for iface in ['plain','native','dual','dual_obsnorm']:
            row['interfaces'][iface]=dict(full=result['cells'][prefix+iface],original24=old['sweep'][prefix+iface])
        for iface in ['dual','dual_obsnorm']:
            mse=np.load(out/f'{mech}_{rate}_{alpha}_{iface}_mse.npy')[ok].astype(float)
            assert mse.shape==native.shape and np.isfinite(mse).all() and (mse>=0).all()
            diff=mse.astype(float)-native.astype(float)
            sums=np.bincount(window,weights=diff,minlength=n)
            boot=sums[indices].sum(1)/counts[indices].sum(1)
            row['contrasts'][iface+'_minus_native']=dict(mean_mse_difference=float(diff.mean()),
                mean_mse_relative_percent=float(100*diff.mean()/native.mean()),
                paired_window_channel_win_rate=float((diff<0).mean()),
                moving_time_block_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
        rows.append(row)
    conditions=[]
    for mech in ['mcar','block','mnar_high','mnar_extreme']:
     for rate in [.3,.7]:
        rr=next(r for r in rows if r['mechanism']==mech and r['rate']==rate and r['alpha']==1.)
        nat=rr['interfaces']['native']['full']['median_own']
        oldnat=rr['interfaces']['native']['original24']['median_own']
        c=dict(mechanism=mech,rate=rate,native_a1=nat,old_native_a1=oldnat,eligible=nat-1>.02,old_eligible=oldnat-1>.02)
        for iface in ['dual','dual_obsnorm']:
            val=rr['interfaces'][iface]['full']['median_own'];oldval=rr['interfaces'][iface]['original24']['median_own']
            c[iface]=dict(median_own=val,original24_median_own=oldval,
                closure=(nat-val)/(nat-1) if nat>1 else None,old_closure=(oldnat-oldval)/(oldnat-1) if oldnat>1 else None)
        conditions.append(c)
    closure_summary={}
    for iface in ['dual','dual_obsnorm']:
        current=[c[iface]['closure'] for c in conditions if c['eligible']]
        original=[c[iface]['old_closure'] for c in conditions if c['old_eligible']]
        closure_summary[iface]=dict(full_eligible_conditions=len(current),full_positive=sum(v>0 for v in current),
            full_median_closure=float(np.median(current)) if current else None,
            original24_eligible_conditions=len(original),original24_positive=sum(v>0 for v in original),
            original24_median_closure=float(np.median(original)) if original else None)
    ALL.append(dict(dataset=ds,channels=result['channels'],windows=n,raw_series=result['raw_series'],
        finite_variable_series=result['finite_variable_series'],eligible_series=result['eligible_series'],
        channels_with_eligible_rows=int(len(np.unique(ids['channel_id'][keep][ok]))),
        channels_without_eligible_rows=np.setdiff1d(np.unique(ids['channel_id']),np.unique(ids['channel_id'][keep][ok])).tolist(),
        clean_own=result['clean_own'],clean_absolute=clean_absolute,
        stock_clean_mean_mse=float(stock_clean.mean()),stock_clean_median_mse=float(np.median(stock_clean)),
        closure_summary=closure_summary,conditions=conditions,rows=rows,
        uncertainty=dict(method='circular moving block bootstrap over chronological sampled windows; all channels retained within each sampled window',
            bootstrap_repetitions=2000,block_windows=block,window_span=576,sampled_start_span=span,
            scope='approximate temporal uncertainty conditional on these channels and observed period; not iid window/channel inference')))
(ROOT/'coverage_summary.json').write_text(json.dumps(ALL,indent=2))
lines=['| Dataset | Mechanism | Rate | Original24 native / dual / obsnorm | All-channel native / dual / obsnorm |','|---|---|---:|---|---|']
for d in ALL:
 for r in d['conditions']:
    old=[r['old_native_a1'],r['dual']['original24_median_own'],r['dual_obsnorm']['original24_median_own']]
    new=[r['native_a1'],r['dual']['median_own'],r['dual_obsnorm']['median_own']]
    lines.append(f"| {d['dataset']} | {r['mechanism']} | {r['rate']} | "+' / '.join(f'{x:.4f}' for x in old)+' | '+' / '.join(f'{x:.4f}' for x in new)+' |')
(ROOT/'coverage_table.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
