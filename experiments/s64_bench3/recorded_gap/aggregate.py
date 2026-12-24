"""Paired, clustered summaries; fixed model/fill panels remain fully visible."""
import argparse,csv,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

FILLS=['nan','linear','zero','ffill']
BINS=[('all',0.,1.01),('0.00-0.01',0.,.01),('0.01-0.05',.01,.05),('0.05-0.15',.05,.15),('0.15-0.30',.15,.3),('0.30-1.01',.3,1.01)]
ARMS={'bolt':['primary','20260901','20260902'],'c2':['primary','20260902','20260903'],'m2':['primary','20260902','20260903']}


def summarize_pair(base,corr):
    finite=np.isfinite(base)&np.isfinite(corr);b=base[finite];c=corr[finite]
    if not len(b):return dict(n=0)
    bm,cm=float(np.median(b)),float(np.median(c));positive=b>0
    return dict(n=int(len(b)),excluded=int((~finite).sum()),base_median=bm,corrected_median=cm,median_ratio_improvement_pct=100*(bm-cm)/bm if bm>0 else None,median_paired_improvement_pct=float(np.median(100*(b[positive]-c[positive])/b[positive])) if positive.any() else None,positive_baseline_n=int(positive.sum()),wins=int((c<b).sum()),ties=int((c==b).sum()),win_fraction=float((c<b).mean()))


def bootstrap_case(task):
    base,corr,ds,groups,seed=task
    finite=np.isfinite(base)&np.isfinite(corr);base,corr,ds,groups=[x[finite] for x in [base,corr,ds,groups]]
    if not len(base):return dict(n=0)
    strata=[]
    for d in np.unique(ds):
        members=[np.flatnonzero((ds==d)&(groups==g)) for g in np.unique(groups[ds==d])]
        strata.append(members)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(2000):
        ix=np.concatenate([np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))]) for members in strata])
        b,c=base[ix],corr[ix];bm=np.median(b);positive=b>0
        draws.append([100*(bm-np.median(c))/bm if bm>0 else np.nan,np.median(100*(b[positive]-c[positive])/b[positive]) if positive.any() else np.nan])
    draws=np.asarray(draws)
    return dict(n=len(base),clusters=len(np.unique(groups)),dataset_clusters=len(strata),replicates=2000,median_ratio_improvement_pct_ci95=np.nanpercentile(draws[:,0],[2.5,97.5]).tolist(),median_paired_improvement_pct_ci95=np.nanpercentile(draws[:,1],[2.5,97.5]).tolist())


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--families',default='bolt,c2,m2');p.add_argument('--output',type=Path);a=p.parse_args();r=a.root;out=a.output or r;out.mkdir(parents=True,exist_ok=True)
    arms_by_family={name:ARMS[name] for name in a.families.split(',')}
    results={d.name:json.loads((d/'result.json').read_text()) for d in (r/'forecasts').iterdir() if (d/'result.json').exists() and d.name.split('_',1)[0] in arms_by_family}
    expected=[f'{f}_{arm}' for f in arms_by_family for arm in ['stock']+arms_by_family[f]]
    assert sorted(results)==sorted(expected),(sorted(results),expected)
    pools={q:dict(np.load(r/f'pool/{q}_pool.npz')) for q in ['random','last']}
    scores={(name,q):dict(np.load(r/f'forecasts/{name}/{q}_scores.npz')) for name in expected for q in pools}
    # Select solely on the previously locked validation rows, with fixed tie order.
    split=np.load(r/'pool/fill_selection_split.npy');val=split=='validation';test=split=='test'
    selected={}
    for name in expected:
        s=scores[name,'random'];common=val&np.logical_and.reduce([np.isfinite(s[h]) for h in FILLS]);v={h:float(np.median(s[h][common])) for h in FILLS};chosen=min(FILLS,key=lambda h:v[h]);selected[name]=dict(fill=chosen,validation_n=int(common.sum()),validation_medians=v)
    (out/'fill_selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    all_fills=[];pairs=[];dataset_rows=[];lodo=[];bootstrap_tasks=[];bootstrap_keys=[]
    for q,z in pools.items():
        nf=z['nan_fraction']
        for name in expected:
            s=scores[name,q]
            for label,lo,hi in BINS:
                take=(nf>=lo)&(nf<hi)
                for how in FILLS:
                    v=s[how][take];all_fills.append(dict(protocol=q,model=name,bin=label,fill=how,n=int(take.sum()),finite_n=int(np.isfinite(v).sum()),median_mase=float(np.nanmedian(v))))
        for family,arms in arms_by_family.items():
            for arm in arms:
                for comparison,bfill,cfill in [('same_linear','linear','linear'),('stock_nan_vs_retrofit_linear','nan','linear')]:
                    base=scores[family+'_stock',q][bfill];corr=scores[family+'_'+arm,q][cfill]
                    for label,lo,hi in BINS:
                        take=(nf>=lo)&(nf<hi);meta=dict(protocol=q,family=family,arm=arm,comparison=comparison,bin=label)
                        point=summarize_pair(base[take],corr[take]);pairs.append(dict(meta,**point))
                        if arm=='primary':
                            for cluster in ['series_id','source_row_id']:
                                bootstrap_tasks.append((base[take],corr[take],z['src'][take],z[cluster][take],20261107+len(bootstrap_tasks)))
                                bootstrap_keys.append(dict(meta,cluster=cluster))
                            for ds in np.unique(z['src'][take]):
                                sel=take&(z['src']==ds);dataset_rows.append(dict(meta,dataset=str(ds),**summarize_pair(base[sel],corr[sel])))
                                keep=take&(z['src']!=ds)
                                if keep.any():lodo.append(dict(meta,excluded_dataset=str(ds),**summarize_pair(base[keep],corr[keep])))
    independent=[];z=pools['random'];nf=z['nan_fraction']
    for family,arms in arms_by_family.items():
        for arm in arms:
            bname=family+'_stock';cname=family+'_'+arm
            for comparison,bfill,cfill in [('validation_selected',selected[bname]['fill'],selected[cname]['fill']),('fixed_nan','nan','nan'),('fixed_linear','linear','linear'),('stock_nan_vs_retrofit_linear','nan','linear')]:
                b=scores[bname,'random'][bfill];c=scores[cname,'random'][cfill]
                for label,lo,hi in BINS:
                    take=test&(nf>=lo)&(nf<hi);meta=dict(protocol='row_disjoint_test',family=family,arm=arm,comparison=comparison,base_fill=bfill,retrofit_fill=cfill,bin=label)
                    independent.append(dict(meta,**summarize_pair(b[take],c[take])))
                    if arm=='primary' and comparison=='validation_selected':
                        bootstrap_tasks.append((b[take],c[take],z['src'][take],z['source_row_id'][take],20261107+len(bootstrap_tasks)))
                        bootstrap_keys.append(dict(meta,cluster='source_row_id'))
    print('bootstrap cases',len(bootstrap_tasks),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        boot=[dict(k,**v) for k,v in zip(bootstrap_keys,pool.map(bootstrap_case,bootstrap_tasks))]
    seed_summary=[]
    for dataset,label in [('full',pairs),('independent',independent)]:
        groups={}
        for x in label:groups.setdefault((x['protocol'],x['family'],x['comparison'],x['bin']),[]).append(x)
        for key,rows in groups.items():
            vals=[x['median_ratio_improvement_pct'] for x in rows if x.get('median_ratio_improvement_pct') is not None]
            seed_summary.append(dict(protocol=key[0],family=key[1],comparison=key[2],bin=key[3],n_seeds=len(vals),mean_improvement_pct=float(np.mean(vals)) if vals else None,sd_improvement_pct=float(np.std(vals,ddof=1)) if len(vals)>1 else None,min_improvement_pct=min(vals) if vals else None,max_improvement_pct=max(vals) if vals else None))
    summary=dict(complete=True,models=expected,point_estimate_sign='positive means MASE reduction',pool_verification=json.loads((r/'pool/pool_verification.json').read_text()),fill_selection=selected,independent_split=json.loads((r/'pool/fill_selection_split.json').read_text()),anchors={k:dict(mix=v['mix_check'],max_relative_by_pool={q:z['max_anchor_relative_difference'] for q,z in v['pools'].items()}) for k,v in results.items()},pairs=pairs,independent_test=independent,bootstrap=boot,seed_variation=seed_summary,dataset_results=dataset_rows,leave_one_dataset_out=lodo)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,rows in [('all_fixed_fills',all_fills),('paired_full_pool',pairs),('independent_fill_test',independent),('paired_by_dataset',dataset_rows),('leave_one_dataset_out',lodo),('training_seed_variation',seed_summary),('cluster_bootstrap',boot)]:write_csv(out/f'{name}.csv',rows)
    lines=['# Recovered GIFT paired evaluation','', 'All values below use strict FP32. Positive improvement means lower median MASE; the ratio of medians differs from the median paired relative change.','', '| Family | Random-pool missingness | Same-linear median-MASE improvement | Series-cluster 95% interval | Retrofit linear vs stock NaN |','|---|---|---:|---|---:|']
    for family in arms_by_family:
        for label,_,_ in BINS:
            x=next(t for t in pairs if t['protocol']=='random' and t['family']==family and t['arm']=='primary' and t['comparison']=='same_linear' and t['bin']==label)
            y=next(t for t in pairs if t['protocol']=='random' and t['family']==family and t['arm']=='primary' and t['comparison']=='stock_nan_vs_retrofit_linear' and t['bin']==label)
            b=next(t for t in boot if t['protocol']=='random' and t['family']==family and t['arm']=='primary' and t['comparison']=='same_linear' and t['bin']==label and t['cluster']=='series_id')
            ci=b['median_ratio_improvement_pct_ci95'];lines.append(f'| {family} | {label} | {x["median_ratio_improvement_pct"]:.4f}% | [{ci[0]:.4f}, {ci[1]:.4f}] | {y["median_ratio_improvement_pct"]:.4f}% |')
    lines+=['','## Row-disjoint validation choice','', '| Family | Stock fill | Retrofit fill | Test finite pairs | Median-MASE improvement | Row-cluster 95% interval |','|---|---|---|---:|---:|---|']
    for family in arms_by_family:
        x=next(t for t in independent if t['family']==family and t['arm']=='primary' and t['comparison']=='validation_selected' and t['bin']=='all')
        b=next(t for t in boot if t['protocol']=='row_disjoint_test' and t['family']==family and t['comparison']=='validation_selected' and t['bin']=='all');ci=b['median_ratio_improvement_pct_ci95']
        lines.append(f'| {family} | {x["base_fill"]} | {x["retrofit_fill"]} | {x["n"]} | {x["median_ratio_improvement_pct"]:.4f}% | [{ci[0]:.4f}, {ci[1]:.4f}] |')
    lines+=['','The complete CSV/JSON outputs retain every fixed fill, both original window protocols, all three supplied retrofit checkpoints, dataset results, leave-one-dataset-out sensitivity, and source-row clustered intervals. The validation/test rows are disjoint, but this retrospective split is not independent of prior method development. Jena has one multivariate source row and is retained in the full pool but excluded from fill selection. Uncertainty is conditional on the saved models and observed dataset pool.','', 'Historical numerical anchors are recorded per model; any precision discrepancy is documented separately rather than replacing the original aggregates.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('COMPLETE',len(pairs),'full-pool pairs;',len(independent),'independent-test pairs;',len(boot),'clustered intervals',flush=True)

if __name__=='__main__':main()
