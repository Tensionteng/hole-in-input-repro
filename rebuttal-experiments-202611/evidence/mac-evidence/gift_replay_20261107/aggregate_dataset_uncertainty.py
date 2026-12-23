"""Add per-dataset cluster intervals without modifying the original replay outputs."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from aggregate import bootstrap_case, summarize_pair, write_csv

ROOT = Path(__file__).resolve().parent


def evaluate(task):
    meta, base, corr, ds, cluster, seed = task
    finite = np.isfinite(base) & np.isfinite(corr)
    count = len(np.unique(cluster[finite]))
    point = summarize_pair(base, corr)
    if count < 2:
        return dict(meta, **point, clusters=count, interval_status='unavailable: fewer than two observed clusters')
    ci = bootstrap_case((base, corr, ds, cluster, seed))
    return dict(meta, **point, **{k:v for k,v in ci.items() if k not in point}, interval_status='computed; conditional on this dataset and fixed checkpoint')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--families',nargs='+',choices=['bolt','c2','m2'],default=['bolt','c2'])
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    selected = json.loads((out/'fill_selection.json').read_text())
    families=args.families
    assert all((ROOT/f'forecasts/{f}_primary/result.json').exists() and f+'_primary' in selected for f in families)
    split = np.load(ROOT/'pool/fill_selection_split.npy')
    tasks = []
    for protocol in ['random', 'last', 'row_disjoint_test']:
        pool = 'random' if protocol == 'row_disjoint_test' else protocol
        z = dict(np.load(ROOT/f'pool/{pool}_pool.npz'))
        eligible = split == 'test' if protocol == 'row_disjoint_test' else np.ones(len(z['src']), dtype=bool)
        for family in families:
            base = dict(np.load(ROOT/f'forecasts/{family}_stock/{pool}_scores.npz'))
            corr = dict(np.load(ROOT/f'forecasts/{family}_primary/{pool}_scores.npz'))
            comparisons = [('validation_selected', selected[family+'_stock']['fill'], selected[family+'_primary']['fill'])] if protocol == 'row_disjoint_test' else [('same_linear','linear','linear'),('stock_nan_vs_retrofit_linear','nan','linear')]
            for comparison, bf, cf in comparisons:
                for dataset in np.unique(z['src'][eligible]):
                    take = eligible & (z['src'] == dataset)
                    for cluster in ['series_id', 'source_row_id']:
                        meta = dict(protocol=protocol, family=family, arm='primary', comparison=comparison,
                                    dataset=str(dataset), cluster=cluster, base_fill=bf, retrofit_fill=cf)
                        tasks.append((meta, base[bf][take], corr[cf][take], z['src'][take], z[cluster][take], 20261107 + len(tasks)))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(evaluate, tasks))
    (out/'per_dataset_cluster_intervals.json').write_text(json.dumps(rows, indent=2)+'\n')
    write_csv(out/'per_dataset_cluster_intervals.csv', rows)
    names={'bolt':'Bolt','c2':'Chronos-2','m2':'Moirai-2'}
    lines = ['# Per-dataset paired uncertainty', '', 'Positive values are reductions in median MASE. Intervals resample whole source rows (all variates and windows together), 2,000 replicates. Series-level sensitivity and both original window protocols are retained in the CSV/JSON. A single source row cannot supply a row-cluster interval.', '', '| Dataset | '+' | '.join(names[f]+' same-linear change (95% interval)' for f in families)+' |', '|---|'+'---|'*len(families)]
    for dataset in np.unique([r['dataset'] for r in rows if r['protocol']=='random']):
        cells = []
        for family in families:
            row = next(r for r in rows if r['protocol']=='random' and r['comparison']=='same_linear' and r['cluster']=='source_row_id' and r['family']==family and r['dataset']==dataset)
            ci = row.get('median_ratio_improvement_pct_ci95')
            text = f"{row['median_ratio_improvement_pct']:+.3f}%"
            text += f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ' [not estimable: one source row]'
            cells.append(text)
        lines.append('| '+dataset+' | '+' | '.join(cells)+' |')
    (out/'PER_DATASET_UNCERTAINTY.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE', len(rows), 'per-dataset contrasts', flush=True)


if __name__ == '__main__':
    main()
