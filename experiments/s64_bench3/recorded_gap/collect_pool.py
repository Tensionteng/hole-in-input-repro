"""Recover the original evaluation pool and retain source-series identities."""
import argparse
import ast
import glob
import json
import os
from pathlib import Path
import types
import numpy as np
import pyarrow as pa

L,H=512,64
DATASETS=['electricity/H','kdd_cup_2018_with_missing/H','restaurant','bitbrains_rnd/5T','bitbrains_fast_storage/5T','hierarchical_sales/D','car_parts_with_missing','temperature_rain_with_missing','jena_weather/H']
BINS=[(0.,.01),(.01,.05),(.05,.15),(.15,.3),(.3,1.01)]


def original_functions(source,data):
    env=dict(np=np,pa=pa,os=os,glob=glob,L=L,H=H,GIFT=str(data))
    code=ast.parse((source/'run_s32_gifteval.py').read_text())
    funcs=[n for n in code.body if isinstance(n,ast.FunctionDef) and n.name in ['read_series','fill','mase']]
    exec(compile(ast.Module(body=funcs,type_ignores=[]),'original_s32','exec'),env)
    s32=types.SimpleNamespace(read_series=env['read_series'],MISSING_DS=DATASETS)
    code=ast.parse((source/'run_s32c_stratified.py').read_text())
    env['s32']=s32
    exec(compile(ast.Module(body=[n for n in code.body if isinstance(n,ast.FunctionDef) and n.name=='collect'],type_ignores=[]),'original_s32c','exec'),env)
    return env


def series_with_ids(data,ds,max_series=250):
    rows=[]
    for path in sorted((data/ds).glob('*.arrow')):
        with pa.memory_map(str(path),'rb') as src:table=pa.ipc.open_stream(src).read_all()
        for rownum,s in enumerate(table.column('target').to_pylist()):
            a=np.asarray(s,dtype=np.float32)
            variants=[a] if a.ndim==1 else [a[i] for i in range(a.shape[0])]
            for vi,v in enumerate(variants):
                if v.size>=L+H:
                    rows.append((np.ascontiguousarray(v,dtype=np.float32),dict(dataset=ds,file=path.name,row=rownum,variate=vi,length=len(v))))
        if len(rows)>=max_series*3:break
    rng=np.random.default_rng(0)
    if len(rows)>max_series:rows=[rows[i] for i in rng.choice(len(rows),max_series,replace=False)]
    return rows


def collect(data,protocol):
    ctx,tgt,ok,src,records=[],[],[],[],[]
    for ds in DATASETS:
        rng=np.random.default_rng(1)
        for a,ident in series_with_ids(data,ds):
            starts=[len(a)-L-H] if protocol=='last' else rng.choice(len(a)-L-H+1,size=min(6,len(a)-L-H+1),replace=False)
            for s0 in np.atleast_1d(starts):
                c,y=a[s0:s0+L],a[s0+L:s0+L+H];m=np.isfinite(y)
                if m.sum()<8 or np.isfinite(c).sum()<16:continue
                ctx.append(c);tgt.append(np.nan_to_num(y));ok.append(m);src.append(ds)
                records.append(dict(ident,start=int(s0),series_id=f'{ds}/{ident["file"]}:r{ident["row"]}:v{ident["variate"]}',source_row_id=f'{ds}/{ident["file"]}:r{ident["row"]}'))
    return (np.stack(ctx),np.stack(tgt),np.stack(ok),np.asarray(src)),records


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    env=original_functions(a.source,a.data);old=json.loads((a.source/'s32c_results.json').read_text());summary={}
    for protocol in ['random','last']:
        original=env['collect'](protocol,6,250)
        got,records=collect(a.data,protocol)
        assert original is not None
        checks=[bool(np.array_equal(x,y,equal_nan=True)) if x.dtype.kind!='U' else bool(np.array_equal(x,y)) for x,y in zip(original,got)]
        assert all(checks),(protocol,checks)
        ctx,tgt,ok,src=got;nf=(~np.isfinite(ctx)).mean(axis=1)
        row=dict(n=len(ctx),nan_mean=float(nf.mean()),frac_gt10pct=float((nf>.1).mean()),matches_original_code=checks,original_report=old['pool'][protocol],bins=[],datasets={},unique_series=len({x['series_id'] for x in records}),unique_source_rows=len({x['source_row_id'] for x in records}))
        for lo,hi in BINS:
            select=(nf>=lo)&(nf<hi)
            row['bins'].append(dict(lo=lo,hi=hi,n=int(select.sum()),datasets=sorted(set(src[select])),unique_series=len({records[i]['series_id'] for i in np.flatnonzero(select)}),unique_source_rows=len({records[i]['source_row_id'] for i in np.flatnonzero(select)})))
        for ds in sorted(set(src)):row['datasets'][str(ds)]=int((src==ds).sum())
        assert row['n']==old['pool'][protocol]['n']
        assert row['nan_mean']==old['pool'][protocol]['nan_mean']
        assert row['frac_gt10pct']==old['pool'][protocol]['frac_gt10pct']
        np.savez_compressed(a.out/f'{protocol}_pool.npz',ctx=ctx,tgt=tgt,ok=ok,src=src,series_id=np.asarray([x['series_id'] for x in records]),source_row_id=np.asarray([x['source_row_id'] for x in records]),start=np.asarray([x['start'] for x in records]),nan_fraction=nf)
        (a.out/f'{protocol}_window_records.json').write_text(json.dumps(records,indent=2)+'\n')
        summary[protocol]=row;print(json.dumps({protocol:row}),flush=True)
    (a.out/'pool_verification.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
