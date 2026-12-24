import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parent
sys.path.insert(0,str(a.base/'s45_pretrain/matched_cpt/source/experiments/s25_twofloor'))
import run_s25_twofloor as s25
data_root=Path(os.environ.get('TSLIB','/path/to/time-series/dataset'))
paths={'ETTh1':'ETT-small/ETTh1.csv','ETTm1':'ETT-small/ETTm1.csv','weather':'weather/weather.csv'}
for ds,relative in paths.items():
    out=root/'data'/ds;out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(data_root/relative);columns=[c for c in df if c.lower() not in ['date','unnamed: 0']]
    data=df[columns].to_numpy(np.float32);n,c=data.shape
    assert np.isfinite(data).all()
    train_end,val_end=int(.7*n),int(.8*n)-512
    mu=data[:train_end].mean(0,dtype=np.float64).astype(np.float32)
    sd=data[:train_end].std(0,dtype=np.float64).astype(np.float32);sd=np.where(sd>1e-6,sd,1.)
    meta=dict(dataset=ds,columns=columns,rows=n,channels=c,train_end=train_end,validation_end=val_end,forecast_test_boundary=int(.8*n),
              mu=mu.tolist(),sd=sd.tolist(),data_path=str(data_root/relative),splits={})
    for split,lo,hi,count,mask_seed in [('train',0,train_end-512,2048,731),('validation',train_end,val_end-512,512,947)]:
        rng=np.random.default_rng(20261107+(0 if split=='train' else 1))
        starts=np.sort(rng.choice(np.arange(lo,hi+1),min(count,hi-lo+1),replace=False))
        truth=np.stack([data[s:s+512] for s in starts])
        masks=[];mechanisms=[];rates=[]
        for i,x in enumerate(truth):
            mechanism=s25.MECHS[(i//2)%4];rate=(.3,.7)[i%2]
            masks.append(s25.make_mask(mechanism,rate,i,mask_seed,c,x=x.T).T)
            mechanisms.append(mechanism);rates.append(rate)
        masks=np.stack(masks);standard=(truth-mu)/sd;masked=standard.copy();masked[masks]=np.nan
        np.savez_compressed(out/(split+'.npz'),X=masked,X_ori=standard,mask=masks,starts=starts,
                            mechanism=np.asarray(mechanisms),nominal_rate=np.asarray(rates))
        meta['splits'][split]=dict(windows=len(starts),first_start=int(starts.min()),last_context_end=int(starts.max()+512),
                  actual_missing_rate=float(masks.mean()),mechanism_rate_counts={f'{m}|{r}':int(sum(mm==m and rr==r for mm,rr in zip(mechanisms,rates))) for m in s25.MECHS for r in [.3,.7]})
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(ds,json.dumps(meta['splits']),flush=True)
