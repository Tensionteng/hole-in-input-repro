import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
p.add_argument('--dataset',choices=['ETTh1','ETTm1','weather'],required=True)
p.add_argument('--model',choices=['saits','brits'],required=True);p.add_argument('--seed',type=int,required=True)
a=p.parse_args();root=Path(__file__).resolve().parent
out=root/'imputers'/f'{a.dataset}_{a.model}_s{a.seed}';out.mkdir(parents=True,exist_ok=True)
run_lock=(out/'.run.lock').open('a');fcntl.flock(run_lock,fcntl.LOCK_EX)
if (out/'result.json').exists():print('EXISTING_COMPLETE',out,flush=True);raise SystemExit(0)
torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
sys.path.insert(0,str(a.base/'s45_pretrain/matched_cpt'))
import evaluate as ev
env=ev.helpers(Path(os.environ.get('TSLIB','/path/to/time-series/dataset')));s25=ev.t53.s25
from pypots.imputation import SAITS,BRITS
from pypots.optim import Adam
meta=json.loads((root/'data'/a.dataset/'metadata.json').read_text());c=meta['channels']
train=dict(np.load(root/'data'/a.dataset/'train.npz'));val=dict(np.load(root/'data'/a.dataset/'validation.npz'))
common=dict(n_steps=512,n_features=c,batch_size=64,epochs=30,patience=5,
            optimizer=Adam(lr=.001),num_workers=0,device='cuda',saving_path=None,verbose=True)
model=SAITS(n_layers=2,d_model=256,n_heads=4,d_k=64,d_v=64,d_ffn=256,dropout=.1,**common) if a.model=='saits' else BRITS(rnn_hidden_size=256,**common)
started=time.monotonic();model.fit({'X':train['X']},{'X':val['X'],'X_ori':val['X_ori']})
train_seconds=time.monotonic()-started
torch.save(model.model.state_dict(),out/'weights.pt')
mu=np.asarray(meta['mu'],np.float32);sd=np.asarray(meta['sd'],np.float32)
data,starts=env['load'](a.dataset,150)
assert data.shape[1]==c
cells={}
for mechanism in s25.MECHS:
    for rate in [.3,.7]:
        clean,linear,mask,target=s25.build_eval_batch(data,starts,mechanism,rate,64,fill='linear')
        samples=((clean.reshape(len(starts),c,512).transpose(0,2,1)-mu)/sd).astype(np.float32)
        masked=samples.copy();masked[mask.reshape(len(starts),c,512).transpose(0,2,1)]=np.nan
        filled=model.predict({'X':masked})['imputation']
        filled=(filled*sd+mu).transpose(0,2,1).reshape(-1,512).astype(np.float32)
        assert np.isfinite(filled).all()
        observed_discrepancy=float(np.max(np.abs(filled[~mask]-clean[~mask])))
        filled[~mask]=clean[~mask]
        scaled=((filled-clean)/np.tile(sd,len(starts))[:,None])**2
        count=mask.sum(1)
        imp_row=np.divide((scaled*mask).sum(1),count,out=np.zeros(len(mask)),where=count>0)
        key=f'{mechanism}_{rate:g}'
        np.savez_compressed(out/(key+'.npz'),filled=filled,masked_mse=imp_row,
                            missing_count=count,starts=starts,actual_missing_fraction=mask.mean(1))
        cells[key]=dict(masked_standardized_mse=float((scaled*mask).sum()/mask.sum()),
                       actual_missing_fraction=float(mask.mean()),observed_discrepancy_before_copy=observed_discrepancy,
                       rows=len(mask),windows=len(starts))
        print('FILL_COMPLETE',a.dataset,a.model,a.seed,key,cells[key]['masked_standardized_mse'],flush=True)
result=dict(dataset=a.dataset,model=a.model,seed=a.seed,train_seconds=train_seconds,
            elapsed_seconds=time.monotonic()-started,best_loss=float(model.best_loss),
            architecture={k:v for k,v in common.items() if k!='optimizer'},
            pypots=importlib.metadata.version('pypots'),torch=torch.__version__,numpy=np.__version__,cells=cells)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('TRAIN_AND_FILL_COMPLETE',a.dataset,a.model,a.seed,train_seconds,flush=True)
