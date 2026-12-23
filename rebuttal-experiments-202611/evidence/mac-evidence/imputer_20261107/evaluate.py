"""Apply each frozen final forecaster to identical actual-imputer fills."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
p.add_argument('--dataset',choices=['ETTh1','ETTm1','weather'],required=True)
p.add_argument('--seed',type=int,required=True);a=p.parse_args()
root=Path(__file__).resolve().parent
out=root/'evaluation'/f'{a.dataset}_s{a.seed}';out.mkdir(parents=True,exist_ok=True)
run_lock=(out/'.run.lock').open('a');fcntl.flock(run_lock,fcntl.LOCK_EX)
if (out/'result.json').exists():print('EXISTING_COMPLETE',out,flush=True);raise SystemExit(0)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cpt=a.base/'s12558_native_cpt';sys.path.insert(0,str(cpt))
spec=importlib.util.spec_from_file_location('matched_cpt_evaluate',cpt/'evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
env=ev.helpers(a.base.parent/'Time-Series-Library/dataset');s25=ev.t53.s25
from chronos.chronos_bolt import ChronosBoltModelForForecasting
stock=a.base/'s12558_rate/hf_cache/hub/models--amazon--chronos-bolt-base/snapshots/5d9f166d69f47aef3401367a7b842e78fe97b121'
data,starts=env['load'](a.dataset,150);c=data.shape[1]
_,clean,_,target=s25.build_eval_batch(data,starts,'clean',0.,64)
meta=json.loads((root/'data'/a.dataset/'metadata.json').read_text());sd=np.asarray(meta['sd'],np.float32)
sdrows=np.tile(sd,len(starts))[:,None]
arrays={};results={};began=time.monotonic()
for arm in ['stock_native','stock_plain','published_Q50','matched_native','matched_dual']:
    model=ChronosBoltModelForForecasting.from_pretrained(stock,local_files_only=True,torch_dtype=torch.float32)
    iface='dual' if arm in ['published_Q50','matched_dual'] else 'native'
    if arm=='published_Q50':
        model.load_state_dict(torch.load(a.base/'s12558_gift/weights/bolt/arm_Q50_base.pt',map_location='cpu',weights_only=True))
    elif arm.startswith('matched'):
        trained=torch.load(cpt/'runs'/f'{arm.removeprefix("matched_")}_s20260826/cpt.pt',map_location='cpu',weights_only=True)
        model.load_state_dict({k:.5*v+.5*trained[k] for k,v in model.state_dict().items()});del trained
    model=model.to('cuda').eval().requires_grad_(False)
    def predict(x,obs):return env['median_fwd'](model,x,obs,iface,batch=256)
    prediction=predict(clean,np.ones_like(clean));clean_mse=((prediction-target)**2).mean(1)
    arrays[arm+'|clean|mse']=clean_mse
    arm_results={}
    for mechanism in s25.MECHS:
        for rate in [.3,.7]:
            context,linear,mask,y=s25.build_eval_batch(data,starts,mechanism,rate,64,fill='linear')
            fills={'linear':linear,'oracle':context}
            for imputer in ['saits','brits']:
                saved=np.load(root/'imputers'/f'{a.dataset}_{imputer}_s{a.seed}'/f'{mechanism}_{rate:g}.npz')
                assert np.array_equal(saved['starts'],starts)
                fills[imputer]=saved['filled']
            for name,filled in fills.items():
                assert np.array_equal(filled[~mask],context[~mask]),name
                obs=np.ones_like(filled) if arm=='stock_plain' else (~mask).astype(np.float32)
                prediction=predict(filled,obs);mse=((prediction-y)**2).mean(1);mae=np.abs(prediction-y).mean(1)
                key=f'{mechanism}|{rate:g}|{name}';arrays[arm+'|'+key+'|mse']=mse;arrays[arm+'|'+key+'|mae']=mae
                reconstruction=(((filled-context)/sdrows)**2*mask).sum()/mask.sum()
                ratios=mse[clean_mse>1e-12]/clean_mse[clean_mse>1e-12]
                arm_results[key]=dict(mean_mse=float(mse.mean()),median_mse=float(np.median(mse)),mean_mae=float(mae.mean()),
                    median_own_clean_ratio=float(np.median(ratios)),masked_standardized_mse=float(reconstruction),actual_missing_rate=float(mask.mean()))
            # NaN is a native-path reference; dual uses zero-content declaration.
            declared=context.copy();declared[mask]=np.nan if iface=='native' else 0.
            prediction=predict(declared,(~mask).astype(np.float32));mse=((prediction-y)**2).mean(1);mae=np.abs(prediction-y).mean(1)
            key=f'{mechanism}|{rate:g}|nan';arrays[arm+'|'+key+'|mse']=mse;arrays[arm+'|'+key+'|mae']=mae
            arm_results[key]=dict(mean_mse=float(mse.mean()),median_mse=float(np.median(mse)),mean_mae=float(mae.mean()),
                masked_standardized_mse=None,actual_missing_rate=float(mask.mean()),convention='native NaN' if iface=='native' else 'dual zero-content declaration')
    results[arm]=arm_results
    np.savez_compressed(out/(arm+'.npz'),**{k:v for k,v in arrays.items() if k.startswith(arm+'|')},starts=starts,channels=np.arange(c))
    del model;torch.cuda.empty_cache();print('FORECAST_COMPLETE',a.dataset,a.seed,arm,flush=True)
(out/'result.json').write_text(json.dumps(dict(dataset=a.dataset,seed=a.seed,channels=c,windows=len(starts),
                            models=results,elapsed_seconds=time.monotonic()-began),indent=2)+'\n')
print('EVALUATION_COMPLETE',a.dataset,a.seed,flush=True)
