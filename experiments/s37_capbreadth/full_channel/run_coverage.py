"""S37 frozen adapters, original 300 windows, untruncated channel coverage."""
import argparse,fcntl,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from chronos import BaseChronosPipeline
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import run_s25_twofloor as s25
import run_s27_interface as s27
import run_s35_breadth as s35

ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['electricity','traffic']);ap.add_argument('--anchor',action='store_true');ap.add_argument('--prepare',action='store_true');ap.add_argument('--block',type=int,choices=range(8));opt=ap.parse_args()
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
np.random.seed(s25.SEED);torch.manual_seed(s25.SEED)
s35.TSLIB='/path/to/time-series/dataset'
ds=opt.dataset;out=ROOT/('anchors' if opt.anchor else 'all_channels')/ds;out.mkdir(parents=True,exist_ok=True)
if opt.block is not None:
    claim=(out/f'block{opt.block}.lock').open('a')
    fcntl.flock(claim,fcntl.LOCK_EX)
    previous=out/f'block{opt.block}.json'
    if previous.exists() and json.loads(previous.read_text()).get('status')=='complete':
        print('ALREADY COMPLETE',ds,opt.block,flush=True);sys.exit(0)
class LocalBolt(s25.Bolt):
    def __init__(self):
        self.pipe=BaseChronosPipeline.from_pretrained(str(ROOT/'stock'),device_map='cuda:0',torch_dtype=torch.float32)
        self.device='cuda:0';self.model=self.pipe.inner_model if hasattr(self.pipe,'inner_model') else self.pipe.model
        self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)
bolt=LocalBolt();base_sd=s27.save_proj(bolt)
adapters={i:torch.load(ROOT/'adapters'/f'proj_{i}.pt',map_location='cuda:0',weights_only=True) for i in s27.INTERFACES}
for sd in adapters.values():s27.load_proj(bolt,sd)
s27.load_proj(bolt,base_sd)
if not opt.anchor:s35.DATASETS[ds]=(s35.DATASETS[ds][0],None)
X,starts=s35.load(ds,300)
channel_ids=np.arange(X.shape[1])
if opt.anchor:
    full_channels=321 if ds=='electricity' else 862
    channel_ids=np.sort(np.random.default_rng(s25.SEED).choice(full_channels,24,replace=False))
_,cl,_,truth=s35.build(X,starts,'clean',0.)
keep=s35.finite(cl)&s35.finite(truth)&(cl.std(axis=1)>1e-8)
window_id=np.repeat(np.arange(len(starts)),X.shape[1]);channel_id=np.tile(channel_ids,len(starts))
if not (out/'ids.npz').exists():np.savez(out/'ids.npz',window_id=window_id,channel_id=channel_id,starts=starts,keep=keep)
cl,truth=cl[keep],truth[keep]
started=time.perf_counter()
base_file=out/'base_mse.npy'
if base_file.exists():base=np.load(base_file)
else:
    base=((bolt.median_np(cl)-truth)**2).mean(1);np.save(base_file,base)
ok=base>1e-12
if not (out/'eligible.npy').exists():np.save(out/'eligible.npy',ok)
own={}
for iface in s27.INTERFACES:
    f=out/f'own_clean_{iface}.npy'
    if f.exists():own[iface]=np.load(f)
    else:
        s27.load_proj(bolt,adapters[iface])
        own[iface]=((s27.median_iface_np(bolt,cl,np.ones_like(cl),iface)-truth)**2).mean(1)
        np.save(f,own[iface])
    print('clean',ds,iface,float(np.median(own[iface][ok]/base[ok])),flush=True)
result=dict(dataset=ds,scope='original24_anchor' if opt.anchor else 'all_channels',
    n_windows=len(starts),channels=X.shape[1],raw_series=len(keep),finite_variable_series=int(keep.sum()),
    eligible_series=int(ok.sum()),seed=s25.SEED,ifaces=list(s27.INTERFACES),cells={},
    clean_own={i:float(np.median(own[i][ok]/base[ok])) for i in s27.INTERFACES},
    environment=dict(host=os.uname().nodename,torch=torch.__version__,gpu=torch.cuda.get_device_name(0)))
if opt.prepare:
    result['status']='clean_complete';result['elapsed_seconds']=time.perf_counter()-started
    (out/'preparation.json').write_text(json.dumps(result,indent=2));print('PREPARED',ds,result['elapsed_seconds'],flush=True);sys.exit(0)
result_path=out/(f'block{opt.block}.json' if opt.block is not None else 'result.json')
config=[('block',.7)] if opt.anchor else [(m,r) for m in s27.MECHS for r in s27.RATES]
if opt.block is not None:config=[config[opt.block]]
ifaces=['dual'] if opt.anchor else s27.INTERFACES
alphas=[1.] if opt.anchor else s27.ALPHAS
for mech,rate in config:
    clean,lin,mask,gt=s35.build(X,starts,mech,rate)
    clean,lin,mask,gt=clean[keep],lin[keep],mask[keep],gt[keep]
    obs=(~mask).astype(np.float32)
    for iface in ifaces:
        s27.load_proj(bolt,adapters[iface])
        for alpha in alphas:
            tag=f'{mech}_{rate}_{alpha}_{iface}'
            file=out/(tag+'_mse.npy')
            tick=time.perf_counter()
            if file.exists():mse=np.load(file)
            else:
                ctx=s27.blend_fill(clean,lin,mask,alpha)
                pred=s27.median_iface_np(bolt,ctx,obs,iface)
                mse=((pred-gt)**2).mean(1);np.save(file,mse)
                del ctx,pred
            r=mse[ok]/base[ok];ro=mse[ok]/np.maximum(own[iface][ok],1e-12)
            rec=dict(median=float(np.median(r)),mean=float(r.mean()),q95=float(np.quantile(r,.95)),
                median_own=float(np.median(ro)),mean_own=float(ro.mean()),mean_mse=float(mse[ok].mean()),
                mask_fraction=float(mask.mean()),seconds=time.perf_counter()-tick)
            result['cells'][f'{ds}|{mech}|{rate}|{alpha}|{iface}']=rec
            result['elapsed_seconds']=time.perf_counter()-started
            result_path.write_text(json.dumps(result,indent=2))
            print('cell',ds,tag,rec['median_own'],rec['seconds'],flush=True)
    del clean,lin,mask,gt,obs
if opt.anchor:
    reference=json.loads((ROOT/f'own_held_{"b" if ds=="electricity" else "c"}.json').read_text())
    key=f'{ds}|block|0.7|1.0|dual';expected=reference['sweep'][key]
    actual=result['cells'][key]
    differences={k:actual[k]-expected[k] for k in ['median','mean','q95','median_own','mean_own']}
    result['anchor']=dict(expected=expected,differences=differences,
        passed=all(abs(differences[k])<=5e-4*max(1.,abs(expected[k])) for k in differences))
    if not result['anchor']['passed']:
        result_path.write_text(json.dumps(result,indent=2));raise RuntimeError(result['anchor'])
result['status']='complete';result['elapsed_seconds']=time.perf_counter()-started
result_path.write_text(json.dumps(result,indent=2))
print('COMPLETE',ds,result['elapsed_seconds'],flush=True)
