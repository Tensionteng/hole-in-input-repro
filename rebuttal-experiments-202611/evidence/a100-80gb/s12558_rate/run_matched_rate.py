import argparse,json,pathlib,os,time
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
os.environ.setdefault('HF_HOME',str(pathlib.Path(__file__).resolve().parent/'hf_cache'))
import torch
import run_s5_missing as s5
import run_s8_masktoken as s8
import run_s11_probe as s11
ROOT=pathlib.Path(__file__).resolve().parent
torch.set_num_threads(8);torch.manual_seed(s5.SEED)
s5.DATASETS={'ETTh1':'/path/to/time-series/dataset/ETT-small/ETTh1.csv','weather':'/path/to/time-series/dataset/weather/weather.csv'}
args=argparse.Namespace(device='cuda',windows=300,train_windows=300,out=str(ROOT/'matched_rate_results.json'))
ref=json.loads((ROOT/'original_anchor.json').read_text())
if not pathlib.Path(args.out).exists():
 pipe=s8.load_bolt('cuda');X,starts=s5.load_windows(s5.DATASETS['ETTh1'],300,s5.SEED)
 clean=s8.clean_baseline(pipe,X,starts);anch={'clean_mse':clean['mse']};ok=abs(clean['mse']/ref['clean_mse']-1)<.05
 for mech,p in [('mcar',.3),('mnar_high',.7)]:
  ctx,msk,gt,S,C,nw,_=s8.build_contexts(X,starts,mech,p);ctx[msk]=float('nan');mse,_=s8.mse_windowed(s8.predict_median(pipe,ctx),gt,S,C,nw);rel=mse/clean['mse'];key=f'ETTh1:{mech}:{p}:nan'
  good=abs(rel/ref[key]['rel']-1)<.05;ok=ok and good;anch[key]={'rel':rel,'original_rel':ref[key]['rel'],'ok':good}
 anch['gate']='PASS' if ok else 'FAIL';s5.save_results({'anchor':anch},args.out);print('ANCHOR',anch,flush=True)
 assert ok,anch
 del pipe;torch.cuda.empty_cache()
s8.MASK_MODE='fixed_count'
for ds in ['ETTh1','weather']:s11.run_dataset(args,ds)
x=json.loads(pathlib.Path(args.out).read_text());x['meta']['mask_protocol']='Exactly ceil(p*512) missing per channel: uniform fixed-count random; 24-point random block placements with final new segment truncated; rank-high censoring. Rates 154/512 and 359/512. Original S11 windows/probe/scaling; helper reconstructed from S5 and anchor checked.'
x['meta']['chronos_version']=__import__('importlib.metadata').metadata.version('chronos-forecasting')
s5.save_results(x,args.out)
