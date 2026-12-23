"""Numerical replay using original interface functions and fixed released weights."""
import argparse,ast,json,time,types,importlib.util
from pathlib import Path
import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(4)
H=64
FILLS=['nan','linear','zero','ffill']
BINS=[(0.,.01),(.01,.05),(.05,.15),(.15,.3),(.3,1.01)]


def extract(path,names,env):
    tree=ast.parse(path.read_text());nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    assert len(nodes)==len(names),(path,names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)


def wrappers(source):
    env=dict(np=np,torch=torch,H=H)
    extract(source/'run_s32_gifteval.py',['fill','mase'],env)
    extract(source/'run_s27_interface.py',['encode_iface'],env)
    env['s27']=types.SimpleNamespace(encode_iface=env['encode_iface'])
    extract(source/'train_s45.py',['quantiles_fwd'],env)
    env['t45']=types.SimpleNamespace(quantiles_fwd=env['quantiles_fwd'])
    extract(source/'eval_s45.py',['median_fwd'],env)
    extract(source/'run_s30_crossmodel.py',['Bolt'],env)
    return env


def mix_check(stock,cpt_path,mix_path):
    cpt=torch.load(cpt_path,map_location='cpu',weights_only=True);mix=torch.load(mix_path,map_location='cpu',weights_only=True)
    assert set(stock)==set(cpt)==set(mix)
    maxdiff=0.;exact=0
    for k,v in stock.items():
        expected=.5*cpt[k]+.5*v
        maxdiff=max(maxdiff,float((expected-mix[k]).abs().max()))
        exact+=int(torch.equal(expected,mix[k]))
    del cpt,mix
    return dict(tensors=len(stock),exact_tensors=exact,max_abs_difference=maxdiff)


def load_model(family,arm,a,env):
    if family=='bolt':
        from chronos.chronos_bolt import ChronosBoltModelForForecasting
        model=ChronosBoltModelForForecasting.from_pretrained(a.stock_bolt,torch_dtype=torch.float32)
        mix=None
        if arm=='primary':mix=mix_check(model.state_dict(),a.root/'weights/bolt/arm_P8_base.pt',a.root/'weights/bolt/arm_Q50_base.pt')
        if arm!='stock':
            suffix='' if arm=='primary' else '_s'+arm
            ck=a.root/f'weights/bolt/arm_Q50_base{suffix}.pt'
            model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
        model=model.to(a.device).eval();model.requires_grad_(False)
        if arm=='stock':
            bolt=env['Bolt'].__new__(env['Bolt']);bolt.m=model;bolt.dev=a.device
            def predict(ctx,miss,how):return bolt.fc(ctx,miss,'nan' if how=='nan' else 'plain',batch=256)
        else:
            def predict(ctx,miss,how):
                obs=(~miss).astype(np.float32);content=np.nan_to_num(ctx).astype(np.float32) if how=='nan' else ctx.astype(np.float32)
                return env['median_fwd'](model,content,obs,'dual',batch=256)
        return model,predict,mix
    if family=='m2':
        spec=importlib.util.spec_from_file_location('m2_iface',a.root/'source/m2_iface.py');m2=importlib.util.module_from_spec(spec);spec.loader.exec_module(m2)
        m2.CKPT=str(a.root/'stock_m2')
        model=m2.load_stock('cpu');mix=None
        if arm=='primary':mix=mix_check(model.module.state_dict(),a.root/'weights/m2/arm_CPT.pt',a.root/'weights/m2/arm_W50.pt')
        if arm!='stock':
            suffix='' if arm=='primary' else '_s'+arm
            model.module.load_state_dict(torch.load(a.root/f'weights/m2/arm_W50{suffix}.pt',map_location='cpu',weights_only=True))
        model=model.to(a.device).eval();model.requires_grad_(False)
        def predict(ctx,miss,how):
            content,obs=m2.conv_ctx(ctx,miss,'plain' if arm=='stock' and how!='nan' else 'nan')
            return m2.median_fwd(model,content,obs,horizon=64,batch=512)
        return model,predict,mix
    spec=importlib.util.spec_from_file_location('c2_iface',a.root/'source/c2_iface.py');c2=importlib.util.module_from_spec(spec);spec.loader.exec_module(c2)
    c2.C2_PATH=str(a.root/'stock_c2')
    model=c2.load_stock('cpu');mix=None
    if arm=='primary':mix=mix_check(model.state_dict(),a.root/'weights/c2/arm_CPT.pt',a.root/'weights/c2/arm_W50.pt')
    if arm!='stock':
        suffix='' if arm=='primary' else '_s'+arm
        ck=a.root/f'weights/c2/arm_W50{suffix}.pt';model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    model=model.to(a.device).eval();model.requires_grad_(False)
    def predict(ctx,miss,how):
        if arm=='stock':
            cx,obs=c2.conv_ctx(ctx,miss,'nan' if how=='nan' else 'plain','native');iface='native'
        else:
            cx=np.nan_to_num(ctx).astype(np.float32) if how=='nan' else ctx.astype(np.float32);obs=(~miss).astype(np.float32);iface='dual'
        return c2.median_fwd(model,cx,obs,iface,horizon=64,batch=256)
    return model,predict,mix


def expected_rows(source,family,arm,protocol):
    if arm not in ['stock','primary']:return {}
    d=json.loads((source/'s32c_results.json').read_text())
    if family=='bolt':prefix='bolt-base' if arm=='stock' else 'q50base'
    elif arm=='stock':prefix='chronos2' if family=='c2' else 'moirai2'
    else:
        if protocol!='random':return {}
        d=json.loads((source/'s64_gift_report.json').read_text())
        return {v['bin']:v['retrofit_by_fill'] for v in d['families']['chronos2' if family=='c2' else 'moirai2']}
    return {k.rsplit('|',1)[1]:v['median_by_fill'] for k,v in d['bins'].items() if k.startswith(prefix+'|'+protocol+'|')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--stock-bolt',required=True);p.add_argument('--family',choices=['bolt','c2','m2'],required=True);p.add_argument('--arm',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--allow-tf32',action='store_true');a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=a.allow_tf32
    torch.backends.cudnn.allow_tf32=a.allow_tf32
    out=a.root/('forecasts_tf32' if a.allow_tf32 else 'forecasts')/f'{a.family}_{a.arm}';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():print('EXISTING',str(out));return
    env=wrappers(a.root/'source');torch.manual_seed(20260824);np.random.seed(20260824)
    started=time.monotonic();model,predict,mix=load_model(a.family,a.arm,a,env)
    result=dict(family=a.family,arm=a.arm,precision='float32; TF32 '+('enabled' if a.allow_tf32 else 'disabled'),torch=torch.__version__,device=torch.cuda.get_device_name(),batch=512 if a.family=='m2' else 256,mix_check=mix,pools={})
    for protocol in ['random','last']:
        z=np.load(a.root/f'pool/{protocol}_pool.npz');ctx,tgt,ok=z['ctx'],z['tgt'],z['ok'];nf=z['nan_fraction'];scores={};elapsed={}
        for how in FILLS:
            filled,miss=env['fill'](ctx,how);start=time.monotonic()
            pred=predict(ctx.astype(np.float32) if how=='nan' else filled,miss,how)
            assert pred.shape==tgt.shape and np.isfinite(pred).all(),(a.family,a.arm,protocol,how)
            elapsed[how]=time.monotonic()-start;scores[how]=env['mase'](pred,tgt,ok,ctx)
            np.save(out/f'{protocol}_{how}_pred.npy',pred)
            print(a.family,a.arm,protocol,how,'seconds',round(elapsed[how],3),flush=True)
        np.savez_compressed(out/f'{protocol}_scores.npz',**scores)
        expected=expected_rows(a.root/'source',a.family,a.arm,protocol);rows=[];anchors=[]
        for lo,hi in BINS:
            sel=(nf>=lo)&(nf<hi);key=f'{lo:.2f}-{hi:.2f}';med={h:float(np.nanmedian(scores[h][sel])) for h in FILLS};rows.append(dict(bin=key,n=int(sel.sum()),median_by_fill=med))
            if key in expected:
                for how in FILLS:
                    e=expected[key][how];v=med[how];anchors.append(dict(bin=key,fill=how,expected=e,actual=v,relative_difference=abs(v-e)/max(abs(e),1e-12)))
        result['pools'][protocol]=dict(n=len(ctx),seconds_by_fill=elapsed,bins=rows,anchors=anchors,max_anchor_relative_difference=max([x['relative_difference'] for x in anchors],default=None))
    result['elapsed_seconds']=time.monotonic()-started
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',a.family,a.arm,json.dumps({k:v['max_anchor_relative_difference'] for k,v in result['pools'].items()}),flush=True)

if __name__=='__main__':main()
