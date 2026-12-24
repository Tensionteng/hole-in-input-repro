"""Minimal S11 helper reconstruction from released S5; original S8 was absent.
Same window/seed/channel ordering and native Bolt median prediction; no training.
The original S11 forecast anchor is checked before fixed-count masks are enabled.
"""
import numpy as np
import torch
import run_s5_missing as s5
PATCH,NPATCH,NLAYERS=16,32,12
MASK_MODE='original'
def load_bolt(device):
 from chronos import BaseChronosPipeline
 pipe=BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-base',device_map=device,torch_dtype=torch.float32)
 pipe.model.eval()
 return pipe
@torch.no_grad()
def predict_median(pipe,ctx,batch=512):
 out=[]
 for i in range(0,len(ctx),batch):
  q=pipe.predict(torch.from_numpy(ctx[i:i+batch]).to(pipe.model.device),prediction_length=s5.H)
  out.append(q[:,4,:].float().cpu().numpy())
 return np.concatenate(out)
def fixed_mask(mech,rate,wi,ms,C,x):
 k=int(np.ceil(rate*s5.L))
 if mech=='mnar_high': return s5.make_mask(mech,rate,wi,ms,C,x=x)
 rng=np.random.default_rng(np.random.SeedSequence([s5.SEED,wi,ms,int(round(rate*100)),0 if mech=='mcar' else 1]))
 m=np.zeros((C,s5.L),bool)
 if mech=='mcar':
  keys=rng.random((C,s5.L));order=np.argsort(keys,axis=1,kind='stable');np.put_along_axis(m,order[:,:k],True,axis=1)
 else:
  for c in range(C):
   while m[c].sum()<k:
    start=int(rng.integers(0,s5.L-s5.BLOCK+1));new=np.arange(start,start+s5.BLOCK);new=new[~m[c,new]]
    remaining=k-int(m[c].sum());m[c,new[:remaining]]=True
 assert np.all(m.sum(1)==k)
 return m
def build_contexts(X,starts,mech,p):
 C=X.shape[1];ns=1 if mech in ('clean','mnar_high','mnar_extreme') else 2
 ctxs=[];masks=[];gts=[]
 for wi,st in enumerate(starts):
  x=X[st:st+s5.L].T.copy();y=X[st+s5.L:st+s5.L+s5.H].T.copy()
  for ms in range(ns):
   if mech=='clean':m=np.zeros_like(x,dtype=bool)
   elif MASK_MODE=='original':m=s5.make_mask(mech,p,wi,ms,C,x=x)
   else:m=fixed_mask(mech,p,wi,ms,C,x)
   ctxs.append(x);masks.append(m);gts.append(y)
 S=len(ctxs)
 return np.stack(ctxs).reshape(S*C,s5.L).astype(np.float32),np.stack(masks).reshape(S*C,s5.L),np.stack(gts),S,C,len(starts),ns
def mse_windowed(pred,gt,S,C,nw):
 errs=(pred.reshape(S,C,s5.H).astype(np.float64)-gt.astype(np.float64))**2
 w=errs.mean((1,2)).reshape(nw,-1).mean(1)
 return float(w.mean()),w.tolist()
def clean_baseline(pipe,X,starts):
 ctx,_,gt,S,C,nw,_=build_contexts(X,starts,'clean',0)
 mse,win=mse_windowed(predict_median(pipe,ctx),gt,S,C,nw)
 return {'mse':mse,'mse_per_window':win}
