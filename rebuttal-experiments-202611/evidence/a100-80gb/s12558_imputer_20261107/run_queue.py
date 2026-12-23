import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
p.add_argument('--gpu',type=int,required=True);p.add_argument('--worker',type=int,required=True)
p.add_argument('--workers',type=int,default=4);a=p.parse_args();root=Path(__file__).resolve().parent
jobs=[(ds,seed) for seed in [20261107,20261108,20261109] for ds in ['ETTh1','ETTm1','weather']][a.worker::a.workers]
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu);env['OMP_NUM_THREADS']='4'
for ds,seed in jobs:
    for model in ['saits','brits','evaluate']:
        status=dict(dataset=ds,seed=seed,model=model,status='running',time=time.time())
        (root/f'worker{a.worker}.status.json').write_text(json.dumps(status)+'\n')
        command=[sys.executable,'-u',str(root/('evaluate.py' if model=='evaluate' else 'train.py')),
                 '--base',str(a.base),'--dataset',ds,'--seed',str(seed)]
        if model!='evaluate':command+=['--model',model]
        with (root/f'{ds}_{model}_s{seed}.log').open('a') as log:
            result=subprocess.run(command,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(status='failed',code=result.returncode)
            (root/f'worker{a.worker}.status.json').write_text(json.dumps(status)+'\n');raise SystemExit(result.returncode)
(root/f'worker{a.worker}.status.json').write_text(json.dumps(dict(status='complete',jobs=jobs,time=time.time()))+'\n')
