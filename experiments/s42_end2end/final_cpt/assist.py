"""Run the five still-unstarted dataset/seed jobs on available capacity."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent;base=root.parent.parent
jobs=[('ETTm1',20261108,0),('weather',20261108,3),('ETTh1',20261109,5),('ETTm1',20261109,6),('weather',20261109,7)]
def worker(job):
    ds,seed,gpu=job;env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['OMP_NUM_THREADS']='4'
    for model in ['saits','brits','evaluate']:
        status=dict(dataset=ds,seed=seed,gpu=gpu,model=model,status='running',time=time.time())
        (root/f'assist_{ds}_{seed}.status.json').write_text(json.dumps(status)+'\n')
        command=[sys.executable,'-u',str(root/('evaluate.py' if model=='evaluate' else 'train.py')),'--base',str(base),'--dataset',ds,'--seed',str(seed)]
        if model!='evaluate':command+=['--model',model]
        with (root/f'{ds}_{model}_s{seed}.assist.log').open('a') as log:result=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(status='failed',code=result.returncode);(root/f'assist_{ds}_{seed}.status.json').write_text(json.dumps(status)+'\n')
            raise RuntimeError(status)
    (root/f'assist_{ds}_{seed}.status.json').write_text(json.dumps(dict(status='complete',dataset=ds,seed=seed,gpu=gpu,time=time.time()))+'\n')
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(worker,jobs))
