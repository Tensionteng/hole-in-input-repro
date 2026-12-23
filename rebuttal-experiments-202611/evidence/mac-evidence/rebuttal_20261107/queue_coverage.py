import concurrent.futures,json,os,queue,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PY=str(ROOT/'env/bin/python')
(ROOT/'logs').mkdir(exist_ok=True)
def run(ds,gpu,block=None,prepare=False):
    out=ROOT/'all_channels'/ds/('preparation.json' if prepare else f'block{block}.json')
    if out.exists() and json.loads(out.read_text()).get('status') in ['clean_complete','complete']:return
    cmd=[PY,'-u',str(ROOT/'run_coverage.py'),'--dataset',ds]
    cmd+=['--prepare'] if prepare else ['--block',str(block)]
    tag=ds+('_prepare' if prepare else f'_block{block}')
    with (ROOT/'logs'/(tag+'.log')).open('w') as f:
        p=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'),stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f'{tag} failed; see log')
    print('COMPLETE',tag,'gpu',gpu,flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    for f in [pool.submit(run,'electricity',2,prepare=True),pool.submit(run,'traffic',3,prepare=True)]:f.result()
jobs=queue.Queue()
for ds in ['traffic','electricity']:
    for block in range(8):jobs.put((ds,block))
def worker(gpu):
    while True:
        try:ds,block=jobs.get_nowait()
        except queue.Empty:return
        run(ds,gpu,block)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    for f in [pool.submit(worker,gpu) for gpu in range(2,8)]:f.result()
for ds in ['electricity','traffic']:
    out=ROOT/'all_channels'/ds
    result=json.loads((out/'preparation.json').read_text());result['cells']={};result['block_seconds']=[]
    for i in range(8):
        block=json.loads((out/f'block{i}.json').read_text());assert block['status']=='complete'
        assert len(block['cells'])==20
        result['cells'].update(block['cells']);result['block_seconds'].append(block['elapsed_seconds'])
    assert len(result['cells'])==160
    result['status']='complete';(out/'result.json').write_text(json.dumps(result,indent=2))
print('ALL320COMPLETE',flush=True)
