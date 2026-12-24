"""Continue the eight existing workers on their owned GPUs without restarting them."""
import concurrent.futures,json,os,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PY=str(ROOT/'env/bin/python')
ASSIGNMENTS=[
    (0,3258319,'electricity',6,'traffic',6),
    (1,3258475,'electricity',7,'traffic',7),
    (2,3256619,'traffic',0,'electricity',0),
    (3,3256621,'traffic',1,'electricity',1),
    (4,3256622,'traffic',2,'electricity',2),
    (5,3256624,'traffic',3,'electricity',3),
    (6,3256627,'traffic',4,'electricity',4),
    (7,3256626,'traffic',5,'electricity',5),
]


def read_status(ds,block):
    path=ROOT/'all_channels'/ds/f'block{block}.json'
    try:return json.loads(path.read_text()).get('status')
    except (FileNotFoundError,json.JSONDecodeError):return None


def alive(pid):
    try:
        state=Path(f'/proc/{pid}/stat').read_text().split()[2]
        return state!='Z'
    except FileNotFoundError:return False


def continue_worker(args):
    gpu,pid,first_ds,first_block,next_ds,next_block=args
    while alive(pid):time.sleep(3)
    if read_status(first_ds,first_block)!='complete':
        raise RuntimeError(f'original worker {pid} ended without complete block')
    # Verify the just-released GPU immediately before the new child is created.
    active=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if active:raise RuntimeError(f'GPU {gpu} has unexpected active process: {active}')
    print('VERIFIED_IDLE',gpu,'after',first_ds,first_block,flush=True)
    log=ROOT/'logs'/f'{next_ds}_block{next_block}.log'
    with log.open('w') as handle:
        child=subprocess.run([PY,'-u',str(ROOT/'run_coverage.py'),'--dataset',next_ds,'--block',str(next_block)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'),stdout=handle,stderr=subprocess.STDOUT)
    if child.returncode or read_status(next_ds,next_block)!='complete':
        raise RuntimeError(f'{next_ds} block {next_block} failed on GPU {gpu}')
    print('COMPLETE',next_ds,next_block,'gpu',gpu,flush=True)


with concurrent.futures.ThreadPoolExecutor(8) as pool:
    for future in [pool.submit(continue_worker,args) for args in ASSIGNMENTS]:future.result()
for ds in ['electricity','traffic']:
    out=ROOT/'all_channels'/ds
    result=json.loads((out/'preparation.json').read_text());result['cells']={};result['block_seconds']=[]
    for block in range(8):
        row=json.loads((out/f'block{block}.json').read_text())
        assert row['status']=='complete' and len(row['cells'])==20
        result['cells'].update(row['cells']);result['block_seconds'].append(row['elapsed_seconds'])
    assert len(result['cells'])==160
    result['status']='complete';(out/'result.json').write_text(json.dumps(result,indent=2))
print('ALL320COMPLETE',flush=True)
