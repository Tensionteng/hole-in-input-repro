import argparse,concurrent.futures,json,subprocess,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args();m=json.loads(a.manifest.read_text())
def download_one(f):
 dest=a.out/f['path'];dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists() and dest.stat().st_size==f['size']:return f['path']+' existing'
 prefix='datasets/' if m.get('repo_type','dataset')=='dataset' else ''
 url=f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/{prefix}{m['repo']}/resolve/{m['revision']}/{f['path']}"
 tmp=dest.with_suffix(dest.suffix+'.part')
 if not tmp.exists() or tmp.stat().st_size!=f['size']:
  result=subprocess.run(['curl','--silent','--show-error','--location','--fail',
                         '--connect-timeout','15','--speed-limit','262144','--speed-time','30',
                         '--max-time','600','--continue-at','-','--output',str(tmp),url],
                        stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
  if result.returncode==33 and tmp.exists():
   tmp.unlink()  # This server did not support the resume; retry the temporary download.
  if result.returncode:
   raise RuntimeError(f'curl exit {result.returncode}: {result.stderr[-200:]}')
 assert tmp.stat().st_size==f['size'],f['path']
 tmp.replace(dest);return f['path']+' complete'
def get(f):
 for attempt in range(5):
  try:return download_one(f)
  except Exception as e:
   print('retry', f['path'], attempt+1, type(e).__name__, flush=True)
   if attempt==4:raise
   time.sleep(2**attempt)
with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
 for fut in concurrent.futures.as_completed([ex.submit(get,f) for f in m['files']]):print(fut.result(),flush=True)
print('COMPLETE',len(m['files']),sum((a.out/f['path']).stat().st_size for f in m['files']),flush=True)
