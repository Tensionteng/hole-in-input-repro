import argparse,concurrent.futures,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();m=json.loads(a.manifest.read_text())
def get(f):
 dest=a.out/f['path'];dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists() and dest.stat().st_size==f['size']:return f['path']+' existing'
 prefix='datasets/' if m.get('repo_type','dataset')=='dataset' else ''
 url=f"https://huggingface.co/{prefix}{m['repo']}/resolve/{m['revision']}/{f['path']}"
 tmp=dest.with_suffix(dest.suffix+'.part')
 with urllib.request.urlopen(url,timeout=60) as res,tmp.open('wb') as out:
  while chunk:=res.read(4*1024*1024):out.write(chunk)
 assert tmp.stat().st_size==f['size'],f['path']
 tmp.replace(dest);return f['path']+' complete'
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for fut in concurrent.futures.as_completed([ex.submit(get,f) for f in m['files']]):print(fut.result(),flush=True)
print('COMPLETE',len(m['files']),sum((a.out/f['path']).stat().st_size for f in m['files']),flush=True)
