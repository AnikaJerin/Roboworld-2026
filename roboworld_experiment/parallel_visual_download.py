from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests,os,hashlib
root=Path(__file__).resolve().parent
items=[('https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors',root/'spatialforge_v15/assets/dino.safetensors',None),('https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP/resolve/main/open_clip_model.safetensors',root/'.cache/model_weights/mobileclip2_s0.safetensors','ab91a1a0c4330d6b1913e24d5035dfdea15423316aaec649610c6b1c6ddd0e95')]
for url,out,expected in items:
 out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists():continue
 with requests.get(url,headers={'Range':'bytes=0-0','Accept-Encoding':'identity'},stream=True,timeout=(30,60)) as r:
  r.raise_for_status(); assert r.status_code==206 and r.headers.get('Content-Range','').startswith('bytes 0-0/');size=int(r.headers['Content-Range'].split('/')[-1]);direct=r.url
 temp=out.with_suffix(out.suffix+'.ranges');fd=os.open(temp,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,size);chunk=4*1024*1024
 def fetch(start):
  end=min(size-1,start+chunk-1)
  for attempt in range(4):
   with requests.get(direct if attempt<2 else url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(30,120)) as res:
    if res.status_code==206 and res.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/') and len(res.content)==end-start+1:
     os.pwrite(fd,res.content,start);return
  raise RuntimeError(f'Range retrieval failed at {start}')
 try:
  starts=list(range(0,size,chunk))
  with ThreadPoolExecutor(max_workers=8) as pool:
   for i,f in enumerate(as_completed([pool.submit(fetch,s) for s in starts]),1):
    f.result()
    if i%5==0 or i==len(starts):print(out.name,'chunks',i,'/',len(starts),flush=True)
 finally:os.close(fd)
 h=hashlib.sha256()
 with temp.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 if expected and h.hexdigest()!=expected:raise ValueError(f'Checkpoint hash mismatch: {h.hexdigest()}')
 temp.replace(out);print('Ready:',out.name,'bytes:',size,'sha256:',h.hexdigest(),flush=True)
