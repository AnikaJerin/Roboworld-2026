from pathlib import Path
import requests,hashlib,json,os
root=Path(__file__).resolve().parent
spec=[('https://huggingface.co/facebook/dinov2-small/resolve/main/config.json',root/'spatialforge_v15/assets/dino_config.json',None),('https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors',root/'spatialforge_v15/assets/dino.safetensors',None),('https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP/resolve/main/open_clip_model.safetensors',root/'.cache/model_weights/mobileclip2_s0.safetensors','ab91a1a0c4330d6b1913e24d5035dfdea15423316aaec649610c6b1c6ddd0e95')]
for url,dest,expected in spec:
 dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(dest.suffix+'.part');h=hashlib.sha256()
 if dest.exists():
  h=hashlib.sha256(dest.read_bytes());print('Existing',dest,h.hexdigest(),flush=True)
  if expected and h.hexdigest()!=expected:raise ValueError('Existing hash mismatch')
  continue
 with requests.get(url,stream=True,timeout=(30,120)) as response:
  response.raise_for_status()
  with tmp.open('wb') as out:
   for block in response.iter_content(1024*1024):
    if block:out.write(block);h.update(block)
 if expected and h.hexdigest()!=expected:raise ValueError('Downloaded checkpoint hash mismatch; partial file preserved')
 tmp.replace(dest);print('Downloaded',dest.name,'bytes',dest.stat().st_size,'SHA256',h.hexdigest(),flush=True)
