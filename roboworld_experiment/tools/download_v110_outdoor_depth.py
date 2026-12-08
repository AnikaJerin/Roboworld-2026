"""Download and fingerprint the public outdoor metric-depth checkpoint."""
import hashlib,json
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'.cache/model_weights/depth-outdoor-small';DEST.mkdir(exist_ok=True)
REPO='depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf'
if (DEST/'provenance.json').exists():
 print('Outdoor depth model already downloaded');raise SystemExit
metadata=requests.get('https://huggingface.co/api/models/'+REPO+'?blobs=true',timeout=20);metadata.raise_for_status();metadata=metadata.json();revision=metadata['sha'];siblings={s['rfilename']:s for s in metadata['siblings']};files={}
for name in ['config.json','preprocessor_config.json','model.safetensors']:
 path=DEST/name
 response=requests.get('https://huggingface.co/'+REPO+'/resolve/'+revision+'/'+name,stream=True,timeout=(20,60));response.raise_for_status();temp=path.with_suffix(path.suffix+'.partial');digest=hashlib.sha256();size=0
 with temp.open('wb') as f:
  for chunk in response.iter_content(1024*1024):
   if chunk:f.write(chunk);digest.update(chunk);size+=len(chunk)
 expected=siblings[name].get('lfs',{}).get('sha256')
 assert not expected or digest.hexdigest()==expected
 temp.replace(path);files[name]=dict(bytes=size,sha256=digest.hexdigest());print('Downloaded',name,size,flush=True)
(DEST/'provenance.json').write_text(json.dumps(dict(repo=REPO,revision=revision,files=files,source='Public Hugging Face model repository; no executable remote code.'),indent=2))
