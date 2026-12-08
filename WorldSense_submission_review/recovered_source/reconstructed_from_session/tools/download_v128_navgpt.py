"""Download an immutable public navigation checkpoint for offline evaluation."""
import hashlib,json
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
ROOT=Path(__file__).resolve().parents[1];repo='Metacognition-AI/NavGPT3-4B';api=HfApi();info=api.model_info(repo,files_metadata=True,timeout=30,token=False);out=ROOT/'.cache/model_weights/navgpt3-4b';out.mkdir(parents=True,exist_ok=True)
files=[s for s in info.siblings if s.rfilename.endswith(('.json','.jinja','.txt','.safetensors'))];expected=sum(s.size or 0 for s in files);print('Pinned navigation model',info.sha,'bytes',expected,'files',len(files),flush=True)
snapshot_download(repo,revision=info.sha,local_dir=out,allow_patterns=['*.json','*.jinja','*.txt','*.safetensors'],max_workers=2,token=False)
manifest={}
for s in files:
 p=out/s.rfilename;assert p.is_file() and (s.size is None or p.stat().st_size==s.size),(str(p),s.size)
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 if s.lfs and getattr(s.lfs,'sha256',None):assert h.hexdigest()==s.lfs.sha256
 manifest[s.rfilename]=dict(bytes=p.stat().st_size,sha256=h.hexdigest())
(out/'provenance.json').write_text(json.dumps(dict(repo=repo,revision=info.sha,files=manifest),indent=2));print('Downloaded and verified navigation model',flush=True)
