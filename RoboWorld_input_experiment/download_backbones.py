"""Download public pretrained backbones and check their SHA-256 hashes."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parent
FILES=[
 ('https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors','spatialforge_v15/assets/dino.safetensors','ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'),
 ('https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.safetensors','spatialforge_v16/assets/language.safetensors','53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'),
 ('https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP/resolve/main/open_clip_model.safetensors','.cache/model_weights/mobileclip2_s0.safetensors','ab91a1a0c4330d6b1913e24d5035dfdea15423316aaec649610c6b1c6ddd0e95'),
 ('https://huggingface.co/NHirose/omnivla-edge/resolve/main/omnivla-edge.pth','.cache/model_weights/omnivla-edge.pth','f93b056f124380899fce3e087a5c2b41ce4d8c07e211daad52b6ebf02e80d04d'),
 ('https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt','.cache/model_weights/clip_openai/ViT-B-32.pt','40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'),
 ('https://huggingface.co/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415/model.safetensors','.cache/model_weights/dino_base/model.safetensors','d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'),
 ('https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf/resolve/fd2c22027eaf20374204f14099b8341e1925ad39/model.safetensors','.cache/model_weights/depth-outdoor-small/model.safetensors','ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124'),
]

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()

def main():
 for url,name,expected in FILES:
  p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists():
   if sha(p)!=expected:raise ValueError(f'Hash mismatch: {p}')
   continue
  tmp=p.with_suffix(p.suffix+'.download')
  with requests.get(url,stream=True,timeout=(30,120)) as r:
   r.raise_for_status()
   with tmp.open('wb') as f:
    for chunk in r.iter_content(4*1024*1024):
     if chunk:f.write(chunk)
  if sha(tmp)!=expected:raise ValueError(f'Download hash mismatch: {p}')
  tmp.replace(p);print('Downloaded and verified',name,flush=True)
 nomad=ROOT/'.cache/model_weights/nomad.pth'
 if not nomad.exists():subprocess.run([sys.executable,'-m','tools.fetch_nomad_checkpoint'],cwd=ROOT,check=True)
 if sha(nomad)!='70f79b8262527e20e56ced64a3e3d7ef91855bc9e7c3fa348d78edcb83c6a333':raise ValueError('NoMaD hash mismatch')
 print('All public pretrained checkpoints verified.',flush=True)

if __name__=='__main__':main()
