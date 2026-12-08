"""Compare DINO image features from bootstrap JPEGs and original validation images."""
import json,zipfile,io
import numpy as np
import torch
from PIL import Image
from tools.prepare_visual_navigation_adaptation import load_vision
from torch.nn import functional as F

torch.set_num_threads(3)
with np.load('.cache/v33_all_seen_dino.npz') as z:
 vectors=z['vectors']; original={rid:vectors[i] for rid,i in zip(z['ids'].tolist(),z['indices'])}
with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:
 d=json.loads(z.read('records.json')); rows=[r for r in d['rows'][d['ntrain']:] if r['id'] in original][:128]
 images=[np.asarray(Image.open(io.BytesIO(z.read('images/'+r['image_sha']+'.jpg'))).convert('RGB').resize((112,112))) for r in rows]
model=load_vision().eval().requires_grad_(False); out=[]
with torch.inference_mode():
 for start in range(0,len(rows),32):
  x=np.asarray(images[start:start+32],dtype='f4')/255;x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
  t=model(torch.tensor(x).permute(0,3,1,2)).last_hidden_state[:,1:].reshape(-1,4,2,4,2,384).mean((2,4)).flatten(1);out.extend(F.normalize(t,dim=-1).numpy())
ref=np.stack([original[r['id']] for r in rows]);out=np.stack(out);cos=(ref*out).sum(1)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(out,axis=1)); report={'episodes':len(rows),'mean_feature_cosine':float(cos.mean()),'min_feature_cosine':float(cos.min()),'max_abs_feature_difference':float(np.max(abs(ref-out))),'interpretation':'Bootstrap JPEGs are re-encoded, so features are not exact originals.'};open('reports/bootstrap_image_feature_comparison.json','w').write(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
