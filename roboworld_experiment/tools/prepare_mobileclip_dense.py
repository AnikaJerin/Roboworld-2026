"""Keep native spatial features in the pretrained image/text projection space."""
import io,json,time,zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows

def main():
    import open_clip
    from timm.utils import reparameterize_model
    active=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text());train,public=selected_rows(active.get('limit',5120))
    with np.load(active['path']) as d:wanted=set(d['hashes'].tolist())
    folder=ROOT/'.cache/mobileclip2/native_grid4';folder.mkdir(parents=True,exist_ok=True)
    found={}
    for p in sorted(folder.glob('*.npz')):
        with np.load(p) as d:
            for i,h in enumerate(d['hashes'].tolist()):found[h]=(str(p),i)
    missing=wanted-set(found)
    if missing:
        model,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'),image_mean=(0,0,0),image_std=(1,1,1))
        model.eval().requires_grad_(False);model=reparameterize_model(model,inplace=True)
        device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model.visual.to(device)
        size=model.visual.image_size
        if isinstance(size,int):size=(size,size)
        pending=[];hashes=[];buffer={};processed=0;start=time.monotonic()
        def save():
            nonlocal buffer
            if not buffer:return
            names=list(buffer);path=folder/(c.digest(json.dumps(names).encode())+'.npz');temp=path.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,hashes=np.array(names),vectors=np.stack(list(buffer.values())))
            temp.replace(path)
            for i,h in enumerate(names):found[h]=(str(path),i)
            buffer={}
        def flush():
            nonlocal pending,hashes,processed
            if not pending:return
            with torch.inference_mode():
                raw=model.visual.trunk.forward_features(torch.stack(pending).to(device))
                grid=F.adaptive_avg_pool2d(raw,(4,4)).permute(0,2,3,1).reshape(len(raw),16,-1)
                projected=model.visual.head(model.visual.trunk.head.fc(grid))
                pooled=model.visual.head(model.visual.trunk.forward_head(raw))
                cosine=(F.normalize(projected.mean(1),dim=-1)*F.normalize(pooled,dim=-1)).sum(-1)
                assert float(cosine.min())>.999,'Dense features do not reproduce the pretrained global projection.'
                vectors=F.normalize(projected.float(),dim=-1).cpu().numpy().astype('f2')
            buffer.update(zip(hashes,vectors));processed+=len(vectors);pending=[];hashes=[]
            if len(buffer)>=256:save()
            if processed%512==0:print('Native paired spatial grids',processed,'/',len(missing),'seconds',round(time.monotonic()-start,1),flush=True)
        for split,records in [('train',train),('val_seen',public)]:
            ids={r['id'] for r in records}
            for pack in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
                with zipfile.ZipFile(pack) as z:
                    for part in json.loads(z.read('_manifest.json'))['parts']:
                        h=part['sha256']
                        if part['name']!='0.jpg' or part['parent'].rsplit('/',1)[-1] not in ids or h not in missing or h in found or h in buffer or h in hashes:continue
                        with Image.open(io.BytesIO(z.read(part['key']))) as im:pending.append(preprocess(im.convert('RGB').resize(size,Image.Resampling.BICUBIC)))
                        hashes.append(h)
                        if len(pending)==32:flush()
            flush();save()
        assert wanted<=set(found),'Native spatial cache incomplete; retain shards and resume.'
    c.atomic_json(ROOT/'.cache/mobileclip2/dense_active.json',dict(index={h:found[h] for h in wanted},regions=16,scope='Native 4x4 spatial features projected through the exact pretrained CLIP classifier. Averaging unnormalized spatial projections reproduces the global pretrained image embedding.'))
    print('Native spatial grounding cache complete',len(wanted),flush=True)

if __name__=='__main__':main()
