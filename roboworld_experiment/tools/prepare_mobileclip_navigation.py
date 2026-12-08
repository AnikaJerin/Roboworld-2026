"""Cache a pretrained paired encoder on initial RGB views and instructions only."""
import io,json,time,zipfile,argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tools.probe_v15_vehicle_fidelity import ROOT,c

def selected_rows(limit=5120):
    import pickle
    train=c.records_from_metadata(ROOT/'.cache/metadata/training.pt','training')
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as d:hashes=dict(zip(d['groups'].tolist(),d['hashes'].tolist()))
    train=[r for r in train if hashes[r['group']] not in pre['excluded_hashes']]
    groups=sorted({r['group'] for r in train},key=lambda g:c.digest(('mobileclip-pilot:'+g).encode()))
    if limit:groups=groups[:limit]
    groups=set(groups);train=[r for r in train if r['group'] in groups]
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())['rows']
    return train,public

def main():
    import open_clip
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=5120);parser.add_argument('--images-only',action='store_true');args=parser.parse_args()
    train,public=selected_rows(args.limit);rows=train+public
    folder=ROOT/'.cache/mobileclip2';folder.mkdir(parents=True,exist_ok=True)
    identity=c.digest(json.dumps(['MobileCLIP2-S0','dfndr2b','three-fov-v1',args.images_only,[r['id'] for r in rows]]).encode())[:20]
    result=folder/(identity+'.npz')
    if result.exists():
        c.atomic_json(folder/'active.json',dict(path=str(result),limit=args.limit,training_instructions=len(train),public_instructions=len(public),model='MobileCLIP2-S0',pretrained='dfndr2b'))
        print('Feature cache complete',result);return
    local=ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'
    model,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(local) if local.exists() else 'dfndr2b',cache_dir=str(ROOT/'.cache/model_weights'),image_mean=(0,0,0),image_std=(1,1,1))
    model.eval().requires_grad_(False)
    from timm.utils import reparameterize_model
    model=reparameterize_model(model,inplace=True)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model.to(device)
    tokenizer=open_clip.get_tokenizer('MobileCLIP2-S0')
    print('Paired encoder ready on',device,'; encoding initial RGB views only.',flush=True)
    size=model.visual.image_size
    if isinstance(size,int):size=(size,size)
    images={};hashes={};image_cache=folder/'image_features.npz'
    if image_cache.exists():
        with np.load(image_cache) as d:images=dict(zip(d['hashes'].tolist(),d['vectors']))
    start=time.monotonic();done=0;pending=[];pending_hash=[]
    def save():
        temp=image_cache.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,hashes=np.array(list(images)),vectors=np.stack(list(images.values())))
        temp.replace(image_cache)
    def flush():
        nonlocal pending,pending_hash,done
        if not pending:return
        with torch.inference_mode():features=F.normalize(model.encode_image(torch.stack(pending).to(device)).float(),dim=-1).cpu().numpy().reshape(-1,3,512).astype('f2')
        images.update(zip(pending_hash,features));done+=len(features);pending=[];pending_hash=[]
        if done%(128 if args.limit else 512)==0:save()
        if done%(64 if args.limit else 512)==0 or done==16:
            print('Encoded initial images',done,'seconds',round(time.monotonic()-start,1),flush=True)
    for split,records in [('train',train),('val_seen',public)]:
        wanted={r['id'] for r in records}
        for pack in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(pack) as archive:
                for part in json.loads(archive.read('_manifest.json'))['parts']:
                    rid=part['parent'].rsplit('/',1)[-1]
                    if part['name']!='0.jpg' or rid not in wanted:continue
                    h=part['sha256'];hashes[rid]=h
                    if h in images or h in pending_hash:continue
                    with Image.open(io.BytesIO(archive.read(part['key']))) as im:
                        im=im.convert('RGB');w,height=im.size
                        crops=[im,im.crop((0,0,round(w*2/3),height)),im.crop((round(w/3),0,w,height))]
                        pending.extend(preprocess(p.resize(size,Image.Resampling.BICUBIC)) for p in crops)
                        pending_hash.append(h)
                    if len(pending_hash)==16:flush()
        flush();assert set(hashes)>=wanted,f'Missing initial RGBs for {split}'
    save()
    if args.images_only:
        np.savez_compressed(result,ids=np.array([r['id'] for r in rows]),hashes=np.array([hashes[r['id']] for r in rows]),vision=np.stack([images[hashes[r['id']]] for r in rows]),training_count=len(train))
        c.atomic_json(folder/'active.json',dict(path=str(result),limit=args.limit,training_instructions=len(train),public_instructions=len(public),model='MobileCLIP2-S0',pretrained='dfndr2b',image_views_only=True))
        print('Completed paired image-view cache',result,flush=True);return
    text_cache=folder/(identity+'_text.npy')
    if text_cache.exists():text=np.load(text_cache,allow_pickle=False)
    else:
        text=[]
        with torch.inference_mode():
            for start in range(0,len(rows),128):
                instructions=[r['instruction'] for r in rows[start:start+128]]
                a=F.normalize(model.encode_text(tokenizer(instructions).to(device)).float(),dim=-1)
                # A second language view preserves later clauses in long instructions.
                tail=[' '.join(s.split()[32:]) if len(s.split())>45 else s for s in instructions]
                b=F.normalize(model.encode_text(tokenizer(tail).to(device)).float(),dim=-1)
                text.extend(F.normalize(a+b,dim=-1).cpu().numpy().astype('f2'))
                if start%2048==0:print('Encoded instructions',start,'/',len(rows),flush=True)
        text=np.array(text);np.save(text_cache,text,allow_pickle=False)
    assert len(text)==len(rows)
    np.savez_compressed(result,ids=np.array([r['id'] for r in rows]),hashes=np.array([hashes[r['id']] for r in rows]),vision=np.stack([images[hashes[r['id']]] for r in rows]),text=text,training_count=len(train))
    c.atomic_json(folder/'active.json',dict(path=str(result),limit=args.limit,training_instructions=len(train),public_instructions=len(public),model='MobileCLIP2-S0',pretrained='dfndr2b',inputs='Initial RGB full/left/right views and the episode instruction; no future images.'))
    print('Completed',result,flush=True)

if __name__=='__main__':main()
