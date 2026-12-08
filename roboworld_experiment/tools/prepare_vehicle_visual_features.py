"""Encode recovered vehicle initial images with geometric and paired spatial backbones."""
import io,json,time,zipfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tools.prepare_mobileclip_navigation import ROOT,c
from tools.prepare_visual_navigation_adaptation import load_vision

def main():
    import open_clip
    from timm.utils import reparameterize_model
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    destination=ROOT/'.cache/vehicle_visual_features.npz';features={};mapping={}
    if destination.exists():
        with np.load(destination) as z:
            features=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    vision=load_vision().requires_grad_(False).to(device)
    paired,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'),image_mean=(0,0,0),image_std=(1,1,1))
    paired=reparameterize_model(paired.eval().requires_grad_(False),inplace=True).to(device)
    size=paired.visual.image_size
    if isinstance(size,int):size=(size,size)
    pending=[];pending_paired=[];pending_hashes=[];started=time.monotonic()
    def save():
        temporary=destination.with_suffix('.tmp');keys=list(features)
        with temporary.open('wb') as f:np.savez_compressed(f,hashes=np.array(keys),dino=np.stack([features[h][0] for h in keys]),paired=np.stack([features[h][1] for h in keys]),ids=np.array(list(mapping)),row_hashes=np.array(list(mapping.values())))
        temporary.replace(destination)
    def flush():
        if not pending:return
        x=np.stack(pending).astype('f4')/255;x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
        with torch.inference_mode():
            raw=vision(torch.tensor(x,device=device).permute(0,3,1,2)).last_hidden_state[:,1:].reshape(-1,8,8,384)
            grid=raw.reshape(-1,4,2,4,2,384).mean((2,4)).flatten(1);d=F.normalize(grid,dim=-1).cpu().numpy().astype('f2')
            raw=paired.visual.trunk.forward_features(torch.stack(pending_paired).to(device));grid=F.adaptive_avg_pool2d(raw,(4,4)).permute(0,2,3,1).reshape(len(raw),16,-1)
            embedding=paired.visual.head(paired.visual.trunk.head.fc(grid));v=F.normalize(F.normalize(embedding.float(),dim=-1).flatten(1),dim=-1).cpu().numpy().astype('f2')
        features.update(zip(pending_hashes,zip(d,v)));pending.clear();pending_paired.clear();pending_hashes.clear()
        if len(features)%128==0:save();print('Vehicle visual features',len(features),'physical RGBs; seconds',round(time.monotonic()-started,1),flush=True)
    for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts/val_unseen').glob('initial_*.zip')):
        with zipfile.ZipFile(path) as z:
            for part in json.loads(z.read('_manifest.json'))['parts']:
                assert part['name']=='0.jpg';rid=part['parent'].rsplit('/',1)[-1];h=part['sha256']
                assert rid not in mapping or mapping[rid]==h;mapping[rid]=h
                if h in features or h in pending_hashes:continue
                blob=z.read(part['key']);assert c.digest(blob)==h
                with Image.open(io.BytesIO(blob)) as im:
                    im=im.convert('RGB');pending.append(np.asarray(im.resize((112,112))));pending_paired.append(preprocess(im.resize(size,Image.Resampling.BICUBIC)))
                pending_hashes.append(h)
                if len(pending)==32:flush()
    flush();assert features,'No vehicle initial RGBs recovered';save();print('Vehicle encoders complete',len(features),'images;',len(mapping),'instruction episodes',flush=True)

if __name__=='__main__':main()
