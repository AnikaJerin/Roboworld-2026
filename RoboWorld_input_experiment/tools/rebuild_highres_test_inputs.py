"""Retain camera detail at 336x210 instead of the old 112x112 DINO view."""
import argparse,io,json,time,zipfile
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from tools.probe_vehicle_visual_kernel import ROOT,c
from tools.prepare_visual_navigation_adaptation import load_vision
from tools.navigation_image_inputs import initial_camera_view

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base',action='store_true');parser.add_argument('--test',action='store_true');parser.add_argument('--walking-pilot',action='store_true');args=parser.parse_args();torch.set_num_threads(3);device=torch.device('cpu')
    if args.base:
        from huggingface_hub import HfApi
        from transformers import Dinov2Model
        revision='f9e44c814b77203eaa57a6bdbbd535f21ede1415';model=Dinov2Model.from_pretrained(str(ROOT/'.cache/model_weights/dino_base'),local_files_only=True,use_safetensors=True);c.atomic_json(ROOT/'reports/v53_dino_base_provenance.json',dict(repository='facebook/dinov2-base',revision=revision,input_size=[336,210],future_frames=False))
    else:model=load_vision()
    model=model.eval().requires_grad_(False).to(device);dimension=model.config.hidden_size;family='v53_highres_base_vehicle' if args.base else 'v52_highres_vehicle';rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');wanted={r['id'] for r in rows};mapping={};features={};pending={};started=time.monotonic()
    if args.walking_pilot:
        from tools.prepare_mobileclip_navigation import selected_rows
        train,public=selected_rows(4096);rows=train+public;wanted={r['id'] for r in rows};family='v55_highres_walking_pilot'
    if args.test:
        with np.load(ROOT/'.cache/test_walking_ids.npz') as z:initial=set(z['ids'].tolist())
        with np.load(ROOT/'.cache/v38_test_routing.npz') as z:prob=dict(zip(z['ids'].tolist(),z['probability']))
        walking={rid for rid in initial if prob[rid]<.99}
        with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:
            ids=sorted(rid for rid in z['ids'].tolist() if rid not in walking)
        assert len(ids)==6815
        rows=[dict(id=rid) for rid in ids];wanted=set(ids);family+='_test'

    def flush():
        if not pending:return
        x=np.stack(list(pending.values())).astype('f4')/255;x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
        with torch.no_grad():
            out=model(torch.tensor(x,device=device).permute(0,3,1,2)).last_hidden_state;grid=out[:,1:].reshape(-1,3,5,6,4,dimension).mean((2,4));dense=F.normalize(grid.flatten(1),dim=-1);cls=F.normalize(out[:,0],dim=-1);v=torch.cat([dense,cls],1)/np.sqrt(2)
        features.update(zip(pending,v.cpu().numpy().astype('f2')));pending.clear()
        if len(features)%256==0:print('Higher-resolution camera features',len(features),'seconds',round(time.monotonic()-started),flush=True)
    def add(rid,h,blob):
        mapping[rid]=h
        if h in features or h in pending:return
        with Image.open(io.BytesIO(blob)) as im:pending[h]=np.asarray(initial_camera_view(im)[0].resize((336,210)))
        if len(pending)==16:flush()
    if args.test:
        with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
            for name in z.namelist():
                p=__import__('pathlib').Path(name);rid=p.parent.name
                if p.name=='0.jpg' and rid in wanted:blob=z.read(name);add(rid,c.digest(blob),blob)
    else:
        for split in (['train','val_seen'] if args.walking_pilot else ['val_unseen']):
            for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
                with zipfile.ZipFile(path) as z:
                    for part in json.loads(z.read('_manifest.json'))['parts']:
                        rid=part['parent'].rsplit('/',1)[-1]
                        if part['name']=='0.jpg' and rid in wanted:add(rid,part['sha256'],z.read(part['key']))
    flush();assert set(mapping)==wanted
    np.savez_compressed(ROOT/f'.cache/{family}.npz',hashes=list(features),vectors=np.stack(list(features.values())),ids=[r['id'] for r in rows],row_hashes=[mapping[r['id']] for r in rows]);print('High-resolution initial camera features complete',len(features),'seconds',round(time.monotonic()-started),flush=True)

if __name__=='__main__':main()
