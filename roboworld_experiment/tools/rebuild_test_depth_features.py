"""Cache frozen outdoor metric-depth evidence from initial RGB only."""
import argparse,hashlib,io,json,time,zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from transformers import DepthAnythingForDepthEstimation
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_vehicle_visual_kernel import c
from tools.navigation_image_inputs import initial_camera_view

MODEL=ROOT/'.cache/model_weights/depth-outdoor-small'

def folder(width,camera=True):
    provenance=json.loads((MODEL/'provenance.json').read_text());sig=hashlib.sha256(json.dumps(dict(weights=provenance['files']['model.safetensors']['sha256'],width=width,version='metric-log-inverse-grid-camera-v2' if camera else 'metric-log-inverse-grid-v1'),sort_keys=True).encode()).hexdigest()[:20]
    p=ROOT/'.cache/v110_depth'/sig;p.mkdir(parents=True,exist_ok=True);(p/'encoder.json').write_text(json.dumps(dict(provenance=provenance,width=width,signature=sig,inputs='Only the episode initial RGB; no test labels or future images.'),indent=2));return p


def records(domain):
    if domain=='vehicle-public':
        rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
        with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:assert z['ids'].tolist()==[r['id'] for r in rows];hashes=z['row_hashes'].tolist()
        return [('val_unseen',r['id'],h) for r,h in zip(rows,hashes)]
    if domain=='walking-public':
        from tools.prepare_mobileclip_navigation import selected_rows
        train,public=selected_rows(0);n=len(train)
        with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=z['hashes'].tolist()
        return [('train' if i<n else 'val_seen',r['id'],h) for i,(r,h) in enumerate(zip(train+public,hashes)) if i>=n or int(h[:8],16)%20==0]
    assert domain in ['test-vehicle','test-walking']
    with np.load(ROOT/'.cache/test_walking_ids.npz') as z:initial=set(z['ids'].tolist())
    with np.load(ROOT/'.cache/v38_test_routing.npz') as z:prob=dict(zip(z['ids'].tolist(),z['probability']))
    walking={rid for rid in initial if prob[rid]<.99}
    with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:ids=z['ids'].tolist();hashes=z['hashes'].tolist()
    return [('test',rid,h) for rid,h in zip(ids,hashes) if (rid in walking)==(domain=='test-walking')]


def summarize(depth,aspect):
    depth=depth[:,None].float().clamp(.05,80.);pieces=[]
    for x in [depth/20.,depth.log(),1/(1+depth/5.)]:pieces.append(F.adaptive_avg_pool2d(x,(8,12)).flatten(1))
    pieces.extend([-F.adaptive_max_pool2d(-depth,(4,6)).flatten(1)/20.,F.adaptive_max_pool2d(depth,(4,6)).flatten(1)/20.])
    for x in [depth,depth[:,:,depth.shape[2]//2:],depth[:,:,depth.shape[2]//2:,depth.shape[3]//3:depth.shape[3]*2//3]]:
        pieces.append(torch.quantile(x.flatten(1),x.new_tensor([.1,.25,.5,.75,.9]),dim=1).T/20.)
    pieces.append(depth.new_full((len(depth),1),aspect));return torch.cat(pieces,1).numpy()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--domain',required=True,choices=['vehicle-public','walking-public','test-vehicle','test-walking']);parser.add_argument('--width',type=int,default=504);parser.add_argument('--batch',type=int,default=8);parser.add_argument('--raw-canvas',action='store_true');parser.add_argument('--device',choices=['cpu','mps'],default='cpu');args=parser.parse_args();torch.set_num_threads(2);start=time.monotonic();dest=folder(args.width,camera=not args.raw_canvas);rows=records(args.domain);wanted={}
    for split,rid,h in rows:wanted.setdefault(split,{})[rid]=h
    target={h for _,_,h in rows};existing={h for h in target if (dest/(h+'.npz')).exists()};print('Depth',args.domain,'unique',len(target),'cached',len(existing),'width',args.width,flush=True)
    if len(existing)==len(target):return
    if args.device=='mps':assert torch.backends.mps.is_available(),'Run outside the sandbox for Metal access.'
    model=DepthAnythingForDepthEstimation.from_pretrained(MODEL,local_files_only=True).eval().requires_grad_(False).to(args.device);pending={};pendinghash=set();done=0
    def flush(shape):
        nonlocal done
        items=pending.pop(shape,[])
        if not items:return
        x=torch.tensor(np.stack([im for _,im in items]),dtype=torch.float32).permute(0,3,1,2).to(args.device)/255.;x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.inference_mode():depth=model(x).predicted_depth.cpu();features=summarize(depth,shape[1]/shape[0]);preview=F.adaptive_avg_pool2d(depth[:,None],(16,24))[:,0].numpy().astype('f2')
        assert features.shape==(len(items),352) and np.isfinite(features).all()
        for (h,_),vector,small in zip(items,features,preview):
            path=dest/(h+'.npz');temp=path.with_suffix('.upload')
            with temp.open('wb') as f:np.savez_compressed(f,vector=vector,depth=small,width=args.width)
            temp.replace(path);existing.add(h);pendinghash.remove(h)
        done+=len(items)
        if done%64<len(items):print('Depth',args.domain,'new',done,'of',len(target),'seconds',round(time.monotonic()-start),flush=True)
    def add(blob,h):
        if h in existing or h in pendinghash:return
        assert hashlib.sha256(blob).hexdigest()==h
        with Image.open(io.BytesIO(blob)) as im:
            im=im.convert('RGB')
            if not args.raw_canvas:im=initial_camera_view(im)[0]
            w,height=im.size
            scale=args.width/w if args.width else max(518/w,518/height)
            nw=max(14,14*round(w*scale/14));nh=max(14,14*round(height*scale/14));image=np.asarray(im.resize((nw,nh),Image.Resampling.BICUBIC))
        shape=(nh,nw);pending.setdefault(shape,[]).append((h,image));pendinghash.add(h)
        if len(pending[shape])>=args.batch:flush(shape)
    for split,mapping in wanted.items():
        if split=='test':
            with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
                for rid,h in mapping.items():
                    if h not in existing and h not in pendinghash:add(z.read('test/'+rid+'/0.jpg'),h)
        else:
            for archive in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
                with zipfile.ZipFile(archive) as z:
                    for part in json.loads(z.read('_manifest.json'))['parts']:
                        rid=part['parent'].rsplit('/',1)[-1]
                        if part['name']=='0.jpg' and rid in mapping:
                            h=mapping[rid];assert part['sha256']==h
                            if h not in existing and h not in pendinghash:add(z.read(part['key']),h)
    for shape in list(pending):flush(shape)
    assert existing>=target,(len(existing),len(target),list(target-existing)[:3])
    info=dict(domain=args.domain,rows=len(rows),unique_images=len(target),new_images=done,width=args.width,seconds=round(time.monotonic()-start),folder=str(dest),initial_images_only=True,camera_crop=not args.raw_canvas,device=args.device)
    (ROOT/'reports'/('v110_depth_'+args.domain+('_width'+str(args.width))+('_raw' if args.raw_canvas else '_camera')+'.json')).write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2),flush=True)

if __name__=='__main__':main()
