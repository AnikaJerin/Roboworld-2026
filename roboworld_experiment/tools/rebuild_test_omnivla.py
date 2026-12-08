"""Cache pretrained language-grounded navigation evidence from only each episode's I0."""
import argparse,io,json,re,time,zipfile
from collections import OrderedDict
import numpy as np
import torch
from PIL import Image
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.omnivla_navigation_encoder import create_models,preprocess,observation_features,encode_language_navigation
from tools.navigation_image_inputs import initial_camera_view

def destination_prompt(text):
    candidates=list(re.finditer(r'\b(?:stop(?:ping)?|finish(?:ing)?|ending|arriv(?:e|ing)|reach(?:ing)?|until)\b',text,re.I))
    for match in reversed(candidates):
        tail=text[match.end():].strip(' ,.;:')
        if len(tail.split())>=3:return ' '.join(tail.split()[-35:])
    return ' '.join(text.split()[-35:])

def main():
    import clip
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--vehicle',action='store_true');parser.add_argument('--test',action='store_true');parser.add_argument('--all-seen',action='store_true');parser.add_argument('--public-only',action='store_true');parser.add_argument('--train-groups',type=int,default=0);parser.add_argument('--prompt-mode',choices=['destination','headtail','full'],default='destination');parser.add_argument('--batch-size',type=int,default=128);args=parser.parse_args()
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model,text_encoder=create_models(device)
    train,public=([],[]) if args.test else selected_rows(0);rows=train+public
    if args.vehicle:rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    if args.all_seen:rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen')
    if args.public_only:rows=public
    if args.train_groups:
        groups=set(sorted({r['group'] for r in train},key=lambda g:c.digest(('context-pilot:'+g).encode()))[:args.train_groups]);rows=[r for r in train if r['group'] in groups]+public
    def prompt(text):
        if args.prompt_mode=='destination':return destination_prompt(text)
        words=text.split()
        if args.prompt_mode=='full' or len(words)<=40:return text
        return ' '.join(words[:20]+words[-20:])
    if args.test:
        rows=[]
        with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
            for name in z.namelist():
                if name.endswith('/traj_data.pkl'):
                    rid=__import__('pathlib').Path(name).parent.name;record=c.RestrictedNumpy(io.BytesIO(z.read(name))).load();rows.append(dict(id=rid,instruction=record['instruction'].strip()))
        rows.sort(key=lambda r:r['id']);assert len(rows)==15303
    if args.pilot:rows=rows[:256]+public[:128]
    lookup={r['id']:r for r in rows};ids=[r['id'] for r in rows]
    signature=c.digest(json.dumps(['initial-camera-destination-v1',c.digest((ROOT/'.cache/model_weights/omnivla-edge.pth').read_bytes())]).encode())
    if args.prompt_mode!='destination':signature=c.digest((signature+':'+args.prompt_mode).encode())
    folder=ROOT/'.cache/omnivla_grounding'/signature;folder.mkdir(parents=True,exist_ok=True);index={};features={};hashes={}
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as z:
            for rid,h,f in zip(z['ids'].tolist(),z['hashes'].tolist(),z['features']):features[rid]=f;hashes[rid]=h
    prompts=sorted({prompt(r['instruction']) for r in rows});text_path=folder/'text_vectors.pt'
    if text_path.exists():cached=torch.load(text_path,map_location='cpu',weights_only=True)
    else:cached={}
    missing=[p for p in prompts if p not in cached]
    with torch.inference_mode():
        for start in range(0,len(missing),256):
            batch=missing[start:start+256];vectors=text_encoder(clip.tokenize(batch,truncate=True).to(device)).cpu();cached.update(zip(batch,vectors))
    torch.save(cached,text_path);del text_encoder
    pending=[];pending_rows=[];pending_hashes=[];saved=[];saved_ids=[];saved_hashes=[];started=time.monotonic();verified=False;picture_cache=OrderedDict()
    def save():
        if not saved:return
        number=len(list(folder.glob('*.npz')));path=folder/f'{number:06d}.npz';temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,ids=np.array(saved_ids),hashes=np.array(saved_hashes),features=np.stack(saved))
        temp.replace(path);saved.clear();saved_ids.clear();saved_hashes.clear()
    def flush():
        nonlocal verified
        if not pending:return
        with torch.inference_mode():
            observation=observation_features(model,preprocess([im[0] for im in pending],96).to(device));language=torch.stack([cached[prompt(r['instruction'])] for r in pending_rows]).to(device)
            value,_,_=encode_language_navigation(model,observation,preprocess([im[1] for im in pending],224).to(device),language,check=not verified);verified=True
            value=value.cpu().numpy().astype('f2')
        for r,h,f in zip(pending_rows,pending_hashes,value):features[r['id']]=f;hashes[r['id']]=h;saved.append(f);saved_ids.append(r['id']);saved_hashes.append(h)
        pending.clear();pending_rows.clear();pending_hashes.clear()
        if len(saved)>=512:
            save();print('Pretrained destination navigation evidence',len(features),'/',len(rows),'seconds',round(time.monotonic()-started,1),flush=True)
    if args.test:
        with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
            for name in z.namelist():
                p=__import__('pathlib').Path(name);rid=p.parent.name
                if p.name!='0.jpg' or rid not in lookup or rid in features:continue
                blob=z.read(name);h=c.digest(blob)
                if h not in picture_cache:
                    with Image.open(io.BytesIO(blob)) as im:
                        camera=initial_camera_view(im)[0];picture_cache[h]=(camera.resize((96,96)),camera.resize((224,224)))
                    if len(picture_cache)>512:picture_cache.popitem(last=False)
                pending.append(picture_cache[h]);pending_rows.append(lookup[rid]);pending_hashes.append(h)
                if len(pending)==args.batch_size:flush()
        flush();save()
    for split in ([] if args.test else (['val_seen'] if args.all_seen else (['val_unseen'] if args.vehicle else ['train','val_seen']))):
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                for part in json.loads(z.read('_manifest.json'))['parts']:
                    rid=part['parent'].rsplit('/',1)[-1]
                    if part['name']!='0.jpg' or rid not in lookup or rid in features:continue
                    h=part['sha256']
                    if h not in picture_cache:
                        blob=z.read(part['key']);assert c.digest(blob)==h
                        with Image.open(io.BytesIO(blob)) as im:
                            camera=initial_camera_view(im)[0];picture_cache[h]=(camera.resize((96,96)),camera.resize((224,224)))
                        if len(picture_cache)>512:picture_cache.popitem(last=False)
                    else:picture_cache.move_to_end(h)
                    pending.append(picture_cache[h])
                    pending_rows.append(lookup[rid]);pending_hashes.append(part['sha256'])
                    if len(pending)==args.batch_size:flush()
            if all(rid in features for rid in ids):break
        flush();save()
    assert set(features)>=set(ids)
    name='omnivla_all_seen_grounding_inputs.npz' if args.all_seen else ('omnivla_test_grounding_inputs.npz' if args.test else ('omnivla_vehicle_grounding_inputs.npz' if args.vehicle else ('omnivla_grounding_pilot.npz' if args.pilot else 'omnivla_grounding_inputs.npz')));destination=ROOT/'.cache'/name;temporary=destination.with_suffix('.tmp')
    if args.public_only:name='omnivla_public_grounding_inputs.npz'
    if args.prompt_mode!='destination':name=name.replace('.npz','_'+args.prompt_mode+'.npz')
    if args.train_groups:name=name.replace('.npz',f'_g{args.train_groups}.npz')
    destination=ROOT/'.cache'/name;temporary=destination.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,signature=signature,ids=np.array(ids),hashes=np.array([hashes[rid] for rid in ids]),features=np.stack([features[rid] for rid in ids]))
    temporary.replace(destination);print('Navigation-grounded destination evidence complete',len(ids),flush=True)
if __name__=='__main__':main()
