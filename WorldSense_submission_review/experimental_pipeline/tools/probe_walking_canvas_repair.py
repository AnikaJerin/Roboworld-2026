"""Audit and repair the retained V15 word component's confirmed test canvas mismatch."""
import io,json,pickle,time,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from spatialforge_v15.head import Corrector
from tools.prepare_visual_navigation_adaptation import load_vision
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,interval
from tools.navigation_image_inputs import initial_camera_view

FACTOR=.1875 # V15 retains half of the original .375 word-corrector contribution.
def apply(actions,delta):
    p=c.integrate(actions);d=np.pad(delta,((1,0),(0,0)))*[2.7,2.7,2]
    for axis in range(3):p[:,axis]+=np.interp(np.linspace(0,1,len(p)),np.linspace(0,1,9),d[:,axis])
    return c.decode(p,len(actions))
def evaluate(task):
    row,base,difference=task
    padded=apply(base,FACTOR*difference)
    return [c.score(padded,row['actions'],metrics),c.score(base,row['actions'],metrics)]
def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');vision=load_vision().requires_grad_(False).to(device);head=Corrector();head.load_state_dict(torch.load(ROOT/'spatialforge_v15/assets/word.pt',map_location='cpu',weights_only=True));head.eval().requires_grad_(False).to(device)
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v15/assets/tokenizer.json'));tokenizer.enable_truncation(max_length=48);tokenizer.enable_padding(length=48,pad_id=0,pad_token='[PAD]')
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows'];wanted={r['id'] for r in rows};blobs={}
    for p in (ROOT/'SpatialForge_v11_fresh/raw_parts/val_seen').glob('*.zip'):
        with zipfile.ZipFile(p) as z:
            for item in json.loads(z.read('_manifest.json'))['parts']:
                rid=item['parent'].rsplit('/',1)[-1]
                if item['name']=='0.jpg' and rid in wanted:blobs[rid]=z.read(item['key'])
    assert set(blobs)==wanted
    def infer(records,pictures,mode):
        tx=pre['vectorizer'].transform(r['instruction'] for r in records);text=np.c_[pre['svd'].transform(tx)/pre['scale'],pre['base'].predict(tx)].astype('f4');words=np.array([e.ids for e in tokenizer.encode_batch([r['instruction'] for r in records])],dtype='f4');text=np.c_[text,words]
        cache={};vectors=[];keys=[]
        for r in records:
            blob=pictures[r['id']];h=c.digest(blob);keys.append(h)
            if h not in cache:
                with Image.open(io.BytesIO(blob)) as im:
                    im=im.convert('RGB')
                    if mode=='synthetic':
                        canvas=Image.new('RGB',(256,256),'white');canvas.paste(im.resize((256,160)),(0,48));im=canvas
                    elif mode=='camera':im=initial_camera_view(im)[0]
                    cache[h]=np.asarray(im.resize((112,112)))
        ordered=list(cache);encoded={}
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                hs=ordered[start:start+64];x=np.stack([cache[h] for h in hs]).astype('f4')/255;x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
                raw=vision(torch.tensor(x,device=device).permute(0,3,1,2)).last_hidden_state[:,1:].reshape(-1,8,8,384);grid=raw.reshape(-1,4,2,4,2,384).mean((2,4)).flatten(1);value=torch.nn.functional.normalize(grid,dim=-1).reshape(-1,16,384).cpu();encoded.update(zip(hs,value))
            for start in range(0,len(records),128):
                ix=slice(start,start+128);image=torch.stack([encoded[h] for h in keys[ix]]).to(device)*40;vectors.append(head(image,torch.tensor(text[ix],device=device)).cpu().numpy())
        return np.concatenate(vectors)
    normal=infer(rows,blobs,'raw');padded=infer(rows,blobs,'synthetic')
    with np.load(ROOT/'spatialforge_v15/assets/word_validation.npz') as z:expected=z['residual']
    error=float(abs(normal-expected).max());assert error<.0003,error
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(r,a,d) for r,a,d in zip(rows,public['actions'],padded-normal)],chunksize=8)))
    audit=np.array(public['audit']);gain=scores[audit,1]-scores[audit,0];report=dict(public_teacher_replay_error=error,synthetic_padded_walking_score=float(scores[audit,0].mean()),original_camera_walking_score=float(scores[audit,1].mean()),synthetic_canvas_repair_gain=float(gain.mean()),synthetic_ci95=interval(gain,np.array([r['group'] for r in rows])[audit]),actual_local_gain=None,scope='Causal input-shift stress test, not a paired current-best model benchmark. Artificial test-style canvas corrupts only the known retained V15 word component; restoring original camera view reverses it. The missing fine-tuned V15 component cannot be replayed.')
    c.atomic_json(ROOT/'reports/walking_canvas_repair.json',report);print(json.dumps(report,indent=2),flush=True)
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:ids=z['ids'].tolist();old=z['residual']
    wanted=set(ids);photos={};instructions={}
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name);rid=p.parent.name
            if rid not in wanted:continue
            if p.name=='0.jpg':photos[rid]=z.read(name)
            elif p.name=='traj_data.pkl':instructions[rid]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    records=[dict(id=rid,instruction=instructions[rid]) for rid in ids];raw=infer(records,photos,'raw');camera=infer(records,photos,'camera');error=float(abs(raw-old).max());assert error<.0005,error
    np.savez_compressed(ROOT/'.cache/walking_canvas_repair_test.npz',ids=np.array(ids),raw=raw,camera=camera,padded_teacher_replay_error=error)
    report['test_teacher_replay_error']=error;c.atomic_json(ROOT/'reports/walking_canvas_repair.json',report);print('Canvas-repair predictions cached; exact padded teacher replay error',error,flush=True)
if __name__=='__main__':main()
