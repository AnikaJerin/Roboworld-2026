"""Cache the working word predictor and its spatial values before learning refinements."""
import json,pickle,time
import numpy as np
import torch
from tokenizers import Tokenizer
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.dino_route_features import load_dino_images
from spatialforge_v15.head import Corrector

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,public=selected_rows(0);rows=train+public;ids=[r['id'] for r in rows]
    destination=ROOT/'.cache/anchored_grounding_inputs.npz'
    signature=c.digest(json.dumps(['teacher-and-dino-values-v1',ids,c.digest((ROOT/'spatialforge_v15/assets/word.pt').read_bytes())]).encode())
    if destination.exists():
        with np.load(destination) as z:
            if z['signature'].item()==signature:print('Anchored inputs already complete',flush=True);return
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in rows)
    encoded=pre['base'].predict(tx)
    prior=np.c_[pre['svd'].transform(tx)/pre['scale'],encoded].astype('f4')
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v15/assets/tokenizer.json'))
    tokenizer.enable_truncation(max_length=48);tokenizer.enable_padding(length=48,pad_id=0,pad_token='[PAD]')
    words=np.array([e.ids for e in tokenizer.encode_batch([r['instruction'] for r in rows])],dtype='f4')
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:
        spatial=z['vectors'];lookup=dict(zip(z['groups'].tolist(),range(len(spatial))))
        hashes=dict(zip(z['groups'].tolist(),z['hashes'].tolist()))
    public_images=load_dino_images('val_seen',{r['id'] for r in public},ROOT,grid=4,cache_path=ROOT/'.cache/anchored_public_dino_grid4.npz')
    public_grid=np.stack([public_images[r['id']][1].reshape(16,384) for r in public])
    teacher=Corrector();teacher.load_state_dict(torch.load(ROOT/'spatialforge_v15/assets/word.pt',map_location='cpu',weights_only=True));teacher.eval().requires_grad_(False).to(device)
    residual=[];geometry=[];start=time.monotonic()
    with torch.inference_mode():
        for begin in range(0,len(rows),256):
            end=min(len(rows),begin+256)
            grid=np.stack([spatial[lookup[rows[i]['group']]] if i<len(train) else public_grid[i-len(train)] for i in range(begin,end)])
            picture=torch.tensor(grid,dtype=torch.float32,device=device)*40
            language=torch.tensor(np.c_[prior[begin:end],words[begin:end]],device=device)
            residual.append(teacher(picture,language).cpu().numpy())
            # Preserve the trained DINO spatial value representation, including its learned projection.
            patches=teacher.image(picture)+teacher.position
            value=torch.nn.functional.linear(patches,teacher.ground.in_proj_weight[192:288],teacher.ground.in_proj_bias[192:288])
            value=teacher.ground.out_proj(value)
            geometry.append(value.cpu().numpy().astype('f2'))
            if begin%4096==0:print('Preserved teacher',end,'/',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    residual=np.concatenate(residual);geometry=np.concatenate(geometry)
    with np.load(ROOT/'spatialforge_v15/assets/word_validation.npz') as z:expected=z['residual']
    error=float(np.max(np.abs(residual[len(train):]-expected)))
    assert error<2e-4, f'Working predictor reproduction failed: max residual error {error}'
    staged=destination.with_suffix('.tmp')
    with staged.open('wb') as f:np.savez_compressed(f,signature=signature,ids=np.array(ids),prior=prior,encoded=encoded.astype('f4'),residual=residual,geometry=geometry,hashes=np.array([hashes[r['group']] for r in train]+[public_images[r['id']][0] for r in public]),teacher_public_max_error=error)
    staged.replace(destination);print('Working word predictor reproduced; max error',error,flush=True)

if __name__=='__main__':main()
