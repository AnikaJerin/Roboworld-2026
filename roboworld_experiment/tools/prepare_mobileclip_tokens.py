"""Cache contextual, projected language tokens for landmark-to-image attention."""
import json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows

def main():
    import open_clip
    torch.set_num_threads(3)
    active=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text());limit=active.get('limit',5120)
    if limit==0:
        from tools.prepare_mobileclip_dense import main as native_grid
        native_grid()
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    train,public=selected_rows(limit);rows=train+public
    identity=c.digest(json.dumps(['contextual-paired-tokens-v1',[r['id'] for r in rows]]).encode())[:20]
    folder=ROOT/'.cache/mobileclip2/tokens'/identity;folder.mkdir(parents=True,exist_ok=True)
    model,_,_=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'),image_mean=(0,0,0),image_std=(1,1,1))
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model.text.to(device).eval().requires_grad_(False)
    model.text.output_tokens=True;tokenizer=open_clip.get_tokenizer('MobileCLIP2-S0')
    def encode(instructions):
        ids=tokenizer(instructions).to(device);_,tokens=model.text(ids)
        projection=model.text.text_projection
        if projection is not None:tokens=projection(tokens) if isinstance(projection,nn.Linear) else tokens@projection
        # Variable-length adaptive pooling is not implemented by the MPS backend.
        tokens=F.normalize(tokens.float(),dim=-1).cpu();result=[]
        for value,n in zip(tokens,(ids.argmax(1)+1).cpu()):
            pooled=F.adaptive_avg_pool1d(value[:int(n)].T[None],16)[0].T
            result.append(F.normalize(pooled,dim=-1))
        return torch.stack(result)
    started=time.monotonic()
    with torch.inference_mode():
        for start in range(0,len(rows),128):
            path=folder/f'{start:06d}.npy'
            if path.exists():continue
            text=[r['instruction'] for r in rows[start:start+128]];tokens=encode(text)
            long=[i for i,s in enumerate(text) if len(s.split())>45]
            if long:
                tail=encode([' '.join(text[i].split()[32:]) for i in long]);tokens[long,-4:]=tail[:,-4:]
            values=tokens.cpu().numpy().astype('f2');temp=path.with_suffix('.tmp')
            with temp.open('wb') as f:np.save(f,values,allow_pickle=False)
            temp.replace(path)
            if start%2048==0:print('Contextual paired tokens',start,'/',len(rows),'seconds',round(time.monotonic()-started,1),flush=True)
    index=dict(folder=str(folder),ids=[r['id'] for r in rows],training_count=len(train),limit=limit)
    c.atomic_json(ROOT/'.cache/mobileclip2/token_active.json',index);print('Completed contextual token cache',folder,flush=True)

if __name__=='__main__':main()
