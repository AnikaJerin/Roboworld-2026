"""Cache full contextual instructions and their stopping clauses without target-fitted priors."""
import json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import BertConfig,BertModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,public=selected_rows(0);rows=train+public;destination=ROOT/'.cache/navigation_contextual_text.npz'
    signature=c.digest(json.dumps(['full192-and-final16-v1',[r['id'] for r in rows]]).encode())
    if destination.exists():
        with np.load(destination) as z:
            assert z['signature'].item()==signature;print('Full contextual instructions cached',flush=True);return
    assets=ROOT/'spatialforge_v16/assets';model=BertModel(BertConfig.from_json_file(str(assets/'language_config.json')))
    result=model.load_state_dict(load_file(str(assets/'language.safetensors')),strict=False);assert not [k for k in result.missing_keys if not k.startswith('pooler')]
    model.eval().requires_grad_(False).to(device)
    tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'));tokenizer.enable_truncation(max_length=192);tokenizer.no_padding()
    instructions=sorted({r['instruction'] for r in rows});keys=[c.digest(s.encode()) for s in instructions]
    tokens=[e.ids for e in tokenizer.encode_batch(instructions)]
    folder=ROOT/'.cache/navigation_text_parts';folder.mkdir(parents=True,exist_ok=True);cache={}
    for path in folder.glob('*.npz'):
        with np.load(path) as z:cache.update(zip(z['keys'].tolist(),z['vectors']))
    order=sorted([i for i,k in enumerate(keys) if k not in cache],key=lambda i:len(tokens[i]));pending_keys=[];pending_values=[];started=time.monotonic()
    def save():
        if not pending_keys:return
        path=folder/f'{len(list(folder.glob("*.npz"))):05d}.npz';temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as f:np.savez_compressed(f,keys=np.array(pending_keys),vectors=np.stack(pending_values))
        temporary.replace(path);pending_keys.clear();pending_values.clear()
    with torch.inference_mode():
        for begin in range(0,len(order),128):
            ix=order[begin:begin+128];length=max(len(tokens[i]) for i in ix);raw=np.zeros((len(ix),length),dtype='i8')
            for row,i in enumerate(ix):raw[row,:len(tokens[i])]=tokens[i]
            ids=torch.tensor(raw,device=device);mask=ids!=0;hidden=model(input_ids=ids,attention_mask=mask).last_hidden_state.float()
            count=mask.sum(1);full=(hidden*mask[:,:,None]).sum(1)/count[:,None]
            tail_mask=mask&(torch.arange(length,device=device)[None]>=count[:,None]-16)
            tail=(hidden*tail_mask[:,:,None]).sum(1)/tail_mask.sum(1)[:,None]
            value=torch.cat([F.normalize(full,dim=-1),F.normalize(tail,dim=-1)],1).cpu().numpy().astype('f2')
            for i,v in zip(ix,value):cache[keys[i]]=v;pending_keys.append(keys[i]);pending_values.append(v)
            if len(pending_keys)>=2048:save();print('Contextual full instructions',begin+len(ix),'/',len(order),'seconds',round(time.monotonic()-started,1),flush=True)
    save();temporary=destination.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,signature=signature,ids=np.array([r['id'] for r in rows]),vectors=np.stack([cache[c.digest(r['instruction'].encode())] for r in rows]))
    temporary.replace(destination);print('Full-context language plus stopping-clause features complete',len(rows),flush=True)

if __name__=='__main__':main()
