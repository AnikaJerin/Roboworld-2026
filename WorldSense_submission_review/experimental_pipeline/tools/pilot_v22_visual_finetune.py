"""Bounded visual-language encoder adaptation, not a frozen-feature selector sweep.

Fine-tune the last two pretrained language-conditioned visual blocks and goal
compression on dense route-utility supervision. Earlier blocks stay frozen and
cached. A clean image-group training holdout gates public evaluation.
"""
import io,json,time,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import zipfile
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.prepare_omnivla_grounding import destination_prompt
from tools.omnivla_navigation_encoder import create_policy,preprocess
from tools.train_v20_wide_routes import inputs
from tools.export_v18_walking_heading import RouteUtility

FOLDER=ROOT/'.cache/v22_visual_pilot'


class LateVisualAdapter(nn.Module):
    def __init__(self,policy,weights):
        super().__init__()
        self.blocks=nn.ModuleList(list(policy.film_model.residual_blocks[6:]))
        self.intermediate=policy.film_model.intermediate_feature_extractor
        self.film=policy.film_model.film_param_generator
        self.compress=policy.compress_goal_enc_lan
        self.text_adapter=nn.Linear(512,512)
        nn.init.zeros_(self.text_adapter.weight);nn.init.zeros_(self.text_adapter.bias)
        self.heads=nn.ModuleList()
        for state in weights['states']:
            net=RouteUtility(weights['dimensions']);net.load_state_dict(state);net.eval().requires_grad_(False);self.heads.append(net)
        for block in self.blocks:block.requires_grad_(True)
        self.compress.requires_grad_(True)
        self.register_buffer('mean',torch.tensor(weights['mean'],dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(weights['scale'],dtype=torch.float32))

    def forward(self,stage,text,raw):
        x=stage.float();b=len(x);d=x.shape[-1]
        params=self.film(text.float()).view(b,8,2,128)[:,6:]+self.text_adapter(text.float()).view(b,2,2,128)
        coord=torch.linspace(-1,1,d,device=x.device);xx=coord.expand(b,1,d,d);yy=coord.view(d,1).expand(b,1,d,d)
        for i,block in enumerate(self.blocks):x=block(torch.cat([x,xx,yy],1),params[:,i,0],params[:,i,1])
        language=self.compress(self.intermediate(x).flatten(1))
        value=torch.cat([raw[:,:1152],language,raw[:,2176:]],1)
        normalized=((value-self.mean)/self.scale).clamp(-8,8)
        return torch.stack([head(normalized) for head in self.heads]).mean(0),language


def prepare(rows,policy,device):
    FOLDER.mkdir(exist_ok=True);ids=[r['id'] for r in rows]
    signature=c.digest(json.dumps(['late-film-pilot-v1',ids,c.digest((ROOT/'.cache/model_weights/omnivla-edge.pth').read_bytes())]).encode())
    metadata=FOLDER/'stage.json';destination=FOLDER/'stage.npy';start=0
    if metadata.exists():
        state=json.loads(metadata.read_text());assert state['signature']==signature;start=state['offset']
    if start==len(rows):return np.load(destination,mmap_mode='r'),np.load(FOLDER/'text.npy')
    text_path=next((ROOT/'.cache/omnivla_grounding').glob('*/text_vectors.pt'))
    words=torch.load(text_path,map_location='cpu',weights_only=True)
    text=np.stack([words[destination_prompt(r['instruction'])].numpy() for r in rows]).astype('f4');np.save(FOLDER/'text.npy',text)
    wanted=set(ids);photos={};id_hash={}
    for split in ['train','val_seen']:
        for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts'/split).glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                for part in json.loads(z.read('_manifest.json'))['parts']:
                    rid=part['parent'].rsplit('/',1)[-1]
                    if part['name']=='0.jpg' and rid in wanted:
                        h=part['sha256'];id_hash[rid]=h
                        if h not in photos:photos[h]=z.read(part['key'])
        print('Visual pilot RGBs ready',split,len(id_hash),'/',len(ids),flush=True)
    assert set(id_hash)==wanted
    stage=np.lib.format.open_memmap(destination,mode='r+' if start else 'w+',dtype='f2',shape=(len(rows),128,28,28))
    started=time.monotonic()
    with torch.inference_mode():
        for begin in range(start,len(rows),16):
            group=rows[begin:begin+16];images=[]
            for r in group:
                with Image.open(io.BytesIO(photos[id_hash[r['id']]])) as im:images.append(im.convert('RGB'))
            x=policy.film_model.initial_feature_extractor(preprocess(images,224).to(device))
            t=torch.tensor(text[begin:begin+len(group)],device=device);params=policy.film_model.film_param_generator(t).view(len(group),8,2,128)
            d=x.shape[-1];coord=torch.linspace(-1,1,d,device=device);xx=coord.expand(len(x),1,d,d);yy=coord.view(d,1).expand(len(x),1,d,d)
            for i,block in enumerate(policy.film_model.residual_blocks[:6]):x=block(torch.cat([x,xx,yy],1),params[:,i,0],params[:,i,1])
            end=begin+len(group);stage[begin:end]=x.cpu().numpy().astype('f2')
            if end%256==0 or end==len(rows):
                stage.flush();c.atomic_json(metadata,dict(signature=signature,offset=end));print('Frozen early visual blocks',end,'/',len(rows),'seconds',round(time.monotonic()-started),flush=True)
    return stage,text


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    assert device.type!='cpu','Use GPU for bounded fine-tuning pilot'
    pilot,public=selected_rows(2048);rows=pilot+public;ids=[r['id'] for r in rows];n=len(pilot)
    all_train,all_public,all_raw,hashes=inputs();all_ids=[r['id'] for r in all_train+all_public];mapping={rid:i for i,rid in enumerate(all_ids)};ix=[mapping[rid] for rid in ids]
    raw=torch.tensor(all_raw[ix],device=device);selected_hashes=[hashes[i] for i in ix];del all_raw
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());assert info['training_ids']==all_ids[:len(all_train)]
    labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r')
    target=torch.tensor(labels[np.array(info['row_to_physical'])[ix[:n]]],device=device)
    held=np.array([int(h[:8],16)%20==0 for h in selected_hashes[:n]]);fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    policy=create_policy(device);stage,text=prepare(rows,policy,device)
    weights=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    model=LateVisualAdapter(policy,weights).to(device);del policy
    # Evaluation mode freezes batch normalization statistics and pretrained dropout;
    # selected convolutions/compression still receive gradients.
    model.eval();words=torch.tensor(text,device=device)
    def batch(indices):return torch.tensor(np.asarray(stage[indices]).copy(),dtype=torch.float32,device=device)
    def quality():
        values=[]
        with torch.inference_mode():
            for indices in np.array_split(held,max(1,int(np.ceil(len(held)/16)))):
                value,_=model(batch(indices),words[indices],raw[indices]);choice=value.argmax(1)
                values.append(target[indices].gather(1,choice[:,None]).cpu().numpy())
        return float(np.concatenate(values).mean()*100)
    initial=quality();best=initial;best_state=None;stale=0;history=[];started=time.monotonic()
    opt=torch.optim.AdamW([dict(params=model.blocks.parameters(),lr=2e-5),dict(params=model.compress.parameters(),lr=5e-6),dict(params=model.text_adapter.parameters(),lr=1e-4)],weight_decay=.01)
    print('Visual adaptation pilot',dict(training=len(fit),heldout=len(held),initial_holdout=initial),flush=True)
    for epoch in range(6):
        order=np.random.default_rng(2209+epoch).permutation(fit);losses=[]
        for begin in range(0,len(order),16):
            indices=order[begin:begin+16];value,language=model(batch(indices),words[indices],raw[indices]);t=target[indices];center=t-t.mean(1,keepdim=True)
            weight=1+4*torch.sigmoid((t-t.max(1,keepdim=True).values+.1)/.04)
            loss=((value-center).square()*weight).mean()+.001*F.kl_div(F.log_softmax(value/.08,dim=-1),F.softmax(t/.08,dim=-1),reduction='batchmean')
            loss=loss+.0001*((language-raw[indices,1152:2176])/model.scale[1152:2176]).square().mean()
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);opt.step();losses.append(float(loss.detach()))
        score=quality();item=dict(epoch=epoch+1,loss=float(np.mean(losses)),heldout_utility=score,initial=initial,seconds=time.monotonic()-started);history.append(item)
        if score>best+.05:best=score;best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()});stale=0
        else:stale+=1
        torch.save(dict(state=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,best_state=best_state,best=best,initial=initial,history=history,ids=ids),FOLDER/'last.pt')
        print('Visual-language encoder fine-tune',item,flush=True)
        if stale>=2:break
    report=dict(initial_holdout_utility=initial,best_holdout_utility=best,holdout_gain=best-initial,training_instructions=len(fit),holdout_instructions=len(held),public_evaluation_started=False,history=history,
        scope='Bounded pilot: adapt two pretrained language-conditioned visual blocks, goal compression and zero-initialized text-to-FiLM adapter with dense route-utility supervision. Earlier frozen blocks cached. Image-hash-disjoint training holdout; no public reference labels in training or checkpoint selection. Holdout utility is not a public or live navigation score.')
    c.atomic_json(ROOT/'reports/v22_visual_finetune_pilot.json',report)
    if best_state is not None and best>initial+.1:
        model.load_state_dict(best_state);values=[]
        with torch.inference_mode():
            for begin in range(n,len(rows),16):
                indices=np.arange(begin,min(begin+16,len(rows)));value,_=model(batch(indices),words[indices],raw[indices]);values.append(value.cpu().numpy())
        np.savez_compressed(FOLDER/'public_prediction.npz',ids=ids[n:],prediction=np.concatenate(values))
        torch.save(dict(state=best_state,report=report),FOLDER/'best.pt')
        print('Pilot passed clean training holdout gate; public predictions cached for separate official evaluation',flush=True)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
