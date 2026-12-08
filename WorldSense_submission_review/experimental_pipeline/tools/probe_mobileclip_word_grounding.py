"""Replace the existing word correction using contextual paired language/image grounding."""
import copy,json,pickle,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from vendor import worldnav_metrics as metrics

OPTIONS=[('retain',0),('replace',.25),('replace',.5),('replace',1.),('reweight',.75),('reweight',1.)]

class ContextGrounding(nn.Module):
    def __init__(self,regions=3):
        super().__init__()
        self.shared=nn.Linear(512,96,bias=False);nn.init.orthogonal_(self.shared.weight)
        self.norm=nn.LayerNorm(96)
        self.query=nn.Linear(165,96)
        self.position=nn.Parameter(torch.randn(regions,96)*.03)
        self.word_position=nn.Parameter(torch.randn(16,96)*.025)
        self.steps=nn.Parameter(torch.randn(8,96)*.04)
        self.text_attention=nn.MultiheadAttention(96,4,batch_first=True)
        self.motion=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,3))
        self.log_temperature=nn.Parameter(torch.tensor(math.log(20.)))
    def forward(self,image,tokens,prior):
        # Shared pretrained space grounds contextual object words in left/right views.
        image=image.float();tokens=tokens.float()
        affinity=torch.einsum('btd,bvd->btv',tokens,image)*self.log_temperature.exp().clamp(2,100)
        words=self.norm(self.shared(tokens))+self.word_position
        regions=self.norm(self.shared(image))+self.position
        evidence=words+affinity.softmax(-1)@regions
        query=self.query(prior)[:,None]+self.steps
        grounded=self.text_attention(query,evidence,evidence,need_weights=False)[0]
        return self.motion(torch.cat([query,grounded],-1))
    def initialize(self):
        old=torch.load(ROOT/'spatialforge_v15/assets/word.pt',map_location='cpu',weights_only=True)
        state=self.state_dict()
        for name,value in old.items():
            if name in state and value.shape==state[name].shape:state[name]=value
        state['word_position']=F.interpolate(old['word_position'].T[None],size=16,mode='linear',align_corners=False)[0].T
        pos=old['position'].reshape(4,4,96)
        state['position']=old['position'] if len(self.position)==16 else torch.stack([pos.mean((0,1)),pos[:,:2].mean((0,1)),pos[:,2:].mean((0,1))])
        self.load_state_dict(state)
        nn.init.zeros_(self.motion[-1].weight);nn.init.zeros_(self.motion[-1].bias)

def loss_function(delta,base,target):
    pred=base+delta
    error=(pred[:,:,:2]-target[:,:,:2]).norm(dim=-1)
    extent=target[:,:,:2].norm(dim=-1).amax(1).clamp_min(.5)
    heading=(1-torch.cos(2*(pred[:,:,2]-target[:,:,2]))).mean(1)
    return (error.mean(1)/extent+.35*error[:,-1]/extent+.25*heading).mean()

def evaluate(task):
    row,old,new,previous=task
    path=c.integrate(old);t=np.linspace(0,1,len(path));out=[]
    for mode,w in OPTIONS:
        if mode=='retain':actions=old
        else:
            value=.375*(new-previous)*w if mode=='replace' else w*new-.375*previous
            difference=np.pad(value,((1,0),(0,0)))*[2.7,2.7,2]
            p=path.copy()
            for axis in range(3):p[:,axis]+=np.interp(t,np.linspace(0,1,9),difference[:,axis])
            actions=c.decode(p,len(old))
        out.append(c.score(actions,row['actions'],metrics))
    return out

def main():
    torch.set_num_threads(3)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    active=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text());limit=active.get('limit',5120)
    ti=json.loads((ROOT/'.cache/mobileclip2/token_active.json').read_text());train,public=selected_rows(limit);rows=train+public
    assert ti['ids']==[r['id'] for r in rows]
    with np.load(active['path']) as d:
        hashes=d['hashes']
        if limit:image=torch.tensor(d['vision']).to(device)
    if not limit:
        dense=json.loads((ROOT/'.cache/mobileclip2/dense_active.json').read_text())['index'];vectors={}
        for path in sorted({v[0] for v in dense.values()}):
            with np.load(path) as d:
                for h,v in zip(d['hashes'],d['vectors']):vectors[str(h)]=v
        image=torch.tensor(np.stack([vectors[str(h)] for h in hashes])).to(device);del vectors
    token=torch.tensor(np.concatenate([np.load(p,allow_pickle=False) for p in sorted(Path(ti['folder']).glob('*.npy'))])).to(device)
    assert len(token)==len(rows)
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in rows);encoded=pre['base'].predict(tx)
    prior=torch.tensor(np.c_[pre['svd'].transform(tx)/pre['scale'],encoded],dtype=torch.float32,device=device)
    base=[]
    for v in encoded:
        xy=np.sinh(v[:18].reshape(9,2).clip(-5,5));xy-=xy[:1]
        yaw=np.unwrap(np.arctan2(v[18:27],v[27:36]));yaw-=yaw[0]
        base.append(np.c_[xy,yaw][1:]/[3,3,2])
    base=torch.tensor(np.array(base),dtype=torch.float32,device=device);targets=torch.tensor(np.stack([c.resampled(r['actions'],9)[1:]/[3,3,2] for r in train]),dtype=torch.float32,device=device)
    n=len(train);mask=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=torch.tensor(np.flatnonzero(~mask),device=device);held=torch.tensor(np.flatnonzero(mask),device=device)
    print('Contextual grounding training:',n,'instructions on',device,flush=True)
    states=[];predictions=[];histories=[]
    for seed in [829,523]:
        torch.manual_seed(seed);net=ContextGrounding(regions=image.shape[1]);net.initialize();net.to(device);optimizer=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.03)
        best=np.inf;state=None;stale=0;history=[]
        checkpoint=ROOT/f'.cache/context_grounding_{limit or "full"}_{seed}_last.pt';start_epoch=0
        if checkpoint.exists():
            ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert ck['input_ids_hash']==c.digest(json.dumps(ti['ids']).encode())
            net.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);best=ck['best'];state=ck['best_state'];history=ck['history'];stale=ck['stale'];start_epoch=ck['epoch']
            torch.set_rng_state(ck['rng'])
            if device.type=='mps' and ck.get('mps_rng') is not None:torch.mps.set_rng_state(ck['mps_rng'])
        for epoch in range(start_epoch,20):
            if stale>=4:break
            net.train();losses=[]
            for ix in fit[torch.randperm(len(fit),device=device)].split(256):
                delta=net(image[ix],token[ix],prior[ix]);loss=loss_function(delta,base[ix],targets[ix])
                assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);optimizer.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.inference_mode():
                val=float(np.mean([float(loss_function(net(image[ix],token[ix],prior[ix]),base[ix],targets[ix])) for ix in held.split(512)]))
            history.append(dict(epoch=epoch+1,training=float(np.mean(losses)),holdout=float(val)));print(seed,history[-1],flush=True)
            if val<best-.001:best=val;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            staged=checkpoint.with_suffix('.upload')
            torch.save(dict(input_ids_hash=c.digest(json.dumps(ti['ids']).encode()),model=net.state_dict(),optimizer=optimizer.state_dict(),best=best,best_state=state,history=history,stale=stale,epoch=epoch+1,rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None),staged)
            staged.replace(checkpoint)
            if stale>=4:break
        net.load_state_dict(state);net.eval()
        with torch.inference_mode():predictions.append(torch.cat([net(image[i:i+256],token[i:i+256],prior[i:i+256]) for i in range(n,len(rows),256)]).cpu().numpy())
        states.append(state);histories.append(history)
    new=np.mean(predictions,axis=0)
    with np.load(ROOT/'spatialforge_v15/assets/word_validation.npz') as d:old=d['residual']
    validation=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:scores=np.array(list(pool.map(evaluate,zip(public,validation['actions'],new,old),chunksize=8)))
    tune=np.array(validation['tune']);audit=np.array(validation['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    group=np.array([r['group'] for r in public])[audit];blocks=[gain[group==g] for g in np.unique(group)];ix=np.random.default_rng(829).integers(len(blocks),size=(3000,len(blocks)))
    boot=np.array([v.sum() for v in blocks])[ix].sum(1)/np.array([len(v) for v in blocks])[ix].sum(1)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),policy=OPTIONS[choice],options=OPTIONS,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,training_instructions=n,scope='Contextual paired word-to-region grounding replaces the existing word-correction component, using the exact V15 replacement protocol and a tuning-selected component strength. Public baseline is 49.728183 proxy; trained V15 predictions unavailable. Public audit reused; hidden score unknown.')
    c.atomic_json(ROOT/f'reports/mobileclip_word_grounding_{limit or "full"}.json',report);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)
    torch.save(dict(states=states,policy=report['policy']),ROOT/f'.cache/mobileclip_word_grounding_{limit or "full"}.pt')
    np.savez_compressed(ROOT/f'.cache/mobileclip_word_grounding_{limit or "full"}_public.npz',residual=new,scores=scores)

if __name__=='__main__':main()
