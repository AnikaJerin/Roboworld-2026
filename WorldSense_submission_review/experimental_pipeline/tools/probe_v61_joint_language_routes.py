"""Jointly adapt contextual language and a continuous, metric-trained route policy.

Unlike the 6K fixed-prototype V57 pilot, use all 86K training instructions,
17-waypoint coherent trajectories, and an already-positive full-data initializer.
"""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from transformers import BertConfig,BertModel
from tokenizers import Tokenizer
from safetensors.torch import load_file
from tools.probe_v58_multimodal_routes import MixtureRoutes,metric_objective,infer as old_infer,encode,decode,blend,N,D,K,ROOT,c,metrics,interval,inputs,pack,tensor_pack,Routes,paired_utility,score

class JointRoutes(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        for p in base.parameters():p.requires_grad_(False)
        assets=ROOT/'spatialforge_v16/assets';config=BertConfig.from_json_file(str(assets/'language_config.json'));config._attn_implementation='eager';self.language=BertModel(config)
        result=self.language.load_state_dict(load_file(str(assets/'language.safetensors')),strict=False);assert not [k for k in result.missing_keys if not k.startswith('pooler')]
        for p in self.language.parameters():p.requires_grad_(False)
        for layer in self.language.encoder.layer[-2:]:
            for p in layer.parameters():p.requires_grad_(True)
        self.query=nn.Linear(D,4*384);self.attention=nn.MultiheadAttention(384,4,batch_first=True)
        self.context=nn.Sequential(nn.Linear(1536,512),nn.GELU(),nn.Dropout(.2))
        self.delta=nn.Linear(512,K*D);self.probability=nn.Linear(512,K)
        for layer in [self.delta,self.probability]:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def forward(self,x,s,tokens):
        self.base.eval();old,logits=self.base(x,s);mask=tokens!=0
        hidden=self.language(input_ids=tokens,attention_mask=mask).last_hidden_state
        q=self.query(s).reshape(-1,4,384);h=self.attention(q,hidden,hidden,key_padding_mask=~mask,need_weights=False)[0].flatten(1);h=self.context(h)
        return old+.5*self.delta(h).reshape(-1,K,D).tanh(),logits+self.probability(h)

@torch.no_grad()
def infer(net,x,s,tokens):
    net.eval();values=[];logits=[]
    for begin in range(0,len(x),64):
        p,l=net(x[begin:begin+64],s[begin:begin+64],tokens[begin:begin+64]);values.append(p.cpu().numpy());logits.append(l.cpu().numpy())
    return np.concatenate(values),np.concatenate(logits)

def main():
    torch.set_num_threads(3);torch.manual_seed(6111);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');start=time.monotonic();print('Joint contextual language, full-data continuous route risk',device,flush=True)
    train,public,raw,hashes=inputs();nt=len(train);saved=torch.load(ROOT/'.cache/v60_metric_routes_seed6011.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:oldpoints=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in oldpoints]);s=torch.tensor(encode(points,counts),device=device)
    y=torch.tensor(encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train])),device=device)
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();tokens=np.zeros((len(x),96),dtype='i8')
    for i,t in enumerate(tokenizer.encode_batch([r['instruction'] for r in train+public])):
        v=t.ids if len(t.ids)<=96 else t.ids[:48]+t.ids[-48:];tokens[i,:len(v)]=v
    tokens=torch.tensor(tokens,device=device);held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]]);fi=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,min(768,len(hi))).astype(int)]
    refs=tensor_pack(pack(Routes([r['actions'] for r in train])),device)
    base=MixtureRoutes(x.shape[1]);base.load_state_dict(saved['best_state']);net=JointRoutes(base).to(device)
    language=[p for n,p in net.named_parameters() if p.requires_grad and n.startswith('language.')];other=[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('language.')]
    opt=torch.optim.AdamW([{'params':language,'lr':2e-6},{'params':other,'lr':5e-5}],weight_decay=.08)
    def quality():
        v,l=infer(net,x[hi],s[hi],tokens[hi]);chosen=l.argmax(1);p,n=decode(v[np.arange(len(hi)),chosen]);actions=[c.decode(a,int(k)) for a,k in zip(p,n)]
        return float(paired_utility(tensor_pack(pack(Routes(actions)),device),{name:v[hi] for name,v in refs.items()}).mean()*100)
    initial=quality();best=initial;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};history=[];stale=0;stop=False
    print('Joint language starting held utility',initial,flush=True)
    for epoch in range(2):
        order=np.random.default_rng(6111+epoch).permutation(fi);losses=[]
        for begin in range(0,len(order),64):
            net.train();ix=order[begin:begin+64];p,l=net(x[ix],s[ix],tokens[ix]);loss=metric_objective(p,l,y[ix],{name:v[ix] for name,v in refs.items()});assert torch.isfinite(loss);opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(language+other,1);assert torch.isfinite(norm);opt.step();losses.append(float(loss.detach()))
            if begin%4096==0:print('Joint language training',epoch+1,begin,'/',len(order),'loss',losses[-1],'seconds',round(time.monotonic()-start),flush=True)
            if (begin+len(ix))%8192==0 or begin+len(ix)==len(order):
                value=quality();item=dict(epoch=epoch+1,cursor=begin+len(ix),held=value,initial=initial,seconds=round(time.monotonic()-start));history.append(item);print('Joint language held',item,flush=True)
                if value>best+.03:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
                else:stale+=1
                torch.save(dict(best_state=state,state=net.state_dict(),optimizer=opt.state_dict(),history=history,mean=saved['mean'],scale=saved['scale']),ROOT/'.cache/v61_joint_language.pt')
                if stale>=3:stop=True;break
        if stop:break
    net.load_state_dict(state);v,l=infer(net,x[nt:],s[nt:],tokens[nt:]);choice=l.argmax(1);p,n=decode(v[np.arange(len(public)),choice])
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(masks['tune']);audit=np.array(masks['audit'])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    weights=[0.,.25,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w in weights:
            value=float(np.mean(list(pool.map(score,[(public[i],anchors[i],p[i],n[i],w) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Joint full-policy tuning',w,value,flush=True)
        weight=weights[int(np.argmax(tuning))];new=np.array(list(pool.map(score,[(public[i],anchors[i],p[i],n[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    with np.load(ROOT/'.cache/v60_metric_routes_public_seed6011.npz') as z:previous=z['candidate']
    gain=new-old;ci=interval(gain,np.array([r['group'] for r in public])[audit]);report=dict(initial_held=initial,best_held=best,history=history,baseline_walking=float(old.mean()),candidate_walking=float(new.mean()),gain=float(gain.mean()),ci95=ci,gain_vs_v60=float((new-previous).mean()),ci95_vs_v60=interval(new-previous,np.array([r['group'] for r in public])[audit]),weight=weight,tuning=tuning,training_instructions=nt,fit_instructions=len(fi),export_supported=bool(best>initial and gain.mean()>0 and ci[0]>0),scope='Joint last-two-layer MiniLM language adaptation and learned contextual token attention; full 86K training data and continuous 17-waypoint risk objective. Strong V60 initializer; image-held checkpoints; reused public/common-parent audit, hidden score unknown.')
    c.atomic_json(ROOT/'reports/v61_joint_language.json',report);np.savez_compressed(ROOT/'.cache/v61_joint_language_public.npz',paths=p,counts=n,choice=choice,candidate=new,baseline=old)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
