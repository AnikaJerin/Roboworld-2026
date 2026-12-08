"""Explicit signed turn-budget supervision for the severe-turn failure group."""
import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.probe_v20_domain_utility import representations
from tools.export_v21_grounded_energy import energy
from tools.probe_v21_grounded_energy import candidates
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import c,metrics,interval

EDGES=np.array([.15,.4,.8,1.3,2.,3.2,5.])
class TurnPlan(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,16))
    def forward(self,x):return self.net(x).reshape(-1,2,8)

def budget(p):
    a=np.diff(p[...,2],axis=-1);return np.stack([np.maximum(a,0).sum(-1),np.maximum(-a,0).sum(-1)],-1)
def compatibility(logp,paths):
    bins=np.digitize(budget(paths),EDGES);return np.take_along_axis(logp[:,0,:],bins[:,:,0],axis=1)+np.take_along_axis(logp[:,1,:],bins[:,:,1],axis=1)
def score(task):
    r,a,p,n=task;return c.score(apply_route_blend(a,p,n,.5),r['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic();train,public,raw,hashes=inputs();n=len(train);w=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device)
    paths=np.stack([c.resampled(r['actions'],9) for r in train]);target=np.digitize(budget(paths),EDGES);y=torch.tensor(target,dtype=torch.long,device=device);held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fi=torch.tensor(np.flatnonzero(~held),device=device);hi=torch.tensor(np.flatnonzero(held),device=device);states=[];prob=[];histories=[]
    for seed in [4911,4921]:
        torch.manual_seed(seed);net=TurnPlan(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.08);best=np.inf;state=None;stale=0;history=[]
        for epoch in range(24):
            net.train();losses=[]
            for ix in fi[torch.randperm(len(fi),device=device)].split(512):
                v=net(x[ix]);loss=F.cross_entropy(v.reshape(-1,8),y[ix].reshape(-1));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval();values=[];correct=[]
            with torch.inference_mode():
                for ix in hi.split(512):v=net(x[ix]);values.append(float(F.cross_entropy(v.reshape(-1,8),y[ix].reshape(-1))));correct.append((v.argmax(-1)==y[ix]).float().mean().item())
            value=float(np.mean(values));item=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),held_nll=value,held_accuracy=float(np.mean(correct)));history.append(item)
            if value<best-.002:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Signed turn plan',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        net.load_state_dict(state);net.eval()
        with torch.inference_mode():prob.append(torch.cat([net(b).softmax(-1) for b in x[n:].split(512)]).cpu().numpy())
        states.append(state);histories.append(history)
    torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],histories=histories),ROOT/'.cache/v49_turn_plan_training.pt')
    logp=np.log(np.maximum(np.mean(prob,axis=0),1e-7));book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();pc=book['counts'].numpy();proto_budget=np.digitize(budget(p),EDGES);proto_logp=logp[:,0,proto_budget[:,0]]+logp[:,1,proto_budget[:,1]]
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=(logits+z['prediction'])/2
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[(0.,0.),(.005,0.),(.02,0.),(.05,0.),(.02,.005),(.02,.02)];tuning=[];policies=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for strength,critic_strength in options:
            value=logits+strength*proto_logp;base=[apply_route_blend(a,p[k],pc[k],.5) for a,k in zip(prior['actions'],value.argmax(1))];pools=[candidates(a,p,pc,order) for a,order in zip(base,np.argsort(value,axis=1)[:,-8:])];paths=np.stack([a for a,_ in pools]);counts=np.stack([b for _,b in pools]);anchor=np.stack([c.resampled(a,9) for a in base]);scores=energy(w,raw[n:],paths,counts,anchor)
            if critic_strength:scores+=critic_strength*compatibility(logp,paths)
            chosen=scores.argmax(1);policies.append((base,paths,counts,chosen));result=float(np.mean(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]]) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(result);print('Turn-plan policy',strength,critic_strength,result,flush=True)
        option=int(np.argmax(tuning));base,paths,counts,chosen=policies[option];new=np.array(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    gain=new-old;report=dict(baseline_v40_walking=float(old.mean()),candidate=float(new.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),selected=options[option],tuning=tuning,histories=histories,scope='Explicit signed turn-budget classification trained on all training instructions; image-disjoint held-out NLL selects checkpoints. Candidate utility and route critic receive turn-plan compatibility; tuning selects strength; exact paired reused official audit. Hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v49_turn_plan.json',report);torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],report=report),ROOT/'.cache/v49_turn_plan.pt');np.savez_compressed(ROOT/'.cache/v49_turn_plan_public.npz',logp=logp,candidate=new);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
