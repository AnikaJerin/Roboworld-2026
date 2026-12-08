"""Continuous coherent-route optimization with independent-critic vetoes.

Optimizes three smooth control offsets, not independent arbitrary actions. Two
critics propose changes; four separately trained critics can veto extrapolation.
All reported final navigation scores use the official evaluator.
"""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.probe_training_route_energy import RouteEnergy
from tools.probe_v20_domain_utility import public_inputs
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import c,metrics,interval

def optimize(weights,raw,paths,counts,anchor,penalty,device):
    x=torch.tensor(np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4'),device=device);nets=[]
    for state in weights['states']:
        net=RouteEnergy(x.shape[1]).to(device);net.load_state_dict(state);net.eval().requires_grad_(False);nets.append(net)
    result=[]
    for begin in range(0,len(x),256):
        end=min(begin+256,len(x));q=x[begin:end];p=torch.tensor(paths[begin:end],dtype=torch.float32,device=device);n=torch.tensor(counts[begin:end],dtype=torch.float32,device=device)[:,None];a=torch.tensor(anchor[begin:end],dtype=torch.float32,device=device)
        z=torch.zeros((len(q),3,3),device=device,requires_grad=True);opt=torch.optim.Adam([z],lr=.06)
        progress=torch.linspace(0,3,9,device=device);lo=progress.long().clamp(max=2);f=progress-lo
        with torch.no_grad():reference=torch.stack([net(q,p[:,None],a,n)[:,0] for net in nets])
        for step in range(40):
            controls=torch.cat([torch.zeros_like(z[:,:1]),z.tanh()*z.new_tensor([1.5,1.5,.6])],1);delta=controls[:,lo]*(1-f)[None,:,None]+controls[:,lo+1]*f[None,:,None];proposal=p+delta;value=torch.stack([net(q,proposal[:,None],a,n)[:,0] for net in nets]);gain=(value-reference).tanh();loss=-(gain.mean(0)-.5*gain.std(0,unbiased=False)).mean()+penalty*z.tanh().square().mean();opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():controls=torch.cat([torch.zeros_like(z[:,:1]),z.tanh()*z.new_tensor([1.5,1.5,.6])],1);delta=controls[:,lo]*(1-f)[None,:,None]+controls[:,lo+1]*f[None,:,None];result.append((p+delta).cpu().numpy())
    return np.concatenate(result)

def critic_gains(weights,raw,new,old,counts,anchor,device):
    x=torch.tensor(np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4'),device=device);output=[]
    for state in weights['states']:
        net=RouteEnergy(x.shape[1]).to(device);net.load_state_dict(state);net.eval().requires_grad_(False);values=[]
        with torch.no_grad():
            for begin in range(0,len(x),256):
                end=min(begin+256,len(x));p=torch.tensor(np.stack([old[begin:end],new[begin:end]],1),dtype=torch.float32,device=device);n=torch.tensor(np.stack([counts[begin:end],counts[begin:end]],1),dtype=torch.float32,device=device);a=torch.tensor(anchor[begin:end],dtype=torch.float32,device=device);v=net(x[begin:end],p,a,n);values.append((v[:,1]-v[:,0]).tanh().cpu().numpy())
        output.append(np.concatenate(values))
    return np.array(output)

def score(task):
    r,a,p,n=task;return c.score(apply_route_blend(a,p,n,1.),r['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];raw=public_inputs(rows)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:baseline=pickle.load(f)
    base=baseline['base'];paths=np.stack([c.resampled(a,9) for a in base]);counts=np.array([len(a) for a in base]);
    with np.load(ROOT/'.cache/v29_final_route_decision.npz') as z:pass
    # Recover the original V19 anchors used to train and deploy these critics.
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits+=z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();n=book['counts'].numpy();anchor=np.stack([c.resampled(apply_route_blend(a,p[k],n[k],.5),9) for a,k in zip(prior['actions'],logits.argmax(1))]);weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);guard=torch.load(ROOT/'.cache/v27_energy_ensemble.pt',map_location='cpu',weights_only=False);guard['mean']=weights['mean'];guard['scale']=weights['scale'];tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[None,.02,.1,.5];tuning=[];proposals=[];retention=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for penalty in options:
            if penalty is None:proposal=paths.copy();keep=np.zeros(len(rows),dtype=bool)
            else:
                proposal=optimize(weights,raw,paths,counts,anchor,penalty,device);gain=critic_gains(guard,raw,proposal,paths,counts,anchor,device);keep=(gain.mean(0)-gain.std(0)>.002);proposal[~keep]=paths[~keep]
            proposals.append(proposal);retention.append(float(np.mean(~keep)));value=float(np.mean(list(pool.map(score,[(rows[i],base[i],proposal[i],counts[i]) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Continuous planner',penalty,value,'retained',retention[-1],flush=True)
        option=int(np.argmax(tuning));proposal=proposals[option];new=np.array(list(pool.map(score,[(rows[i],base[i],proposal[i],counts[i]) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    gain=new-old;report=dict(baseline_v40_walking=float(old.mean()),candidate=float(new.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in rows])[audit]),penalty=options[option],tuning=tuning,retention_fraction=retention[option],scope='Three smooth bounded route-control offsets optimized against two critics, with four independent-seed critics vetoing unsupported changes. Exact incumbent detail retained via coarse offset interpolation. Tuning selects trust penalty; paired official reused audit. Hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v50_continuous_planning.json',report);np.savez_compressed(ROOT/'.cache/v50_continuous_planning_public.npz',paths=proposal,candidate=new);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
