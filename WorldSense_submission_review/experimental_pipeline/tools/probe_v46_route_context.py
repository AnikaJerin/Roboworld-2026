"""Learn a route-plan visual residual and evaluate the exact complete pipeline."""
import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.probe_v20_domain_utility import representations
from tools.probe_v21_grounded_energy import candidates
from tools.export_v21_grounded_energy import energy
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import c,metrics,interval

class ContextResidual(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,512));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x)

def score(task):
    row,base,path,count=task
    return c.score(apply_route_blend(base,path,count,.5),row['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic()
    train,public,allraw,allhash=inputs();allrows=train+public;lookup={r['id']:i for i,r in enumerate(allrows)}
    with np.load(ROOT/'.cache/omnivla_grounding_inputs_headtail_g4096.npz') as z:ids=z['ids'].tolist();new=z['features'].astype('f4');hashes=z['hashes'].tolist()
    ix=np.array([lookup[rid] for rid in ids]);raw=allraw[ix].copy();del allraw;n=len(ids)-len(public);assert ids[n:]==[r['id'] for r in public]
    hidden,teacher=representations(raw,device);combined=np.c_[hidden,new];mean=combined[:n].mean(0);scale=combined[:n].std(0).clip(.02);x=torch.tensor(np.clip((combined-mean)/scale,-8,8).astype('f4'),device=device);del combined
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r');target=labels[np.array(info['row_to_physical'])[ix[:n]]];y=torch.tensor(target,device=device);t=torch.tensor(teacher,device=device)
    held=np.array([int(h[:8],16)%5==0 for h in hashes[:n]]);fi=torch.tensor(np.flatnonzero(~held),device=device);hi=torch.tensor(np.flatnonzero(held),device=device);baseline=float(y[hi].gather(1,t[hi].argmax(1)[:,None]).mean()*100);states=[];predictions=[];histories=[]
    for seed in [4611,4621]:
        torch.manual_seed(seed);net=ContextResidual(x.shape[1]).to(device);best=baseline;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.08);stale=0;history=[]
        for epoch in range(24):
            net.train();losses=[]
            for ix2 in fi[torch.randperm(len(fi),device=device)].split(256):
                residual=net(x[ix2]);value=t[ix2]+residual;truth=y[ix2]-y[ix2].mean(1,keepdim=True);loss=F.mse_loss(value,truth)+.005*F.kl_div((value/.1).log_softmax(1),(y[ix2]/.1).softmax(1),reduction='batchmean')+.03*residual.square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval();values=[]
            with torch.inference_mode():
                for j in hi.split(256):k=(t[j]+net(x[j])).argmax(1);values.append(y[j].gather(1,k[:,None]).cpu().numpy())
            value=float(np.concatenate(values).mean()*100);item=dict(epoch=epoch+1,utility=value,baseline=baseline,loss=float(np.mean(losses)));history.append(item)
            if value>best+.03:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Route-plan context',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=5:break
        net.load_state_dict(state);net.eval()
        with torch.inference_mode():predictions.append(torch.cat([net(b) for b in x[n:].split(256)]).cpu().numpy())
        states.append(state);histories.append(history)
    correction=np.mean(predictions,axis=0);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();nc=book['counts'].numpy();weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[0.,.25,.5,1.];tuning=[];policies=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for strength in options:
            logits=teacher[n:]+strength*correction;base=[apply_route_blend(a,p[k],nc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))];pools=[candidates(a,p,nc,top) for a,top in zip(base,np.argsort(logits,axis=1)[:,-8:])];paths=np.stack([a for a,_ in pools]);counts=np.stack([b for _,b in pools]);anchor=np.stack([c.resampled(a,9) for a in base]);value=energy(weights,raw[n:],paths,counts,anchor);chosen=value.argmax(1);policies.append((base,paths,counts,chosen));scores=list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]]) for i in np.flatnonzero(tune)],chunksize=8));tuning.append(float(np.mean(scores)));print('Full route context policy',strength,tuning[-1],flush=True)
        option=int(np.argmax(tuning));base,paths,counts,chosen=policies[option];candidate=np.array(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:baseline_score=z['candidate']
    gain=candidate-baseline_score;report=dict(baseline_v40_walking=float(baseline_score.mean()),candidate=float(candidate.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),strength=options[option],tuning=tuning,training_queries=n,held_queries=len(hi),histories=histories,scope='New visual conditioning on opening route plan plus destination; residual trained on deterministic training-only route sample, image-disjoint checkpoint selection. Exact V21 walking pipeline with updated prototype utility and candidate pool; V40 vehicle/routing preserved for any export. Public common-parent paired reused audit; hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v46_route_context.json',report);torch.save(dict(states=states,mean=mean,scale=scale,report=report),ROOT/'.cache/v46_route_context.pt');np.savez_compressed(ROOT/'.cache/v46_route_context_public.npz',ids=ids[n:],correction=correction,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
