"""Specialize the pretrained route model for the worst measured walking domain."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from tools.train_v20_wide_routes import inputs
from tools.probe_source_specific_experts import source
from tools.export_v18_walking_heading import ROOT,RouteUtility,apply_route_blend
from tools.probe_v21_grounded_energy import candidates
from tools.export_v21_grounded_energy import energy
from tools.probe_vehicle_visual_kernel import c,metrics,interval

def score(task):
    row,a,p,n=task;return c.score(apply_route_blend(a,p,n,.5),row['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic();train,public,raw,hashes=inputs();n=len(train);w=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);labels=np.array([source(r['id'])=='stanford' for r in train]);held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]])
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:lookup=dict(zip(z['groups'].tolist(),z['vectors'].astype('f4').reshape(-1,16,384).mean(1)))
    tx=np.stack([lookup[r['group']] for r in train]);tx/=np.maximum(1e-8,np.linalg.norm(tx,axis=1,keepdims=True))
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:
        q=z['vectors'][z['indices']].astype('f4').reshape(-1,16,384).mean(1);assert z['ids'].tolist()==[r['id'] for r in public]
    q/=np.maximum(1e-8,np.linalg.norm(q,axis=1,keepdims=True));gate=LogisticRegression(C=3,max_iter=200).fit(tx[~held]*5,labels[~held]);gate_accuracy=float(np.mean(gate.predict(tx[held]*5)==labels[held]));prob=gate.predict_proba(q*5)[:,1]
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());y=torch.tensor(np.load(ROOT/'.cache/navigation_route_utilities.npy')[np.array(info['row_to_physical'])],device=device);fi=torch.tensor(np.flatnonzero(labels&~held),device=device);hi=torch.tensor(np.flatnonzero(labels&held),device=device);states=[];predictions=[];histories=[]
    for seed,state0 in zip([5111,5121],w['states']):
        torch.manual_seed(seed);net=RouteUtility(x.shape[1]).to(device);net.load_state_dict(state0)
        def quality():
            net.eval();values=[]
            with torch.no_grad():
                for ix in hi.split(512):k=net(x[ix]).argmax(1);values.append(y[ix].gather(1,k[:,None]).cpu().numpy())
            return float(np.concatenate(values).mean()*100)
        baseline=quality();best=baseline;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.00003,weight_decay=.05);history=[];stale=0
        for epoch in range(18):
            net.train();losses=[]
            for ix in fi[torch.randperm(len(fi),device=device)].split(512):
                value=net(x[ix]);target=y[ix];loss=F.mse_loss(value,target-target.mean(1,keepdim=True))+.003*F.kl_div((value/.1).log_softmax(1),(target/.1).softmax(1),reduction='batchmean');opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            value=quality();item=dict(epoch=epoch+1,utility=value,initial=baseline,loss=float(np.mean(losses)));history.append(item)
            if value>best+.03:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Turning-domain expert',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        net.load_state_dict(state);net.eval()
        with torch.no_grad():predictions.append(torch.cat([net(v) for v in x[n:].split(512)]).cpu().numpy())
        states.append(state);histories.append(history)
    new=np.mean(predictions,axis=0)
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:basic=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:old=z['prediction']
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());p=w['prototypes'].numpy();nc=w['counts'].numpy();weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[0.,.25,.5,1.];tuning=[];policies=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for strength in options:
            logits=(basic+old+strength*prob[:,None]*(new-old))/2;base=[apply_route_blend(a,p[k],nc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))];pools=[candidates(a,p,nc,top) for a,top in zip(base,np.argsort(logits,axis=1)[:,-8:])];paths=np.stack([a for a,_ in pools]);counts=np.stack([b for _,b in pools]);anchor=np.stack([c.resampled(a,9) for a in base]);v=energy(weights,raw[n:],paths,counts,anchor);chosen=v.argmax(1);policies.append((base,paths,counts,chosen));value=float(np.mean(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]]) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Turning expert policy',strength,value,flush=True)
        option=int(np.argmax(tuning));base,paths,counts,chosen=policies[option];candidate=np.array(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:baseline=z['candidate']
    gain=candidate-baseline;report=dict(baseline_v40_walking=float(baseline.mean()),candidate=float(candidate.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),strength=options[option],tuning=tuning,gate_image_holdout_accuracy=gate_accuracy,domain_fitting_queries=len(fi),domain_held_queries=len(hi),histories=histories,scope='Navigation-pretrained route utility specialized on the worst measured source domain, with image-only source gate and training-only labels. Image-disjoint checkpoint/gate evaluation, exact complete V21 walking pipeline, paired reused official audit. V40 vehicle remains protected; hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v51_turning_domain_expert.json',report);torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],report=report),ROOT/'.cache/v51_turning_domain_expert.pt')
    with (ROOT/'.cache/v51_source_gate.pkl').open('wb') as f:pickle.dump(gate,f)
    np.savez_compressed(ROOT/'.cache/v51_turning_domain_public.npz',prediction=new,probability=prob,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
