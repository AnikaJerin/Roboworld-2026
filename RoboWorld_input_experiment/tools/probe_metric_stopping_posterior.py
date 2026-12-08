"""Choose a stopping radius by expected competition score under held-out calibrated uncertainty."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.prepare_navigation_route_utilities import pack
from tools.worldnav_metric_decision import Routes
from tools.paired_route_utility import paired_utility
from tools.probe_vehicle_visual_kernel import interval
from vendor import worldnav_metrics as metrics

BETAS=[0.,.25,.5,.75,1.]
QUANTILES=np.linspace(.05,.95,11)

def decide(baselines,prediction,residual_quantiles,device):
    references=[];candidates=[];nc=18;nr=11
    for base,mu in zip(baselines,prediction):
        p=c.integrate(base);endpoint=float(np.linalg.norm(p[-1,:2]));extent=max(.1,float(np.linalg.norm(p[:,:2],axis=1).max()));kind=int(endpoint<.25*extent);current=max(.1,extent if kind else endpoint)
        radius=np.exp(np.clip(mu[kind]+residual_quantiles[:,kind],np.log(.05),np.log(40)));ratio=radius/current
        for scale in np.clip(ratio,.1,10.):
            q=p.copy();q[:,:2]*=scale;references.append(c.decode(q,len(base)))
        scales=np.r_[.5,.65,.8,1.2,1.5,2.,np.clip(ratio,.5,2.)];candidates.append(base)
        for scale in scales:
            q=p.copy();q[:,:2]*=scale;candidates.append(c.decode(q,len(base)))
    p={k:torch.tensor(v,device=device) for k,v in pack(Routes(candidates)).items()};r={k:torch.tensor(v,device=device) for k,v in pack(Routes(references)).items()}
    values=[]
    for begin in range(0,len(baselines)*nc*nr,4096):
        linear=torch.arange(begin,min(begin+4096,len(baselines)*nc*nr),device=device);episode=linear//(nc*nr);ci=episode*nc+(linear//nr)%nc;ri=episode*nr+linear%nr;values.append(paired_utility({k:v[ci] for k,v in p.items()},{k:v[ri] for k,v in r.items()}).cpu().numpy())
    matrix=np.concatenate(values).reshape(len(baselines),nc,nr);posterior=matrix.mean(2)
    # Add an explicit input-only prior mass on the retained route, never a ground-truth route.
    base_ref={k:torch.tensor(v,device=device) for k,v in pack(Routes(baselines)).items()};values=[]
    for begin in range(0,len(candidates),4096):
        ci=torch.arange(begin,min(begin+4096,len(candidates)),device=device);ri=ci//nc;values.append(paired_utility({k:v[ci] for k,v in p.items()},{k:v[ri] for k,v in base_ref.items()}).cpu().numpy())
    trust=np.concatenate(values).reshape(len(baselines),nc);choices=[];selected=[]
    for beta in BETAS:
        choice=(beta*trust+(1-beta)*posterior).argmax(1);choices.append(choice);selected.append([candidates[i*nc+int(j)] for i,j in enumerate(choice)])
    return selected,np.array(choices)

def score(task):
    row,actions=task;return c.score(actions,row['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0);n=len(train);rows=train+public;ids=[r['id'] for r in rows]
    with (ROOT/'.cache/grounded_stopping_signal.pkl').open('rb') as f:ck=pickle.load(f)
    model=ck['model']
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:assert z['ids'].tolist()==ids;ground=z['features'].astype('f4');hashes=z['hashes'][:n]
    held=np.flatnonzero([int(h[:8],16)%20==0 for h in hashes])
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:vectors=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in train);lexical=(pre['svd'].transform(tx)/pre['scale']).astype('f4');raw=np.c_[language[held],np.stack([vectors[mapping[train[i]['id']]] for i in held]),lexical[held]]
    if model['family']=='grounded':raw=np.c_[raw,ground[held]]
    predicted=np.clip((raw-model['mean'])/model['std'],-8,8)@model['coef']+model['ymean'];target=[]
    for i in held:
        p=c.integrate(train[i]['actions']);target.append([np.log(max(.1,np.linalg.norm(p[-1,:2]))),np.log(max(.1,np.linalg.norm(p[:,:2],axis=1).max()))])
    residual_quantiles=np.quantile(np.array(target)-predicted,QUANTILES,axis=0)
    with np.load(ROOT/'.cache/grounded_stopping_signal_public.npz') as z:assert z['ids'].tolist()==ids[n:];prediction=z['prediction']
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());selected,choices=decide(prior['actions'],prediction,residual_quantiles,device)
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array([list(pool.map(score,[(r,a) for r,a in zip(public,actions)],chunksize=8)) for actions in selected]).T
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,-1]
    report=dict(baseline=float(scores[audit,-1].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),prior_mass=BETAS[choice],choice=choice,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),residual_quantiles=residual_quantiles.tolist(),scope='Learned input-only stopping distance, calibrated uncertainty from training image-group holdout, expected approximate official competition utility with exact official final scoring. Replaces the older exponential distance surrogate with route-fidelity, excess-travel, heading and pose terms. Public comparator is older walking proxy; hidden gain unknown.')
    c.atomic_json(ROOT/'reports/metric_stopping_posterior.json',report)
    with (ROOT/'.cache/metric_stopping_posterior.pkl').open('wb') as f:pickle.dump(dict(model=model,residual_quantiles=residual_quantiles,choice=choice,report=report),f)
    with (ROOT/'.cache/metric_stopping_posterior_public.pkl').open('wb') as f:pickle.dump(dict(ids=ids[n:],selected=selected,choices=choices,scores=scores),f)
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
