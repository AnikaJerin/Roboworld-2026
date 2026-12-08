"""Decision-focused minimum-risk fine-tuning of the stronger existing route policy.

Start from pretrained incumbent component weights; preserve V21 as the exact
deployment fallback. This separates gains over a weak generator from gains
over the actual best policy.
"""
import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.export_v18_walking_heading import ROOT,RouteUtility,apply_route_blend
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def score(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics) if weight else c.score(base,row['actions'],metrics)


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic()
    train,public,raw,hashes=inputs();n=len(train)
    w=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);del raw
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());assert info['training_ids']==[r['id'] for r in train]
    labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r')[np.array(info['row_to_physical'])]
    y=torch.tensor(labels,device=device);held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    states=[];histories=[];public_values=[]
    for seed,initial in zip([2601,2602],w['states']):
        torch.manual_seed(seed);model=RouteUtility(x.shape[1]).to(device);model.load_state_dict(initial)
        teacher=RouteUtility(x.shape[1]).to(device);teacher.load_state_dict(initial);teacher.eval().requires_grad_(False)
        def quality():
            model.eval();values=[]
            with torch.inference_mode():
                for ix in torch.tensor(held).split(1024):
                    ix=ix.to(device);k=model(x[ix]).argmax(1);values.append(y[ix].gather(1,k[:,None]).cpu().numpy())
            return float(np.concatenate(values).mean()*100)
        initial_quality=quality();best=initial_quality;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0;history=[]
        opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.03)
        for epoch in range(10):
            model.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                ix=ix.to(device);value=model(x[ix]);target=y[ix];probability=F.softmax(value/.04,dim=-1)
                regret=(probability*(target.max(1,keepdim=True).values-target)).sum(1).mean()
                with torch.no_grad():prior=F.softmax(teacher(x[ix])/.04,dim=-1)
                retention=F.kl_div(F.log_softmax(value/.04,dim=-1),prior,reduction='batchmean')
                centered=target-target.mean(1,keepdim=True)
                loss=regret+.01*retention+.05*F.mse_loss(value,centered)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
            quality_value=quality();item=dict(epoch=epoch+1,expected_regret_loss=float(np.mean(losses)),clean_holdout_utility=quality_value,initial=initial_quality);history.append(item)
            if quality_value>best+.02:best=quality_value;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
            print('Incumbent minimum-risk policy',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=3:break
        model.load_state_dict(state);model.eval()
        with torch.inference_mode():public_values.append(torch.cat([model(b) for b in x[n:].split(1024)]).cpu().numpy())
        states.append(state);histories.append(history)
    prediction=np.mean(public_values,axis=0);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:base_logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:old_logits=z['prediction']
    paths=w['prototypes'].numpy();counts=w['counts'].numpy()
    base=[apply_route_blend(a,paths[k],counts[k],.5) for a,k in zip(prior['actions'],(base_logits+old_logits).argmax(1))]
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:p=z['paths'];nc=z['counts'];choice=z['choice']
    base=[apply_route_blend(a,p[i,k],nc[i,k],.5) for i,(a,k) in enumerate(zip(base,choice))]
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[('retain',0.)]+[(family,weight) for family in ['risk','risk_plus_base'] for weight in [.25,.5,.75,1.]];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for family,weight in options:
            chosen=(prediction+base_logits if family=='risk_plus_base' else prediction).argmax(1)
            tasks=[(public[i],base[i],paths[chosen[i]],counts[chosen[i]],weight) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(executor.map(score,tasks,chunksize=8))));tuning.append(value);print('Incumbent risk policy tune',family,weight,value,flush=True)
        family,weight=options[int(np.argmax(tuning))];chosen=(prediction+base_logits if family=='risk_plus_base' else prediction).argmax(1);scores=[]
        for amount in [0,weight]:
            tasks=[(public[i],base[i],paths[chosen[i]],counts[chosen[i]],amount) for i in np.flatnonzero(audit)]
            scores.append(np.array(list(executor.map(score,tasks,chunksize=8))))
    delta=scores[1]-scores[0];report=dict(family=family,weight=weight,baseline_v21=float(scores[0].mean()),candidate=float(scores[1].mean()),gain=float(delta.mean()),ci95=interval(delta,np.array([r['group'] for r in public])[audit]),tuning=tuning,options=options,histories=histories,
        scope='Minimum-risk training starts from the stronger incumbent navigation route component; exact V21 policy retained as a deployment fallback. Full training utility supervision; image-group-disjoint holdout chooses checkpoints; tuning selects decision and blend; paired official public audit reused. No guaranteed hidden gain.')
    c.atomic_json(ROOT/'reports/v26_incumbent_risk.json',report)
    torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],prototypes=w['prototypes'],counts=w['counts'],dimensions=w['dimensions'],report=report),ROOT/'.cache/v26_incumbent_risk.pt')
    np.savez_compressed(ROOT/'.cache/v26_incumbent_risk_public.npz',ids=[r['id'] for r in public],prediction=prediction,chosen=chosen,baseline=scores[0],candidate=scores[1])
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)


if __name__=='__main__':main()
