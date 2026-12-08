"""Tune scorer ensembling and calibrated uncertainty vs exact V21 policy."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_training_route_energy import RouteEnergy
from tools.probe_v20_domain_utility import public_inputs
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def state_scores(weights,raw,paths,counts,anchor):
    x=torch.tensor(np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4'))
    p=torch.tensor(paths,dtype=torch.float32);n=torch.tensor(counts,dtype=torch.float32);a=torch.tensor(anchor,dtype=torch.float32);output=[]
    for state in weights['states']:
        model=RouteEnergy(x.shape[1]);model.load_state_dict(state);model.eval();values=[]
        with torch.inference_mode():
            for begin in range(0,len(x),512):
                end=min(begin+512,len(x));values.append(model(x[begin:end],p[begin:end],a[begin:end],n[begin:end]).numpy())
        output.append(np.concatenate(values))
    return np.array(output)


def combine(old,new,kind):
    if kind=='original':return old.mean(0)
    if kind=='new':return new.mean(0)
    values=np.concatenate([old,new])
    if kind=='all_raw':return values.mean(0)
    gain=np.tanh(values-values[:,:,:1]);mean=gain.mean(0)
    return mean-.5*gain.std(0) if kind=='all_cautious' else mean


def score(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics)


def main():
    torch.set_num_threads(3)
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];ids=[r['id'] for r in rows]
    old=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    new=torch.load(ROOT/'.cache/v27_energy_ensemble.pt',map_location='cpu',weights_only=False)
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();n=book['counts'].numpy()
    base=[apply_route_blend(a,p[k],n[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    anchor=np.stack([c.resampled(a,9) for a in base])
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:p=z['paths'];n=z['counts'];expected=z['scores'];baseline=z['candidate']
    raw=public_inputs(rows);old_scores=state_scores(old,raw,p,n,anchor);new_scores=state_scores(new,raw,p,n,anchor)
    assert np.max(np.abs(old_scores.mean(0)-expected))<1e-4
    tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    options=[('original',.5)]+[(kind,weight) for kind in ['new','all_raw','all_gain','all_cautious'] for weight in [.25,.5,.75]]
    tuning=[];choices=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind,weight in options:
            chosen=combine(old_scores,new_scores,kind).argmax(1);choices.append(chosen)
            tasks=[(rows[i],base[i],p[i,chosen[i]],n[i,chosen[i]],weight) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(pool.map(score,tasks,chunksize=8))));tuning.append(value);print('V21 ensemble tuning',kind,weight,value,flush=True)
        selected=int(np.argmax(tuning));chosen=choices[selected];kind,weight=options[selected]
        tasks=[(rows[i],base[i],p[i,chosen[i]],n[i,chosen[i]],weight) for i in np.flatnonzero(audit)]
        candidate=np.array(list(pool.map(score,tasks,chunksize=8)))
    delta=candidate-baseline;report=dict(kind=kind,weight=weight,baseline_v21=float(baseline.mean()),candidate=float(candidate.mean()),gain=float(delta.mean()),ci95=interval(delta,np.array([r['group'] for r in rows])[audit]),tuning=tuning,options=options,
        scope='V21 stage replaced on identical parent routes with four extra independently trained scorer seeds and training-weight averaging. All model snapshots from disjoint training holdout; tuning selects ensemble/uncertainty and blend; one official paired public audit. Reused public data and hidden score unknown.')
    c.atomic_json(ROOT/'reports/v27_energy_ensemble.json',report)
    np.savez_compressed(ROOT/'.cache/v27_energy_public.npz',ids=ids,old_scores=old_scores,new_scores=new_scores,chosen=chosen,baseline=baseline,candidate=candidate)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
