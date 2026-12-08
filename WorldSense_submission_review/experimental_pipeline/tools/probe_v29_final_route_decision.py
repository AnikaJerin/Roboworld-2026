"""Rank exact deployment routes, eliminating post-selection blend mismatch."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.measure_v27_energy_ensemble import state_scores
from tools.probe_v20_domain_utility import public_inputs
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics

BLENDS=[.25,.5,.75,1.]


def prepare(task):
    parent,incumbent,paths,counts=task
    features=[c.resampled(incumbent,9)];lengths=[len(incumbent)]
    for weight in BLENDS:
        for path,count in zip(paths,counts):
            actual=apply_route_blend(parent,path,count,weight)
            features.append(c.resampled(actual,9));lengths.append(len(actual))
    return np.asarray(features,dtype='f4'),np.asarray(lengths,dtype='f4')


def choose(scores,kind,penalty):
    values=scores[:2] if kind=='original' else (scores[2:] if kind=='new' else scores)
    gain=np.tanh(values-values[:,:,:1]);return (gain.mean(0)-penalty*gain.std(0)).argmax(1)


def action(parent,incumbent,paths,counts,selected):
    if selected==0:return incumbent
    weight_index,k=divmod(selected-1,len(paths))
    return apply_route_blend(parent,paths[k],counts[k],BLENDS[weight_index])


def score(task):
    row,parent,incumbent,paths,counts,selected=task
    return c.score(action(parent,incumbent,paths,counts,selected),row['actions'],metrics)


def main():
    torch.set_num_threads(3)
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];ids=[r['id'] for r in rows]
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:baseline_data=pickle.load(f)
    assert baseline_data['ids']==ids;incumbent=baseline_data['base']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();nc=book['counts'].numpy()
    parent=[apply_route_blend(a,p[k],nc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:paths=z['paths'];counts=z['counts'];expected=z['candidate']
    with ProcessPoolExecutor(max_workers=3) as pool:features=list(pool.map(prepare,zip(parent,incumbent,paths,counts),chunksize=8))
    final_paths=np.stack([p for p,_ in features]);final_counts=np.stack([n for _,n in features]);anchor=np.stack([c.resampled(a,9) for a in parent]);raw=public_inputs(rows)
    old=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);new=torch.load(ROOT/'.cache/v27_energy_ensemble.pt',map_location='cpu',weights_only=False)
    values=np.concatenate([state_scores(old,raw,final_paths,final_counts,anchor),state_scores(new,raw,final_paths,final_counts,anchor)])
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[('retain',0.)]+[(kind,penalty) for kind in ['original','new','all'] for penalty in [0.,.5,1.]];tuning=[];choices=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind,penalty in options:
            selected=np.zeros(len(rows),dtype=int) if kind=='retain' else choose(values,kind,penalty);choices.append(selected)
            tasks=[(rows[i],parent[i],incumbent[i],paths[i],counts[i],int(selected[i])) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(pool.map(score,tasks,chunksize=8))));tuning.append(value);print('Exact final-route decision',kind,penalty,value,flush=True)
        option=int(np.argmax(tuning));selected=choices[option];kind,penalty=options[option]
        tasks=[(rows[i],parent[i],incumbent[i],paths[i],counts[i],int(selected[i])) for i in np.flatnonzero(audit)]
        candidate=np.array(list(pool.map(score,tasks,chunksize=8)))
    delta=candidate-expected;report=dict(kind=kind,penalty=penalty,baseline_v21=float(expected.mean()),candidate=float(candidate.mean()),gain=float(delta.mean()),ci95=interval(delta,np.array([r['group'] for r in rows])[audit]),tuning=tuning,options=options,retention_fraction=float(np.mean(selected==0)),candidates=final_paths.shape[1],
        scope='Critic sees exact final blended-route geometry and duration, not a different unblended candidate. Incumbent V21 is included unchanged. Training-only model snapshots, tuning-only risk/ensemble selection, official paired audit reused; hidden score unknown.')
    c.atomic_json(ROOT/'reports/v29_final_route_decision.json',report)
    np.savez_compressed(ROOT/'.cache/v29_final_route_decision.npz',ids=ids,final_paths=final_paths,final_counts=final_counts,state_scores=values,chosen=selected,baseline=expected,candidate=candidate)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
