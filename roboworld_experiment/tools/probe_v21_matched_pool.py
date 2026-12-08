"""Repair training/inference candidate-family mismatch without retraining weights."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v21_grounded_energy import energy
from tools.probe_v20_domain_utility import public_inputs
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_v21_grounded_energy import evaluate
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c


def matched(base,paths,counts,chosen):
    anchor=c.resampled(base,9);pool=[];ns=[]
    for scale in [1.,.75,1.25,1.5]:
        p=anchor.copy();p[:,:2]*=scale;pool.append(p);ns.append(len(base))
    for k in chosen:pool.append(paths[k]);ns.append(counts[k])
    for k in chosen[:4]:pool.append(.5*anchor+.5*paths[k]);ns.append(round(.5*len(base)+.5*counts[k]))
    return np.asarray(pool,dtype='f4'),np.asarray(ns,dtype='f4')


def main():
    torch.set_num_threads(3)
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];raw=public_inputs(rows)
    weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    base=[apply_route_blend(a,paths[k],counts[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    anchors=np.stack([c.resampled(a,9) for a in base]);tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    history=[];best=-np.inf;result=None
    with ProcessPoolExecutor(max_workers=3) as executor:
        for top in [8,16,32]:
            pools=[matched(a,paths,counts,ix) for a,ix in zip(base,np.argsort(logits,axis=1)[:,-top:][:,::-1])]
            p=np.stack([v for v,_ in pools]);n=np.stack([v for _,v in pools]);value=energy(weights,raw,p,n,anchors);chosen=value.argmax(1)
            for weight in [.25,.5,1.]:
                tasks=[(rows[i],base[i],p[i,chosen[i]],n[i,chosen[i]],weight) for i in np.flatnonzero(tune)]
                score=float(np.mean(list(executor.map(evaluate,tasks,chunksize=8))));item=dict(top=top,weight=weight,tuning=score);history.append(item);print('Training-matched route pool',item,flush=True)
                if score>best:best=score;selection=item;result=(p,n,value,chosen)
        with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:baseline=z['candidate']
        p,n,value,chosen=result
        tasks=[(rows[i],base[i],p[i,chosen[i]],n[i,chosen[i]],selection['weight']) for i in np.flatnonzero(audit)]
        candidate=np.array(list(executor.map(evaluate,tasks,chunksize=8)))
    delta=candidate-baseline
    report=dict(selection=selection,baseline_v21=float(baseline.mean()),candidate=float(candidate.mean()),gain=float(delta.mean()),ci95=interval(delta,np.array([r['group'] for r in rows])[audit]),history=history,
        scope='Same full-data model. Match inference candidate families to training: baseline/scale variants, coherent complete routes, and blends. Select top-k and blend on tuning only. Paired official audit against V21 proxy; reused public audit and hidden score unknown.')
    previous=json.loads((ROOT/'reports/v21_grounded_energy.json').read_text())
    report['baseline_v21_tuning']=max(previous['tuning'])
    report['promote']=best>report['baseline_v21_tuning'] and report['ci95'][0]>0
    c.atomic_json(ROOT/'reports/v21_matched_pool.json',report)
    np.savez_compressed(ROOT/'.cache/v21_matched_pool_public.npz',paths=p,counts=n,scores=value,choice=chosen,baseline=baseline,candidate=candidate)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
