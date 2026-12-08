"""Select route-model combinations on tuning only; audit the single winner vs V19."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def score(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    ids=[r['id'] for r in prior['rows']];rows=prior['rows'];actions=prior['actions']
    families={'base':'navigation_pretrained_routes','omni':'navigation_pretrained_routes_omnivla','four':'navigation_pretrained_routes_omnivla_4seed','visual':'navigation_pretrained_routes_visual'}
    if not args.quick:families['wide']='v20_wide_routes'
    predictions={}
    for key,family in families.items():
        with np.load(ROOT/f'.cache/{family}_public.npz') as z:
            assert z['ids'].tolist()==ids
            predictions[key]=z['prediction']
    p=predictions
    combos=[('v19',{'omni':1.,'base':1.},.5),('four_base',{'four':1.,'base':1.},.5)]
    for name,models in [('visual_half',{'omni':1.,'base':1.,'visual':.5}),('visual_equal',{'omni':1.,'base':1.,'visual':1.})]:
        for weight in [.25,.5,.75]:combos.append((name+'_'+str(weight),models,weight))
    if not args.quick:
        for name,models in [('wide_base',{'wide':1.,'base':1.}),('wide_omni_base',{'wide':1.,'omni':1.,'base':1.}),('wide_dominant',{'wide':2.,'omni':1.,'base':1.}),('wide',{'wide':1.})]:
            for weight in [.25,.5,.75]:combos.append((name+'_'+str(weight),models,weight))
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True)
    paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    tune=np.array(prior['tune'],dtype=bool);audit=np.array(prior['audit'],dtype=bool)
    results=[];choices=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,models,weight in combos:
            chosen=sum(p[key]*value for key,value in models.items()).argmax(1);choices.append(chosen)
            tasks=[(rows[i],actions[i],paths[chosen[i]],counts[chosen[i]],weight) for i in np.flatnonzero(tune)]
            values=np.array(list(pool.map(score,tasks,chunksize=8)))
            row=dict(name=name,models=models,blend=weight,tune=float(values.mean()));results.append(row)
            print('V20 tuning',row,flush=True)
        selected=int(np.argmax([r['tune'] for r in results]));indices=np.flatnonzero(audit);audits=[]
        for k in [0,selected]:
            choice=choices[k];weight=results[k]['blend']
            tasks=[(rows[i],actions[i],paths[choice[i]],counts[choice[i]],weight) for i in indices]
            audits.append(np.array(list(pool.map(score,tasks,chunksize=8))))
    gain=audits[1]-audits[0];groups=np.array([r['group'] for r in rows])[audit]
    report=dict(selected=results[selected],baseline_v19=float(audits[0].mean()),candidate=float(audits[1].mean()),walking_gain=float(gain.mean()),group_ci95=interval(gain,groups),tuning=results,
        audit_episodes=len(indices),scope='Single tuning-selected winner, exact official scorer; paired V19 upgrade reconstructed on common older public parent. Reused audit and absent V15 validation predictions limit hidden-score inference.')
    family='v20_quick' if args.quick else 'v20_routes'
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',ids=ids,chosen=choices[selected],audit_indices=indices,baseline=audits[0],candidate=audits[1])
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
