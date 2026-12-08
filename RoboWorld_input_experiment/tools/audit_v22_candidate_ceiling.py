"""Reference-assisted V21 candidate ceiling; never export reference-selected routes."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def score(task):
    row,base,paths,counts=task
    return [c.score(apply_route_blend(base,p,n,.5),row['actions'],metrics) for p,n in zip(paths,counts)]


def main():
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];audit=np.array(prior['audit'])
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True)
    paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    base=[apply_route_blend(a,paths[k],counts[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:p=z['paths'];n=z['counts'];choice=z['choice'];old_scores=z['candidate']
    indices=np.flatnonzero(audit);tasks=[(rows[i],base[i],p[i],n[i]) for i in indices]
    values=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j,value in enumerate(pool.map(score,tasks,chunksize=8)):
            values.append(value)
            if (j+1)%128==0:print('Reference-assisted ceiling diagnostic',j+1,'/',len(tasks),flush=True)
    values=np.asarray(values);selected=values[np.arange(len(indices)),choice[audit]]
    assert np.max(np.abs(selected-old_scores))<1e-6
    oracle=values.max(1);report=dict(audit_episodes=len(indices),candidates=values.shape[1],actual_selection=float(selected.mean()),reference_assisted_oracle=float(oracle.mean()),selection_gap=float((oracle-selected).mean()),
        scope='Diagnostic using public reference actions to measure candidate coverage versus selection error. Oracle predictions cannot be submitted and are NOT an achievable input-only score or hidden-test forecast.')
    c.atomic_json(ROOT/'reports/v22_candidate_ceiling.json',report)
    np.savez_compressed(ROOT/'.cache/v22_candidate_ceiling.npz',audit_indices=indices,scores=values)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
