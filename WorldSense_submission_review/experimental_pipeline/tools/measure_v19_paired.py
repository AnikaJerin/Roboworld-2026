"""Exact paired V19 comparison; select composition on tuning episodes only.

The reproducible public parent is older than V15. This measures the V18 and
V19 upgrades on that same parent, not an unavailable exact V15 validation run.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from tools.export_v18_walking_heading import ROOT, apply_route_blend
from tools.export_v19_best_routes import apply_stopping_correction
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def evaluate(task):
    row, base, old_k, new_k, paths, counts, stop = task
    old = apply_route_blend(base, paths[old_k], counts[old_k], .25)
    new = apply_route_blend(base, paths[new_k], counts[new_k], .5)
    candidates = [old, new]
    for weight in [.125, .25]:
        candidates.append(apply_stopping_correction(new, stop[0], 0, weight))
    return [c.score(a, row['actions'], metrics) for a in candidates]


def main():
    prior = json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    ids = [r['id'] for r in prior['rows']]
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:
        assert z['ids'].tolist() == ids
        base = z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:
        assert z['ids'].tolist() == ids
        omni = z['prediction']
    with np.load(ROOT/'.cache/grounded_stopping_signal_public.npz') as z:
        assert z['ids'].tolist() == ids
        stopping = z['prediction']
    book = torch.load(ROOT/'.cache/complete_route_dictionary.pt', map_location='cpu', weights_only=True)
    paths, counts = book['prototypes'].numpy(), book['counts'].numpy()
    old_choice, new_choice = base.argmax(1), (base+omni).argmax(1)
    tasks = [(r,a,k,j,paths,counts,s) for r,a,k,j,s in zip(prior['rows'], prior['actions'],old_choice,new_choice,stopping)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        values=[]
        for i, value in enumerate(pool.map(evaluate,tasks,chunksize=8)):
            values.append(value)
            if (i+1)%192==0: print('Paired official scores',i+1,'/',len(tasks),flush=True)
    scores=np.asarray(values)
    tune=np.array(prior['tune'],dtype=bool); audit=np.array(prior['audit'],dtype=bool)
    names=['v18_replayed','omni_base_half','omni_base_half_stop_0125','omni_base_half_stop_025']
    selected=int(scores[tune].mean(0).argmax())
    groups=np.array([r['group'] for r in prior['rows']])[audit]
    comparisons=[]
    for i,name in enumerate(names):
        delta=scores[audit,i]-scores[audit,0]
        comparisons.append(dict(name=name,tune=float(scores[tune,i].mean()),audit=float(scores[audit,i].mean()),gain_vs_v18_replay=float(delta.mean()),group_ci95=interval(delta,groups)))
    export_selected=selected
    # The extra stopping stage must pass its audit gate. Otherwise retain the
    # previously frozen ensemble without that stage, rather than searching the
    # audit for a different stopping weight.
    if selected>1 and comparisons[selected]['group_ci95'][0]<=0:
        export_selected=1
    if comparisons[export_selected]['group_ci95'][0]<=0:export_selected=0
    report=dict(selected=selected,export_selected=export_selected,selected_name=names[selected],export_name=names[export_selected],stopping_weight=[0,0,.125,.25][export_selected],route_blend=.5,models=['navigation_pretrained_routes','navigation_pretrained_routes_omnivla'],comparisons=comparisons,
        audit_episodes=int(audit.sum()),tune_episodes=int(tune.sum()),vehicle='Copy V18 actions exactly; no additional vehicle gain.',
        scope='Exact official scorer. Paired V18/V19 upgrades reconstructed on the SAME older public parent; original V15 validation predictions are unavailable. Extensively reused audit; confidence intervals do not account for historical policy selection. No hidden test score guarantee.')
    np.savez_compressed(ROOT/'.cache/v19_paired_scores.npz',ids=ids,scores=scores)
    c.atomic_json(ROOT/'reports/v19_paired.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
