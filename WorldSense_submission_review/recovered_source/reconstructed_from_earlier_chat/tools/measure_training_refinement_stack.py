"""Measure complementarity of fixed trained corrections, without adding reported gains."""
import json,itertools,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from tools.probe_shape_distribution import choose
from tools.probe_stopping_distribution import DistanceDistribution,ROOT,c,metrics

OPTIONS=list(itertools.product([False,True],repeat=3))

def evaluate(task):
    row,old,shape,energy,count,delta,duration,energy_weight=task
    p=c.integrate(old);base=c.resampled(old,9);t=np.linspace(0,1,len(p));out=[]
    for use_shape,use_energy,use_refinement in OPTIONS:
        if not any((use_shape,use_energy,use_refinement)):new=old
        else:
            change=np.zeros_like(base);logcount=0.
            if use_shape:change+=.25*(shape-base)
            if use_energy:
                change+=energy_weight*(energy-base);logcount+=energy_weight*np.log(count/len(old))
            if use_refinement:change[1:]+=delta;logcount+=duration
            points=p.copy()
            for axis in range(3):points[:,axis]+=np.interp(t,np.linspace(0,1,9),change[:,axis])
            new=c.decode(points,int(np.clip(round(len(old)*np.exp(logcount)),1,64)))
        out.append(c.score(new,row['actions'],metrics))
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spatial',action='store_true');args=parser.parse_args()
    family='spatial_refinement_stack' if args.spatial else 'training_refinement_stack'
    energy_family='spatial_route_energy' if args.spatial else 'training_route_advantage'
    energy_weight=json.loads((ROOT/f'reports/{energy_family}.json').read_text())['weight']
    torch.set_num_threads(3)
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows']
    with np.load(ROOT/'.cache/stopping_distribution_inputs.npz') as z:q=torch.tensor(z['q'])
    weights=torch.load(ROOT/'.cache/shape_distribution.pt',map_location='cpu',weights_only=True);prob=[]
    for state in weights['states']:
        model=DistanceDistribution(weights['dimensions']);model.net[-1]=nn.Linear(96,128);model.load_state_dict(state);model.eval()
        with torch.inference_mode():prob.append(model(q).softmax(-1).numpy())
    sp=np.mean(prob,axis=0)
    with np.load(ROOT/'.cache/stopping_distribution_public.npz') as z:dp=z['probabilities']
    with np.load(ROOT/f'.cache/{energy_family}_public.npz') as z:energy=z['paths'];counts=z['counts']
    with np.load(ROOT/'.cache/anchored_grounding_public.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];delta=z['delta'];duration=z['duration']
    with ProcessPoolExecutor(max_workers=3) as pool:
        shape=[p[1] for p in pool.map(choose,zip(public['actions'],sp,dp,itertools.repeat(weights['prototypes'].numpy())),chunksize=8)]
        scores=np.array(list(pool.map(evaluate,zip(rows,public['actions'],shape,energy,counts,delta,duration,itertools.repeat(energy_weight)),chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);policy=int(scores[tune].mean(0).argmax());gain=scores[audit,policy]-scores[audit,0]
    groups=np.array([r['group'] for r in rows])[audit];parts=[gain[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(137).integers(len(parts),size=(3000,len(parts)));boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,policy].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),policy=OPTIONS[policy],components=['shape_distribution_0.25',energy_family+'_'+str(energy_weight),'anchored_route_and_stop_1.0'],options=OPTIONS,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),scope='Measured composition of fixed trained corrections while retaining original action-boundary detail. No arithmetic summation of individual gains. Composition selected on tuning only, official paired audit on reused 49.728 proxy; no paired V15 or hidden score claim.')
    c.atomic_json(ROOT/f'reports/{family}.json',report);np.savez_compressed(ROOT/f'.cache/{family}_public.npz',scores=scores,shape=np.array(shape));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
