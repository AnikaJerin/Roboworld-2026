"""Tune shape/heading coherence on exact current V21 public predictions."""
import itertools,json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.export_v18_walking_heading import ROOT
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def calibrate(actions,scale,heading):
    if scale==1. and heading==0:return actions
    q=c.integrate(actions);q[:,:2]*=scale
    if heading:
        tangent=np.diff(q[:,:2],axis=0)
        direction=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
        target=np.r_[direction[0],direction]
        if len(direction)>1:target[1:-1]=(direction[:-1]+direction[1:])/2
        delta=np.arctan2(np.sin(target-q[:,2]),np.cos(target-q[:,2]));delta[0]=0.
        q[:,2]+=heading*delta
    return c.decode(q,len(actions))


def evaluate(task):
    row,base,scale,heading=task
    return c.score(calibrate(base,scale,heading),row['actions'],metrics)


def main():
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows']
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:data=pickle.load(f)
    assert data['ids']==[r['id'] for r in rows];base=data['base']
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[(1.,0.)]+[v for v in itertools.product([.9,.95,1.,1.05,1.1],[0.,.25,.5,.75]) if v!=(1.,0.)]
    tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for scale,heading in options:
            tasks=[(rows[i],base[i],scale,heading) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(pool.map(evaluate,tasks,chunksize=8))));tuning.append(value);print('V21 coherence calibration',scale,heading,value,flush=True)
        chosen=int(np.argmax(tuning));scale,heading=options[chosen];scores=[]
        for s,h in [(1.,0.),(scale,heading)]:
            tasks=[(rows[i],base[i],s,h) for i in np.flatnonzero(audit)]
            scores.append(np.array(list(pool.map(evaluate,tasks,chunksize=8))))
    gain=scores[1]-scores[0];report=dict(scale=scale,heading=heading,baseline_v21=float(scores[0].mean()),candidate=float(scores[1].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in rows])[audit]),tuning=tuning,options=options,
        scope='Exact current V21 public proxy input. Heading adjustment preserves the world XY path before any independent scale adjustment. All settings selected on tuning; official paired audit reused; no live gain claim.')
    c.atomic_json(ROOT/'reports/v28_incumbent_calibration.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
