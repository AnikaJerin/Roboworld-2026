"""Separate route correction from stopping correction before deployment selection."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.prepare_mobileclip_navigation import ROOT,c
from vendor import worldnav_metrics as metrics

OPTIONS=[('retain',0)]+[(component,weight) for component in ['route','stop','both'] for weight in [.25,.5,1.]]

def evaluate(task):
    row,old,delta,duration=task
    p=c.integrate(old);correction=np.pad(delta,((1,0),(0,0)));t=np.linspace(0,1,len(p));out=[]
    for component,weight in OPTIONS:
        if component=='retain':new=old
        else:
            q=p.copy();count=len(old)
            if component in ('route','both'):
                for axis in range(3):q[:,axis]+=weight*np.interp(t,np.linspace(0,1,9),correction[:,axis])
            if component in ('stop','both'):count=int(np.clip(round(count*np.exp(weight*duration)),1,64))
            new=c.decode(q,count)
        out.append(c.score(new,row['actions'],metrics))
    return out

def main():
    data=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=data['rows']
    with np.load(ROOT/'.cache/anchored_grounding_public.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];delta=z['delta'];duration=z['duration']
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,zip(rows,data['actions'],delta,duration),chunksize=8)))
    tune=np.array(data['tune']);audit=np.array(data['audit']);chosen=int(scores[tune].mean(0).argmax())
    gain=scores[audit,chosen]-scores[audit,0];groups=np.array([r['group'] for r in rows])[audit];parts=[gain[groups==g] for g in np.unique(groups)]
    ix=np.random.default_rng(781).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,chosen].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),policy=OPTIONS[chosen],options=OPTIONS,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),scope='Predeclared route/stopping ablation of preserved-predictor refinement. Policy chosen on tuning only. Official paired audit vs 49.728 reproducible walking proxy; V15 paired predictions unavailable. Public audit reused, hidden score unknown.')
    c.atomic_json(ROOT/'reports/anchored_grounding_components.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
