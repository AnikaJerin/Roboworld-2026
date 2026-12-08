"""Predeclared two-seed continuous policy ensemble, selected on tuning only."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_v58_multimodal_routes import ROOT,c,metrics,interval,score

def main():
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    path=[];count=[]
    for seed in [6011,6021]:
        report=json.loads((ROOT/f'reports/v60_metric_routes_seed{seed}.json').read_text());assert report['best_image_held']>report['image_held_baseline']
        with np.load(ROOT/f'.cache/v60_metric_routes_public_seed{seed}.npz') as z:path.append(z['paths']);count.append(z['counts'])
    paths=np.mean(path,axis=0);counts=np.clip(np.rint(np.mean(count,axis=0)),1,64).astype(int)
    current=json.loads((ROOT/'reports/v60_metric_routes_seed6011.json').read_text());baseline_tune=current['tuning'][[0.,.25,.5,1.].index(current['weight'])]
    weights=[None,.25,.5,1.];tuning=[baseline_tune]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w in weights[1:]:
            value=float(np.mean(list(pool.map(score,[(rows[i],anchors[i],paths[i],counts[i],w) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Two-seed full-policy tuning',w,value,flush=True)
        option=int(np.argmax(tuning));weight=weights[option]
        with np.load(ROOT/'.cache/v60_metric_routes_public_seed6011.npz') as z:incumbent=z['candidate']
        new=incumbent.copy() if weight is None else np.array(list(pool.map(score,[(rows[i],anchors[i],paths[i],counts[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    groups=np.array([r['group'] for r in rows])[audit];gain=new-old;extra=new-incumbent;ci=interval(gain,groups);extra_ci=interval(extra,groups)
    report=dict(seeds=[6011,6021],baseline_walking=float(old.mean()),candidate_walking=float(new.mean()),gain=float(gain.mean()),ci95=ci,gain_vs_v60=float(extra.mean()),ci95_vs_v60=extra_ci,weight=weight,tuning=tuning,options=weights,export_supported=bool(weight is not None and ci[0]>0 and extra_ci[0]>0),scope='Two independently trained continuous full-route metric-risk policies; geometry ensemble and duration rounded after averaging; tuning-only policy choice. Public audit reused, hidden score unknown.')
    c.atomic_json(ROOT/'reports/v62_continuous_ensemble.json',report);np.savez_compressed(ROOT/'.cache/v62_continuous_ensemble_public.npz',paths=paths,counts=counts,candidate=new);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
