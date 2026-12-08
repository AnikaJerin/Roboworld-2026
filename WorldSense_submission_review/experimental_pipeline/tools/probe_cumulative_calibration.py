"""Sequential curve, heading and stop calibration on the latest retained policy."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from tools.cumulative_routes import CACHE,ROOT,load,baseline,transform,calibration_fit
from tools.probe_cumulative_selection import proxy,official
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack,interval


def main():
    torch.set_num_threads(3)
    data=load();n=data['ntrain']
    with (CACHE/'selection_development.pkl').open('rb') as stream:
        base=pickle.load(stream)
    refs=tensor_pack(pack(Routes([r['actions'] for r in data['rows'][:n]])),'cpu')
    fit=calibration_fit(data['hashes'][:n]);cal=~fit
    groups=np.array([r['group'] for r in data['rows'][:n]])
    params=dict(xy=1.,yaw=1.,count=1.,tangent=0.,extent_power=0.)
    initial=proxy(base[:n],refs);current=initial.copy();stages=[];prefixes=[params.copy()]
    grids=[('xy',[.9,.95,1.,1.05,1.1]),('extent_power',[-.15,-.075,0.,.075,.15]),
           ('yaw',[.9,.95,1.,1.05,1.1]),('count',[.8,.9,1.,1.1,1.2]),('tangent',[-.1,0.,.1,.2])]
    for name,values in grids:
        trials=[]
        for value in values:
            p={**params,name:value}
            scores=current if value==params[name] else proxy([transform(a,**p) for a in base[:n]],refs)
            trials.append((float(scores[fit].mean()),value,scores))
        _,value,scores=max(trials,key=lambda item:item[0])
        delta=scores-current
        ci=interval(delta[cal],groups[cal])
        accept=bool(delta[fit].mean()>0 and delta[cal].mean()>0 and ci[0]>0)
        stage=dict(parameter=name,selected=value,fit_scores=[dict(value=v,score=s) for s,v,_ in trials],
                   calibration_gain=float(delta[cal].mean()),calibration_ci95=ci,retained=accept)
        if accept:
            params[name]=value;current=scores;prefixes.append(params.copy())
        stages.append(stage);print(json.dumps(stage),flush=True)
    public=data['rows'][n:]
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    all_scores=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for p in prefixes:
            tasks=[(transform(a,**p),r['actions']) for a,r in zip(base[n:],public)]
            all_scores.append(np.array(list(pool.map(official,tasks,chunksize=8))))
    all_scores=np.stack(all_scores)
    # Retain only a prefix selected on tuning, never select on audit performance.
    tune_scores=all_scores[:,tune].mean(1)
    chosen=int(tune_scores.argmax())
    delta=all_scores[chosen]-all_scores[0]
    ci=interval(delta[audit],np.array([r['group'] for r in public])[audit])
    accepted=bool(chosen>0 and delta[tune].mean()>0 and delta[audit].mean()>0 and ci[0]>0)
    final=prefixes[chosen] if accepted else prefixes[0]
    actions=[transform(a,**final) for a in base]
    report=dict(stages=stages,prefixes=prefixes,tuning=tune_scores.tolist(),selected_prefix=chosen,
                accepted=accepted,parameters=final,baseline=float(all_scores[0,audit].mean()),
                candidate=float(all_scores[chosen,audit].mean()),gain=float(delta[audit].mean()),ci95=ci,
                scope='Coordinate parameters fitted only on actor-held training images, with image-disjoint calibration. '
                      'Training-calibration-positive prefixes compete on public tuning; exact public audit checks final choice. '
                      'Historically reused public audit, hidden unknown. Geometry and timing decoded together.')
    (ROOT/'reports/v76_cumulative_calibration.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'calibration_development.pkl').open('wb') as stream:pickle.dump(actions,stream)
    with (CACHE/'calibration.pkl').open('wb') as stream:pickle.dump(final,stream)
    np.savez_compressed(CACHE/'calibration_scores.npz',prefix_scores=all_scores,
                        retained=all_scores[chosen] if accepted else all_scores[0])
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
