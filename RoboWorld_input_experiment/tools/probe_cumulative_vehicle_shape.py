"""Test an additional shape/heading correction on top of the retained V80 scale."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_cumulative_selection import proxy,official
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack,interval


def main():
    torch.set_num_threads(3)
    with (CACHE/'vehicle_development.pkl').open('rb') as stream:data=pickle.load(stream)
    prior=json.loads((ROOT/'reports/v80_cumulative_vehicle_refined.json').read_text())
    params=prior['parameters'].copy();initial=params.copy()
    rows=data['rows'];actions=data['actions'];tune=data['tune'];audit=data['audit']
    refs=tensor_pack(pack(Routes([r['actions'] for r in rows])),'cpu')
    current=proxy([transform(a,**params) for a in actions],refs);prefixes=[params.copy()];stages=[]
    for name,values in [('lateral',[.7,.85,1.,1.15,1.3]),('forward',[.98,1.,1.02]),('rotation',[-.04,-.02,0.,.02,.04])]:
        params.setdefault(name,1. if name!='rotation' else 0.)
        trials=[]
        for v in values:
            p={**params,name:v};scores=proxy([transform(a,**p) for a in actions],refs)
            trials.append((float(scores[tune].mean()),v,scores))
        best,value,scores=max(trials,key=lambda x:x[0]);gain=float((scores-current)[tune].mean())
        if gain>.01:params[name]=value;current=scores;prefixes.append(params.copy())
        stages.append(dict(parameter=name,selected=value,tuning_proxy_gain=gain,trials=[dict(value=v,score=s) for s,v,_ in trials]));print(json.dumps(stages[-1]),flush=True)
    tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for p in prefixes:
            scores=list(pool.map(official,[(transform(actions[i],**p),rows[i]['actions']) for i in np.flatnonzero(tune)],chunksize=8));tuning.append(float(np.mean(scores)))
        selected=int(np.argmax(tuning));chosen=prefixes[selected]
        old=np.array(list(pool.map(official,[(transform(actions[i],**initial),rows[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new=np.array(list(pool.map(official,[(transform(actions[i],**chosen),rows[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    assert abs(float(old.mean())-prior['candidate_vehicle'])<1e-8
    delta=new-old;ci=interval(delta,data['groups'][audit]);accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0)
    report=dict(baseline_v80=float(old.mean()),candidate_vehicle=float(new.mean()),additional_gain=float(delta.mean()),ci95=ci,
                accepted=accepted,parameters=chosen if accepted else initial,prefixes=prefixes,tuning=tuning,stages=stages,
                scope='Anisotropic curve and small heading-frame adjustments tested on top of the retained 0.98 V70 vehicle scale. '
                      'Prefixes chosen only on tuning and compared with V80 on the same exact official audit. Public audit reused; hidden unknown.')
    (ROOT/'reports/v82_cumulative_vehicle_shape.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(CACHE/'vehicle_shape_scores.npz',baseline=old,candidate=new)
    with (CACHE/'vehicle.pkl').open('wb') as stream:pickle.dump(report['parameters'],stream)
    print(json.dumps({k:v for k,v in report.items() if k!='stages'},indent=2),flush=True)


if __name__=='__main__':main()
