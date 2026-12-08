"""Calibrate the V70 vehicle branch using its exact group-out CV predictions."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.linear_model import Ridge

from tools.probe_vehicle_visual_kernel import ROOT,c,baseline_data,interval
from tools.probe_v15_vehicle_fidelity import encode,route
from tools.probe_v32_joint_vehicle_refit import corrected
from tools.cumulative_routes import CACHE,transform
from tools.probe_cumulative_selection import proxy,official
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack


def main(refine=False,prepare_only=False):
    torch.set_num_threads(3)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    data=baseline_data(rows)
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage1=pickle.load(f)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    hashes=np.array([mapping[r['id']] for r in rows]);groups=np.array([r['group'] for r in rows]);active=data['probability']>=.5
    with np.load(ROOT/'.cache/v39_public_routing.npz') as z:probability=dict(zip(z['ids'].tolist(),z['probability']))
    newactive=active|np.array([probability[r['id']]>=.99 for r in rows])
    values=stage1['bundle']['model'].predict(stage1['bundle']['vectorizer'].transform(r['instruction'] for r in rows))
    anchors=[c.apply_calibration(v,stage1['configs']['unseen']) for v in values]
    y=np.stack([encode(r) for r in rows]);text=data['x'];held=np.flatnonzero(data['tune']|data['audit'])
    fold=np.array([int(c.digest(('v32-outer:'+str(h)).encode())[:8],16)%3 for h in hashes]);newbase={}
    for k in range(3):
        query=held[fold[held]==k];qh=set(hashes[query]);qg=set(groups[query])
        fit=np.array([i for i in range(len(rows)) if hashes[i] not in qh and groups[i] not in qg])
        model=Ridge(alpha=3).fit(text[fit],y[fit]);encoded=model.predict(text[query])
        newbase.update({i:route(anchors[i],v) if newactive[i] else data['base'][i] for i,v in zip(query,encoded)})
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_public.npz') as z:
        assert z['ids'].tolist()==[rows[i]['id'] for i in held]
        delta=z['delta'];original_scores=z['scores'][:,3]
    actions=[corrected(newbase[i],d,1.) if newactive[i] else data['base'][i] for i,d in zip(held,delta)]
    public=[rows[i] for i in held];tune=data['tune'][held];audit=data['audit'][held]
    with (CACHE/'vehicle_development.pkl').open('wb') as stream:
        pickle.dump(dict(rows=public,actions=actions,tune=tune,audit=audit,groups=groups[held]),stream)
    if prepare_only:return
    refs=tensor_pack(pack(Routes([r['actions'] for r in public])),'cpu')
    params=dict(xy=1.,yaw=1.,count=1.,tangent=0.,extent_power=0.)
    current=proxy(actions,refs);stages=[];prefixes=[params.copy()]
    xy_grid=[.94,.96,.97,.98,.99,1.,1.03,1.06] if refine else [.94,.97,1.,1.03,1.06]
    grids=[('xy',xy_grid),('extent_power',[-.08,0.,.08]),
           ('count',[.8,.9,1.,1.1,1.2]),('yaw',[.8,.9,1.,1.1,1.2]),('tangent',[-.2,-.1,0.,.1,.2])]
    for name,values in grids:
        trials=[]
        for value in values:
            p={**params,name:value}
            scores=current if value==params[name] else proxy([transform(a,**p) for a in actions],refs)
            trials.append((float(scores[tune].mean()),value,scores))
        best,value,scores=max(trials,key=lambda item:item[0]);gain=float((scores-current)[tune].mean())
        if gain>.01:params[name]=value;current=scores;prefixes.append(params.copy())
        stages.append(dict(parameter=name,selected=value,tune_proxy_gain=gain,
                           trials=[dict(value=v,score=s) for s,v,_ in trials]))
        print('Vehicle calibration',json.dumps(stages[-1]),flush=True)
    tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        # Confirm each prefix using exact scoring on tuning, before touching audit.
        for p in prefixes:
            tasks=[(transform(actions[i],**p),public[i]['actions']) for i in np.flatnonzero(tune)]
            tuning.append(float(np.mean(list(pool.map(official,tasks,chunksize=8)))))
        selected=int(np.argmax(tuning));params=prefixes[selected]
        old=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new=np.array(list(pool.map(official,[(transform(actions[i],**params),public[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    replay=float(np.max(abs(old-original_scores[audit])));assert replay<1e-5,replay
    change=new-old;ci=interval(change,groups[held][audit])
    accepted=bool(selected>0 and change.mean()>0 and ci[0]>0)
    report=dict(baseline_vehicle=float(old.mean()),candidate_vehicle=float(new.mean()),gain=float(change.mean()),ci95=ci,
                accepted=accepted,parameters=params if accepted else prefixes[0],prefixes=prefixes,tuning=tuning,
                stages=stages,exact_incumbent_replay_error=replay,
                scope='Exact V54/V70 vehicle group/image-out CV routes reconstructed from cached nested residuals. '
                      'Coordinate prefixes screened then chosen on public tuning only. Exact official audit comparison; '
                      'same historically reused public data, hidden unknown. Applies transformations to current V70 vehicle actions.')
    family='v80_cumulative_vehicle_refined' if refine else 'v78_cumulative_vehicle'
    (ROOT/f'reports/{family}.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'vehicle.pkl').open('wb') as f:pickle.dump(report['parameters'],f)
    np.savez_compressed(CACHE/'vehicle_scores.npz',baseline=old,candidate=new)
    print(json.dumps({k:v for k,v in report.items() if k!='stages'},indent=2),flush=True)


if __name__=='__main__':main()
