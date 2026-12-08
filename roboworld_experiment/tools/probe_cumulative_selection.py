"""Input-only six-mode selection fitted on actor-held training images."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from tools.cumulative_routes import CACHE, ROOT, load, baseline, calibration_fit, c
from tools.probe_vehicle_visual_kernel import metrics, interval
from spatialforge_v86.risk import Routes, pack

def tensor_pack(values,device):
    return {k:torch.tensor(v,device=device) for k,v in values.items()}
from tools.differentiable_official_heading import utility


def proxy(actions, refs):
    predictions = tensor_pack(pack(Routes(actions)), 'cpu')
    values=[]
    with torch.no_grad():
        for a in range(0,len(actions),128):
            values.append(utility({k:v[a:a+128] for k,v in predictions.items()},
                                  {k:v[a:a+128] for k,v in refs.items()}).numpy()*100)
    return np.concatenate(values)


def features(data):
    # Fixed random projection has no reference inputs and no fitted public data.
    matrix = np.random.default_rng(7511).normal(size=(data['query'].shape[1],96)).astype('f4')/np.sqrt(data['query'].shape[1])
    parts=[data['query']@matrix, data['logits']]
    for k in range(6):
        p=data['paths'][:,k]
        d=np.diff(p[:,:,:2],axis=1)
        parts.append(np.c_[np.linalg.norm(p[:,:,:2],axis=2).max(1),
                           np.linalg.norm(d,axis=2).sum(1),p[:,-1],
                           np.abs(np.diff(p[:,:,2],axis=1)).sum(1),data['counts'][:,k]])
    return np.concatenate(parts,axis=1)


def official(task):
    actions,reference=task
    return c.score(actions,reference,metrics)


def main():
    torch.set_num_threads(3)
    data=load();n=data['ntrain'];refs=tensor_pack(pack(Routes([r['actions'] for r in data['rows'][:n]])),'cpu')
    base=baseline(data)
    base_score=proxy(base[:n],refs)
    targets=np.stack([proxy([a[k] for a in data['actions'][:n]],refs) for k in range(6)],axis=1)
    hashes=data['hashes'][:n]
    fit=calibration_fit(hashes);cal=~fit
    assert not set(np.array(hashes)[fit])&set(np.array(hashes)[cal])
    x=features(data);scale=StandardScaler().fit(x[:n][fit]);xs=scale.transform(x)
    options=[];models=[]
    for alpha in [10.,100.]:
        models.append((f'ridge_{alpha:g}',Ridge(alpha=alpha)))
    models.append(('trees',ExtraTreesRegressor(n_estimators=160,max_depth=7,min_samples_leaf=24,max_features=.6,n_jobs=3,random_state=7511)))
    # Learn gains vs the actual argmax incumbent; conservative margins retain it.
    current=data['logits'].argmax(1)
    for name,model in models:
        model.fit(xs[:n][fit],(targets-base_score[:,None])[fit])
        prediction=model.predict(xs)
        for margin in [0.,.25,.5,1.]:
            choice=prediction.argmax(1)
            change=prediction[np.arange(len(x)),choice]-prediction[np.arange(len(x)),current]
            choice=np.where(change>margin,choice,current)
            actual=targets[np.arange(n),choice[:n]]-base_score
            gain=float(actual[cal].mean());ci=interval(actual[cal],np.array([r['group'] for r in data['rows'][:n]])[cal])
            options.append(dict(name=name,margin=margin,calibration_gain=gain,calibration_ci95=ci,
                                model=model,choice=choice))
    # Calibration selects one fitted policy; the public audit is never a selector.
    best=max(options,key=lambda v:v['calibration_gain'])
    report=dict(training_fit=int(fit.sum()),training_calibration=int(cal.sum()),
                options=[{k:v for k,v in row.items() if k not in ('model','choice')} for row in options],
                selected={k:v for k,v in best.items() if k not in ('model','choice')})
    public=data['rows'][n:]
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    choice=best['choice']
    selected=[a[int(i)] for a,i in zip(data['actions'],choice)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks=[(a,row['actions']) for a,row in zip(base[n:],public)]
        old=np.array(list(pool.map(official,tasks,chunksize=8)))
        tasks=[(a,row['actions']) for a,row in zip(selected[n:],public)]
        new=np.array(list(pool.map(official,tasks,chunksize=8)))
    delta=new-old
    ci=interval(delta[audit],np.array([r['group'] for r in public])[audit])
    accepted=bool(best['calibration_gain']>0 and delta[tune].mean()>0 and delta[audit].mean()>0 and ci[0]>0)
    report.update(baseline_v70=float(old[audit].mean()),candidate=float(new[audit].mean()),
                  gain_vs_v70=float(delta[audit].mean()),ci95=ci,tuning_gain=float(delta[tune].mean()),accepted=accepted,
                  scope='Train-actor-held image-disjoint fitted critic with separate training calibration. '
                        'Own initial-image/instruction features and predicted routes only at inference. '
                        'Exact public official scoring; public audit historically reused, hidden unknown.')
    with (CACHE/'selection.pkl').open('wb') as f:
        pickle.dump(dict(model=best['model'],scale=scale,margin=best['margin'],accepted=accepted),f)
    with (CACHE/'selection_development.pkl').open('wb') as f:
        pickle.dump(selected if accepted else base,f)
    np.savez_compressed(CACHE/'selection_scores.npz',baseline=old,candidate=new)
    (ROOT/'reports/v75_cumulative_selection.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
