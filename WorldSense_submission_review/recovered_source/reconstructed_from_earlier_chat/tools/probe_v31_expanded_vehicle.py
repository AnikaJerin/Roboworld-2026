"""Fixed-hyperparameter, image-disjoint expanded-data vehicle experiment.

Each original audit group is predicted only by a model excluding its group and
initial-image hash. Targets for the original fit set are its cached cross-fit
errors; targets elsewhere use the fixed original V15 predictor. No test labels.
"""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,baseline_data,fit_kernel,predict_kernel,apply_option,interval
from tools.export_v18_walking_heading import couple_heading

def evaluate(task):
    row,base,old_delta,new_delta,active=task
    old=couple_heading(base,apply_option(base,old_delta,('xy',1.),1),.5) if active else base
    new=couple_heading(base,apply_option(base,new_delta,('xy',1.),1),.5) if active else base
    return c.score(old,row['actions'],metrics),c.score(new,row['actions'],metrics)

def main():
    started=time.monotonic()
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows)
    with (ROOT/'.cache/vehicle_visual_kernel_auto.pkl').open('rb') as f:old=pickle.load(f)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:
        pic=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    hashes=np.array([mapping[r['id']] for r in rows]);groups=np.array([r['group'] for r in rows])
    photo=np.array([np.concatenate([p.astype('f4')/max(np.linalg.norm(p.astype('f4')),1e-8) for p in [*pic[h],nav[h]]])/np.sqrt(3) for h in hashes],dtype='f4')
    text=data['x'];prior=data['points'];active=data['probability']>=.5
    print('Building fixed linear kernel',photo.shape,flush=True)
    kernel=(text@text.T).toarray()+16*(photo@photo.T).astype('f8')+.25*(prior@prior.T)
    audit=np.flatnonzero(data['audit']);idx={r['id']:i for i,r in enumerate(rows)};oldfit=np.array([idx[r] for r in old['fit_ids']])
    old_delta=predict_kernel(old['model'],kernel[np.ix_(audit,oldfit)])
    fold=np.array([int(c.digest(('v31-expanded-vehicle:'+str(h)).encode())[:8],16)%3 for h in hashes])
    prediction=np.zeros((len(rows),24));history=[]
    # Excluding BOTH hash and group handles images shared by differently named routes.
    for k in range(3):
        query=audit[fold[audit]==k];qh=set(hashes[query]);qg=set(groups[query])
        fit=np.array([i for i in range(len(rows)) if active[i] and hashes[i] not in qh and groups[i] not in qg])
        assert not set(hashes[fit])&qh and not set(groups[fit])&qg
        model=fit_kernel(kernel[np.ix_(fit,fit)],data['target'][fit],30.)
        prediction[query]=predict_kernel(model,kernel[np.ix_(query,fit)])
        item=dict(fold=k,fit_queries=len(fit),evaluation_queries=len(query),seconds=round(time.monotonic()-started,1));history.append(item);print(item,flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],od,prediction[i],active[i]) for i,od in zip(audit,old_delta)],chunksize=8)))
    gain=scores[:,1]-scores[:,0]
    assert abs(scores[:,0].mean()-65.16232563566713)<1e-5,'V21 vehicle replay failed'
    report=dict(baseline_v21_vehicle=float(scores[:,0].mean()),candidate_vehicle=float(scores[:,1].mean()),vehicle_gain=float(gain.mean()),physical_ci95=interval(gain,groups[audit]),recording_ci95=interval(gain,np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in audit])),folds=history,hyperparameters=dict(image_weight=4.,alpha=30.,prior_weight=.25,mode='xy',heading_coupling=.5),scope='Expanded released validation training data; fixed original hyperparameters, query group and exact image hash excluded for every evaluated route. Original audit has been reused historically. Deployment refit and hidden-test performance are unmeasured. Rules must permit released validation labels for Phase 2 training.')
    np.savez_compressed(ROOT/'.cache/v31_expanded_vehicle_public.npz',ids=[rows[i]['id'] for i in audit],scores=scores,delta=prediction[audit])
    c.atomic_json(ROOT/'reports/v31_expanded_vehicle.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
