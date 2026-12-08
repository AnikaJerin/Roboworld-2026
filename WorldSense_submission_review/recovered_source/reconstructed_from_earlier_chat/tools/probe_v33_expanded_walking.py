"""Direct walking routes from additional released image-disjoint examples."""
import argparse,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,fit_kernel,predict_kernel,interval
from tools.probe_v15_vehicle_fidelity import encode,points
from tools.export_v18_walking_heading import apply_route_blend

def score(task):
    row,base,value=task;p,n=points(value)
    return [c.score(apply_route_blend(base,p,n,w),row['actions'],metrics) if w else c.score(base,row['actions'],metrics) for w in [0.,.25,.5,1.]]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--interaction',action='store_true');args=parser.parse_args();family='v34_grounded_walking_interaction' if args.interaction else 'v33_expanded_walking'
    started=time.monotonic();rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen')
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());public=prior['rows'];lookup={r['id']:i for i,r in enumerate(rows)};qi=np.array([lookup[r['id']] for r in public])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)
    assert base['ids']==[r['id'] for r in public];actions=base['base']
    with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:
        ids=z['ids'].tolist();hm=dict(zip(ids,z['hashes'].tolist()));raw=z['vectors'];photo=raw[z['indices']].astype('f4');reorder={rid:i for i,rid in enumerate(ids)};photo=photo[[reorder[r['id']] for r in rows]];hashes=np.array([hm[r['id']] for r in rows])
    photo/=np.maximum(1e-8,np.linalg.norm(photo,axis=1,keepdims=True));excluded=set(hashes[qi]);qgroups={r['group'] for r in public}
    fit=np.array([i for i,r in enumerate(rows) if hashes[i] not in excluded and r['group'] not in qgroups]);assert not set(hashes[fit])&excluded
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    text=pre['vectorizer'].transform(r['instruction'] for r in rows);tk=(text[fit]@text[fit].T).toarray();qk=(text[qi]@text[fit].T).toarray();ik=(photo[fit]@photo[fit].T).astype('f8');iq=(photo[qi]@photo[fit].T).astype('f8');y=np.stack([encode(rows[i]) for i in fit])
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);tuning=[];best=-np.inf;chosen=None;weights=None
    with ProcessPoolExecutor(max_workers=3) as pool:
        for image_weight,alpha in ([(4.,30.),(4.,3.)] if args.interaction else [(1.,30.),(4.,30.),(4.,3.)]):
            train_kernel=tk*(1+image_weight**2*ik) if args.interaction else tk+image_weight**2*ik
            query_kernel=qk*(1+image_weight**2*iq) if args.interaction else qk+image_weight**2*iq
            model=fit_kernel(train_kernel,y,alpha);prediction=predict_kernel(model,query_kernel)
            scores=np.array(list(pool.map(score,[(public[i],actions[i],prediction[i]) for i in np.flatnonzero(tune)],chunksize=8)));means=scores.mean(0);choice=int(means.argmax());item=dict(image_weight=image_weight,alpha=alpha,tuning=means.tolist(),weight=[0.,.25,.5,1.][choice]);tuning.append(item);print('Expanded walking',item,'fit',len(fit),'seconds',round(time.monotonic()-started,1),flush=True)
            if means[choice]>best:best=float(means[choice]);chosen=(image_weight,alpha,choice);weights=dict(model=model,text_reference=text[fit],picture_reference=photo[fit],fit_ids=[rows[i]['id'] for i in fit],prediction=prediction)
        prediction=weights['prediction'];scores=np.array(list(pool.map(score,[(public[i],actions[i],prediction[i]) for i in np.flatnonzero(audit)],chunksize=8)))
    selected=scores[:,chosen[2]];gain=selected-scores[:,0];report=dict(baseline_v21_walking=float(scores[:,0].mean()),candidate_walking=float(selected.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),selection=chosen,weight=[0.,.25,.5,1.][chosen[2]],fit_queries=len(fit),fit_physical_images=len(set(hashes[fit])),tuning=tuning,scope='Additional released val_seen routes only; all original public route groups and exact initial-image hashes excluded from fitting. Direct normalized shape, extent and duration prediction. Original reused tuning selects model and blend; paired official audit on V21 common-parent walking proxy, not hidden performance.')
    report['interaction']=args.interaction
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    with (ROOT/f'.cache/{family}.pkl').open('wb') as f:pickle.dump(dict(**weights,report=report),f)
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',ids=[r['id'] for r in public],prediction=prediction,scores=scores);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
