"""Test navigation-pretrained language-image interactions over the confirmed RGB vehicle model."""
import json,pickle,time,itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,baseline_data,fit_kernel,predict_kernel,apply_option,evaluate,OPTIONS,interval

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def main():
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows)
    with (ROOT/'.cache/vehicle_visual_kernel_auto.pkl').open('rb') as f:current=pickle.load(f)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:pictures=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    with np.load(ROOT/'.cache/omnivla_vehicle_grounding_inputs.npz') as z:assert z['ids'].tolist()==[r['id'] for r in rows];ground=z['features'].astype('f4')
    held_hashes={mapping[r['id']] for i,r in enumerate(rows) if not data['fit'][i]};fit=np.array([i for i,r in enumerate(rows) if data['fit'][i] and data['probability'][i]>=.5 and mapping[r['id']] not in held_hashes]);tune=np.flatnonzero(data['tune']);audit=np.flatnonzero(data['audit']);order=np.r_[fit,tune,audit];nf=len(fit);nt=len(tune)
    photo=[]
    for i in order:
        h=mapping[rows[i]['id']];parts=[*pictures[h],nav[h]];photo.append(np.concatenate([p.astype('f4')/max(1e-8,np.linalg.norm(p.astype('f4'))) for p in parts])/np.sqrt(3))
    photo=np.array(photo,dtype='f4');g=ground[order];grounded=(np.c_[normalize(g[:,:1024]),normalize(g[:,1024:2048]),normalize(g[:,2048:])]/np.sqrt(3)).astype('f4')
    text=data['x'][order];prior=data['points'][order];text_kernel=(text@text[:nf].T).toarray();prior_kernel=prior@prior[:nf].T;photo_kernel=photo@photo[:nf].T
    old_kernel=text_kernel+16*photo_kernel.astype('f8')+.25*prior_kernel;old_delta=predict_kernel(current['model'],old_kernel[nf:]);old_support=np.clip((photo_kernel[nf:].max(1)-current['support_threshold']+.05)/.05,0,1)
    old_actions=[apply_option(data['base'][i],d,OPTIONS[current['selection'][3]],s) if data['probability'][i]>=.5 else data['base'][i] for i,d,s in zip(order[nf:],old_delta,old_support)]
    baseline_tune=np.array([c.score(a,rows[i]['actions'],metrics) for i,a in zip(tune,old_actions[:nt])]);best=float(baseline_tune.mean());selected=None;model=None;history=[];started=time.monotonic();hashes=np.array([mapping[rows[i]['id']] for i in fit])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ground_weight,alpha in itertools.product([.5,1.,2.],[10.,30.]):
            image=np.c_[photo,ground_weight*grounded]/np.sqrt(1+ground_weight**2);image=image.astype('f4');ik=image@image[:nf].T;neighbors=ik[:nf].copy();neighbors[hashes[:,None]==hashes[None,:]]=-1;threshold=float(np.quantile(neighbors.max(1),.05));support=np.clip((ik.max(1)-threshold+.05)/.05,0,1)
            kernel=text_kernel+16*ik.astype('f8')+.25*prior_kernel;fitted=fit_kernel(kernel[:nf],data['target'][fit],alpha);pred=predict_kernel(fitted,kernel[nf:nf+nt]);scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],d,data['probability'][i]>=.5,s) for i,d,s in zip(tune,pred,support[nf:nf+nt])],chunksize=8)));choice=int(scores.mean(0).argmax());value=float(scores[:,choice].mean());history.append(dict(ground_weight=ground_weight,alpha=alpha,option=OPTIONS[choice],tuning=value));print('Language-grounded vehicle',history[-1],'confirmed comparator tuning',float(baseline_tune.mean()),'seconds',round(time.monotonic()-started,1),flush=True)
            if value>best+.001:best=value;selected=(ground_weight,alpha,choice);model=fitted;selected_threshold=threshold
        with np.load(ROOT/'.cache/vehicle_visual_kernel_auto_audit.npz') as z:assert z['ids'].tolist()==[rows[i]['id'] for i in audit];baseline=z['selected']
        if selected is None:chosen=baseline.copy();deltas=np.zeros((len(audit),24))
        else:
            w,alpha,option=selected;image=(np.c_[photo,w*grounded]/np.sqrt(1+w*w)).astype('f4');ik=image@image[:nf].T;kernel=text_kernel+16*ik.astype('f8')+.25*prior_kernel;deltas=predict_kernel(model,kernel[nf+nt:]);support=np.clip((ik.max(1)-selected_threshold+.05)/.05,0,1);scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],d,data['probability'][i]>=.5,s) for i,d,s in zip(audit,deltas,support[nf+nt:])],chunksize=8)));chosen=scores[:,option]
    gain=chosen-baseline;report=dict(vehicle_baseline=float(baseline.mean()),vehicle_candidate=float(chosen.mean()),vehicle_gain=float(gain.mean()),ci95=interval(gain,np.array([rows[i]['group'] for i in audit])),recording_ci95=interval(gain,np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in audit])),selection=None if selected is None else [*selected[:2],OPTIONS[selected[2]]],history=history,scope='Exact currently deployed vehicle comparator from the confirmed 51.592298 submission. Added frozen language-conditioned navigation pretraining, with cross-fitted route-error targets and image-disjoint groups. Tuning selects all new policy choices; public audit reused and hidden score unknown.')
    c.atomic_json(ROOT/'reports/vehicle_language_grounding.json',report)
    if selected is not None:
        with (ROOT/'.cache/vehicle_language_grounding.pkl').open('wb') as f:pickle.dump(dict(model=model,selection=selected,support_threshold=selected_threshold,text_reference=text[:nf],picture_reference=image[:nf],prior_reference=prior[:nf],fit_ids=[rows[i]['id'] for i in fit],report=report),f)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)
if __name__=='__main__':main()
