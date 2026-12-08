"""Learn a conservative change guard on actor-held training images only.

All images used for selecting the actor checkpoint are excluded. A separate
image-held calibration split chooses the guard; public labels never fit it.
"""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,decode,infer,ROOT,c,metrics,interval,inputs,pack,tensor_pack,Routes,paired_utility,N,blend

def features(base,new):
    def stats(actions):
        p=c.integrate(actions);xy=p[:,:2];steps=np.diff(xy,axis=0);turn=np.diff(p[:,2]);return [np.log(max(.1,np.linalg.norm(xy,axis=1).max())),np.log(max(.1,np.linalg.norm(steps,axis=1).sum())),np.log(len(actions)),np.linalg.norm(xy[-1]),p[-1,2],turn.clip(0).sum(),-turn.clip(max=0).sum()]
    a=np.array([stats(v) for v in base]);b=np.array([stats(v) for v in new]);shape=np.stack([(c.resampled(v,9)-c.resampled(u,9))[1:].ravel()/np.tile([3,3,2],8) for u,v in zip(base,new)])
    return np.c_[a,b,b-a,shape].astype('f4')

def actual_score(task):
    row,old,new,keep=task;return c.score(new if keep else old,row['actions'],metrics)

def main():
    torch.set_num_threads(3);train,public,raw,hashes=inputs();nt=len(train);held=np.flatnonzero([int(h[:8],16)%20==0 for h in hashes[:nt]]);checkpoint_selection=held[np.linspace(0,len(held)-1,min(768,len(held))).astype(int)];excluded_hashes={hashes[i] for i in checkpoint_selection};ix=np.array([i for i in held if hashes[i] not in excluded_hashes]);assert len(ix)>1000
    saved=torch.load(ROOT/'.cache/v63_full_decoder_routes_seed6311.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw[ix]-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:coarse=z['points'][ix];nc=z['counts'][ix]
    p=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),v[:,a]) for a in range(3)],1) for v in coarse]);s=encode(p,nc);net=MixtureRoutes(x.shape[1]);net.load_state_dict(saved['best_state']);value,logits=infer(net,x,torch.tensor(s));chosen=logits.argmax(1);paths,counts=decode(value[np.arange(len(ix)),chosen]);old=[c.decode(p,int(n)) for p,n in zip(coarse,nc)];new=[c.decode(p,int(n)) for p,n in zip(paths,counts)];f=features(old,new)
    refs=tensor_pack(pack(Routes([train[i]['actions'] for i in ix])),'cpu');qold=paired_utility(tensor_pack(pack(Routes(old)),'cpu'),refs).numpy()*100;qnew=paired_utility(tensor_pack(pack(Routes(new)),'cpu'),refs).numpy()*100;gain=qnew-qold
    ih=np.array(hashes[:nt])[ix];calibration=np.array([int(h[8:16],16)%5==0 for h in ih]);fit=~calibration;assert not set(ih[fit])&set(ih[calibration]);assert not set(ih)&{hashes[i] for i in checkpoint_selection};models=[('tree',DecisionTreeRegressor(max_depth=2,min_samples_leaf=180,random_state=6611)),('ridge',make_pipeline(StandardScaler(),Ridge(alpha=1000.)))]
    best=0.;selected=None;chosen_model=None;trials=[]
    for name,model in models:
        model.fit(f[fit],gain[fit]);prediction=model.predict(f[calibration])
        for threshold in [0.,.5,1.]:
            keep=prediction>threshold;extra=np.where(keep,0.,-gain[calibration]);ci=interval(extra,ih[calibration]);entry=dict(model=name,threshold=threshold,extra=float(extra.mean()),ci95=ci,retained_old_fraction=float((~keep).mean()));trials.append(entry);print('Training-only route guard',entry,flush=True)
            if extra.mean()>best and ci[0]>0:best=float(extra.mean());selected=(name,threshold);chosen_model=model
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as stream:publicold=pickle.load(stream)['base']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:paths=z['paths'];counts=z['counts'];incumbent=z['candidate']
    publicnew=[blend(a,p,int(n),1.) for a,p,n in zip(publicold,paths,counts)];query=features(publicold,publicnew);keep=np.ones(len(public),dtype=bool) if selected is None else chosen_model.predict(query)>selected[1]
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit']);current_report=json.loads((ROOT/'reports/v63_full_decoder_routes_seed6311.json').read_text());baseline_tune=max(current_report['tuning'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        tune_score=float(np.mean(list(pool.map(actual_score,[(public[i],publicold[i],publicnew[i],keep[i]) for i in np.flatnonzero(tune)],chunksize=8))))
        accepted=selected is not None and tune_score>baseline_tune+1e-5
        finalkeep=keep if accepted else np.ones(len(public),dtype=bool)
        candidate=np.array(list(pool.map(actual_score,[(public[i],publicold[i],publicnew[i],finalkeep[i]) for i in np.flatnonzero(audit)],chunksize=8)))
    extra=candidate-incumbent;ci=interval(extra,np.array([r['group'] for r in public])[audit]);report=dict(training_actor_held_examples=len(ix),checkpoint_selection_examples_excluded=len(held)-len(ix),guard_fit_examples=int(fit.sum()),guard_calibration_examples=int(calibration.sum()),training_trials=trials,training_selected=selected,training_calibration_gain=best,tuning=tune_score,baseline_v63_tuning=baseline_tune,baseline_v63=float(incumbent.mean()),candidate_walking=float(candidate.mean()),gain_vs_v63=float(extra.mean()),ci95_vs_v63=ci,guard_accepted=accepted,export_supported=bool(accepted and ci[0]>0),scope='Guard trained only on actor-held training images, excluding all checkpoint-selection examples, with separate image-disjoint calibration. Input-only route geometry predicts expected change gain; exact official public tuning/audit vs V63, audit historically reused.')
    c.atomic_json(ROOT/'reports/v66_safe_route_improvement.json',report)
    with (ROOT/'.cache/v66_safe_route_guard.pkl').open('wb') as stream:pickle.dump(dict(model=chosen_model,selection=selected,report=report),stream)
    np.savez_compressed(ROOT/'.cache/v66_safe_route_guard_public.npz',keep=finalkeep,candidate=candidate);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
