"""Conditional discrete duration decisions after retained geometry improvements."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v95_weighted_extent import features
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import c,interval


def count_tables():
    ate=np.zeros((64,64));rpe=np.zeros_like(ate)
    for p in range(1,65):
        for r in range(1,65):
            t=np.arange(r+1);pred=np.minimum(t/p,1.);ref=t/r
            ate[p-1,r-1]=np.sqrt(np.mean((pred[1:]-ref[1:])**2))
            rpe[p-1,r-1]=np.sqrt(np.mean((np.diff(pred)-np.diff(ref))**2))
    return ate,rpe


def decide(base,probabilities,classes,beta):
    ate,rpe=count_tables();result=[]
    for a,p in zip(base,probabilities):
        old=len(a);points=c.integrate(a);length=np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1).sum()
        value=.1/(1+length*ate)+.1/(1+length*rpe)
        expected=(1-beta)*(value[:,np.asarray(classes,dtype=int)-1]@p)+beta*value[:,old-1]
        lo=max(1,int(np.floor(old*.7)));hi=min(64,int(np.ceil(old*1.4)))
        valid=np.arange(lo,hi+1);n=int(valid[expected[valid-1].argmax()])
        if expected[n-1]<=expected[old-1]+1e-6:n=old
        result.append(np.asarray(a) if n==old else c.decode(points,n))
    return result


def main():
    torch.set_num_threads(3);start=time.monotonic();exp=Experiment()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    with (CACHE/'v96_weighted_bend.pkl').open('rb') as f:previous=pickle.load(f)
    with (CACHE/'v89_nested_metric.pkl').open('rb') as f:representations=pickle.load(f)['models']
    base=previous['public_actions'];lookup={r['id']:i for i,r in enumerate(exp.rows)};indices=np.array([lookup[r['id']] for r in dev['rows']])
    outer=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in exp.hashes]);all_classes=np.arange(1,65);probabilities=np.zeros((len(indices),64));models=[]
    for k in range(3):
        mask=outer[indices]==k;query=indices[mask];representation=representations[k];fit=representation['fit']
        trainbase=exp.nested_teachers(fit);querybase=exp.teacher(fit,query)
        x=features(exp,fit,fit,trainbase,representation);q=features(exp,fit,query,querybase,representation)
        target=np.array([len(exp.rows[i]['actions']) for i in fit]);cal=np.array([int(c.digest(('v97-cal:'+h).encode())[:8],16)%5==0 for h in exp.hashes[fit]]);training=~cal
        candidates=[]
        for leaf in [16,32,64]:
            model=ExtraTreesClassifier(n_estimators=160,max_depth=10,min_samples_leaf=leaf,max_features=.7,n_jobs=3,random_state=9711)
            model.fit(x[training],target[training]);p=model.predict_proba(x[cal]);mapping={v:j for j,v in enumerate(model.classes_)}
            nll=float(np.mean([-np.log(max(1e-8,p[i,mapping[n]])) if n in mapping else -np.log(1e-8) for i,n in enumerate(target[cal])]))
            candidates.append((nll,leaf,model))
        nll,leaf,model=min(candidates,key=lambda v:v[0]);p=model.predict_proba(q)
        probabilities[np.ix_(np.flatnonzero(mask),model.classes_.astype(int)-1)]=p
        models.append(dict(model=model,representation=representation,leaf=leaf,calibration_nll=nll))
        print('Duration fold',k,'leaf',leaf,'seconds',round(time.monotonic()-start),flush=True)
    betas=[1.,.75,.5,.25,0.];policies=[decide(base,probabilities,all_classes,beta) for beta in betas]
    ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for beta,actions in zip(betas,policies):
            value=float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8))))
            tuning.append(value);print('Duration tuning',beta,value,flush=True)
        selected=int(np.argmax(tuning));actions=policies[selected]
        old=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        new=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=new-old;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0)
    report=dict(baseline=float(old.mean()),candidate=float(new.mean()),additional_gain=float(delta.mean()),ci95=ci,
                beta=betas[selected],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),
                scope='Image-disjoint conditional action-count posterior; decision minimizes expected pose-window errors for the retained curve. '
                      'Tuning-only prior strength; exact reused public audit checks geometry, heading and timing together. Hidden gain unknown.')
    (ROOT/'reports/v97_duration.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v97_duration.pkl').open('wb') as f:pickle.dump(dict(report=report,models=models,public_actions=actions if accepted else base),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
