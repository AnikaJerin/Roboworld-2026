"""Conditional relative-distance decisions on top of the retained adaptive policy."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v94_adaptive_posterior import context_features
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import c,interval


def radius(a):return max(.1,float(np.linalg.norm(c.integrate(a)[:,:2],axis=1).max()))


def features(exp,fit,queries,base,representation):
    context=context_features(exp,fit,queries,representation)
    geometry=[]
    for a in base:
        r=radius(a);p=c.resampled(a,9)
        geometry.append(np.r_[p[1:].ravel()/np.tile([r,r,np.pi],8),np.log(r),np.log(len(a))])
    return np.c_[context,np.asarray(geometry)].astype('f4')


def scale_route(a,factor):
    a=np.asarray(a).copy();a[:,:2]*=factor
    return c.capped(a)


def main():
    torch.set_num_threads(3);start=time.monotonic();exp=Experiment()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    with (CACHE/'v94_adaptive_posterior.pkl').open('rb') as f:previous=pickle.load(f)
    with (CACHE/'v89_nested_metric.pkl').open('rb') as f:representations=pickle.load(f)['models']
    assert previous['report']['accepted'];base=previous['public_actions']
    lookup={r['id']:i for i,r in enumerate(exp.rows)};indices=np.array([lookup[r['id']] for r in dev['rows']])
    fold=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in exp.hashes])
    predicted=np.zeros(len(indices));models=[]
    for k in range(3):
        mask=fold[indices]==k;query=indices[mask];representation=representations[k];fit=representation['fit']
        trainbase=exp.nested_teachers(fit);querybase=exp.teacher(fit,query)
        x=features(exp,fit,fit,trainbase,representation);q=features(exp,fit,query,querybase,representation)
        prior_radius=np.array([radius(a) for a in trainbase]);truth_radius=np.array([radius(exp.rows[i]['actions']) for i in fit])
        y=np.log(truth_radius/prior_radius).clip(-1.5,1.5)
        weight=(prior_radius/truth_radius).clip(.25,4.)
        cal=np.array([int(c.digest(('v95-cal:'+h).encode())[:8],16)%5==0 for h in exp.hashes[fit]]);training=~cal
        candidates=[]
        for quantile in [.35,.5,.65]:
            net=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=160,max_leaf_nodes=7,
                                              min_samples_leaf=40,l2_regularization=10.,learning_rate=.04,random_state=9511)
            net.fit(x[training],y[training],sample_weight=weight[training]);delta=net.predict(x[cal]).clip(-.5,.5)
            # Relative endpoint error approximates the multiplicative full-route
            # metric for locally straight vehicle paths; no query labels used.
            quality=float(np.average(np.abs(prior_radius[cal]*np.exp(delta)-truth_radius[cal])/truth_radius[cal]))
            candidates.append((quality,quantile,net))
        quality,quantile,model=min(candidates,key=lambda item:item[0])
        predicted[mask]=np.array([radius(a) for a in querybase])*np.exp(model.predict(q).clip(-.5,.5))
        models.append(dict(model=model,quantile=quantile,representation=representation,calibration_relative_error=quality))
        print('Conditional extent fold',k,'selected quantile',quantile,'seconds',round(time.monotonic()-start),flush=True)
    options=[0.,.25,.5,1.];policies=[base]
    for w in options[1:]:
        policies.append([scale_route(a,np.exp(np.clip(w*np.log(r/radius(a)),-.3,.3))) for a,r in zip(base,predicted)])
    ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w,actions in zip(options,policies):
            score=float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8))))
            tuning.append(score);print('Conditional extent tuning',w,score,flush=True)
        selected=int(np.argmax(tuning));actions=policies[selected]
        old=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        new=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=new-old;ci=interval(delta,dev['groups'][dev['audit']])
    accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0)
    report=dict(baseline_v94=float(old.mean()),candidate=float(new.mean()),additional_gain=float(delta.mean()),ci95=ci,
                weight=options[selected],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),
                scope='Conditional relative-error weighted quantile extent prediction, trained only outside each evaluated image/group cohort. '
                      'Corrects absolute extent while retaining V94 route shape, heading and duration. Tuning-only strength, exact reused public paired audit; hidden gain unknown.')
    (ROOT/'reports/v95_weighted_extent.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v95_weighted_extent.pkl').open('wb') as f:pickle.dump(dict(report=report,models=models,public_actions=actions if accepted else base),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
