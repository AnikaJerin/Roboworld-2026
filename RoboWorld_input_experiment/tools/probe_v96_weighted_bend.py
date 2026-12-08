"""Add conditional path-direction correction after retained extent calibration."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v95_weighted_extent import features,radius
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import c,interval


def endpoint_angle(a):
    p=c.integrate(a)[-1];return float(np.arctan2(p[1],p[0]))


def wrap(a):return np.arctan2(np.sin(a),np.cos(a))


def bend(a,angle):
    if abs(angle)<1e-12:return np.asarray(a)
    p=c.integrate(a);q=p.copy();progress=np.linspace(0.,1.,len(p));theta=angle*progress
    q[:,0]=np.cos(theta)*p[:,0]-np.sin(theta)*p[:,1]
    q[:,1]=np.sin(theta)*p[:,0]+np.cos(theta)*p[:,1]
    old=np.diff(p[:,:2],axis=0);new=np.diff(q[:,:2],axis=0)
    delta=wrap(np.arctan2(new[:,1],new[:,0])-np.arctan2(old[:,1],old[:,0]))
    q[1:,2]+=.5*delta
    return c.decode(q,len(a))


def main():
    torch.set_num_threads(3);start=time.monotonic();exp=Experiment()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    with (CACHE/'v95_weighted_extent.pkl').open('rb') as f:previous=pickle.load(f)
    with (CACHE/'v89_nested_metric.pkl').open('rb') as f:representations=pickle.load(f)['models']
    assert previous['report']['accepted'];base=previous['public_actions']
    lookup={r['id']:i for i,r in enumerate(exp.rows)};indices=np.array([lookup[r['id']] for r in dev['rows']])
    outer=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in exp.hashes]);predicted=np.zeros(len(indices));models=[]
    for k in range(3):
        mask=outer[indices]==k;query=indices[mask];representation=representations[k];fit=representation['fit']
        trainbase=exp.nested_teachers(fit);querybase=exp.teacher(fit,query)
        x=features(exp,fit,fit,trainbase,representation);q=features(exp,fit,query,querybase,representation)
        prior=np.array([endpoint_angle(a) for a in trainbase]);truth=np.array([endpoint_angle(exp.rows[i]['actions']) for i in fit])
        y=wrap(truth-prior).clip(-.6,.6)
        weight=np.array([radius(a)/radius(exp.rows[i]['actions']) for i,a in zip(fit,trainbase)]).clip(.25,4.)
        cal=np.array([int(c.digest(('v96-cal:'+h).encode())[:8],16)%5==0 for h in exp.hashes[fit]]);training=~cal;candidates=[]
        for quantile in [.35,.5,.65]:
            net=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=160,max_leaf_nodes=7,
                                              min_samples_leaf=40,l2_regularization=10.,learning_rate=.04,random_state=9611)
            net.fit(x[training],y[training],sample_weight=weight[training]);delta=net.predict(x[cal]).clip(-.25,.25)
            quality=float(np.average(abs(wrap(prior[cal]+delta-truth[cal])),weights=weight[cal]))
            candidates.append((quality,quantile,net))
        quality,quantile,model=min(candidates,key=lambda item:item[0])
        predicted[mask]=np.array([endpoint_angle(a) for a in querybase])+model.predict(q).clip(-.25,.25)
        models.append(dict(model=model,quantile=quantile,representation=representation,calibration_error=quality))
        print('Conditional bend fold',k,'quantile',quantile,'seconds',round(time.monotonic()-start),flush=True)
    strengths=[0.,.25,.5,1.];policies=[base]
    for w in strengths[1:]:policies.append([bend(a,float(np.clip(w*wrap(phi-endpoint_angle(a)),-.15,.15))) for a,phi in zip(base,predicted)])
    ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w,actions in zip(strengths,policies):
            value=float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8))))
            tuning.append(value);print('Conditional bend tuning',w,value,flush=True)
        selected=int(np.argmax(tuning));actions=policies[selected]
        old=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        new=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=new-old;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0)
    report=dict(baseline_v95=float(old.mean()),candidate=float(new.mean()),additional_gain=float(delta.mean()),ci95=ci,
                strength=strengths[selected],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),
                scope='Conditional relative-error weighted endpoint-direction learning on nested out-of-image teachers. '
                      'Smooth curve bend retains initial frame; heading follows half the tangent change. '
                      'Tuning-only strength and exact reused public audit vs retained V95; hidden gain unknown.')
    (ROOT/'reports/v96_weighted_bend.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v96_weighted_bend.pkl').open('wb') as f:pickle.dump(dict(report=report,models=models,public_actions=actions if accepted else base),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
