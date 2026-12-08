"""Cumulative image-disjoint vehicle refinements with reference-distribution features."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v94_adaptive_posterior import options,query_options,context_features
from tools.probe_v95_weighted_extent import features,radius,scale_route
from tools.probe_v96_weighted_bend import endpoint_angle,wrap
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import c,interval

FAMILIES=['extent','shape','heading','progress']

def load(path):
    with path.open('rb') as f:return pickle.load(f)


def frame(a):
    p=c.resampled(a,9);angle=endpoint_angle(a);r=max(.2,float(np.linalg.norm(p[-1,:2])))
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    shape=(p[:,:2]@rot)/r-np.linspace(0,1,9)[:,None]*np.array([1.,0.])
    shape[0]=0.;shape[-1]=0.
    return shape,rot,r


def progress(a):
    p=c.integrate(a);distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
    return np.interp(np.linspace(0,1,9),np.linspace(0,1,len(p)),distance/max(1e-5,distance[-1]))


def target(kind,base,truth):
    if kind=='extent':return np.array([np.log(radius(b)/radius(a)) for a,b in zip(base,truth)]).clip(-1.5,1.5)[:,None]
    if kind=='shape':return np.stack([(frame(b)[0][1:-1]-frame(a)[0][1:-1]).ravel() for a,b in zip(base,truth)]).clip(-.6,.6)
    if kind=='heading':return np.stack([c.resampled(b,9)[1:,2]-c.resampled(a,9)[1:,2] for a,b in zip(base,truth)]).clip(-1.5,1.5)
    if kind=='progress':return np.stack([progress(b)[1:-1]-progress(a)[1:-1] for a,b in zip(base,truth)]).clip(-.4,.4)
    raise ValueError(kind)


def apply(kind,current,anchor,prediction,strength):
    if strength==0:return np.asarray(current)
    if kind=='extent':
        desired=radius(anchor)*np.exp(float(np.clip(prediction[0],-.5,.5)))
        return scale_route(current,np.exp(np.clip(strength*np.log(desired/radius(current)),-.25,.25)))
    p=c.integrate(current);t=np.linspace(0,1,len(p));grid=np.linspace(0,1,9)
    if kind=='shape':
        oldshape,_,_=frame(anchor);desired=oldshape.copy();desired[1:-1]+=np.clip(prediction.reshape(7,2),-.25,.25)
        shape,rot,r=frame(current);delta=strength*(desired-shape);delta=np.clip(delta,-.15,.15);delta[0]=0.;delta[-1]=0.
        change=np.stack([np.interp(t,grid,delta[:,j]) for j in range(2)],1)@rot.T*r
        q=p.copy();q[:,:2]+=change
        old=np.diff(p[:,:2],axis=0);new=np.diff(q[:,:2],axis=0)
        tangent=wrap(np.arctan2(new[:,1],new[:,0])-np.arctan2(old[:,1],old[:,0]));q[1:,2]+=.5*tangent
        return c.decode(q,len(current))
    if kind=='heading':
        desired=c.resampled(anchor,9)[:,2].copy();desired[1:]+=np.clip(prediction,-.75,.75)
        existing=c.resampled(current,9)[:,2];delta=np.r_[0.,np.clip(strength*(desired-existing)[1:],-.35,.35)]
        q=p.copy();q[:,2]+=np.interp(t,grid,delta);return c.decode(q,len(current))
    if kind=='progress':
        desired=progress(anchor);desired[1:-1]+=np.clip(prediction,-.25,.25)
        desired[0]=0.;desired[-1]=1.;desired=np.maximum.accumulate(desired.clip(0,1))
        desired=(1-strength)*progress(current)+strength*desired
        distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))];distance/=max(1e-8,distance[-1])
        unique,indices=np.unique(distance,return_index=True)
        if len(unique)<2:return np.asarray(current)
        positions=np.interp(t,grid,desired)
        q=np.stack([np.interp(positions,unique,p[indices,j]) for j in range(3)],1);q[0]=0.
        return c.decode(q,len(current))
    raise ValueError(kind)


def feature_fit(exp,fit,base,rep):
    inner=np.array([int(c.digest(('v94-inner:'+h).encode())[:8],16)%3 for h in exp.hashes[fit]])
    confidence=np.zeros((len(fit),102),dtype='f4') if False else None
    for j in range(3):
        selected=np.flatnonzero(inner==j);q=fit[selected];bank=fit[inner!=j]
        _,vectors=options(exp,[base[i] for i in selected],q,bank)
        if confidence is None:confidence=np.empty((len(fit),vectors.shape[1]),dtype='f4')
        confidence[selected]=vectors
    svd=TruncatedSVD(64,n_iter=4,random_state=9811).fit(exp.text[fit])
    x=np.c_[features(exp,fit,fit,base,rep),confidence,svd.transform(exp.text[fit])].astype('f4')
    return x,svd


def feature_query(exp,fit,query,base,rep,bank,svd):
    _,confidence=options(exp,base,query,bank)
    return np.c_[features(exp,fit,query,base,rep),confidence,svd.transform(exp.text[query])].astype('f4')


def fit_stage(kind,x,base,truth,hashes):
    y=target(kind,base,truth);weight=np.array([radius(a)/radius(b) for a,b in zip(base,truth)]).clip(.25,4.)
    if kind=='heading':weight=np.array([1/(.25+np.mean(abs(c.resampled(b,9)[:,2]))) for b in truth]).clip(.5,4.)
    cal=np.array([int(c.digest(('v98-'+kind+'-cal:'+h).encode())[:8],16)%5==0 for h in hashes]);train=~cal
    candidates=[]
    # One held-image calibration split selects quantile and complexity, never query labels.
    settings=[(.5,7,40),(.5,15,30),(.35,7,40),(.65,7,40)] if kind=='extent' else [(.5,7,40),(.5,15,30)]
    for quantile,leaves,minleaf in settings:
        models=[];pred=[]
        for j in range(y.shape[1]):
            net=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=180,max_leaf_nodes=leaves,min_samples_leaf=minleaf,l2_regularization=10.,learning_rate=.04,random_state=9811+j)
            net.fit(x[train],y[train,j],sample_weight=weight[train]);models.append(net);pred.append(net.predict(x[cal]))
        prediction=np.stack(pred,1)
        if kind=='extent':
            prior=np.array([radius(a) for a in base])[cal];true=np.array([radius(a) for a in truth])[cal]
            quality=float(np.mean(abs(prior*np.exp(prediction[:,0].clip(-.5,.5))-true)/true))
        else:quality=float(np.average(np.mean(abs(prediction-y[cal]),1),weights=weight[cal]))
        candidates.append(dict(models=models,quality=quality,quantile=quantile,leaves=leaves,minleaf=minleaf))
    return min(candidates,key=lambda v:v['quality'])


def predict(stage,x):return np.stack([model.predict(x) for model in stage['models']],1)


def main():
    torch.set_num_threads(3);start=time.monotonic();exp=Experiment();dev=load(CACHE/'vehicle_development.pkl');source=load(CACHE/'v96_weighted_bend.pkl')['public_actions']
    representations=load(CACHE/'v89_nested_metric.pkl')['models'];lookup={r['id']:i for i,r in enumerate(exp.rows)};indices=np.array([lookup[r['id']] for r in dev['rows']])
    outer=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in exp.hashes]);contexts=[]
    for k in range(3):
        path=CACHE/f'v98_context_{k}.pkl'
        if path.exists():contexts.append(load(path));continue
        mask=outer[indices]==k;query=indices[mask];rep=representations[k];fit=rep['fit'];trainbase=exp.nested_teachers(fit);querybase=exp.teacher(fit,query)
        x,svd=feature_fit(exp,fit,trainbase,rep);q=feature_query(exp,fit,query,querybase,rep,np.flatnonzero(outer!=k),svd)
        ctx=dict(mask=mask,fit=fit,query=query,base=trainbase,querybase=querybase,x=x,q=q,svd=svd,representation=rep)
        with path.open('wb') as f:pickle.dump(ctx,f)
        contexts.append(ctx);print('Enhanced reference features fold',k,'shape',x.shape,'seconds',round(time.monotonic()-start),flush=True)
    current=source;ledger=[];saved=[]
    for kind in FAMILIES:
        predictions=np.zeros((len(indices),target(kind,[contexts[0]['base'][0]],[exp.rows[contexts[0]['fit'][0]]['actions']]).shape[1]));anchors=[None]*len(indices);models=[]
        for k,ctx in enumerate(contexts):
            path=CACHE/f'v98_{kind}_{k}.pkl'
            if path.exists():stage=load(path)
            else:
                stage=fit_stage(kind,ctx['x'],ctx['base'],[exp.rows[i]['actions'] for i in ctx['fit']],exp.hashes[ctx['fit']])
                with path.open('wb') as f:pickle.dump(stage,f)
            predictions[ctx['mask']]=predict(stage,ctx['q']);models.append(stage)
            for i,a in zip(np.flatnonzero(ctx['mask']),ctx['querybase']):anchors[i]=a
            print('Enhanced',kind,'fold',k,'calibration',stage['quality'],'seconds',round(time.monotonic()-start),flush=True)
        strengths=[0.,.25,.5,1.];policies=[current]+[[apply(kind,a,b,p,w) for a,b,p in zip(current,anchors,predictions)] for w in strengths[1:]]
        ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for w,actions in zip(strengths,policies):
                tuning.append(float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8)))))
                print('Enhanced',kind,'strength',w,'tuning',tuning[-1],flush=True)
            selected=int(np.argmax(tuning));actions=policies[selected]
            old=np.array(list(pool.map(official,[(current[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
            new=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        delta=new-old;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0)
        report=dict(kind=kind,baseline=float(old.mean()),candidate=float(new.mean()),additional_vehicle_gain=float(delta.mean()),ci95=ci,strength=strengths[selected],tuning=tuning,accepted=accepted)
        if accepted:current=actions
        ledger.append(report);saved.append(dict(kind=kind,models=models))
        (ROOT/'reports/v98_cumulative_reference_features.json').write_text(json.dumps(dict(stages=ledger,seconds=round(time.monotonic()-start),scope='Sequential corrections on confirmed V93 CV paths. Features add image-disjoint reference-distribution statistics and instruction TFIDF components. Query image/group labels excluded from fitting; internal image calibration chooses model, public tuning strength, exact reused public audit accepts stages. Hidden gain unknown.'),indent=2))
        with (CACHE/'v98_cumulative_reference_features.pkl').open('wb') as f:pickle.dump(dict(stages=ledger,models=saved,public_actions=current),f)
        print(json.dumps(report,indent=2),flush=True)
    print('Retained extra vehicle gains',sum(s['additional_vehicle_gain'] for s in ledger if s['accepted']),flush=True)

if __name__=='__main__':main()
