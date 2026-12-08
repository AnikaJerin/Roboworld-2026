"""Learn route-bank trust with nested image-disjoint counterfactual rewards."""
import json,pickle,time,re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v87_vehicle_posterior import policies
from tools.probe_v58_multimodal_routes import blend,Routes,pack,tensor_pack
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import c,interval

ALPHAS=[0.,.25,.5,1.]


def options(exp,base,queries,bank):
    kernel=exp.kernel[np.ix_(queries,bank)]
    assert not set(exp.hashes[queries])&set(exp.hashes[bank])
    return query_options(base,kernel,bank,[r['actions'] for r in exp.rows],exp.truth,
                         [exp.rows[i]['instruction'] for i in queries])


def query_options(base,kernel,bank,reference_actions,reference_truth,instructions):
    """Label-free query inference; only the released reference bank has poses."""
    ix=np.argpartition(kernel,-16,axis=1)[:,-16:];order=np.argsort(np.take_along_axis(kernel,ix,axis=1),axis=1)[:,::-1]
    ix=np.take_along_axis(ix,order,axis=1);scores=np.take_along_axis(kernel,ix,axis=1);neighbors=bank[ix]
    proposals,choices=policies(base,neighbors,scores,reference_actions,temperatures=(1.,))
    result=[]
    for amount in ALPHAS:
        result.append([a if amount==0 or int(k)==0 else blend(a,c.resampled(b,17),len(b),amount)
                       for a,b,k in zip(base,proposals[0],choices[0])])
    weights=torch.tensor(scores-scores.max(1,keepdims=True)).softmax(1).numpy()
    picture=[]
    for i,(a,b) in enumerate(zip(base,proposals[0])):
        p=c.resampled(a,9);q=c.resampled(b,9);radius=max(.1,float(np.linalg.norm(p[:,:2],axis=1).max()))
        refs=reference_truth[neighbors[i]];relative=((refs-p[None])/[radius,radius,np.pi]).reshape(16,-1)
        mean=(relative*weights[i,:,None]).sum(0);std=np.sqrt((relative.square() if hasattr(relative,'square') else relative**2).T@weights[i]-mean**2+1e-8)
        entropy=-np.sum(weights[i]*np.log(weights[i]+1e-12))
        terms=[scores[i,0],scores[i].std(),scores[i,0]-scores[i,-1],entropy,np.log(radius),np.log(len(a)),np.log(len(b)),
               *(((q-p)/[radius,radius,np.pi]).ravel()),*mean,*std]
        text=instructions[i].lower()
        terms.extend(len(re.findall(r'\b'+word+r'\b',text)) for word in ['left','right','straight','slight','sharp','curve','puddle','end','visible','stop','past','before','after','intersection'])
        picture.append(terms)
    return result,np.asarray(picture,dtype='f4')


def context_features(exp,fit,queries,representation):
    matrix=exp.kernel[np.ix_(queries,fit)]
    centered=matrix-matrix.mean(1)[:,None]-representation['mean'][None]+representation['overall']
    return np.clip(representation['scaler'].transform(representation['svd'].transform(centered)),-8,8).astype('f4')


def main():
    torch.set_num_threads(3);start=time.monotonic();exp=Experiment()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    with (CACHE/'v87_posterior.pkl').open('rb') as f:baseline=pickle.load(f)['public_actions']
    with (CACHE/'v89_nested_metric.pkl').open('rb') as f:representations=pickle.load(f)['models']
    lookup={r['id']:i for i,r in enumerate(exp.rows)};indices=np.array([lookup[r['id']] for r in dev['rows']])
    outer=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in exp.hashes])
    final=[None]*len(indices);saved=[]
    for fold in range(3):
        mask=outer[indices]==fold;queries=indices[mask];representation=representations[fold];fit=representation['fit']
        assert not set(exp.hashes[fit])&set(exp.hashes[queries])
        fitbase=exp.nested_teachers(fit)
        inner=np.array([int(c.digest(('v94-inner:'+h).encode())[:8],16)%3 for h in exp.hashes[fit]])
        candidates=[[None]*len(fit) for _ in ALPHAS];features=[None]*len(fit)
        for j in range(3):
            selected=np.flatnonzero(inner==j);q=fit[selected];bank=fit[inner!=j]
            actions,x=options(exp,[fitbase[i] for i in selected],q,bank)
            for local,i in enumerate(selected):
                features[i]=x[local]
                for k in range(len(ALPHAS)):candidates[k][i]=actions[k][local]
        x=np.c_[np.asarray(features),context_features(exp,fit,fit,representation)]
        assert np.isfinite(x).all()
        refs=tensor_pack(pack(Routes([exp.rows[i]['actions'] for i in fit])),'cpu')
        reward=np.stack([proxy(a,refs) for a in candidates],1);target=reward-reward[:,1:2]
        cal=np.array([int(c.digest(('v94-cal:'+h).encode())[:8],16)%5==0 for h in exp.hashes[fit]]);training=~cal
        scale=StandardScaler().fit(x[training]);xs=scale.transform(x)
        attempts=[]
        for name,model in [('ridge',Ridge(alpha=100.)),('tree24',ExtraTreesRegressor(n_estimators=160,max_depth=7,min_samples_leaf=24,max_features=.7,n_jobs=3,random_state=9411)),('tree48',ExtraTreesRegressor(n_estimators=160,max_depth=7,min_samples_leaf=48,max_features=.7,n_jobs=3,random_state=9411))]:
            model.fit(xs[training],target[training]);prediction=model.predict(xs)
            for threshold in [.25,1.,2.]:
                choice=prediction.argmax(1);choice=np.where(prediction[np.arange(len(fit)),choice]>threshold,choice,1)
                value=float(target[cal,choice[cal]].mean())
                attempts.append(dict(name=name,model=model,threshold=threshold,value=value))
        selected=max(attempts,key=lambda a:a['value'])
        # Query bank matches V90 exactly; the controller does not see query labels.
        bank=np.flatnonzero(outer!=fold)
        qb=exp.teacher(fit,queries)
        qa,qfeatures=options(exp,qb,queries,bank)
        current=[a for a,k in zip(baseline,mask) if k]
        error=max(float(np.max(abs(a-b))) if a.shape==b.shape else float('inf') for a,b in zip(qa[1],current));assert error<1e-7,error
        query_x=np.c_[qfeatures,context_features(exp,fit,queries,representation)]
        if selected['value']>0:
            pred=selected['model'].predict(scale.transform(query_x));choice=pred.argmax(1)
            choice=np.where(pred[np.arange(len(choice)),choice]>selected['threshold'],choice,1)
        else:choice=np.ones(len(queries),dtype=int)
        for i,k,qpos in zip(np.flatnonzero(mask),choice,range(len(queries))):final[i]=qa[int(k)][qpos]
        saved.append(dict(selection=selected,scale=scale,representation=representation))
        print('Adaptive posterior fold',fold,'calibration gain',selected['value'],'choice',selected['name'],selected['threshold'],'seconds',round(time.monotonic()-start),flush=True)
    settings=[0.,.5,1.];policies_final=[baseline]
    for w in settings[1:]:
        policies_final.append([a if (a.shape==b.shape and np.allclose(a,b,rtol=0,atol=1e-10)) else blend(a,c.resampled(b,33),len(b),w) for a,b in zip(baseline,final)])
    tuning=[];ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w,actions in zip(settings,policies_final):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8)))))
        selected=int(np.argmax(tuning));actions=policies_final[selected]
        old=np.array(list(pool.map(official,[(baseline[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        new=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=new-old;ci=interval(delta,dev['groups'][dev['audit']])
    report=dict(baseline_v90=float(old.mean()),candidate=float(new.mean()),gain=float(delta.mean()),ci95=ci,
                weight=settings[selected],tuning=tuning,accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0),
                folds=[{k:v for k,v in d['selection'].items() if k!='model'} for d in saved],seconds=round(time.monotonic()-start),
                target_two_overall_points_established=False,
                scope='Nested learned correction trust. Outer query labels excluded from every training teacher, neighbor bank and counterfactual target. '
                      'Training-held images select the controller/threshold; public tuning selects global application weight. Exact official reused public audit vs V90; hidden gain unknown.')
    (ROOT/'reports/v94_adaptive_posterior.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v94_adaptive_posterior.pkl').open('wb') as f:pickle.dump(dict(report=report,models=saved,public_actions=actions),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
