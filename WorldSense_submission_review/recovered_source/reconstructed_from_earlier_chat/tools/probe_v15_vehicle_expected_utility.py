"""Choose coherent routes by conditional expected trajectory utility over training neighbors."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_v15_vehicle_fidelity import ROOT,c,metrics,TAG,encode,points,route,make_bundle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

def utility(candidates,references):
    # Ordered discrete Frechet is only the input-only decoding proxy.
    # Held-out evaluation below uses the complete official implementation.
    a=candidates[:,None,:,:2];b=references[None,:,:,:2]
    d=np.linalg.norm(a[:,:,:,None,:]-b[:,:,None,:,:],axis=-1)
    table=np.zeros_like(d)
    for i in range(9):
        for j in range(9):
            if i==j==0:table[:,:,i,j]=d[:,:,i,j]
            else:
                previous=[table[:,:,u,v] for u,v in [(i-1,j),(i,j-1),(i-1,j-1)] if u>=0 and v>=0]
                table[:,:,i,j]=np.maximum(d[:,:,i,j],np.minimum.reduce(previous))
    radius=np.linalg.norm(references[:,:,:2],axis=-1).max(1).clip(.5)
    alen=np.linalg.norm(np.diff(candidates[:,:,:2],axis=1),axis=-1).sum(1).clip(.1)
    blen=np.linalg.norm(np.diff(references[:,:,:2],axis=1),axis=-1).sum(1).clip(.1)
    heading=((1+np.cos(candidates[:,None,:,2]-references[None,:,:,2]))/2).mean(-1)
    return np.exp(-table[:,:,-1,-1]/radius[None,:])*np.minimum(1,blen[None,:]/alen[:,None])*(1+heading)/2

def predict(task):
    base,similarity,train_paths,train_groups,k,temperature=task
    order=np.argsort(-similarity);chosen=[];seen=set()
    for i in order:
        if train_groups[i] in seen:continue
        chosen.append(i);seen.add(train_groups[i])
        if len(chosen)==k:break
    ref=train_paths[chosen];confidence=np.exp(temperature*(similarity[chosen]-similarity[chosen].max()));confidence/=confidence.sum()
    anchor=c.resampled(base,9)
    # Include a coherent training-route prototype, the original route, and a conditional mean.
    prototypes=np.concatenate([ref[:16],(ref*confidence[:,None,None]).sum(0)[None]],axis=0)
    candidate=np.concatenate([anchor[None],.5*anchor[None]+.5*prototypes],axis=0)
    expected=utility(candidate,ref)@confidence
    best=int(expected.argmax());return candidate[best],float(expected[best]-expected[0])

def measure(task):
    r,old,p,gain=task
    output=[c.score(old,r['actions'],metrics)]
    for threshold in [0,.02,.05,.1]:
        output.append(c.score(c.decode(p,len(old)) if gain>threshold else old,r['actions'],metrics))
    return output

def main():
    unseen=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    seen=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen')
    bundle=make_bundle(seen,unseen);cfg=json.loads((ROOT/'reports/calibration_v2_measurement.json').read_text())['configs']
    groups=sorted({r['group'] for r in unseen},key=lambda g:c.digest((TAG+g).encode()))
    fitting=set(groups[:128]+groups[256:1000]);tuning=set(groups[128:256])
    train=[r for r in unseen if r['group'] in fitting];held=[r for r in unseen if r['group'] not in fitting]
    tune=np.array([r['group'] in tuning for r in held]);audit=~tune
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2)
    x=vectorizer.fit_transform(r['instruction'] for r in train);q=vectorizer.transform(r['instruction'] for r in held)
    model=Ridge(alpha=3).fit(x,np.stack([encode(r) for r in train]))
    initial,probability=c.predict_calibration_v2(bundle,held,cfg)
    baseline=[route(b,v) if p>=.5 else b for b,v,p in zip(initial,model.predict(q),probability)]
    paths=np.stack([c.resampled(r['actions'],9) for r in train]);names=np.array([r['group'] for r in train]);similarity=(q@x.T).toarray()
    variants=[];settings=[];tune_values=[]
    for k in [16,64]:
        for temp in [4,16]:
            ix=np.flatnonzero(tune)
            with ProcessPoolExecutor(max_workers=4) as pool:
                prediction=list(pool.map(predict,[(baseline[i],similarity[i],paths,names,k,temp) for i in ix],chunksize=8))
                scores=np.array(list(pool.map(measure,[(held[i],baseline[i],p,g if probability[i]>=.5 else 0) for i,(p,g) in zip(ix,prediction)],chunksize=8)))
            variants.append(prediction);settings.append((k,temp));tune_values.append(scores.mean(0));print('Tuning',k,temp,scores.mean(0).tolist(),flush=True)
    values=np.array(tune_values);where=np.unravel_index(values.argmax(),values.shape);j,option=map(int,where)
    k,temp=settings[j];indices=np.flatnonzero(audit)
    with ProcessPoolExecutor(max_workers=4) as pool:
        prediction=list(pool.map(predict,[(baseline[i],similarity[i],paths,names,k,temp) for i in indices],chunksize=8)) if option else [(c.resampled(baseline[i],9),0) for i in indices]
        scores=np.array(list(pool.map(measure,[(held[i],baseline[i],p,g if probability[i]>=.5 else 0) for i,(p,g) in zip(indices,prediction)],chunksize=8)))
    gain=scores[:,option]-scores[:,0];group=np.array([held[i]['group'] for i in indices]);blocks=[gain[group==g] for g in np.unique(group)]
    ix=np.random.default_rng(939).integers(len(blocks),size=(3000,len(blocks)))
    boot=np.array([b.sum() for b in blocks])[ix].sum(1)/np.array([len(b) for b in blocks])[ix].sum(1)
    report=dict(vehicle_baseline=float(scores[:,0].mean()),vehicle_candidate=float(scores[:,option].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),choice=(k,temp,option),tuning=values.tolist(),scope='Training-neighbor conditional route utility. Official held-out evaluation; public audit reused. V15 walking predictions preserved. Hidden score unknown.')
    assert abs(report['vehicle_baseline']-61.75025169083734)<1e-5
    c.atomic_json(ROOT/'reports/v15_vehicle_expected_utility.json',report);print(report,flush=True)
    with open(ROOT/'.cache/v15_vehicle_expected_utility.pkl','wb') as f:pickle.dump(dict(bundle=bundle,config=cfg,vectorizer=vectorizer,model=model,paths=paths,groups=names,x=x,choice=(k,temp,option),report=report),f)

if __name__=='__main__':main()
