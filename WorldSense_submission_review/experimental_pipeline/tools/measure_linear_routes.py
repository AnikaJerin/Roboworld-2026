"""Measure lightweight supervised text route regressors on cached public data."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('text_routes',ROOT/'tools/measure_text_routes.py')
retrieval=importlib.util.module_from_spec(spec);spec.loader.exec_module(retrieval)
audit=retrieval.audit
KNOTS=9


def encode(actions,kind):
    p=audit.integrate(actions)
    p=np.stack([np.interp(np.linspace(0,1,KNOTS),np.linspace(0,1,len(p)),p[:,i]) for i in range(3)],axis=-1)
    span=max(.05,float(np.linalg.norm(p[:,:2],axis=-1).max()))
    if kind=='shape':xy=p[:,:2]/span
    else:xy=np.arcsinh(p[:,:2])
    return np.r_[xy.ravel(),np.sin(p[:,2]),np.cos(p[:,2]),np.log(span),np.log(len(actions))].astype(np.float32)


def decode(value,kind):
    xy=value[:KNOTS*2].reshape(KNOTS,2).copy();xy-=xy[:1]
    span=float(np.exp(np.clip(value[-2],-4,5)))
    if kind=='shape':xy=xy/max(.05,float(np.linalg.norm(xy,axis=-1).max()))*span
    else:xy=np.sinh(np.clip(xy,-6,6))
    yaw=np.unwrap(np.arctan2(value[KNOTS*2:KNOTS*3],value[KNOTS*3:KNOTS*4]))
    yaw-=yaw[0]
    p=np.c_[xy,yaw]
    p=np.stack([np.interp(np.linspace(0,1,33),np.linspace(0,1,KNOTS),p[:,i]) for i in range(3)],axis=-1).astype(np.float32)
    n=int(np.clip(np.rint(np.exp(np.clip(value[-1],0,np.log(64)))),1,64))
    return p,n


def evaluate(task):
    row,variants=task
    return {name:audit.episode_metrics(p,n,row) for name,(p,n) in variants.items()}


def main():
    started=time.monotonic();train=retrieval.read_compact('train');seen=retrieval.read_compact('val_seen')
    seen_images={r['image_hash'] for r in seen};original=len(train)
    train=[r for r in train if r['image_hash'] not in seen_images]
    groups=sorted({r['image_hash'] for r in seen},key=lambda h:hashlib.sha256(('v14-cpu-probe:'+h).encode()).hexdigest())[:256]
    selected=set(groups);probe=[r for r in seen if r['image_hash'] in selected]
    print('Training',len(train),'excluded shared images',original-len(train),'probe',len(probe),flush=True)
    vectorizer=TfidfVectorizer(analyzer=retrieval.terms,min_df=2,max_features=60000,sublinear_tf=True,dtype=np.float32)
    x=vectorizer.fit_transform(r['instruction'] for r in train);v=vectorizer.transform(r['instruction'] for r in probe)
    print('TFIDF',x.shape,'nonzero',x.nnz,'seconds',round(time.monotonic()-started,1),flush=True)
    predictions={}
    for kind in ['shape','asinh']:
        y=np.stack([encode(r['actions'],kind) for r in train])
        for alpha in [1.,10.,100.]:
            model=Ridge(alpha=alpha,solver='lsqr',tol=.005,max_iter=40)
            model.fit(x,y);p=model.predict(v)
            predictions[kind+'_'+str(alpha)]=[decode(row,kind) for row in p]
            print('Fitted',kind,alpha,'seconds',round(time.monotonic()-started,1),flush=True)
    tasks=[(r,{name:p[i] for name,p in predictions.items()}) for i,r in enumerate(probe)]
    with ProcessPoolExecutor(max_workers=4) as pool:scores=list(pool.map(evaluate,tasks,chunksize=8))
    tune=set(groups[:128]);results={}
    for fold in ['tuning','confirmation']:
        use=[i for i,(r,_) in enumerate(tasks) if (r['image_hash'] in tune)==(fold=='tuning')]
        results[fold]={name:float(np.mean([scores[i][name][0] for i in use])) for name in scores[0]}
    chosen=max(results['tuning'],key=results['tuning'].get)
    report=dict(algorithm='Supervised TFIDF ridge route prediction',training_rows=len(train),excluded_shared_train_rows=original-len(train),probe_episodes=len(probe),image_groups=len(groups),chosen_on_tuning=chosen,seconds=time.monotonic()-started,scores=results,limitations='Seen-only pilot; no v9 matched validation predictions; no hidden-test or 60-point claim. No GPU/backbone training.')
    (ROOT/'reports/cpu_linear_route_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
