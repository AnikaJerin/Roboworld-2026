"""Fine-tune the reproducible V15 vehicle branch for route fidelity, preserving walking."""
import json,pickle,copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression,Ridge
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics

ROOT=Path(__file__).resolve().parents[1]
TAG='domain-probe-20261125-v1'
for source in ['measured_domain','calibration_v2']:
    exec((ROOT/f'spatialforge_v14/{source}.py').read_text(),c.__dict__)

def encode(row):
    p=c.resampled(row['actions'],9);extent=max(.1,np.linalg.norm(p[:,:2],axis=1).max());p[:,:2]/=extent
    return np.r_[p.ravel(),len(row['actions']),np.log(extent)]

def points(value):
    p=value[:27].reshape(9,3).copy();p[:,:2]*=np.exp(np.clip(value[-1],-2,4))/max(.1,np.linalg.norm(p[:,:2],axis=1).max())
    return p,float(value[-2])

def route(base,value,w=.75):
    p,n=points(value);return c.decode((1-w)*c.resampled(base,9)+w*p,int(np.clip(round((1-w)*len(base)+w*n),1,64)))

def decoded(value):
    p=value[:,:27].reshape(-1,9,3);xy=p[:,:,:2]-p[:,:1,:2]
    xy=xy*value[:,-1].clamp(-2,4).exp()[:,None,None]/xy.norm(dim=-1).amax(1).clamp_min(.1)[:,None,None]
    return torch.cat([xy,p[:,:,2:]-p[:,:1,2:]],-1)

def frechet(a,b,temp=.03):
    d=torch.cdist(a,b);table={}
    for i in range(9):
        for j in range(9):
            if i==j==0:table[i,j]=d[:,i,j];continue
            previous=[table[k] for k in [(i-1,j),(i,j-1),(i-1,j-1)] if k in table]
            low=-temp*torch.logsumexp(-torch.stack(previous,-1)/temp,-1)
            table[i,j]=temp*torch.logsumexp(torch.stack([low,d[:,i,j]],-1)/temp,-1)
    return table[8,8]

def objective(p,target,kind):
    extent=target[:,:,:2].norm(dim=-1).amax(1).clamp_min(.5)
    f=frechet(p[:,:,:2]/extent[:,None,None],target[:,:,:2]/extent[:,None,None])
    heading=(1-torch.cos(p[:,:,2]-target[:,:,2])).mean(1)
    endpoint=(p[:,-1,:2]-target[:,-1,:2]).norm(dim=-1)/extent
    plen=torch.diff(p[:,:,:2],dim=1).norm(dim=-1).sum(1)
    rlen=torch.diff(target[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(.1)
    excess=torch.relu(plen/rlen-1)
    if kind=='alignment':return (f+.25*endpoint+.15*heading+.15*excess).mean()
    proxy=torch.exp(-f)*(1-.25*heading.clamp(0,2))*(rlen/plen.clamp_min(.1)).clamp(max=1)
    return (1-proxy+.05*endpoint).mean()

def evaluate(task):
    row,base,values,active=task
    return [c.score(route(base,v,w) if active else base,row['actions'],metrics) for v in values for w in [.5,.75,1.]]

def make_bundle(seen,unseen):
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    train=[];labels=[]
    for label,rows in enumerate([seen,unseen]):
        groups=sorted({r['group'] for r in rows},key=lambda g:c.digest((TAG+g).encode()))[:128]
        selected=[r for r in rows if r['group'] in set(groups)];train.extend(selected);labels.extend([label]*len(selected))
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=10000,sublinear_tf=True)
    gate=LogisticRegression(C=3,max_iter=200).fit(vec.fit_transform(r['instruction'] for r in train),labels)
    return dict(vectorizer=pre['vectorizer'],model=pre['base'],gate_vectorizer=vec,gate=gate)

def main():
    torch.set_num_threads(2);torch.manual_seed(827)
    unseen=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    seen=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen')
    bundle=make_bundle(seen,unseen)
    cfg=json.loads((ROOT/'reports/calibration_v2_measurement.json').read_text())['configs']
    groups=sorted({r['group'] for r in unseen},key=lambda g:c.digest((TAG+g).encode()))
    fit_groups=set(groups[:128]+groups[256:1000]);tune_groups=set(groups[128:256])
    fit=[r for r in unseen if r['group'] in fit_groups];held=[r for r in unseen if r['group'] not in fit_groups]
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2)
    x=vec.fit_transform(r['instruction'] for r in fit);q=vec.transform(r['instruction'] for r in held)
    y=np.stack([encode(r) for r in fit]);ridge=Ridge(alpha=3).fit(x,y)
    base,prob=c.predict_calibration_v2(bundle,held,cfg);fit_base,_=c.predict_calibration_v2(bundle,fit,cfg)
    baseline_values=ridge.predict(q)
    tune=np.array([r['group'] in tune_groups for r in held]);audit=~tune
    baseline=np.array([c.score(route(b,v) if a>=.5 else b,r['actions'],metrics) for r,b,v,a in zip(held,base,baseline_values,prob)])
    print('Reproduced vehicle audit',baseline[audit].mean(),flush=True)
    assert abs(baseline[audit].mean()-61.75025169083734)<1e-5,'Exact vehicle baseline not reproduced; do not export.'
    x=torch.tensor(x.toarray(),dtype=torch.float32);q=torch.tensor(q.toarray(),dtype=torch.float32)
    target=torch.tensor(np.stack([c.resampled(r['actions'],9) for r in fit]),dtype=torch.float32)
    anchored=torch.tensor(np.stack([c.resampled(a,9) for a in fit_base]),dtype=torch.float32)
    snapshots=[];names=[];states=[]
    for kind in ['alignment','fidelity']:
        torch.manual_seed(827);model=nn.Linear(x.shape[1],29)
        model.weight.data.copy_(torch.tensor(ridge.coef_,dtype=torch.float32));model.bias.data.copy_(torch.tensor(ridge.intercept_,dtype=torch.float32))
        prior_w=model.weight.detach().clone();prior_b=model.bias.detach().clone()
        opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=0)
        for epoch in range(12):
            losses=[]
            for ix in torch.randperm(len(x)).split(128):
                pred=.25*anchored[ix]+.75*decoded(model(x[ix]))
                loss=objective(pred,target[ix],kind)+.1*(model.weight-prior_w).square().sum()/29+.01*(model.bias-prior_b).square().mean()
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
            if epoch+1 in [2,6,12]:
                with torch.inference_mode():snapshots.append(model(q).numpy())
                names.append((kind,epoch+1));states.append(copy.deepcopy(model.state_dict()))
                print(kind,epoch+1,'training loss',np.mean(losses),flush=True)
    values=np.stack(snapshots,1)
    tuning_indices=np.flatnonzero(tune)
    with ProcessPoolExecutor(max_workers=4) as pool:
        score_tune=np.array(list(pool.map(evaluate,[(held[i],base[i],values[i],prob[i]>=.5) for i in tuning_indices],chunksize=8)))
    candidates=np.r_[baseline[tune].mean(),score_tune.mean(0)];chosen=int(candidates.argmax())
    if chosen==0:selected=baseline.copy();setting='baseline'
    else:
        j=(chosen-1)//3;w=[.5,.75,1.][(chosen-1)%3];setting=(*names[j],w)
        selected=np.array([c.score(route(b,v,w) if active>=.5 else b,r['actions'],metrics) for r,b,v,active in zip(held,base,values[:,j],prob)])
    difference=selected[audit]-baseline[audit];g=np.array([r['group'] for r in held])[audit]
    blocks=[difference[g==name] for name in np.unique(g)];ix=np.random.default_rng(827).integers(len(blocks),size=(3000,len(blocks)))
    boot=np.array([a.sum() for a in blocks])[ix].sum(1)/np.array([len(a) for a in blocks])[ix].sum(1)
    report=dict(baseline_live=49.881207,vehicle_baseline=float(baseline[audit].mean()),vehicle_candidate=float(selected[audit].mean()),vehicle_gain=float(difference.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),choice=setting,tuning=candidates.tolist(),scope='V15 vehicle branch reproduced exactly; walking preserved. Fixed public vehicle fit/tune/audit groups reused. No hidden-score prediction.')
    c.atomic_json(ROOT/'reports/v15_vehicle_fidelity.json',report)
    with open(ROOT/'.cache/v15_vehicle_fidelity.pkl','wb') as f:pickle.dump(dict(bundle=bundle,configs=cfg,vectorizer=vec,ridge=ridge,states=states,names=names,choice=chosen,report=report),f)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
