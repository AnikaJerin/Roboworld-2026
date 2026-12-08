"""Predict coherent route-shape modes and select using conditional expected fidelity."""
import copy,json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import MiniBatchKMeans
from tools.probe_stopping_distribution import ROOT,c,metrics,prepare,LOG_BINS
from tools.probe_v15_vehicle_expected_utility import utility

def prototypes_from(values):
    xy=values[:,:18].reshape(-1,9,2)
    yaw=np.unwrap(np.arctan2(values[:,18:27],values[:,27:36]),axis=1)
    yaw-=yaw[:,:1]
    return np.concatenate([xy,yaw[:,:,None]],axis=-1)

def choose(task):
    actions,shape_probability,distance_probability,prototypes=task
    current=c.resampled(actions,9);radius=max(.1,float(np.linalg.norm(current[-1,:2])))
    # Separate coherent shapes remain distinct. No averaging opposite turn hypotheses.
    si=shape_probability.argsort()[-8:][::-1];ri=distance_probability.argsort()[-8:][::-1]
    bins=np.exp(LOG_BINS);refs=[];weights=[]
    for s in si:
        for r in ri:
            p=prototypes[s].copy();norm=max(.15,float(np.linalg.norm(p[-1,:2])))
            p[:,:2]*=bins[r]/norm;refs.append(p);weights.append(shape_probability[s]*distance_probability[r])
    weights=np.array(weights);weights/=weights.sum()
    mean_radius=float(np.exp(distance_probability@LOG_BINS));mode_radius=float(bins[distance_probability.argmax()])
    candidates=[current]
    for s in si[:4]:
        for target in [radius,mean_radius,mode_radius]:
            p=prototypes[s].copy();norm=max(.15,float(np.linalg.norm(p[-1,:2])))
            target=np.clip(target,.5*radius,2*radius)
            p[:,:2]*=target/norm;candidates.append(p)
    candidates=np.array(candidates);expected=utility(candidates,np.array(refs))@weights
    best=int(expected.argmax())
    return candidates[3],candidates[best] # most probable shape + modal distance; utility-selected complete shape

def score(task):
    row,actions,mode,selected=task
    base=c.resampled(actions,9);out=[c.score(actions,row['actions'],metrics)]
    for new in [mode,selected]:
        for w in [.25,.5,1.]:out.append(c.score(c.decode((1-w)*base+w*new,len(actions)),row['actions'],metrics))
    return out

def main():
    torch.set_num_threads(3);data=prepare();x=torch.tensor(data['x']);q=torch.tensor(data['q'])
    train=c.records_from_metadata(ROOT/'.cache/metadata/training.pt','training')
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as d:hashes=dict(zip(d['groups'].tolist(),d['hashes'].tolist()))
    train=[r for r in train if hashes[r['group']] not in pre['excluded_hashes']]
    assert len(train)==len(x)
    paths=np.stack([c.resampled(r['actions'],9) for r in train]);extent=np.linalg.norm(paths[:,:,:2],axis=-1).max(1).clip(.1)
    shape=np.c_[(paths[:,:,:2]/extent[:,None,None]).reshape(len(paths),-1),.25*np.sin(paths[:,:,2]),.25*np.cos(paths[:,:,2])]
    fit=np.flatnonzero(~data['held']);held=np.flatnonzero(data['held'])
    km=MiniBatchKMeans(n_clusters=128,batch_size=4096,n_init=3,max_iter=100,random_state=428).fit(shape[fit])
    prototypes=prototypes_from(km.cluster_centers_*np.r_[np.ones(18),np.full(18,4)])
    labels=torch.tensor(km.predict(shape),dtype=torch.long);ensemble=[];states=[];histories=[]
    from tools.probe_stopping_distribution import DistanceDistribution
    for seed in [428,738]:
        torch.manual_seed(seed);net=DistanceDistribution(x.shape[1]);net.net[-1]=nn.Linear(96,128)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.02);best=np.inf;state=None;stale=0;history=[]
        for epoch in range(12):
            net.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                loss=F.cross_entropy(net(x[ix]),labels[ix],label_smoothing=.05)
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);optimizer.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.inference_mode():
                pred=torch.cat([net(x[ix]) for ix in torch.tensor(held).split(1024)]);val=float(F.cross_entropy(pred,labels[held]))
            history.append(dict(epoch=epoch+1,training=float(np.mean(losses)),holdout=val));print(seed,history[-1],flush=True)
            if val<best-.001:best=val;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
            if stale>=3:break
        net.load_state_dict(state);net.eval()
        with torch.inference_mode():ensemble.append(net(q).softmax(-1).numpy())
        states.append(state);histories.append(history)
    sp=np.mean(ensemble,axis=0)
    with np.load(ROOT/'.cache/stopping_distribution_public.npz') as d:dp=d['probabilities']
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows']
    with ProcessPoolExecutor(max_workers=4) as pool:
        choices=list(pool.map(choose,[(a,s,d,prototypes) for a,s,d in zip(public['actions'],sp,dp)],chunksize=8))
        scores=np.array(list(pool.map(score,[(r,a,*p) for r,a,p in zip(rows,public['actions'],choices)],chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);chosen=int(scores[tune].mean(0).argmax());delta=scores[audit,chosen]-scores[audit,0]
    groups=np.array([r['group'] for r in rows])[audit];parts=[delta[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(428).integers(len(parts),size=(3000,len(parts)))
    bootstrap=np.array([v.sum() for v in parts])[ix].sum(1)/np.array([len(v) for v in parts])[ix].sum(1)
    report=dict(walking_baseline=float(scores[audit,0].mean()),walking_candidate=float(scores[audit,chosen].mean()),gain=float(delta.mean()),ci95=np.quantile(bootstrap,[.025,.975]).tolist(),choice=chosen,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),history=histories,scope='Training-only coherent shape prototypes + conditional stopping distribution. Paired public baseline is 49.728183 proxy; no verified comparison with 49.881207 V15. Audit reused; hidden score unknown.')
    c.atomic_json(ROOT/'reports/shape_distribution.json',report);print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)
    torch.save(dict(states=states,prototypes=torch.tensor(prototypes),dimensions=x.shape[1],choice=chosen),ROOT/'.cache/shape_distribution.pt')

if __name__=='__main__':main()
