"""Classify complete world-unit routes, retaining their coupled shape and stopping distance."""
import copy,json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import MiniBatchKMeans
from tools.probe_stopping_distribution import ROOT,c,metrics,prepare,DistanceDistribution
from tools.probe_v15_vehicle_expected_utility import utility

def select(task):
    actions,probability,paths,counts=task
    order=probability.argsort()[-32:][::-1];weight=probability[order];weight/=weight.sum()
    base=c.resampled(actions,9);candidates=np.concatenate([base[None],paths[order]],axis=0)
    value=utility(candidates,paths[order])@weight
    best=int(value.argmax())
    return paths[order[0]],int(counts[order[0]]),candidates[best],len(actions) if best==0 else int(counts[order[best-1]])

def score(task):
    row,actions,mode,mn,chosen,cn=task
    base=c.resampled(actions,9);values=[c.score(actions,row['actions'],metrics)]
    for p,n in [(mode,mn),(chosen,cn)]:
        for w in [.25,.5,1.]:
            new=c.decode((1-w)*base+w*p,int(np.clip(round((1-w)*len(actions)+w*n),1,64)))
            values.append(c.score(new,row['actions'],metrics))
    return values

def main():
    torch.set_num_threads(3);data=prepare();x=torch.tensor(data['x']);q=torch.tensor(data['q'])
    train=c.records_from_metadata(ROOT/'.cache/metadata/training.pt','training')
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as d:hashes=dict(zip(d['groups'].tolist(),d['hashes'].tolist()))
    train=[r for r in train if hashes[r['group']] not in pre['excluded_hashes']];assert len(train)==len(x)
    paths=np.stack([c.resampled(r['actions'],9) for r in train]);counts=np.array([len(r['actions']) for r in train])
    encoded=np.c_[np.arcsinh(paths[:,:,:2]/3).reshape(len(paths),-1),.3*np.sin(paths[:,:,2]),.3*np.cos(paths[:,:,2]),.2*np.log(counts)]
    fit=np.flatnonzero(~data['held']);held=np.flatnonzero(data['held'])
    km=MiniBatchKMeans(n_clusters=512,batch_size=4096,n_init=3,max_iter=100,random_state=774).fit(encoded[fit])
    raw_labels=km.predict(encoded);labels=torch.tensor(raw_labels,dtype=torch.long);prototypes=[];prototype_counts=[]
    for i in range(512):
        ids=fit[raw_labels[fit]==i]
        assert len(ids)>0
        best=ids[np.square(encoded[ids]-km.cluster_centers_[i]).sum(1).argmin()]
        prototypes.append(paths[best]);prototype_counts.append(counts[best])
    prototypes=np.array(prototypes);prototype_counts=np.array(prototype_counts)
    models=[];states=[];histories=[]
    for seed in [774,992]:
        torch.manual_seed(seed);net=DistanceDistribution(x.shape[1]);net.net[-1]=nn.Linear(96,512)
        opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.02);best=np.inf;state=None;stale=0;history=[]
        for epoch in range(14):
            net.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                loss=F.cross_entropy(net(x[ix]),labels[ix],label_smoothing=.02)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.inference_mode():pred=torch.cat([net(x[ix]) for ix in torch.tensor(held).split(1024)]);val=float(F.cross_entropy(pred,labels[held]))
            history.append(dict(epoch=epoch+1,train=float(np.mean(losses)),holdout=val));print(seed,history[-1],flush=True)
            if val<best-.001:best=val;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
            if stale>=3:break
        net.load_state_dict(state);net.eval()
        with torch.inference_mode():models.append(net(q).softmax(-1).numpy())
        states.append(state);histories.append(history)
    probability=np.mean(models,axis=0)
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows']
    with ProcessPoolExecutor(max_workers=4) as pool:
        prediction=list(pool.map(select,[(a,p,prototypes,prototype_counts) for a,p in zip(public['actions'],probability)],chunksize=8))
        scores=np.array(list(pool.map(score,[(r,a,*p) for r,a,p in zip(rows,public['actions'],prediction)],chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    group=np.array([r['group'] for r in rows])[audit];blocks=[gain[group==g] for g in np.unique(group)];ix=np.random.default_rng(774).integers(len(blocks),size=(3000,len(blocks)))
    boot=np.array([b.sum() for b in blocks])[ix].sum(1)/np.array([len(b) for b in blocks])[ix].sum(1)
    report=dict(walking_baseline=float(scores[audit,0].mean()),walking_candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),choice=choice,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,scope='Complete route dictionaries learned only from training data; shape and stopping extent stay coupled. Public baseline is the 49.728183 proxy; audit reused. No confirmed V15 improvement or hidden score claim.')
    c.atomic_json(ROOT/'reports/complete_route_dictionary.json',report);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)
    torch.save(dict(states=states,prototypes=torch.tensor(prototypes),counts=torch.tensor(prototype_counts),dimensions=x.shape[1],choice=choice),ROOT/'.cache/complete_route_dictionary.pt')

if __name__=='__main__':main()
