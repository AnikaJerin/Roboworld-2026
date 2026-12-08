"""Learn a conditional stopping-distance distribution and decode for expected route utility."""
import copy,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.probe_v15_vehicle_fidelity import ROOT,c,metrics,make_bundle

LOG_BINS=np.linspace(np.log(.1),np.log(40),32).astype('f4')

class DistanceDistribution(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(dimensions),nn.Linear(dimensions,192),nn.GELU(),nn.Dropout(.15),nn.Linear(192,96),nn.GELU(),nn.Linear(96,32))
    def forward(self,x):return self.net(x)

def choose_radius(actions,probability,mode):
    current=max(.1,float(np.linalg.norm(c.integrate(actions)[-1,:2])))
    bins=np.exp(LOG_BINS)
    if mode=='geometric':return float(np.exp(probability@LOG_BINS))
    if mode=='mode':return float(bins[probability.argmax()])
    # Approximate fidelity when the original curve has the right topology but wrong scale.
    radius=np.unique(np.r_[current,np.clip(bins,.5*current,2*current)])
    utility=np.exp(-abs(radius[:,None]-bins[None])/bins[None])*np.minimum(1,bins[None]/radius[:,None])
    return float(radius[(utility@probability).argmax()])

OPTIONS=[('base',0)]+[(mode,w) for mode in ['geometric','mode','bayes'] for w in [.25,.5,1.]]

def evaluate(task):
    row,actions,probability=task
    p=c.integrate(actions);current=max(.1,float(np.linalg.norm(p[-1,:2])));scores=[]
    for mode,w in OPTIONS:
        if mode=='base':new=actions
        else:
            target=choose_radius(actions,probability,mode);ratio=float(np.clip(target/current,.5,2.))
            q=p.copy();q[:,:2]*=1+w*(ratio-1);new=c.decode(q,len(actions))
        scores.append(c.score(new,row['actions'],metrics))
    return scores

def prepare():
    path=ROOT/'.cache/stopping_distribution_inputs.npz'
    if path.exists():return dict(np.load(path,allow_pickle=False))
    train=c.records_from_metadata(ROOT/'.cache/metadata/training.pt','training')
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as d:
        pictures=d['vectors'].mean(1).astype('f4');pictures/=np.maximum(1e-8,np.linalg.norm(pictures,axis=1,keepdims=True))
        lookup=dict(zip(d['groups'].tolist(),zip(range(len(pictures)),d['hashes'].tolist())))
    train=[r for r in train if lookup[r['group']][1] not in pre['excluded_hashes']]
    def text(rows):
        v=pre['vectorizer'].transform(r['instruction'] for r in rows)
        return np.c_[pre['svd'].transform(v)/pre['scale'],pre['base'].predict(v)].astype('f4')
    tx=text(train);visual=np.stack([pictures[lookup[r['group']][0]] for r in train])
    # Fixed public order is checked using the independently cached contextual text descriptors.
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with np.load(ROOT/'reports/grounded_fidelity_expanded_scored_candidates.npz') as d:wanted=set(d['groups'].tolist())
    seen=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen')
    unseen=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    bundle=make_bundle(seen,unseen)
    ordered=[r for r in seen if r['group'] in wanted]
    probabilities=bundle['gate'].predict_proba(bundle['gate_vectorizer'].transform(r['instruction'] for r in ordered))[:,1]
    ordered=[r for r,p in zip(ordered,probabilities) if p<.5]
    positions={r['id']:i for i,r in enumerate(ordered)}
    ix=[positions[r['id']] for r in public['rows']]
    with np.load(ROOT/'reports/expanded_motion_semantics.npz') as d:
        assert len(ordered)==len(d['visual'])
        pv=d['visual'][ix];pw=d['words'][ix]
    with np.load(ROOT/'reports/latest_calibration_semantics.npz') as d:assert np.allclose(pw,d['words'],atol=1e-6),'Public feature order mismatch'
    pv=pv.reshape(len(pv),4,384).mean(1);pv/=np.maximum(1e-8,np.linalg.norm(pv,axis=1,keepdims=True))
    vx=text(public['rows'])
    raw=np.c_[tx,visual*4];public_x=np.c_[vx,pv*4]
    held=np.array([int(lookup[r['group']][1][:8],16)%20==0 for r in train])
    mean=raw[~held].mean(0);std=raw[~held].std(0).clip(.05)
    x=(raw-mean)/std;q=(public_x-mean)/std
    target=np.log(np.array([max(.1,np.linalg.norm(c.integrate(r['actions'])[-1,:2])) for r in train],dtype='f4'))
    soft=np.exp(-.5*((target[:,None]-LOG_BINS[None])/.14)**2);soft/=soft.sum(1,keepdims=True).clip(1e-8)
    result=dict(x=x.astype('f4'),q=q.astype('f4'),soft=soft.astype('f4'),target=target,held=held,mean=mean,std=std)
    np.savez_compressed(path,**result);return result

def main():
    torch.set_num_threads(3)
    data=prepare();x=torch.tensor(data['x']);q=torch.tensor(data['q']);labels=torch.tensor(data['soft'])
    fit=torch.tensor(np.flatnonzero(~data['held']));held=torch.tensor(np.flatnonzero(data['held']))
    ensemble=[];states=[];histories=[]
    for seed in [291,613]:
        torch.manual_seed(seed);net=DistanceDistribution(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.02)
        best=np.inf;best_state=None;history=[];stale=0
        for epoch in range(12):
            net.train();losses=[]
            for ix in fit[torch.randperm(len(fit))].split(512):
                logits=net(x[ix]);loss=-(labels[ix]*logits.log_softmax(-1)).sum(-1).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.inference_mode():
                logits=torch.cat([net(x[ix]) for ix in held.split(1024)])
                val=float(-(labels[held]*logits.log_softmax(-1)).sum(-1).mean())
            history.append(dict(epoch=epoch+1,train=float(np.mean(losses)),holdout_cross_entropy=val))
            print(seed,history[-1],flush=True)
            if val<best-.001:best=val;best_state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
            if stale>=3:break
        net.load_state_dict(best_state);net.eval()
        with torch.inference_mode():ensemble.append(net(q).softmax(-1).numpy())
        states.append(best_state);histories.append(history)
    probability=np.mean(ensemble,axis=0)
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows']
    with ProcessPoolExecutor(max_workers=4) as pool:scores=np.array(list(pool.map(evaluate,zip(rows,public['actions'],probability),chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);choice=int(scores[tune].mean(0).argmax())
    delta=scores[audit,choice]-scores[audit,0];groups=np.array([r['group'] for r in rows])[audit]
    parts=[delta[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(921).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([v.sum() for v in parts])[ix].sum(1)/np.array([len(v) for v in parts])[ix].sum(1)
    report=dict(proxy_baseline=49.728183,current_best_live=49.881207,walking_baseline=float(scores[audit,0].mean()),walking_candidate=float(scores[audit,choice].mean()),walking_gain=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),choice=OPTIONS[choice],tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),history=histories,fit_instructions=len(fit),internal_holdout_instructions=len(held),scope='Conditional stopping distribution on training-only endpoint targets. Exact public JPEGs excluded. Public scoring is paired with the 49.728183 proxy because trained V15 validation predictions were not retained. Audit reused. No verified gain over V15 or hidden score claim.')
    c.atomic_json(ROOT/'reports/stopping_distribution.json',report)
    torch.save(dict(states=states,mean=torch.tensor(data['mean']),std=torch.tensor(data['std']),choice=choice,dimensions=x.shape[1]),ROOT/'.cache/stopping_distribution.pt')
    np.savez_compressed(ROOT/'.cache/stopping_distribution_public.npz',probabilities=probability,scores=scores)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
