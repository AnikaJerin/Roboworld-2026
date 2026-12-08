"""Nested cross-fitted metric residual learning on the retained vehicle policy."""
import json,pickle,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_vehicle_visual_kernel import c,baseline_data,fit_kernel,predict_kernel,interval
from tools.probe_v15_vehicle_fidelity import encode,route
from tools.probe_v32_joint_vehicle_refit import corrected
from tools.probe_cumulative_selection import official
from tools.build_v86_full_spatial import anchor_arrays
from spatialforge_v86.model import encode_actions,physical_points,decode_with_anchor,objective
from spatialforge_v86.risk import Routes,pack,prediction_pack,utility


class Residual(nn.Module):
    def __init__(self,dimension):
        super().__init__();self.net=nn.Sequential(nn.Linear(dimension+98,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.25),nn.Linear(256,128),nn.GELU(),nn.Linear(128,98))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,a):return a+.6*self.net(torch.cat([x,a],1)).tanh()


class Experiment:
    def __init__(self):
        self.rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');self.data=baseline_data(self.rows)
        with (ROOT/'.cache/v54_highres_vehicle.pkl').open('rb') as f:source=pickle.load(f)
        with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:self.stage1=pickle.load(f)
        old=source['old'];assert old['fit_ids']==[r['id'] for r in self.rows]
        with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:self.hashes=np.array(z['row_hashes'].tolist())
        self.groups=np.array([r['group'] for r in self.rows]);self.text=self.data['x'];self.y=np.stack([encode(r) for r in self.rows]);self.truth=np.stack([c.resampled(r['actions'],9) for r in self.rows])
        self.kernel=(self.text@self.text.T).toarray()+16*(old['picture_reference']@old['picture_reference'].T).astype('f8')+4*(source['highres_reference']@source['highres_reference'].T).astype('f8')
        av=self.stage1['bundle']['model'].predict(self.stage1['bundle']['vectorizer'].transform(r['instruction'] for r in self.rows))
        self.anchor=[c.apply_calibration(v,self.stage1['configs']['unseen']) for v in av]
        with np.load(ROOT/'.cache/v39_public_routing.npz') as z:prob=dict(zip(z['ids'].tolist(),z['probability']))
        self.active=(self.data['probability']>=.5)|np.array([prob[r['id']]>=.99 for r in self.rows])
        self.inner=np.array([int(c.digest(('v32-inner:'+h).encode())[:8],16)%5 for h in self.hashes])
        self.params=json.loads((ROOT/'reports/v84_cumulative_vehicle_timing.json').read_text())['parameters']
        self.folder=CACHE/'v89_teachers';self.folder.mkdir(exist_ok=True)

    def teacher(self,fit,query):
        assert not set(self.hashes[fit])&set(self.hashes[query])
        assert not set(self.groups[fit])&set(self.groups[query])
        signature=hashlib.sha256(np.r_[fit,[-1],query].astype('i4').tobytes()).hexdigest()
        path=self.folder/f'{signature}.pkl'
        if path.exists():
            with path.open('rb') as f:return pickle.load(f)
        ridge=Ridge(alpha=3).fit(self.text[fit],self.y[fit]);values=ridge.predict(self.text[query])
        querybase=[route(self.anchor[i],v) if self.active[i] else self.data['base'][i] for i,v in zip(query,values)]
        oof=np.zeros((len(fit),29))
        for j in range(5):
            held=self.inner[fit]==j;f=fit[~held];q=fit[held]
            assert not set(self.hashes[f])&set(self.hashes[q])
            oof[held]=Ridge(alpha=3).fit(self.text[f],self.y[f]).predict(self.text[q])
        fitbase=[route(self.anchor[i],v) for i,v in zip(fit,oof)]
        fp=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in fitbase])
        qp=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in querybase])
        target=np.c_[np.stack([((self.truth[i]-c.resampled(a,9))[1:]/[9.5,9.5,2]).ravel() for i,a in zip(fit,fitbase)]),[(len(self.rows[i]['actions'])-len(a))/16 for i,a in zip(fit,fitbase)]]
        model=fit_kernel(self.kernel[np.ix_(fit,fit)]+.25*(fp@fp.T),target,30.)
        delta=predict_kernel(model,self.kernel[np.ix_(query,fit)]+.25*(qp@fp.T))
        result=[transform(corrected(a,d,1.) if self.active[i] else self.data['base'][i],**self.params) for i,a,d in zip(query,querybase,delta)]
        with path.open('wb') as f:pickle.dump(result,f)
        return result

    def nested_teachers(self,fit):
        inner=np.array([int(c.digest(('v89-nested:'+h).encode())[:8],16)%3 for h in self.hashes[fit]])
        result=[None]*len(fit)
        for j in range(3):
            mask=inner==j;query=fit[mask];train=fit[~mask]
            values=self.teacher(train,query)
            for index,value in zip(np.flatnonzero(mask),values):result[index]=value
        assert all(value is not None for value in result)
        return result


def learn(experiment,fit,query,fitbase,querybase):
    torch.manual_seed(8911)
    k=experiment.kernel[np.ix_(fit,fit)];mean=k.mean(0);overall=float(mean.mean());center=k-mean[None]-mean[:,None]+overall
    svd=TruncatedSVD(128,n_iter=3,random_state=8911).fit(center)
    scaler=StandardScaler().fit(svd.transform(center))
    x=torch.tensor(np.clip(scaler.transform(svd.transform(center)),-8,8).astype('f4'))
    qk=experiment.kernel[np.ix_(query,fit)];qk=qk-qk.mean(1)[:,None]-mean[None]+overall
    q=torch.tensor(np.clip(scaler.transform(svd.transform(qk)),-8,8).astype('f4'))
    anchors=anchor_arrays(fitbase);a=torch.tensor(anchors['anchor']);target=torch.tensor(encode_actions([experiment.rows[i]['actions'] for i in fit]))
    refs={name:torch.tensor(v) for name,v in pack(Routes([experiment.rows[i]['actions'] for i in fit])).items()}
    bp=torch.tensor(anchors['base_pose'],dtype=torch.float32);bc=torch.tensor(anchors['base_count'],dtype=torch.float32)
    held=np.array([int(c.digest(('v89-cal:'+h).encode())[:8],16)%5==0 for h in experiment.hashes[fit]])
    fi=np.flatnonzero(~held);hi=np.flatnonzero(held)
    net=Residual(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.1)
    def quality():
        net.eval();scores=[]
        with torch.no_grad():
            for ix in np.array_split(hi,int(np.ceil(len(hi)/128))):
                p=net(x[ix],a[ix]);pred=prediction_pack(physical_points(p),p[:,-1].clamp(0,np.log(64)).exp().round(),base_pose=bp[ix],base_count=bc[ix],base_coarse=physical_points(a[ix]))
                scores.append(utility(pred,{name:v[ix] for name,v in refs.items()}).numpy())
        return float(np.concatenate(scores).mean()*100)
    initial=quality();best=initial;state={name:p.detach().clone() for name,p in net.state_dict().items()};history=[];stale=0
    for epoch in range(10):
        net.train()
        for ix in np.array_split(np.random.default_rng(8911+epoch).permutation(fi),int(np.ceil(len(fi)/128))):
            p=net(x[ix],a[ix]);loss=objective(p[:,None],torch.zeros(len(ix),1),target[ix],torch.zeros(len(ix),7),{name:v[ix] for name,v in refs.items()},risk_weight=1.,base_pose=bp[ix],base_count=bc[ix],anchor=a[ix])
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        value=quality();history.append(value)
        if value>best+.02:best=value;state={name:p.detach().clone() for name,p in net.state_dict().items()};stale=0
        else:stale+=1
        if stale>=3:break
    net.load_state_dict(state);net.eval();query_anchor=anchor_arrays(querybase)
    with torch.no_grad():pred=net(q,torch.tensor(query_anchor['anchor'])).numpy()
    actions=decode_with_anchor(pred,query_anchor['base_pose'],query_anchor['base_count'],query_anchor['anchor'])
    saved=dict(state=state,svd=svd,scaler=scaler,mean=mean,overall=overall,fit=fit,initial=initial,best=best,history=history)
    return actions,saved


def main():
    torch.set_num_threads(3);started=time.monotonic();exp=Experiment()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    position={row['id']:i for i,row in enumerate(exp.rows)};indices=np.array([position[r['id']] for r in dev['rows']])
    baseline=[transform(a,**exp.params) for a in dev['actions']];result=[None]*len(indices);models=[]
    folds=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in exp.hashes])
    for fold in range(3):
        mask=folds[indices]==fold;query=indices[mask];qh=set(exp.hashes[query]);qg=set(exp.groups[query])
        fit=np.array([i for i in range(len(exp.rows)) if exp.hashes[i] not in qh and exp.groups[i] not in qg])
        direct=exp.teacher(fit,query);expected=[a for a,k in zip(baseline,mask) if k]
        replay=max(float(np.max(abs(a-b))) if a.shape==b.shape else float('inf') for a,b in zip(direct,expected));assert replay<1e-5,replay
        fitbase=exp.nested_teachers(fit)
        proposed,model=learn(exp,fit,query,fitbase,direct);models.append(model)
        for i,a in zip(np.flatnonzero(mask),proposed):result[i]=a
        print('Nested metric vehicle fold',fold,'held quality',model['initial'],'->',model['best'],'seconds',round(time.monotonic()-started),flush=True)
    policies=[baseline];weights=[0.,.25,.5,1.]
    for w in weights[1:]:
        policies.append([c.decode((1-w)*c.resampled(a,65)+w*c.resampled(b,65),int(np.clip(round((1-w)*len(a)+w*len(b)),1,64))) for a,b in zip(baseline,result)])
    tuning=[];tune=dev['tune'];audit=dev['audit']
    with ProcessPoolExecutor(max_workers=3) as pool:
        for weight,policy in zip(weights,policies):
            scores=list(pool.map(official,[(policy[i],dev['rows'][i]['actions']) for i in np.flatnonzero(tune)],chunksize=8));tuning.append(float(np.mean(scores)));print('Nested metric tuning',weight,tuning[-1],flush=True)
        chosen=int(np.argmax(tuning));policy=policies[chosen]
        old=np.array(list(pool.map(official,[(baseline[i],dev['rows'][i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new=np.array(list(pool.map(official,[(policy[i],dev['rows'][i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    delta=new-old;ci=interval(delta,dev['groups'][audit])
    report=dict(baseline_v85=float(old.mean()),candidate=float(new.mean()),gain=float(delta.mean()),ci95=ci,weight=weights[chosen],tuning=tuning,
                accepted=bool(chosen>0 and delta.mean()>0 and ci[0]>0),substantial=bool(chosen>0 and delta.mean()>=2 and ci[0]>0),seconds=round(time.monotonic()-started),
                histories=[dict(initial=m['initial'],best=m['best'],history=m['history']) for m in models],
                scope='Nested cross-fitted exact incumbent teacher, with separate image-disjoint inner teachers for residual fitting. Outer query labels excluded from every teacher and residual-training target. Conditional neural route corrections optimize verified physical fine-geometry decoder and route/heading risk; final official public comparison, public historically reused, hidden unknown.')
    with (CACHE/'v89_nested_metric.pkl').open('wb') as f:pickle.dump(dict(models=models,report=report,public_actions=policy),f)
    (ROOT/'reports/v89_nested_metric_vehicle.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
