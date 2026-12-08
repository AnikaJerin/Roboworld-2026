"""Measure whether pretrained language-conditioned navigation adds stopping-distance signal."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.probe_vehicle_visual_kernel import interval
from vendor import worldnav_metrics as metrics

WEIGHTS=[0.,.25,.5,1.]
def evaluate(task):
    row,base,prediction=task;p=c.integrate(base);radius=max(.1,np.linalg.norm(p[-1,:2]));extent=max(.1,np.linalg.norm(p[:,:2],axis=1).max());scores=[]
    for mode in [0,1]:
        current=radius if mode==0 else extent;ratio=np.clip(np.exp(prediction[mode])/current,.5,2.)
        for w in WEIGHTS:
            if w==0:new=base
            else:q=p.copy();q[:,:2]*=np.exp(w*np.log(ratio));new=c.decode(q,len(base))
            scores.append(c.score(new,row['actions'],metrics))
    return scores

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0);rows=train+public;n=len(train);ids=[r['id'] for r in rows]
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:assert z['ids'].tolist()==ids;ground=z['features'].astype('f4');hashes=z['hashes'][:n]
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:assert z['ids'].tolist()==ids;language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:vectors=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    nav=np.stack([vectors[mapping[rid]] for rid in ids]).astype('f4')
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in rows);lexical=(pre['svd'].transform(tx)/pre['scale']).astype('f4');basic=np.c_[language,nav,lexical]
    target=[]
    for row in train:
        p=c.integrate(row['actions']);target.append([np.log(max(.1,np.linalg.norm(p[-1,:2]))),np.log(max(.1,np.linalg.norm(p[:,:2],axis=1).max()))])
    target=np.array(target,dtype='f4');held=np.array([int(h[:8],16)%20==0 for h in hashes]);fit=np.flatnonzero(~held);held=np.flatnonzero(held);ym=target[fit].mean(0);y=torch.tensor(target[fit]-ym,device=device);best=np.inf;selected=None;result=None;history=[]
    for family,raw in [('basic',basic),('grounded',np.c_[basic,ground])]:
        mean=raw[fit].mean(0);std=np.maximum(raw[fit].std(0),.02);x=torch.tensor(np.clip((raw-mean)/std,-8,8).astype('f4'),device=device);xf=x[torch.tensor(fit,device=device)];gram=(xf.T@xf).cpu().numpy().astype('f8');rhs=(xf.T@y).cpu().numpy().astype('f8')
        for alpha in [10.,100.,1000.]:
            matrix=gram.copy();matrix.flat[::len(matrix)+1]+=alpha;coef=cho_solve(cho_factor(matrix,lower=True,check_finite=False),rhs,check_finite=False).astype('f4');prediction=(x[torch.tensor(held,device=device)]@torch.tensor(coef,device=device)).cpu().numpy()+ym;rmse=float(np.sqrt(np.square(prediction-target[held]).mean()));correlation=[float(np.corrcoef(prediction[:,k],target[held,k])[0,1]) for k in range(2)];row=dict(family=family,alpha=alpha,clean_holdout_log_rmse=rmse,endpoint_radius_correlation=correlation[0],route_extent_correlation=correlation[1]);history.append(row);print('Grounded stopping signal',row,flush=True)
            if rmse<best:best=rmse;selected=row;result=dict(mean=mean,std=std,coef=coef,ymean=ym,family=family);public_prediction=(x[n:]@torch.tensor(coef,device=device)).cpu().numpy()+ym
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(r,a,p) for r,a,p in zip(public,prior['actions'],public_prediction)],chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0];report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),choice=choice,selected=selected,history=history,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),scope='Pretrained language-conditioned navigation features tested for input-only stopping distance signal on image-group-disjoint training holdout. Public walking baseline is the older reproducible proxy, not exact current V15. No hidden score claim.')
    c.atomic_json(ROOT/'reports/grounded_stopping_signal.json',report)
    with (ROOT/'.cache/grounded_stopping_signal.pkl').open('wb') as f:pickle.dump(dict(model=result,choice=choice,report=report),f)
    np.savez_compressed(ROOT/'.cache/grounded_stopping_signal_public.npz',ids=np.array(ids[n:]),prediction=public_prediction,scores=scores);print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)
if __name__=='__main__':main()
