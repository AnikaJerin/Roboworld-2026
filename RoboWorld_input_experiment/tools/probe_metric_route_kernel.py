"""Nonlinear expected-competition-score regression with clean grouped model selection."""
import json,pickle,time,zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.probe_navigation_pretrained_routes import evaluate
from tools.probe_vehicle_visual_kernel import interval

def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)

def features():
    destination=ROOT/'.cache/metric_route_features.npz'
    if destination.exists():
        try:
            with np.load(destination) as z:
                result={k:z[k] for k in z.files};assert set(result)=={'ids','hashes','text','visual'};return result
        except (AssertionError,ValueError,EOFError,zlib.error,__import__('zipfile').BadZipFile):destination.unlink()
    train,public=selected_rows(0);rows=train+public;ids=[r['id'] for r in rows]
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:assert z['ids'].tolist()==ids;language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:vectors=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    navigation=np.stack([vectors[mapping[rid]] for rid in ids]).astype('f4')
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in rows);lexical=(pre['svd'].transform(tx)/pre['scale']).astype('f4')
    # Target-free frozen spatial features: no teacher residual or fitted action prior.
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:dino=dict(zip(z['groups'].tolist(),z['vectors']))
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:pd=dict(zip(z['ids'].tolist(),z['vectors'][z['indices']]))
    projection=(np.random.default_rng(331).standard_normal((6144,384))/np.sqrt(384)).astype('f4')
    spatial=[]
    for begin in range(0,len(rows),1024):
        grid=np.stack([dino[r['group']].reshape(-1) if i<len(train) else pd[r['id']].reshape(-1) for i,r in enumerate(rows[begin:begin+1024],begin)]).astype('f4');spatial.append(grid@projection)
    spatial=np.concatenate(spatial)
    info=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text())
    with np.load(info['path']) as z:assert z['ids'].tolist()==ids;paired=z['vision'].astype('f4').reshape(len(ids),-1)
    result=dict(ids=np.array(ids),hashes=np.array([mapping[rid] for rid in ids]),text=normalized(np.c_[normalized(language[:,:384]),normalized(language[:,384:]),normalized(lexical)]).astype('f4'),visual=normalized(np.c_[normalized(navigation),normalized(spatial),normalized(paired)]).astype('f4'))
    temporary=destination.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**result)
    temporary.replace(destination)
    return result

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');data=features();train,public=selected_rows(0);n=len(train)
    assert data['ids'].tolist()==[r['id'] for r in train+public]
    held=np.array([int(h[:8],16)%20==0 for h in data['hashes'][:n]]);fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    # One deterministic instruction per selected physical image keeps anchors diverse.
    physical={}
    for i in fit:physical.setdefault(str(data['hashes'][i]),[]).append(i)
    rng=np.random.default_rng(919);groups=list(physical);chosen=rng.choice(len(groups),min(1536,len(groups)),replace=False);anchors=np.array([rng.choice(physical[groups[i]]) for i in chosen])
    meta=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());assert meta['training_ids']==data['ids'][:n].tolist()
    labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r')[np.array(meta['row_to_physical'])];target=torch.tensor(labels[fit],device=device);target-=target.mean(1,keepdim=True);ymean=target.mean(0);target-=ymean
    t=torch.tensor(data['text'],device=device);v=torch.tensor(data['visual'],device=device);text=t@t[anchors].T;vision=v@v[anchors].T;del t,v
    best=-1;selection=None;fitted=None;history=[];started=time.monotonic()
    for visual_weight in [0.,.5,2.]:
        similarity=(text+visual_weight*vision)/(1+visual_weight)
        for temperature in [.1,.3]:
            kernel=((similarity-1)/temperature).exp();xf=kernel[torch.tensor(fit,device=device)];mean=xf.mean(0);xf=xf-mean
            gram=(xf.T@xf).cpu().numpy().astype('f8');rhs=(xf.T@target).cpu().numpy().astype('f8');del xf
            for alpha in [.1,1.,10.]:
                matrix=gram.copy();matrix.flat[::len(matrix)+1]+=alpha;coef=cho_solve(cho_factor(matrix,lower=True,check_finite=False),rhs,check_finite=False).astype('f4')
                pred=(ymean+(kernel[torch.tensor(held,device=device)]-mean)@torch.tensor(coef,device=device)).cpu().numpy();choice=pred.argmax(1);score=float(labels[held,choice].mean()*100)
                row=dict(visual_weight=visual_weight,temperature=temperature,alpha=alpha,clean_holdout_expected_score=score);history.append(row);print('Metric route kernel',row,'seconds',round(time.monotonic()-started,1),flush=True)
                if score>best:best=score;selection=row;fitted=dict(coef=coef,mean=mean.cpu().numpy(),ymean=ymean.cpu().numpy(),anchors=anchors)
    similarity=(text+selection['visual_weight']*vision)/(1+selection['visual_weight']);kernel=((similarity-1)/selection['temperature']).exp()
    prediction=(ymean+(kernel[n:]-torch.tensor(fitted['mean'],device=device))@torch.tensor(fitted['coef'],device=device)).cpu().numpy();chosen=prediction.argmax(1)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy();prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(r,a,paths[k],counts[k]) for r,a,k in zip(public,prior['actions'],chosen)],chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);option=int(scores[tune].mean(0).argmax());gain=scores[audit,option]-scores[audit,0]
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,option].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),option=option,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),model_selection=selection,training_selection=history,scope='Nonlinear regression of expected complete-route competition utility. All kernel hyperparameters selected on training image-group holdout before public evaluation. Public baseline is the older reproducible walking proxy; repeated public audit use and missing V15 per-episode predictions limit claims. Hidden score unknown.')
    c.atomic_json(ROOT/'reports/metric_route_kernel.json',report)
    with (ROOT/'.cache/metric_route_kernel.pkl').open('wb') as f:pickle.dump(dict(model=fitted,selection=selection,option=option,report=report,ids=data['ids'][anchors],text=data['text'][anchors],visual=data['visual'][anchors]),f)
    np.savez_compressed(ROOT/'.cache/metric_route_kernel_public.npz',ids=data['ids'][n:],chosen=chosen,prediction=prediction,scores=scores)
    print(json.dumps({k:v for k,v in report.items() if k!='training_selection'},indent=2),flush=True)
if __name__=='__main__':main()
