"""Constrain predicted route utilities to the metric structure learned from training routes."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.probe_navigation_pretrained_routes import RouteUtility
from tools.probe_vehicle_visual_kernel import interval
from vendor import worldnav_metrics as metrics

def score(task):
    row,base,path,count=task;actual=c.integrate(base);coarse=c.resampled(base,9);values=[c.score(base,row['actions'],metrics)]
    for weight in [.25,.5,1.]:
        n=int(np.clip(round((1-weight)*len(base)+weight*count),1,64));q=c.resampled(base,n+1);change=weight*(path-coarse)
        for axis in range(3):q[:,axis]+=np.interp(np.linspace(0,1,n+1),np.linspace(0,1,9),change[:,axis])
        values.append(c.score(c.decode(q,n),row['actions'],metrics))
    return values

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0);rows=train+public;n=len(train);ids=[r['id'] for r in rows]
    weights=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:assert z['ids'].tolist()==ids;ground=z['features'].astype('f4');hashes=z['hashes'][:n]
    held=np.flatnonzero([int(h[:8],16)%20==0 for h in hashes]);fit=np.flatnonzero([int(h[:8],16)%20!=0 for h in hashes])
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    indices=np.r_[held,np.arange(n,len(rows))];tx=pre['vectorizer'].transform(rows[i]['instruction'] for i in indices);lexical=(pre['svd'].transform(tx)/pre['scale']).astype('f4');x=np.c_[np.stack([nav[mapping[rows[i]['id']]] for i in indices]),language[indices],lexical,ground[indices]];x=torch.tensor(np.clip((x-weights['mean'])/weights['scale'],-8,8).astype('f4'),device=device);predictions=[]
    for state in weights['states']:
        model=RouteUtility(weights['dimensions']).to(device);model.load_state_dict(state);model.eval()
        with torch.inference_mode():predictions.append(torch.cat([model(batch) for batch in x.split(1024)]))
    prediction=torch.stack(predictions).mean(0)
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());assert info['training_ids']==ids[:n];labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r')[np.array(info['row_to_physical'])]
    y=torch.tensor(labels[fit],device=device);y-=y.mean(1,keepdim=True);mean=y.mean(0);y-=mean;gram=y.T@y;_,basis=torch.linalg.eigh(gram.cpu());basis=basis.flip(1).to(device);best=-1;rank=512;history=[]
    for dimension in [8,16,32,64,128,256,512]:
        b=basis[:,:dimension];value=mean+(prediction[:len(held)]-mean)@b@b.T;choice=value.argmax(1).cpu().numpy();score_value=float(labels[held,choice].mean()*100);history.append(dict(rank=dimension,clean_holdout_expected_score=score_value));print('Metric-utility manifold',history[-1],flush=True)
        if score_value>best:best=score_value;rank=dimension
    b=basis[:,:rank];projected=(mean+(prediction[len(held):]-mean)@b@b.T).cpu().numpy();chosen=projected.argmax(1)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy();prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(score,[(r,a,paths[k],counts[k]) for r,a,k in zip(public,prior['actions'],chosen)],chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),rank=rank,option=choice,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),training_selection=history,scope='Training-only official-metric utility manifold reduces impossible inconsistent candidate scores. Rank selected by image-group-disjoint training holdout before public measurement. Decoding retains native action-boundary detail. Exact final scorer; public comparator is older walking proxy and public audit reused.')
    c.atomic_json(ROOT/'reports/metric_utility_manifold.json',report);torch.save(dict(mean=mean.cpu(),basis=b.cpu(),rank=rank,option=choice),ROOT/'.cache/metric_utility_manifold.pt');np.savez_compressed(ROOT/'.cache/metric_utility_manifold_public.npz',ids=np.array(ids[n:]),chosen=chosen,prediction=projected,scores=scores)
    print(json.dumps({k:v for k,v in report.items() if k!='training_selection'},indent=2),flush=True)
if __name__=='__main__':main()
