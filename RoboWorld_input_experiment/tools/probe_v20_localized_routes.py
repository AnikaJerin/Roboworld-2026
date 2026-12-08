"""Repair map/pose mixing in retrieval; compare coherent localized training routes vs V19."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.probe_visual_atlas import normalize,reanchor
from tools.export_v18_walking_heading import apply_route_blend
from tools.probe_vehicle_visual_kernel import interval
from vendor import worldnav_metrics as metrics


def evaluate(task):
    row,base,candidate,confidence=task
    scores=[c.score(base,row['actions'],metrics)]
    for threshold,weight in [(.85,.25),(.85,.5),(.9,.25),(.9,.5)]:
        new=base
        if confidence>=threshold:
            n=int(np.clip(round((1-weight)*len(base)+weight*len(candidate)),1,64))
            new=c.decode((1-weight)*c.resampled(base,n+1)+weight*c.resampled(candidate,n+1),n)
        scores.append(c.score(new,row['actions'],metrics))
    return scores


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,public=selected_rows(0);n=len(train);ids=[r['id'] for r in train+public]
    physical={}
    for i,r in enumerate(train):physical.setdefault(r['group'],[]).append(i)
    groups=list(physical);bank=[physical[g][0] for g in groups]
    # Recording segments must not share a pose frame merely because their date matches.
    maps=['_'.join(g.split('_')[:2]) for g in groups]
    meta=c.load_metadata(ROOT/'.cache/metadata/training.pt');mi={str(rid):i for i,rid in enumerate(meta['trajectory_id'])}
    poses=[meta['conditions'][mi[train[i]['id']]] for i in bank]
    positions=np.stack([p[0,:2] for p in poses]);yaws=np.array([2*np.arctan2(p[0,6],p[0,3]) for p in poses])
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:di=dict(zip(z['groups'].tolist(),z['vectors']))
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:query_image=z['vectors'][z['indices']].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nv=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    train_image=np.stack([di[g].reshape(-1) for g in groups]).astype('f4')
    train_nav=np.stack([nv[mapping[train[i]['id']]] for i in bank]).astype('f4');query_nav=np.stack([nv[mapping[r['id']]] for r in public]).astype('f4')
    image=torch.tensor(np.c_[normalize(train_image),normalize(train_nav)]/np.sqrt(2),dtype=torch.float32,device=device)
    query=torch.tensor(np.c_[normalize(query_image),normalize(query_nav)]/np.sqrt(2),dtype=torch.float32,device=device)
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:assert z['ids'].tolist()==ids;language=normalize(z['vectors'].astype('f4'))
    neighbours=[];similarities=[]
    for batch in query.split(128):
        values,ix=(batch@image.T).topk(256,dim=1);neighbours.extend(ix.cpu().numpy());similarities.extend(values.cpu().numpy())
    candidates=[];confidence=[];selected=[]
    for q,(ix,sim) in enumerate(zip(neighbours,similarities)):
        anchor=int(ix[0]);position=positions[anchor];yaw=yaws[anchor];map_name=maps[anchor]
        eligible=[(int(j),float(s)) for j,s in zip(ix,sim) if maps[int(j)]==map_name and np.linalg.norm(positions[j]-position)<=2.0 and abs(np.arctan2(np.sin(yaws[j]-yaw),np.cos(yaws[j]-yaw)))<=.7]
        quality=[.25*s+.75*max(float(language[i]@language[n+q]) for i in physical[groups[j]]) for j,s in eligible]
        j=eligible[int(np.argmax(quality))][0];selected.append(j)
        candidates.append(reanchor(poses[j],position,yaw));confidence.append(float(sim[0]))
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:base=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:choice=(base+z['prediction']).argmax(1)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True)
    paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    baseline=[apply_route_blend(a,paths[k],counts[k],.5) for a,k in zip(prior['actions'],choice)]
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(r,b,a,s) for r,b,a,s in zip(public,baseline,candidates,confidence)],chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);selected_option=int(scores[tune].mean(0).argmax());delta=scores[audit,selected_option]-scores[audit,0]
    report=dict(selected=selected_option,baseline_v19=float(scores[audit,0].mean()),candidate=float(scores[audit,selected_option].mean()),gain=float(delta.mean()),ci95=interval(delta,np.array([r['group'] for r in public])[audit]),tuning=scores[tune].mean(0).tolist(),scope='Training-image-only localization, recording-segment pose-frame isolation, nearest-image pose and local heading/position consistency. No query pose or source identifiers in prediction. Paired V19 public proxy comparison; reused audit.')
    c.atomic_json(ROOT/'reports/v20_localized_routes.json',report)
    with (ROOT/'.cache/v20_localized_routes_public.pkl').open('wb') as f:pickle.dump(dict(ids=ids[n:],candidates=candidates,confidence=confidence,scores=scores,selected=selected),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
