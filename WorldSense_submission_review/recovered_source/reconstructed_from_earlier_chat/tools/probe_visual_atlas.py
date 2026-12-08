"""Input-only visual localization plus language route retrieval in a training-pose atlas."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.probe_vehicle_visual_kernel import interval
from vendor import worldnav_metrics as metrics

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def reanchor(poses,position,yaw):
    angle=np.unwrap(2*np.arctan2(poses[:,6],poses[:,3]));delta=poses[:,:2]-position;co=np.cos(yaw);si=np.sin(yaw);xy=np.c_[co*delta[:,0]+si*delta[:,1],-si*delta[:,0]+co*delta[:,1]]
    gap=np.arctan2(np.sin(angle-yaw),np.cos(angle-yaw));cost=np.linalg.norm(xy[:-1],axis=1)+.5*abs(gap[:-1]);start=int(cost.argmin());angle=angle-yaw;angle-=2*np.pi*np.round(angle[start]/(2*np.pi));points=np.c_[xy[start+1:],angle[start+1:]];points=np.vstack([np.zeros(3),points]);return c.decode(points,len(points)-1)
def evaluate(task):
    row,base,raw,anchored=task;values=[c.score(base,row['actions'],metrics)]
    for candidate in [raw,anchored]:
        for weight in [.25,.5,1.]:
            n=int(np.clip(round((1-weight)*len(base)+weight*len(candidate)),1,64));p=(1-weight)*c.resampled(base,n+1)+weight*c.resampled(candidate,n+1);values.append(c.score(c.decode(p,n),row['actions'],metrics))
    return values
def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0);rows=train+public;n=len(train);ids=[r['id'] for r in rows]
    physical={}
    for i,r in enumerate(train):physical.setdefault(r['group'],[]).append(i)
    groups=list(physical);bank=[physical[g][0] for g in groups];source=[g.split('_')[0] for g in groups]
    metadata=c.load_metadata(ROOT/'.cache/metadata/training.pt');mi={str(rid):i for i,rid in enumerate(metadata['trajectory_id'])};poses=[metadata['conditions'][mi[train[i]['id']]] for i in bank];positions=np.stack([p[0,:2] for p in poses]);yaws=np.array([2*np.arctan2(p[0,6],p[0,3]) for p in poses])
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:di=dict(zip(z['groups'].tolist(),z['vectors']))
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:query_image=z['vectors'][z['indices']].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nv=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    train_image=np.stack([di[g].reshape(-1) for g in groups]).astype('f4');train_nav=np.stack([nv[mapping[train[i]['id']]] for i in bank]).astype('f4');query_nav=np.stack([nv[mapping[r['id']]] for r in public]).astype('f4')
    image=torch.tensor(np.c_[normalize(train_image),normalize(train_nav)]/np.sqrt(2),dtype=torch.float32,device=device);query=torch.tensor(np.c_[normalize(query_image),normalize(query_nav)]/np.sqrt(2),dtype=torch.float32,device=device)
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:assert z['ids'].tolist()==ids;language=normalize(z['vectors'].astype('f4'))
    candidates=[];cosines=[]
    for batch in query.split(128):
        values,index=(batch@image.T).topk(64,dim=1);candidates.extend(index.cpu().numpy());cosines.extend(values.cpu().numpy())
    actions=[];anchored=[];chosen=[];localization=[];chosen_maps=[]
    for q,(ix,similarity) in enumerate(zip(candidates,cosines)):
        # Source-map labels and world poses come only from the training library.
        map_name=source[int(ix[0])];chosen_maps.append(map_name);near=np.array([j for j in ix[:16] if source[int(j)]==map_name]);score_image=np.array([similarity[list(ix).index(j)] for j in near]);weight=np.exp((score_image-score_image.max())/.02);weight/=weight.sum();position=weight@positions[near];yaw=np.arctan2(weight@np.sin(yaws[near]),weight@np.cos(yaws[near]));localization.append((position,yaw))
        eligible=[(int(j),float(s)) for j,s in zip(ix,similarity) if source[int(j)]==map_name];values=[]
        for j,s in eligible:
            text=max(float(language[i]@language[n+q]) for i in physical[groups[j]]);values.append(.5*s+.5*text)
        j=eligible[int(np.argmax(values))][0];chosen.append(j);actions.append(train[bank[j]]['actions']);anchored.append(reanchor(poses[j],position,yaw))
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(r,b,a,p) for r,b,a,p in zip(public,prior['actions'],actions,anchored)],chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    # Query source identities are read only here for diagnostic evaluation, never retrieval.
    sm=np.array([r['group'].split('_')[0] for r in public]);same=sm==np.array(chosen_maps)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),choice=choice,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),initial_image_map_match_rate=float(same.mean()),training_physical_routes=len(groups),scope='Visual map selection and pose estimation use only query I0 descriptors and training images/poses. Query instructions rerank coherent training trajectories within the retrieved map. No query ID, source identity or query pose is an inference feature. Query source used only in the separately reported diagnostic. Exact official final metrics, public comparator is older walking proxy; audit reused.')
    c.atomic_json(ROOT/'reports/visual_training_atlas.json',report)
    with (ROOT/'.cache/visual_training_atlas_public.pkl').open('wb') as f:pickle.dump(dict(ids=ids[n:],actions=actions,anchored=anchored,scores=scores,selected=chosen,localization=localization),f)
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
