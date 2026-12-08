"""Conditional complete-route Bayes decisions from disjoint training neighbors."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack,blend
from tools.paired_route_utility import paired_utility
from tools.probe_cumulative_selection import official


def policies(base,neighbors,similarities,reference_actions,temperatures=(.1,.3,1.),exact_heading=False,candidate_neighbors=4,candidate_groups=None):
    """Choose inputs-only candidates by posterior expected approximate route score."""
    q=len(base);k=1+2*candidate_neighbors;r=neighbors.shape[1];candidates=[];reference=[]
    for i in range(q):
        group=[np.asarray(base[i])]
        selected=[];seen=set()
        for j in neighbors[i]:
            key=int(j) if candidate_groups is None else candidate_groups[int(j)]
            if key in seen:continue
            seen.add(key);selected.append(j)
            if len(selected)==candidate_neighbors:break
        while len(selected)<candidate_neighbors:selected.append(selected[-1])
        group.extend(np.asarray(reference_actions[j]) for j in selected)
        radius=max(.1,float(np.linalg.norm(c.integrate(base[i])[:,:2],axis=1).max()))
        for j in selected:
            p=c.integrate(reference_actions[j]);extent=max(.1,float(np.linalg.norm(p[:,:2],axis=1).max()))
            p[:,:2]*=radius/extent
            group.append(c.decode(p,len(base[i])))
        candidates.extend(group);reference.extend(reference_actions[j] for j in neighbors[i])
    cp=tensor_pack(pack(Routes(candidates)),'cpu');rp=tensor_pack(pack(Routes(reference)),'cpu')
    ci=np.repeat(np.arange(q*k),r);ri=(np.repeat(np.arange(q),k*r)*r+np.tile(np.arange(r),q*k))
    values=[]
    scorer=paired_utility
    if exact_heading:
        from spatialforge_v86.heading import utility as scorer
    with torch.no_grad():
        for begin in range(0,len(ci),2048):
            a=ci[begin:begin+2048];b=ri[begin:begin+2048]
            values.append(scorer({key:v[a] for key,v in cp.items()},{key:v[b] for key,v in rp.items()}).numpy())
    utility=np.concatenate(values).reshape(q,k,r)
    output=[];choices=[]
    for temperature in temperatures:
        weight=torch.tensor((similarities-similarities.max(1,keepdims=True))/temperature).softmax(1).numpy()
        expected=(utility*weight[:,None]).sum(2)
        # Avoid switching for numerical-only ties.
        choice=expected.argmax(1);choice=np.where(expected[np.arange(q),choice]>expected[:,0]+1e-4,choice,0)
        output.append([candidates[i*k+int(j)] for i,j in enumerate(choice)]);choices.append(choice)
    return output,choices


def main():
    torch.set_num_threads(3);started=time.monotonic()
    with (CACHE/'vehicle_development.pkl').open('rb') as stream:dev=pickle.load(stream)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    with (ROOT/'.cache/v54_highres_vehicle.pkl').open('rb') as stream:source=pickle.load(stream)
    old=source['old'];assert old['fit_ids']==[row['id'] for row in rows]
    with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:hashes=z['row_hashes'].tolist()
    text=old['text_reference'];photo=old['picture_reference'];high=source['highres_reference']
    visual=16*(photo@photo.T).astype('f8')+4*(high@high.T).astype('f8');language=(text@text.T).toarray()
    fold=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in hashes])
    position={r['id']:i for i,r in enumerate(rows)};query=np.array([position[r['id']] for r in dev['rows']])
    parameters=json.loads((ROOT/'reports/v84_cumulative_vehicle_timing.json').read_text())['parameters']
    base=[transform(a,**parameters) for a in dev['actions']]
    audit=dev['audit'];tune=dev['tune'];tuning=[];all_policies=[];metadata=[];neighbor_sets=[]
    for language_weight in [1.,4.]:
        kernel=visual[query]+language_weight*language[query]
        kernel[fold[query,None]==fold[None,:]]=-np.inf
        assert not np.any(np.isnan(kernel))
        neighbors=np.argsort(kernel,axis=1)[:,-16:][:,::-1]
        assert all(not set(np.array(hashes)[neighbor])&{hashes[i]} for i,neighbor in zip(query,neighbors))
        similarities=np.take_along_axis(kernel,neighbors,axis=1)
        proposals,choices=policies(base,neighbors,similarities,[r['actions'] for r in rows])
        neighbor_sets.append((neighbors,similarities))
        for t,policy,choice in zip([.1,.3,1.],proposals,choices):
            for amount in [.25,.5,1.]:
                mixed=[a if int(ch)==0 else blend(a,c.resampled(b,17),len(b),amount) for a,b,ch in zip(base,policy,choice)]
                all_policies.append(mixed);metadata.append(dict(language_weight=language_weight,temperature=t,blend=amount,switched_fraction=float(np.mean(choice!=0))))
        print('Posterior route family prepared',language_weight,'seconds',round(time.monotonic()-started),flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        old_tune=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in np.flatnonzero(tune)],chunksize=8)))
        tuning.append(float(old_tune.mean()))
        for description,policy in zip(metadata,all_policies):
            scores=list(pool.map(official,[(policy[i],dev['rows'][i]['actions']) for i in np.flatnonzero(tune)],chunksize=8))
            tuning.append(float(np.mean(scores)));print('Posterior tuning',description,tuning[-1],flush=True)
        selected=int(np.argmax(tuning));policy=base if selected==0 else all_policies[selected-1]
        old_audit=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new_audit=np.array(list(pool.map(official,[(policy[i],dev['rows'][i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    delta=new_audit-old_audit;ci=interval(delta,dev['groups'][audit])
    report=dict(baseline_v85_vehicle=float(old_audit.mean()),candidate=float(new_audit.mean()),gain=float(delta.mean()),ci95=ci,
                tuning=tuning,selected=None if selected==0 else metadata[selected-1],accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0),
                substantial_vehicle_gain=bool(selected>0 and delta.mean()>=2 and ci[0]>0),seconds=round(time.monotonic()-started),
                scope='Complete input-only posterior route decisions. Reference neighbors exclude the entire query image/group outer fold; no query reference at selection. Coherent recorded-route candidates plus extent-aligned alternatives compete with V85. Tuning selects one policy; exact official paired historically reused public audit, hidden unknown.')
    (ROOT/'reports/v87_vehicle_posterior.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v87_posterior.pkl').open('wb') as stream:pickle.dump(dict(report=report,public_actions=policy,neighbor_sets=neighbor_sets),stream)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
