"""Place-grounding audit: DINO patch VLAD vs flattened features, training-only vocabulary.

Inspired by https://github.com/AnyLoc/AnyLoc . Cached small-backbone 4x4
descriptors make this an approximation, not a reproduction of AnyLoc results.
Reference source/poses are read only AFTER retrieval, for diagnostic accuracy.
"""
import json,pickle,time
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows


def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


@torch.no_grad()
def vlad(raw,centers,device):
    output=[];centers=torch.tensor(centers,device=device)
    for begin in range(0,len(raw),256):
        x=torch.tensor(norm(raw[begin:begin+256].reshape(-1,16,384)),device=device)
        label=(x@centers.T).argmax(-1)
        onehot=torch.nn.functional.one_hot(label,len(centers)).float()
        residual=onehot.transpose(1,2)@x-onehot.sum(1)[:,:,None]*centers[None]
        residual=torch.nn.functional.normalize(residual,dim=-1)
        output.append(torch.nn.functional.normalize(residual.flatten(1),dim=-1).cpu().numpy())
    return np.concatenate(output)


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic()
    train,public=selected_rows(0)
    physical={}
    for i,r in enumerate(train):physical.setdefault(r['group'],i)
    groups=list(physical);bank=[physical[g] for g in groups]
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:di=dict(zip(z['groups'].tolist(),z['vectors']))
    reference=np.stack([di[g].reshape(-1) for g in groups]).astype('f4')
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:query=z['vectors'][z['indices']].astype('f4').reshape(len(public),-1)
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nv=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    nav=np.stack([nv[mapping[train[i]['id']]] for i in bank]).astype('f4');qnav=np.stack([nv[mapping[r['id']]] for r in public]).astype('f4')
    samples=norm(reference.reshape(-1,384))[::7]
    with threadpool_limits(limits=3):
        km=MiniBatchKMeans(n_clusters=16,batch_size=2048,n_init=3,max_iter=100,random_state=2201).fit(samples)
    centers=norm(km.cluster_centers_).astype('f4')
    rv=vlad(reference,centers,device);qv=vlad(query,centers,device)
    neighbours={};similarities={};methods=[('flat',norm(reference),norm(query)),('vlad',rv,qv)]
    for name,r,q in methods:
        r=torch.tensor(np.c_[r,norm(nav)]/np.sqrt(2),dtype=torch.float32,device=device)
        q=torch.tensor(np.c_[q,norm(qnav)]/np.sqrt(2),dtype=torch.float32,device=device)
        ix=[];sim=[]
        for batch in q.split(64):
            values,indices=(batch@r.T).topk(128,dim=1);ix.extend(indices.cpu().numpy());sim.extend(values.cpu().numpy())
        neighbours[name]=np.array(ix);similarities[name]=np.array(sim)
        print('Place retrieval complete',name,'seconds',round(time.monotonic()-started),flush=True)
    # Public source labels/poses are diagnostics only; not retrieval features.
    tm=c.load_metadata(ROOT/'.cache/metadata/training.pt');ti={str(rid):i for i,rid in enumerate(tm['trajectory_id'])}
    vm=c.load_metadata(ROOT/'.cache/metadata/validation_seen.pt');vi={str(rid):i for i,rid in enumerate(vm['trajectory_id'])}
    tp=np.stack([tm['conditions'][ti[train[i]['id']]][0] for i in bank]);qp=np.stack([vm['conditions'][vi[r['id']]][0] for r in public])
    source=np.array([g.split('_')[0] for g in groups]);recording=np.array(['_'.join(g.split('_')[:2]) for g in groups])
    qs=np.array([r['group'].split('_')[0] for r in public]);qr=np.array(['_'.join(r['group'].split('_')[:2]) for r in public])
    report={}
    for name in neighbours:
        ix=neighbours[name][:,0];same=recording[ix]==qr
        distance=np.linalg.norm(tp[ix,:2]-qp[:,:2],axis=1)
        yaw=2*np.arctan2(tp[ix,6],tp[ix,3])-2*np.arctan2(qp[:,6],qp[:,3]);yaw=np.abs(np.arctan2(np.sin(yaw),np.cos(yaw)))
        report[name]=dict(source_accuracy=float(np.mean(source[ix]==qs)),recording_accuracy=float(same.mean()),same_recording_median_position_error=float(np.median(distance[same])) if same.any() else None,
            fraction_correct_recording_position_under_1m_yaw_under_30deg=float(np.mean(same&(distance<1)&(yaw<np.pi/6))),
            fraction_correct_recording_position_under_2m_yaw_under_45deg=float(np.mean(same&(distance<2)&(yaw<np.pi/4))))
    result=dict(methods=report,physical_training_images=len(groups),public_instructions=len(public),scope='Training-only visual vocabulary; no reference actions, query source or query poses in retrieval. Reference pose/source used only for localization diagnostics. Small-backbone cached 4x4 descriptor approximation to DINO-VLAD, not official AnyLoc reproduction.',source='https://github.com/AnyLoc/AnyLoc')
    c.atomic_json(ROOT/'reports/v22_place_grounding.json',result)
    np.savez_compressed(ROOT/'.cache/v22_place_retrieval.npz',ids=[r['id'] for r in public],groups=groups,centers=centers,flat_indices=neighbours['flat'],vlad_indices=neighbours['vlad'],flat_similarity=similarities['flat'],vlad_similarity=similarities['vlad'])
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
