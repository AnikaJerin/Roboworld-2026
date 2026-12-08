"""Optimize continuous routes under an input-conditioned neighbor posterior."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official
from tools.probe_v58_multimodal_routes import blend
from spatialforge_v86.model import physical_points,encode_actions,decode_with_anchor
from spatialforge_v86.risk import prediction_pack,pack,Routes,utility
from tools.build_v86_full_spatial import anchor_arrays


def optimize(base,neighbors,similarities,references,steps=(1,3,6)):
    proposals={step:[] for step in steps};maximum=max(steps)
    for begin in range(0,len(base),32):
        current=base[begin:begin+32];n=len(current);idx=neighbors[begin:begin+n,:8];k=idx.shape[1]
        refs={name:torch.tensor(v) for name,v in pack(Routes([references[j] for row in idx for j in row])).items()}
        a=anchor_arrays(current);anchor=torch.tensor(a['anchor']);coarse=physical_points(anchor)
        pose=torch.tensor(a['base_pose'],dtype=torch.float32);count=torch.tensor(a['base_count'],dtype=torch.float32)
        weights=torch.tensor(similarities[begin:begin+n,:8],dtype=torch.float32).softmax(1)
        delta=torch.nn.Parameter(torch.zeros(n,32,3));optimizer=torch.optim.Adam([delta],lr=.08)
        radius=coarse[:,:,:2].norm(dim=-1).amax(1).clamp_min(.1)
        for step in range(1,maximum+1):
            change=.4*delta.tanh();offset=torch.cat([change[:,:,:2]*radius[:,None,None],change[:,:,2:]*np.pi],2)
            points=coarse+torch.nn.functional.pad(offset,(0,0,1,0))
            predicted=prediction_pack(points[:,None].expand(-1,k,-1,-1).reshape(n*k,33,3),count[:,None].expand(-1,k).reshape(-1),
                                      base_pose=pose[:,None].expand(-1,k,-1,-1).reshape(n*k,65,3),
                                      base_count=count[:,None].expand(-1,k).reshape(-1),base_coarse=coarse[:,None].expand(-1,k,-1,-1).reshape(n*k,33,3))
            values=utility(predicted,refs).reshape(n,k)
            loss=-(weights*values).sum(1).mean()+.02*delta.square().mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([delta],1.);optimizer.step()
            if step in steps:
                with torch.no_grad():
                    change=.4*delta.tanh();result=anchor.clone()
                    result[:,:-2]+=change.reshape(n,-1)
                    proposals[step].extend(decode_with_anchor(result.numpy(),a['base_pose'],a['base_count'],a['anchor']))
        if begin%320==0:print('Continuous posterior decisions',begin,'/',len(base),flush=True)
    return proposals


def main():
    torch.set_num_threads(3);started=time.monotonic()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    with (CACHE/'v87_posterior.pkl').open('rb') as f:previous=pickle.load(f)
    # The rejected discrete policy never enters this new candidate.
    p=json.loads((ROOT/'reports/v84_cumulative_vehicle_timing.json').read_text())['parameters']
    base=[transform(a,**p) for a in dev['actions']]
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    neighbors,similarities=previous['neighbor_sets'][0]
    proposals=optimize(base,neighbors,similarities,[r['actions'] for r in rows])
    policies=[base];settings=[None];tuning=[]
    for step,actions in proposals.items():
        for weight in [.25,.5,1.]:
            # Blend actual route boundaries; preserve exact identity if unchanged.
            mixed=[]
            for a,b in zip(base,actions):
                n=int(round((1-weight)*len(a)+weight*len(b)))
                mixed.append(c.decode((1-weight)*c.resampled(a,65)+weight*c.resampled(b,65),n))
            policies.append(mixed);settings.append(dict(steps=step,weight=weight))
    tune=dev['tune'];audit=dev['audit']
    with ProcessPoolExecutor(max_workers=3) as pool:
        for setting,policy in zip(settings,policies):
            score=list(pool.map(official,[(policy[i],dev['rows'][i]['actions']) for i in np.flatnonzero(tune)],chunksize=8))
            tuning.append(float(np.mean(score)));print('Posterior risk tuning',setting,tuning[-1],flush=True)
        selected=int(np.argmax(tuning));policy=policies[selected]
        old=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new=np.array(list(pool.map(official,[(policy[i],dev['rows'][i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    delta=new-old;ci=interval(delta,dev['groups'][audit])
    report=dict(baseline_v85=float(old.mean()),candidate=float(new.mean()),gain=float(delta.mean()),ci95=ci,
                selected=settings[selected],tuning=tuning,accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0),
                substantial=bool(selected>0 and delta.mean()>=2 and ci[0]>0),seconds=round(time.monotonic()-started),
                scope='Direct continuous expected metric optimization under disjoint input-feature neighbor posteriors. '
                      'No query reference enters candidate optimization. Physical pose/heading and clipping decoder verified; '
                      'exact public tuning/audit comparator is V85, public historically reused, hidden unknown.')
    (ROOT/'reports/v88_posterior_risk.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v88_posterior_risk.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=policy),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
