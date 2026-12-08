"""Verify the action representation before asking for any Colab training."""
import json
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from spatialforge_v14 import fresh_routes as c
from spatialforge_v18.data import make_splits,fixed_actions
from spatialforge_v18.model import transform,untransform
from vendor import worldnav_metrics as metrics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(2)
    metadata=c.load_metadata('/tmp/training.pt');rows=c.records_from_metadata('/tmp/training.pt','training')
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as d:hashes=dict(zip(d['groups'],d['hashes']))
    excluded=set(json.loads((ROOT/'spatialforge_v16/assets/excluded_hashes.json').read_text()))
    rows=[r for r in rows if r['group'] in hashes and hashes[r['group']] not in excluded]
    fit,tune,audit=make_splits(rows,metadata,hashes)
    chosen=set(sorted({r['group'] for r,f in zip(rows,fit) if f},key=lambda g:c.digest(('pilot:'+g).encode()))[:4000])
    fit &= np.array([r['group'] in chosen for r in rows])
    a=np.concatenate([fixed_actions(r['actions']) for r,f in zip(rows,fit) if f]);a=transform(torch.tensor(a,dtype=torch.float32)).numpy()
    if len(a)>150000:a=a[np.random.default_rng(318).choice(len(a),150000,replace=False)]
    centers=MiniBatchKMeans(n_clusters=512,batch_size=4096,n_init=3,max_iter=80,random_state=318).fit(a).cluster_centers_
    centers=torch.tensor(centers);scores=[]
    for i in np.flatnonzero(tune)[:100]:
        ref=rows[i]['actions'];a=torch.tensor(fixed_actions(ref),dtype=torch.float32)
        nearest=torch.cdist(transform(a),centers).argmin(-1)
        scores.append(c.score(untransform(centers[nearest]).numpy(),ref,metrics))
    report=dict(reference_selected_action_quantization_score=float(np.mean(scores)),episodes=len(scores),codes=512,pilot_fit_physical_routes=len(chosen),scope='Reference-selected token reconstruction. This measures action vocabulary distortion, not navigation prediction or hidden-test performance.')
    c.atomic_json(ROOT/'reports/v18_action_vocabulary.json',report);print(report,flush=True)
    assert np.mean(scores)>=70

if __name__=='__main__':main()
