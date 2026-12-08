"""Test pretrained native navigation routes outside the fixed prototype bank."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,interval
from tools.export_v18_walking_heading import apply_route_blend,couple_heading

def native_path(features,base,mode):
    v=features[2080:2112].reshape(8,4).astype('f8');p=np.vstack([np.zeros(3),np.c_[v[:,:2],np.unwrap(np.arctan2(v[:,3],v[:,2]))]])
    coarse=c.resampled(base,9);extent=max(.1,np.linalg.norm(coarse[:,:2],axis=1).max());native=max(.1,np.linalg.norm(p[:,:2],axis=1).max());p[:,:2]*=extent/native
    if mode=='xy':p[:,2]=coarse[:,2]
    return p

def evaluate(task):
    row,base,features,options=task;values=[]
    for family,mode,w in options:
        if w==0:actions=base
        else:actions=apply_route_blend(base,native_path(features[family],base,mode),len(base),w)
        values.append(c.score(actions,row['actions'],metrics))
    return values

def main():
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];ids=[r['id'] for r in rows]
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)
    assert base['ids']==ids;features=[]
    for family in ['destination','headtail','full']:
        name='omnivla_grounding_inputs.npz' if family=='destination' else f'omnivla_public_grounding_inputs_{family}.npz'
        with np.load(ROOT/'.cache'/name) as z:lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};features.append(z['features'][[lookup[rid] for rid in ids]].astype('f4'))
    features=np.stack(features,1);options=[(0,'xy',0.)]+[(family,mode,w) for family in range(3) for mode in ['xy','all'] for w in [.25,.5]];tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        st=np.array(list(pool.map(evaluate,[(rows[i],base['base'][i],features[i],options) for i in np.flatnonzero(tune)],chunksize=8)));choice=int(st.mean(0).argmax());selected=options[choice];scores=np.array(list(pool.map(evaluate,[(rows[i],base['base'][i],features[i],[options[0],selected]) for i in np.flatnonzero(audit)],chunksize=8)))
    gain=scores[:,1]-scores[:,0];report=dict(baseline=float(scores[:,0].mean()),candidate=float(scores[:,1].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in rows])[audit]),selected=selected,tuning=st.mean(0).tolist(),options=options,scope='Native pretrained language-conditioned eight-waypoint navigation action head supplies new coherent route shapes beyond existing prototypes. Only query I0 and its own instruction. Retains incumbent distance and duration; tuning selects context/geometry blend, official paired reused audit vs V40 walking proxy. Hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v47_native_navigation.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
