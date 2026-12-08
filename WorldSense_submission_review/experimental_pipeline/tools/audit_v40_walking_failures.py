"""Component and geometry failure audit, using labels only for diagnosis."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics
from tools.probe_source_specific_experts import source

def measure(task):
    row,actions=task;p=c.integrate(actions);r=c.integrate(row['actions']);px=p[:,:2].tolist();rx=r[:,:2].tolist();span=max(.1,np.linalg.norm(r[:,:2],axis=1).max());pl=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum();rl=np.linalg.norm(np.diff(r[:,:2],axis=0),axis=1).sum();radius=np.linalg.norm(r[-1,:2]);predradius=np.linalg.norm(p[-1,:2]);f=metrics.full_route_fidelity(px,rx);h=metrics.heading_and_turn_fidelity(px,p[:,2].tolist(),rx,r[:,2].tolist())
    return dict(id=row['id'],source=source(row['id']),score=c.score(actions,row['actions'],metrics),fidelity=f,heading=h,endpoint_error=float(np.linalg.norm(p[-1,:2]-r[-1,:2])/span),radius_error=float(abs(predradius-radius)/span),extent_ratio=float(np.linalg.norm(p[:,:2],axis=1).max()/span),travel_ratio=float(pl/max(.1,rl)),reference_turn=float(abs(np.diff(r[:,2])).sum()),reference_extent=float(span),reference_steps=len(row['actions']))

def main():
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());audit=np.flatnonzero(prior['audit'])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(measure,[(prior['rows'][i],base['base'][i]) for i in audit],chunksize=8))
    sections={}
    for label,condition in [(name,lambda r,n=name:r['source']==n) for name in sorted({r['source'] for r in rows})]+[('turn_under_45deg',lambda r:r['reference_turn']<np.pi/4),('turn_over_90deg',lambda r:r['reference_turn']>=np.pi/2),('extent_under_2',lambda r:r['reference_extent']<2),('extent_over_5',lambda r:r['reference_extent']>=5)]:
        chosen=[r for r in rows if condition(r)]
        if chosen:sections[label]=dict(episodes=len(chosen),**{k:float(np.mean([r[k] for r in chosen])) for k in ['score','fidelity','heading','endpoint_error','radius_error','extent_ratio','travel_ratio']})
    report=dict(episodes=len(rows),groups=sections,scope='Reference-assisted diagnosis only, not deployable policy rules. Exact V40 walking common-parent proxy on reused audit.');c.atomic_json(ROOT/'reports/v40_walking_failure_components.json',report);c.atomic_json(ROOT/'.cache/v40_walking_failure_rows.json',rows);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
