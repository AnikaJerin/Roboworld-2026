"""Refit the recorded vehicle reference model from released validation data."""
import json,pickle
import numpy as np
from sklearn.linear_model import Ridge
from tools.probe_vehicle_visual_kernel import ROOT,c,baseline_data,fit_kernel
from tools.probe_v15_vehicle_fidelity import encode,route

def main():
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage1=pickle.load(f)
    report=json.loads((ROOT/'reports/v39_visual_routing_vehicle_refit.json').read_text())
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows);text=data['x'];y=np.stack([encode(r) for r in rows]);values=stage1['bundle']['model'].predict(stage1['bundle']['vectorizer'].transform(r['instruction'] for r in rows));anchors=[c.apply_calibration(v,stage1['configs']['unseen']) for v in values]
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:pic=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    h=[mapping[r['id']] for r in rows];photo=np.array([np.concatenate([p.astype('f4')/max(np.linalg.norm(p.astype('f4')),1e-8) for p in [*pic[v],nav[v]]])/np.sqrt(3) for v in h],dtype='f4');fold=np.array([int(c.digest(('v32-inner:'+str(v)).encode())[:8],16)%5 for v in h]);oof=np.zeros((len(rows),29))
    for k in range(5):
        fit=fold!=k;query=~fit;assert not set(np.array(h)[fit])&set(np.array(h)[query]);oof[query]=Ridge(alpha=3).fit(text[fit],y[fit]).predict(text[query])
    fitbase=[route(a,v) for a,v in zip(anchors,oof)];prior=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in fitbase]);target=np.c_[np.stack([((c.resampled(r['actions'],9)-c.resampled(a,9))[1:]/[9.5,9.5,2]).ravel() for r,a in zip(rows,fitbase)]),[(len(r['actions'])-len(a))/16 for r,a in zip(rows,fitbase)]];kernel=(text@text.T).toarray()+16*(photo@photo.T).astype('f8')+.25*(prior@prior.T);model=fit_kernel(kernel,target,30.);ridge=Ridge(alpha=3).fit(text,y)
    ck=dict(ridge=ridge,model=model,text_reference=text,picture_reference=photo,prior_reference=prior,fit_ids=[r['id'] for r in rows],report=report,routing_threshold=.99)
    with (ROOT/'.cache/v40_vehicle_refit.pkl').open('xb') as f:pickle.dump(ck,f)
    print('Vehicle reference model fitted',len(rows),flush=True)

if __name__ == '__main__': main()
