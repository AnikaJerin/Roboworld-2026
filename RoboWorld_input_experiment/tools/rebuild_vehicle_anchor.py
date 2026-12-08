"""Rebuild the vehicle anchor from official inputs and fitted reference models."""
import hashlib,io,json,pickle,zipfile
from pathlib import Path
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,predict_kernel
from tools.probe_v15_vehicle_fidelity import route
from tools.probe_v32_joint_vehicle_refit import corrected
from tools.cumulative_routes import transform

def load(p):
    with p.open('rb') as f:return pickle.load(f)

def main():
    m=load(ROOT/'.cache/v54_highres_vehicle.pkl'); old=m['old']; stage=load(ROOT/'.cache/v15_vehicle_fidelity.pkl')
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_test.npz') as z:
        ids=z['ids'].tolist();hashes=z['row_hashes'].tolist();vectors=dict(zip(z['hashes'].tolist(),z['vectors']))
    instructions={};wanted=set(ids)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256((ROOT/'.cache/vehicle_visual_kernel_auto.pkl').read_bytes()).hexdigest()
    timing=json.loads((ROOT/'reports/v84_cumulative_vehicle_timing.json').read_text())['parameters'];report=m['report'];weight=report['count_weights'][report['choice']];out={}
    for start in range(0,len(ids),128):
        end=min(start+128,len(ids));group=ids[start:end];qt=stage['vectorizer'].transform(instructions[r] for r in group);encoded=old['ridge'].predict(qt);av=stage['bundle']['model'].predict(stage['bundle']['vectorizer'].transform(instructions[r] for r in group));anchor=[c.apply_calibration(v,stage['configs']['unseen']) for v in av];base=[route(a,v) for a,v in zip(anchor,encoded)];prior=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in base]);photo=np.stack([np.load(folder/(h+'.npy'),allow_pickle=False) for h in hashes[start:end]]);hi=np.stack([vectors[h] for h in hashes[start:end]]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True));kernel=(qt@old['text_reference'].T).toarray()+16*(photo@old['picture_reference'].T).astype('f8')+.25*(prior@old['prior_reference'].T)+report['highres_weight']*(hi@m['highres_reference'].T).astype('f8');delta=predict_kernel(m['model'],kernel)
        for rid,a,d in zip(group,base,delta):out[rid]=transform(corrected(a,d,weight),**timing).tolist()
        if start%1024==0:print('Vehicle anchors',start,'/',len(ids),flush=True)
    p=ROOT/'roboworld/vehicle_anchor.json';p.write_text(json.dumps(out,separators=(',',':'),allow_nan=False));print('Vehicle anchors ready',len(out),flush=True)

if __name__=='__main__':main()
