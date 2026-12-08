"""Stable vehicle features shared by cumulative controllers; no test targets."""
import hashlib,io,json,pickle,zipfile
from pathlib import Path
import numpy as np
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v98_cumulative_reference_features import load
from tools.probe_v94_adaptive_posterior import options,query_options
from tools.probe_v95_weighted_extent import features
from tools.export_v93_cumulative_improved import query_context,query_geometry
from tools.probe_vehicle_visual_kernel import c


def fingerprint():return hashlib.sha256((ROOT/'checkpoints/candidate_v104/vehicle_models.pkl').read_bytes()).hexdigest()


def training_inputs(exp):
    path=CACHE/'v112_training_inputs.pkl';signature=fingerprint()
    if path.exists():
        data=load(path);assert data['signature']==signature;return data
    model=load(ROOT/'checkpoints/candidate_v104/vehicle_models.pkl');fit=np.arange(len(exp.rows));base=exp.nested_teachers(fit);inner=np.array([int(c.digest(('v94-inner:'+h).encode())[:8],16)%3 for h in exp.hashes]);confidence=None
    for j in range(3):
        selected=np.flatnonzero(inner==j);_,q=options(exp,[base[i] for i in selected],selected,fit[inner!=j])
        if confidence is None:confidence=np.empty((len(fit),q.shape[1]),dtype='f4')
        confidence[selected]=q
    x=np.c_[features(exp,fit,fit,base,model['representation']),confidence,model['svd'].transform(exp.text)].astype('f4')
    data=dict(signature=signature,x=x,base=base,ids=[r['id'] for r in exp.rows])
    with path.open('wb') as f:pickle.dump(data,f)
    return data


def test_inputs(exp):
    path=CACHE/'v112_test_inputs.pkl';signature=fingerprint()
    if path.exists():
        data=load(path);assert data['signature']==signature;return data
    model=load(ROOT/'checkpoints/candidate_v104/vehicle_models.pkl');source=ROOT/'submission_v85_cumulative_best_experimental.zip';assert hashlib.sha256(source.read_bytes()).hexdigest()=='21f94adc47da58b163d92c2ced0198b969770facdb9f624ad0e346394e58ca94'
    with zipfile.ZipFile(source) as z:anchor={r['episode_id']:r['actions'] for r in json.loads(z.read('test.json'))['episodes']}
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);ids=sorted(set(anchor)-walking);assert len(ids)==6815
    source_model=load(ROOT/'.cache/v54_highres_vehicle.pkl');ref=source_model['old'];text=ref['text_reference'];photo=ref['picture_reference'];high=source_model['highres_reference']
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_test.npz') as z:hashes=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()));vectors=dict(zip(z['hashes'].tolist(),z['vectors']))
    wanted=set(ids);instructions={}
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256((ROOT/'.cache/vehicle_visual_kernel_auto.pkl').read_bytes()).hexdigest();out=[]
    for begin in range(0,len(ids),128):
        group=ids[begin:begin+128];qt=exp.stage1['vectorizer'].transform(instructions[rid] for rid in group);picture=np.stack([np.load(folder/(hashes[rid]+'.npy'),allow_pickle=False) for rid in group]);hi=np.stack([vectors[hashes[rid]] for rid in group]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True));kernel=(qt@text.T).toarray()+16*(picture@photo.T).astype('f8')+4*(hi@high.T).astype('f8');base=[np.asarray(anchor[rid]) for rid in group]
        _,confidence=query_options(base,kernel,np.arange(len(exp.rows)),[r['actions'] for r in exp.rows],exp.truth,[instructions[rid] for rid in group]);context=query_context(kernel,model['representation']);x=np.c_[query_geometry(context,base),confidence,model['svd'].transform(qt)].astype('f4');out.append(x)
        if begin%2048==0:print('Stable vehicle query features',begin,'/',len(ids),flush=True)
    data=dict(signature=signature,x=np.concatenate(out),base=[np.asarray(anchor[rid]) for rid in ids],ids=ids,hashes=[hashes[rid] for rid in ids]);assert data['x'].shape==(6815,320)
    with path.open('wb') as f:pickle.dump(data,f)
    return data
