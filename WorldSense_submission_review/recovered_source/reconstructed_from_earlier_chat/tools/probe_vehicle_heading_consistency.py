"""Couple corrected route geometry to facing direction, selected only on tuning."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,baseline_data,predict_kernel,apply_option,OPTIONS,interval

WEIGHTS=[0.,.25,.5,1.]
def tangent(p):
    d=np.diff(p[:,:2],axis=0);angle=np.unwrap(np.arctan2(d[:,1],d[:,0]));return np.r_[angle[0],angle]
def couple(old,new,w):
    if w==0:return new
    p=c.integrate(old);q=c.integrate(new);change=np.arctan2(np.sin(tangent(q)-tangent(p)),np.cos(tangent(q)-tangent(p)));change[0]=0
    q[:,2]+=w*change;return c.decode(q,len(new))
def evaluate(task):
    row,old,new=task;return [c.score(couple(old,new,w),row['actions'],metrics) for w in WEIGHTS]
def main():
    with (ROOT/'.cache/vehicle_visual_kernel_auto.pkl').open('rb') as f:ck=pickle.load(f)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:pic=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    representation,image_weight,alpha,option=ck['selection'];held=np.flatnonzero(data['tune']|data['audit']);features=[]
    for i in held:
        h=mapping[rows[i]['id']];parts=[*pic[h],nav[h]];features.append(np.concatenate([p.astype('f4')/np.linalg.norm(p.astype('f4')) for p in parts])/np.sqrt(3))
    picture=np.array(features,dtype='f4');photo=picture@ck['picture_reference'].T
    kernel=(data['x'][held]@ck['text_reference'].T).toarray()+image_weight**2*photo.astype('f8')+.25*(data['points'][held]@ck['prior_reference'].T);prediction=predict_kernel(ck['model'],kernel);support=np.clip((photo.max(1)-ck['support_threshold']+.05)/.05,0,1)
    new=[apply_option(data['base'][i],d,OPTIONS[option],s) if data['probability'][i]>=.5 else data['base'][i] for i,d,s in zip(held,prediction,support)]
    tune=data['tune'][held];audit=data['audit'][held]
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],a) for i,a in zip(held,new)],chunksize=8)))
    choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([rows[i]['group'] for i in held])[audit]),weight=WEIGHTS[choice],tuning=scores[tune].mean(0).tolist(),scope='Facing follows the change in route tangent, preserving prior body-path offset. Exact currently deployed vehicle comparator; selected only on tuning. Public audit reused; hidden gain unknown.')
    assert abs(report['baseline']-65.03679811588813)<.001
    c.atomic_json(ROOT/'reports/vehicle_heading_consistency.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
