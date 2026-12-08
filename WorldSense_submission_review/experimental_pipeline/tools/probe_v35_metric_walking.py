"""Expanded walking adaptation with whole-route utility rather than mean poses."""
import argparse,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,fit_kernel,predict_kernel,interval
from tools.prepare_navigation_route_utilities import pack,tensor_pack,utility
from tools.worldnav_metric_decision import Routes
from tools.export_v18_walking_heading import apply_route_blend

def prepare():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');physical={}
    for r in rows:physical.setdefault(r['group'],r)
    physical=list(physical.values());book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy();pred=tensor_pack(pack(Routes([c.decode(p,int(n)) for p,n in zip(paths,counts)])),device);ref=pack(Routes([r['actions'] for r in physical]));values=[];started=time.monotonic()
    for begin in range(0,len(physical),32):
        end=min(begin+32,len(physical));values.append(utility(pred,tensor_pack({k:v[begin:end] for k,v in ref.items()},device)).cpu().numpy())
        if begin%512==0:print('Expanded whole-route utilities',end,'/',len(physical),'seconds',round(time.monotonic()-started),flush=True)
    np.savez_compressed(ROOT/'.cache/v35_seen_metric_labels.npz',groups=[r['group'] for r in physical],labels=np.concatenate(values));print('Whole-route labels complete',flush=True)

def score(task):
    row,base,path,count=task
    return [c.score(apply_route_blend(base,path,count,w),row['actions'],metrics) if w else c.score(base,row['actions'],metrics) for w in [0.,.25,.5,1.]]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:return prepare()
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());public=prior['rows'];lookup={r['id']:i for i,r in enumerate(rows)};qi=np.array([lookup[r['id']] for r in public]);started=time.monotonic()
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)
    assert base['ids']==[r['id'] for r in public];actions=base['base']
    with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:
        ids=z['ids'].tolist();hm=dict(zip(ids,z['hashes'].tolist()));raw=z['vectors'];photo=raw[z['indices']].astype('f4');reorder={rid:i for i,rid in enumerate(ids)};photo=photo[[reorder[r['id']] for r in rows]];hashes=np.array([hm[r['id']] for r in rows])
    photo/=np.maximum(1e-8,np.linalg.norm(photo,axis=1,keepdims=True));excluded=set(hashes[qi]);qgroups={r['group'] for r in public};fit=np.array([i for i,r in enumerate(rows) if hashes[i] not in excluded and r['group'] not in qgroups])
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    text=pre['vectorizer'].transform(r['instruction'] for r in rows);tk=(text[fit]@text[fit].T).toarray();qk=(text[qi]@text[fit].T).toarray();ik=(photo[fit]@photo[fit].T).astype('f8');iq=(photo[qi]@photo[fit].T).astype('f8')
    with np.load(ROOT/'.cache/v35_seen_metric_labels.npz') as z:labels=dict(zip(z['groups'].tolist(),z['labels']))
    y=np.stack([labels[rows[i]['group']] for i in fit]);y-=y.mean(1,keepdims=True)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy();tune=np.array(prior['tune']);audit=np.array(prior['audit']);best=-np.inf;tuning=[];chosen=None;weights=None
    with ProcessPoolExecutor(max_workers=3) as pool:
        for interaction,alpha in [(False,30.),(True,30.),(True,3.)]:
            kernel=tk*(1+16*ik) if interaction else tk+16*ik;query=qk*(1+16*iq) if interaction else qk+16*iq
            model=fit_kernel(kernel,y,alpha);pred=predict_kernel(model,query);choice=pred.argmax(1)
            scores=np.array(list(pool.map(score,[(public[i],actions[i],paths[choice[i]],counts[choice[i]]) for i in np.flatnonzero(tune)],chunksize=8)));means=scores.mean(0);option=int(means.argmax());item=dict(interaction=interaction,alpha=alpha,tuning=means.tolist(),weight=[0.,.25,.5,1.][option]);tuning.append(item);print('Metric walking',item,'seconds',round(time.monotonic()-started),flush=True)
            if means[option]>best:best=float(means[option]);chosen=(interaction,alpha,option);weights=dict(model=model,text_reference=text[fit],picture_reference=photo[fit],fit_ids=[rows[i]['id'] for i in fit],prediction=pred)
        choice=weights['prediction'].argmax(1);scores=np.array(list(pool.map(score,[(public[i],actions[i],paths[choice[i]],counts[choice[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    gain=scores[:,chosen[2]]-scores[:,0];report=dict(baseline_v21=float(scores[:,0].mean()),candidate=float(scores[:,chosen[2]].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),selection=chosen,weight=[0.,.25,.5,1.][chosen[2]],fit_queries=len(fit),fit_physical_images=len(set(hashes[fit])),tuning=tuning,scope='Expected whole-route utility on additional released walking labels, excluding every original public group/image. Utility learning avoids averaging incompatible route shapes. Tuning selects kernel/blend; final paired official audit reuses historical public data. No hidden performance guarantee.')
    c.atomic_json(ROOT/'reports/v35_metric_walking.json',report)
    with (ROOT/'.cache/v35_metric_walking.pkl').open('wb') as f:pickle.dump(dict(**weights,report=report),f)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
