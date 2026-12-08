"""Learn image-inferred domain-specific walking scale from actor-held routes."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from tools.cumulative_routes import ROOT,CACHE,load,baseline,calibration_fit
from tools.probe_source_specific_experts import source
from tools.probe_v95_weighted_extent import scale_route
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import interval

def main():
 torch.set_num_threads(2);start=time.monotonic();d=load();n=d['ntrain'];old=baseline(d);hashes=np.asarray(d['hashes'][:n]);train=calibration_fit(hashes);cal=~train;rows=d['rows'];classes=np.array([source(r['id']) for r in rows[:n]]);assert len(set(classes[train]))>=3
 x=np.asarray(d['query'],dtype='f4');scaler=StandardScaler().fit(x[:n][train]);scaled=np.clip(scaler.transform(x),-8,8);svd=TruncatedSVD(96,n_iter=3,random_state=12011).fit(scaled[:n][train]);x=svd.transform(scaled)
 clf=LogisticRegression(C=.05,max_iter=500).fit(x[:n][train],classes[train]);prob=clf.predict_proba(x);pred=clf.classes_[prob.argmax(1)];print('Image-held source classification',float(np.mean(pred[:n][cal]==classes[cal])),flush=True)
 refs=tensor_pack(pack(Routes([r['actions'] for r in rows[:n]])),'cpu');scales=[.8,.9,.95,1.,1.05,1.1,1.2];utilities=np.stack([proxy([scale_route(a,v) for a in old[:n]],refs) for v in scales],1);dom=[]
 for name in clf.classes_:
  sel=train&(classes==name);best=int(np.argmax(utilities[sel].mean(0))) if sel.sum() else 3;dom.append(scales[best]);print('Training domain',name,int(sel.sum()),'factor',scales[best],flush=True)
 factors=prob@np.asarray(dom);oldscore=utilities[:,3];candidates=[]
 for weight in [0.,.25,.5,1.]:
  actions=[a if weight==0 else scale_route(a,np.exp(weight*np.log(f))) for a,f in zip(old,factors)];delta=proxy(actions[:n],refs)-oldscore;confidence=interval(delta[cal],np.array([r['group'] for r in rows[:n]])[cal]);candidates.append(dict(weight=weight,calibration_gain=float(delta[cal].mean()),calibration_ci95=confidence,actions=actions))
 chosen=max(candidates,key=lambda z:z['calibration_gain']);weight=chosen['weight'];valid=weight>0 and chosen['calibration_ci95'][0]>0
 masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);pub=rows[n:]
 with ProcessPoolExecutor(max_workers=2) as pool:
  before=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(old[n:],pub)],chunksize=8)));after=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(chosen['actions'][n:],pub)],chunksize=8)))
 delta=after-before;ci=interval(delta[ai],np.array([r['group'] for r in pub])[ai]);accepted=bool(valid and delta[ti].mean()>0 and delta[ai].mean()>1e-5 and ci[0]>0)
 report=dict(parent='v116',domain_values=dict(zip(clf.classes_.tolist(),dom)),classification_accuracy=float(np.mean(pred[:n][cal]==classes[cal])),selection={k:v for k,v in chosen.items() if k!='actions'},baseline_walking=float(before[ai].mean()),candidate=float(after[ai].mean()),additional_walking_gain=float(delta[ai].mean()),overall_weighted_gain=float(delta[ai].mean())*8488/15303,ci95=ci,tuning_gain=float(delta[ti].mean()),accepted=accepted,seconds=round(time.monotonic()-start),scope='Learns scale per source from original actor-held training images; input-feature classifier predicts source, no test identifiers or target labels used. Disjoint actor-held calibration picks strength; reused public tuning/audit check sequential gain. Hidden score unknown.')
 (ROOT/'reports/v120_domain_walking.json').write_text(json.dumps(report,indent=2));
 with (CACHE/'v120_domain_walking.pkl').open('wb') as f:pickle.dump(dict(report=report,classifier=clf,scale=scaler,svd=svd,public_actions=chosen['actions'][n:] if accepted else old[n:]),f)
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
