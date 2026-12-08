"""Direct multi-output route prediction from independent released walking data."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from tools.cumulative_routes import ROOT,CACHE,load,baseline
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_v58_multimodal_routes import blend,Routes,pack,tensor_pack
from tools.probe_cumulative_selection import proxy,official


def encode(a):
 p=c.resampled(a,9);r=max(.1,float(np.linalg.norm(p[:,:2],axis=1).max()));return np.r_[(p[1:]/[r,r,np.pi]).ravel(),np.log(r),np.log(len(a))]

def decode(value):
 p=np.pad(value[:-2].reshape(8,3),((1,0),(0,0)));p[:,:2]*=np.exp(np.clip(value[-2],np.log(.1),np.log(40)));p[:,2]*=np.pi;n=int(np.clip(np.rint(np.exp(np.clip(value[-1],0,np.log(64)))),1,64));return c.decode(p,n)

def main():
 import torch;torch.set_num_threads(2);start=time.monotonic();allrows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');dev=load();n=dev['ntrain'];public=dev['rows'][n:];baseline=baseline_fn(dev)[n:];lookup={r['id']:i for i,r in enumerate(allrows)};qi=np.array([lookup[r['id']] for r in public])
 with np.load(ROOT/'.cache/v37_all_seen_base.npz') as z:assert z['ids'].tolist()==[r['id'] for r in allrows];raw=np.c_[z['navigation'],z['language'],z['lexical']].astype('f4');hashes=z['hashes']
 with np.load(ROOT/'.cache/omnivla_all_seen_grounding_inputs.npz') as z:assert z['ids'].tolist()==[r['id'] for r in allrows];raw=np.c_[raw,z['features'].astype('f4')]
 with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:
  ids={rid:i for i,rid in enumerate(z['ids'].tolist())};photos=z['vectors'][z['indices'][[ids[r['id']] for r in allrows]]].astype('f4')
 with (CACHE/'v119_seen_extent.pkl').open('rb') as f:feature=pickle.load(f)
 x=np.c_[feature['projection'].transform(np.clip(feature['scale'].transform(raw),-8,8)),feature['photo_projection'].transform(photos)].astype('f4');excluded=set(hashes[qi]);excluded_groups={r['group'] for r in public};fit=np.array([i for i,r in enumerate(allrows) if hashes[i] not in excluded and r['group'] not in excluded_groups]);cal=np.array([int(c.digest(('v119-cal:'+h).encode())[:8],16)%5==0 for h in hashes[fit]]);tr=fit[~cal];ca=fit[cal]
 y=np.stack([encode(r['actions']) for r in allrows]);refs=tensor_pack(pack(Routes([allrows[i]['actions'] for i in ca])),'cpu');attempts=[]
 for name,model in [('trees16',ExtraTreesRegressor(n_estimators=160,min_samples_leaf=16,max_features=.7,n_jobs=2,random_state=12511)),('trees40',ExtraTreesRegressor(n_estimators=160,min_samples_leaf=40,max_features=.7,n_jobs=2,random_state=12511)),('forest20',RandomForestRegressor(n_estimators=120,min_samples_leaf=20,max_features=.7,n_jobs=2,random_state=12511))]:
  model.fit(x[tr],y[tr]);pred=model.predict(x[ca]);actions=[decode(v) for v in pred];quality=float(proxy(actions,refs).mean());attempts.append(dict(name=name,model=model,calibration_proxy_score=quality));print('Seen route predictor',name,'calibration',quality,'seconds',round(time.monotonic()-start),flush=True)
 best=max(attempts,key=lambda a:a['calibration_proxy_score']);pred=best['model'].predict(x[qi]);proposal=[decode(v) for v in pred];strengths=[0.,.1,.25,.5,1.];policies=[baseline]+[[blend(a,c.resampled(b,33),len(b),w) for a,b in zip(baseline,proposal)] for w in strengths[1:]];masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for w,actions in zip(strengths,policies):
   value=float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8))));tuning.append(value);print('Seen route blend',w,value,flush=True)
  k=int(np.argmax(tuning));k=k if tuning[k]>tuning[0]+1e-5 else 0
  before=np.array(list(pool.map(official,[(baseline[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(policies[k][i],public[i]['actions']) for i in ai],chunksize=8)))
 delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(k>0 and delta.mean()>1e-5 and ci[0]>0)
 report=dict(parent='v121',fit_rows=len(tr),calibration_rows=len(ca),selected={k:v for k,v in best.items() if k!='model'},attempts=[{k:v for k,v in a.items() if k!='model'} for a in attempts],strength=strengths[k],baseline_walking=float(before.mean()),candidate=float(after.mean()),walking_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*8488/15303,ci95=ci,tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),scope='Independent extra released seen walking trajectories, all public image hashes and groups excluded. Multi-output normalized full-route predictor; disjoint calibration selects model, public tuning selects blend; exact reused public audit. No private labels; V121 vehicle retained.')
 (ROOT/'reports/v125_seen_route_predictor.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v125_seen_route_predictor.pkl').open('wb') as f:pickle.dump(dict(report=report,model=best['model'],public_actions=policies[k] if accepted else baseline),f)
 print(json.dumps({k:v for k,v in report.items() if k not in ['attempts','tuning']},indent=2),flush=True)

baseline_fn=baseline
if __name__=='__main__':main()
