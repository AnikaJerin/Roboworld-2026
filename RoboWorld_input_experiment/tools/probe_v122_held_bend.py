"""Learn conditional end-direction corrections from all actor-held trajectories."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.prepare_mobileclip_navigation import selected_rows
from tools.probe_v107_held_walking_critic import make_features
from tools.probe_v58_multimodal_routes import decode,blend,Routes,pack,tensor_pack
from tools.probe_v95_weighted_extent import radius
from tools.probe_v96_weighted_bend import endpoint_angle,wrap,bend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import proxy,official

def main():
 torch.set_num_threads(2);start=time.monotonic();train,public=selected_rows(0);n=len(train);rows=train+public
 with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=np.array(z['hashes'].tolist())
 held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);cal=np.array([int(c.digest(('v107-cal:'+h).encode())[:8],16)%5==0 for h in hashes[:n]])&held;fi=np.flatnonzero(held&~cal);ci=np.flatnonzero(cal);qi=np.arange(n,len(rows));ix=np.r_[fi,ci,qi];nf=len(fi);nc=len(ci)
 raw=np.load(ROOT/'.cache/v105_critic/features.npy',mmap_mode='r');paths=np.load(ROOT/'.cache/v106_critic/paths.npy',mmap_mode='r');logits=np.load(ROOT/'.cache/v105_critic/logits.npy',mmap_mode='r')
 with (CACHE/'v107_held_walking_critic.pkl').open('rb') as f:context=pickle.load(f)
 x=make_features(np.asarray(raw[ix],dtype='f4'),paths[ix],logits[ix],context['scaler'],context['svd']);p,count=decode(np.asarray(paths[ix,0],dtype='f4'));anchor=[c.decode(a,int(k)) for a,k in zip(p,count)];training=anchor[:nf];calbase=anchor[nf:nf+nc]
 prior=np.array([endpoint_angle(a) for a in training]);truth=np.array([endpoint_angle(rows[i]['actions']) for i in fi]);y=wrap(truth-prior).clip(-1.2,1.2);weight=np.array([radius(a)/radius(rows[i]['actions']) for a,i in zip(training,fi)]).clip(.25,4.);refs=tensor_pack(pack(Routes([rows[i]['actions'] for i in ci])),'cpu');base_score=proxy(calbase,refs);groups=np.array([rows[i]['group'] for i in ci]);attempts=[]
 for name,model in [('median7',HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=180,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=15.,learning_rate=.04,random_state=12211)),('median15',HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=180,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=15.,learning_rate=.04,random_state=12211)),('mean',ExtraTreesRegressor(n_estimators=180,max_depth=8,min_samples_leaf=40,max_features=.7,n_jobs=2,random_state=12211))]:
  model.fit(x[:nf],y,sample_weight=weight);p=model.predict(x[nf:nf+nc]).clip(-.4,.4)
  for strength in [.25,.5,1.]:
   a=[bend(z,float(np.clip(strength*delta,-.25,.25))) for z,delta in zip(calbase,p)];delta=proxy(a,refs)-base_score;ci95=interval(delta,groups);attempts.append(dict(name=name,model=model,strength=strength,cal_gain=float(delta.mean()),cal_ci95=ci95))
  print('Held bend',name,'seconds',round(time.monotonic()-start),flush=True)
 valid=[a for a in attempts if a['cal_gain']>1e-5 and a['cal_ci95'][0]>0];selected=max(valid or attempts,key=lambda a:a['cal_gain']);prediction=selected['model'].predict(x[nf+nc:]).clip(-.4,.4)
 with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:parents=pickle.load(f)['base']
 with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:paths0=z['paths'];counts0=z['counts']
 baseline=[blend(a,b,int(k),1.) for a,b,k in zip(parents,paths0,counts0)];candidate=[bend(a,float(np.clip(selected['strength']*delta,-.25,.25))) for a,delta in zip(baseline,prediction)]
 masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit'])
 with ProcessPoolExecutor(max_workers=2) as pool:
  old=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(baseline,public)],chunksize=8)));new=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(candidate,public)],chunksize=8)))
 delta=new-old;ci95=interval(delta[ai],np.array([r['group'] for r in public])[ai]);accepted=bool(valid and delta[ti].mean()>0 and delta[ai].mean()>1e-5 and ci95[0]>0)
 report=dict(parent='v121',fit_rows=nf,calibration_rows=nc,selected={k:v for k,v in selected.items() if k!='model'},attempts=[{k:v for k,v in a.items() if k!='model'} for a in attempts],baseline_walking=float(old[ai].mean()),candidate=float(new[ai].mean()),walking_gain=float(delta[ai].mean()),overall_weighted_gain=float(delta[ai].mean())*8488/15303,ci95=ci95,tuning_gain=float(delta[ti].mean()),accepted=accepted,seconds=round(time.monotonic()-start),scope='Actor-held training routes with image-disjoint calibration; predicts endpoint direction from initial-image, language, frozen actor features. Training-held calibration selects hyperparameters; public tuning and exact reused public audit check result. Confirmed V116 and retained V121 vehicle changes untouched.')
 (ROOT/'reports/v122_held_bend.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v122_held_bend.pkl').open('wb') as f:pickle.dump(dict(report=report,model=selected['model'],public_actions=candidate if accepted else baseline),f)
 print(json.dumps({k:v for k,v in report.items() if k!='attempts'},indent=2),flush=True)
if __name__=='__main__':main()
