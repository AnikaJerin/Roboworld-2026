"""Learn absolute walking extent from additional image-disjoint released seen routes."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from tools.cumulative_routes import ROOT,CACHE,load,baseline
from tools.probe_v95_weighted_extent import radius,scale_route
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official

def main():
 start=time.monotonic();allrows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');dev=load();n=dev['ntrain'];public=dev['rows'][n:];old=baseline(dev)[n:];lookup={r['id']:i for i,r in enumerate(allrows)};qi=np.array([lookup[r['id']] for r in public])
 with np.load(ROOT/'.cache/v37_all_seen_base.npz') as z:assert z['ids'].tolist()==[r['id'] for r in allrows];raw=np.c_[z['navigation'],z['language'],z['lexical']].astype('f4');hashes=z['hashes']
 with np.load(ROOT/'.cache/omnivla_all_seen_grounding_inputs.npz') as z:assert z['ids'].tolist()==[r['id'] for r in allrows];raw=np.c_[raw,z['features'].astype('f4')]
 with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:
  ids={rid:i for i,rid in enumerate(z['ids'].tolist())};photos=z['vectors'][z['indices'][[ids[r['id']] for r in allrows]]].astype('f4')
 excluded=set(hashes[qi]);groups={r['group'] for r in public};fit=np.array([i for i,r in enumerate(allrows) if hashes[i] not in excluded and r['group'] not in groups]);assert len(fit)==9261 and not set(hashes[fit])&excluded
 cal=np.array([int(c.digest(('v119-cal:'+h).encode())[:8],16)%5==0 for h in hashes[fit]]);tr=fit[~cal];ca=fit[cal]
 sc=StandardScaler().fit(raw[tr]);features=np.clip(sc.transform(raw),-8,8);projection=TruncatedSVD(96,n_iter=3,random_state=11911).fit(features[tr]);photo_projection=TruncatedSVD(96,n_iter=3,random_state=11912).fit(photos[tr]);x=np.c_[projection.transform(features),photo_projection.transform(photos)].astype('f4');truth=np.array([radius(r['actions']) for r in allrows]);target=np.log(truth);attempts=[]
 for name,model in [('q35',HistGradientBoostingRegressor(loss='quantile',quantile=.35,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=20.,learning_rate=.04,random_state=11911)),('q50',HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=20.,learning_rate=.04,random_state=11911)),('q65',HistGradientBoostingRegressor(loss='quantile',quantile=.65,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=20.,learning_rate=.04,random_state=11911)),('trees',ExtraTreesRegressor(n_estimators=200,min_samples_leaf=25,max_features=.7,n_jobs=2,random_state=11911))]:
  model.fit(x[tr],target[tr]);pred=model.predict(x[ca]);loss=float(np.mean(abs(np.exp(pred)-truth[ca])/truth[ca]));attempts.append(dict(name=name,model=model,calibration_relative_error=loss));print('Seen extent',name,loss,'seconds',round(time.monotonic()-start),flush=True)
 selected=min(attempts,key=lambda a:a['calibration_relative_error']);predicted=np.exp(selected['model'].predict(x[qi]));strengths=[0.,.125,.25,.5,1.];policies=[old]+[[scale_route(a,np.exp(np.clip(w*np.log(t/radius(a)),-.3,.3))) for a,t in zip(old,predicted)] for w in strengths[1:]]
 masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for w,actions in zip(strengths,policies):
   score=float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8))));tuning.append(score);print('Seen extent strength',w,score,flush=True)
  chosen=int(np.argmax(tuning));chosen=chosen if tuning[chosen]>tuning[0]+1e-5 else 0
  before=np.array(list(pool.map(official,[(old[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(policies[chosen][i],public[i]['actions']) for i in ai],chunksize=8)))
 delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accept=bool(chosen>0 and delta.mean()>1e-5 and ci[0]>0)
 report=dict(parent='v116',fit_rows=len(tr),calibration_rows=len(ca),excluded_query_images=len(excluded),selection={k:v for k,v in selected.items() if k!='model'},candidate_strength=strengths[chosen],baseline_walking=float(before.mean()),candidate=float(after.mean()),additional_walking_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*8488/15303,ci95=ci,tuning=tuning,accepted=accept,seconds=round(time.monotonic()-start),scope='Additional released seen walking routes; excludes all original public query images and groups. Model calibrated on separately held fit images, strength chosen on public tuning; exact paired audit repeatedly reused, hidden leaderboard unknown.')
 (ROOT/'reports/v119_seen_extent.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v119_seen_extent.pkl').open('wb') as f:pickle.dump(dict(report=report,model=selected['model'],scale=sc,projection=projection,photo_projection=photo_projection,public_actions=policies[chosen] if accept else old),f)
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
