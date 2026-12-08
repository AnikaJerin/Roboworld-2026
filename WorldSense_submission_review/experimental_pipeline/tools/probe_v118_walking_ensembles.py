"""Compare complementary archived full-route walking predictions against V116."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE,load,baseline
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official

def main():
 start=time.monotonic();data=load();n=data['ntrain'];base=baseline(data)[n:];rows=data['rows'][n:]
 with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchor=pickle.load(f)['base']
 files=['v58_multimodal_public_seed5811','v60_metric_routes_public_seed6011','v60_metric_routes_public_seed6021','v61_joint_language_public','v63_full_decoder_routes_public_seed6311','v65_joint_patch_routes_public','v71_grounded_official_risk_public','v79_cumulative_grounding_public','v101_spatial_adapter_public']
 options=[dict(name='baseline',weight=0.)];policies=[base];excluded={}
 for family in files:
  with np.load(ROOT/'.cache'/f'{family}.npz') as z:
   if not all(k in z for k in ['paths','counts']):excluded[family]=z.files;continue
   p=z['paths'];counts=z['counts']
  if len(p)!=len(base) or p.ndim!=3:excluded[family]=list(p.shape);continue
  predicted=[blend(a,b,int(k),1.) for a,b,k in zip(anchor,p,counts)]
  for w in [.1,.25,.5]:
   options.append(dict(name=family,weight=w));policies.append([blend(a,c.resampled(b,33),len(b),w) for a,b in zip(base,predicted)])
 masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for option,actions in zip(options,policies):
   score=float(np.mean(list(pool.map(official,[(actions[i],rows[i]['actions']) for i in ti],chunksize=8))));tuning.append(score);print(option,score,flush=True)
  chosen=int(np.argmax(tuning));chosen=chosen if tuning[chosen]>tuning[0]+1e-5 else 0;before=np.array(list(pool.map(official,[(base[i],rows[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(policies[chosen][i],rows[i]['actions']) for i in ai],chunksize=8)))
 delta=after-before;ci=interval(delta,np.array([r['group'] for r in rows])[ai]);accepted=bool(chosen>0 and delta.mean()>1e-5 and ci[0]>0)
 report=dict(parent='v116',baseline_walking=float(before.mean()),candidate=float(after.mean()),additional_walking_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*8488/15303,ci95=ci,selected=options[chosen],tuning=tuning,options=options,excluded=excluded,accepted=accepted,seconds=round(time.monotonic()-start),scope='Archived complementary walking candidates, tuning-only selection and exact paired reused public audit against V116; multiple candidate search and public reuse make validation optimistic. Hidden score unknown.')
 (ROOT/'reports/v118_walking_ensembles.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v118_walking_ensembles.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=policies[chosen] if accepted else base),f)
 print(json.dumps({k:v for k,v in report.items() if k not in ['options','tuning']},indent=2),flush=True)
if __name__=='__main__':main()
