"""Test route timing refinements against confirmed V116 vehicle policy."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import interval

def main():
 start=time.monotonic()
 with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
 with (CACHE/'v110_depth_vehicle.pkl').open('rb') as f:base=pickle.load(f)['public_actions']
 ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);powers=[.8,.9,.95,1.,1.05,1.1,1.2];policies=[[transform(a,time_power=p) for a in base] for p in powers];scores=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for p,actions in zip(powers,policies):
   score=float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8))));scores.append(score);print('Timing',p,score,flush=True)
  best=int(np.argmax(scores));candidate=policies[best]
  before=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
  after=np.array(list(pool.map(official,[(candidate[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
 delta=after-before;ci=interval(delta,dev['groups'][dev['audit']]);accept=bool(powers[best]!=1 and delta.mean()>0 and ci[0]>0)
 result=dict(parent='v116',baseline=float(before.mean()),candidate=float(after.mean()),vehicle_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*6815/15303,ci95=ci,power=powers[best],tuning=scores,accepted=accept,seconds=round(time.monotonic()-start),scope='Tune-only choice on exact paired public vehicle audit against V116; public data repeatedly reused, hidden leaderboard unknown.')
 (ROOT/'reports/v117_vehicle_timing.json').write_text(json.dumps(result,indent=2))
 with (CACHE/'v117_vehicle_timing.pkl').open('wb') as f:pickle.dump(dict(report=result,public_actions=candidate if accept else base),f)
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
