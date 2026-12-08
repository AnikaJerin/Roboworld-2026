"""Sequential bounded physical calibrations against confirmed V116."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import interval

def main():
 start=time.monotonic()
 with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
 with (CACHE/'v110_depth_vehicle.pkl').open('rb') as f:current=pickle.load(f)['public_actions']
 ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);ledger=[]
 for parameter,values,identity in [('xy',[.96,.98,1.,1.02,1.04],1.),('yaw',[.8,.9,1.,1.1,1.2],1.),('tangent',[-.2,-.1,0.,.1,.2],0.)]:
  policies=[current if value==identity else [transform(a,**{parameter:value}) for a in current] for value in values];scores=[]
  with ProcessPoolExecutor(max_workers=2) as pool:
   for value,actions in zip(values,policies):
    score=float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8))));scores.append(score);print('Vehicle',parameter,value,score,flush=True)
   chosen=int(np.argmax(scores));baseindex=values.index(identity);chosen=chosen if scores[chosen]>scores[baseindex]+1e-5 else baseindex
   before=np.array(list(pool.map(official,[(current[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(policies[chosen][i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
  delta=after-before;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(chosen!=baseindex and delta.mean()>1e-5 and ci[0]>0)
  result=dict(parameter=parameter,value=values[chosen],baseline=float(before.mean()),candidate=float(after.mean()),vehicle_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*6815/15303,ci95=ci,tuning=scores,values=values,accepted=accepted);ledger.append(result)
  if accepted:current=policies[chosen]
  report=dict(parent='v116',stages=ledger,seconds=round(time.monotonic()-start),scope='Tuning chooses each successive bounded calibration, exact paired public audit checks the change against the latest retained policy; public data reused repeatedly. Hidden leaderboard unknown.')
  (ROOT/'reports/v121_vehicle_calibration.json').write_text(json.dumps(report,indent=2))
  with (CACHE/'v121_vehicle_calibration.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=current),f)
  print(json.dumps(result),flush=True)
if __name__=='__main__':main()
