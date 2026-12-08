"""Check whether retained image-disjoint vehicle critic deserves further weight."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v109_vehicle_action_critic import add_geometry,decide
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official

def get(name):
 with (CACHE/name).open('rb') as f:return pickle.load(f)

def main():
 start=time.monotonic();dev=get('vehicle_development.pkl');previous=get('v121_vehicle_calibration.pkl');assert any(s['accepted'] for s in previous['report']['stages']);base=previous['public_actions'];proposed=[None]*len(base)
 for k in range(3):
  ctx=get('v98_context_%d.pkl'%k);model=get('v109_model_%d.pkl'%k);choice=decide(model,add_geometry(ctx['q'],ctx['querybase']))
  for i,a,which in zip(np.flatnonzero(ctx['mask']),ctx['querybase'],choice):proposed[i]=None if which==0 else transform_action(a,VARIANTS[int(which)])
 strengths=[0.,.125,.25,.5,1.];policies=[base]+[[a if b is None else blend(a,c.resampled(b,33),len(b),w) for a,b in zip(base,proposed)] for w in strengths[1:]];ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for w,actions in zip(strengths,policies):
   value=float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8))));tuning.append(value);print('Retained critic additional weight',w,value,flush=True)
  choice=int(np.argmax(tuning));choice=choice if tuning[choice]>tuning[0]+1e-5 else 0
  before=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(policies[choice][i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
 delta=after-before;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(choice>0 and delta.mean()>1e-5 and ci[0]>0)
 report=dict(parent='v121',baseline=float(before.mean()),candidate=float(after.mean()),vehicle_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*6815/15303,ci95=ci,strength=strengths[choice],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),scope='Reapplies the earlier image-disjoint action critic as an incremental correction against already-stacked V121. Tuning-only weight selection, paired exact reused public audit. Leaderboard gain unknown.')
 (ROOT/'reports/v126_repeated_trust.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v126_repeated_trust.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=policies[choice] if accepted else base),f)
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
