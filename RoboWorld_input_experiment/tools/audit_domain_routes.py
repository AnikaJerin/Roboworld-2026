"""Freeze first experiment's policies and audit every remaining validation route group."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import pickle,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from spatialforge_v14.fresh_routes import records_from_metadata,digest,score
import vendor.worldnav_metrics as metrics
from tools.measure_domain_routes import variants,TAG
ROOT=Path(__file__).resolve().parents[1]

def evaluate(task):
 row,value,chosen=task;p=variants(value)
 return score(p['learned_s1.0_h1.0'],row['actions'],metrics),score(p[chosen],row['actions'],metrics)

def main():
 started=time.monotonic()
 with open('/tmp/domain_route_bundle.pkl','rb') as f:vectorizer,model,gv,gate,policies,global_policy=pickle.load(f)
 results={};details=[];rng=np.random.default_rng(9125)
 for split in ['seen','unseen']:
  rows=records_from_metadata('/tmp/validation_'+split+'.pt','validation_'+split)
  excluded=set(sorted({r['group'] for r in rows},key=lambda g:digest((TAG+g).encode()))[:256])
  rows=[r for r in rows if r['group'] not in excluded]
  x=vectorizer.transform(r['instruction'] for r in rows);values=model.predict(x)
  probability=gate.predict_proba(gv.transform(r['instruction'] for r in rows))[:,1]
  selected=[policies['unseen' if p>=.5 else 'seen'] for p in probability]
  with ProcessPoolExecutor(max_workers=4) as pool:scores=np.array(list(pool.map(evaluate,zip(rows,values,selected),chunksize=16)))
  groups=sorted({r['group'] for r in rows});bygroup={g:[] for g in groups}
  for r,v,p in zip(rows,scores,probability):
   bygroup[r['group']].append(v);details.append(dict(split=split,id=r['id'],group=r['group'],baseline=float(v[0]),calibrated=float(v[1]),probability=float(p)))
  group_scores=np.array([np.mean(bygroup[g],axis=0) for g in groups]);diff=group_scores[:,1]-group_scores[:,0]
  boot=rng.choice(diff,(3000,len(diff)),replace=True).mean(1);ci=np.quantile(boot,[.025,.975])
  results[split]=dict(episodes=len(rows),groups=len(groups),baseline=float(scores[:,0].mean()),calibrated=float(scores[:,1].mean()),gain_ci95=ci.tolist(),domain_classifier_accuracy=float(np.mean((probability>=.5)==(split=='unseen'))))
  print(split,results[split],flush=True)
 report=dict(type='Frozen policy audit on all route groups outside the first experiment',selected_policies=policies,scores=results,seconds=time.monotonic()-started,paired_with_v9=False,limitations='Public validation, repeatedly inspected in earlier work. Excludes all tuning and confirmation route groups from the current experiment. Grouping by physical route does not prove image-disjointness between different routes. No hidden-test or top-five claim.')
 (ROOT/'reports/domain_route_audit.json').write_text(json.dumps(report,indent=2));(ROOT/'reports/domain_route_audit_rows.json').write_text(json.dumps(details))
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
