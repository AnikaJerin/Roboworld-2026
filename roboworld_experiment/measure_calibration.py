"""Select calibration on original tuning groups; freeze and audit baseline vs v2."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,pickle,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import spatialforge_v14.fresh_routes as core
import vendor.worldnav_metrics as metrics
ROOT=Path(__file__).resolve().parent
exec((ROOT/'spatialforge_v14/measured_domain.py').read_text(),core.__dict__)
exec((ROOT/'spatialforge_v14/calibration_v2.py').read_text(),core.__dict__)

def tune_task(task):
 row,value,domain=task
 return {name:core.score(core.apply_calibration(value,cfg),row['actions'],metrics) for name,cfg in core.calibration_policies(domain).items()}

def audit_task(task):
 row,value,p,configs,policies=task;domain='unseen' if p>=.5 else 'seen'
 a=core.fast_policy(value,policies[domain]);b=core.apply_calibration(value,configs[domain])
 return core.score(a,row['actions'],metrics),core.score(b,row['actions'],metrics)

def main():
 started=time.monotonic()
 import joblib
 bundle=joblib.load(next((ROOT/'predecessor').glob('*.joblib')))
 vec,model,gv,gate,policies=bundle['vectorizer'],bundle['model'],bundle['gate_vectorizer'],bundle['gate'],bundle['policies']
 data={};chosen={};configs={};tuning_scores={};tune_groups={};confirmation_groups={}
 for split in ['seen','unseen']:
  rows=core.records_from_metadata(str(ROOT/'metadata'/('validation_'+split+'.pt')),'validation_'+split)
  groups=sorted({r['group'] for r in rows},key=lambda g:core.digest((core.MEASURED_TAG+g).encode()))[:256]
  tune_groups[split]=set(groups[:128]);confirmation_groups[split]=set(groups[128:])
  values=model.predict(vec.transform(r['instruction'] for r in rows));prob=gate.predict_proba(gv.transform(r['instruction'] for r in rows))[:,1]
  indices=[i for i,r in enumerate(rows) if r['group'] in tune_groups[split]]
  with ProcessPoolExecutor(max_workers=4) as pool:scores=list(pool.map(tune_task,[(rows[i],values[i],split) for i in indices],chunksize=8))
  tuning_scores[split]={name:float(np.mean([v[name] for v in scores])) for name in scores[0]}
  chosen[split]=max(tuning_scores[split],key=tuning_scores[split].get);configs[split]=core.calibration_policies(split)[chosen[split]]
  data[split]=(rows,values,prob)
  print('Selected on tuning only',split,chosen[split],tuning_scores[split][chosen[split]],'seconds',round(time.monotonic()-started,1),flush=True)
 # Freeze policy artifact before any confirmation or remaining-route audit scores.
 frozen=dict(version=core.CALIBRATION_V2_TAG,chosen=chosen,configs=configs,tuning_scores=tuning_scores,source_baseline_test_score=46.019226)
 core.atomic_json(ROOT/'reports/calibration_v2_frozen.json',frozen)
 report=dict(version=core.CALIBRATION_V2_TAG,baseline_test_score=46.019226,chosen=chosen,configs=configs,splits={},limitations='Exploratory repeatedly inspected public validation. Select only on original 128 tuning route groups per domain. Confirmation and remainder audit were already inspected for baseline in prior experiments. No new hidden-test score has been observed.')
 rng=np.random.default_rng(225)
 for split,(rows,values,prob) in data.items():
  use=[i for i,r in enumerate(rows) if r['group'] not in tune_groups[split]]
  with ProcessPoolExecutor(max_workers=4) as pool:scores=list(pool.map(audit_task,[(rows[i],values[i],prob[i],configs,policies) for i in use],chunksize=16))
  result={}
  for fold in ['confirmation','remaining_audit']:
   selected=[(rows[i],s) for i,s in zip(use,scores) if (rows[i]['group'] in confirmation_groups[split])==(fold=='confirmation')]
   groups=sorted({r['group'] for r,_ in selected});bygroup={g:[] for g in groups}
   for row,value in selected:bygroup[row['group']].append(value)
   grouped=np.array([np.mean(bygroup[g],axis=0) for g in groups]);differences=grouped[:,1]-grouped[:,0]
   bootstrap=rng.choice(differences,(3000,len(differences)),replace=True).mean(1)
   scores_array=np.array([v for _,v in selected])
   result[fold]=dict(episodes=len(selected),groups=len(groups),baseline=float(scores_array[:,0].mean()),candidate=float(scores_array[:,1].mean()),gain_ci95=np.quantile(bootstrap,[.025,.975]).tolist())
  report['splits'][split]=result
  print(split,json.dumps(result),'seconds',round(time.monotonic()-started,1),flush=True)
 report['seconds']=time.monotonic()-started
 report['supported_upgrade']=all(report['splits'][s]['remaining_audit']['candidate']>=report['splits'][s]['remaining_audit']['baseline']-.1 for s in ['seen','unseen']) and any(report['splits'][s]['remaining_audit']['gain_ci95'][0]>.5 for s in ['seen','unseen'])
 core.atomic_json(ROOT/'reports/calibration_v2_measurement.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
