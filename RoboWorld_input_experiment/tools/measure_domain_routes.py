"""Actual paired official-metric measurement of fast text/domain-calibrated routes.
All domain gate fitting and policy selection use tuning route groups only.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor
import json,time,sys,pickle
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge,LogisticRegression
from spatialforge_v14.fresh_routes import records_from_metadata,integrate,resampled,decode,capped,score,digest
import vendor.worldnav_metrics as metrics
ROOT=Path(__file__).resolve().parents[1]
TAG='domain-probe-20261125-v1'

def target(actions):
 p=resampled(actions,9)
 return np.r_[np.arcsinh(p[:,:2]).ravel(),np.sin(p[:,2]),np.cos(p[:,2]),np.log(len(actions))].astype(np.float32)

def decode_target(v):
 xy=np.sinh(np.clip(v[:18].reshape(9,2),-5,5));xy-=xy[:1]
 yaw=np.unwrap(np.arctan2(v[18:27],v[27:36]));yaw-=yaw[0]
 n=int(np.clip(np.rint(np.exp(np.clip(v[-1],0,np.log(64)))),1,64))
 return np.c_[xy,yaw],n

def variants(value):
 p,n=decode_target(value);out={}
 for scale in [.75,1.,1.5,2.5]:
  for heading in [0.,.5,1.]:
   v=p.copy();v[:,:2]*=scale;v[:,2]*=heading
   out[f'learned_s{scale}_h{heading}']=decode(v,n)
 for distance in [2.,3.,4.,6.,8.,10.]:
  p=np.zeros((9,3));p[:,0]=np.linspace(0,distance,9)
  out[f'straight_{distance}']=decode(p,19)
 return out

def evaluate(task):
 row,value=task
 return {name:score(actions,row['actions'],metrics) for name,actions in variants(value).items()}

def main():
 started=time.monotonic();train=records_from_metadata('/tmp/training.pt','training')
 full={s:records_from_metadata('/tmp/validation_'+s+'.pt','validation_'+s) for s in ['seen','unseen']}
 # New physical-route group split fixed before looking at these scores.
 data={};tuning={}
 for s,rows in full.items():
  groups=sorted({r['group'] for r in rows},key=lambda g:digest((TAG+g).encode()))[:256]
  tuning[s]=set(groups[:128]);use=set(groups)
  data[s]=[r for r in rows if r['group'] in use]
 print('train',len(train),'evaluation', {s:len(v) for s,v in data.items()},flush=True)
 vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True,dtype=np.float32)
 x=vectorizer.fit_transform(r['instruction'] for r in train)
 model=Ridge(alpha=10,solver='lsqr',tol=.005,max_iter=40)
 model.fit(x,np.stack([target(r['actions']) for r in train]));print('Fitted',round(time.monotonic()-started,1),'seconds',flush=True)
 scores={};features={};preds={}
 for s,rows in data.items():
  features[s]=vectorizer.transform(r['instruction'] for r in rows);preds[s]=model.predict(features[s])
  with ProcessPoolExecutor(max_workers=4) as pool:scores[s]=list(pool.map(evaluate,zip(rows,preds[s]),chunksize=8))
  print('Scored',s,round(time.monotonic()-started,1),'seconds',flush=True)
 policies=list(scores['seen'][0]);summary={};selected={}
 for s,rows in data.items():
  summary[s]={}
  for fold in ['tuning','confirmation']:
   idx=[i for i,r in enumerate(rows) if (r['group'] in tuning[s])==(fold=='tuning')]
   summary[s][fold]={p:float(np.mean([scores[s][i][p] for i in idx])) for p in policies}
  selected[s]=max(summary[s]['tuning'],key=summary[s]['tuning'].get)
 # Choose one global policy, and one deployable input-only classifier mixing domain policies.
 global_policy=max(policies,key=lambda p:np.mean([summary[s]['tuning'][p] for s in data]))
 tune_rows=[r for s,rows in data.items() for r in rows if r['group'] in tuning[s]]
 labels=[int(s=='unseen') for s,rows in data.items() for r in rows if r['group'] in tuning[s]]
 gate_vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=10000,sublinear_tf=True)
 gate_x=gate_vectorizer.fit_transform(r['instruction'] for r in tune_rows)
 gate=LogisticRegression(C=3,max_iter=200).fit(gate_x,labels)
 confirmations={};raw=[];rng=np.random.default_rng(1125)
 baseline='learned_s1.0_h1.0'
 for s,rows in data.items():
  probabilities=gate.predict_proba(gate_vectorizer.transform(r['instruction'] for r in rows))[:,1]
  use=[i for i,r in enumerate(rows) if r['group'] not in tuning[s]]
  groups=sorted({rows[i]['group'] for i in use});values=[]
  for i in use:
   choice=selected['unseen'] if probabilities[i]>=.5 else selected['seen']
   values.append(dict(id=rows[i]['id'],group=rows[i]['group'],domain_probability=float(probabilities[i]),baseline=scores[s][i][baseline],global_policy=scores[s][i][global_policy],gated=scores[s][i][choice]))
  gains=np.array([np.mean([v['gated']-v['baseline'] for v in values if v['group']==g]) for g in groups])
  ci=np.quantile(rng.choice(gains,(3000,len(gains)),replace=True).mean(1),[.025,.975])
  confirmations[s]=dict(episodes=len(use),groups=len(groups),baseline=float(np.mean([v['baseline'] for v in values])),global_policy=float(np.mean([v['global_policy'] for v in values])),gated=float(np.mean([v['gated'] for v in values])),gain_ci95=ci.tolist(),domain_classifier_accuracy=float(np.mean((probabilities[use]>=.5)==(s=='unseen'))))
  raw.extend([dict(split=s,**v) for v in values])
 report=dict(version=TAG,training_rows=len(train),selected_domain_policies=selected,selected_global_policy=global_policy,confirmation=confirmations,all_policy_scores=summary,seconds=time.monotonic()-started,paired_with_v9=False,limitations='Exploratory sample from public validation repeatedly inspected by prior experiments. Physical-route groups held apart in this experiment, not guaranteed image-disjoint across different routes. Gate fit on validation tuning instruction/domain labels only; route predictor fit on training actions only. No hidden-test or top-five claim.')
 (ROOT/'reports/domain_route_measurement.json').write_text(json.dumps(report,indent=2))
 (ROOT/'reports/domain_route_confirmation_rows.json').write_text(json.dumps(raw))
 with open('/tmp/domain_route_bundle.pkl','wb') as f:pickle.dump((vectorizer,model,gate_vectorizer,gate,selected,global_policy),f)
 print(json.dumps({k:v for k,v in report.items() if k!='all_policy_scores'},indent=2),flush=True)
if __name__=='__main__':main()
