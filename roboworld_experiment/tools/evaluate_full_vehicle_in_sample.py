"""Score deployed vehicle models on public validation; reference leakage applies.

The same validation-unseen trajectories are in the fitted reference bank and
models. This is an in-sample diagnostic, not an independent estimate.
"""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from tools.probe_vehicle_visual_kernel import ROOT,c,baseline_data,predict_kernel
from tools.probe_v15_vehicle_fidelity import route
from tools.probe_v32_joint_vehicle_refit import corrected
from tools.cumulative_routes import transform
from tools.probe_v58_multimodal_routes import blend
from tools.probe_v94_adaptive_posterior import query_options
from tools.probe_v95_weighted_extent import radius,scale_route
from tools.probe_v96_weighted_bend import endpoint_angle,wrap,bend
from tools.probe_v98_cumulative_reference_features import predict,apply
from tools.export_v93_cumulative_improved import query_context,query_geometry
from tools.probe_v109_vehicle_action_critic import add_geometry,decide
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v110_depth_vehicle import augment
from tools.extract_v110_depth_features import folder
from tools.probe_cumulative_selection import official

def load(p):
 with p.open('rb') as f:return pickle.load(f)

def main():
 torch.set_num_threads(3);refs=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(refs);ix=np.flatnonzero(data['audit']);stage=load(ROOT/'.cache/v15_vehicle_fidelity.pkl');visual=load(ROOT/'.cache/v54_highres_vehicle.pkl');ref=visual['old'];controller=load(ROOT/'checkpoints/confirmed_v93/full_models.pkl');inc=load(ROOT/'checkpoints/candidate_v104/vehicle_models.pkl');critic=load(ROOT/'checkpoints/retained_v109/full_model.pkl');depth_model=load(ROOT/'checkpoints/retained_v110/full_bend.pkl')
 with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:
  pictures=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
 with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
 with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:high=dict(zip(z['hashes'].tolist(),z['vectors']))
 truth=np.stack([c.resampled(r['actions'],9) for r in refs]);reference_actions=[r['actions'] for r in refs];timing=json.loads((ROOT/'reports/v84_cumulative_vehicle_timing.json').read_text())['parameters'];vr=visual['report'];weight=vr['count_weights'][vr['choice']];strength=json.loads((ROOT/'reports/v109_vehicle_action_critic.json').read_text())['strength'];depth_stage=next(s for s in json.loads((ROOT/'reports/v110_depth_vehicle.json').read_text())['stages'] if s['accepted']);depth_folder=folder(504,camera=False);out=[]
 for begin in range(0,len(ix),128):
  group=ix[begin:begin+128];rows=[refs[i] for i in group];h=[mapping[r['id']] for r in rows];qt=stage['vectorizer'].transform(r['instruction'] for r in rows);encoded=ref['ridge'].predict(qt);av=stage['bundle']['model'].predict(stage['bundle']['vectorizer'].transform(r['instruction'] for r in rows));anchor=[c.apply_calibration(v,stage['configs']['unseen']) for v in av];base=[route(a,v) for a,v in zip(anchor,encoded)];prior=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in base]);photo=np.asarray([np.concatenate([p.astype('f4')/max(np.linalg.norm(p.astype('f4')),1e-8) for p in [*pictures[v],nav[v]]])/np.sqrt(3) for v in h],dtype='f4');hi=np.stack([high[v] for v in h]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True));kernel=(qt@ref['text_reference'].T).toarray()+16*(photo@ref['picture_reference'].T).astype('f8')+4*(hi@visual['highres_reference'].T).astype('f8');delta=predict_kernel(visual['model'],kernel+.25*(prior@ref['prior_reference'].T));base=[transform(corrected(a,d,weight),**timing) for a,d in zip(base,delta)]
  candidates,confidence=query_options(base,kernel,np.arange(len(refs)),reference_actions,truth,[r['instruction'] for r in rows]);context=query_context(kernel,controller['representation']);gate=controller['controller'];pred=gate['model'].predict(controller['scale'].transform(np.c_[confidence,context]));choice=pred.argmax(1);choice=np.where(pred[np.arange(len(rows)),choice]>gate['threshold'],choice,1);old=candidates[1];selected=[candidates[int(k)][i] for i,k in enumerate(choice)];actions=[a if a.shape==b.shape and np.allclose(a,b,rtol=0,atol=1e-10) else blend(a,c.resampled(b,33),len(b),.5) for a,b in zip(old,selected)];geo=query_geometry(context,base);rr=np.array([radius(a) for a in base])*np.exp(controller['regressors']['extent'].predict(geo).clip(-.5,.5));actions=[scale_route(a,np.exp(np.clip(.5*np.log(r/radius(a)),-.3,.3))) for a,r in zip(actions,rr)];angles=np.array([endpoint_angle(a) for a in base])+controller['regressors']['bend'].predict(geo).clip(-.25,.25);actions=[bend(a,float(np.clip(.5*wrap(phi-endpoint_angle(a)),-.15,.15))) for a,phi in zip(actions,angles)]
  x=np.c_[query_geometry(query_context(kernel,inc['representation']),base),confidence,inc['svd'].transform(qt)].astype('f4')
  for s in inc['models']:
   pp=predict(s['model'],x);actions=[apply(s['kind'],a,b,q,s['strength']) for a,b,q in zip(actions,base,pp)]
  choices=decide(critic,add_geometry(x,base));actions=[a if k==0 else blend(a,c.resampled(transform_action(b,VARIANTS[int(k)]),33),len(transform_action(b,VARIANTS[int(k)])),strength) for a,b,k in zip(actions,base,choices)];depth=np.stack([np.load(depth_folder/(v+'.npz'))['vector'] for v in h]);dx=augment(x,base,depth) if depth_model['source']=='depth' else x[:,:154];predicted=predict(depth_model,dx)[:,0];out.extend([bend(a,float(np.clip(depth_stage['strength']*wrap(endpoint_angle(b)+float(np.clip(q,-.25,.25))-endpoint_angle(a)),-.15,.15))) for a,b,q in zip(actions,base,predicted)])
  print('Vehicle diagnostic',min(begin+128,len(ix)),'/',len(ix),flush=True)
 with ProcessPoolExecutor(max_workers=3) as pool:scores=list(pool.map(official,[(a,refs[i]['actions']) for a,i in zip(out,ix)],chunksize=8))
 w=json.loads((ROOT/'reports/walking_replacement_validation.json').read_text());walk=w['walking_replacement_score'];vehicle=float(np.mean(scores));pooled=(walk*w['episodes']+vehicle*len(ix))/(w['episodes']+len(ix));weighted=(walk*8488+vehicle*6815)/15303
 result={'walking_episodes':w['episodes'],'walking_score':walk,'vehicle_episodes':len(ix),'vehicle_score_in_sample':vehicle,'pooled_score':pooled,'test_mix_weighted_score':weighted,'scope':'In-sample diagnostic: vehicle validation trajectories are in the reference bank and fitted models, including the query itself. Do not interpret as an unbiased validation score or leaderboard estimate.'};(ROOT/'reports/local_overall_in_sample.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
