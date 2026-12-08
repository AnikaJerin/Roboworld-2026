"""Calibrate a full-data counterfactual critic on disjoint actor-held examples."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from tools.cumulative_routes import ROOT,CACHE
from tools.prepare_mobileclip_navigation import selected_rows
from tools.probe_v105_full_walking_critic import Critic,predict
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v107_held_walking_critic import make_features
from tools.probe_v58_multimodal_routes import blend,Routes,pack,tensor_pack
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import c,interval


def get(path):
 with path.open('rb') as f:return pickle.load(f)

def main():
 torch.set_num_threads(2);torch.manual_seed(12711);start=time.monotonic();train,public=selected_rows(0);n=len(train);rows=train+public
 with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=np.array(z['hashes'].tolist())
 held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);cal=np.array([int(c.digest(('v107-cal:'+h).encode())[:8],16)%5==0 for h in hashes[:n]])&held;meta=np.flatnonzero(held&~cal);hi=np.flatnonzero(cal);qi=np.arange(n,len(rows));ix=np.r_[meta,hi,qi];nm=len(meta);nh=len(hi)
 raw=np.load(ROOT/'.cache/v105_critic/features.npy',mmap_mode='r');paths=np.load(ROOT/'.cache/v106_critic/paths.npy',mmap_mode='r');actorlog=np.load(ROOT/'.cache/v105_critic/logits.npy',mmap_mode='r');labels=np.load(ROOT/'.cache/v106_critic/labels.npy',mmap_mode='r');k=paths.shape[1];prior=np.full((len(rows),k),-1.,dtype='f4');prior[:,0]=0.;data=dict(features=raw,paths=paths,logits=prior)
 mean=np.asarray(raw[fit],dtype='f4').mean(0);std=np.asarray(raw[fit],dtype='f4').std(0).clip(.05);net=Critic();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.1);truth=np.asarray(labels);base=truth[:,0];checkpoint=CACHE/'v127_teacher.pt'
 if checkpoint.exists():net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));print('Loaded full-data critic',flush=True)
 else:
  for epoch in range(3):
   net.train();order=np.random.default_rng(12711+epoch).permutation(fit);losses=[]
   for begin in range(0,len(order),512):
    j=order[begin:begin+512];x=torch.tensor(np.clip((np.asarray(raw[j],dtype='f4')-mean)/std,-8,8));p=torch.tensor(np.asarray(paths[j],dtype='f4'));l=torch.tensor(prior[j]);target=torch.tensor(truth[j]-base[j,None]);score=net(x,p,l);loss=F.smooth_l1_loss(score,target,beta=3.);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
   print('Critic full data epoch',epoch+1,'loss',float(np.mean(losses)),'seconds',round(time.monotonic()-start),flush=True)
  torch.save(net.state_dict(),checkpoint)
 scores=predict(net,data,ix,mean,std);context=get(CACHE/'v107_held_walking_critic.pkl');x=make_features(np.asarray(raw[ix],dtype='f4'),paths[ix],actorlog[ix],context['scaler'],context['svd']);x=np.c_[x,scores].astype('f4');scale=StandardScaler().fit(x[:nm]);x=scale.transform(x);target=truth[meta]-base[meta,None];cal_target=truth[hi]-base[hi,None];groups=np.array([train[i]['group'] for i in hi]);attempts=[]
 for name,model in [('ridge100',Ridge(alpha=100.)),('ridge1000',Ridge(alpha=1000.)),('tree40',ExtraTreesRegressor(n_estimators=180,max_depth=7,min_samples_leaf=40,max_features=.7,n_jobs=2,random_state=12711))]:
  model.fit(x[:nm],target);p=model.predict(x[nm:nm+nh])
  for margin in [.25,.5,1.,2.]:
   choice=p.argmax(1);choice=np.where(p[np.arange(nh),choice]-p[:,0]>margin,choice,0);delta=cal_target[np.arange(nh),choice];attempts.append(dict(name=name,model=model,margin=margin,cal_gain=float(delta.mean()),cal_ci95=interval(delta,groups)))
  print('Calibrated critic',name,'seconds',round(time.monotonic()-start),flush=True)
 valid=[a for a in attempts if a['cal_gain']>1e-5 and a['cal_ci95'][0]>0];selected=max(valid or attempts,key=lambda a:a['cal_gain']);p=selected['model'].predict(x[nm+nh:]);choice=p.argmax(1);choice=np.where(p[np.arange(len(qi)),choice]-p[:,0]>selected['margin'],choice,0)
 with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
 with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldp=z['paths'];oldn=z['counts']
 baseline=[blend(a,b,int(cn),1.) for a,b,cn in zip(anchors,oldp,oldn)];proposal=[transform_action(a,VARIANTS[int(k)]) for a,k in zip(baseline,choice)];strengths=[0.,.25,.5,1.];policies=[baseline]+[[a if k==0 else blend(a,c.resampled(b,33),len(b),w) for a,b,k in zip(baseline,proposal,choice)] for w in strengths[1:]]
 masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for w,actions in zip(strengths,policies):
   value=float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8))));tuning.append(value);print('Calibrated critic strength',w,value,flush=True)
  chosen=int(np.argmax(tuning));chosen=chosen if tuning[chosen]>tuning[0]+1e-5 else 0
  before=np.array(list(pool.map(official,[(baseline[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(policies[chosen][i],public[i]['actions']) for i in ai],chunksize=8)))
 delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(valid and chosen>0 and delta.mean()>1e-5 and ci[0]>0)
 report=dict(parent='v121',full_training_rows=len(fit),meta_rows=nm,calibration_rows=nh,selected={k:v for k,v in selected.items() if k!='model'},attempts=[{k:v for k,v in a.items() if k!='model'} for a in attempts],strength=strengths[chosen],baseline_walking=float(before.mean()),candidate=float(after.mean()),walking_gain=float(delta.mean()),overall_weighted_gain=float(delta.mean())*8488/15303,ci95=ci,tuning=tuning,switch_fraction=float(np.mean(choice!=0)),accepted=accepted,seconds=round(time.monotonic()-start),scope='Full-data 19-variant action-gain critic calibrated on separate actor-held images; further held images select decision threshold. Single instruction and image only at inference. Public tuning and repeatedly reused exact audit check combined policy; hidden score unknown.')
 (ROOT/'reports/v127_calibrated_critic.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v127_calibrated_critic.pkl').open('wb') as f:pickle.dump(dict(report=report,model=selected['model'],scale=scale,public_actions=policies[chosen] if accepted else baseline),f)
 print(json.dumps({k:v for k,v in report.items() if k!='attempts'},indent=2),flush=True)
if __name__=='__main__':main()
