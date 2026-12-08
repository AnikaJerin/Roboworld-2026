"""Distill training paraphrase consensus into single-instruction route predictions."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from tools.prepare_mobileclip_navigation import selected_rows
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v58_multimodal_routes import encode,decode,blend,Routes,pack,tensor_pack
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import c,interval


def main():
 torch.set_num_threads(2);start=time.monotonic();train,public=selected_rows(0);n=len(train);rows=train+public
 with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=z['hashes'].tolist()
 features=np.load(ROOT/'.cache/v105_critic/features.npy',mmap_mode='r');paths=np.load(ROOT/'.cache/v105_critic/paths.npy',mmap_mode='r');logits=np.load(ROOT/'.cache/v105_critic/logits.npy',mmap_mode='r');groups={}
 for i,r in enumerate(train):groups.setdefault(r['group'],[]).append(i)
 held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);assert all(len(g)==3 for g in groups.values())
 mode=np.asarray(logits).argmax(1);raw=np.asarray(paths,dtype='f4')[np.arange(len(rows)),mode];physical,counts=decode(raw);consensus=np.zeros((n,50),dtype='f4')
 for members in groups.values():
  shared=np.mean(physical[members],axis=0,keepdims=True);duration=np.array([np.mean(counts[members])]);consensus[members]=encode(shared,duration)[0]
 target=consensus-raw[:n];scale=StandardScaler().fit(np.asarray(features[fit],dtype='f4'));xx=np.clip(scale.transform(np.asarray(features,dtype='f4')),-8,8);svd=TruncatedSVD(128,n_iter=3,random_state=12311).fit(xx[fit]);x=np.c_[svd.transform(xx),raw].astype('f4');refs=tensor_pack(pack(Routes([train[i]['actions'] for i in hi])),'cpu');base=[c.decode(physical[i],int(counts[i])) for i in hi];old=proxy(base,refs);attempts=[]
 for alpha in [100.,1000.,10000.]:
  model=Ridge(alpha=alpha).fit(x[fit],target[fit]);pred=model.predict(x[hi])
  for strength in [.25,.5,1.]:
   pp,cc=decode(raw[hi]+strength*pred);actions=[c.decode(a,int(k)) for a,k in zip(pp,cc)];delta=proxy(actions,refs)-old;ci=interval(delta,np.array([train[i]['group'] for i in hi]));attempts.append(dict(alpha=alpha,model=model,strength=strength,held_gain=float(delta.mean()),held_ci95=ci))
  print('Paraphrase teacher alpha',alpha,'seconds',round(time.monotonic()-start),flush=True)
 valid=[a for a in attempts if a['held_gain']>0 and a['held_ci95'][0]>0];selected=max(valid or attempts,key=lambda a:a['held_gain']);pp,cc=decode(raw[n:]+selected['strength']*selected['model'].predict(x[n:]))
 with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
 with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldp=z['paths'];oldn=z['counts']
 baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,oldp,oldn)];proposal=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,pp,cc)]
 masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit'])
 with ProcessPoolExecutor(max_workers=2) as pool:
  before=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(baseline,public)],chunksize=8)));after=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(proposal,public)],chunksize=8)))
 delta=after-before;ci=interval(delta[ai],np.array([r['group'] for r in public])[ai]);accepted=bool(valid and delta[ti].mean()>0 and delta[ai].mean()>1e-5 and ci[0]>0)
 report=dict(parent='v121',selection={k:v for k,v in selected.items() if k!='model'},attempts=[{k:v for k,v in a.items() if k!='model'} for a in attempts],train_routes=len(groups),fit_rows=len(fit),held_rows=len(hi),baseline_walking=float(before[ai].mean()),candidate=float(after[ai].mean()),walking_gain=float(delta[ai].mean()),overall_weighted_gain=float(delta[ai].mean())*8488/15303,ci95=ci,tuning_gain=float(delta[ti].mean()),accepted=accepted,seconds=round(time.monotonic()-start),scope='Distills mean predictions across three training-only paraphrases into a student using a single image and instruction at inference. Fit/held split is image-disjoint. Holdout selects model/strength; public tuning and reused exact audit check gain. No other test episodes used at inference; hidden gain unknown.')
 (ROOT/'reports/v123_paraphrase_distillation.json').write_text(json.dumps(report,indent=2))
 with (CACHE/'v123_paraphrase_distillation.pkl').open('wb') as f:pickle.dump(dict(report=report,model=selected['model'],scaler=scale,svd=svd,public_actions=proposal if accepted else baseline),f)
 print(json.dumps({k:v for k,v in report.items() if k!='attempts'},indent=2),flush=True)
if __name__=='__main__':main()
