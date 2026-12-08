"""Fit counterfactual corrections only on actor-held, deployment-like predictions."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.prepare_mobileclip_navigation import selected_rows
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official


def make_features(raw,paths,logits,scaler,svd):
    context=svd.transform(np.clip(scaler.transform(raw),-8,8))
    probability=torch.tensor(np.asarray(logits,dtype='f4')).softmax(1).numpy()
    return np.c_[context,np.asarray(paths[:,0],dtype='f4'),probability].astype('f4')


def main():
    torch.set_num_threads(2);start=time.monotonic();train,public=selected_rows(0);n=len(train);rows=train+public
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=np.array(z['hashes'].tolist())
    raw=np.load(ROOT/'.cache/v105_critic/features.npy',mmap_mode='r');paths=np.load(ROOT/'.cache/v106_critic/paths.npy',mmap_mode='r');logits=np.load(ROOT/'.cache/v105_critic/logits.npy',mmap_mode='r');labels=np.load(ROOT/'.cache/v106_critic/labels.npy',mmap_mode='r')
    eligible=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);cal=np.array([int(c.digest(('v107-cal:'+h).encode())[:8],16)%5==0 for h in hashes[:n]])&eligible;fit=eligible&~cal;fi=np.flatnonzero(fit);ci=np.flatnonzero(cal)
    assert not set(hashes[fi])&set(hashes[ci]);scaler=StandardScaler().fit(np.asarray(raw[fi],dtype='f4'));svd=TruncatedSVD(96,n_iter=4,random_state=10711).fit(np.clip(scaler.transform(np.asarray(raw[fi],dtype='f4')),-8,8));ix=np.r_[fi,ci,np.arange(n,len(rows))];x=make_features(np.asarray(raw[ix],dtype='f4'),paths[ix],logits[ix],scaler,svd);nf=len(fi);nc=len(ci)
    y=np.asarray(labels[fi]-labels[fi,0:1]);targetcal=np.asarray(labels[ci]-labels[ci,0:1]);groups=np.array([r['group'] for r in train])[ci];attempts=[]
    for name,model in [('ridge100',Ridge(alpha=100.)),('ridge1000',Ridge(alpha=1000.)),('ridge10000',Ridge(alpha=10000.)),('trees32',ExtraTreesRegressor(n_estimators=200,max_depth=8,min_samples_leaf=32,max_features=.7,n_jobs=2,random_state=10711)),('trees64',ExtraTreesRegressor(n_estimators=200,max_depth=8,min_samples_leaf=64,max_features=.7,n_jobs=2,random_state=10711))]:
        model.fit(x[:nf],y);p=model.predict(x[nf:nf+nc])
        for margin in [0.,.25,.5,1.,2.]:
            choice=p.argmax(1);choice=np.where(p[np.arange(nc),choice]-p[:,0]>margin,choice,0);delta=targetcal[np.arange(nc),choice];confidence=interval(delta,groups)
            attempts.append(dict(name=name,model=model,margin=margin,calibration_gain=float(delta.mean()),calibration_ci95=confidence))
        print('Actor-held critic fit',name,'seconds',round(time.monotonic()-start),flush=True)
    eligible_options=[a for a in attempts if a['calibration_gain']>0 and a['calibration_ci95'][0]>0];selected=max(eligible_options or attempts,key=lambda a:a['calibration_gain']);p=selected['model'].predict(x[nf+nc:]);choice=p.argmax(1);choice=np.where(p[np.arange(len(public)),choice]-p[:,0]>selected['margin'],choice,0)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldp=z['paths'];oldn=z['counts']
    baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,oldp,oldn)];proposal=[transform_action(a,VARIANTS[int(k)]) for a,k in zip(baseline,choice)];strengths=[0.,.25,.5,1.];policies=[baseline]+[[a if k==0 else blend(a,c.resampled(b,33),len(b),w) for a,b,k in zip(baseline,proposal,choice)] for w in strengths[1:]]
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for w,actions in zip(strengths,policies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8)))));print('Actor-held correction official tuning',w,tuning[-1],flush=True)
        chosen=int(np.argmax(tuning));actions=policies[chosen];before=np.array(list(pool.map(official,[(baseline[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;confidence=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(eligible_options and chosen>0 and delta.mean()>0 and confidence[0]>0)
    report=dict(fit_rows=nf,calibration_rows=nc,selection={k:v for k,v in selected.items() if k!='model'},attempts=[{k:v for k,v in a.items() if k!='model'} for a in attempts],weight=strengths[chosen],tuning=tuning,baseline_walking=float(before.mean()),candidate_walking=float(after.mean()),additional_walking_gain=float(delta.mean()),ci95=confidence,accepted=accepted,switch_fraction=float(np.mean(choice!=0)),seconds=round(time.monotonic()-start),scope='Nineteen counterfactual transformations trained only on original actor-held predictions, avoiding fit-vs-held residual shift. Image-disjoint training/calibration partitions; own spatial image/context/candidate geometry only. Calibration chooses model/margin, public tuning strength, exact reused public audit acceptance. V93 plus retained vehicle stages preserved; private gain unknown.')
    (ROOT/'reports/v107_held_walking_critic.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v107_held_walking_critic.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions if accepted else baseline,model=selected['model'],scaler=scaler,svd=svd),f)
    print(json.dumps({k:v for k,v in report.items() if k!='attempts'},indent=2),flush=True)

if __name__=='__main__':main()
