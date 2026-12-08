"""High-resolution input-conditioned corrections on actor-held walking predictions."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE,load,baseline,calibration_fit
from tools.probe_cumulative_selection import proxy,official,features as mode_features
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack
from tools.probe_v98_cumulative_reference_features import target,apply
from tools.probe_v95_weighted_extent import radius
from tools.probe_vehicle_visual_kernel import c,interval


def input_features(data,fit):
    path=CACHE/'v100_spatial_features.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    n=data['ntrain'];selected=np.flatnonzero(fit)
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:
        lookup=dict(zip(z['hashes'].tolist(),range(len(z['hashes']))));vectors=z['vectors'].reshape(-1,6144)
        train=vectors[[lookup[h] for h in data['hashes'][:n]]].astype('f4')
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:public=z['vectors'][z['indices']].astype('f4')
    image=np.r_[train,public];norm=np.linalg.norm(image,axis=1,keepdims=True);image/=np.maximum(norm,1e-8)
    visual=TruncatedSVD(128,n_iter=3,random_state=10011).fit(image[selected]);v=visual.transform(image)
    language=TruncatedSVD(128,n_iter=3,random_state=10011).fit(data['query'][selected]);text=language.transform(data['query'])
    # Preserve explicit lexical channels and all six route alternatives.
    x=np.c_[v,text,data['query'][:,1024:1152],mode_features(data)].astype('f4')
    result=dict(x=x,visual=visual,language=language)
    with path.open('wb') as f:pickle.dump(result,f)
    return result


def main():
    torch.set_num_threads(2);start=time.monotonic();data=load();n=data['ntrain'];base=baseline(data);fit=calibration_fit(data['hashes'][:n]);cal=~fit;groups=np.array([r['group'] for r in data['rows'][:n]])
    inputs=input_features(data,fit);x=inputs['x'];truth=[r['actions'] for r in data['rows'][:n]];refs=tensor_pack(pack(Routes(truth)),'cpu');models=[];ledger=[];current=base
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);rows=data['rows'][n:]
    for kind in ['extent','heading','shape']:
        y=target(kind,base[:n],truth);weights=np.array([radius(a)/radius(b) for a,b in zip(base[:n],truth)]).clip(.25,4.)
        settings=[(.35,7),(.5,7),(.65,7),(.5,15)] if kind=='extent' else [(.5,7)]
        old=proxy(current[:n],refs);options=[]
        for quantile,leaves in settings:
            regressors=[];prediction=[]
            for j in range(y.shape[1]):
                net=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=140,max_leaf_nodes=leaves,min_samples_leaf=30,l2_regularization=20.,learning_rate=.04,random_state=10011+j)
                net.fit(x[:n][fit],y[fit,j],sample_weight=weights[fit]);regressors.append(net);prediction.append(net.predict(x))
            prediction=np.stack(prediction,1)
            for strength in [.25,.5,1.]:
                actions=[apply(kind,a,b,p,strength) for a,b,p in zip(current,base,prediction)];delta=proxy(actions[:n],refs)-old;ci=interval(delta[cal],groups[cal]);gain=float(delta[cal].mean())
                options.append(dict(models=regressors,prediction=prediction,actions=actions,strength=strength,quantile=quantile,leaves=leaves,calibration_gain=gain,calibration_ci95=ci))
        selected=max(options,key=lambda a:a['calibration_gain']);candidate=selected['actions']
        with ProcessPoolExecutor(max_workers=2) as pool:
            oldscore=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(current[n:],rows)],chunksize=8)))
            newscore=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(candidate[n:],rows)],chunksize=8)))
        delta=newscore-oldscore;ci=interval(delta[ai],np.array([r['group'] for r in rows])[ai]);accepted=bool(selected['calibration_gain']>0 and selected['calibration_ci95'][0]>0 and delta[ti].mean()>0 and delta[ai].mean()>0 and ci[0]>0)
        report=dict(kind=kind,selected={k:v for k,v in selected.items() if k not in ['models','prediction','actions']},baseline=float(oldscore[ai].mean()),candidate=float(newscore[ai].mean()),additional_walking_gain=float(delta[ai].mean()),ci95=ci,tuning_gain=float(delta[ti].mean()),accepted=accepted)
        ledger.append(report);models.append(dict(kind=kind,models=selected['models']))
        if accepted:current=candidate
        result=dict(stages=ledger,seconds=round(time.monotonic()-start),scope='Initial-image DINO spatial grid plus own instruction, all six actor routes and geometry. Fits only 1590 training actor-held rows; separate 393 training actor-held rows calibrate quantile and strength. Public tuning must agree, exact reused public audit checks accepted gains. Confirmed V93 vehicle remains intact; private gain unknown.')
        (ROOT/'reports/v100_walking_spatial_correction.json').write_text(json.dumps(result,indent=2))
        with (CACHE/'v100_walking_spatial_correction.pkl').open('wb') as f:pickle.dump(dict(report=result,models=models,public_actions=current[n:]),f)
        print(json.dumps(report,indent=2),'seconds',round(time.monotonic()-start),flush=True)

if __name__=='__main__':main()
