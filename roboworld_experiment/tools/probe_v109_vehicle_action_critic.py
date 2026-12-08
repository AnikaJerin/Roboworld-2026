"""Metric-trained counterfactual vehicle decisions added to retained V104."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v98_cumulative_reference_features import load
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack,blend,encode
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import c,interval


def add_geometry(x,base):
    return np.c_[x,encode(np.stack([c.resampled(a,17) for a in base]),np.array([len(a) for a in base]))].astype('f4')


def fit_critic(x,base,truth,hashes,cache):
    if cache.exists():return load(cache)
    refs=tensor_pack(pack(Routes(truth)),'cpu');values=[]
    for variant in VARIANTS:values.append(proxy([transform_action(a,variant) for a in base],refs))
    reward=np.stack(values,1);target=reward-reward[:,0:1];cal=np.array([int(c.digest(('v109-cal:'+h).encode())[:8],16)%5==0 for h in hashes]);fit=~cal;scale=StandardScaler().fit(x[fit]);xs=scale.transform(x);attempts=[]
    for name,model in [('ridge100',Ridge(alpha=100.)),('ridge1000',Ridge(alpha=1000.)),('trees24',ExtraTreesRegressor(n_estimators=160,max_depth=8,min_samples_leaf=24,max_features=.7,n_jobs=2,random_state=10911)),('trees48',ExtraTreesRegressor(n_estimators=160,max_depth=8,min_samples_leaf=48,max_features=.7,n_jobs=2,random_state=10911))]:
        model.fit(xs[fit],target[fit]);pred=model.predict(xs[cal])
        for margin in [.25,1.,2.]:
            choice=pred.argmax(1);choice=np.where(pred[np.arange(len(choice)),choice]-pred[:,0]>margin,choice,0);gain=float(target[cal,choice].mean());attempts.append(dict(name=name,model=model,margin=margin,calibration_gain=gain))
    selected=max(attempts,key=lambda a:a['calibration_gain']);result=dict(selection=selected,scale=scale)
    with cache.open('wb') as f:pickle.dump(result,f)
    return result


def decide(model,x):
    selected=model['selection'];pred=selected['model'].predict(model['scale'].transform(x));choice=pred.argmax(1);choice=np.where(pred[np.arange(len(choice)),choice]-pred[:,0]>selected['margin'],choice,0)
    if selected['calibration_gain']<=0:choice[:]=0
    return choice


def main():
    torch.set_num_threads(2);start=time.monotonic();dev=load(CACHE/'vehicle_development.pkl');base=load(CACHE/'v98_cumulative_reference_features.pkl')['public_actions'];models=[];proposed=[None]*len(base)
    for k in range(3):
        ctx=load(CACHE/f'v98_context_{k}.pkl');truth=[r['actions'] for r in __import__('tools.probe_v89_nested_metric_vehicle',fromlist=['Experiment']).c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')]
        # These nested teacher actions are image/group-out, including all internal
        # calibration rows. The outer query never enters a target/reference bank.
        with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:hashes=z['row_hashes']
        x=add_geometry(ctx['x'],ctx['base']);q=add_geometry(ctx['q'],ctx['querybase']);model=fit_critic(x,ctx['base'],[truth[i] for i in ctx['fit']],hashes[ctx['fit']],CACHE/f'v109_model_{k}.pkl');models.append(model);choice=decide(model,q)
        for i,a,which in zip(np.flatnonzero(ctx['mask']),ctx['querybase'],choice):proposed[i]=None if which==0 else transform_action(a,VARIANTS[int(which)])
        print('Vehicle action critic fold',k,'calibration',model['selection']['calibration_gain'],'seconds',round(time.monotonic()-start),flush=True)
    strengths=[0.,.25,.5,1.];policies=[base]+[[a if b is None else blend(a,c.resampled(b,33),len(b),w) for a,b in zip(base,proposed)] for w in strengths[1:]];ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for w,actions in zip(strengths,policies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8)))));print('Vehicle critic tuning',w,tuning[-1],flush=True)
        selected=int(np.argmax(tuning));actions=policies[selected];before=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0)
    report=dict(baseline_v104_vehicle=float(before.mean()),candidate=float(after.mean()),additional_vehicle_gain=float(delta.mean()),additional_overall_reweighted_public_gain=float(delta.mean())*6815/15303,ci95=ci,strength=strengths[selected],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),scope='Counterfactual complete-route metric gains trained on strict nested image/group-out base85 teachers with enhanced own-input/reference confidence features. Conditional candidates only blend into the retained V104; public tuning strength and exact reused public paired audit. Previously retained gains preserved in the source, private score unknown.')
    (ROOT/'reports/v109_vehicle_action_critic.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v109_vehicle_action_critic.pkl').open('wb') as f:pickle.dump(dict(report=report,models=models,public_actions=actions if accepted else base),f)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
