"""Outdoor metric-depth increments evaluated on top of retained V109/V104."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.extract_v110_depth_features import folder
from tools.probe_v98_cumulative_reference_features import load,fit_stage,predict,apply
from tools.probe_v95_weighted_extent import radius
from tools.probe_v96_weighted_bend import endpoint_angle,wrap,bend
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import c,interval


def augment(x,base,depth):
    r=np.array([radius(a) for a in base]);return np.c_[x,depth,20*depth[:,:96]/r[:,None]].astype('f4')


def fit_bend(x,base,truth,hashes,control):
    prior=np.array([endpoint_angle(a) for a in base]);actual=np.array([endpoint_angle(a) for a in truth]);y=wrap(actual-prior).clip(-.6,.6);weight=np.array([radius(a)/radius(b) for a,b in zip(base,truth)]).clip(.25,4.);cal=np.array([int(c.digest(('v96-cal:'+h).encode())[:8],16)%5==0 for h in hashes]);train=~cal
    attempts=[dict(models=[control['model']],quality=control['calibration_error'],source='control154',quantile=control['quantile'])]
    for q,leaves in [(.35,7),(.5,7),(.65,7),(.5,15)]:
        net=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=180,max_leaf_nodes=leaves,min_samples_leaf=40,l2_regularization=10.,learning_rate=.04,random_state=11011);net.fit(x[train],y[train],sample_weight=weight[train]);pred=net.predict(x[cal]).clip(-.25,.25);quality=float(np.average(abs(wrap(prior[cal]+pred-actual[cal])),weights=weight[cal]));attempts.append(dict(models=[net],quality=quality,source='depth',quantile=q,leaves=leaves))
    return min(attempts,key=lambda d:d['quality'])


def main():
    torch.set_num_threads(2);start=time.monotonic();dev=load(CACHE/'vehicle_development.pkl');previous=load(CACHE/'v109_vehicle_action_critic.pkl');assert previous['report']['accepted'];current=previous['public_actions'];rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:hashes=z['row_hashes'];assert z['ids'].tolist()==[r['id'] for r in rows]
    directory=folder(504,camera=False);missing={h for h in hashes if not (directory/(h+'.npz')).exists()};assert not missing,f'Depth extraction incomplete: {len(missing)} images remain'
    vectors={h:np.load(directory/(h+'.npz'))['vector'] for h in set(hashes)};depth=np.stack([vectors[h] for h in hashes]);contexts=[load(CACHE/f'v98_context_{k}.pkl') for k in range(3)];oldbend=load(CACHE/'v96_weighted_bend.pkl')['models'];ledger=[];saved=[]
    for kind in ['extent','bend']:
        predictions=np.zeros((len(current),1));anchors=[None]*len(current);models=[]
        for k,ctx in enumerate(contexts):
            path=CACHE/f'v110_{kind}_{k}.pkl';x=augment(ctx['x'],ctx['base'],depth[ctx['fit']]);q=augment(ctx['q'],ctx['querybase'],depth[ctx['query']]);truth=[rows[i]['actions'] for i in ctx['fit']]
            if path.exists():model=load(path)
            elif kind=='extent':
                candidate=fit_stage('extent',x,ctx['base'],truth,hashes[ctx['fit']]);candidate['source']='depth';control=load(CACHE/f'v98_extent_{k}.pkl');control=dict(control,source='control320');model=min([candidate,control],key=lambda d:d['quality'])
                with path.open('wb') as f:pickle.dump(model,f)
            else:
                model=fit_bend(x,ctx['base'],truth,hashes[ctx['fit']],oldbend[k])
                with path.open('wb') as f:pickle.dump(model,f)
            qinput=q if model['source']=='depth' else ctx['q'][:,:154] if model['source']=='control154' else ctx['q'];predictions[ctx['mask']]=predict(model,qinput);models.append(model)
            for i,a in zip(np.flatnonzero(ctx['mask']),ctx['querybase']):anchors[i]=a
            print('Metric depth',kind,'fold',k,'selected',model['source'],'calibration',model['quality'],'seconds',round(time.monotonic()-start),flush=True)
        strengths=[0.,.25,.5,1.];policies=[current]
        for w in strengths[1:]:
            if kind=='extent':actions=[apply('extent',a,b,p,w) for a,b,p in zip(current,anchors,predictions)]
            else:actions=[bend(a,float(np.clip(w*wrap(endpoint_angle(b)+float(np.clip(p[0],-.25,.25))-endpoint_angle(a)),-.15,.15))) for a,b,p in zip(current,anchors,predictions)]
            policies.append(actions)
        ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit']);tuning=[]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for w,actions in zip(strengths,policies):
                tuning.append(float(np.mean(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ti],chunksize=8)))));print('Metric depth',kind,'tuning',w,tuning[-1],flush=True)
            selected=int(np.argmax(tuning));actions=policies[selected];before=np.array(list(pool.map(official,[(current[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        delta=after-before;ci=interval(delta,dev['groups'][dev['audit']]);accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0);report=dict(kind=kind,baseline=float(before.mean()),candidate=float(after.mean()),additional_vehicle_gain=float(delta.mean()),additional_overall_reweighted_public_gain=float(delta.mean())*6815/15303,ci95=ci,strength=strengths[selected],tuning=tuning,accepted=accepted,fold_sources=[m['source'] for m in models])
        ledger.append(report);saved.append(dict(kind=kind,models=models))
        if accepted:current=actions
        result=dict(stages=ledger,seconds=round(time.monotonic()-start),depth_encoder=json.loads((directory/'encoder.json').read_text()),scope='Frozen outdoor metric-depth maps plus enhanced image/instruction/reference features. New absolute extent/direction models fit only outside each outer query image/group, with internal image calibration selecting depth vs no-depth control. Sequential increments on retained V109; public tuning and exact reused public audit. Hidden gain unknown.')
        (ROOT/'reports/v110_depth_vehicle.json').write_text(json.dumps(result,indent=2))
        with (CACHE/'v110_depth_vehicle.pkl').open('wb') as f:pickle.dump(dict(report=result,models=saved,public_actions=current),f)
        print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
