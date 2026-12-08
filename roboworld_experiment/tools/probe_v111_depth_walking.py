"""Depth-informed walking increments calibrated only on actor-held predictions."""
import argparse,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.prepare_mobileclip_navigation import selected_rows
from tools.extract_v110_depth_features import folder
from tools.probe_v107_held_walking_critic import make_features
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v58_multimodal_routes import decode,blend,Routes,pack,tensor_pack
from tools.probe_v95_weighted_extent import radius,scale_route
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import proxy,official


def load(path):
    with path.open('rb') as f:return pickle.load(f)


def depth_features(context,paths,depth):
    r=np.exp(np.asarray(paths[:,0,-2],dtype='f4'));return np.c_[context,depth,np.clip(20*depth[:,:96]/r[:,None],0,100)].astype('f4')


def choose(model,x,margin):
    p=model.predict(x);k=p.argmax(1);return np.where(p[np.arange(len(k)),k]-p[:,0]>margin,k,0)


def extent_actions(current,anchor,prediction,strength):
    return [scale_route(a,np.exp(np.clip(strength*np.log(radius(b)*np.exp(float(p))/radius(a)),-.5,.5))) for a,b,p in zip(current,anchor,prediction)]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',default='v111_depth_walking');parser.add_argument('--cropped',action='store_true');parser.add_argument('--parent');args=parser.parse_args()
    torch.set_num_threads(2);start=time.monotonic();train,public=selected_rows(0);n=len(train);rows=train+public
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=np.array(z['hashes'].tolist())
    eligible=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);cal=np.array([int(c.digest(('v107-cal:'+h).encode())[:8],16)%5==0 for h in hashes[:n]])&eligible;fi=np.flatnonzero(eligible&~cal);ci=np.flatnonzero(cal);qi=np.arange(n,len(rows));ix=np.r_[fi,ci,qi];nf=len(fi);nc=len(ci)
    directory=folder(504,camera=args.cropped);missing={h for h in hashes[ix] if not (directory/(h+'.npz')).exists()};assert not missing,f'Depth extraction incomplete: {len(missing)} images remain'
    vectors={h:np.load(directory/(h+'.npz'))['vector'] for h in set(hashes[ix])};depth=np.stack([vectors[h] for h in hashes[ix]])
    raw=np.load(ROOT/'.cache/v105_critic/features.npy',mmap_mode='r');paths=np.load(ROOT/'.cache/v106_critic/paths.npy',mmap_mode='r');logits=np.load(ROOT/'.cache/v105_critic/logits.npy',mmap_mode='r');labels=np.load(ROOT/'.cache/v106_critic/labels.npy',mmap_mode='r');context=load(CACHE/'v107_held_walking_critic.pkl');x=depth_features(make_features(np.asarray(raw[ix],dtype='f4'),paths[ix],logits[ix],context['scaler'],context['svd']),paths[ix],depth)
    p,cnt=decode(np.asarray(paths[ci,0],dtype='f4'));calbase=[c.decode(a,int(k)) for a,k in zip(p,cnt)];calrefs=tensor_pack(pack(Routes([rows[i]['actions'] for i in ci])),'cpu');calold=proxy(calbase,calrefs);calgroups=np.array([rows[i]['group'] for i in ci])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldp=z['paths'];oldn=z['counts']
    baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,oldp,oldn)];current=baseline;calcurrent=calbase;models=[];ledger=[]
    if args.parent:
        parent=load(CACHE/(args.parent+'.pkl'));assert np.array_equal(parent['cal_indices'],ci);current=parent['public_actions'];calcurrent=parent['cal_actions']
    calold=proxy(calcurrent,calrefs)
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit'])
    def evaluate(candidate):
        with ProcessPoolExecutor(max_workers=2) as pool:
            before=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(current,public)],chunksize=8)));after=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(candidate,public)],chunksize=8)))
        delta=after-before;confidence=interval(delta[ai],np.array([r['group'] for r in public])[ai]);return dict(baseline=float(before[ai].mean()),candidate=float(after[ai].mean()),additional_walking_gain=float(delta[ai].mean()),additional_overall_reweighted_public_gain=float(delta[ai].mean())*8488/15303,ci95=confidence,tuning_gain=float(delta[ti].mean()))
    # Absolute depth is tested through conditional relative-extent decisions.
    rprior=np.exp(np.asarray(paths[fi,0,-2],dtype='f4'));truth=np.array([radius(rows[i]['actions']) for i in fi]);target=np.log(truth/rprior).clip(-1.5,1.5);weight=(rprior/truth).clip(.25,4.);attempts=[]
    for quantile,leaves in [(.35,7),(.5,7),(.65,7),(.5,15)]:
        net=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=180,max_leaf_nodes=leaves,min_samples_leaf=40,l2_regularization=20.,learning_rate=.04,random_state=11111);net.fit(x[:nf],target,sample_weight=weight);pred=net.predict(x[nf:nf+nc]).clip(-.5,.5)
        for strength in [.25,.5,1.]:
            actions=extent_actions(calcurrent,calbase,pred,strength);delta=proxy(actions,calrefs)-calold;confidence=interval(delta,calgroups);attempts.append(dict(model=net,quantile=quantile,leaves=leaves,strength=strength,calibration_gain=float(delta.mean()),calibration_ci95=confidence,cal_actions=actions))
    valid=[d for d in attempts if d['calibration_gain']>0 and d['calibration_ci95'][0]>0];selected=max(valid or attempts,key=lambda d:d['calibration_gain']);pred=selected['model'].predict(x[nf+nc:]).clip(-.5,.5);candidate=extent_actions(current,baseline,pred,selected['strength']);measurement=evaluate(candidate);accepted=bool(valid and measurement['tuning_gain']>0 and measurement['additional_walking_gain']>0 and measurement['ci95'][0]>0)
    report=dict(kind='depth_extent',selection={k:v for k,v in selected.items() if k not in ['model','cal_actions']},accepted=accepted,**measurement);ledger.append(report);models.append(dict(kind='depth_extent',model=selected['model'],strength=selected['strength']))
    if accepted:current=candidate;calcurrent=selected['cal_actions']
    print(json.dumps(report,indent=2),flush=True)
    # The next critic sees the same depth evidence but proposes coherent curves.
    scale=StandardScaler().fit(x[:nf]);xs=scale.transform(x);y=np.asarray(labels[fi]-labels[fi,0:1]);calold_current=proxy(calcurrent,calrefs);attempts=[]
    for name,model in [('ridge100',Ridge(alpha=100.)),('ridge1000',Ridge(alpha=1000.)),('trees32',ExtraTreesRegressor(n_estimators=160,max_depth=8,min_samples_leaf=32,max_features=.7,n_jobs=2,random_state=11131)),('trees64',ExtraTreesRegressor(n_estimators=160,max_depth=8,min_samples_leaf=64,max_features=.7,n_jobs=2,random_state=11131))]:
        model.fit(xs[:nf],y)
        for margin in [.5,1.,2.]:
            choice=choose(model,xs[nf:nf+nc],margin);proposal=[transform_action(a,VARIANTS[int(k)]) for a,k in zip(calbase,choice)]
            for strength in [.25,.5]:
                actions=[a if k==0 else blend(a,c.resampled(b,33),len(b),strength) for a,b,k in zip(calcurrent,proposal,choice)];delta=proxy(actions,calrefs)-calold_current;confidence=interval(delta,calgroups);attempts.append(dict(model=model,name=name,margin=margin,strength=strength,calibration_gain=float(delta.mean()),calibration_ci95=confidence))
    valid=[d for d in attempts if d['calibration_gain']>0 and d['calibration_ci95'][0]>0];selected=max(valid or attempts,key=lambda d:d['calibration_gain']);choice=choose(selected['model'],xs[nf+nc:],selected['margin']);proposal=[transform_action(a,VARIANTS[int(k)]) for a,k in zip(baseline,choice)];candidate=[a if k==0 else blend(a,c.resampled(b,33),len(b),selected['strength']) for a,b,k in zip(current,proposal,choice)];measurement=evaluate(candidate);accepted=bool(valid and measurement['tuning_gain']>0 and measurement['additional_walking_gain']>0 and measurement['ci95'][0]>0)
    report=dict(kind='depth_curve_critic',selection={k:v for k,v in selected.items() if k!='model'},accepted=accepted,**measurement);ledger.append(report);models.append(dict(kind='depth_curve_critic',model=selected['model'],scale=scale,margin=selected['margin'],strength=selected['strength']))
    if accepted:
        current=candidate;calchoice=choose(selected['model'],xs[nf:nf+nc],selected['margin']);calproposal=[transform_action(a,VARIANTS[int(k)]) for a,k in zip(calbase,calchoice)];calcurrent=[a if k==0 else blend(a,c.resampled(b,33),len(b),selected['strength']) for a,b,k in zip(calcurrent,calproposal,calchoice)]
    result=dict(stages=ledger,fit_rows=nf,calibration_rows=nc,seconds=round(time.monotonic()-start),camera_crop=args.cropped,parent=args.parent,scope='New outdoor metric-depth evidence on strictly actor-held predictions. Original actor never fitted these training images. Independent image-calibration selects models and correction strength; public tuning checks direction only and exact reused public audit accepts each sequential stage. Own initial RGB/instruction at inference. All retained vehicle increments remain intact; hidden gain unknown.')
    (ROOT/'reports'/(args.family+'.json')).write_text(json.dumps(result,indent=2))
    with (CACHE/(args.family+'.pkl')).open('wb') as f:pickle.dump(dict(report=result,models=models,public_actions=current,cal_actions=calcurrent,cal_indices=ci),f)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
