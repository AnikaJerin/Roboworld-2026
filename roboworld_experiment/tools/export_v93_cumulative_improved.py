"""Fit the retained three-stage policy and export V93; hidden score unknown."""
import hashlib,io,json,pickle,time,zipfile,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v94_adaptive_posterior import ALPHAS,options,query_options,context_features
from tools.probe_v95_weighted_extent import features,radius,scale_route
from tools.probe_v96_weighted_bend import endpoint_angle,wrap,bend
from tools.probe_v58_multimodal_routes import blend,Routes,pack,tensor_pack
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import c,interval

PROTECTED=ROOT/'checkpoints/candidate_v93'

def load(path):
    with path.open('rb') as f:return pickle.load(f)

def save(path,obj):
    temp=path.with_suffix('.upload')
    with temp.open('wb') as f:pickle.dump(obj,f)
    temp.replace(path)

def training(exp):
    path=PROTECTED/'full_models.pkl'
    if path.exists():return load(path)
    fit=np.arange(len(exp.rows));k=exp.kernel;mean=k.mean(0);overall=float(mean.mean())
    centered=k-mean[None]-mean[:,None]+overall
    svd=TruncatedSVD(128,n_iter=3,random_state=8911).fit(centered)
    representation=dict(svd=svd,scaler=StandardScaler().fit(svd.transform(centered)),mean=mean,overall=overall,fit=fit)
    del centered
    base=exp.nested_teachers(fit)
    print('Full-data image-disjoint teachers ready',flush=True)
    inner=np.array([int(c.digest(('v94-inner:'+h).encode())[:8],16)%3 for h in exp.hashes])
    candidates=[[None]*len(fit) for _ in ALPHAS];vectors=[None]*len(fit)
    for j in range(3):
        selected=np.flatnonzero(inner==j);bank=fit[inner!=j]
        actions,x=options(exp,[base[i] for i in selected],selected,bank)
        for local,i in enumerate(selected):
            vectors[i]=x[local]
            for a in range(len(ALPHAS)):candidates[a][i]=actions[a][local]
    x=np.c_[np.asarray(vectors),context_features(exp,fit,fit,representation)]
    refs=tensor_pack(pack(Routes([r['actions'] for r in exp.rows])),'cpu')
    reward=np.stack([proxy(a,refs) for a in candidates],1);target=reward-reward[:,1:2]
    cal=np.array([int(c.digest(('v94-cal:'+h).encode())[:8],16)%5==0 for h in exp.hashes]);train=~cal
    scale=StandardScaler().fit(x[train]);xs=scale.transform(x);attempts=[]
    for name,model in [('ridge',Ridge(alpha=100.)),('tree24',ExtraTreesRegressor(n_estimators=160,max_depth=7,min_samples_leaf=24,max_features=.7,n_jobs=3,random_state=9411)),('tree48',ExtraTreesRegressor(n_estimators=160,max_depth=7,min_samples_leaf=48,max_features=.7,n_jobs=3,random_state=9411))]:
        model.fit(xs[train],target[train]);prediction=model.predict(xs)
        for threshold in [.25,1.,2.]:
            choice=prediction.argmax(1);choice=np.where(prediction[np.arange(len(fit)),choice]>threshold,choice,1)
            attempts.append(dict(name=name,model=model,threshold=threshold,value=float(target[cal,choice[cal]].mean())))
    controller=max(attempts,key=lambda a:a['value'])
    assert controller['value']>0,controller['value']
    print('Full adaptive controller',controller['name'],controller['threshold'],'calibration gain',controller['value'],flush=True)
    x=features(exp,fit,fit,base,representation)
    prior_radius=np.array([radius(a) for a in base]);truth_radius=np.array([radius(r['actions']) for r in exp.rows]);weight=(prior_radius/truth_radius).clip(.25,4.)
    prior_angle=np.array([endpoint_angle(a) for a in base]);truth_angle=np.array([endpoint_angle(r['actions']) for r in exp.rows])
    regressors={};calibration={}
    for kind in ['extent','bend']:
        is_extent=kind=='extent';prefix='v95-cal:' if is_extent else 'v96-cal:'
        cal=np.array([int(c.digest((prefix+h).encode())[:8],16)%5==0 for h in exp.hashes]);train=~cal
        y=np.log(truth_radius/prior_radius).clip(-1.5,1.5) if is_extent else wrap(truth_angle-prior_angle).clip(-.6,.6)
        attempts=[]
        for quantile in [.35,.5,.65]:
            model=HistGradientBoostingRegressor(loss='quantile',quantile=quantile,max_iter=160,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=10.,learning_rate=.04,random_state=9511 if is_extent else 9611)
            model.fit(x[train],y[train],sample_weight=weight[train]);pred=model.predict(x[cal]).clip(-.5 if is_extent else -.25,.5 if is_extent else .25)
            quality=float(np.mean(abs(prior_radius[cal]*np.exp(pred)-truth_radius[cal])/truth_radius[cal])) if is_extent else float(np.average(abs(wrap(prior_angle[cal]+pred-truth_angle[cal])),weights=weight[cal]))
            attempts.append((quality,quantile,model))
        quality,quantile,model=min(attempts,key=lambda a:a[0]);regressors[kind]=model;calibration[kind]=dict(quantile=quantile,error=quality)
        print('Full',kind,'quantile',quantile,'calibration error',quality,flush=True)
    result=dict(controller=controller,scale=scale,representation=representation,regressors=regressors,calibration=calibration,
                training_scope='All 4500 released vehicle rows; training teachers and trust options exclude the query physical image. Hash-disjoint internal calibration selects models. Public-audit stages fixed before test inference.')
    save(path,result);return result


def direct_audit():
    path=ROOT/'reports/v93_cumulative_validation.json'
    if path.exists():return json.loads(path.read_text())
    dev=load(CACHE/'vehicle_development.pkl');old=load(CACHE/'v87_posterior.pkl')['public_actions'];new=load(CACHE/'v96_weighted_bend.pkl')['public_actions']
    reports=[json.loads((ROOT/'reports'/name).read_text()) for name in ['v94_adaptive_posterior.json','v95_weighted_extent.json','v96_weighted_bend.json']]
    assert all(r['accepted'] for r in reports)
    ai=np.flatnonzero(dev['audit'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        before=np.array(list(pool.map(official,[(old[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        after=np.array(list(pool.map(official,[(new[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;gains=[reports[0]['gain'],reports[1]['additional_gain'],reports[2]['additional_gain']]
    assert abs(sum(gains)-delta.mean())<1e-9
    result=dict(baseline_v90=float(before.mean()),v93=float(after.mean()),combined_vehicle_audit_gain=float(delta.mean()),ci95=interval(delta,dev['groups'][dev['audit']]),audit_episodes=len(ai),
                retained_stages=[dict(name=name,additional_vehicle_audit_gain=g,report=r) for name,g,r in zip(['adaptive trust','weighted extent','weighted bend'],gains,reports)],
                rejected_duration=json.loads((ROOT/'reports/v97_duration.json').read_text()),
                hidden_score=None,overall_gain_unknown=True,target_two_overall_points_established=False,
                limitation='Same 1500 public vehicle audit episodes, reused across experiments; sequential increments verified directly as one combined policy. This is not a sealed holdout or an overall leaderboard score. Walking unchanged. Full-data refit is the standard deployment version of the validated procedure.')
    assert result['ci95'][0]>0;path.write_text(json.dumps(result,indent=2));return result


def query_context(kernel,rep):
    centered=kernel-kernel.mean(1)[:,None]-rep['mean'][None]+rep['overall']
    return np.clip(rep['scaler'].transform(rep['svd'].transform(centered)),-8,8).astype('f4')


def query_geometry(context,base):
    geometry=[]
    for a in base:
        r=radius(a);p=c.resampled(a,9)
        geometry.append(np.r_[p[1:].ravel()/np.tile([r,r,np.pi],8),np.log(r),np.log(len(a))])
    return np.c_[context,np.asarray(geometry)].astype('f4')


def main():
    torch.set_num_threads(3);start=time.monotonic();PROTECTED.mkdir(exist_ok=True)
    for src,dst in [('v94_adaptive_posterior','adaptive'),('v95_weighted_extent','extent'),('v96_weighted_bend','bend')]:
        shutil.copy2(CACHE/(src+'.pkl'),PROTECTED/(dst+'_controller.pkl'))
        shutil.copy2(ROOT/'reports'/(src+'.json'),PROTECTED/(dst+'_validation.json'))
    audit=direct_audit();print('Direct combined vehicle audit',audit['combined_vehicle_audit_gain'],audit['ci95'],flush=True)
    source=ROOT/'submission_v90_posterior_experimental.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha=='739f4624cb51c09dab146b93dec7048229dead86781085a24ec7db8268445e8a'
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    old={e['episode_id']:e['actions'] for e in payload['episodes']}
    with zipfile.ZipFile(ROOT/'submission_v85_cumulative_best_experimental.zip') as z:base85={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);ids=sorted(set(old)-walking);assert len(ids)==6815
    exp=Experiment();models=training(exp)
    # Verify generic inference is exactly the validation feature/decision path.
    bank=np.flatnonzero(np.arange(len(exp.rows))%3!=0);queries=np.flatnonzero(np.arange(len(exp.rows))%3==0)[:6]
    bank=np.array([i for i in bank if exp.hashes[i] not in set(exp.hashes[queries])])
    replaybase=[exp.rows[i]['actions'] for i in queries]
    a,x=options(exp,replaybase,queries,bank);b,y=query_options(replaybase,exp.kernel[np.ix_(queries,bank)],bank,[r['actions'] for r in exp.rows],exp.truth,[exp.rows[i]['instruction'] for i in queries])
    assert np.array_equal(x,y) and all(np.array_equal(aa,bb) for one,two in zip(a,b) for aa,bb in zip(one,two))
    assert np.allclose(query_geometry(query_context(exp.kernel[queries],models['representation']),replaybase),features(exp,np.arange(len(exp.rows)),queries,replaybase,models['representation']),atol=1e-7)
    del exp.kernel
    highmodel=load(ROOT/'.cache/v54_highres_vehicle.pkl');reference=highmodel['old'];text=reference['text_reference'];photo=reference['picture_reference'];high=highmodel['highres_reference']
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_test.npz') as z:
        hashes=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()));vectors=dict(zip(z['hashes'].tolist(),z['vectors']))
    instructions={};wanted=set(ids)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256((ROOT/'.cache/vehicle_visual_kernel_auto.pkl').read_bytes()).hexdigest()
    modelsha=hashlib.sha256((PROTECTED/'full_models.pkl').read_bytes()).hexdigest();cache=CACHE/'v93_test';cache.mkdir(exist_ok=True)
    updates={};max_replay=0.;gate_changes=0;refactions=[r['actions'] for r in exp.rows]
    for begin in range(0,len(ids),128):
        group=ids[begin:begin+128];path=cache/f'{begin:06d}.json'
        if path.exists():
            part=json.loads(path.read_text());assert part['source']==sha and part['model']==modelsha and part['ids']==group
        else:
            qt=exp.stage1['vectorizer'].transform(instructions[rid] for rid in group)
            picture=np.stack([np.load(folder/(hashes[rid]+'.npy'),allow_pickle=False) for rid in group])
            hi=np.stack([vectors[hashes[rid]] for rid in group]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True))
            kernel=(qt@text.T).toarray()+16*(picture@photo.T).astype('f8')+4*(hi@high.T).astype('f8')
            prior=[np.asarray(base85[rid]) for rid in group];incumbent=[np.asarray(old[rid]) for rid in group]
            candidates,confidence=query_options(prior,kernel,np.arange(len(refactions)),refactions,exp.truth,[instructions[rid] for rid in group])
            error=max(float(np.max(abs(aa-bb))) if aa.shape==bb.shape else float('inf') for aa,bb in zip(candidates[1],incumbent));assert error<1e-7,error
            context=query_context(kernel,models['representation']);gate=models['controller'];pred=gate['model'].predict(models['scale'].transform(np.c_[confidence,context]));choice=pred.argmax(1)
            choice=np.where(pred[np.arange(len(group)),choice]>gate['threshold'],choice,1)
            selected=[candidates[int(k)][i] for i,k in enumerate(choice)]
            actions=[aa if aa.shape==bb.shape and np.allclose(aa,bb,rtol=0,atol=1e-10) else blend(aa,c.resampled(bb,33),len(bb),.5) for aa,bb in zip(incumbent,selected)]
            x=query_geometry(context,prior)
            target_radius=np.array([radius(a) for a in prior])*np.exp(models['regressors']['extent'].predict(x).clip(-.5,.5))
            actions=[scale_route(aa,np.exp(np.clip(.5*np.log(r/radius(aa)),-.3,.3))) for aa,r in zip(actions,target_radius)]
            target_angle=np.array([endpoint_angle(a) for a in prior])+models['regressors']['bend'].predict(x).clip(-.25,.25)
            actions=[bend(aa,float(np.clip(.5*wrap(phi-endpoint_angle(aa)),-.15,.15))) for aa,phi in zip(actions,target_angle)]
            part=dict(source=sha,model=modelsha,ids=group,actions=[a.tolist() for a in actions],replay_error=error,gate_changed=int(np.sum(choice!=1)))
            temp=path.with_suffix('.upload');temp.write_text(json.dumps(part,separators=(',',':'),allow_nan=False));temp.replace(path)
        updates.update(zip(part['ids'],part['actions']));max_replay=max(max_replay,part['replay_error']);gate_changes+=part['gate_changed']
        if begin%1024==0:print('Cumulative V93 export',begin,'/',len(ids),'seconds',round(time.monotonic()-start),flush=True)
    changed=0
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in updates:e['actions']=updates[rid];changed+=int(e['actions']!=old[rid])
        else:assert e['actions']==old[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
    assert payload['split']=='test' and len(payload['episodes'])==15303 and len(updates)==6815 and changed>0
    assert {e['episode_id'] for e in payload['episodes']}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    output=ROOT/'submission_v93_cumulative_improved.zip'
    assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    evidence=dict(source=source.name,source_sha256=sha,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),model_sha256=modelsha,
                  walking_preserved=8488,vehicle_changed=changed,gate_changed=gate_changes,v90_replay_error=max_replay,measurement=audit,
                  full_model_calibration=dict(controller={k:v for k,v in models['controller'].items() if k!='model'},regressors=models['calibration']),
                  hidden_score=None,target_60_6_established=False,target_two_overall_points_established=False,
                  limitation='Retains confirmed V90 walking and vehicle foundation plus the three sequentially validated vehicle stages. Public audit is reused and vehicle-only; hidden overall gain unknown.')
    output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2));(PROTECTED/'retained.json').write_text(json.dumps(evidence,indent=2))
    progress=json.loads((ROOT/'reports/current_navigation_progress.json').read_text());progress.update(status='v93_ready_for_leaderboard',active_jobs={},latest_candidate=output.name,latest_candidate_sha256=evidence['output_sha256'],latest_candidate_live_score=None,
        retained_v93_stages=audit['retained_stages'],retained_v93_vehicle_audit_gain=audit['combined_vehicle_audit_gain'],next='Evaluate V93 on the leaderboard; preserve confirmed V90 until its score is known. Merge any later V86 trained walking output with retained vehicle predictions.')
    (ROOT/'reports/current_navigation_progress.json').write_text(json.dumps(progress,indent=2))
    print(json.dumps(dict(output=str(output),vehicle_changed=changed,walking_preserved=8488,combined_vehicle_audit_gain=audit['combined_vehicle_audit_gain'],seconds=round(time.monotonic()-start),hidden_score=None),indent=2),flush=True)

if __name__=='__main__':main()
