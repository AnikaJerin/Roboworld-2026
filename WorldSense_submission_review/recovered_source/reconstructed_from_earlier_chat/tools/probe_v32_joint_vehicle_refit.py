"""Expand both stages with nested image-disjoint route-error supervision."""
import argparse,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.linear_model import Ridge
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,baseline_data,fit_kernel,predict_kernel,apply_option,interval
from tools.probe_v15_vehicle_fidelity import encode,route
from tools.export_v18_walking_heading import couple_heading

def corrected(base,delta,count_weight=0.):
    a=couple_heading(base,apply_option(base,delta[:24],('xy',1.),1),.5)
    if count_weight:
        n=int(np.clip(round(len(base)+count_weight*delta[24]*16),1,64))
        a=c.decode(c.resampled(a,n+1),n)
    return a

def evaluate(task):
    row,old,new,delta,active=task
    choices=[corrected(new,delta,w) if active else old for w in [0.,.5,1.]]
    return [c.score(a,row['actions'],metrics) for a in [old,*choices]]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--interaction',action='store_true');parser.add_argument('--visual-routing',action='store_true');parser.add_argument('--rbf',action='store_true');parser.add_argument('--goal',action='store_true');parser.add_argument('--highres',action='store_true');parser.add_argument('--base-highres',action='store_true');parser.add_argument('--highres-weight',type=float,default=4.);parser.add_argument('--highres-interaction',action='store_true');args=parser.parse_args();highres_family='v53_highres_base_vehicle' if args.base_highres else 'v52_highres_vehicle';family=highres_family if args.highres else ('v43_rbf_vehicle' if args.rbf else ('v44_goal_vehicle' if args.goal else ('v39_visual_routing_vehicle' if args.visual_routing else ('v36_interaction_vehicle' if args.interaction else 'v32_joint_vehicle'))))
    if args.highres_interaction:
        assert args.highres and args.base_highres and args.visual_routing
        family='v59_joint_highres_instruction'
    if args.highres and args.highres_weight!=4.:family+=f'_w{args.highres_weight:g}'
    started=time.monotonic();rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows)
    with (ROOT/'.cache/vehicle_visual_kernel_auto.pkl').open('rb') as f:old=pickle.load(f)
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage1=pickle.load(f)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:
        pic=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    hashes=np.array([mapping[r['id']] for r in rows]);groups=np.array([r['group'] for r in rows]);active=data['probability']>=.5
    photo=np.array([np.concatenate([p.astype('f4')/max(np.linalg.norm(p.astype('f4')),1e-8) for p in [*pic[h],nav[h]]])/np.sqrt(3) for h in hashes],dtype='f4')
    text=data['x'];fixed_kernel=(text@text.T).toarray()+16*(photo@photo.T).astype('f8')
    anchors,_=c.predict_calibration_v2(stage1['bundle'],rows,stage1['configs']);y=np.stack([encode(r) for r in rows]);truth=np.stack([c.resampled(r['actions'],9) for r in rows])
    newactive=active.copy();fitactive=active.copy()
    if args.visual_routing:
        with np.load(ROOT/'.cache/v39_public_routing.npz') as z:probability=dict(zip(z['ids'].tolist(),z['probability']))
        newactive|=np.array([probability[r['id']]>=.99 for r in rows]);fitactive[:]=True
        values=stage1['bundle']['model'].predict(stage1['bundle']['vectorizer'].transform(r['instruction'] for r in rows))
        anchors=[c.apply_calibration(v,stage1['configs']['unseen']) for v in values]
    held=np.flatnonzero(data['tune']|data['audit']);idx={r['id']:i for i,r in enumerate(rows)};oldfit=np.array([idx[r] for r in old['fit_ids']]);prior=data['points']
    old_delta=predict_kernel(old['model'],fixed_kernel[np.ix_(held,oldfit)]+.25*(prior[held]@prior[oldfit].T))
    if args.interaction:
        fixed_kernel+=16*(text@text.T).toarray()*(photo@photo.T).astype('f8')
    if args.rbf:
        similarity=(photo@photo.T).astype('f8');fixed_kernel=(text@text.T).toarray()+16*np.exp((similarity-1)/.3)
    if args.goal:
        with np.load(ROOT/'.cache/omnivla_vehicle_grounding_inputs.npz') as z:
            assert z['ids'].tolist()==[r['id'] for r in rows];g=z['features'].astype('f4')
        blocks=[g[:,:1024],g[:,1024:2048],g[:,2048:]];ground=np.concatenate([b/np.maximum(1e-8,np.linalg.norm(b,axis=1,keepdims=True)) for b in blocks],1)/np.sqrt(3);fixed_kernel+=4*(ground@ground.T).astype('f8')
    if args.highres:
        with np.load(ROOT/f'.cache/{highres_family}.npz') as z:
            assert z['ids'].tolist()==[r['id'] for r in rows];vectors=dict(zip(z['hashes'].tolist(),z['vectors']));highres=np.stack([vectors[h] for h in z['row_hashes'].tolist()]).astype('f4')
        highres/=np.maximum(1e-8,np.linalg.norm(highres,axis=1,keepdims=True));high_similarity=(highres@highres.T).astype('f8');fixed_kernel+=args.highres_weight*high_similarity
        if args.highres_interaction:fixed_kernel+=8*(text@text.T).toarray()*high_similarity
    old_actions=[couple_heading(data['base'][i],apply_option(data['base'][i],d,('xy',1.),1),.5) if active[i] else data['base'][i] for i,d in zip(held,old_delta)]
    fold=np.array([int(c.digest(('v32-outer:'+str(h)).encode())[:8],16)%3 for h in hashes]);inner=np.array([int(c.digest(('v32-inner:'+str(h)).encode())[:8],16)%5 for h in hashes])
    prediction=np.zeros((len(rows),25));newbase={};history=[]
    for k in range(3):
        query=held[fold[held]==k];qh=set(hashes[query]);qg=set(groups[query]);fit=np.array([i for i in range(len(rows)) if fitactive[i] and hashes[i] not in qh and groups[i] not in qg])
        model=Ridge(alpha=3).fit(text[fit],y[fit]);encoded=model.predict(text[query]);newbase.update({i:route(anchors[i],v) if newactive[i] else data['base'][i] for i,v in zip(query,encoded)})
        oof=np.zeros((len(fit),29))
        for j in range(5):
            h=inner[fit]==j;f=fit[~h];q=fit[h]
            assert not set(hashes[f])&set(hashes[q])
            oof[h]=Ridge(alpha=3).fit(text[f],y[f]).predict(text[q])
        base=[route(anchors[i],v) for i,v in zip(fit,oof)]
        fitprior=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in base]);queryprior=np.stack([(c.resampled(newbase[i],9)[1:]/[9.5,9.5,2]).ravel() for i in query])
        target=np.c_[np.stack([((truth[i]-c.resampled(a,9))[1:]/[9.5,9.5,2]).ravel() for i,a in zip(fit,base)]),[(len(rows[i]['actions'])-len(a))/16 for i,a in zip(fit,base)]]
        model=fit_kernel(fixed_kernel[np.ix_(fit,fit)]+.25*(fitprior@fitprior.T),target,3. if args.rbf else 30.)
        prediction[query]=predict_kernel(model,fixed_kernel[np.ix_(query,fit)]+.25*(queryprior@fitprior.T))
        item=dict(fold=k,fit_queries=len(fit),evaluation_queries=len(query),seconds=round(time.monotonic()-started,1));history.append(item);print(item,flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        scores=np.array(list(pool.map(evaluate,[(rows[i],a,newbase[i],prediction[i],newactive[i]) for i,a in zip(held,old_actions)],chunksize=8)))
    tuning=data['tune'][held];audit=data['audit'][held];choice=int(scores[tuning].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    assert abs(scores[audit,0].mean()-65.16232563566713)<1e-5
    report=dict(baseline_vehicle=float(scores[audit,0].mean()),candidate_vehicle=float(scores[audit,choice].mean()),gain=float(gain.mean()),physical_ci95=interval(gain,groups[held][audit]),recording_ci95=interval(gain,np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in held[audit]])),choice=choice,count_weights=[None,0.,.5,1.],tuning=scores[tuning].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),folds=history,scope='Nested cross-fit expanded route predictor and visual error model. Fixed kernel hyperparameters; count correction chosen on tuning. Every evaluated query group and initial-image hash excluded from its fitted model. Cross-validation on historically reused public data, not a new sealed audit; hidden gain unknown.')
    report['interaction']=args.interaction
    report['visual_routing']=args.visual_routing;report['routing_repairs']=int((newactive&~active&data['audit']).sum())
    if args.highres:report['highres_weight']=args.highres_weight;report['highres_family']=highres_family
    if args.highres_interaction:
        with np.load(ROOT/'.cache/v53_highres_base_vehicle_public.npz') as z:
            assert z['ids'].tolist()==[rows[i]['id'] for i in held];v54=z['scores'][:,3]
        delta=scores[audit,choice]-v54[audit]
        report.update(highres_interaction_weight=8.,baseline_v54_cv=float(v54[audit].mean()),gain_vs_v54=float(delta.mean()),v54_physical_ci95=interval(delta,groups[held][audit]),v54_recording_ci95=interval(delta,np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in held[audit]])),v54_tuning=float(v54[tuning].mean()))
    if args.rbf or args.goal or args.highres:
        with np.load(ROOT/'.cache/v39_visual_routing_vehicle_public.npz') as z:
            assert z['ids'].tolist()==[rows[i]['id'] for i in held];v40=z['scores'][:,3]
        delta=scores[audit,choice]-v40[audit];report.update(baseline_v40_cv=float(v40[audit].mean()),gain_vs_v40=float(delta.mean()),v40_physical_ci95=interval(delta,groups[held][audit]),v40_recording_ci95=interval(delta,np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in held[audit]])),v40_tuning=float(v40[tuning].mean()),rbf=args.rbf,goal=args.goal,highres=args.highres)
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',ids=[rows[i]['id'] for i in held],scores=scores,delta=prediction[held]);c.atomic_json(ROOT/f'reports/{family}_refit.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
