"""Ground the exact V15 vehicle branch in initial RGB with cross-fitted error supervision."""
import argparse,json,pickle,itertools,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.linear_model import Ridge
from tools.probe_v15_vehicle_fidelity import ROOT,c,metrics,TAG,encode,route

OPTIONS=[('retain',0)]+[(mode,w) for mode in ['xy','all','shape','guard_xy','guard_all','guard_shape'] for w in [.25,.5,1.]]

def update(actions,delta,option):
    mode,weight=option
    if mode=='retain':return actions
    p=c.integrate(actions);change=np.pad(delta.reshape(8,3),((1,0),(0,0)))*[9.5,9.5,2]
    if mode=='xy':change[:,2]=0
    q=p.copy()
    for axis in range(3):q[:,axis]+=weight*np.interp(np.linspace(0,1,len(q)),np.linspace(0,1,9),change[:,axis])
    if mode=='shape':
        old=max(.1,np.linalg.norm(p[:,:2],axis=1).max());new=max(.1,np.linalg.norm(q[:,:2],axis=1).max());q[:,:2]*=old/new
    return c.decode(q,len(actions))

def apply_option(actions,delta,option,support):
    mode,weight=option
    if mode.startswith('guard_'):
        if support<=0:return actions
        return update(actions,delta*support,(mode[6:],weight))
    return update(actions,delta,option)

def evaluate(task):
    row,old,delta,active,support=task
    return [c.score(apply_option(old,delta,option,support) if active else old,row['actions'],metrics) for option in OPTIONS]

def baseline_data(rows):
    destination=ROOT/'.cache/vehicle_visual_baseline.pkl'
    if destination.exists():
        with open(destination,'rb') as f:return pickle.load(f)
    with open(ROOT/'.cache/v15_vehicle_fidelity.pkl','rb') as f:old=pickle.load(f)
    groups=sorted({r['group'] for r in rows},key=lambda g:c.digest((TAG+g).encode()))
    fitting=set(groups[:128]+groups[256:1000]);tuning=set(groups[128:256])
    fit=np.array([r['group'] in fitting for r in rows]);tune=np.array([r['group'] in tuning for r in rows]);audit=~(fit|tune)
    x=old['vectorizer'].transform(r['instruction'] for r in rows);encoded=old['ridge'].predict(x)
    anchors,probability=c.predict_calibration_v2(old['bundle'],rows,old['configs'])
    base=[route(a,v) if p>=.5 else a for a,v,p in zip(anchors,encoded,probability)]
    y=np.stack([encode(r) for r in rows]);crossfit=encoded.copy()
    fold=np.array([int(c.digest(('vehicle-error-crossfit:'+r['group']).encode())[:8],16)%5 for r in rows])
    for k in range(5):
        train=fit&(fold!=k);held=fit&(fold==k)
        model=Ridge(alpha=3).fit(x[train],y[train]);crossfit[held]=model.predict(x[held])
    oof=[route(a,v) if p>=.5 else a for a,v,p in zip(anchors,crossfit,probability)]
    target=np.stack([((c.resampled(r['actions'],9)-c.resampled(a,9))[1:]/[9.5,9.5,2]).ravel() for r,a in zip(rows,oof)])
    points=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in oof])
    for i in np.flatnonzero(~fit):points[i]=(c.resampled(base[i],9)[1:]/[9.5,9.5,2]).ravel()
    result=dict(ids=[r['id'] for r in rows],fit=fit,tune=tune,audit=audit,x=x,base=base,probability=probability,target=target,points=points)
    with destination.open('wb') as f:pickle.dump(result,f)
    return result

def fit_kernel(kernel,target,alpha):
    mean=kernel.mean(0);overall=float(mean.mean());centered=kernel-mean[None]-mean[:,None]+overall
    centered.flat[::len(centered)+1]+=alpha;ymean=target.mean(0)
    coef=cho_solve(cho_factor(centered,lower=True,check_finite=False),target-ymean,check_finite=False)
    return dict(coef=coef,mean=mean,overall=overall,ymean=ymean)

def predict_kernel(model,kernel):
    return model['ymean']+(kernel-kernel.mean(1)[:,None]-model['mean'][None]+model['overall'])@model['coef']

def interval(gain,labels):
    parts=[gain[labels==g] for g in np.unique(labels)];ix=np.random.default_rng(1829).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    return np.quantile(boot,[.025,.975]).tolist()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--representation',choices=['mixed','nomad','all','auto'],default='mixed');args=parser.parse_args()
    family='vehicle_visual_kernel' if args.representation=='mixed' else 'vehicle_visual_kernel_'+args.representation
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows);assert data['ids']==[r['id'] for r in rows]
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:
        pictures=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    navigation={};nav_mapping={}
    if args.representation!='mixed':
        with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:navigation=dict(zip(z['hashes'].tolist(),z['vectors']));nav_mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    available=np.array([r['id'] in mapping for r in rows])
    if args.representation!='mixed':available&=np.array([r['id'] in nav_mapping for r in rows])
    assert args.pilot or available.all(),f'Initial RGBs incomplete: {available.sum()}/4500'
    held_hashes={mapping[r['id']] for i,r in enumerate(rows) if available[i] and not data['fit'][i]}
    fit=np.array([i for i,r in enumerate(rows) if available[i] and data['fit'][i] and data['probability'][i]>=.5 and mapping[r['id']] not in held_hashes])
    tune=np.flatnonzero(available&data['tune']);audit=np.flatnonzero(available&data['audit'])
    assert len(fit)>=90 and len(tune)>=15,'Too few recovered physical routes for a meaningful visual pilot'
    chosen_rows=np.r_[fit,tune,audit];nf=len(fit);nt=len(tune)
    def photo_features(representation):
        output=[]
        for i in chosen_rows:
            rid=rows[i]['id'];d,v=pictures[mapping[rid]];parts=[]
            if representation in ('mixed','all'):parts.extend([d,v])
            if representation in ('nomad','all'):
                assert nav_mapping[rid]==mapping[rid],'Navigation/image feature hashes differ';parts.append(navigation[nav_mapping[rid]])
            parts=[value.astype('f4')/max(1e-8,np.linalg.norm(value.astype('f4'))) for value in parts]
            output.append(np.concatenate(parts)/np.sqrt(len(parts)))
        return np.array(output,dtype='f4')
    text=data['x'][chosen_rows];prior=data['points'][chosen_rows]
    text_kernel=(text@text[:nf].T).toarray();prior_kernel=prior@prior[:nf].T
    target=data['target'][fit];baseline_tune=np.array([c.score(data['base'][i],rows[i]['actions'],metrics) for i in tune]);best=float(baseline_tune.mean());selection=None;fitted=None;results=[];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for representation in (['mixed','nomad','all'] if args.representation=='auto' else [args.representation]):
            picture=photo_features(representation);image_kernel=(picture@picture[:nf].T).astype('f8')
            fit_hashes=np.array([mapping[rows[i]['id']] for i in fit]);neighbors=image_kernel[:nf].copy();neighbors[fit_hashes[:,None]==fit_hashes[None,:]]=-1
            support_threshold=float(np.quantile(neighbors.max(1),.05));support=np.clip((image_kernel.max(1)-support_threshold+.05)/.05,0,1)
            for image_weight,alpha in itertools.product([4.,12.],[3.,30.]):
                kernel=text_kernel+image_weight**2*image_kernel+.25*prior_kernel
                model=fit_kernel(kernel[:nf],target,alpha);prediction=predict_kernel(model,kernel[nf:nf+nt])
                scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],d,data['probability'][i]>=.5,s) for i,d,s in zip(tune,prediction,support[nf:nf+nt])],chunksize=8)))
                option=int(scores.mean(0).argmax());mean=float(scores[:,option].mean());results.append(dict(representation=representation,image_weight=image_weight,alpha=alpha,option=OPTIONS[option],tuning=mean))
                print('Vehicle RGB kernel',results[-1],'baseline',float(baseline_tune.mean()),'fit queries',nf,'tune queries',nt,'seconds',round(time.monotonic()-started,1),flush=True)
                if mean>best+.001:best=mean;selection=(representation,image_weight,alpha,option);fitted=model;selected_support_threshold=support_threshold
        if args.pilot:
            report=dict(pilot=True,available_episodes=int(available.sum()),fit_queries=nf,tuning_queries=nt,baseline_tuning=float(baseline_tune.mean()),best_tuning=best,selection=None if selection is None else [*selection[:3],OPTIONS[selection[3]]],candidates=results,scope='Tuning-only pilot on recovered initial images. Audit candidate scores not inspected. No submission or live gain claimed.')
            c.atomic_json(ROOT/f'reports/{family}_pilot.json',report);print(json.dumps(report,indent=2),flush=True);return
        baseline=np.array([c.score(data['base'][i],rows[i]['actions'],metrics) for i in audit])
        assert abs(baseline.mean()-61.75025169083734)<1e-5,'Exact V15 vehicle comparator not reproduced'
        if selection is None:selected=baseline.copy();prediction=np.zeros((len(audit),24))
        else:
            representation,image_weight,alpha,option=selection;picture=photo_features(representation);image_kernel=(picture@picture[:nf].T).astype('f8');kernel=text_kernel+image_weight**2*image_kernel+.25*prior_kernel;prediction=predict_kernel(fitted,kernel[nf+nt:])
            support=np.clip((image_kernel.max(1)-selected_support_threshold+.05)/.05,0,1)
            scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],d,data['probability'][i]>=.5,s) for i,d,s in zip(audit,prediction,support[nf+nt:])],chunksize=8)));selected=scores[:,option]
    gain=selected-baseline;physical=np.array([rows[i]['group'] for i in audit]);recording=np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in audit])
    report=dict(vehicle_baseline=float(baseline.mean()),vehicle_candidate=float(selected.mean()),vehicle_gain=float(gain.mean()),physical_ci95=interval(gain,physical),recording_ci95=interval(gain,recording),selection=None if selection is None else [*selection[:3],OPTIONS[selection[3]]],fit_queries=nf,audit_queries=len(audit),candidates=results,walking='Exact confirmed V15 walking predictions will be preserved',scope='Initial-RGB plus instruction/route-prior kernel trained on cross-fitted vehicle prediction errors. New visual fitting excludes exact initial-image overlaps with held groups. Exact current V15 vehicle comparator; public audit reused, hidden score unknown.')
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    with (ROOT/f'.cache/{family}.pkl').open('wb') as f:pickle.dump(dict(report=report,model=fitted,selection=selection,support_threshold=None if selection is None else selected_support_threshold,fit_ids=[rows[i]['id'] for i in fit],text_reference=text[:nf],picture_reference=picture[:nf],prior_reference=prior[:nf]),f)
    np.savez_compressed(ROOT/f'.cache/{family}_audit.npz',ids=np.array([rows[i]['id'] for i in audit]),baseline=baseline,selected=selected,prediction=prediction)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
