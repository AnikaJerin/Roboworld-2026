"""Test nonlinear appearance kernels where the deployed vehicle model is linear."""
import argparse,itertools,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,baseline_data,fit_kernel,predict_kernel,apply_option,OPTIONS,interval
from tools.export_v18_walking_heading import couple_heading


def evaluate(task):
    row,v15,current,delta,active=task
    new=couple_heading(v15,apply_option(v15,delta,('xy',1.),1),.5) if active else current
    values=[c.score(current,row['actions'],metrics)]
    for weight in [.5,1.]:
        n=len(current);q=(1-weight)*c.resampled(current,n+1)+weight*c.resampled(new,n+1)
        values.append(c.score(c.decode(q,n),row['actions'],metrics))
    return values


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--additive',action='store_true');args=parser.parse_args()
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows)
    with (ROOT/'.cache/vehicle_visual_kernel_auto.pkl').open('rb') as f:current=pickle.load(f)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:pic=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    held_hashes={mapping[r['id']] for i,r in enumerate(rows) if not data['fit'][i]}
    fit=np.array([i for i,r in enumerate(rows) if data['fit'][i] and data['probability'][i]>=.5 and mapping[r['id']] not in held_hashes]);tune=np.flatnonzero(data['tune']);audit=np.flatnonzero(data['audit']);order=np.r_[fit,tune,audit];nf=len(fit);nt=len(tune)
    photo=[]
    for i in order:
        h=mapping[rows[i]['id']];parts=[*pic[h],nav[h]];photo.append(np.concatenate([p.astype('f4')/max(np.linalg.norm(p.astype('f4')),1e-8) for p in parts])/np.sqrt(3))
    photo=np.array(photo,dtype='f4');similarity=photo@photo[:nf].T
    text=data['x'][order];prior=data['points'][order]
    text_kernel=(text@text[:nf].T).toarray();prior_kernel=prior@prior[:nf].T
    old_kernel=text_kernel+16*similarity.astype('f8')+.25*prior_kernel
    old_delta=predict_kernel(current['model'],old_kernel[nf:]);support=np.clip((similarity[nf:].max(1)-current['support_threshold']+.05)/.05,0,1)
    old_actions=[]
    for i,d,s in zip(order[nf:],old_delta,support):
        a=apply_option(data['base'][i],d,OPTIONS[current['selection'][3]],s) if data['probability'][i]>=.5 else data['base'][i]
        old_actions.append(couple_heading(data['base'][i],a,.5))
    started=time.monotonic();history=[];best=-np.inf;selected=None;fitted=None
    with ProcessPoolExecutor(max_workers=3) as pool:
        candidates=[(.3,a,w) for a,w in itertools.product([3.,10.,30.],[.5,2.])] if args.additive else [(t,a,1.) for t,a in itertools.product([.03,.1,.3],[.3,3.,30.])]
        for temp,alpha,rbf_weight in candidates:
            kernel=text_kernel+16*rbf_weight*np.exp((similarity.astype('f8')-1)/temp)+.25*prior_kernel
            if args.additive:kernel+=16*similarity.astype('f8')
            model=fit_kernel(kernel[:nf],data['target'][fit],alpha);delta=predict_kernel(model,kernel[nf:nf+nt])
            tasks=[(rows[i],data['base'][i],a,d,data['probability'][i]>=.5) for i,a,d in zip(tune,old_actions[:nt],delta)]
            scores=np.array(list(pool.map(evaluate,tasks,chunksize=8)));choice=int(scores.mean(0).argmax());value=float(scores[:,choice].mean())
            item=dict(temperature=temp,alpha=alpha,rbf_weight=rbf_weight,additive=args.additive,blend=[0,.5,1.][choice],tuning=value,baseline_tuning=float(scores[:,0].mean()));history.append(item)
            print('Vehicle nonlinear appearance kernel',item,'seconds',round(time.monotonic()-started),flush=True)
            if value>best:best=value;selected=item;fitted=model
        kernel=text_kernel+16*selected['rbf_weight']*np.exp((similarity.astype('f8')-1)/selected['temperature'])+.25*prior_kernel
        if args.additive:kernel+=16*similarity.astype('f8')
        delta=predict_kernel(fitted,kernel[nf+nt:])
        scores=np.array(list(pool.map(evaluate,[(rows[i],data['base'][i],a,d,data['probability'][i]>=.5) for i,a,d in zip(audit,old_actions[nt:],delta)],chunksize=8)))
    choice=[0,.5,1.].index(selected['blend']);gain=scores[:,choice]-scores[:,0]
    physical=np.array([rows[i]['group'] for i in audit]);recording=np.array(['_'.join(rows[i]['id'].split('_')[:2]) for i in audit])
    report=dict(selected=selected,baseline_v19=float(scores[:,0].mean()),candidate=float(scores[:,choice].mean()),gain=float(gain.mean()),physical_ci95=interval(gain,physical),recording_ci95=interval(gain,recording),history=history,
        scope='Nonlinear image similarity replacing deployed linear photo kernel. Original image-disjoint fit/crossfit targets retained; tuning selects hyperparameters and blend. Exact V19 vehicle heading-coupled comparator; audit reused, live transfer unknown.')
    assert abs(report['baseline_v19']-65.16232563566713)<.001
    family='v20_vehicle_additive' if args.additive else 'v20_vehicle_rbf'
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    with (ROOT/f'.cache/{family}.pkl').open('wb') as f:pickle.dump(dict(model=fitted,selection=selected,report=report,picture_reference=photo[:nf],text_reference=text[:nf],prior_reference=prior[:nf],fit_ids=[rows[i]['id'] for i in fit]),f)
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',ids=[rows[i]['id'] for i in audit],scores=scores)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)


if __name__=='__main__':main()
