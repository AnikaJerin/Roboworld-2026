"""More distinct physical routes, wider posterior and language-grounded navigation cues."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v87_vehicle_posterior import policies
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official


def norm(x):
    x=np.asarray(x,dtype='f4');return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))


def main():
    torch.set_num_threads(3);start=time.monotonic()
    with (CACHE/'vehicle_development.pkl').open('rb') as f:dev=pickle.load(f)
    with (CACHE/'v87_posterior.pkl').open('rb') as f:base=pickle.load(f)['public_actions']
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    with (ROOT/'.cache/v54_highres_vehicle.pkl').open('rb') as f:model=pickle.load(f)
    old=model['old'];text=old['text_reference'];photo=old['picture_reference'];high=model['highres_reference']
    with np.load(ROOT/'.cache/v53_highres_base_vehicle.npz') as z:hashes=z['row_hashes'].tolist()
    with np.load(ROOT/'.cache/omnivla_vehicle_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];ground=z['features'].astype('f4')
    goal=norm(ground[:,:1024]);context=norm(ground[:,1024:2048])
    lookup={r['id']:i for i,r in enumerate(rows)};query=np.array([lookup[r['id']] for r in dev['rows']])
    fold=np.array([int(c.digest(('v32-outer:'+h).encode())[:8],16)%3 for h in hashes])
    p=(photo[query]@photo.T).astype('f8');h=(high[query]@high.T).astype('f8');t=(text[query]@text.T).toarray()
    kernels={'same_features':16*p+4*h+t,'higher_resolution':4*p+16*h+t,
             'grounded_goal':4*p+8*h+4*(goal[query]@goal.T)+4*(context[query]@context.T)+t}
    groups=[r['group'] for r in rows];references=[r['actions'] for r in rows];ti=np.flatnonzero(dev['tune']);ai=np.flatnonzero(dev['audit'])
    families={};options=[None];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        tuning.append(float(np.mean(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ti],chunksize=8)))))
        for name,kernel in kernels.items():
            kernel[fold[query,None]==fold[None,:]]=-np.inf
            ix=np.argpartition(kernel,-64,axis=1)[:,-64:]
            order=np.argsort(np.take_along_axis(kernel,ix,axis=1),axis=1)[:,::-1];ix=np.take_along_axis(ix,order,axis=1)
            scores=np.take_along_axis(kernel,ix,axis=1);families[name]=(ix,scores)
            proposed,choices=policies([base[i] for i in ti],ix[ti],scores[ti],references,
                                     temperatures=(.2,1.,2.),candidate_neighbors=8,candidate_groups=groups)
            for temp,actions,choice in zip([.2,1.,2.],proposed,choices):
                for w in [.1,.25,.5]:
                    candidate=[base[i] if int(k)==0 else blend(base[i],c.resampled(a,17),len(a),w) for i,a,k in zip(ti,actions,choice)]
                    score=float(np.mean(list(pool.map(official,[(a,dev['rows'][i]['actions']) for i,a in zip(ti,candidate)],chunksize=8))))
                    setting=dict(family=name,temperature=temp,blend=w,candidates=8,references=64)
                    options.append(setting);tuning.append(score);print('Distinct vehicle routes tuning',setting,score,flush=True)
        selected=int(np.argmax(tuning));setting=options[selected]
        if setting is None:actions=base
        else:
            ix,scores=families[setting['family']]
            proposed,choice=policies(base,ix,scores,references,temperatures=(setting['temperature'],),candidate_neighbors=8,candidate_groups=groups)
            actions=[a if int(k)==0 else blend(a,c.resampled(b,17),len(b),setting['blend']) for a,b,k in zip(base,proposed[0],choice[0])]
        oldscore=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
        newscore=np.array(list(pool.map(official,[(actions[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=newscore-oldscore;ci=interval(delta,dev['groups'][dev['audit']])
    report=dict(baseline_v90_vehicle=float(oldscore.mean()),candidate=float(newscore.mean()),gain=float(delta.mean()),ci95=ci,
                selected=setting,options=options,tuning=tuning,accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0),
                target_two_overall_points_established=False,seconds=round(time.monotonic()-start),
                scope='Sixty-four disjoint reference neighbors; eight distinct physical candidate routes plus extent-aligned copies. '
                      'Own initial image and instruction pretrained visual/goal features only. Tuning-only kernel/temperature/blend selection. '
                      'Exact paired historically reused public audit vs confirmed V90; hidden gain unknown.')
    (ROOT/'reports/v92_diverse_vehicle.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v92_diverse_vehicle.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions),f)
    print(json.dumps({k:v for k,v in report.items() if k not in ['options','tuning']},indent=2),flush=True)


if __name__=='__main__':main()
