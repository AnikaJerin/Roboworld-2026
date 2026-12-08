"""Strong-prior domain adaptation of pretrained route utility; untouched audit labels."""
import argparse,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from tools.export_v18_walking_heading import ROOT,RouteUtility,apply_route_blend
from tools.prepare_mobileclip_navigation import selected_rows
from tools.prepare_navigation_route_utilities import pack,tensor_pack,utility
from tools.worldnav_metric_decision import Routes
from tools.paired_route_utility import paired_utility
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)


def representations(raw,device):
    hidden=[];pred=[]
    for family,xraw in [('navigation_pretrained_routes',raw[:,:1152]),('navigation_pretrained_routes_omnivla',raw)]:
        w=torch.load(ROOT/f'.cache/{family}.pt',map_location='cpu',weights_only=False)
        x=torch.tensor(np.clip((xraw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device)
        values=[]
        for state in w['states']:
            net=RouteUtility(x.shape[1]).to(device);net.load_state_dict(state);net.eval()
            with torch.inference_mode():
                h=torch.cat([net.net[:-1](b) for b in x.split(512)])
                hidden.append(normalize(h.cpu().numpy()))
                values.append(net.net[-1](h).cpu().numpy())
        pred.append(np.mean(values,axis=0))
    return normalize(np.concatenate(hidden,axis=1)),np.mean(pred,axis=0)


def public_inputs(rows):
    ids=[r['id'] for r in rows]
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:
        vectors=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    nav=np.stack([vectors[mapping[rid]] for rid in ids]).astype('f4')
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};language=z['vectors'][[lookup[rid] for rid in ids]].astype('f4')
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    lexical=(pre['svd'].transform(pre['vectorizer'].transform(r['instruction'] for r in rows))/pre['scale']).astype('f4')
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};ground=z['features'][[lookup[rid] for rid in ids]].astype('f4')
    return np.c_[nav,language,lexical,ground]


def score(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics)


def blended_pack(task):
    base,paths,counts=task
    return pack(Routes([apply_route_blend(base,p,n,.5) for p,n in zip(paths,counts)]))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--blend-aware',action='store_true');args=parser.parse_args()
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];ids=[r['id'] for r in rows]
    tune=np.array(prior['tune'],dtype=bool);audit=np.array(prior['audit'],dtype=bool);fit=~(tune|audit)
    # Neither tuning nor audit reference actions enter fitting or kernel selection.
    assert not np.any(fit&tune) and not np.any(fit&audit)
    features,teacher=representations(public_inputs(rows),device)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    pred=tensor_pack(pack(Routes([c.decode(p,int(n)) for p,n in zip(paths,counts)])),device)
    fit_ix=np.flatnonzero(fit);labels=[]
    if args.blend_aware:
        destination=ROOT/'.cache/v20_blend_fit_labels.npz'
        if destination.exists():
            with np.load(destination) as z:
                assert z['ids'].tolist()==[ids[i] for i in fit_ix]
                labels=z['labels']
        else:
            reference=pack(Routes([rows[i]['actions'] for i in fit_ix]))
            with ProcessPoolExecutor(max_workers=3) as pool:
                tasks=[(prior['actions'][i],paths,counts) for i in fit_ix]
                for j,packed in enumerate(pool.map(blended_pack,tasks,chunksize=2)):
                    p=tensor_pack(packed,device)
                    r={k:torch.tensor(v[j:j+1],device=device).expand(len(paths),*v.shape[1:]) for k,v in reference.items()}
                    labels.append(paired_utility(p,r).cpu().numpy())
                    if j%64==0:print('Actual deployed-blend fit labels',j,'/',len(fit_ix),flush=True)
            labels=np.asarray(labels);np.savez_compressed(destination,ids=[ids[i] for i in fit_ix],labels=labels)
        # A blend halves the candidate displacement; shrink prior utility contrast.
        teacher=teacher*.5
    else:
        for begin in range(0,len(fit_ix),16):
            ix=fit_ix[begin:begin+16];ref=tensor_pack(pack(Routes([rows[i]['actions'] for i in ix])),device)
            labels.extend(utility(pred,ref).cpu().numpy())
            if begin%128==0:print('Fit-only utility labels',begin,'/',len(fit_ix),flush=True)
    labels=np.asarray(labels);residual=labels-labels.mean(1,keepdims=True)-teacher[fit]
    groups=np.array([r['group'] for r in rows]);held=np.array([int(c.digest(('v20-domain-held:'+g).encode())[:8],16)%4==0 for g in groups[fit]])
    fi=np.flatnonzero(~held);hi=np.flatnonzero(held);best=-1;selected=None;history=[]
    similarity=features@features[fit].T
    for temperature in [.05,.2,1.]:
        kernel=np.exp((similarity-1)/temperature)
        for alpha in [.1,1.,10.,100.]:
            gram=kernel[np.ix_(fit_ix[fi],fi)].astype('f8');gram.flat[::len(gram)+1]+=alpha
            mean=residual[fi].mean(0);coef=cho_solve(cho_factor(gram,lower=True,check_finite=False),residual[fi]-mean,check_finite=False)
            value=teacher[fit_ix[hi]]+mean+kernel[np.ix_(fit_ix[hi],fi)]@coef
            k=value.argmax(1);sc=float(labels[hi,k].mean()*100)
            history.append(dict(temperature=temperature,alpha=alpha,fit_group_holdout_utility=sc))
            if sc>best:best=sc;selected=history[-1]
    t=selected['temperature'];alpha=selected['alpha'];kernel=np.exp((similarity-1)/t)
    gram=kernel[fit].astype('f8');gram.flat[::len(gram)+1]+=alpha;mean=residual.mean(0)
    coef=cho_solve(cho_factor(gram,lower=True,check_finite=False),residual-mean,check_finite=False).astype('f4')
    correction=mean+kernel@coef
    print('Domain correction selected',selected,flush=True)
    options=[(0.,.5)]+[(strength,blend) for strength in [.25,.5,1.] for blend in [.25,.5,.75]]
    choices=[(teacher+strength*correction).argmax(1) for strength,_ in options];values=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for (strength,blend),choice in zip(options,choices):
            tasks=[(rows[i],prior['actions'][i],paths[choice[i]],counts[choice[i]],blend) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(pool.map(score,tasks,chunksize=8))));values.append(value)
            print('Domain utility tuning',strength,blend,value,flush=True)
        chosen=int(np.argmax(values));audit_values=[]
        for option in [0,chosen]:
            choice=choices[option];blend=options[option][1]
            tasks=[(rows[i],prior['actions'][i],paths[choice[i]],counts[choice[i]],blend) for i in np.flatnonzero(audit)]
            audit_values.append(np.array(list(pool.map(score,tasks,chunksize=8))))
    delta=audit_values[1]-audit_values[0]
    report=dict(selected=selected,strength=options[chosen][0],blend=options[chosen][1],option=chosen,tuning=values,baseline_v19=float(audit_values[0].mean()),candidate=float(audit_values[1].mean()),gain=float(delta.mean()),ci95=interval(delta,groups[audit]),fit_episodes=int(fit.sum()),history=history,
        scope='Domain residual utility trained only on designated public fitting routes, hyperparameters on an internal physical-route holdout. Combination selected on tuning; official audit paired against V19 proxy. Public data reused; hidden transfer unknown.')
    family='v20_blend_utility' if args.blend_aware else 'v20_domain_utility'
    report['blend_aware_labels']=args.blend_aware
    report['teacher_scale']=.5 if args.blend_aware else 1.
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    with (ROOT/f'.cache/{family}.pkl').open('wb') as f:pickle.dump(dict(anchors=features[fit],coef=coef,mean=mean,report=report,fit_ids=np.array(ids)[fit]),f)
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',ids=ids,teacher=teacher,features=features,correction=correction,chosen=choices[chosen],baseline=audit_values[0],candidate=audit_values[1])
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)


if __name__=='__main__':main()
