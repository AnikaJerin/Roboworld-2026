"""Evaluate complete-route utility selection over AR-generated coherent alternatives."""
import argparse,json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.export_v21_grounded_energy import energy
from tools.probe_v20_domain_utility import public_inputs
from tools.probe_v21_grounded_energy import evaluate
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--metric-risk',action='store_true');parser.add_argument('--onpolicy',action='store_true');args=parser.parse_args()
    if args.onpolicy:args.metric_risk=True
    torch.set_num_threads(3);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows']
    critic='v24_onpolicy_critic.pt' if args.onpolicy else 'v21_grounded_energy.pt'
    w=torch.load(ROOT/'.cache'/critic,map_location='cpu',weights_only=False)
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);proto=book['prototypes'].numpy();pc=book['counts'].numpy()
    base=[apply_route_blend(a,proto[k],pc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:p=z['paths'];nc=z['counts'];k=z['choice']
    base=[apply_route_blend(a,p[i,j],nc[i,j],.5) for i,(a,j) in enumerate(zip(base,k))]
    raw=public_inputs(rows)
    if args.metric_risk:
        from tools.probe_v23_autoregressive_routes import RouteAR,generate,decode
        actor='v24_route_ar_metric_risk.pt' if args.onpolicy else 'v23_route_ar_metric_risk.pt'
        risk=torch.load(ROOT/'.cache'/actor,map_location='cpu',weights_only=False)
        device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        model=RouteAR().to(device);model.load_state_dict(risk['state']);model.eval()
        x=torch.tensor(np.clip((raw-risk['mean'])/risk['scale'],-8,8).astype('f4'),device=device)
        sequences,logp=generate(model,x,beam=4);actions=decode(sequences.reshape(-1,10),risk['book'])
        ar=dict(ids=[r['id'] for r in rows],routes=[actions[i:i+4] for i in range(0,len(actions),4)],logp=logp,sequences=sequences)
        name='v24_actor_public_routes.pkl' if args.onpolicy else 'v23_metric_risk_public_routes.pkl'
        with (ROOT/'.cache'/name).open('wb') as f:pickle.dump(ar,f)
    else:
        with (ROOT/'.cache/v23_route_ar_public.pkl').open('rb') as f:ar=pickle.load(f)
    pool=[[hypotheses[0],a,*hypotheses] if args.onpolicy else [a,*hypotheses] for a,hypotheses in zip(base,ar['routes'])]
    paths=np.stack([[c.resampled(a,9) for a in group] for group in pool]).astype('f4');counts=np.array([[len(a) for a in group] for group in pool],dtype='f4')
    anchor=np.stack([c.resampled(group[0],9) for group in pool]);value=energy(w,raw,paths,counts,anchor);energy_choice=value.argmax(1)
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);tuning=[]
    options=[('retain',0.)]+[(decision,weight) for decision in ['mode','energy'] for weight in [.25,.5,1.]]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for decision,amount in options:
            chosen=energy_choice if decision=='energy' else np.full(len(rows),0 if args.onpolicy else 1,dtype=int)
            tasks=[(rows[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]],amount) for i in np.flatnonzero(tune)]
            score=float(np.mean(list(executor.map(evaluate,tasks,chunksize=8))));tuning.append(score);print('Generated-route utility selection',decision,amount,score,flush=True)
        decision,amount=options[int(np.argmax(tuning))];chosen=energy_choice if decision=='energy' else np.full(len(rows),0 if args.onpolicy else 1,dtype=int);scores=[]
        for weight in [0,amount]:
            tasks=[(rows[i],base[i],paths[i,chosen[i]],counts[i,chosen[i]],weight) for i in np.flatnonzero(audit)]
            scores.append(np.array(list(executor.map(evaluate,tasks,chunksize=8))))
    gain=scores[1]-scores[0];report=dict(weight=amount,decision=decision,metric_risk=args.metric_risk,onpolicy_critic=args.onpolicy,baseline_v21=float(scores[0].mean()),candidate=float(scores[1].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in rows])[audit]),tuning=tuning,options=options,baseline_retention_fraction=float(np.mean(chosen==(1 if args.onpolicy else 0))),scope='Reference-free learned expected-route-utility or autoregressive mode decision over novel generated routes plus current V21 proxy. Tuning only selects decision and blend; official paired public audit, reused and not a hidden-score guarantee.')
    family='v24_actor_critic' if args.onpolicy else ('v23_metric_route_decision' if args.metric_risk else 'v23_route_decision')
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    np.savez_compressed(ROOT/f'.cache/{family}.npz',chosen=chosen,paths=paths,counts=counts,scores=value)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
