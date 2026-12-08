"""Match internal-holdout and public decoding before interpreting model gains."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.probe_v23_autoregressive_routes import RouteAR,generate,decode,official,blend_score
from tools.probe_v20_domain_utility import public_inputs
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c


def evaluate(task):
    row,base,likelihood,risk=task
    values=[c.score(base,row['actions'],metrics),c.score(likelihood,row['actions'],metrics),c.score(risk,row['actions'],metrics)]
    for weight in [.25,.5]:values.append(c.score(apply_route_blend(base,c.resampled(risk,9),len(risk),weight),row['actions'],metrics))
    return values


from vendor import worldnav_metrics as metrics


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];raw=public_inputs(rows);ids=[r['id'] for r in rows]
    generations=[]
    for name in ['v23_route_ar','v23_route_ar_metric_risk']:
        w=torch.load(ROOT/f'.cache/{name}.pt',map_location='cpu',weights_only=False);model=RouteAR().to(device);model.load_state_dict(w['state']);model.eval()
        x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device)
        tokens,logp=generate(model,x,beam=1);routes=decode(tokens[:,0],w['book']);generations.append(routes)
        print('Matched greedy public decoding complete',name,flush=True)
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();counts=book['counts'].numpy()
    base=[apply_route_blend(a,p[k],counts[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:p=z['paths'];counts=z['counts'];chosen=z['choice']
    base=[apply_route_blend(a,p[i,k],counts[i,k],.5) for i,(a,k) in enumerate(zip(base,chosen))]
    with ProcessPoolExecutor(max_workers=3) as pool:values=np.asarray(list(pool.map(evaluate,zip(rows,base,*generations),chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);groups=np.array([r['group'] for r in rows])[audit]
    delta=values[audit,2]-values[audit,1]
    options=[0,3,4,2];selected=options[int(values[tune][:,options].mean(0).argmax())]
    policy_delta=values[audit,selected]-values[audit,0]
    report=dict(raw_likelihood_greedy=float(values[audit,1].mean()),raw_minimum_risk_greedy=float(values[audit,2].mean()),raw_generator_gain=float(delta.mean()),raw_generator_ci95=interval(delta,groups),baseline_v21=float(values[audit,0].mean()),selected=selected,selected_weight={0:0.,2:1.,3:.25,4:.5}[selected],candidate=float(values[audit,selected].mean()),policy_gain_over_v21=float(policy_delta.mean()),policy_ci95=interval(policy_delta,groups),tuning=values[tune].mean(0).tolist(),audit=values[audit].mean(0).tolist(),
        scope='Exact same greedy decoding as internal training holdout, official paired public evaluation. Raw likelihood-to-risk generator gain and incremental gain over best V21 policy are distinct comparisons. Selection on tuning only; public audit reused and hidden score unknown.')
    c.atomic_json(ROOT/'reports/v25_matched_decoding.json',report)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('wb') as f:pickle.dump(dict(ids=ids,routes=generations,scores=values,base=base),f)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
