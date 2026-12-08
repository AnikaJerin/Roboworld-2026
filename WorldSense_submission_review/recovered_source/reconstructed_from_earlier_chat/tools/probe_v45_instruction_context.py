"""Ablate destination-only visual conditioning versus route-plan context."""
import argparse,json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v21_grounded_energy import energy
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_v20_domain_utility import public_inputs
from tools.probe_vehicle_visual_kernel import c,metrics,interval

def score(task):
    row,base,path,count=task
    return c.score(apply_route_blend(base,path,count,.5),row['actions'],metrics)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['headtail','full'],default='headtail');args=parser.parse_args();torch.set_num_threads(3)
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=prior['rows'];ids=[r['id'] for r in rows];raw=public_inputs(rows);alt=raw.copy()
    with np.load(ROOT/f'.cache/omnivla_public_grounding_inputs_{args.mode}.npz') as z:assert z['ids'].tolist()==ids;alt[:,-2113:]=z['features'].astype('f4')
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);proto=book['prototypes'].numpy();pc=book['counts'].numpy();base=[apply_route_blend(a,proto[k],pc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))];anchor=np.stack([c.resampled(a,9) for a in base])
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:paths=z['paths'];counts=z['counts'];old=z['scores'];expected=z['candidate']
    weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);new=energy(weights,alt,paths,counts,anchor);tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[0.,.25,.5,1.];tuning=[];choices=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for amount in options:
            choice=((1-amount)*old+amount*new).argmax(1);choices.append(choice);v=float(np.mean(list(pool.map(score,[(rows[i],base[i],paths[i,choice[i]],counts[i,choice[i]]) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(v);print('Instruction context',args.mode,amount,v,flush=True)
        option=int(np.argmax(tuning));choice=choices[option];candidate=np.array(list(pool.map(score,[(rows[i],base[i],paths[i,choice[i]],counts[i,choice[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    gain=candidate-expected;report=dict(mode=args.mode,context_weight=options[option],baseline_v40_walking_proxy=float(expected.mean()),candidate=float(candidate.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in rows])[audit]),tuning=tuning,scope='Only each query initial image and its own instruction are used. Alternative native navigation conditioning retains route-plan context rather than only destination tail. Fixed pretrained models and same candidate/decode contract as V21/V40 walking; tuning selects context ensemble, official paired historically reused audit. Hidden gain unknown.')
    c.atomic_json(ROOT/f'reports/v45_instruction_context_{args.mode}.json',report);np.savez_compressed(ROOT/f'.cache/v45_instruction_context_{args.mode}.npz',ids=ids,new_scores=new,choice=choice,candidate=candidate);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
