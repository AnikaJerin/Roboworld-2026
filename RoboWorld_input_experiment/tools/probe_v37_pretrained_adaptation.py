"""Adapt strong navigation-pretrained route utilities using additional domain labels."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.probe_v20_domain_utility import representations,public_inputs
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,fit_kernel,predict_kernel,interval
from tools.export_v18_walking_heading import apply_route_blend

def score(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics) if weight else c.score(base,row['actions'],metrics)

def main():
    torch.set_num_threads(3);started=time.monotonic();rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());public=prior['rows'];lookup={r['id']:i for i,r in enumerate(rows)};qi=np.array([lookup[r['id']] for r in public])
    with np.load(ROOT/'.cache/v37_all_seen_base.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];basic=np.c_[z['navigation'].astype('f4'),z['language'].astype('f4'),z['lexical']];hashes=z['hashes']
    with np.load(ROOT/'.cache/omnivla_all_seen_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];assert np.array_equal(z['hashes'],hashes);raw=np.c_[basic,z['features'].astype('f4')]
    replay=float(np.max(abs(raw[qi]-public_inputs(public))));assert replay<1e-5,replay
    features,teacher=representations(raw,torch.device('cpu'));del raw
    excluded=set(hashes[qi]);qgroups={r['group'] for r in public};fit=np.array([i for i,r in enumerate(rows) if hashes[i] not in excluded and r['group'] not in qgroups])
    with np.load(ROOT/'.cache/v35_seen_metric_labels.npz') as z:labels=dict(zip(z['groups'].tolist(),z['labels']))
    y=np.stack([labels[rows[i]['group']] for i in fit]);residual=y-y.mean(1,keepdims=True)-teacher[fit]
    similarity=features[fit]@features[fit].T;query=features[qi]@features[fit].T
    model=fit_kernel(np.exp((similarity-1)/.05).astype('f8'),residual,10.)
    correction=predict_kernel(model,np.exp((query-1)/.05).astype('f8'))
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:baseline=pickle.load(f)
    assert baseline['ids']==[r['id'] for r in public];actions=baseline['base'];book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].numpy();counts=book['counts'].numpy();tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[(0.,0.)]+[(s,w) for s in [.25,.5,1.] for w in [.25,.5]];tuning=[];choices=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for strength,weight in options:
            choice=(teacher[qi]+strength*correction).argmax(1);choices.append(choice);tasks=[(public[i],actions[i],paths[choice[i]],counts[choice[i]],weight) for i in np.flatnonzero(tune)];value=float(np.mean(list(pool.map(score,tasks,chunksize=8))));tuning.append(value);print('Expanded pretrained adaptation',strength,weight,value,'seconds',round(time.monotonic()-started),flush=True)
        selected=int(np.argmax(tuning));choice=choices[selected];strength,weight=options[selected];candidate=np.array(list(pool.map(score,[(public[i],actions[i],paths[choice[i]],counts[choice[i]],weight) for i in np.flatnonzero(audit)],chunksize=8)))
        old=np.array(list(pool.map(score,[(public[i],actions[i],paths[choice[i]],counts[choice[i]],0.) for i in np.flatnonzero(audit)],chunksize=8)))
    gain=candidate-old;report=dict(baseline_v21=float(old.mean()),candidate=float(candidate.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),strength=strength,weight=weight,tuning=tuning,options=options,fit_queries=len(fit),feature_replay_error=replay,temperature=.05,alpha=10.,scope='Strong pretrained route-utility residual adaptation on 9261 additional released walking instructions; exact original evaluation images/groups excluded. Fixed earlier fit-only kernel hyperparameters. Selection on tuning and paired official historically reused audit; hidden transfer unknown.')
    c.atomic_json(ROOT/'reports/v37_pretrained_adaptation.json',report)
    with (ROOT/'.cache/v37_pretrained_adaptation.pkl').open('wb') as f:pickle.dump(dict(model=model,features=features[fit],fit_ids=[rows[i]['id'] for i in fit],report=report),f)
    np.savez_compressed(ROOT/'.cache/v37_pretrained_adaptation_public.npz',ids=[r['id'] for r in public],teacher=teacher[qi],correction=correction,choice=choice,baseline=old,candidate=candidate);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
