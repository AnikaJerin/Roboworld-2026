"""Test independently predicted turn/stop cues in complete-route selection.

Tuning chooses cue weights. Audit is scored only for the chosen policy.
The reference-based class filter is a diagnostic ceiling, never an export.
"""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.special import log_softmax
from tools.prepare_mobileclip_navigation import selected_rows
from tools.probe_v58_multimodal_routes import ROOT,c,metrics,interval,blend
from tools.probe_v68_structured_route_posterior import plan

def measure(task):
    row,anchor,prototype,count=task
    action=blend(anchor,prototype,int(count),.25)
    return c.score(action,row['actions'],metrics)

def main():
    torch.set_num_threads(2);start=time.monotonic();train,public=selected_rows(0)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True)
    proto=book['prototypes'].numpy();counts=np.clip(np.rint(book['counts'].numpy()),1,64).astype(int)
    actions=[c.decode(p,int(n)) for p,n in zip(proto,counts)]
    turn=np.array([plan(a) for a in actions]);stop=np.array([np.digitize(np.linalg.norm(c.integrate(a)[:,:2],axis=1).max(),[2.,5.]) for a in actions])
    priors=[]
    for labels,size in [(np.array([plan(r['actions']) for r in train]),7),(np.array([np.digitize(np.linalg.norm(c.integrate(r['actions'])[:,:2],axis=1).max(),[2.,5.]) for r in train]),3)]:
        freq=np.bincount(labels,minlength=size)+1;priors.append(np.log(freq/freq.sum()))
    with np.load(ROOT/'.cache/v73_perception_outputs.npz') as z:
        offset=int(z['public_offset']);assert z['ids'][offset:].tolist()==[r['id'] for r in public];logits=z['logits'][offset:];temp=z['temperatures']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:teacher=z['prediction'].copy()
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:teacher+=z['prediction']
    teacher=(teacher-teacher.mean(1,keepdims=True))/np.maximum(teacher.std(1,keepdims=True),1e-6)
    cues=[log_softmax(logits[:,:7]/temp[0],axis=1)-priors[0],log_softmax(logits[:,7:]/temp[1],axis=1)-priors[1]]
    shortlist=np.argsort(teacher,axis=1)[:,-64:];mask=np.ones_like(teacher,dtype=bool);mask[np.arange(len(public))[:,None],shortlist]=False
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:parents=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:anchors=[blend(a,p,int(n),1.) for a,p,n in zip(parents,z['paths'],z['counts'])];baseline=z['candidate'].copy()
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.flatnonzero(masks['tune']);audit=np.flatnonzero(masks['audit'])
    policies=[dict(turn_weight=a,stop_weight=b) for a in [0.,.25,.5,1.,2.] for b in [0.,.25,.5,1.,2.]]
    choices=[]
    for policy in policies:
        value=teacher+policy['turn_weight']*cues[0][:,turn]+policy['stop_weight']*cues[1][:,stop];value[mask]=-np.inf;choices.append(value.argmax(1))
    required=sorted({(int(i),int(choice[i])) for choice in choices for i in tune});cache={}
    with ProcessPoolExecutor(max_workers=3) as executor:
        tasks=[(public[i],anchors[i],proto[k],counts[k]) for i,k in required]
        for pair,score in zip(required,executor.map(measure,tasks,chunksize=8)):cache[pair]=score
        tuning=[float(np.mean([cache[int(i),int(choice[i])] for i in tune])) for choice in choices]
        # Exact incumbent is a separate candidate and can win tuning.
        incumbent_tune=float(np.mean([c.score(anchors[i],public[i]['actions'],metrics) for i in tune]));selected=int(np.argmax(tuning)) if max(tuning)>incumbent_tune else -1
        print('Perception cue tuning',dict(incumbent=incumbent_tune,best=max(tuning),selected=selected,policy=policies[selected] if selected>=0 else None),flush=True)
        if selected>=0:
            chosen=choices[selected];candidate=np.array(list(executor.map(measure,[(public[i],anchors[i],proto[chosen[i]],counts[chosen[i]]) for i in audit],chunksize=8)))
        else:chosen=np.full(len(public),-1);candidate=baseline.copy()
    extra=candidate-baseline;ci=interval(extra,np.array([r['group'] for r in public])[audit]);report=dict(policies=policies,tuning=tuning,incumbent_tuning=incumbent_tune,selected=selected,baseline_v63=float(baseline.mean()),candidate_walking=float(candidate.mean()),gain_vs_v63=float(extra.mean()),ci95_vs_v63=ci,seconds=round(time.monotonic()-start),export_supported=bool(selected>=0 and extra.mean()>=2 and ci[0]>0),scope='Own-image/instruction joint-encoder class likelihood ratios, corrected for training priors, fused with pretrained whole-route utility. Fixed top64 training-prototype support; cue weights chosen on tuning only. Actual .25 blended actions scored by official evaluator. Reused public common-parent audit; hidden transfer unknown.')
    c.atomic_json(ROOT/'reports/v74_perception_route_fusion.json',report);np.savez_compressed(ROOT/'.cache/v74_perception_route_fusion_public.npz',choice=chosen,candidate=candidate);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
