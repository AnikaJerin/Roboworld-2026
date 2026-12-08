"""Test a small source-conditioned motion policy on the existing paired score cache."""
import json,pickle
import numpy as np
from tools.probe_source_specific_experts import ROOT,c
from tools.probe_latest_motion_categories import SETTINGS

def main():
    data=json.loads(open('/tmp/expanded_latest_walking.json').read());rows=data['rows']
    with np.load(ROOT/'reports/expanded_latest_motion_categories_scores.npz') as d:
        scores=d['scores'];fit=d['fit'];tune=d['tune'];audit=d['audit']
    with np.load(ROOT/'reports/expanded_motion_semantics.npz') as d:
        print('Semantic cache keys',d.files,flush=True)
        picture=d['visual'] if 'visual' in d.files else d['vision']
    picture=picture.reshape(len(rows),-1,384).mean(1)
    picture/=np.maximum(1e-8,np.linalg.norm(picture,axis=1,keepdims=True))
    with open('/tmp/source_specific_experts.pkl','rb') as f:bundle=pickle.load(f)
    source=bundle['classifier'].predict(picture*5)
    gains=scores-scores[:,:1];variants=[]
    for penalty in [0,.25,.5,1.]:
        policy={};chosen=np.zeros(len(rows),dtype=int)
        for name in np.unique(source):
            take=fit&(source==name)
            utility=gains[take].mean(0) if take.any() else np.zeros(scores.shape[1])
            utility[0]+=penalty
            policy[name]=int(utility.argmax());chosen[source==name]=policy[name]
        value=scores[np.arange(len(rows)),chosen]
        variants.append((float(value[tune].mean()),policy,chosen,penalty))
    baseline=(float(scores[tune,0].mean()),{name:0 for name in np.unique(source)},np.zeros(len(rows),dtype=int),None)
    best=max([baseline]+variants,key=lambda item:item[0]);selected=scores[np.arange(len(rows)),best[2]]
    delta=selected[audit]-scores[audit,0];group=np.array([r['group'] for r in rows])[audit]
    parts=[delta[group==g] for g in np.unique(group)];ix=np.random.default_rng(511).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(selected[audit].mean()),gain=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),policy={name:SETTINGS[k] for name,k in best[1].items()},penalty=best[3],fit_episodes=int(fit.sum()),tuning_episodes=int(tune.sum()),audit_episodes=int(audit.sum()),scope='Image-only source classifier; motion selection fit on disjoint cached fit groups, penalties chosen on tune. Public audit reused.')
    c.atomic_json(ROOT/'reports/source_motion_policy.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
