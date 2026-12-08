"""Evaluate source-specific components without replacing the baseline route shape."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_source_specific_experts import ROOT,c,metrics,decode
from tools.dino_route_features import load_dino_images

OPTIONS=[('baseline',0)]+[(name,w) for name in ['extent','endpoint_radius','endpoint_xy','heading','duration'] for w in [.25,.5,1.]]

def variant(actions,value,option):
    kind,w=option
    if kind=='baseline':return actions
    predicted,n=decode(value);p=c.integrate(actions);count=len(actions)
    if kind in ['extent','endpoint_radius']:
        if kind=='extent':
            wanted=np.linalg.norm(predicted[:,:2],axis=1).max();actual=np.linalg.norm(p[:,:2],axis=1).max()
        else:wanted=np.linalg.norm(predicted[-1,:2]);actual=np.linalg.norm(p[-1,:2])
        ratio=np.clip(wanted/max(.1,actual),.5,2.)
        p[:,:2]*=(1-w)+w*ratio
    elif kind=='endpoint_xy':
        displacement=predicted[-1,:2]-p[-1,:2]
        p[:,:2]+=w*np.linspace(0,1,len(p))[:,None]*displacement
    elif kind=='heading':
        yaw=np.interp(np.linspace(0,1,len(p)),np.linspace(0,1,len(predicted)),predicted[:,2])
        p[:,2]+=w*np.arctan2(np.sin(yaw-p[:,2]),np.cos(yaw-p[:,2]))
    elif kind=='duration':count=int(np.clip(round((1-w)*count+w*n),1,64))
    return c.decode(p,count)

def evaluate(task):
    row,a,v=task
    return [c.score(variant(a,v,o),row['actions'],metrics) for o in OPTIONS]

def main():
    with open('/tmp/source_specific_experts.pkl','rb') as f:bundle=pickle.load(f)
    data=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=data['rows']
    images=load_dino_images('val_seen',{r['id'] for r in rows},ROOT,grid=4)
    picture=np.stack([images[r['id']][1].reshape(16,384).mean(0) for r in rows])
    picture/=np.maximum(1e-8,np.linalg.norm(picture,axis=1,keepdims=True))
    labels=bundle['classifier'].predict(picture*5)
    x=bundle['vectorizer'].transform(r['instruction'] for r in rows)
    values=np.zeros((len(rows),54))
    for name,model in bundle['experts'].items():
        take=labels==name;values[take]=model.predict(x[take])
    with ProcessPoolExecutor(max_workers=4) as pool:scores=np.array(list(pool.map(evaluate,zip(rows,data['actions'],values),chunksize=8)))
    tune=np.array(data['tune']);audit=np.array(data['audit']);choice=int(scores[tune].mean(0).argmax())
    difference=scores[audit,choice]-scores[audit,0]
    group=np.array([r['group'] for r in rows])[audit];parts=[difference[group==g] for g in np.unique(group)]
    ix=np.random.default_rng(112).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(difference.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),choice=OPTIONS[choice],tuning=dict(zip(map(str,OPTIONS),scores[tune].mean(0).tolist())),audit=dict(zip(map(str,OPTIONS),scores[audit].mean(0).tolist())),scope='Component-only source expert correction; selection on tuning groups, paired official audit reused. Source classification from initial RGB only.')
    c.atomic_json(ROOT/'reports/source_component_correction.json',report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
