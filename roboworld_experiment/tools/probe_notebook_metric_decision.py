"""Test the supplied notebook's score-based decision rule with existing cached inputs."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.preprocessing import normalize
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools import worldnav_metric_decision as decision
from vendor import worldnav_metrics as metrics

BANK=None

def initialize(actions):
    global BANK
    BANK=actions

def evaluate(task):
    row,base,indices,similarity,tau,beta=task
    weights=np.exp((similarity-similarity.max())/tau);weights/=weights.sum()
    references=[BANK[i] for i in indices]
    new=decision.decide(references,weights,base,beta)
    return c.score(new,row['actions'],metrics),new.tolist()

def neighbors(similarity,groups):
    top=np.argpartition(-similarity,128)[:128]
    top=top[np.argsort(-similarity[top])];seen=set();indices=[]
    for i in top:
        if groups[i] in seen:continue
        seen.add(groups[i]);indices.append(i)
        if len(indices)==16:break
    return np.array(indices)

def main():
    started=time.monotonic();train,public=selected_rows(0)
    validation=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    assert [r['id'] for r in public]==[r['id'] for r in validation['rows']]
    tune=np.flatnonzero(validation['tune']);audit=np.flatnonzero(validation['audit'])
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    x=normalize(pre['vectorizer'].transform(r['instruction'] for r in train));q=normalize(pre['vectorizer'].transform(r['instruction'] for r in public))
    active=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text())
    with np.load(active['path']) as d:
        assert d['ids'].tolist()==[r['id'] for r in train+public]
        picture=normalize(d['vision'][:,0].astype('f4'))
    groups=np.array([r['group'] for r in train]);neighbor_cache={}
    for alpha in [1.,.65]:
        values=[]
        for start in range(0,len(public),64):
            text=(q[start:start+64]@x.T).toarray()
            sim=alpha*text+(1-alpha)*(picture[len(train)+start:len(train)+start+64]@picture[:len(train)].T)
            for s in sim:
                ix=neighbors(s,groups);values.append((ix,s[ix]))
        neighbor_cache[alpha]=values
    del picture
    actions=[np.asarray(r['actions']) for r in train];baseline=np.array([c.score(a,r['actions'],metrics) for a,r in zip(validation['actions'],public)])
    settings=[];tuning=[];chosen=None;best=float(baseline[tune].mean())
    with ProcessPoolExecutor(max_workers=3,initializer=initialize,initargs=(actions,)) as pool:
        for alpha in [1.,.65]:
            for tau in [.03,.10]:
                for beta in [.6,.9]:
                    args=[(public[i],validation['actions'][i],*neighbor_cache[alpha][i],tau,beta) for i in tune]
                    scored=list(pool.map(evaluate,args,chunksize=4));mean=float(np.mean([s[0] for s in scored]))
                    settings.append((alpha,tau,beta));tuning.append(mean)
                    print('Notebook metric decision',settings[-1],'tuning',mean,'baseline',float(baseline[tune].mean()),'seconds',round(time.monotonic()-started,1),flush=True)
                    if mean>best:best=mean;chosen=settings[-1]
        if chosen:
            alpha,tau,beta=chosen
            scored=list(pool.map(evaluate,[(public[i],validation['actions'][i],*neighbor_cache[alpha][i],tau,beta) for i in audit],chunksize=4))
            scores=np.array([s[0] for s in scored]);paths=[s[1] for s in scored]
        else:scores=baseline[audit].copy();paths=None
    gain=scores-baseline[audit];labels=np.array([public[i]['group'] for i in audit]);parts=[gain[labels==g] for g in np.unique(labels)]
    ix=np.random.default_rng(179).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    report=dict(baseline=float(baseline[audit].mean()),candidate=float(scores.mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),chosen=chosen,settings=settings,tuning=tuning,seconds=time.monotonic()-started,scope='Notebook full-score proxy decision rule. Train-only physical-route-deduplicated neighbors; TFIDF and frozen initial-image features. Selection on existing tuning subset; official paired walking audit against 49.728 proxy, not exact V15. Public audit reused. No hidden-test gain claimed.')
    c.atomic_json(ROOT/'reports/notebook_metric_decision.json',report)
    c.atomic_json(ROOT/'.cache/notebook_metric_decision_audit.json',dict(report=report,ids=[public[i]['id'] for i in audit],actions=paths))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
