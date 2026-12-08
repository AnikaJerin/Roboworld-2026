"""Compare training supervision with the official scorer on real, disjoint candidate pairs."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from vendor import worldnav_metrics as metrics

def score(task):
    points,count,reference=task
    return c.score(c.decode(points,int(np.clip(round(count),1,64))),reference,metrics)

def main():
    train,_=selected_rows(0)
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:
        held=z['held'];paths=z['candidates'];counts=z['counts'];labels=z['labels'];assert z['ids'][:len(train)].tolist()==[r['id'] for r in train]
    groups=sorted({train[i]['group'] for i in np.flatnonzero(held)},key=lambda s:c.digest(('utility-label-audit:'+s).encode()))[:64]
    seen=set();chosen=[]
    for i in np.flatnonzero(held):
        g=train[i]['group']
        if g in groups and g not in seen:chosen.append(i);seen.add(g)
    columns=[0,1,2,3,4,8,12,15]
    tasks=[(paths[i,j],counts[i,j],train[i]['actions']) for i in chosen for j in columns]
    with ProcessPoolExecutor(max_workers=2) as pool:official=np.array(list(pool.map(score,tasks,chunksize=8))).reshape(len(chosen),len(columns))
    proxy=labels[np.ix_(chosen,columns)]*100;chosen_proxy=proxy.argmax(1);chosen_official=official.argmax(1)
    report=dict(queries=len(chosen),pairs=official.size,mean_absolute_error=float(np.abs(proxy-official).mean()),max_absolute_error=float(np.abs(proxy-official).max()),bias=float((proxy-official).mean()),correlation=float(np.corrcoef(proxy.ravel(),official.ravel())[0,1]),best_candidate_agreement=float(np.mean(chosen_proxy==chosen_official)),official_score_of_proxy_choice=float(official[np.arange(len(chosen)),chosen_proxy].mean()),official_oracle=float(official.max(1).mean()),scope='Training-label fidelity check, 64 physical holdout queries, 8 coherent candidates per query. These are not test scores or improvements.')
    c.atomic_json(ROOT/'reports/route_utility_label_audit.json',report)
    np.savez_compressed(ROOT/'.cache/route_utility_label_audit.npz',indices=chosen,columns=columns,official=official,old_proxy=proxy)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
