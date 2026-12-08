"""Measure image-only source routing independently of instruction wording."""
import json,pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from tools.probe_vehicle_visual_kernel import ROOT,c

def main():
    seen=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');unseen=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen')
    with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:a=dict(zip(z['ids'].tolist(),zip(z['hashes'].tolist(),z['vectors'][z['indices']])))
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:
        vectors=dict(zip(z['hashes'].tolist(),z['dino']));b={rid:(h,vectors[h]) for rid,h in zip(z['ids'].tolist(),z['row_hashes'].tolist())}
    x=[];y=[];hashes=[];selected={}
    for source,rows,inputs in [(0,seen,a),(1,unseen,b)]:
        for r in rows:
            h,v=inputs[r['id']]
            if h in selected:assert selected[h]==source;continue
            selected[h]=source;x.append(v);y.append(source);hashes.append(h)
    x=np.asarray(x,dtype='f4');x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8);x*=10;y=np.array(y);held=np.array([int(h[:8],16)%5==0 for h in hashes]);clf=LogisticRegression(C=1,max_iter=300).fit(x[~held],y[~held]);p=clf.predict_proba(x[held])[:,1]
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:old=pickle.load(f)
    allrows=seen+unseen;true=np.r_[np.zeros(len(seen)),np.ones(len(unseen))];gate=old['bundle']['gate'];gv=old['bundle']['gate_vectorizer'];textp=gate.predict_proba(gv.transform(r['instruction'] for r in allrows))[:,1]
    report=dict(unique_images=len(x),held_images=int(held.sum()),held_accuracy=float(np.mean((p>=.5)==y[held])),held_false_walk=int(((p<.5)&(y[held]==1)).sum()),held_false_vehicle=int(((p>=.5)&(y[held]==0)).sum()),full_text_routing_errors=int(((textp>=.5)!=true).sum()))
    folds=np.array([int(h[:8],16)%5 for h in hashes]);oof=np.zeros(len(x))
    for k in range(5):
        training=folds!=k;query=~training;model=LogisticRegression(C=1,max_iter=300).fit(x[training],y[training]);oof[query]=model.predict_proba(x[query])[:,1]
    mapping=dict(zip(hashes,oof));public_prob=np.array([mapping[(a if i<len(seen) else b)[r['id']][0]] for i,r in enumerate(allrows)])
    report['crossfit_source_accuracy']=float(np.mean((oof>=.5)==y));report['crossfit_source_errors']=int(((oof>=.5)!=y).sum())
    np.savez_compressed(ROOT/'.cache/v39_public_routing.npz',ids=[r['id'] for r in allrows],probability=public_prob)
    clf.fit(x,y)
    with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:test_ids=z['ids'].tolist();test=z['dino'][z['indices']].astype('f4')
    test/=np.maximum(np.linalg.norm(test,axis=1,keepdims=True),1e-8);prob=clf.predict_proba(test*10)[:,1]
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:walking=set(z['ids'].tolist())
    walk=np.array([rid in walking for rid in test_ids]);report['test_disagreements']=[dict(threshold=t,walking_to_vehicle=int((walk&(prob>=t)).sum()),vehicle_to_walking=int((~walk&(prob<=1-t)).sum())) for t in [.5,.9,.99,.999]]
    c.atomic_json(ROOT/'reports/v38_visual_routing.json',report)
    with (ROOT/'.cache/v38_visual_routing.pkl').open('wb') as f:pickle.dump(dict(model=clf,report=report),f)
    np.savez_compressed(ROOT/'.cache/v38_test_routing.npz',ids=test_ids,probability=prob);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
