"""Learn stopping-radius distributions from extra released walking routes."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.probe_v20_domain_utility import representations,public_inputs
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,fit_kernel,predict_kernel,interval

def adjust(actions,value,kind,weight):
    if weight==0:return actions
    p=c.integrate(actions);old=np.linalg.norm(p[-1,:2]) if kind=='endpoint' else np.linalg.norm(p[:,:2],axis=1).max();ratio=np.exp(np.clip(value-np.log(max(.1,old)),-np.log(2),np.log(2)));p[:,:2]*=np.exp(weight*np.log(ratio));return c.decode(p,len(actions))

def score(task):
    row,actions,pred,options=task
    return [c.score(adjust(actions,pred[0 if kind=='extent' else 1],kind,w),row['actions'],metrics) for kind,w in options]

def main():
    torch.set_num_threads(3);rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');lookup={r['id']:r for r in rows};prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());public=prior['rows']
    with (ROOT/'.cache/v37_pretrained_adaptation.pkl').open('rb') as f:cache=pickle.load(f)
    features=cache['features'];fi=cache['fit_ids'];paths=[c.integrate(lookup[rid]['actions']) for rid in fi];target=np.log(np.maximum(.1,[[np.linalg.norm(p[:,:2],axis=1).max(),np.linalg.norm(p[-1,:2])] for p in paths]));q,_=representations(public_inputs(public),torch.device('cpu'))
    model=fit_kernel(np.exp((features@features.T-1)/.05).astype('f8'),target,10.);pred=predict_kernel(model,np.exp((q@features.T-1)/.05).astype('f8'))
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)
    assert base['ids']==[r['id'] for r in public];options=[('extent',0.)]+[(kind,w) for kind in ['extent','endpoint'] for w in [.25,.5,.75,1.]];tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(score,[(r,a,p,options) for r,a,p in zip(public,base['base'],pred)],chunksize=8)))
    choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0];truth=np.log(np.maximum(.1,[[np.linalg.norm(c.integrate(r['actions'])[:,:2],axis=1).max(),np.linalg.norm(c.integrate(r['actions'])[-1,:2])] for r in public]));report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),choice=choice,selected=options[choice],tuning=scores[tune].mean(0).tolist(),correlations=[float(np.corrcoef(pred[audit,i],truth[audit,i])[0,1]) for i in range(2)],fit_queries=len(fi),scope='Stopping model trained on extra released walking groups with all original public images excluded. Predicts endpoint radius separately from maximum extent, using navigation-pretrained representations. Tuning-only bounded scale blend; official paired reused audit against V21 walking proxy.')
    c.atomic_json(ROOT/'reports/v42_domain_stopping.json',report)
    with (ROOT/'.cache/v42_domain_stopping.pkl').open('wb') as f:pickle.dump(dict(model=model,features=features,fit_ids=fi,report=report),f)
    np.savez_compressed(ROOT/'.cache/v42_domain_stopping_public.npz',ids=base['ids'],prediction=pred,scores=scores);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
