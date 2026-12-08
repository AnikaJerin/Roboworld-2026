"""Bayes action under the trained six-mode walking posterior, anchored to V93."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,load,baseline,calibration_fit
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack,blend
from tools.probe_cumulative_selection import proxy,official
from tools.probe_vehicle_visual_kernel import c,interval
from spatialforge_v86.heading import utility


def select(data,temp):
    actions=data['actions'];n=len(actions);flat=[a for modes in actions for a in modes]
    packed=tensor_pack(pack(Routes(flat)),'cpu');ci=np.repeat(np.arange(n*6),6);ri=np.repeat(np.arange(n),36)*6+np.tile(np.arange(6),n*6);values=[]
    with torch.no_grad():
        for start in range(0,len(ci),2048):
            a=ci[start:start+2048];b=ri[start:start+2048]
            values.append(utility({k:v[a] for k,v in packed.items()},{k:v[b] for k,v in packed.items()}).numpy())
    table=np.concatenate(values).reshape(n,6,6)
    return table


def main():
    torch.set_num_threads(2);start=time.monotonic();data=load();n=data['ntrain'];base=baseline(data)
    table=select(data,1.);refs=tensor_pack(pack(Routes([r['actions'] for r in data['rows'][:n]])),'cpu');old=proxy(base[:n],refs)
    fit=calibration_fit(data['hashes'][:n]);cal=~fit;groups=np.array([r['group'] for r in data['rows'][:n]])
    options=[];candidates=[]
    for temperature in [.25,.5,1.,2.]:
        probability=torch.tensor(data['logits']/temperature).softmax(1).numpy()
        expected=(table*probability[:,None]).sum(2);choice=expected.argmax(1)
        medoid=[a[int(k)] for a,k in zip(data['actions'],choice)]
        mean=[c.decode(np.sum(np.stack([c.resampled(a,33) for a in modes])*p[:,None,None],axis=0),int(np.clip(round(np.sum([len(a)*w for a,w in zip(modes,p)])),1,64))) for modes,p in zip(data['actions'],probability)]
        for family,proposal in [('medoid',medoid),('mean',mean)]:
            for amount in [.25,.5,1.]:
                policy=[a if a.shape==np.asarray(b).shape and np.allclose(a,b,rtol=0,atol=1e-10) else blend(a,c.resampled(b,33),len(b),amount) for a,b in zip(base,proposal)]
                delta=proxy(policy[:n],refs)-old;ci=interval(delta[cal],groups[cal]);value=float(delta[cal].mean())
                options.append(dict(family=family,temperature=temperature,blend=amount,calibration_gain=value,calibration_ci95=ci));candidates.append(policy)
        print('Walking posterior prepared',temperature,'seconds',round(time.monotonic()-start),flush=True)
    best=int(np.argmax([a['calibration_gain'] for a in options]));description=options[best];candidate=candidates[best]
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);rows=data['rows'][n:];oldpublic=base[n:];newpublic=candidate[n:]
    with ProcessPoolExecutor(max_workers=2) as pool:
        oldscore=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(oldpublic,rows)],chunksize=8)))
        newscore=np.array(list(pool.map(official,[(a,r['actions']) for a,r in zip(newpublic,rows)],chunksize=8)))
    delta=newscore-oldscore;ci=interval(delta[ai],np.array([r['group'] for r in rows])[ai]);accepted=bool(description['calibration_gain']>0 and description['calibration_ci95'][0]>0 and delta[ti].mean()>0 and delta[ai].mean()>0 and ci[0]>0)
    report=dict(selected=description,options=options,baseline_walking=float(oldscore[ai].mean()),candidate_walking=float(newscore[ai].mean()),additional_walking_gain=float(delta[ai].mean()),ci95=ci,tuning_gain=float(delta[ti].mean()),accepted=accepted,seconds=round(time.monotonic()-start),scope='Walking-only expected exact-heading route utility under the current trained six-mode probabilities. Separate actor-held training image calibration selects temperature, action and blend; public tuning checks direction and exact reused public audit checks gain. V93 vehicle predictions retained, private score unknown.')
    (ROOT/'reports/v99_walking_mixture.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v99_walking_mixture.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=newpublic if accepted else oldpublic),f)
    print(json.dumps({k:v for k,v in report.items() if k!='options'},indent=2),flush=True)

if __name__=='__main__':main()
