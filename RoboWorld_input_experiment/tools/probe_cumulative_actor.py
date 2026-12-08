"""Continue V70 with top-mode metric risk and full-mixture supervision."""
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from tools.probe_v58_multimodal_routes import (
    ROOT,c,MixtureRoutes,N,inputs,encode,decode,infer,metric_objective,objective,
    Routes,pack,tensor_pack,interval,metrics,blend,
)
from tools.differentiable_official_heading import utility
from tools.cumulative_routes import CACHE,load,baseline


def score(task):
    old,path,count,weight,reference=task
    # All mixtures are anchored in the current V70 actions, preserving its gain.
    return c.score(old if weight==0 else blend(old,path,int(count),weight),reference,metrics)


def main():
    torch.set_num_threads(3);torch.manual_seed(7711);start=time.monotonic()
    train,public,raw,hashes=inputs();nt=len(train)
    saved=torch.load(ROOT/'checkpoints/confirmed_v70/model.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:coarse=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in coarse])
    source=torch.tensor(encode(points,counts))
    target=torch.tensor(encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train])))
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]])
    fit=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,768).astype(int)]
    refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu')
    net=MixtureRoutes(x.shape[1]);net.load_state_dict(saved['best_state'])
    opt=torch.optim.AdamW(net.parameters(),lr=7e-6,weight_decay=.08)
    def quality():
        values,logits=infer(net,x[hi],source[hi]);p,n=decode(values[np.arange(len(hi)),logits.argmax(1)])
        predicted=tensor_pack(pack(Routes([c.decode(a,int(k)) for a,k in zip(p,n)])),'cpu')
        with torch.no_grad():
            scores=[utility({name:v[a:a+128] for name,v in predicted.items()},
                            {name:v[hi[a:a+128]] for name,v in refs.items()}) for a in range(0,len(hi),128)]
        return float(torch.cat(scores).mean()*100)
    initial=quality();best=initial;state={k:v.detach().clone() for k,v in net.state_dict().items()};history=[];stale=0
    print('Cumulative actor initial',initial,flush=True)
    for epoch in range(4):
        net.train();losses=[]
        for macro in np.array_split(np.random.default_rng(7711+epoch).permutation(fit),int(np.ceil(len(fit)/512))):
            opt.zero_grad()
            for ix in np.array_split(macro,int(np.ceil(len(macro)/128))):
                p,l=net(x[ix],source[ix]);idx=l.topk(2,dim=1).indices
                modes=p.gather(1,idx[:,:,None].expand(-1,-1,p.shape[-1]))
                logits=l.gather(1,idx)
                risk=metric_objective(modes,logits,target[ix],{name:v[ix] for name,v in refs.items()},exact_heading=True)
                loss=risk+.05*objective(p,l,target[ix])
                assert torch.isfinite(loss)
                (loss*len(ix)/len(macro)).backward();losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        value=quality();entry=dict(epoch=epoch+1,loss=float(np.mean(losses)),held=value,initial=initial,seconds=round(time.monotonic()-start));history.append(entry);print('Cumulative actor',json.dumps(entry),flush=True)
        if value>best+.02:best=value;state={k:v.detach().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save(dict(best_state=state,state=net.state_dict(),history=history,mean=saved['mean'],scale=saved['scale'],initial=initial,best=best),CACHE/'actor.pt')
        if stale>=2:break
    net.load_state_dict(state);values,logits=infer(net,x[nt:],source[nt:]);paths,counts=decode(values[np.arange(len(public)),logits.argmax(1)])
    old=baseline(load())[load()['ntrain']:]
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    weights=[0.,.25,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w in weights:
            tasks=[(old[i],paths[i],counts[i],w,public[i]['actions']) for i in np.flatnonzero(tune)]
            tuning.append(float(np.mean(list(pool.map(score,tasks,chunksize=8)))))
        choice=int(np.argmax(tuning));weight=weights[choice]
        oldscore=np.array(list(pool.map(score,[(old[i],paths[i],counts[i],0.,public[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        newscore=np.array(list(pool.map(score,[(old[i],paths[i],counts[i],weight,public[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    delta=newscore-oldscore;ci=interval(delta,np.array([r['group'] for r in public])[audit])
    report=dict(initial_held=initial,best_held=best,history=history,weight=weight,tuning=tuning,
                baseline_v70=float(oldscore.mean()),candidate=float(newscore.mean()),gain=float(delta.mean()),ci95=ci,
                accepted=bool(best>initial and weight>0 and delta.mean()>0 and ci[0]>0),
                scope='Starts from protected confirmed V70, trains on 82047 actor-fit instructions. '
                      'Exact analytic heading risk over the two currently likely modes plus full-mixture supervision. '
                      'Image-held checkpoint selection; complete routes blend against V70. Public tuning chooses weight; '
                      'historically reused exact official public audit, hidden unknown.')
    np.savez_compressed(CACHE/'actor_public.npz',paths=paths,counts=counts,candidate=newscore,baseline=oldscore)
    (ROOT/'reports/v77_cumulative_actor.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
