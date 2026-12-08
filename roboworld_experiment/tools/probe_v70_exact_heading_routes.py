"""Fine-tune the incumbent with the verified official heading objective."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,metric_objective,encode,decode,infer,ROOT,c,metrics,interval,inputs,pack,tensor_pack,Routes,N,blend
from tools.differentiable_official_heading import utility

def score(task):
    row,parent,incumbent,path,count,weight=task;return c.score(incumbent if weight is None else blend(parent,path,int(count),weight),row['actions'],metrics)

def main():
    torch.set_num_threads(3);torch.manual_seed(7011);start=time.monotonic();train,public,raw,hashes=inputs();nt=len(train);saved=torch.load(ROOT/'.cache/v63_full_decoder_routes_seed6311.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:points=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),v[:,a]) for a in range(3)],1) for v in points]);s=torch.tensor(encode(points,counts));y=torch.tensor(encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train])))
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,768).astype(int)];refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu');net=MixtureRoutes(x.shape[1]);net.load_state_dict(saved['best_state']);opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.08)
    def quality():
        v,l=infer(net,x[hi],s[hi]);p,n=decode(v[np.arange(len(hi)),l.argmax(1)]);actions=[c.decode(v,int(k)) for v,k in zip(p,n)];pred=tensor_pack(pack(Routes(actions)),'cpu');return float(torch.cat([utility({name:v[a:a+128] for name,v in pred.items()},{name:v[hi[a:a+128]] for name,v in refs.items()}) for a in range(0,len(hi),128)]).mean()*100)
    initial=quality();best=initial;state={k:v.detach().clone() for k,v in net.state_dict().items()};history=[];stale=0;print('Exact-heading risk initial held score',initial,flush=True)
    for epoch in range(6):
        net.train();losses=[]
        for macro in np.array_split(np.random.default_rng(7011+epoch).permutation(fit),int(np.ceil(len(fit)/512))):
            opt.zero_grad()
            for ix in np.array_split(macro,int(np.ceil(len(macro)/128))):
                p,l=net(x[ix],s[ix]);loss=metric_objective(p,l,y[ix],{name:v[ix] for name,v in refs.items()},exact_heading=True);assert torch.isfinite(loss);(loss*len(ix)/len(macro)).backward();losses.append(float(loss.detach()))
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1);assert torch.isfinite(norm);opt.step()
        net.eval()
        with torch.no_grad():value=quality()
        item=dict(epoch=epoch+1,loss=float(np.mean(losses)),held=value,initial=initial,seconds=round(time.monotonic()-start));history.append(item);print('Official-heading route policy',item,flush=True)
        if value>best+.03:best=value;state={k:v.detach().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save(dict(state=net.state_dict(),best_state=state,history=history,mean=saved['mean'],scale=saved['scale'],optimizer=opt.state_dict()),ROOT/'.cache/v70_exact_heading_routes.pt')
        if stale>=3:break
    net.load_state_dict(state);v,l=infer(net,x[nt:],s[nt:]);p,n=decode(v[np.arange(len(public)),l.argmax(1)])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as stream:parent=pickle.load(stream)['base']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:incumbent=[blend(a,p,int(n),1.) for a,p,n in zip(parent,z['paths'],z['counts'])];baseline=z['candidate']
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit']);weights=[None,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for w in weights:
            value=float(np.mean(list(executor.map(score,[(public[i],parent[i],incumbent[i],p[i],n[i],w) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Exact heading complete-policy tuning',w,value,flush=True)
        choice=int(np.argmax(tuning));choice=choice if tuning[choice]>tuning[0]+1e-5 else 0;weight=weights[choice];candidate=np.array(list(executor.map(score,[(public[i],parent[i],incumbent[i],p[i],n[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    extra=candidate-baseline;ci=interval(extra,np.array([r['group'] for r in public])[audit]);report=dict(initial_held=initial,best_held=best,history=history,weight=weight,tuning=tuning,baseline_v63=float(baseline.mean()),candidate_walking=float(candidate.mean()),gain_vs_v63=float(extra.mean()),ci95_vs_v63=ci,export_supported=bool(best>initial and weight is not None and extra.mean()>=2 and ci[0]>0),scope='Fine-tunes V63 with verified analytic movement and official spatial/ordered 16-point turn integration in the training objective. Clipped/wrapped 17-knot decoder; 24-point Frechet approximation remains. Full training fit, image-held checkpoints; exact official reused public/common-parent audit. No guaranteed hidden score.')
    c.atomic_json(ROOT/'reports/v70_exact_heading_routes.json',report);np.savez_compressed(ROOT/'.cache/v70_exact_heading_routes_public.npz',paths=p,counts=n,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
