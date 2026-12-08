"""Full-data pretrained-goal-conditioned scoring of complete candidate routes."""
import copy,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.probe_training_route_energy import RouteEnergy
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics


def candidates(base,paths,counts,chosen):
    a=c.resampled(base,9);pool=[a];ns=[len(base)]
    for scale in [.8,1.2]:
        p=a.copy();p[:,:2]*=scale;pool.append(p);ns.append(len(base))
    for k in chosen:
        pool.append(paths[k]);ns.append(counts[k])
    return np.asarray(pool,dtype='f4'),np.asarray(ns,dtype='f4')


def evaluate(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics) if weight else c.score(base,row['actions'],metrics)


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,public,raw,hashes=inputs();n=len(train);ids=[r['id'] for r in train+public]
    w=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:
        assert z['ids'].tolist()==ids
        paths=torch.tensor(z['candidates'][:n],device=device);counts=torch.tensor(z['counts'][:n],device=device)
        anchor=torch.tensor(z['anchor'][:n],device=device);y=torch.tensor(z['labels'],device=device);held=z['held']
    fit=torch.tensor(np.flatnonzero(~held),device=device);held=torch.tensor(np.flatnonzero(held),device=device)
    states=[];history_all=[];start=time.monotonic()
    for seed in [3841,6911]:
        torch.manual_seed(seed);net=RouteEnergy(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.04)
        best=-1;state=None;stale=0;history=[]
        for epoch in range(24):
            net.train();losses=[]
            for ix in fit[torch.randperm(len(fit),device=device)].split(512):
                value=net(x[ix],paths[ix],anchor[ix],counts[ix]);gain=(value-value[:,:1]).tanh();target=y[ix]-y[ix,:1]
                loss=F.mse_loss(gain,target)+.01*(-(target/.12).softmax(1)*(gain/.12).log_softmax(1)).sum(1).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval();values=[]
            with torch.inference_mode():
                for ix in held.split(512):
                    k=net(x[ix],paths[ix],anchor[ix],counts[ix]).argmax(1);values.append(y[ix].gather(1,k[:,None]).cpu().numpy())
            quality=float(np.concatenate(values).mean()*100);item=dict(epoch=epoch+1,loss=float(np.mean(losses)),clean_image_holdout_utility=quality);history.append(item)
            if quality>best+.03:best=quality;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            torch.save(dict(state=net.state_dict(),best_state=state,optimizer=opt.state_dict(),epoch=epoch+1,best=best),ROOT/f'.cache/v21_grounded_energy_seed{seed}.pt')
            print('Grounded complete-route energy',seed,item,'seconds',round(time.monotonic()-start),flush=True)
            if stale>=5:break
        states.append(state);history_all.append(history)
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:base_logits=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=(base_logits+z['prediction'])/2
    prototypes=w['prototypes'].numpy();prototype_counts=w['counts'].numpy()
    base_actions=[apply_route_blend(a,prototypes[k],prototype_counts[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
    pools=[candidates(a,prototypes,prototype_counts,top) for a,top in zip(base_actions,np.argsort(logits,axis=1)[:,-8:])]
    p=torch.tensor(np.stack([a for a,_ in pools]),device=device);nc=torch.tensor(np.stack([a for _,a in pools]),device=device)
    a=torch.tensor(np.stack([c.resampled(v,9) for v in base_actions]),dtype=torch.float32,device=device);scores=[]
    for state in states:
        net=RouteEnergy(x.shape[1]).to(device);net.load_state_dict(state);net.eval();values=[]
        with torch.inference_mode():
            for begin in range(0,len(public),512):
                end=min(begin+512,len(public));values.append(net(x[n+begin:n+end],p[begin:end],a[begin:end],nc[begin:end]).cpu().numpy())
        scores.append(np.concatenate(values))
    scores=np.mean(scores,axis=0);choice=scores.argmax(1);pool_paths=p.cpu().numpy();pool_counts=nc.cpu().numpy()
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[0,.25,.5,1.];values=[]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for weight in options:
            tasks=[(public[i],base_actions[i],pool_paths[i,choice[i]],pool_counts[i,choice[i]],weight) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(executor.map(evaluate,tasks,chunksize=8))));values.append(value);print('Grounded energy tune',weight,value,flush=True)
        weight=options[int(np.argmax(values))];audit_values=[]
        for amount in [0,weight]:
            tasks=[(public[i],base_actions[i],pool_paths[i,choice[i]],pool_counts[i,choice[i]],amount) for i in np.flatnonzero(audit)]
            audit_values.append(np.array(list(executor.map(evaluate,tasks,chunksize=8))))
    delta=audit_values[1]-audit_values[0]
    report=dict(weight=weight,baseline_v19=float(audit_values[0].mean()),candidate=float(audit_values[1].mean()),gain=float(delta.mean()),ci95=interval(delta,np.array([r['group'] for r in public])[audit]),tuning=values,histories=history_all,
        scope='86,334 training instructions with goal-conditioned pretrained features, complete-route candidate interactions and official-aligned gain targets. Image-group held-out checkpoint selection; tuning-only blend selection. Public comparator replays V19 on common older parent; reused audit, hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v21_grounded_energy.json',report)
    torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],dimensions=x.shape[1],report=report),ROOT/'.cache/v21_grounded_energy.pt')
    np.savez_compressed(ROOT/'.cache/v21_grounded_energy_public.npz',ids=[r['id'] for r in public],choice=choice,paths=pool_paths,counts=pool_counts,scores=scores,baseline=audit_values[0],candidate=audit_values[1])
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)


if __name__=='__main__':main()
