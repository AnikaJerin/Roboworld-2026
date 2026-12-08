"""Relearn candidate values from corrected rewards; emit the scored route exactly."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from tools.probe_training_route_energy import RouteEnergy
from tools.probe_v58_multimodal_routes import ROOT,c,metrics,interval,inputs,blend

def pool(incumbents,prototypes,counts):
    paths=[];lengths=[];actions=[]
    for a in incumbents:
        p=c.integrate(a);variants=[a]
        for scale in [.8,1.2]:
            q=p.copy();q[:,:2]*=scale;variants.append(c.decode(q,len(a)))
        actions.append(variants);paths.append(np.stack([c.resampled(v,9) for v in variants]));lengths.append([len(v) for v in variants])
    pp=np.concatenate([np.stack(paths),np.broadcast_to(prototypes,(len(paths),*prototypes.shape))],1).astype('f4');nn=np.concatenate([np.array(lengths),np.broadcast_to(counts,(len(paths),len(counts)))],1).astype('f4')
    return pp,nn,actions

def evaluate(task):
    row,variants,prototypes,index=task;action=variants[index] if index<3 else prototypes[index-3];return c.score(action,row['actions'],metrics)

def main():
    torch.set_num_threads(3);start=time.monotonic();meta=json.loads((ROOT/'.cache/v72_correct_route_rewards.json').read_text());train,public,raw,hashes=inputs();n=len(train);assert meta['offset']==n
    old=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);raw-=old['mean'];raw/=old['scale'];np.clip(raw,-8,8,out=raw);x=torch.from_numpy(raw);del raw
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:counts=torch.tensor(z['counts'][:n]);assert z['ids'].tolist()==[r['id'] for r in train+public]
    paths=torch.tensor(np.load(ROOT/'.cache/v72_actual_route_geometry.npy'));y=torch.tensor(np.load(ROOT/'.cache/v72_correct_route_rewards.npy'));anchor=paths[:,0];held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);states=[];histories=[];held_predictions=[]
    for seed,initial in zip([7231,7241],old['states']):
        torch.manual_seed(seed);net=RouteEnergy(x.shape[1]);net.load_state_dict(initial);opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.05)
        def quality():
            net.eval();scores=[];values=[]
            with torch.no_grad():
                for j in np.array_split(hi,int(np.ceil(len(hi)/256))):
                    v=net(x[j],paths[j],anchor[j],counts[j]);k=v.argmax(1);scores.append(y[j].gather(1,k[:,None]).numpy());values.append(v.numpy())
            return float(np.concatenate(scores).mean()*100),np.concatenate(values)
        baseline,_=quality();best=baseline;state={k:v.detach().clone() for k,v in net.state_dict().items()};history=[];stale=0
        for epoch in range(12):
            net.train();losses=[]
            for j in np.array_split(np.random.default_rng(seed+epoch).permutation(fit),int(np.ceil(len(fit)/256))):
                value=net(x[j],paths[j],anchor[j],counts[j]);gain=(value-value[:,:1]).tanh();target=y[j]-y[j,:1];loss=F.mse_loss(gain,target)+.01*(-(target/.10).softmax(1)*(gain/.10).log_softmax(1)).sum(1).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            value,_=quality();entry=dict(epoch=epoch+1,loss=float(np.mean(losses)),corrected_held_utility=value,initial=baseline,seconds=round(time.monotonic()-start));history.append(entry);print('Corrected route critic',seed,entry,flush=True)
            if value>best+.03:best=value;state={k:v.detach().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            torch.save(dict(state=net.state_dict(),best_state=state,optimizer=opt.state_dict(),history=history),ROOT/f'.cache/v72_corrected_critic_seed{seed}.pt')
            if stale>=3:break
        net.load_state_dict(state);_,v=quality();states.append(state);histories.append(history);held_predictions.append(v)
    hp=np.array(held_predictions);relative=np.tanh(hp-hp[:,:,:1]);risk=relative.mean(0)-.5*relative.std(0);penalties=[0.,.005,.01,.025];qualities=[]
    for penalty in penalties:
        score=risk.copy();score[:,0]+=penalty;k=score.argmax(1);qualities.append(float(y[hi,torch.tensor(k)].mean()*100))
    penalty=penalties[int(np.argmax(qualities))];print('Training-held conservative penalty',penalty,qualities,flush=True)
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);prototype_actions=[c.decode(p,int(np.clip(round(float(n)),1,64))) for p,n in zip(book['prototypes'].numpy(),book['counts'].numpy())];prototype_geometry=np.stack([c.resampled(a,9) for a in prototype_actions]);prototype_counts=np.array([len(a) for a in prototype_actions])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as stream:parents=pickle.load(stream)['base']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:incumbents=[blend(a,p,int(n),1.) for a,p,n in zip(parents,z['paths'],z['counts'])];baseline=z['candidate']
    p,nc,variants=pool(incumbents,prototype_geometry,prototype_counts);a=np.stack([c.resampled(v,9) for v in incumbents]);scores=[]
    for state in states:
        net=RouteEnergy(x.shape[1]);net.load_state_dict(state);net.eval();values=[]
        with torch.no_grad():
            for begin in range(0,len(public),64):
                end=min(begin+64,len(public));values.append(net(x[len(train)+begin:len(train)+end],torch.tensor(p[begin:end]),torch.tensor(a[begin:end],dtype=torch.float32),torch.tensor(nc[begin:end])).numpy())
        scores.append(np.concatenate(values))
    scores=np.array(scores);advantage=np.tanh(scores-scores[:,:,:1]);value=advantage.mean(0)-.5*advantage.std(0);value[:,0]+=penalty
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:teacher=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:teacher=teacher+z['prediction']
    choices=[np.zeros(len(public),dtype=int)];names=['retain_v63']
    for size in [64,512]:
        v=value.copy();mask=np.zeros_like(v,dtype=bool);mask[:,:3]=True;top=np.argsort(teacher,axis=1)[:,-size:]+3;mask[np.arange(len(public))[:,None],top]=True;v[~mask]=-np.inf;choices.append(v.argmax(1));names.append(f'corrected_full_routes_top{size}')
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for name,choice in zip(names,choices):
            val=float(np.mean(list(executor.map(evaluate,[(public[i],variants[i],prototype_actions,int(choice[i])) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(val);print('Corrected critic complete-policy tuning',name,val,flush=True)
        option=int(np.argmax(tuning));option=option if tuning[option]>tuning[0]+1e-5 else 0;choice=choices[option];candidate=np.array(list(executor.map(evaluate,[(public[i],variants[i],prototype_actions,int(choice[i])) for i in np.flatnonzero(audit)],chunksize=8)))
    extra=candidate-baseline;ci=interval(extra,np.array([r['group'] for r in public])[audit]);report=dict(histories=histories,penalty=penalty,penalty_held_utilities=qualities,selected=names[option],tuning=tuning,baseline_v63=float(baseline.mean()),candidate_walking=float(candidate.mean()),gain_vs_v63=float(extra.mean()),ci95_vs_v63=ci,retention_fraction=float(np.mean(choice==0)),export_supported=bool(option>0 and extra.mean()>=2 and ci[0]>0),scope='Training rewards rebuilt for actual clipped/wrapped routes with official analytic heading and spatial/ordered Gauss turn costs; corrected geometry, image-held checkpoints and training-held conservative penalty. Exact incumbent plus diverse training-only prototype routes; emits scored route without post-selection blend. Reused official public/common-parent audit; hidden unknown.')
    c.atomic_json(ROOT/'reports/v72_corrected_route_critic.json',report);torch.save(dict(states=states,mean=old['mean'],scale=old['scale'],report=report),ROOT/'.cache/v72_corrected_route_critic.pt');np.savez_compressed(ROOT/'.cache/v72_corrected_route_critic_public.npz',choice=choice,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
