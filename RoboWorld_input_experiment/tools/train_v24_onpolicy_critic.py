"""Train route critic on generated-route distribution with target-free actor anchors.

Critic fitting uses generated training routes; validation uses the ORIGINAL
image-hash-disjoint training holdout. No reference-conditioned anchor or route
is a prediction input. Actual references are used only as supervised rewards.
"""
import copy,json,time
import numpy as np
import torch
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.probe_training_route_energy import RouteEnergy,target_utility
from tools.probe_v23_autoregressive_routes import RouteAR,generate
from tools.refine_v23_metric_risk import sample,route_tensor
from tools.export_v18_walking_heading import ROOT
from spatialforge_v14 import fresh_routes as c


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    actor_weights=torch.load(ROOT/'.cache/v24_route_ar_metric_risk.pt',map_location='cpu',weights_only=False)
    train,public,raw,hashes=inputs();n=len(train)
    x=torch.tensor(np.clip((raw-actor_weights['mean'])/actor_weights['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/v24_policy_training.npz') as z:
        fit=z['indices'];assert z['ids'].tolist()==[train[i]['id'] for i in fit]
        fit_tokens=z['tokens'];fit_rewards=z['rewards'];fit_truth=z['truth'];fit_counts=z['true_counts']
    all_held=np.array([i for i,h in enumerate(hashes[:n]) if int(h[:8],16)%20==0]);held=all_held[np.linspace(0,len(all_held)-1,512).astype(int)]
    assert not set(hashes[i] for i in fit)&set(hashes[i] for i in held)
    actor=RouteAR().to(device);actor.load_state_dict(actor_weights['state']);actor.eval();book=actor_weights['book']
    greedy_fit,_=generate(actor,x[fit]);greedy_held,_=generate(actor,x[held]);held_tokens=sample(actor,x[held]);del actor
    fit_tokens=np.concatenate([greedy_fit,fit_tokens],axis=1);held_tokens=np.concatenate([greedy_held,held_tokens],axis=1)
    paths=[];counts=[];rewards=[]
    for ids,tokens in [(fit,fit_tokens),(held,held_tokens)]:
        token=torch.tensor(tokens,device=device);p,cnt=route_tensor(token,book,device)
        gt=torch.tensor(np.stack([c.resampled(train[i]['actions'],9) for i in ids]),dtype=torch.float32,device=device)
        gc=torch.tensor([len(train[i]['actions']) for i in ids],device=device)
        values=[]
        with torch.no_grad():
            for begin in range(0,len(ids),64):values.append(target_utility(p[begin:begin+64],cnt[begin:begin+64],gt[begin:begin+64],gc[begin:begin+64]))
        paths.append(p);counts.append(cnt);rewards.append(torch.cat(values))
    p=torch.cat(paths);cnt=torch.cat(counts);y=torch.cat(rewards);q=x[np.r_[fit,held]];anchor=p[:,0]
    nf=len(fit);old=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    states=[];histories=[];started=time.monotonic()
    for seed,state in zip([2401,2402],old['states']):
        torch.manual_seed(seed);net=RouteEnergy(q.shape[1]).to(device);net.load_state_dict(state);opt=torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.04)
        def quality():
            net.eval();values=[]
            with torch.inference_mode():
                for begin in range(nf,len(q),256):
                    end=min(begin+256,len(q));k=net(q[begin:end],p[begin:end],anchor[begin:end],cnt[begin:end]).argmax(1)
                    values.append(y[begin:end].gather(1,k[:,None]).cpu().numpy())
            return float(np.concatenate(values).mean()*100)
        initial=quality();best=initial;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0;history=[]
        for epoch in range(16):
            net.train();losses=[]
            for ix in torch.randperm(nf,device=device).split(256):
                value=net(q[ix],p[ix],anchor[ix],cnt[ix]);gain=(value-value[:,:1]).tanh();target=y[ix]-y[ix,:1]
                loss=F.mse_loss(gain,target)+.01*(-(target/.12).softmax(1)*(gain/.12).log_softmax(1)).sum(1).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            value=quality();item=dict(epoch=epoch+1,loss=float(np.mean(losses)),heldout_selected_route_utility=value,initial=initial);history.append(item)
            if value>best+.03:best=value;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('On-policy grounded route critic',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        states.append(best_state);histories.append(history)
    report=dict(training_queries=nf,image_disjoint_validation_queries=len(held),validation_anchor_utility=float(y[nf:,0].mean()*100),validation_candidate_oracle=float(y[nf:].max(1).values.mean()*100),histories=histories,
        scope='Critic is adapted to generated-route distribution with target-free actor-generated anchors. Checkpoints selected on original image-hash-disjoint training holdout. No public reference or hidden-test reward in fitting. This is not a public or live score.')
    c.atomic_json(ROOT/'reports/v24_onpolicy_critic.json',report)
    torch.save(dict(states=states,mean=old['mean'],scale=old['scale'],dimensions=old['dimensions'],report=report),ROOT/'.cache/v24_onpolicy_critic.pt')
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)


if __name__=='__main__':main()
