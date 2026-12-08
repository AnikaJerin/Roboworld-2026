"""Expand V21 route scorer with independent seeds and averaged training weights."""
import copy,json,time
import numpy as np
import torch
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.probe_training_route_energy import RouteEnergy
from tools.export_v18_walking_heading import ROOT


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic()
    train,public,raw,hashes=inputs();n=len(train)
    prior=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-prior['mean'])/prior['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in train+public]
        p=torch.tensor(z['candidates'][:n],device=device);a=torch.tensor(z['anchor'][:n],device=device);nc=torch.tensor(z['counts'][:n],device=device);y=torch.tensor(z['labels'],device=device);held=z['held']
    fit=torch.tensor(np.flatnonzero(~held),device=device);held=torch.tensor(np.flatnonzero(held),device=device)
    states=[];histories=[];qualities=[]
    for seed in [3301,5411,7151,8803]:
        torch.manual_seed(seed);model=RouteEnergy(x.shape[1]).to(device);ema=copy.deepcopy(model).eval().requires_grad_(False)
        lr=.0005 if seed in [3301,7151] else .0003
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.04)
        def quality(net):
            net.eval();values=[]
            with torch.inference_mode():
                for ix in held.split(512):
                    k=net(x[ix],p[ix],a[ix],nc[ix]).argmax(1);values.append(y[ix].gather(1,k[:,None]).cpu().numpy())
            return float(np.concatenate(values).mean()*100)
        best=-1;state=None;stale=0;history=[];chosen='raw'
        for epoch in range(28):
            model.train();losses=[]
            for ix in fit[torch.randperm(len(fit),device=device)].split(512):
                value=model(x[ix],p[ix],a[ix],nc[ix]);gain=(value-value[:,:1]).tanh();target=y[ix]-y[ix,:1]
                loss=F.mse_loss(gain,target)+.01*(-(target/.12).softmax(1)*(gain/.12).log_softmax(1)).sum(1).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();losses.append(float(loss.detach()))
                with torch.no_grad():
                    for ep,mp in zip(ema.parameters(),model.parameters()):ep.lerp_(mp,.005)
            raw_quality=quality(model);ema_quality=quality(ema);value=max(raw_quality,ema_quality);which='ema' if ema_quality>raw_quality else 'raw'
            row=dict(epoch=epoch+1,loss=float(np.mean(losses)),raw_holdout=raw_quality,ema_holdout=ema_quality);history.append(row)
            if value>best+.03:
                best=value;state={k:v.detach().cpu().clone() for k,v in (ema if which=='ema' else model).state_dict().items()};stale=0;chosen=which
            else:stale+=1
            torch.save(dict(state=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),best_state=state,best=best,chosen=chosen,epoch=epoch+1,history=history),ROOT/f'.cache/v27_energy_seed{seed}.pt')
            print('V21 scorer independent seed',seed,row,'best',best,chosen,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=5:break
        states.append(state);histories.append(history);qualities.append(best)
    report=dict(seeds=[3301,5411,7151,8803],best_training_holdout_utilities=qualities,histories=histories,scope='Full-data V21-style candidate-conditioned scorer with independent seeds and exponential moving-average training weights. Model snapshots selected only on image-group-disjoint training holdout. No public or live gain claim from these proxy utilities.')
    torch.save(dict(states=states,mean=prior['mean'],scale=prior['scale'],dimensions=x.shape[1],report=report),ROOT/'.cache/v27_energy_ensemble.pt')
    (ROOT/'reports/v27_energy_training.json').write_text(json.dumps(report,indent=2));print('Independent scorer ensemble complete',flush=True)


if __name__=='__main__':main()
