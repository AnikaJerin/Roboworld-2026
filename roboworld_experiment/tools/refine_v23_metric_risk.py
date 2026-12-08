"""Minimum-risk fine-tuning of novel autoregressive routes on training rewards."""
import argparse,copy,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from tools.probe_v23_autoregressive_routes import RouteAR,BOS,generate,decode,token_loss,official
from tools.probe_training_route_energy import target_utility
from tools.train_v20_wide_routes import inputs
from tools.export_v18_walking_heading import ROOT
from spatialforge_v14 import fresh_routes as c


@torch.no_grad()
def sample(model,x,number=8):
    model.eval();output=[]
    for begin in range(0,len(x),64):
        batch=x[begin:begin+64];memory=model.context(batch)[:,None].expand(-1,number,-1,-1).reshape(-1,7,256)
        tokens=torch.full((len(memory),1),BOS,dtype=torch.long,device=x.device)
        for step in range(10):
            lo,hi=(0,32) if step==0 else ((32,96) if step==1 else (96,352))
            logits=model(tokens,memory)[:,-1,lo:hi]
            choice=torch.multinomial(F.softmax(logits,dim=-1),1)+lo;tokens=torch.cat([tokens,choice],1)
        output.append(tokens[:,1:].reshape(len(batch),number,10).cpu().numpy())
    return np.concatenate(output)


def log_probability(logits,tokens):
    parts=[]
    for i in range(10):
        lo,hi=(0,32) if i==0 else ((32,96) if i==1 else (96,352))
        parts.append(F.log_softmax(logits[:,i,lo:hi],dim=-1).gather(1,tokens[:,i:i+1]-lo)[:,0])
    return torch.stack(parts,1).sum(1)


def route_tensor(tokens,book,device):
    centers=torch.tensor(book['pose_centers'],device=device)
    radius=torch.tensor(book['log_extent_centers'],device=device)[tokens[:,:,0]].exp()
    p=centers[tokens[:,:,2:]-96].clone();p[:,:,:,:2]*=radius[:,:,None,None];p[:,:,:,2]*=np.pi
    p=F.pad(p,(0,0,1,0));count=tokens[:,:,1]-32+1
    return p,count


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--next-round',action='store_true');args=parser.parse_args()
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');torch.manual_seed(2391)
    family='v24_metric_risk' if args.next_round else 'v23_metric_risk'
    source='v23_route_ar_metric_risk.pt' if args.next_round else 'v23_route_ar.pt'
    initial=torch.load(ROOT/'.cache'/source,map_location='cpu',weights_only=False)
    train,public,raw,hashes=inputs();n=len(train)
    x=torch.tensor(np.clip((raw-initial['mean'])/initial['scale'],-8,8).astype('f4'),device=device);del raw
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    rng=np.random.default_rng(2392 if args.next_round else 2391);fit=rng.choice(fit,min(8192 if args.next_round else 4096,len(fit)),replace=False)
    validation=held[np.linspace(0,len(held)-1,128).astype(int)];book=initial['book'];model=RouteAR().to(device);model.load_state_dict(initial['state']);model.eval()
    sampled=sample(model,x[fit]);tokens=torch.tensor(sampled,device=device)
    truth=torch.tensor(np.stack([c.resampled(train[i]['actions'],9) for i in fit]),dtype=torch.float32,device=device)
    true_counts=torch.tensor([len(train[i]['actions']) for i in fit],device=device)
    rewards=[]
    with torch.no_grad():
        for begin in range(0,len(fit),64):
            p,count=route_tensor(tokens[begin:begin+64],book,device)
            rewards.append(target_utility(p,count,truth[begin:begin+64],true_counts[begin:begin+64]).cpu().numpy())
    rewards=torch.tensor(np.concatenate(rewards),device=device)
    if args.next_round:
        np.savez_compressed(ROOT/'.cache/v24_policy_training.npz',ids=np.array([train[i]['id'] for i in fit]),indices=fit,tokens=sampled,rewards=rewards.cpu().numpy(),truth=truth.cpu().numpy(),true_counts=true_counts.cpu().numpy())
    print('Training-only sampled route rewards',dict(mean=float(rewards.mean()),best_of_8=float(rewards.max(1).values.mean())),flush=True)
    extent=truth[:,:,:2].norm(dim=-1).amax(1).clamp_min(.1);normalized=truth[:,1:].clone();normalized[:,:,:2]/=extent[:,None,None];normalized[:,:,2]/=np.pi
    centers=torch.tensor(book['pose_centers'],device=device);pose=torch.cdist(normalized.reshape(-1,3),centers).argmin(1).reshape(-1,8)
    radius=(extent.log()[:,None]-torch.tensor(book['log_extent_centers'],device=device)[None]).abs().argmin(1)
    targets=torch.cat([radius[:,None],(true_counts-1+32)[:,None],pose+96],1).long()
    history=[];started=time.monotonic();best_state=copy.deepcopy(initial['state'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        def evaluate():
            value,_=generate(model,x[validation]);actions=decode(value[:,0],book)
            return float(np.mean(list(pool.map(official,[(a,train[i]['actions']) for a,i in zip(actions,validation)],chunksize=8))))
        # Audit the training reward on sampled route/reference pairs before optimizing it.
        decoded=decode(sampled[:32].reshape(-1,10),book)
        refs=[train[i]['actions'] for i in fit[:32] for _ in range(8)]
        exact=np.array(list(pool.map(official,zip(decoded,refs),chunksize=8)))
        approx=rewards[:32].cpu().numpy().ravel()*100;correlation=float(np.corrcoef(exact,approx)[0,1])
        assert correlation>.95,('Training reward mismatch',correlation)
        baseline=evaluate();best=baseline;opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.03)
        print('Minimum-risk baseline official holdout',baseline,'reward correlation',correlation,flush=True)
        for epoch in range(4):
            model.train();losses=[]
            for ix in torch.randperm(len(fit),device=device).split(64):
                t=tokens[ix];b,k=t.shape[:2];flat=t.reshape(b*k,10)
                memory=model.context(x[torch.tensor(fit,device=device)[ix]])
                repeated=memory[:,None].expand(-1,k,-1,-1).reshape(b*k,7,256)
                prefix=torch.cat([torch.full((b*k,1),BOS,dtype=torch.long,device=device),flat[:,:-1]],1)
                logp=log_probability(model(prefix,repeated),flat).reshape(b,k)
                posterior=F.softmax(logp/2,dim=1);loss=(posterior*(1-rewards[ix])).sum(1).mean()
                y=targets[ix];teacher_prefix=torch.cat([torch.full((b,1),BOS,dtype=torch.long,device=device),y[:,:-1]],1)
                loss=loss+.05*token_loss(model(teacher_prefix,memory),y)/11
                if args.next_round:
                    best_index=rewards[ix].argmax(1);expert=t[torch.arange(b,device=device),best_index]
                    expert_prefix=torch.cat([torch.full((b,1),BOS,dtype=torch.long,device=device),expert[:,:-1]],1)
                    loss=loss+.05*token_loss(model(expert_prefix,memory),expert)/11
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
            value=evaluate();item=dict(epoch=epoch+1,minimum_risk_loss=float(np.mean(losses)),official_training_holdout=value);history.append(item)
            if value>best+.05:best=value;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print('Metric-risk route refinement',item,'seconds',round(time.monotonic()-started),flush=True)
            torch.save(dict(state=model.state_dict(),best_state=best_state,optimizer=opt.state_dict(),epoch=epoch+1,history=history,book=book),ROOT/f'.cache/{family}_last.pt')
    report=dict(initial_official_holdout=baseline,best_official_holdout=best,gain=best-baseline,training_queries=len(fit),reward_official_correlation=correlation,history=history,
        scope='Minimum-risk training rewards computed only from training reference routes. Reward parity checked against official scorer. Image-disjoint training holdout selects checkpoints; no audit or hidden rewards used. Holdout gain is not a live score.')
    report['source']=source;report['best_generated_route_distillation']=args.next_round
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    destination='v24_route_ar_metric_risk.pt' if args.next_round else 'v23_route_ar_metric_risk.pt'
    torch.save(dict(state=best_state,book=book,mean=initial['mean'],scale=initial['scale'],report=report),ROOT/'.cache'/destination)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
