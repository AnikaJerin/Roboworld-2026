"""Train full-data conditional route utility, preserving coherent candidate routes."""
import json,time,argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from vendor import worldnav_metrics as metrics

VERSION='train-only-route-energy-v1'
OPTIONS=[0,.25,.5,1.]

class RouteEnergy(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(dimensions),nn.Linear(dimensions,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,128),nn.GELU())
        self.route=nn.Sequential(nn.LayerNorm(61),nn.Linear(61,128),nn.GELU(),nn.Linear(128,128),nn.GELU())
        self.score=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,1))
    def forward(self,query,candidates,anchor,counts):
        q=self.query(query)[:,None]
        difference=(candidates-anchor[:,None])/candidates.new_tensor([3,3,2])
        normalized=candidates/candidates.new_tensor([3,3,2])
        radius=candidates[:,:,:,:2].norm(dim=-1).amax(-1)
        length=torch.diff(candidates[:,:,:,:2],dim=2).norm(dim=-1).sum(-1)
        turn=torch.diff(candidates[:,:,:,2],dim=2)
        stats=torch.stack([radius,length,counts,turn.clamp_min(0).sum(-1),-turn.clamp_max(0).sum(-1),candidates[:,:,-1,2],candidates[:,:,-1,:2].norm(dim=-1)],-1)/10
        route=self.route(torch.cat([normalized.flatten(2),difference.flatten(2),stats],-1))
        q=q.expand_as(route)
        return self.score(torch.cat([q,route,q*route],-1))[...,0]

@torch.no_grad()
def target_utility(paths,counts,truth,true_counts):
    # Metric-aligned training proxy. All reported evaluation scores use official metrics.
    b,k=paths.shape[:2];p=paths.reshape(-1,9,3);r=truth[:,None].expand(-1,k,-1,-1).reshape(-1,9,3)
    radius=r[:,:,:2].norm(dim=-1).amax(1).clamp_min(1e-4)
    distances=torch.cdist(p[:,:,:2],r[:,:,:2]);table={}
    for i in range(9):
        for j in range(9):
            if i==j==0:table[i,j]=distances[:,0,0]
            else:table[i,j]=torch.maximum(distances[:,i,j],torch.stack([table[key] for key in [(i-1,j),(i,j-1),(i-1,j-1)] if key in table],-1).amin(-1))
    pl=torch.diff(p[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(1e-5)
    rl=torch.diff(r[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(1e-5)
    fidelity=(1-table[8,8]/radius).clamp_min(0)*(rl/pl).clamp(max=1)
    pt=torch.diff(p[:,:,2],dim=1);rt=torch.diff(r[:,:,2],dim=1)
    mismatch=abs(pt.clamp_min(0).sum(1)-rt.clamp_min(0).sum(1))+abs(pt.clamp_max(0).sum(1)-rt.clamp_max(0).sum(1))
    heading=((1+torch.cos(p[:,:,2]-r[:,:,2]))/2).mean(1)/(1+mismatch/(2*np.pi))
    # Compare padded, action-index trajectories for the reference time window.
    pc=counts.flatten().clamp(1,64);rc=true_counts[:,None].expand(-1,k).flatten().clamp(1,64)
    positions=torch.arange(65,device=p.device)[None]
    def at_steps(path,n):
        progress=(positions/n[:,None]).clamp(max=1)*8;low=progress.long().clamp(max=7);fraction=progress-low
        first=path.gather(1,low[:,:,None].expand(-1,-1,3));last=path.gather(1,(low+1)[:,:,None].expand(-1,-1,3))
        return first+(last-first)*fraction[:,:,None]
    pp=at_steps(p,pc);rr=at_steps(r,rc);mask=(positions[:,1:]<=rc[:,None]).float()
    ate=(((pp[:,1:,:2]-rr[:,1:,:2]).square().sum(-1)*mask).sum(1)/rc).sqrt()
    rpe=(((torch.diff(pp[:,:,:2],dim=1)-torch.diff(rr[:,:,:2],dim=1)).square().sum(-1)*mask).sum(1)/rc).sqrt()
    success=((p[:,-1,:2]-r[:,-1,:2]).norm(dim=-1)<torch.maximum(rl/rc,rl.new_tensor(1.5))).float()
    return (fidelity*(1+heading)/2*(.7+.1*success+.1/(1+ate)+.1/(1+rpe))).reshape(b,k)

def prepare(device):
    destination=ROOT/'.cache/training_route_energy_inputs.npz'
    if destination.exists():return dict(np.load(destination))
    train,public=selected_rows(0);rows=train+public;n=len(train)
    with np.load(ROOT/'.cache/anchored_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows]
        prior=z['prior'];old=z['residual'];geometry=z['geometry'].astype('f4').mean(1);encoded=z['encoded'];hashes=z['hashes']
    active=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text())
    with np.load(active['path']) as z:image=z['vision'][:,0].astype('f4')
    ti=json.loads((ROOT/'.cache/mobileclip2/token_active.json').read_text());assert ti['ids']==[r['id'] for r in rows]
    text=np.concatenate([np.load(p).astype('f4').mean(1) for p in sorted(Path(ti['folder']).glob('*.npy'))])
    query=np.c_[prior,old.reshape(len(rows),-1),geometry,image,text].astype('f4')
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]])
    fitting=np.flatnonzero(~held);bank=[train[i] for i in fitting];groups=np.array([r['group'] for r in train])
    # Bank contains only fitting routes; all paraphrases of the query route are masked.
    descriptor=np.c_[F.normalize(torch.tensor(prior[:,:128]),dim=-1).numpy(),.4*image,.3*text]
    descriptor=F.normalize(torch.tensor(descriptor,device=device),dim=-1);bank_x=descriptor[torch.tensor(fitting,device=device)]
    gt=np.stack([c.resampled(r['actions'],9) for r in train]).astype('f4');true_n=np.array([len(r['actions']) for r in train],dtype='f4')
    anchor=[]
    for value,change in zip(encoded,old):
        xy=np.sinh(value[:18].reshape(9,2).clip(-5,5));xy-=xy[:1];yaw=np.unwrap(np.arctan2(value[18:27],value[27:36]));yaw-=yaw[0]
        p=np.c_[xy,yaw];p[1:]+=change*[3,3,2];anchor.append(p)
    anchor=np.array(anchor,dtype='f4');counts=np.exp(encoded[:,-1]).clip(1,64).round().astype('f4')
    validation=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    anchor[n:]=np.stack([c.resampled(a,9) for a in validation['actions']]);counts[n:]=[len(a) for a in validation['actions']]
    candidates=[];candidate_n=[];labels=[];start=time.monotonic()
    for begin in range(0,len(rows),256):
        end=min(begin+256,len(rows));sim=descriptor[begin:end]@bank_x.T;top=sim.topk(96,dim=1).indices.cpu().numpy();real_indices=fitting[top]
        for i,order in enumerate(real_indices,begin):
            chosen=[];seen={rows[i]['group']}
            for j in order:
                if groups[j] in seen:continue
                seen.add(groups[j]);chosen.append(j)
                if len(chosen)==8:break
            assert len(chosen)==8
            base=anchor[i];refs=gt[chosen]
            variants=np.repeat(base[None],4,axis=0);variants[:,:,:2]*=np.array([1,.75,1.25,1.5])[:,None,None]
            paths=np.concatenate([variants,refs,.5*base[None]+.5*refs[:4]],axis=0)
            durations=np.r_[np.repeat(counts[i],4),true_n[chosen],np.round(.5*counts[i]+.5*true_n[chosen[:4]])]
            candidates.append(paths);candidate_n.append(durations)
        if begin<n:
            label_end=min(end,n);paths=torch.tensor(np.stack(candidates[begin:label_end]),device=device);ns=torch.tensor(np.stack(candidate_n[begin:label_end]),device=device)
            labels.append(target_utility(paths,ns,torch.tensor(gt[begin:label_end],device=device),torch.tensor(true_n[begin:label_end],device=device)).cpu().numpy())
        if begin%4096==0:print('Training-only route utility labels',end,'/',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    mean=query[fitting].mean(0);std=query[fitting].std(0).clip(.05)
    result=dict(ids=np.array([r['id'] for r in rows]),query=((query-mean)/std).astype('f4'),mean=mean,std=std,anchor=anchor,candidates=np.array(candidates,dtype='f4'),counts=np.array(candidate_n,dtype='f4'),labels=np.concatenate(labels).astype('f4'),held=held,training_count=np.array(n))
    temporary=destination.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**result)
    temporary.replace(destination);return result

def evaluate(task):
    row,old,candidate,count=task
    base=c.resampled(old,9);out=[]
    for w in OPTIONS:
        new=old if w==0 else c.decode((1-w)*base+w*candidate,int(np.clip(round((1-w)*len(old)+w*count),1,64)))
        out.append(c.score(new,row['actions'],metrics))
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--advantage',action='store_true');args=parser.parse_args()
    family='training_route_advantage' if args.advantage else 'training_route_energy'
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    data=prepare(device);n=int(data['training_count']);q=torch.tensor(data['query'],device=device);p=torch.tensor(data['candidates'],device=device);a=torch.tensor(data['anchor'],device=device);counts=torch.tensor(data['counts'],device=device);y=torch.tensor(data['labels'],device=device)
    fit=torch.tensor(np.flatnonzero(~data['held']),device=device);held=torch.tensor(np.flatnonzero(data['held']),device=device)
    states=[];probabilities=[];histories=[]
    signature=c.digest((VERSION+family+json.dumps(data['ids'].tolist())).encode())
    for seed in [239,1663]:
        torch.manual_seed(seed);model=RouteEnergy(q.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.04)
        if args.advantage:nn.init.zeros_(model.score[-1].weight);nn.init.zeros_(model.score[-1].bias)
        best=float(y[held,0].mean()) if args.advantage else -np.inf
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if args.advantage else None
        stale=0;history=[];start_epoch=0
        saved=ROOT/f'.cache/{family}_{seed}_last.pt'
        if saved.exists():
            ck=torch.load(saved,map_location='cpu',weights_only=True)
            compatible={signature}
            if not args.advantage:compatible.add(c.digest((VERSION+json.dumps(data['ids'].tolist())).encode()))
            assert ck['signature'] in compatible
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['best_state'];best=ck['best'];stale=ck['stale'];history=ck['history'];start_epoch=ck['epoch'];torch.set_rng_state(ck['rng'])
            if device.type=='mps':torch.mps.set_rng_state(ck['mps_rng'])
        for epoch in range(start_epoch,12):
            if stale>=3:break
            model.train();losses=[];start=time.monotonic()
            for ix in fit[torch.randperm(len(fit),device=device)].split(512):
                logits=model(q[ix],p[ix],a[ix],counts[ix])
                # Regress expected score and preserve useful ranking among plausible routes.
                target=y[ix]
                if args.advantage:
                    logits=(logits-logits[:,:1]).tanh();difference=target-target[:,:1]
                    loss=F.mse_loss(logits,difference)+.01*(-(difference/.12).softmax(1)*(logits/.12).log_softmax(1)).sum(1).mean()
                else:loss=F.mse_loss(logits.sigmoid(),target)+.04*(-(target/.12).softmax(1)*(logits/.12).log_softmax(1)).sum(1).mean()
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();losses.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                raw=torch.cat([model(q[ix],p[ix],a[ix],counts[ix]) for ix in held.split(512)])
                values=(raw-raw[:,:1]).tanh() if args.advantage else raw.sigmoid()
                chosen=values.argmax(1);quality=float(y[held].gather(1,chosen[:,None]).mean())
                baseline=float(y[held,0].mean());oracle=float(y[held].amax(1).mean())
            history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),selected_proxy=quality,baseline_proxy=baseline,oracle_proxy=oracle,seconds=time.monotonic()-start));print(seed,history[-1],flush=True)
            if quality>best+.0005:best=quality;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
            tmp=saved.with_suffix('.tmp');torch.save(dict(signature=signature,version=VERSION,epoch=epoch+1,model=model.state_dict(),best_state=state,best=best,stale=stale,history=history,optimizer=opt.state_dict(),rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None),tmp);tmp.replace(saved)
            if stale>=3:break
        model.load_state_dict(state);model.eval()
        with torch.inference_mode():
            raw=torch.cat([model(q[i:i+256],p[i:i+256],a[i:i+256],counts[i:i+256]) for i in range(n,len(q),256)])
            probabilities.append(((raw-raw[:,:1]).tanh() if args.advantage else raw.sigmoid()).cpu().numpy())
        states.append(state);histories.append(history)
    probability=np.mean(probabilities,axis=0);chosen=probability.argmax(1);candidate=data['candidates'][n:][np.arange(len(chosen)),chosen];length=data['counts'][n:][np.arange(len(chosen)),chosen]
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows'];assert data['ids'][n:].tolist()==[r['id'] for r in rows]
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,zip(rows,public['actions'],candidate,length),chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);policy=int(scores[tune].mean(0).argmax());gain=scores[audit,policy]-scores[audit,0]
    groups=np.array([r['group'] for r in rows])[audit];parts=[gain[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(239).integers(len(parts),size=(3000,len(parts)));boot=np.array([x.sum() for x in parts])[ix].sum(1)/np.array([len(x) for x in parts])[ix].sum(1)
    report=dict(version=VERSION,baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,policy].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),weight=OPTIONS[policy],tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,training_queries=n,training_candidate_pairs=int(data['labels'].size),scope='Conditional competition-utility model trained on full training-only candidate pairs. No query physical route or heldout group in reference bank; public image overlaps excluded. Training utility is an approximation; evaluation uses official scorer. Retained 49.728 proxy comparison, not paired V15. Public audit reused, hidden unknown.')
    report['prediction_target']='score gain relative to the retained route' if args.advantage else 'absolute route utility'
    c.atomic_json(ROOT/f'reports/{family}.json',report);torch.save(dict(version=VERSION,states=states,weight=OPTIONS[policy]),ROOT/f'.cache/{family}.pt');np.savez_compressed(ROOT/f'.cache/{family}_public.npz',paths=candidate,counts=length,scores=scores,probability=probability)
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
