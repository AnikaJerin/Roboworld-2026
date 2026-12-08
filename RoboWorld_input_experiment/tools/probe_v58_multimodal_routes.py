"""Continuous multimodal complete routes; no finite prototype restriction.

Train on all cached training instructions. A mixture likelihood models multiple
coherent paths instead of regressing an average path. Explicit extent and stop
heads separate distance from normalized geometry. Final decisions use predicted
mixture probability, never reference-assisted selection.
"""
import argparse,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import c,metrics,interval
from tools.prepare_navigation_route_utilities import pack,tensor_pack
from tools.paired_route_utility import paired_utility
from tools.worldnav_metric_decision import Routes

K=6
N=17
D=(N-1)*3+2

def encode(points,counts):
    radius=np.maximum(.1,np.linalg.norm(points[:,:,:2],axis=-1).max(1))
    value=points[:,1:].copy();value[:,:,:2]/=radius[:,None,None];value[:,:,2]/=np.pi
    return np.c_[value.reshape(len(value),-1),np.log(radius),np.log(np.maximum(1,counts))].astype('f4')

def decode(value):
    value=np.asarray(value);points=np.pad(value[...,:-2].reshape(-1,N-1,3),((0,0),(1,0),(0,0)))
    radius=np.exp(np.clip(value[:,-2],np.log(.1),np.log(40)))
    points[:,:,:2]*=radius[:,None,None];points[:,:,2]*=np.pi
    counts=np.exp(np.clip(value[:,-1],0,np.log(64))).round().astype(int)
    return points,counts

class MixtureRoutes(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.query=nn.Sequential(nn.Linear(dimensions,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2))
        self.net=nn.Sequential(nn.Linear(512+D,512),nn.GELU(),nn.Dropout(.15),nn.Linear(512,256),nn.GELU())
        self.route=nn.Linear(256,K*D);self.prob=nn.Linear(256,K)
        nn.init.normal_(self.route.weight,std=.0003);nn.init.zeros_(self.route.bias)
        nn.init.zeros_(self.prob.weight);nn.init.zeros_(self.prob.bias)
    def forward(self,x,source):
        h=self.net(torch.cat([self.query(x),source],1));change=self.route(h).reshape(-1,K,D)
        # Each mode is a whole trajectory, including independently predicted extent/stop.
        return source[:,None]+2*change.tanh(),self.prob(h)

def objective(paths,logits,target):
    goal=target[:,None];error=F.smooth_l1_loss(paths,goal.expand_as(paths),reduction='none',beta=.1)
    pose=error[:,:,:-2].reshape(-1,paths.shape[1],N-1,3)
    component=pose[:,:,:,:2].mean((2,3))+.2*pose[:,:,:,2].mean(2)+.4*error[:,:,-2]+.15*error[:,:,-1]
    # A proper mixture objective, rather than reference-selected inference.
    temperature=.06
    return (-temperature*torch.logsumexp(logits.log_softmax(1)-component/temperature,1)).mean()

def metric_objective(paths,logits,target,reference,exact_heading=False):
    b,k=paths.shape[:2];flat=paths.reshape(-1,D)
    p=F.pad(flat[:,:-2].reshape(-1,N-1,3),(0,0,1,0))
    extent=flat[:,-2].clamp(np.log(.1),np.log(40)).exp()
    p=torch.cat([p[:,:,:2]*extent[:,None,None],p[:,:,2:]*np.pi],2)
    count=flat[:,-1].clamp(0,np.log(64)).exp().round()
    predicted=prediction_pack(p,count)
    refs={name:v[:,None].expand(-1,k,*v.shape[1:]).reshape(b*k,*v.shape[1:]) for name,v in reference.items()}
    # The ordinary paired scorer is no_grad; its unwrapped arithmetic supports
    # gradients through clipped route geometry and discrete Frechet min/max.
    if exact_heading:
        from tools.differentiable_official_heading import utility as score_utility
        utility=score_utility(predicted,refs).reshape(b,k)
    else:utility=paired_utility.__wrapped__(predicted,refs).reshape(b,k)
    risk=-(logits.softmax(1)*utility).sum(1).mean()
    return risk+.1*objective(paths,logits,target)

def prediction_pack(p,n):
    """Differentiable exact variable-knot action decoder, including clipping."""
    knots=p.shape[1]-1;step=torch.arange(65,device=p.device)[None];progress=(step/n[:,None]).clamp(max=1)*knots;lo=progress.long().clamp(max=knots-1);f=progress-lo
    poses=p.gather(1,lo[:,:,None].expand(-1,-1,3))*(1-f[:,:,None])+p.gather(1,(lo+1)[:,:,None].expand(-1,-1,3))*f[:,:,None]
    d=torch.diff(poses[:,:,:2],dim=1);d=d*torch.minimum(torch.ones_like(d[:,:,0]),2.45/d.norm(dim=-1).clamp_min(1e-9))[:,:,None]
    xy=torch.cat([torch.zeros_like(d[:,:1]),d.cumsum(1)],1);dy=torch.diff(poses[:,:,2],dim=1);dy=torch.atan2(dy.sin(),dy.cos());yaw=torch.cat([torch.zeros_like(dy[:,:1]),dy.cumsum(1)],1)
    arc=torch.cat([torch.zeros_like(dy[:,:1]),d.norm(dim=-1).cumsum(1)],1);length=arc[:,-1];query=torch.linspace(0,1,24,device=p.device)[None]*length[:,None];idx=(arc[:,None,:]<=query[:,:,None]).sum(-1).sub(1).clamp(0,63)
    low=arc.gather(1,idx);high=arc.gather(1,idx+1);fraction=(query-low)/(high-low).clamp_min(1e-9)
    points=xy.gather(1,idx[:,:,None].expand(-1,-1,2))*(1-fraction[:,:,None])+xy.gather(1,(idx+1)[:,:,None].expand(-1,-1,2))*fraction[:,:,None];ry=yaw.gather(1,idx)*(1-fraction)+yaw.gather(1,idx+1)*fraction
    return dict(points=points,xy=xy,length=length,count=n,span=xy.norm(dim=-1).amax(1).clamp_min(1e-6),positive=dy.clamp_min(0).sum(1),negative=-dy.clamp_max(0).sum(1),endyaw=yaw[:,-1],arc=arc,yaw=yaw,resampled_yaw=ry)

@torch.no_grad()
def infer(net,x,source):
    net.eval();paths=[];logits=[]
    for begin in range(0,len(x),512):
        p,l=net(x[begin:begin+512],source[begin:begin+512]);paths.append(p.cpu().numpy());logits.append(l.cpu().numpy())
    return np.concatenate(paths),np.concatenate(logits)

def score(task):
    row,base,p,n,weight=task
    return c.score(blend(base,p,int(n),weight) if weight else base,row['actions'],metrics)

def blend(base,path,count,weight):
    # Generated trajectories have 17 knots, unlike the older 9-knot prototypes.
    n=int(np.clip(round((1-weight)*len(base)+weight*count),1,64))
    coarse=c.resampled(base,len(path));q=c.resampled(base,n+1);change=weight*(path-coarse)
    for axis in range(3):q[:,axis]+=np.interp(np.linspace(0,1,n+1),np.linspace(0,1,len(path)),change[:,axis])
    return c.decode(q,n)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--seed',type=int,default=5811);ap.add_argument('--metric-risk',action='store_true');ap.add_argument('--family',default=None);args=ap.parse_args();family=args.family or ('v60_metric_routes' if args.metric_risk else 'v58_multimodal')
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');start=time.monotonic()
    print('Continuous multimodal route experiment',device,flush=True)
    train,public,raw,hashes=inputs();nt=len(train);w=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in train+public];oldpoints=z['points'];counts=z['counts']
    # Interpolate only the anchor, retaining independent 17-point generated routes.
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in oldpoints])
    src=encode(points,counts);s=torch.tensor(src,device=device)
    target=encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train]));y=torch.tensor(target,device=device)
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]]);fi=torch.tensor(np.flatnonzero(~held),device=device);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,min(768,len(hi))).astype(int)]
    refs=tensor_pack(pack(Routes([train[i]['actions'] for i in hi])),device)
    allrefs=tensor_pack(pack(Routes([r['actions'] for r in train])),device) if args.metric_risk else None
    base_actions=[c.decode(oldpoints[i],int(counts[i])) for i in hi];baseline=float(paired_utility(tensor_pack(pack(Routes(base_actions)),device),refs).mean()*100)
    torch.manual_seed(args.seed);net=MixtureRoutes(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.00005 if args.metric_risk else .0002,weight_decay=.06)
    best=-np.inf;best_state=None;history=[];stale=0
    for epoch in range(args.epochs):
        net.train();losses=[]
        for ix in fi[torch.randperm(len(fi),device=device)].split(512):
            p,l=net(x[ix],s[ix]);loss=metric_objective(p,l,y[ix],{name:v[ix] for name,v in allrefs.items()}) if args.metric_risk else objective(p,l,y[ix]);assert torch.isfinite(loss);opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2);assert torch.isfinite(norm),'Nonfinite route gradient';opt.step();losses.append(float(loss.detach()))
        value,logits=infer(net,x[hi],s[hi]);chosen=logits.argmax(1);p,n=decode(value[np.arange(len(hi)),chosen]);actions=[c.decode(a,int(k)) for a,k in zip(p,n)]
        quality=float(paired_utility(tensor_pack(pack(Routes(actions)),device),refs).mean()*100)
        entry=dict(epoch=epoch+1,loss=float(np.mean(losses)),image_held_navigation=quality,baseline=baseline,seconds=round(time.monotonic()-start));history.append(entry);print('Multimodal continuous routes',entry,flush=True)
        if quality>best+.05:best=quality;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save(dict(state=net.state_dict(),best_state=best_state,optimizer=opt.state_dict(),epoch=epoch+1,history=history,mean=w['mean'],scale=w['scale']),ROOT/f'.cache/{family}_seed{args.seed}.pt')
        if stale>=4:break
    net.load_state_dict(best_state);value,logits=infer(net,x[nt:],s[nt:]);chosen=logits.argmax(1);p,n=decode(value[np.arange(len(public)),chosen])
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(masks['tune']);audit=np.array(masks['audit'])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)['base']
    weights=[0.,.25,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for amount in weights:
            quality=float(np.mean(list(pool.map(score,[(public[i],base[i],p[i],n[i],amount) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(quality);print('Continuous complete-policy tuning',amount,quality,flush=True)
        weight=weights[int(np.argmax(tuning))]
        new=np.array(list(pool.map(score,[(public[i],base[i],p[i],n[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    gain=new-old;ci=interval(gain,np.array([r['group'] for r in public])[audit])
    report=dict(seed=args.seed,fit_instructions=len(fi),training_instructions=nt,modes=K,waypoints=N,history=history,best_image_held=best,image_held_baseline=baseline,baseline_walking=float(old.mean()),candidate_walking=float(new.mean()),gain=float(gain.mean()),ci95=ci,weight=weight,tuning=tuning,export_supported=bool(best>baseline and gain.mean()>0 and ci[0]>0),scope='Continuous mixture complete-route prediction trained on all training instructions; image-disjoint checkpoint selection; explicit extent/stopping; no reference-assisted deployment. Reused public audit/common-parent limitation remains.')
    report['metric_risk_training']=args.metric_risk
    report['risk_decoder']='All 17 knots, exact variable-length clipping and yaw wrapping.' if args.metric_risk else None
    c.atomic_json(ROOT/f'reports/{family}_seed{args.seed}.json',report)
    np.savez_compressed(ROOT/f'.cache/{family}_public_seed{args.seed}.npz',paths=p,counts=n,choice=chosen,candidate=new,baseline=old)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
