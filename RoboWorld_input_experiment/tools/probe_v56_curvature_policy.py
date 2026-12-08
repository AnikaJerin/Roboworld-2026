"""Training-matched policy improvement over distance, curvature and signed yaw.

Targets are competition utility of the actual clipped, variable-length curves.
The new decision model sees the current strong route as well as query features.
"""
import json,pickle,time,itertools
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

OPTIONS=[(1.,1.,1.)]+[o for o in itertools.product([.7,1.,1.4],[.7,1.,1.4],[.7,1.,1.4]) if o!=(1.,1.,1.)]

def variants(paths):
    delta=np.diff(paths[:,:,:2],axis=1);length=np.linalg.norm(delta,axis=-1);theta=np.arctan2(delta[:,:,1],delta[:,:,0]);theta=np.unwrap(theta,axis=1);out=[]
    for distance,curvature,yaw in OPTIONS:
        angle=theta[:,:1]+curvature*(theta-theta[:,:1]);d=np.stack([np.cos(angle),np.sin(angle)],-1)*(length*distance)[:,:,None];xy=np.pad(np.cumsum(d,axis=1),((0,0),(1,0),(0,0)));heading=paths[:,:,2]*yaw+.5*np.pad(angle-theta,((0,0),(1,0)));out.append(np.concatenate([xy,heading[:,:,None]],-1))
    return np.stack(out,1).astype('f4')

def torch_pack(p,n):
    step=torch.arange(65,device=p.device)[None];progress=(step/n[:,None]).clamp(max=1)*8;lo=progress.long().clamp(max=7);f=progress-lo;poses=p.gather(1,lo[:,:,None].expand(-1,-1,3))*(1-f[:,:,None])+p.gather(1,(lo+1)[:,:,None].expand(-1,-1,3))*f[:,:,None];d=torch.diff(poses[:,:,:2],dim=1);d=d*torch.minimum(torch.ones_like(d[:,:,0]),2.45/d.norm(dim=-1).clamp_min(1e-9))[:,:,None];xy=torch.cat([torch.zeros_like(d[:,:1]),d.cumsum(1)],1);dy=torch.diff(poses[:,:,2],dim=1);dy=torch.atan2(dy.sin(),dy.cos());yaw=torch.cat([torch.zeros_like(dy[:,:1]),dy.cumsum(1)],1);arc=torch.cat([torch.zeros_like(dy[:,:1]),d.norm(dim=-1).cumsum(1)],1);length=arc[:,-1];query=torch.linspace(0,1,24,device=p.device)[None]*length[:,None];idx=(arc[:,None,:]<=query[:,:,None]).sum(-1).sub(1).clamp(0,63);low=arc.gather(1,idx);high=arc.gather(1,idx+1);fraction=(query-low)/(high-low).clamp_min(1e-9);points=xy.gather(1,idx[:,:,None].expand(-1,-1,2))*(1-fraction[:,:,None])+xy.gather(1,(idx+1)[:,:,None].expand(-1,-1,2))*fraction[:,:,None];ry=yaw.gather(1,idx)*(1-fraction)+yaw.gather(1,idx+1)*fraction
    return dict(points=points,xy=xy,length=length,count=n,span=xy.norm(dim=-1).amax(1).clamp_min(1e-6),positive=dy.clamp_min(0).sum(1),negative=-dy.clamp_max(0).sum(1),endyaw=yaw[:,-1],arc=arc,yaw=yaw,resampled_yaw=ry)

class Improvement(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(d+25,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.25),nn.Linear(512,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,len(OPTIONS)));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,s):
        v=self.net(torch.cat([x,s],1));return (v-v[:,:1]).tanh()

def score(task):
    r,a,p=task;return c.score(apply_route_blend(a,p,len(a),1.),r['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic();train,public,raw,hashes=inputs();n=len(train);w=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:source=z['points'];counts=z['counts'];assert z['ids'].tolist()==[r['id'] for r in train+public]
    geometry=np.c_[(source[:,1:]/[3,3,2]).reshape(len(source),24),counts/20].astype('f4');s=torch.tensor(geometry,device=device);destination=ROOT/'.cache/v56_curvature_labels.npz'
    if destination.exists():
        with np.load(destination) as z:labels=z['labels']
    else:
        refs=pack(Routes([r['actions'] for r in train]));labels=[]
        for begin in range(0,n,128):
            end=min(begin+128,n);p=variants(source[begin:end]);b,k=p.shape[:2];pp=torch_pack(torch.tensor(p.reshape(-1,9,3),device=device),torch.tensor(np.repeat(counts[begin:end],k),dtype=torch.float32,device=device));rr={name:torch.tensor(v[begin:end],device=device)[:,None].expand(-1,k,*v.shape[1:]).reshape(b*k,*v.shape[1:]) for name,v in refs.items()};labels.append(paired_utility(pp,rr).reshape(b,k).cpu().numpy())
            if begin%8192==0:print('Actual-curvature utility targets',begin,'/',n,'seconds',round(time.monotonic()-started),flush=True)
        labels=np.concatenate(labels);np.savez_compressed(destination,labels=labels)
    y=torch.tensor(labels,device=device);held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fi=torch.tensor(np.flatnonzero(~held),device=device);hi=torch.tensor(np.flatnonzero(held),device=device);baseline=float(y[hi,0].mean()*100);oracle=float(y[hi].max(1).values.mean()*100);states=[];predictions=[];histories=[]
    for seed in [5611,5621]:
        torch.manual_seed(seed);net=Improvement(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.06);best=baseline;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0;history=[]
        for epoch in range(20):
            net.train();losses=[]
            for j in fi[torch.randperm(len(fi),device=device)].split(512):
                value=net(x[j],s[j]);target=y[j]-y[j,:1];loss=F.mse_loss(value,target)+.01*(-(target/.1).softmax(1)*(value/.1).log_softmax(1)).sum(1).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval();values=[]
            with torch.no_grad():
                for j in hi.split(512):k=net(x[j],s[j]).argmax(1);values.append(y[j].gather(1,k[:,None]).cpu().numpy())
            value=float(np.concatenate(values).mean()*100);item=dict(epoch=epoch+1,loss=float(np.mean(losses)),held_utility=value,baseline=baseline,reference_oracle=oracle);history.append(item)
            if value>best+.03:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Curvature policy',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        net.load_state_dict(state);net.eval()
        with torch.no_grad():predictions.append(torch.cat([net(x[j:j+512],s[j:j+512]) for j in range(n,len(x),512)]).cpu().numpy())
        states.append(state);histories.append(history)
    predicted=np.array(predictions);mean=predicted.mean(0);std=predicted.std(0);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit']);paths=variants(source[n:]);tuning=[];choices=[];penalties=[None,0.,.002,.005,.01]
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)['base']
    with ProcessPoolExecutor(max_workers=3) as pool:
        for penalty in penalties:
            value=mean-.5*std;value[:,0]+=0 if penalty is None else penalty;chosen=np.zeros(len(public),dtype=int) if penalty is None else value.argmax(1);choices.append(chosen);quality=float(np.mean(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]]) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(quality);print('Curvature policy tuning',penalty,quality,flush=True)
        option=int(np.argmax(tuning));chosen=choices[option];new=np.array(list(pool.map(score,[(public[i],base[i],paths[i,chosen[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    gain=new-old;report=dict(baseline_v40_walking=float(old.mean()),candidate=float(new.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),penalty=penalties[option],tuning=tuning,histories=histories,scope='Matched strong-policy route prior; supervised expected utility of bounded coherent distance/curvature/yaw transformations. Signed curvature amplifies or relaxes turns without mixing unrelated prototypes. Image-disjoint checkpoint selection and exact official paired reused audit; hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v56_curvature_policy.json',report);torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],report=report),ROOT/'.cache/v56_curvature_policy.pt');np.savez_compressed(ROOT/'.cache/v56_curvature_policy_public.npz',scores=predicted,choice=chosen,candidate=new);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
