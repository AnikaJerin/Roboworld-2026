"""Prior-anchored conditional route transport instead of Gaussian route generation.

The source is a replay of the strong two-stage route policy. Route identity,
extent and duration are supplied explicitly. Whole-route error is normalized
per reference, preventing long routes from dominating the fitting objective.
"""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from tools.train_v20_wide_routes import inputs
from tools.probe_v20_domain_utility import representations
from tools.probe_training_route_energy import RouteEnergy
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.prepare_navigation_route_utilities import pack,tensor_pack
from tools.paired_route_utility import paired_utility
from tools.worldnav_metric_decision import Routes
from tools.probe_vehicle_visual_kernel import c,metrics,interval

class Transport(nn.Module):
    def __init__(self,d):
        super().__init__();self.query=nn.Sequential(nn.Linear(d,256),nn.LayerNorm(256),nn.GELU());self.net=nn.Sequential(nn.Linear(256+25*2+16,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,256),nn.GELU(),nn.Linear(256,25));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,q,source,z,t):
        angle=t[:,None]*torch.arange(1,9,device=t.device)[None]*np.pi;return self.net(torch.cat([q,source,z,angle.sin(),angle.cos()],1))

def encoded(p,n):return np.c_[(p[:,1:]/[3,3,2]).reshape(len(p),24),np.log(np.maximum(1,n))/3].astype('f4')
def decoded(z):
    p=np.pad(z[:,:24].reshape(-1,8,3)*[3,3,2],((0,0),(1,0),(0,0)));n=np.exp(np.clip(z[:,-1]*3,0,np.log(64))).round().astype(int);return p,n

@torch.no_grad()
def infer(net,x,source,steps=8):
    net.eval();values=[]
    for begin in range(0,len(x),512):
        q=net.query(x[begin:begin+512]);s=source[begin:begin+512];z=s.clone()
        for k in range(steps):z=z+net(q,s,z,z.new_full((len(z),),k/steps))/steps
        values.append(z.cpu().numpy())
    return np.concatenate(values)

def prepare_source(train,public,raw,x,device):
    dest=ROOT/'.cache/v48_transport_sources.npz';ids=[r['id'] for r in train+public]
    if dest.exists():
        with np.load(dest) as z:assert z['ids'].tolist()==ids;return z['points'],z['counts']
    _,teacher=representations(raw,device);w=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy().astype('f4');n=book['counts'].numpy().astype('f4')
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:anchor=z['anchor'];counts=z['counts'][:,0]
    first=teacher.argmax(1);base=.5*anchor+.5*p[first];bn=np.clip(np.rint(.5*counts+.5*n[first]),1,64);top=np.argsort(teacher,axis=1)[:,-8:];networks=[]
    for state in w['states']:
        net=RouteEnergy(x.shape[1]).to(device);net.load_state_dict(state);net.eval();networks.append(net)
    out=[];on=[]
    with torch.inference_mode():
        for begin in range(0,len(ids),512):
            end=min(begin+512,len(ids));a=base[begin:end];lo=a.copy();hi=a.copy();lo[:,:,:2]*=.8;hi[:,:,:2]*=1.2;paths=np.concatenate([a[:,None],lo[:,None],hi[:,None],p[top[begin:end]]],1);cn=np.c_[bn[begin:end],bn[begin:end],bn[begin:end],n[top[begin:end]]];pt=torch.tensor(paths,device=device);nt=torch.tensor(cn,dtype=torch.float32,device=device);at=torch.tensor(a,device=device);score=sum(net(x[begin:end],pt,at,nt) for net in networks);choice=score.argmax(1).cpu().numpy();j=np.arange(end-begin);out.append(.5*a+.5*paths[j,choice]);on.append(np.clip(np.rint(.5*bn[begin:end]+.5*cn[j,choice]),1,64))
            if begin%16384==0:print('Strong-policy transport sources',begin,'/',len(ids),flush=True)
    points=np.concatenate(out);counts=np.concatenate(on)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:old=pickle.load(f)
    assert old['ids']==ids[len(train):];points[len(train):]=np.stack([c.resampled(a,9) for a in old['base']]);counts[len(train):]=[len(a) for a in old['base']];np.savez_compressed(dest,ids=ids,points=points,counts=counts);return points,counts

def score(task):
    row,base,path,count,weight=task
    return c.score(apply_route_blend(base,path,count,weight),row['actions'],metrics) if weight else c.score(base,row['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic();train,public,raw,hashes=inputs();n=len(train);w=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);source,counts=prepare_source(train,public,raw,x,device);del raw
    s=torch.tensor(encoded(source,counts),device=device);truth=np.stack([c.resampled(r['actions'],9) for r in train]);y=torch.tensor(encoded(truth,np.array([len(r['actions']) for r in train])),device=device);span=torch.tensor(np.maximum(.5,np.linalg.norm(truth[:,:,:2],axis=2).max(1))/3,dtype=torch.float32,device=device);held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=torch.tensor(np.flatnonzero(~held),device=device);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,min(768,len(hi))).astype(int)];hit=torch.tensor(hi,device=device);refs=tensor_pack(pack(Routes([train[i]['actions'] for i in hi])),device);base_actions=[c.decode(source[i],int(counts[i])) for i in hi];base_quality=float(paired_utility(tensor_pack(pack(Routes(base_actions)),device),refs).mean()*100)
    states=[];histories=[];predictions=[]
    for seed in [4811,4821]:
        torch.manual_seed(seed);net=Transport(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.05);best=base_quality;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0;history=[]
        for epoch in range(20):
            net.train();losses=[]
            for ix in fit[torch.randperm(len(fit),device=device)].split(512):
                src=s[ix];goal=y[ix];t=torch.rand(len(ix),device=device);noise=torch.randn_like(src)*.1;noise[:,-1]*=.2;z=(1-t[:,None])*src+t[:,None]*goal+(t*(1-t))[:,None]*noise;velocity=goal-src+(1-2*t[:,None])*noise;pred=net(net.query(x[ix]),src,z,t);delta=pred-velocity;norm=span[ix,None,None];xy=delta[:,:24].reshape(-1,8,3)[:,:,:2]/norm;loss=xy.square().mean()+.2*delta[:,:24].reshape(-1,8,3)[:,:,2].square().mean()+.1*delta[:,-1].square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            p,nc=decoded(infer(net,x[hit],s[hit]));a=[c.decode(v,int(k)) for v,k in zip(p,nc)];quality=float(paired_utility(tensor_pack(pack(Routes(a)),device),refs).mean()*100);item=dict(epoch=epoch+1,loss=float(np.mean(losses)),image_holdout_utility=quality,baseline=base_quality);history.append(item)
            if quality>best+.05:best=quality;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Prior-anchored route transport',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        net.load_state_dict(best_state);states.append(best_state);histories.append(history);predictions.append(infer(net,x[n:],s[n:]))
    prediction=np.mean(predictions,axis=0);paths,nc=decoded(prediction);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)['base']
    options=[0.,.25,.5,.75,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for amount in options:
            value=float(np.mean(list(pool.map(score,[(public[i],base[i],paths[i],nc[i],amount) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Transport policy',amount,value,flush=True)
        amount=options[int(np.argmax(tuning))];old=np.array(list(pool.map(score,[(public[i],base[i],paths[i],nc[i],0.) for i in np.flatnonzero(audit)],chunksize=8)));new=np.array(list(pool.map(score,[(public[i],base[i],paths[i],nc[i],amount) for i in np.flatnonzero(audit)],chunksize=8)))
    gain=new-old;report=dict(baseline_v40_walking=float(old.mean()),candidate=float(new.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),weight=amount,tuning=tuning,histories=histories,scope='Conditional whole-route transport starts from strong-policy routes, rather than Gaussian-only generation or direct zero-initialized absolute waypoints. Per-reference normalized geometry loss and explicit duration; image-held-out checkpoint choice; exact official paired reused audit vs V40 walking proxy. Hidden gain unknown.')
    c.atomic_json(ROOT/'reports/v48_route_transport.json',report);torch.save(dict(states=states,mean=w['mean'],scale=w['scale'],report=report),ROOT/'.cache/v48_route_transport.pt');np.savez_compressed(ROOT/'.cache/v48_route_transport_public.npz',prediction=prediction,candidate=new,baseline=old);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
