"""Explicit ordered-turn/stopping modes with metric Bayes-risk decoding.

Training labels define seven turn plans and three distance regimes. At inference
only own-query features and the incumbent route determine the posterior; no
reference route or test sibling instruction is used. The incumbent is an exact
candidate, not an averaged route.
"""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,decode,infer as base_infer,prediction_pack,ROOT,c,metrics,interval,inputs,pack,tensor_pack,Routes,paired_utility,N,D,blend

MODES=21

def plan(actions):
    yaw=np.asarray(actions)[:,2];positive=yaw.clip(0).sum();negative=-yaw.clip(max=0).sum()
    if abs(yaw.sum())>=np.pi*.75:return 5 if yaw.sum()>0 else 6
    if positive>=.6 and negative>=.6:
        left=np.flatnonzero(yaw.clip(0).cumsum()>.3);right=np.flatnonzero((-yaw.clip(max=0)).cumsum()>.3)
        return 3 if left[0]<right[0] else 4
    if positive>=np.pi/4 and positive>=negative:return 1
    if negative>=np.pi/4 and negative>positive:return 2
    return 0

class StructuredRoutes(nn.Module):
    def __init__(self,dimensions,centers):
        super().__init__();self.query=nn.Sequential(nn.Linear(dimensions+D,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,256),nn.GELU());self.classify=nn.Linear(256,MODES);self.mode=nn.Embedding(MODES,64);self.route=nn.Sequential(nn.Linear(256+D+64,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,D));self.register_buffer('centers',torch.tensor(centers,dtype=torch.float32));nn.init.zeros_(self.route[-1].weight);nn.init.zeros_(self.route[-1].bias)
    def forward(self,x,source,classes=None):
        h=self.query(torch.cat([x,source],1));logits=self.classify(h)
        if classes is not None:
            features=torch.cat([h,source,self.mode(classes)],1);route=.5*source+.5*self.centers[classes]+2*self.route(features).tanh();return route,logits
        modes=torch.arange(MODES,device=x.device)[None].expand(len(x),-1);features=torch.cat([h[:,None].expand(-1,MODES,-1),source[:,None].expand(-1,MODES,-1),self.mode(modes)],2);routes=.5*source[:,None]+.5*self.centers[None]+2*self.route(features).tanh();return routes,logits

@torch.no_grad()
def predict(net,x,source):
    net.eval();values=[];logits=[]
    for begin in range(0,len(x),256):
        p,l=net(x[begin:begin+256],source[begin:begin+256]);values.append(p.cpu().numpy());logits.append(l.cpu().numpy())
    return np.concatenate(values),np.concatenate(logits)

@torch.no_grad()
def bayes_choices(values,logits,source,betas=(0.,.25,.5,1.)):
    # Four most probable future modes approximate the conditional route posterior.
    value=np.concatenate([source[:,None],values],1);b,k=value.shape[:2];flat=value.reshape(-1,D);p,n=decode(flat);packed=prediction_pack(torch.tensor(p,dtype=torch.float32),torch.tensor(n,dtype=torch.float32));prob=torch.tensor(logits/1.5,dtype=torch.float32).softmax(1);weight,index=prob.topk(4,1);weight=weight/weight.sum(1,keepdim=True);index=index+1;scores=[];prior=[]
    for begin in range(0,b,32):
        end=min(begin+32,b);bi=torch.arange(begin,end);candidate=(bi[:,None,None]*k+torch.arange(k)[None,:,None]).expand(-1,-1,4).flatten();reference=(bi[:,None,None]*k+index[begin:end,None,:]).expand(-1,k,-1).flatten();risk=paired_utility({name:v[candidate] for name,v in packed.items()},{name:v[reference] for name,v in packed.items()}).reshape(end-begin,k,4);scores.append((risk*weight[begin:end,None]).sum(2).numpy());candidate=(bi[:,None]*k+torch.arange(k)[None]).flatten();reference=(bi[:,None]*k).expand(-1,k).flatten();prior.append(paired_utility({name:v[candidate] for name,v in packed.items()},{name:v[reference] for name,v in packed.items()}).reshape(end-begin,k).numpy())
    risk=np.concatenate(scores);anchor=np.concatenate(prior);choices=[]
    for beta in betas:choices.append((beta*anchor+(1-beta)*risk).argmax(1) if beta<1 else np.zeros(b,dtype=int))
    return value,choices

def actual_score(task):
    row,anchor,path,count,weight=task;return c.score(anchor if weight==0 or path is None else blend(anchor,path,int(count),weight),row['actions'],metrics)

def main():
    torch.set_num_threads(3);torch.manual_seed(6811);start=time.monotonic();train,public,raw,hashes=inputs();nt=len(train);saved=torch.load(ROOT/'.cache/v63_full_decoder_routes_seed6311.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:oldpoints=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in oldpoints]);oldsource=encode(points,counts);base=MixtureRoutes(x.shape[1]);base.load_state_dict(saved['best_state']);v,l=base_infer(base,x,torch.tensor(oldsource));selected=l.argmax(1);v=v[np.arange(len(x)),selected];p,n=decode(v);source=encode(p,n)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as stream:public_old=pickle.load(stream)['base']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:public_actions=[blend(a,p,int(n),1.) for a,p,n in zip(public_old,z['paths'],z['counts'])];baseline=z['candidate']
    source[nt:]=encode(np.stack([c.resampled(a,N) for a in public_actions]),np.array([len(a) for a in public_actions]));s=torch.tensor(source);target=encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train]));labels=np.array([3*plan(r['actions'])+int(np.digitize(np.exp(t[-2]),[2.,5.])) for r,t in zip(train,target)]);held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]]);fi=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,256).astype(int)];centers=np.stack([target[fi[labels[fi]==mode]].mean(0) if np.any(labels[fi]==mode) else target[fi].mean(0) for mode in range(MODES)]);net=StructuredRoutes(x.shape[1],centers);opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.06);y=torch.tensor(target);classes=torch.tensor(labels);ref=tensor_pack(pack(Routes([train[i]['actions'] for i in hi])),'cpu')
    initial_actions=[c.decode(q,int(k)) for q,k in zip(*decode(source[hi]))];initial=float(paired_utility(tensor_pack(pack(Routes(initial_actions)),'cpu'),ref).mean()*100);best=initial;state=None;beta=1.;history=[];stale=0;print('Structured stop/turn plans',np.bincount(labels,minlength=MODES).tolist(),'held incumbent',initial,flush=True)
    for epoch in range(12):
        net.train();losses=[]
        for ix in np.array_split(np.random.default_rng(6811+epoch).permutation(fi),int(np.ceil(len(fi)/512))):
            pred,logits=net(x[ix],s[ix],classes[ix]);error=F.smooth_l1_loss(pred,y[ix],reduction='none',beta=.1);pose=error[:,:-2].reshape(-1,N-1,3);geometry=pose[:,:,:2].mean()+.2*pose[:,:,2].mean()+.4*error[:,-2].mean()+.15*error[:,-1].mean();loss=geometry+.15*F.cross_entropy(logits,classes[ix]);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
        values,logits=predict(net,x[hi],s[hi]);pool,choices=bayes_choices(values,logits,source[hi]);qualities=[]
        for choice in choices:
            p,n=decode(pool[np.arange(len(hi)),choice]);actions=[c.decode(v,int(k)) for v,k in zip(p,n)];qualities.append(float(paired_utility(tensor_pack(pack(Routes(actions)),'cpu'),ref).mean()*100))
        option=int(np.argmax(qualities));quality=qualities[option];entry=dict(epoch=epoch+1,loss=float(np.mean(losses)),held_quality=quality,initial=initial,beta=[0.,.25,.5,1.][option],seconds=round(time.monotonic()-start));history.append(entry);print('Structured posterior held',entry,flush=True)
        if quality>best+.05:best=quality;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};beta=[0.,.25,.5,1.][option];stale=0
        else:stale+=1
        torch.save(dict(state=net.state_dict(),best_state=state,centers=centers,history=history,beta=beta,mean=saved['mean'],scale=saved['scale']),ROOT/'.cache/v68_structured_route_posterior.pt')
        if stale>=4:break
    paths=np.stack([c.resampled(a,N) for a in public_actions]);counts=np.array([len(a) for a in public_actions]);choice=np.zeros(len(public),dtype=int)
    if state is not None:
        net.load_state_dict(state);values,logits=predict(net,x[nt:],s[nt:]);pool,choices=bayes_choices(values,logits,source[nt:],betas=(beta,));choice=choices[0];paths,counts=decode(pool[np.arange(len(public)),choice])
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(masks['tune']);audit=np.array(masks['audit']);weights=[0.,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for w in weights:
            val=float(np.mean(list(executor.map(actual_score,[(public[i],public_actions[i],paths[i] if choice[i] else None,counts[i],w) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(val);print('Structured full-policy tuning',w,val,flush=True)
        weight=weights[int(np.argmax(tuning))];candidate=np.array(list(executor.map(actual_score,[(public[i],public_actions[i],paths[i] if choice[i] else None,counts[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    extra=candidate-baseline;ci=interval(extra,np.array([r['group'] for r in public])[audit]);report=dict(initial_held=initial,best_held=best,history=history,beta=beta,weight=weight,tuning=tuning,baseline_v63=float(baseline.mean()),candidate_walking=float(candidate.mean()),gain_vs_v63=float(extra.mean()),ci95_vs_v63=ci,export_supported=bool(best>initial and weight>0 and extra.mean()>=2 and ci[0]>0),scope='Supervised seven ordered-turn plans (left/right U-turns separated) times three stopping-distance regimes; continuous conditional routes and posterior expected metric decoding including exact incumbent. All training instructions, image-held checkpoint/decision calibration; reused public/common-parent audit, hidden unknown.')
    c.atomic_json(ROOT/'reports/v68_structured_route_posterior.json',report);np.savez_compressed(ROOT/'.cache/v68_structured_route_posterior_public.npz',paths=paths,counts=counts,choice=choice,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
