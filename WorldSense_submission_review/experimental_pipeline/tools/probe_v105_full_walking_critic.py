"""All-training counterfactual route-quality critic for the confirmed walking actor."""
import json,time,pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.probe_v58_multimodal_routes import ROOT,MixtureRoutes,inputs,encode,decode,blend,N,D,prediction_pack
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack
from spatialforge_v86.heading import utility

CACHE=ROOT/'.cache/v105_critic';CACHE.mkdir(exist_ok=True)


class Critic(nn.Module):
    def __init__(self):
        super().__init__();self.query=nn.Sequential(nn.Linear(1408,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.25),nn.Linear(256,128),nn.GELU())
        self.route=nn.Sequential(nn.Linear(D*2+2,128),nn.LayerNorm(128),nn.GELU())
        self.score=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,1));nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)
    def forward(self,x,paths,logits):
        chosen=logits.argmax(1);anchor=paths[torch.arange(len(x)),chosen];isbase=F.one_hot(chosen,paths.shape[1]).float()
        r=self.route(torch.cat([paths,paths-anchor[:,None],logits.log_softmax(1)[:,:,None],isbase[:,:,None]],2));q=self.query(x)[:,None].expand_as(r)
        return self.score(torch.cat([q,r,q*r],2))[...,0]


def prepare():
    train,public,raw,hashes=inputs();n=len(train);saved=torch.load(ROOT/'checkpoints/confirmed_v70/model.pt',map_location='cpu',weights_only=False);rows=train+public
    if (CACHE/'ready.json').exists():
        meta=json.loads((CACHE/'ready.json').read_text());assert meta['ids']==[r['id'] for r in rows]
        return rows,n,hashes,{k:np.load(CACHE/(k+'.npy'),mmap_mode='r') for k in ['features','paths','logits','labels']}
    x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:points=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in points]);s=torch.tensor(encode(points,counts));del points
    images=np.load(ROOT/'.cache/v101_spatial_images.npy',mmap_mode='r');positions=json.loads((ROOT/'.cache/v101_spatial_images.json').read_text());slots=np.array([positions[h] for h in hashes])
    refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu');net=MixtureRoutes(x.shape[1]);net.load_state_dict(saved['best_state']);net.eval()
    shapes=dict(features=(len(rows),1408),paths=(len(rows),6,D),logits=(len(rows),6),labels=(n,6));arrays={k:np.lib.format.open_memmap(CACHE/(k+'.npy'),mode='w+',dtype='f4' if k=='labels' else 'f2',shape=v) for k,v in shapes.items()};start=time.monotonic()
    with torch.no_grad():
        for begin in range(0,len(rows),512):
            end=min(begin+512,len(rows));ix=np.arange(begin,end);h=net.net(torch.cat([net.query(x[ix]),s[ix]],1));values=s[ix,None]+2*net.route(h).reshape(-1,6,D).tanh();logits=net.prob(h)
            grid=np.asarray(images[slots[ix]],dtype='f4').reshape(-1,4,4,384);vision=np.c_[grid.mean((1,2)),grid[:,:,:2].mean((1,2))-grid[:,:,2:].mean((1,2)),grid[:,:2].mean((1,2))-grid[:,2:].mean((1,2))]
            arrays['features'][ix]=np.c_[h.numpy(),vision];arrays['paths'][ix]=values.numpy();arrays['logits'][ix]=logits.numpy()
            if begin<n:
                count=min(end,n)-begin;p,cnt=decode(values[:count].reshape(-1,D).numpy());pred=prediction_pack(torch.tensor(p,dtype=torch.float32),torch.tensor(cnt,dtype=torch.float32));ref={k:v[begin:begin+count].repeat_interleave(6,dim=0) for k,v in refs.items()};arrays['labels'][begin:begin+count]=utility(pred,ref).reshape(-1,6).numpy()*100
            if begin%16384==0:print('Counterfactual critic labels',begin,'/',len(rows),'seconds',round(time.monotonic()-start),flush=True)
    for v in arrays.values():v.flush()
    (CACHE/'ready.json').write_text(json.dumps(dict(ids=[r['id'] for r in rows],ntrain=n)))
    return rows,n,hashes,arrays


@torch.no_grad()
def predict(net,data,indices,mean,scale):
    net.eval();out=[]
    for start in range(0,len(indices),512):
        ix=indices[start:start+512];x=torch.tensor(np.clip((np.asarray(data['features'][ix],dtype='f4')-mean)/scale,-8,8));p=torch.tensor(np.asarray(data['paths'][ix],dtype='f4'));l=torch.tensor(np.asarray(data['logits'][ix],dtype='f4'));out.append(net(x,p,l).numpy())
    return np.concatenate(out)


def main():
    torch.set_num_threads(2);torch.manual_seed(10511);start=time.monotonic();rows,n,hashes,data=prepare();held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);labels=np.asarray(data['labels']);oldchoice=np.asarray(data['logits']).argmax(1);base=labels[np.arange(n),oldchoice[:n]];initial=float(base[hi].mean());oracle=float(labels[hi].max(1).mean());print('Held critic initial',initial,'reference-selected diagnostic upper bound',oracle,'potential',oracle-initial,flush=True)
    mean=np.asarray(data['features'][fit],dtype='f4').mean(0);scale=np.asarray(data['features'][fit],dtype='f4').std(0).clip(.05);net=Critic();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.1);best=initial;state={k:v.detach().clone() for k,v in net.state_dict().items()};selected_margin=2.;history=[];stale=0
    for epoch in range(12):
        net.train();losses=[];order=np.random.default_rng(10511+epoch).permutation(fit)
        for startbatch in range(0,len(order),512):
            ix=order[startbatch:startbatch+512];x=torch.tensor(np.clip((np.asarray(data['features'][ix],dtype='f4')-mean)/scale,-8,8));p=torch.tensor(np.asarray(data['paths'][ix],dtype='f4'));l=torch.tensor(np.asarray(data['logits'][ix],dtype='f4'));truth=torch.tensor(labels[ix]);target=truth-torch.tensor(base[ix])[:,None];score=net(x,p,l)
            loss=.1*F.smooth_l1_loss(score,target,beta=3.)+5*F.kl_div((score/5).log_softmax(1),(truth/5).softmax(1),reduction='batchmean');opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        scores=predict(net,data,hi,mean,scale);candidates=[]
        for margin in [0.,.25,.5,1.,2.]:
            choice=scores.argmax(1);change=scores[np.arange(len(hi)),choice]-scores[np.arange(len(hi)),oldchoice[hi]];choice=np.where(change>margin,choice,oldchoice[hi]);value=float(labels[hi,choice].mean());candidates.append((value,margin))
        value,margin=max(candidates);entry=dict(epoch=epoch+1,held=value,margin=margin,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start));history.append(entry);print('Full walking critic',entry,flush=True)
        if value>best+.03:best=value;state={k:v.detach().clone() for k,v in net.state_dict().items()};selected_margin=margin;stale=0
        else:stale+=1
        torch.save(dict(state=state,mean=mean,scale=scale,margin=selected_margin,initial=initial,best=best,history=history),ROOT/'.cache/v105_full_walking_critic.pt')
        if stale>=3:break
    net.load_state_dict(state);qi=np.arange(n,len(rows));scores=predict(net,data,qi,mean,scale);choice=scores.argmax(1);change=scores[np.arange(len(qi)),choice]-scores[np.arange(len(qi)),oldchoice[qi]];choice=np.where(change>selected_margin,choice,oldchoice[qi]);values=np.asarray(data['paths'][qi],dtype='f4');p,cnt=decode(values[np.arange(len(qi)),choice])
    # Half precision storage is feature-only: rebuild the exact incumbent separately.
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:priorp=z['paths'];priorn=z['counts']
    baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,priorp,priorn)];proposal=[aa if k==oldchoice[n+i] else blend(a,b,int(c),1.) for i,(aa,a,b,c,k) in enumerate(zip(baseline,anchors,p,cnt,choice))]
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);strengths=[0.,.25,.5,1.];policies=[baseline]+[[aa if aa is bb else blend(aa,c.resampled(bb,33),len(bb),w) for aa,bb in zip(baseline,proposal)] for w in strengths[1:]];public=rows[n:];tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for w,actions in zip(strengths,policies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8)))));print('Full critic official tuning',w,tuning[-1],flush=True)
        chosen=int(np.argmax(tuning));actions=policies[chosen];before=np.array(list(pool.map(official,[(baseline[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(best>initial and chosen>0 and delta.mean()>0 and ci[0]>0)
    report=dict(initial=initial,best=best,oracle_diagnostic=oracle,history=history,margin=selected_margin,weight=strengths[chosen],tuning=tuning,baseline_walking=float(before.mean()),candidate_walking=float(after.mean()),additional_walking_gain=float(delta.mean()),ci95=ci,accepted=accepted,seconds=round(time.monotonic()-start),scope='Counterfactual scores for all six generated modes trained on all 82047 training-fit instructions. Only own-image spatial statistics, frozen actor hidden context, generated routes and logits at inference. 4287 actor-held training instructions select checkpoint/margin; public tuning strength, exact reused public audit acceptance. Reference-selected upper bound is diagnostic only. V93 vehicle retained; hidden gain unknown.')
    (ROOT/'reports/v105_full_walking_critic.json').write_text(json.dumps(report,indent=2))
    with (ROOT/'.cache/cumulative_v70/v105_full_walking_critic.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions if accepted else baseline),f)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
