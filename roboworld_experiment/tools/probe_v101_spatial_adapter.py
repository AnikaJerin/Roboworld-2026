"""Full-training spatial walking adapter, initialized to confirmed V93 walking."""
import json,time,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from tools.probe_v58_multimodal_routes import ROOT,MixtureRoutes,inputs,encode,decode,blend,N,D,K,metric_objective
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import proxy,official
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack


class SpatialAdapter(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        for p in base.parameters():p.requires_grad_(False)
        self.image=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,96))
        self.context=nn.Linear(256,96);self.language=nn.Linear(768,96);self.route_query=nn.Linear(D,96)
        self.attention=nn.MultiheadAttention(96,4,batch_first=True,dropout=.1)
        self.norm=nn.LayerNorm(96)
        self.body=nn.Sequential(nn.Linear(96+D,192),nn.GELU(),nn.Dropout(.15),nn.Linear(192,128),nn.GELU())
        self.delta=nn.Linear(128,D);self.probability=nn.Linear(128,1)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias);nn.init.zeros_(self.probability.weight);nn.init.zeros_(self.probability.bias)
    def forward(self,x,s,picture):
        self.base.eval()
        with torch.no_grad():
            h=self.base.net(torch.cat([self.base.query(x),s],1));old=s[:,None]+2*self.base.route(h).reshape(-1,K,D).tanh();logits=self.base.prob(h)
        image=self.image(picture.float());text=self.language(x[:,256:1024]);memory=torch.cat([image,text[:,None]],1)
        query=self.route_query(old)+self.context(h)[:,None]+text[:,None]
        attended=self.attention(self.norm(query),memory,memory,need_weights=False)[0];features=self.body(torch.cat([query+attended,old],2))
        return old+.6*self.delta(features).tanh(),logits+self.probability(features)[...,0]


@torch.no_grad()
def infer(net,x,s,images,slots,indices):
    net.eval();values=[];prob=[]
    for start in range(0,len(indices),256):
        ix=indices[start:start+256];p,l=net(x[ix],s[ix],torch.tensor(np.asarray(images[slots[ix]]).copy(),dtype=torch.float32));values.append(p.numpy());prob.append(l.numpy())
    return np.concatenate(values),np.concatenate(prob)


def main():
    torch.set_num_threads(2);torch.manual_seed(10111);start=time.monotonic();train,public,raw,hashes=inputs();n=len(train)
    saved=torch.load(ROOT/'checkpoints/confirmed_v70/model.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:points=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in points]);s=torch.tensor(encode(points,counts));del points
    path=ROOT/'.cache/v101_spatial_images.npy';meta=path.with_suffix('.json')
    if not path.exists():
        with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:training=z['vectors'];positions={h:i for i,h in enumerate(z['hashes'].tolist())}
        with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:pub=z['vectors'].reshape(-1,16,384);ph=z['hashes'];pi=z['indices']
        images=np.lib.format.open_memmap(path,mode='w+',dtype='f2',shape=(len(training)+len(pub),16,384));images[:len(training)]=training;images[len(training):]=pub
        for h,i in zip(ph,pi):positions[str(h)]=len(training)+int(i)
        images.flush();meta.write_text(json.dumps(positions));del training,pub,images
    images=np.load(path,mmap_mode='r');positions=json.loads(meta.read_text());slots=np.array([positions[h] for h in hashes]);del positions
    y=torch.tensor(encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train])))
    refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu')
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,min(768,len(hi))).astype(int)]
    base=MixtureRoutes(x.shape[1]);base.load_state_dict(saved['best_state']);net=SpatialAdapter(base)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-4,weight_decay=.08)
    def quality():
        values,logits=infer(net,x,s,images,slots,hi);choice=logits.argmax(1);p,count=decode(values[np.arange(len(hi)),choice]);actions=[c.decode(a,int(k)) for a,k in zip(p,count)]
        return float(proxy(actions,{k:v[hi] for k,v in refs.items()}).mean())
    initial=quality();best=initial;state={k:v.detach().clone() for k,v in net.state_dict().items() if not k.startswith('base.')};history=[];stale=0
    print('Spatial adapter exact walking initializer',initial,'fit',len(fit),'trainable',sum(p.numel() for p in net.parameters() if p.requires_grad),flush=True)
    checkpoint=ROOT/'.cache/v101_spatial_adapter.pt'
    for epoch in range(8):
        net.train();order=np.random.default_rng(10111+epoch).permutation(fit);losses=[]
        for startbatch in range(0,len(order),256):
            ix=order[startbatch:startbatch+256];p,l=net(x[ix],s[ix],torch.tensor(np.asarray(images[slots[ix]]).copy(),dtype=torch.float32));loss=metric_objective(p,l,y[ix],{k:v[ix] for k,v in refs.items()},exact_heading=True)
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.);opt.step();losses.append(float(loss.detach()))
            if startbatch%16384==0:print('Spatial adapter epoch',epoch+1,'position',startbatch,'loss',losses[-1],'seconds',round(time.monotonic()-start),flush=True)
        value=quality();entry=dict(epoch=epoch+1,quality=value,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start));history.append(entry);print('Spatial adapter held',entry,flush=True)
        if value>best+.03:best=value;state={k:v.detach().clone() for k,v in net.state_dict().items() if not k.startswith('base.')};stale=0
        else:stale+=1
        torch.save(dict(best_state=state,initial=initial,best=best,history=history,source='confirmed_v70',architecture='16 spatial patch tokens plus BGE context and frozen actor hidden state; full-data continuous route/probability residual'),checkpoint)
        if stale>=3:break
    missing=net.load_state_dict(state,strict=False);assert all(k.startswith('base.') for k in missing.missing_keys) and not missing.unexpected_keys
    values,logits=infer(net,x,s,images,slots,np.arange(n,len(x)));choice=logits.argmax(1);p,count=decode(values[np.arange(len(public)),choice])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchor=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldpaths=z['paths'];oldcounts=z['counts']
    baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchor,oldpaths,oldcounts)];proposal=[blend(a,b,int(k),1.) for a,b,k in zip(anchor,p,count)]
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);strengths=[0.,.25,.5,1.];policies=[baseline]+[[blend(a,c.resampled(b,33),len(b),w) for a,b in zip(baseline,proposal)] for w in strengths[1:]];tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for w,actions in zip(strengths,policies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8)))));print('Spatial adapter tuning',w,tuning[-1],flush=True)
        chosen=int(np.argmax(tuning));actions=policies[chosen];before=np.array(list(pool.map(official,[(baseline[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(best>initial and chosen>0 and delta.mean()>0 and ci[0]>0)
    report=dict(initial=initial,best=best,history=history,baseline_walking=float(before.mean()),candidate_walking=float(after.mean()),additional_walking_gain=float(delta.mean()),ci95=ci,weight=strengths[chosen],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),scope='New spatial image-conditioned route/probability adapter trained over all 82047 training-fit instructions; frozen confirmed actor exact initializer, training-image-held checkpoint selection, separate public tuning and exact reused public audit. Initial-image 16-patch DINO features and own BGE instruction at inference. V93 vehicle gains retained, hidden overall improvement unknown.')
    (ROOT/'reports/v101_spatial_adapter.json').write_text(json.dumps(report,indent=2));np.savez_compressed(ROOT/'.cache/v101_spatial_adapter_public.npz',paths=p,counts=count,choice=choice)
    with (ROOT/'.cache/cumulative_v70/v101_spatial_adapter.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions if accepted else baseline),f)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
