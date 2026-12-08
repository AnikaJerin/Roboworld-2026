"""Generate novel complete routes with multimodal autoregressive shape/stop tokens.

Coherent route generation replaces the fixed-prototype coverage bottleneck.
No waypoint MSE averaging: explicit extent, duration and eight sequential
normalized-pose tokens are trained by categorical likelihood.
"""
import copy,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from tools.train_v20_wide_routes import inputs
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_vehicle_visual_kernel import interval
from spatialforge_v14 import fresh_routes as c
from vendor import worldnav_metrics as metrics

BOS=352


class RouteAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections=nn.ModuleList([nn.Linear(d,256) for d in [256,384,384,128,1024,1024,65]])
        self.modality=nn.Parameter(torch.randn(7,256)*.02)
        self.embedding=nn.Embedding(353,256);self.position=nn.Parameter(torch.randn(10,256)*.02)
        layer=nn.TransformerDecoderLayer(256,4,1024,.1,activation='gelu',batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,2,norm=nn.LayerNorm(256));self.output=nn.Linear(256,352)
    def context(self,x):
        return torch.stack([p(v) for p,v in zip(self.projections,x.split([256,384,384,128,1024,1024,65],dim=1))],dim=1)+self.modality
    def forward(self,tokens,context):
        h=self.embedding(tokens)+self.position[:tokens.shape[1]]
        mask=torch.ones(tokens.shape[1],tokens.shape[1],dtype=torch.bool,device=tokens.device).triu(1)
        return self.output(self.decoder(h,context,tgt_mask=mask))


def token_loss(logits,target):
    return 2*F.cross_entropy(logits[:,0,:32],target[:,0])+F.cross_entropy(logits[:,1,32:96],target[:,1]-32)+8*F.cross_entropy(logits[:,2:,96:352].reshape(-1,256),(target[:,2:]-96).reshape(-1))


@torch.no_grad()
def generate(model,x,beam=1):
    model.eval();sequences=[];probabilities=[]
    for begin in range(0,len(x),128):
        batch=x[begin:begin+128];b=len(batch);memory=model.context(batch)
        tokens=torch.full((b,1,1),BOS,dtype=torch.long,device=x.device);score=torch.zeros(b,1,device=x.device)
        for step in range(10):
            k=tokens.shape[1];context=memory[:,None].expand(-1,k,-1,-1).reshape(b*k,7,256)
            logits=model(tokens.reshape(b*k,-1),context)[:,-1]
            lo,hi=(0,32) if step==0 else ((32,96) if step==1 else (96,352))
            logp=F.log_softmax(logits[:,lo:hi],dim=-1).reshape(b,k,hi-lo)
            joint=score[:,:,None]+logp
            value,index=joint.flatten(1).topk(min(beam,joint.shape[1]*joint.shape[2]),dim=1)
            parent=index//(hi-lo);new=index%(hi-lo)+lo
            tokens=torch.cat([tokens.gather(1,parent[:,:,None].expand(-1,-1,tokens.shape[2])),new[:,:,None]],dim=2);score=value
        sequences.append(tokens[:,:,1:].cpu().numpy());probabilities.append(score.cpu().numpy())
    return np.concatenate(sequences),np.concatenate(probabilities)


def decode(tokens,book):
    result=[]
    for t in tokens:
        extent=float(np.exp(book['log_extent_centers'][int(t[0])]))
        points=np.pad(book['pose_centers'][t[2:]-96]*[extent,extent,np.pi],((1,0),(0,0)))
        count=int(t[1]-32+1);result.append(c.decode(points,count))
    return result


def official(task):
    actions,reference=task
    return c.score(actions,reference,metrics)


def blend_score(task):
    row,base,new,weight=task
    if weight==0:return c.score(base,row['actions'],metrics)
    return c.score(apply_route_blend(base,c.resampled(new,9),len(new),weight),row['actions'],metrics)


def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic()
    train,public,raw,hashes=inputs();n=len(train);w=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-w['mean'])/w['scale'],-8,8).astype('f4'),device=device);del raw
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    paths=np.stack([c.resampled(r['actions'],9)[1:] for r in train]);extent=np.maximum(.1,np.linalg.norm(paths[:,:,:2],axis=2).max(1))
    normalized=paths.copy()
    normalized[:,:,:2]/=extent[:,None,None];normalized[:,:,2]/=np.pi
    with threadpool_limits(limits=3):
        sample=normalized[fit].reshape(-1,3)[::3]
        km=MiniBatchKMeans(256,batch_size=4096,n_init=3,max_iter=100,random_state=2301).fit(sample)
        pose=km.predict(normalized.reshape(-1,3)).reshape(n,8)
    boundaries=np.quantile(np.log(extent[fit]),np.linspace(0,1,33));boundaries[0]-=1e-6;boundaries[-1]+=1e-6
    radius=np.digitize(np.log(extent),boundaries[1:-1]).clip(0,31)
    centers=np.array([np.log(extent[fit])[radius[fit]==k].mean() for k in range(32)])
    counts=np.array([len(r['actions']) for r in train]).clip(1,64)
    target=torch.tensor(np.c_[radius,counts-1+32,pose+96],dtype=torch.long,device=device)
    book=dict(pose_centers=km.cluster_centers_.astype('f4'),log_extent_centers=centers.astype('f4'))
    # Quantization coverage is checked independently of model predictions.
    quantized=decode(target[held[:64]].cpu().numpy(),book)
    with ProcessPoolExecutor(max_workers=3) as pool:
        oracle=float(np.mean(list(pool.map(official,[(a,train[i]['actions']) for a,i in zip(quantized,held[:64])],chunksize=8))))
        print('Autoregressive route quantization ceiling',oracle,'not a model score',flush=True)
        torch.manual_seed(2301);model=RouteAR().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.03)
        best=-1;best_state=None;stale=0;history=[];validation=held[np.linspace(0,len(held)-1,128).astype(int)]
        for epoch in range(24):
            model.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                ix=ix.to(device);y=target[ix];tokens=torch.cat([torch.full((len(ix),1),BOS,dtype=torch.long,device=device),y[:,:-1]],1)
                logits=model(tokens,model.context(x[ix]));loss=token_loss(logits,y)/11
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();losses.append(float(loss.detach()))
            item=dict(epoch=epoch+1,token_loss=float(np.mean(losses)))
            if epoch%2==1:
                generated,_=generate(model,x[validation]);actions=decode(generated[:,0],book)
                value=float(np.mean(list(pool.map(official,[(a,train[i]['actions']) for a,i in zip(actions,validation)],chunksize=8))))
                item['clean_holdout_official_score']=value
                if value>best+.05:best=value;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
            history.append(item);print('Multimodal autoregressive route generator',item,'seconds',round(time.monotonic()-started),flush=True)
            torch.save(dict(state=model.state_dict(),best_state=best_state,optimizer=opt.state_dict(),epoch=epoch+1,history=history,book=book),ROOT/'.cache/v23_route_ar_last.pt')
            if stale>=4:break
        model.load_state_dict(best_state);model.eval();sequences,logp=generate(model,x[n:],beam=4)
        routes=decode(sequences.reshape(-1,10),book);routes=[routes[i:i+4] for i in range(0,len(routes),4)]
        prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
        # Reconstruct V21's exact public policy for the paired comparator.
        from tools.export_v18_walking_heading import apply_route_blend
        with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:logits=z['prediction']
        with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:logits=logits+z['prediction']
        proto=w['prototypes'].numpy();nc=w['counts'].numpy();base=[apply_route_blend(a,proto[k],nc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))]
        with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:p=z['paths'];ns=z['counts'];choice=z['choice']
        base=[apply_route_blend(a,p[i,k],ns[i,k],.5) for i,(a,k) in enumerate(zip(base,choice))]
        tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[0,.25,.5,1.];tuning=[]
        for weight in options:
            tasks=[(public[i],base[i],routes[i][0],weight) for i in np.flatnonzero(tune)]
            value=float(np.mean(list(pool.map(blend_score,tasks,chunksize=8))));tuning.append(value);print('AR route mode tuning',weight,value,flush=True)
        weight=options[int(np.argmax(tuning))];scores=[]
        for amount in [0,weight]:
            tasks=[(public[i],base[i],routes[i][0],amount) for i in np.flatnonzero(audit)];scores.append(np.array(list(pool.map(blend_score,tasks,chunksize=8))))
    gain=scores[1]-scores[0];report=dict(baseline_v21=float(scores[0].mean()),candidate=float(scores[1].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),weight=weight,tuning=tuning,quantization_oracle_on_training_holdout=oracle,history=history,
        scope='Novel autoregressive routes with explicit stopping extent and duration, cross-modal attention, categorical pose tokens and image-disjoint official-metric checkpoint selection. Public paired comparator replays V21 on common older parent; reused audit. No hidden score or guaranteed 61 claim.')
    c.atomic_json(ROOT/'reports/v23_autoregressive_routes.json',report)
    torch.save(dict(state=best_state,book=book,mean=w['mean'],scale=w['scale'],report=report),ROOT/'.cache/v23_route_ar.pt')
    import pickle
    with (ROOT/'.cache/v23_route_ar_public.pkl').open('wb') as f:pickle.dump(dict(ids=[r['id'] for r in public],routes=routes,logp=logp,sequences=sequences,baseline=scores[0],candidate=scores[1]),f)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)


if __name__=='__main__':main()
