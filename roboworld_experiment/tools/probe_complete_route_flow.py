"""Scale-separated conditional flow matching and expected-score full-route decisions."""
import copy,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.paired_route_utility import choose_routes
from tools.probe_vehicle_visual_kernel import interval
from vendor import worldnav_metrics as metrics

class CompleteRouteFlow(nn.Module):
    def __init__(self,dimensions):
        super().__init__();self.condition=nn.Sequential(nn.Linear(dimensions,512),nn.LayerNorm(512),nn.SiLU(),nn.Linear(512,256),nn.SiLU());self.velocity=nn.Sequential(nn.Linear(26+256+64,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,26))
    def forward(self,value,time,condition):
        frequency=torch.exp(torch.linspace(0,np.log(1000),32,device=value.device));phase=time[:,None]*frequency[None];return self.velocity(torch.cat([value,condition,phase.sin(),phase.cos()],1))

def encode_routes(rows):
    paths=np.stack([c.resampled(r['actions'],9)[1:] for r in rows]);extent=np.maximum(.1,np.linalg.norm(paths[:,:,:2],axis=2).max(1));shape=(paths[:,:,:2]/extent[:,None,None]).reshape(len(rows),16)
    return np.c_[shape,paths[:,:,2]/np.pi,np.log(extent),np.log([len(r['actions']) for r in rows])].astype('f4')

def decode_routes(values):
    shape=values[:,:16].reshape(-1,8,2);extent=np.exp(np.clip(values[:,24],-2.3,3.7));shape=shape/np.maximum(np.linalg.norm(shape,axis=2).max(1),.1)[:,None,None]*extent[:,None,None]
    yaw=np.clip(values[:,16:24],-3,3)*np.pi;points=np.pad(np.concatenate([shape,yaw[:,:,None]],2),((0,0),(1,0),(0,0)));counts=np.clip(np.rint(np.exp(np.clip(values[:,25],0,np.log(64)))),1,64).astype(int)
    return [c.decode(p,int(count)) for p,count in zip(points,counts)]

@torch.no_grad()
def sample(model,x,mean,std,seed=381,number=12):
    generator=torch.Generator().manual_seed(seed);noise=torch.randn(len(x),number,26,generator=generator);output=[];model.eval()
    for start in range(0,len(x),128):
        batch=x[start:start+128];condition=model.condition(batch)[:,None].expand(-1,number,-1).reshape(-1,256);z=noise[start:start+len(batch)].to(x.device).reshape(-1,26)
        for step in range(12):z=z+model(z,z.new_full((len(z),),step/12),condition)/12
        value=z.cpu().numpy()*std+mean;actions=decode_routes(value);output.extend([actions[i:i+number] for i in range(0,len(actions),number)])
    return output

def score(task):
    row,actions=task;return c.score(actions,row['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0);rows=train+public;ids=[r['id'] for r in rows];n=len(train)
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:assert z['ids'].tolist()==ids;ground=z['features'].astype('f4');hashes=z['hashes'].tolist();ground_signature=z['signature'].item()
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:assert z['ids'].tolist()==ids;language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in rows);lexical=(pre['svd'].transform(tx)/pre['scale']).astype('f4');raw=np.c_[ground,language,np.stack([nav[h] for h in hashes]),lexical]
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);held=np.flatnonzero(held);xm=raw[fit].mean(0);xs=np.maximum(raw[fit].std(0),.02);x=torch.tensor(np.clip((raw-xm)/xs,-8,8).astype('f4'),device=device);del raw,ground
    target=encode_routes(train);ym=target[fit].mean(0);ys=np.maximum(target[fit].std(0),.15);y=torch.tensor((target-ym)/ys,device=device)
    torch.manual_seed(8519);model=CompleteRouteFlow(x.shape[1]).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.02)
    checkpoint=ROOT/'.cache/complete_route_flow_last.pt';signature=c.digest(json.dumps(['conditional-flow-route-v1',ids,ground_signature]).encode());best=-np.inf;best_state=None;history=[];start_epoch=0;stale=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['signature']==signature;model.load_state_dict(saved['state']);optimizer.load_state_dict(saved['optimizer']);best=saved['best'];best_state=saved['best_state'];history=saved['history'];start_epoch=saved['epoch'];stale=saved['stale'];torch.set_rng_state(saved['cpu_rng'])
        if device.type=='mps':torch.mps.set_rng_state(saved['device_rng'])
    validation=held[np.linspace(0,len(held)-1,min(128,len(held))).astype(int)];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for epoch in range(start_epoch,24):
            model.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                ix=ix.to(device);time_value=torch.rand(len(ix),device=device);noise=torch.randn(len(ix),26,device=device);truth=y[ix];mixed=(1-time_value[:,None])*noise+time_value[:,None]*truth;condition=model.condition(x[ix]);condition=condition*(torch.rand(len(ix),1,device=device)>.1)
                loss=(model(mixed,time_value,condition)-(truth-noise)).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);optimizer.step();losses.append(float(loss.detach()))
            item=dict(epoch=epoch+1,train_flow_loss=float(np.mean(losses)))
            if epoch%2==1:
                generated=sample(model,x[validation],ym,ys,number=8);selected,_=choose_routes(generated,[a[0] for a in generated],device,betas=(0.,),allow_baseline=False);official=float(np.mean(list(pool.map(score,[(train[i],a) for i,a in zip(validation,selected[0])],chunksize=8))));item['clean_holdout_official_score']=official
                if official>best+.02:best=official;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
            history.append(item);print('Complete-route flow',item,'seconds',round(time.monotonic()-started,1),flush=True)
            torch.save(dict(signature=signature,state=model.state_dict(),optimizer=optimizer.state_dict(),best=best,best_state=best_state,history=history,epoch=epoch+1,stale=stale,cpu_rng=torch.get_rng_state(),device_rng=torch.mps.get_rng_state() if device.type=='mps' else torch.get_rng_state()),checkpoint)
            if stale>=4:break
        assert best_state;model.load_state_dict(best_state);model.eval();generated=sample(model,x[n:],ym,ys,seed=8911,number=16);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());selected,matrix=choose_routes(generated,prior['actions'],device)
        scores=np.array([list(pool.map(score,[(r,a) for r,a in zip(public,actions)],chunksize=8)) for actions in selected]).T
    # beta=1 keeps the exact prior route; all selection is on the separate tuning half.
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,-1]
    report=dict(baseline=float(scores[audit,-1].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),baseline_posterior_mass=[0.,.25,.5,.75,1.][choice],choice=choice,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),history=history,scope='Pretrained instruction-conditioned visual navigation evidence plus conditional flow matching over coherent normalized shape, scale, facing and duration. Reference-free expected-score decision on sampled complete routes. Exact official final scoring. Public walking comparator is the retained 49.728 proxy; current V15 paired predictions unavailable; hidden gain unknown.')
    c.atomic_json(ROOT/'reports/complete_route_flow.json',report)
    torch.save(dict(state=best_state,xmean=xm,xstd=xs,ymean=ym,ystd=ys,dimensions=x.shape[1],signature=signature,choice=choice),ROOT/'.cache/complete_route_flow.pt')
    with (ROOT/'.cache/complete_route_flow_public.pkl').open('wb') as f:pickle.dump(dict(ids=ids[n:],samples=generated,selected=selected,scores=scores,matrix=matrix),f)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)
if __name__=='__main__':main()
