"""Ground coherent residual route hypotheses in pretrained paired image/text features."""
import copy,json,pickle,time,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from tools.probe_v15_vehicle_expected_utility import utility
from vendor import worldnav_metrics as metrics

class GroundedModes(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(dimensions),nn.Linear(dimensions,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,128),nn.GELU())
        self.head=nn.Linear(128,4*26)
        nn.init.normal_(self.head.weight,std=.001);nn.init.zeros_(self.head.bias)
    def forward(self,x,base,logn):
        out=self.head(self.context(x)).reshape(-1,4,26)
        delta=torch.cat([out.new_zeros(len(out),4,1,3),2*torch.tanh(out[:,:,:24].reshape(-1,4,8,3))],2)
        scale=out.new_tensor([.75,1.,1.5,2.])
        p=base[:,None].expand(-1,4,-1,-1).clone()
        p[:,:,:,:2]=p[:,:,:,:2]*scale[None,:,None,None]
        p=p+delta*out.new_tensor([3.,3.,2.])
        return p,logn[:,None]+out[:,:,24],out[:,:,25],delta

def errors(p,logn,target,length):
    radius=target[:,:,:2].norm(dim=-1).amax(1).clamp_min(.5)
    xy=(p[:,:,:,:2]-target[:,None,:,:2]).norm(dim=-1)
    heading=(1-torch.cos(p[:,:,:,2]-target[:,None,:,2])).mean(-1)
    plen=torch.diff(p[:,:,:,:2],dim=2).norm(dim=-1).sum(-1)
    tlen=torch.diff(target[:,:,:2],dim=1).norm(dim=-1).sum(-1).clamp_min(.1)
    return xy.mean(-1)/radius[:,None]+.4*xy[:,:,-1]/radius[:,None]+.25*heading+.1*torch.relu(plen/tlen[:,None]-1)+.05*abs(logn-length[:,None].log())

@torch.no_grad()
def route_quality(p,target):
    batch,modes=p.shape[:2];ref=target[:,None].expand(-1,modes,-1,-1).reshape(-1,9,3);pred=p.detach().reshape(-1,9,3)
    radius=ref[:,:,:2].norm(dim=-1).amax(1).clamp_min(.5)
    distances=torch.cdist(pred[:,:,:2]/radius[:,None,None],ref[:,:,:2]/radius[:,None,None]);table={}
    for i in range(9):
        for j in range(9):
            if i==j==0:table[i,j]=distances[:,i,j]
            else:
                prev=[table[k] for k in [(i-1,j),(i,j-1),(i-1,j-1)] if k in table]
                table[i,j]=torch.maximum(distances[:,i,j],torch.stack(prev,-1).amin(-1))
    plen=torch.diff(pred[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(.1)
    rlen=torch.diff(ref[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(.1)
    heading=((1+torch.cos(pred[:,:,2]-ref[:,:,2]))/2).mean(1)
    return (torch.exp(-table[8,8])*(rlen/plen).clamp(max=1)*(1+heading)/2).reshape(batch,modes)

def score(task):
    row,old,paths,counts,confidence=task
    base=c.resampled(old,9);mode=int(confidence.argmax())
    refs=np.array(paths);candidates=np.concatenate([base[None],refs],axis=0)
    expected=utility(candidates,refs)@confidence
    selected=int(expected.argmax())
    p=candidates[selected];n=len(old) if selected==0 else counts[selected-1]
    values=[c.score(old,row['actions'],metrics)]
    for point,count in [(paths[mode],counts[mode]),(p,n)]:
        for weight in [.25,.5,1.]:
            new=c.decode((1-weight)*base+weight*point,int(np.clip(round((1-weight)*len(old)+weight*count),1,64)))
            values.append(c.score(new,row['actions'],metrics))
    return values

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quality',action='store_true');args=parser.parse_args()
    family='mobileclip_route_quality' if args.quality else 'mobileclip_route_modes'
    torch.set_num_threads(3)
    active=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text());cache=np.load(active['path'])
    limit=active.get('limit',5120);train,public=selected_rows(limit);rows=train+public
    assert cache['ids'].tolist()==[r['id'] for r in rows]
    image=cache['vision'].astype('f4');text=cache['text'].astype('f4')
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    tx=pre['vectorizer'].transform(r['instruction'] for r in rows)
    encoded=pre['base'].predict(tx)
    prior=np.c_[pre['svd'].transform(tx)/pre['scale'],encoded]
    interactions=image*text[:,None]
    x=np.c_[prior,text,image.reshape(len(rows),-1),interactions.reshape(len(rows),-1)*10].astype('f4')
    base=[];logn=[]
    for v in encoded:
        xy=np.sinh(v[:18].reshape(9,2).clip(-5,5));xy-=xy[:1]
        yaw=np.unwrap(np.arctan2(v[18:27],v[27:36]));yaw-=yaw[0]
        base.append(np.c_[xy,yaw]);logn.append(v[-1])
    base=torch.tensor(np.array(base),dtype=torch.float32);logn=torch.tensor(np.array(logn),dtype=torch.float32)
    n=len(train);held=np.array([int(h[:8],16)%20==0 for h in cache['hashes'][:n]])
    fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    mean=x[fit].mean(0);std=x[fit].std(0).clip(.005);x=torch.tensor((x-mean)/std)
    targets=torch.tensor(np.stack([c.resampled(r['actions'],9) for r in train]),dtype=torch.float32)
    lengths=torch.tensor([len(r['actions']) for r in train],dtype=torch.float32)
    states=[];predictions=[];histories=[]
    for seed in [119,771]:
        torch.manual_seed(seed);model=GroundedModes(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.03)
        best=np.inf;state=None;history=[];stale=0
        for epoch in range(16):
            model.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(256):
                p,l,confidence,delta=model(x[ix],base[ix],logn[ix]);err=errors(p,l,targets[ix],lengths[ix]);labels=err.detach().argmin(1)
                ranking=2*F.mse_loss(confidence.sigmoid(),route_quality(p,targets[ix])) if args.quality else .2*F.cross_entropy(confidence,labels)
                loss=err.min(1).values.mean()+.05*err.mean()+ranking+.001*delta.square().mean()
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();losses.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                values=[];oracle=[]
                for ix in torch.tensor(held).split(512):
                    p,l,confidence,_=model(x[ix],base[ix],logn[ix]);err=errors(p,l,targets[ix],lengths[ix])
                    metric=1-route_quality(p,targets[ix]) if args.quality else err
                    values.extend(metric[torch.arange(len(ix)),confidence.argmax(1)].tolist());oracle.extend(metric.min(1).values.tolist())
            val=float(np.mean(values));history.append(dict(epoch=epoch+1,training=float(np.mean(losses)),input_only_holdout_error=val,oracle_holdout_error=float(np.mean(oracle))))
            print(seed,history[-1],flush=True)
            if val<best-.001:best=val;state=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
            if stale>=4:break
        model.load_state_dict(state);model.eval()
        with torch.inference_mode():
            parts=[model(x[i:i+256],base[i:i+256],logn[i:i+256])[:3] for i in range(n,len(rows),256)]
            p=torch.cat([a[0] for a in parts]).numpy();l=torch.cat([a[1] for a in parts]).numpy();raw_conf=torch.cat([a[2] for a in parts]);conf=raw_conf.sigmoid().numpy() if args.quality else raw_conf.softmax(-1).numpy()/2
        predictions.append((p,np.exp(l.clip(0,np.log(64))).round().clip(1,64).astype(int),conf));states.append(state);histories.append(history)
    paths=np.concatenate([v[0] for v in predictions],1);counts=np.concatenate([v[1] for v in predictions],1);confidence=np.concatenate([v[2] for v in predictions],1)
    confidence/=confidence.sum(1,keepdims=True)
    validation=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        scores=np.array(list(pool.map(score,zip(public,validation['actions'],paths,counts,confidence),chunksize=8)))
    tune=np.array(validation['tune']);audit=np.array(validation['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    group=np.array([r['group'] for r in public])[audit];blocks=[gain[group==g] for g in np.unique(group)];ix=np.random.default_rng(119).integers(len(blocks),size=(3000,len(blocks)))
    boot=np.array([b.sum() for b in blocks])[ix].sum(1)/np.array([len(b) for b in blocks])[ix].sum(1)
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),choice=choice,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,training_instructions=len(train),fit_instructions=len(fit),heldout_instructions=len(held),scope='Paired pretrained MobileCLIP2 full/left/right initial-image views + instruction, four coherent residual modes. Pilot only; public comparison uses the 49.728183 proxy, not retained V15 validation predictions. Public audit reused; no hidden score claim.')
    report['selection_training']='expected ordered fidelity' if args.quality else 'winner classification'
    c.atomic_json(ROOT/f'reports/{family}.json',report);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)
    c.atomic_json(ROOT/f'reports/{family}_{limit or "full"}.json',report)
    torch.save(dict(states=states,mean=torch.tensor(mean),std=torch.tensor(std),dimensions=x.shape[1],choice=choice),ROOT/f'.cache/{family}.pt')
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',paths=paths,counts=counts,confidence=confidence,scores=scores)

if __name__=='__main__':main()
