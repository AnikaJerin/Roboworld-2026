"""Learn coherent refinements while preserving the verified trained word predictor."""
import json,math,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from vendor import worldnav_metrics as metrics

VERSION='preserved-spatial-refinement-v1'
WEIGHTS=[0,.25,.5,1.]

class AnchoredGrounding(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Sequential(nn.Linear(512,96),nn.LayerNorm(96))
        self.visual=nn.Sequential(nn.Linear(512,96),nn.LayerNorm(96))
        self.geometry=nn.LayerNorm(96)
        self.query=nn.Linear(189,96)
        self.position=nn.Parameter(torch.randn(16,96)*.03)
        self.word_position=nn.Parameter(torch.randn(16,96)*.025)
        self.steps=nn.Parameter(torch.randn(8,96)*.04)
        self.attention=nn.MultiheadAttention(96,4,batch_first=True)
        self.motion=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,3))
        self.duration=nn.Sequential(nn.Linear(189,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,1))
        nn.init.zeros_(self.motion[-1].weight);nn.init.zeros_(self.motion[-1].bias)
        nn.init.zeros_(self.duration[-1].weight);nn.init.zeros_(self.duration[-1].bias)
        self.temperature=nn.Parameter(torch.tensor(math.log(20.)))
    def forward(self,image,tokens,geometry,prior,teacher):
        image=image.float();tokens=tokens.float();geometry=geometry.float()
        affinity=(tokens@image.transpose(1,2)*self.temperature.exp().clamp(2,100)).softmax(-1)
        evidence=self.words(tokens)+self.word_position+affinity@(self.visual(image)+self.geometry(geometry)+self.position)
        context=torch.cat([prior,teacher.flatten(1)],1)
        query=self.query(context)[:,None]+self.steps
        grounded=self.attention(query,evidence,evidence,need_weights=False)[0]
        # Zero output preserves the starting route exactly; route and stopping changes are bounded.
        delta=torch.tanh(self.motion(torch.cat([query,grounded],-1)))*query.new_tensor([3.,3.,math.pi])
        duration=.7*torch.tanh(self.duration(context)[:,0])
        return delta,duration

def loss_function(delta,duration,anchor,target,logn,length):
    p=torch.cat([anchor[:,:1],anchor[:,1:]+delta],1)
    radius=target[:,:,:2].norm(dim=-1).amax(1).clamp_min(1.5)
    distance=torch.cdist(p[:,:,:2],target[:,:,:2])/radius[:,None,None]
    table={}
    for i in range(9):
        for j in range(9):
            if i==j==0:value=distance[:,0,0]
            else:
                previous=[table[k] for k in [(i-1,j),(i,j-1),(i-1,j-1)] if k in table]
                value=torch.maximum(distance[:,i,j],torch.stack(previous,-1).amin(-1))
            table[i,j]=value
    plen=torch.diff(p[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(.05)
    rlen=torch.diff(target[:,:,:2],dim=1).norm(dim=-1).sum(1).clamp_min(.05)
    heading=((1+torch.cos(p[:,:,2]-target[:,:,2]))/2).mean(1)
    fidelity=(1-table[8,8]).clamp_min(0)*(rlen/plen).clamp(max=1)*(1+heading)/2
    alignment=(p[:,:,:2]-target[:,:,:2]).norm(dim=-1)/radius[:,None]
    return (1-fidelity+.35*alignment.mean(1)+.25*alignment[:,-1]+.08*F.smooth_l1_loss(logn+duration,length.log(),reduction='none')).mean()

def internal_score(task):
    p,n,reference=task
    return c.score(c.decode(p,int(np.clip(round(n),1,64))),reference,metrics)

def public_score(task):
    row,old,delta,duration=task
    p=c.integrate(old);t=np.linspace(0,1,len(p));out=[];correction=np.pad(delta,((1,0),(0,0)))
    for weight in WEIGHTS:
        if weight==0:new=old
        else:
            q=p.copy()
            for axis in range(3):q[:,axis]+=weight*np.interp(t,np.linspace(0,1,9),correction[:,axis])
            new=c.decode(q,int(np.clip(round(len(old)*np.exp(weight*duration)),1,64)))
        out.append(c.score(new,row['actions'],metrics))
    return out

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,public=selected_rows(0);rows=train+public;n=len(train)
    teacher_file=ROOT/'.cache/anchored_grounding_inputs.npz'
    with np.load(teacher_file) as z:
        assert z['ids'].tolist()==[r['id'] for r in rows]
        signature=c.digest((VERSION+z['signature'].item()).encode())
        prior=torch.tensor(z['prior'],device=device);teacher=torch.tensor(z['residual'],device=device)
        geometry=torch.tensor(z['geometry'],device=device);encoded=z['encoded'];hashes=z['hashes']
        reproduction=float(z['teacher_public_max_error'])
    dense=json.loads((ROOT/'.cache/mobileclip2/dense_active.json').read_text())['index'];vectors={}
    for path in sorted({v[0] for v in dense.values()}):
        with np.load(path) as z:vectors.update(zip(z['hashes'].tolist(),z['vectors']))
    image=torch.tensor(np.stack([vectors[str(h)] for h in hashes]),device=device);del vectors
    token_info=json.loads((ROOT/'.cache/mobileclip2/token_active.json').read_text());assert token_info['ids']==[r['id'] for r in rows]
    tokens=torch.tensor(np.concatenate([np.load(p) for p in sorted(Path(token_info['folder']).glob('*.npy'))]),device=device)
    anchor=[]
    for value,residual in zip(encoded,teacher.cpu().numpy()):
        xy=np.sinh(value[:18].reshape(9,2).clip(-5,5));xy-=xy[:1]
        yaw=np.unwrap(np.arctan2(value[18:27],value[27:36]));yaw-=yaw[0]
        p=np.c_[xy,yaw];p[1:]+=residual*[3,3,2];anchor.append(p)
    anchor=torch.tensor(np.array(anchor),dtype=torch.float32,device=device)
    targets=torch.tensor(np.stack([c.resampled(r['actions'],9) for r in train]),dtype=torch.float32,device=device)
    lengths=torch.tensor([len(r['actions']) for r in train],dtype=torch.float32,device=device)
    logn=torch.tensor(encoded[:,-1],device=device)
    mask=np.array([int(h[:8],16)%20==0 for h in hashes[:n]])
    fit=torch.tensor(np.flatnonzero(~mask),device=device);held=torch.tensor(np.flatnonzero(mask),device=device)
    hold_groups=sorted({train[i]['group'] for i in np.flatnonzero(mask)},key=lambda s:c.digest(('refinement-holdout:'+s).encode()))[:64]
    hold_ix=np.array([i for i in np.flatnonzero(mask) if train[i]['group'] in set(hold_groups)])
    hi=torch.tensor(hold_ix,device=device);references=[train[i]['actions'] for i in hold_ix]
    print('Preserved predictor refinement',len(fit),'fit',len(held),'holdout; official selection',len(hi),'on',device,flush=True)
    histories=[];states=[];changes=[];duration_changes=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        with torch.inference_mode():baseline_internal=float(np.mean(list(pool.map(internal_score,zip(anchor[hi].cpu().numpy(),logn[hi].exp().cpu().numpy(),references),chunksize=8))))
        for seed in [1409,1871]:
            torch.manual_seed(seed);model=AnchoredGrounding().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.04)
            with torch.inference_mode():
                zero,count_zero=model.eval()(image[:2],tokens[:2],geometry[:2],prior[:2],teacher[:2])
                assert torch.count_nonzero(zero)==0 and torch.count_nonzero(count_zero)==0
            best=baseline_internal;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0;history=[];start_epoch=0
            checkpoint=ROOT/f'.cache/anchored_grounding_{seed}_last.pt'
            if checkpoint.exists():
                ck=torch.load(checkpoint,map_location='cpu',weights_only=True);assert ck['signature']==signature
                model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['best_state'];best=ck['best'];stale=ck['stale'];history=ck['history'];start_epoch=ck['epoch'];torch.set_rng_state(ck['rng'])
                if device.type=='mps':torch.mps.set_rng_state(ck['mps_rng'])
            for epoch in range(start_epoch,10):
                if stale>=3:break
                model.train();losses=[];start=time.monotonic()
                for ix in fit[torch.randperm(len(fit),device=device)].split(512):
                    delta,duration=model(image[ix],tokens[ix],geometry[ix],prior[ix],teacher[ix])
                    loss=loss_function(delta,duration,anchor[ix],targets[ix],logn[ix],lengths[ix])
                    assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();losses.append(float(loss.detach()))
                model.eval()
                with torch.inference_mode():
                    delta,duration=model(image[hi],tokens[hi],geometry[hi],prior[hi],teacher[hi])
                    predicted=anchor[hi].clone();predicted[:,1:]+=delta
                    internal=float(np.mean(list(pool.map(internal_score,zip(predicted.cpu().numpy(),(logn[hi]+duration).exp().cpu().numpy(),references),chunksize=8))))
                history.append(dict(epoch=epoch+1,training_loss=float(np.mean(losses)),official_internal_score=internal,internal_baseline=baseline_internal,seconds=time.monotonic()-start));print(seed,history[-1],flush=True)
                if internal>best+.02:best=internal;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
                staged=checkpoint.with_suffix('.tmp');torch.save(dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),best_state=state,best=best,stale=stale,history=history,epoch=epoch+1,rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None),staged);staged.replace(checkpoint)
            model.load_state_dict(state);model.eval();delta_parts=[];duration_parts=[]
            with torch.inference_mode():
                for start in range(n,len(rows),256):
                    sl=slice(start,start+256);delta,duration=model(image[sl],tokens[sl],geometry[sl],prior[sl],teacher[sl]);delta_parts.append(delta.cpu().numpy());duration_parts.append(duration.cpu().numpy())
            changes.append(np.concatenate(delta_parts));duration_changes.append(np.concatenate(duration_parts));histories.append(history);states.append(state)
        delta=np.mean(changes,axis=0);duration=np.mean(duration_changes,axis=0)
        validation=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
        scores=np.array(list(pool.map(public_score,zip(public,validation['actions'],delta,duration),chunksize=8)))
    tune=np.array(validation['tune']);audit=np.array(validation['audit']);choice=int(scores[tune].mean(0).argmax());gain=scores[audit,choice]-scores[audit,0]
    groups=np.array([r['group'] for r in public])[audit];parts=[gain[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(1409).integers(len(parts),size=(3000,len(parts)))
    boot=np.array([p.sum() for p in parts])[ix].sum(1)/np.array([len(p) for p in parts])[ix].sum(1)
    report=dict(version=VERSION,baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,choice].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),weight=WEIGHTS[choice],tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),teacher_reproduction_max_error=reproduction,histories=histories,training_instructions=n,scope='Frozen verified old word predictor plus new bounded world-unit route and duration correction. Native paired semantics and preserved DINO spatial values. Checkpoint selection uses official internal scores. Frozen prior/teacher saw internal training holdout during prior training, so internal score is only a refinement-selection diagnostic. Public audit reused. Public comparison is 49.728 proxy, not exact retained V15; hidden score unknown.')
    c.atomic_json(ROOT/'reports/anchored_grounding.json',report)
    torch.save(dict(version=VERSION,signature=signature,states=states,weight=WEIGHTS[choice]),ROOT/'.cache/anchored_grounding.pt')
    np.savez_compressed(ROOT/'.cache/anchored_grounding_public.npz',ids=np.array([r['id'] for r in public]),delta=delta,duration=duration,scores=scores)
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
