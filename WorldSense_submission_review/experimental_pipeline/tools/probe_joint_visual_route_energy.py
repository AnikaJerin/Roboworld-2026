"""Fine-tune the final visual transformer with full-route navigation utility supervision."""
import copy,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.probe_spatial_route_energy import SpatialRouteEnergy
from tools.probe_training_route_energy import ROOT,c,metrics,prepare,evaluate,OPTIONS
from tools.prepare_visual_navigation_adaptation import load_vision
from tools.prepare_mobileclip_navigation import selected_rows

VERSION='joint-final-visual-block-route-utility-residual-v2'
FAMILY='joint_visual_route_energy_residual'

class JointVisualRouteEnergy(SpatialRouteEnergy):
    def __init__(self,dimensions):
        super().__init__(dimensions)
        self.retain_route_query=True
        vision=load_vision();self.vision=copy.deepcopy(vision.encoder.layer[-1]);self.vision_norm=copy.deepcopy(vision.layernorm)
        old=torch.load(ROOT/'spatialforge_v15/assets/word.pt',map_location='cpu',weights_only=True)
        for name,value in [('image_w',old['image.weight']),('image_b',old['image.bias']),('positions',old['position']),('value_w',old['ground.in_proj_weight'][192:288]),('value_b',old['ground.in_proj_bias'][192:288]),('out_w',old['ground.out_proj.weight']),('out_b',old['ground.out_proj.bias'])]:self.register_buffer(name,value)
    def forward(self,query,candidates,anchor,counts,prelast,words,affinity,photo_inverse=None):
        hidden=self.vision(prelast.float())
        if isinstance(hidden,tuple):hidden=hidden[0]
        hidden=self.vision_norm(hidden)[:,1:].reshape(-1,8,8,384)
        patches=hidden.reshape(-1,4,2,4,2,384).mean((2,4))
        patches=F.normalize(patches.flatten(1),dim=-1).reshape(-1,16,384)*40
        geometry=F.linear(patches,self.image_w,self.image_b)+self.positions
        geometry=F.linear(F.linear(geometry,self.value_w,self.value_b),self.out_w,self.out_b)
        if photo_inverse is not None:geometry=geometry[photo_inverse]
        evidence=torch.cat([words.float(),affinity.float()@geometry],-1)
        return super().forward(query,candidates,anchor,counts,evidence)

def score_internal(task):
    points,count,reference=task
    return c.score(c.decode(points,int(np.clip(round(count),1,64))),reference,metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    data=prepare(device);n=int(data['training_count']);ids=data['ids'].tolist();train,public_rows=selected_rows(0);assert ids==[r['id'] for r in train+public_rows]
    with np.load(ROOT/'.cache/anchored_grounding_inputs.npz') as z:hashes=z['hashes']
    index=json.loads((ROOT/'.cache/visual_navigation/index.json').read_text());lookup={};values=[]
    for path in sorted({v[0] for v in index.values()}):
        with np.load(path) as z:
            for h,v in zip(z['hashes'].tolist(),z['tokens']):lookup[h]=len(values);values.append(v)
    prelast=torch.tensor(np.stack(values),device=device);del values
    photo_indices=torch.tensor([lookup[str(h)] for h in hashes],device=device);del lookup
    info=json.loads((ROOT/'.cache/mobileclip2/token_active.json').read_text());assert info['ids']==ids
    words=torch.tensor(np.concatenate([np.load(p) for p in sorted(Path(info['folder']).glob('*.npy'))]),device=device)
    affinity=torch.tensor(np.load(ROOT/'.cache/visual_navigation/affinity.npy'),device=device)
    q=torch.tensor(data['query'],device=device);p=torch.tensor(data['candidates'],device=device);a=torch.tensor(data['anchor'],device=device);counts=torch.tensor(data['counts'],device=device);y=torch.tensor(data['labels'],device=device)
    fit=torch.tensor(np.flatnonzero(~data['held']),device=device);held=torch.tensor(np.flatnonzero(data['held']),device=device)
    grouped={}
    for i in np.flatnonzero(~data['held']):grouped.setdefault(str(hashes[i]),[]).append(int(i))
    fit_groups=[np.array(v) for v in grouped.values()]
    def batches():
        pending=[];size=0
        for group in torch.randperm(len(fit_groups)).tolist():
            pending.append(fit_groups[group]);size+=len(fit_groups[group])
            if size>=256:yield torch.tensor(np.concatenate(pending),device=device);pending=[];size=0
        if pending:yield torch.tensor(np.concatenate(pending),device=device)
    hold_groups=sorted({train[i]['group'] for i in np.flatnonzero(data['held'])},key=lambda s:c.digest(('visual-joint-official:'+s).encode()))[:64]
    hi_np=np.array([i for i in np.flatnonzero(data['held']) if train[i]['group'] in set(hold_groups)]);hi=torch.tensor(hi_np,device=device);references=[train[i]['actions'] for i in hi_np]
    prior=torch.load(ROOT/'.cache/spatial_route_energy.pt',map_location='cpu',weights_only=True)
    states=[];predictions=[];histories=[];signature=c.digest((VERSION+json.dumps(ids)).encode())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed,old in zip([6101,7039],prior['states']):
            torch.manual_seed(seed);model=JointVisualRouteEnergy(q.shape[1]);result=model.load_state_dict(old,strict=False)
            assert not result.unexpected_keys
            assert all(k.startswith(('vision.','vision_norm.')) or k in ('image_w','image_b','positions','value_w','value_b','out_w','out_b') for k in result.missing_keys)
            model.to(device)
            vision_parameters=list(model.vision.parameters())+list(model.vision_norm.parameters());vision_ids={id(v) for v in vision_parameters}
            head_parameters=[v for v in model.parameters() if v.requires_grad and id(v) not in vision_ids]
            opt=torch.optim.AdamW([dict(params=vision_parameters,lr=.00001),dict(params=head_parameters,lr=.00025)],weight_decay=.04)
            def forward(ix):
                unique,inverse=photo_indices[ix].unique(return_inverse=True)
                return model(q[ix],p[ix],a[ix],counts[ix],prelast[unique],words[ix],affinity[ix],inverse)
            def infer(indices):return torch.cat([forward(ix) for ix in indices.split(128)])
            def official_quality():
                with torch.inference_mode():
                    raw=infer(hi);chosen=raw.argmax(1);selected=p[hi,chosen].cpu().numpy();length=counts[hi,chosen].cpu().numpy()
                return float(np.mean(list(pool.map(score_internal,zip(selected,length,references),chunksize=8))))
            model.eval();best=official_quality();initial=best;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0;history=[];start_epoch=0
            checkpoint=ROOT/f'.cache/{FAMILY}_{seed}_last.pt'
            if checkpoint.exists():
                ck=torch.load(checkpoint,map_location='cpu',weights_only=True);assert ck['signature']==signature
                model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['best_state'];best=ck['best'];stale=ck['stale'];history=ck['history'];start_epoch=ck['epoch'];torch.set_rng_state(ck['rng'])
                if device.type=='mps':torch.mps.set_rng_state(ck['mps_rng'])
            for epoch in range(start_epoch,6):
                if stale>=2:break
                model.train();losses=[];started=time.monotonic();max_visual_gradient=0.
                for step,ix in enumerate(batches()):
                    raw=forward(ix);gain=(raw-raw[:,:1]).tanh();target=y[ix]-y[ix,:1]
                    loss=F.mse_loss(gain,target)+.01*(-(target/.12).softmax(1)*(gain/.12).log_softmax(1)).sum(1).mean()
                    assert torch.isfinite(loss);opt.zero_grad();loss.backward();gradient=nn.utils.clip_grad_norm_(vision_parameters,1.);nn.utils.clip_grad_norm_(head_parameters,2);max_visual_gradient=max(max_visual_gradient,float(gradient));opt.step();losses.append(float(loss.detach()))
                    if step in (15,159):print('Visual fine-tuning',seed,'epoch',epoch+1,'step',step+1,'/',int(np.ceil(len(fit)/256)),'elapsed',round(time.monotonic()-started,1),'visual_gradient',max_visual_gradient,flush=True)
                assert max_visual_gradient>0,'Visual encoder received no gradient; this was not visual fine-tuning'
                model.eval();official=official_quality()
                with torch.inference_mode():raw=infer(held);chosen=raw.argmax(1);proxy=float(y[held].gather(1,chosen[:,None]).mean())
                history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),official_internal=official,initial_official=initial,selected_proxy=proxy,visual_gradient=max_visual_gradient,seconds=time.monotonic()-started));print(seed,history[-1],flush=True)
                if official>best+.02:best=official;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
                tmp=checkpoint.with_suffix('.tmp');torch.save(dict(signature=signature,epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),best_state=state,best=best,stale=stale,history=history,rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None),tmp);tmp.replace(checkpoint)
            model.load_state_dict(state);model.eval()
            with torch.inference_mode():raw=infer(torch.arange(n,len(q),device=device));predictions.append((raw-raw[:,:1]).tanh().cpu().numpy())
            states.append(state);histories.append(history)
        probability=np.mean(predictions,axis=0);chosen=probability.argmax(1);candidate=data['candidates'][n:][np.arange(len(chosen)),chosen];length=data['counts'][n:][np.arange(len(chosen)),chosen]
        public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows'];assert ids[n:]==[r['id'] for r in rows]
        scores=np.array(list(pool.map(evaluate,zip(rows,public['actions'],candidate,length),chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);policy=int(scores[tune].mean(0).argmax());gain=scores[audit,policy]-scores[audit,0]
    groups=np.array([r['group'] for r in rows])[audit];parts=[gain[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(6101).integers(len(parts),size=(3000,len(parts)));boot=np.array([v.sum() for v in parts])[ix].sum(1)/np.array([len(v) for v in parts])[ix].sum(1)
    report=dict(version=VERSION,baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,policy].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),weight=OPTIONS[policy],tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,scope='Actual final-block DINO visual fine-tuning plus route-conditioned token/spatial attention on training-only navigation utility labels. Earlier visual blocks and working scorer retained. Selection by official internal score; frozen priors previously saw internal data, so internal results are diagnostics. Official reused public proxy audit, not paired V15; hidden unknown.')
    c.atomic_json(ROOT/f'reports/{FAMILY}.json',report);torch.save(dict(version=VERSION,states=states,weight=OPTIONS[policy]),ROOT/f'.cache/{FAMILY}.pt');np.savez_compressed(ROOT/f'.cache/{FAMILY}_public.npz',paths=candidate,counts=length,scores=scores,probability=probability)
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
