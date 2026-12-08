"""Refine full-data route utility with instruction-token/spatial/candidate attention."""
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from tools.probe_training_route_energy import ROOT,c,metrics,RouteEnergy,prepare,evaluate,OPTIONS

VERSION='spatial-candidate-utility-v1'

class SpatialRouteEnergy(RouteEnergy):
    def __init__(self,dimensions):
        super().__init__(dimensions)
        for p in self.parameters():p.requires_grad_(False)
        self.word_evidence=nn.Sequential(nn.Linear(608,96),nn.LayerNorm(96))
        self.word_position=nn.Parameter(torch.randn(16,96)*.025)
        self.route_position=nn.Parameter(torch.randn(9,96)*.03)
        self.point_query=nn.Linear(7,96)
        self.context_query=nn.Linear(128,96)
        self.cross=nn.MultiheadAttention(96,4,batch_first=True)
        self.refine=nn.Sequential(nn.Linear(320,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
    def forward(self,query,candidates,anchor,counts,evidence):
        # Frozen weights alone do not freeze dropout; retain the exact inference function.
        self.query.eval();self.route.eval();self.score.eval()
        with torch.no_grad():base=super().forward(query,candidates,anchor,counts);global_context=self.query(query)
        b,k=candidates.shape[:2]
        relative=(candidates-anchor[:,None])/candidates.new_tensor([3,3,2])
        points=candidates/candidates.new_tensor([3,3,2])
        count=counts.clamp_min(1).log()[:,:,None,None].expand(-1,-1,9,1)/4
        route_query=self.point_query(torch.cat([points,relative,count],-1))+self.route_position+self.context_query(global_context)[:,None,None]
        words=self.word_evidence(evidence.float())+self.word_position
        words=words[:,None].expand(-1,k,-1,-1).reshape(b*k,16,96)
        grounded=self.cross(route_query.reshape(b*k,9,96),words,words,need_weights=False)[0].reshape(b,k,9,96)
        if getattr(self,'retain_route_query',False):grounded=grounded+route_query
        context=torch.cat([grounded.mean(2),grounded[:,:,-1],global_context[:,None].expand(-1,k,-1)],-1)
        return base+self.refine(context)[...,0]

def evidence_cache(ids,device):
    destination=ROOT/'.cache/spatial_route_evidence.npy';state_path=destination.with_suffix('.json')
    signature=c.digest(json.dumps([VERSION,ids]).encode());start=0
    if state_path.exists():
        state=json.loads(state_path.read_text());assert state['signature']==signature;start=state['offset']
    if start==len(ids):return np.load(destination,mmap_mode='r+')
    output=np.lib.format.open_memmap(destination,mode='r+' if start else 'w+',dtype='f2',shape=(len(ids),16,608))
    info=json.loads((ROOT/'.cache/mobileclip2/token_active.json').read_text());assert info['ids']==ids
    token_files=sorted(Path(info['folder']).glob('*.npy'))
    with np.load(ROOT/'.cache/anchored_grounding_inputs.npz') as z:geometry=z['geometry'];hashes=z['hashes']
    dense=json.loads((ROOT/'.cache/mobileclip2/dense_active.json').read_text())['index'];pictures={}
    for path in sorted({v[0] for v in dense.values()}):
        with np.load(path) as z:pictures.update(zip(z['hashes'].tolist(),z['vectors']))
    cursor=0;started=time.monotonic()
    with torch.inference_mode():
        for path in token_files:
            tokens=np.load(path);end=cursor+len(tokens)
            if end<=start:cursor=end;continue
            word=torch.tensor(tokens,dtype=torch.float32,device=device)
            image=torch.tensor(np.stack([pictures[str(h)] for h in hashes[cursor:end]]),dtype=torch.float32,device=device)
            values=torch.tensor(geometry[cursor:end],dtype=torch.float32,device=device)
            affinity=(word@image.transpose(1,2)*20).softmax(-1)
            output[cursor:end]=torch.cat([word,affinity@values],-1).cpu().numpy().astype('f2')
            output.flush();c.atomic_json(state_path,dict(signature=signature,offset=end))
            if cursor%4096==0:print('Grounded route evidence',end,'/',len(ids),'seconds',round(time.monotonic()-started,1),flush=True)
            cursor=end
    assert cursor==len(ids)
    return output

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    data=prepare(device);n=int(data['training_count']);ids=data['ids'].tolist()
    evidence=torch.from_numpy(np.asarray(evidence_cache(ids,device))).to(device)
    q=torch.tensor(data['query'],device=device);p=torch.tensor(data['candidates'],device=device);a=torch.tensor(data['anchor'],device=device);counts=torch.tensor(data['counts'],device=device);y=torch.tensor(data['labels'],device=device)
    fit=torch.tensor(np.flatnonzero(~data['held']),device=device);held=torch.tensor(np.flatnonzero(data['held']),device=device)
    prior=torch.load(ROOT/'.cache/training_route_advantage.pt',map_location='cpu',weights_only=True)
    states=[];predictions=[];histories=[];signature=c.digest((VERSION+json.dumps(ids)).encode())
    for seed,old in zip([3011,4909],prior['states']):
        torch.manual_seed(seed);model=SpatialRouteEnergy(q.shape[1]);model.load_state_dict(old,strict=False);model.to(device)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.05)
        def infer(indices):
            return torch.cat([model(q[ix],p[ix],a[ix],counts[ix],evidence[ix]) for ix in indices.split(256)])
        model.eval()
        with torch.inference_mode():raw=infer(held);selected=raw.argmax(1);best=float(y[held].gather(1,selected[:,None]).mean())
        initial_quality=best;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0;history=[];start_epoch=0
        checkpoint=ROOT/f'.cache/spatial_route_energy_{seed}_last.pt'
        if checkpoint.exists():
            ck=torch.load(checkpoint,map_location='cpu',weights_only=True);assert ck['signature']==signature
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['best_state'];best=ck['best'];stale=ck['stale'];history=ck['history'];start_epoch=ck['epoch'];torch.set_rng_state(ck['rng'])
            if device.type=='mps':torch.mps.set_rng_state(ck['mps_rng'])
        for epoch in range(start_epoch,10):
            if stale>=3:break
            model.train();losses=[];started=time.monotonic()
            for ix in fit[torch.randperm(len(fit),device=device)].split(256):
                raw=model(q[ix],p[ix],a[ix],counts[ix],evidence[ix]);gain=(raw-raw[:,:1]).tanh();target=y[ix]-y[ix,:1]
                loss=nn.functional.mse_loss(gain,target)+.01*(-(target/.12).softmax(1)*(gain/.12).log_softmax(1)).sum(1).mean()
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();losses.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():raw=infer(held);selected=raw.argmax(1);quality=float(y[held].gather(1,selected[:,None]).mean())
            history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),selected_proxy=quality,initial_proxy=initial_quality,baseline_proxy=float(y[held,0].mean()),seconds=time.monotonic()-started));print(seed,history[-1],flush=True)
            if quality>best+.0003:best=quality;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
            tmp=checkpoint.with_suffix('.tmp');torch.save(dict(signature=signature,epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),best_state=state,best=best,stale=stale,history=history,rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None),tmp);tmp.replace(checkpoint)
        model.load_state_dict(state);model.eval()
        with torch.inference_mode():raw=infer(torch.arange(n,len(q),device=device));predictions.append((raw-raw[:,:1]).tanh().cpu().numpy())
        states.append(state);histories.append(history)
    probability=np.mean(predictions,axis=0);chosen=probability.argmax(1);candidate=data['candidates'][n:][np.arange(len(chosen)),chosen];length=data['counts'][n:][np.arange(len(chosen)),chosen]
    public=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());rows=public['rows'];assert ids[n:]==[r['id'] for r in rows]
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,zip(rows,public['actions'],candidate,length),chunksize=8)))
    tune=np.array(public['tune']);audit=np.array(public['audit']);policy=int(scores[tune].mean(0).argmax());gain=scores[audit,policy]-scores[audit,0]
    groups=np.array([r['group'] for r in rows])[audit];parts=[gain[groups==g] for g in np.unique(groups)];ix=np.random.default_rng(3011).integers(len(parts),size=(3000,len(parts)));boot=np.array([v.sum() for v in parts])[ix].sum(1)/np.array([len(v) for v in parts])[ix].sum(1)
    report=dict(version=VERSION,baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,policy].mean()),gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),weight=OPTIONS[policy],tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,scope='Frozen full-data paired-gain route scorer plus candidate-waypoint attention over contextual instruction tokens grounded in DINO spatial values by native paired image/text similarity. Official reused proxy audit, not paired V15; hidden score unknown.')
    c.atomic_json(ROOT/'reports/spatial_route_energy.json',report);torch.save(dict(version=VERSION,states=states,weight=OPTIONS[policy]),ROOT/'.cache/spatial_route_energy.pt');np.savez_compressed(ROOT/'.cache/spatial_route_energy_public.npz',paths=candidate,counts=length,scores=scores,probability=probability)
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
