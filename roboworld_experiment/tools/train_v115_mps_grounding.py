"""Full-data, resumable joint visual/language adaptation on the local Metal GPU."""
import argparse,gc,hashlib,json,math,pickle,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v58_multimodal_routes import MixtureRoutes,inputs,encode,decode,N,metric_objective,objective,blend,Routes,pack,tensor_pack
from tools.probe_v71_grounded_official_risk import TaskGroundedRoutes
from tools.probe_v67_highres_joint_routes import cache
from tools.probe_v68_structured_route_posterior import plan
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import proxy,official

DEST=ROOT/'checkpoints/v115_mps_grounding';DEST.mkdir(exist_ok=True)


class StableActor(MixtureRoutes):
    def forward(self,x,source):
        with torch.autocast(x.device.type,enabled=False):return super().forward(x.float(),source.float())


def save(path,data):
    temp=path.with_suffix('.upload');torch.save(data,temp);temp.replace(path)


def model_create(saved):
    base=StableActor(len(saved['mean']));base.load_state_dict(saved['best_state']);net=TaskGroundedRoutes(base)
    # Warm compatible attention/language layers; the larger visual encoder and
    # its projection start from the proper pretrained Base representation.
    warm=torch.load(ROOT/'.cache/v79_cumulative_grounding.pt',map_location='cpu',weights_only=False)['best_state'];state=net.state_dict();copied=[]
    for key,value in warm.items():
        if not key.startswith(('base.','visual.','visual_norm.','vision_project.')) and key in state and value.shape==state[key].shape:state[key]=value;copied.append(key)
    net.load_state_dict(state);del warm,state
    for head in [net.xy_yaw,net.stop,net.probability]:nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    return net,copied


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=8);parser.add_argument('--batch',type=int,default=64);parser.add_argument('--evaluate-every',type=int,default=8192);parser.add_argument('--evaluate-only',action='store_true');args=parser.parse_args();assert torch.backends.mps.is_available(),'Metal is blocked inside the sandbox.';device='mps';torch.set_num_threads(2);torch.manual_seed(11511);start=time.monotonic()
    source=ROOT/'checkpoints/confirmed_v70/model.pt';source_sha=hashlib.sha256(source.read_bytes()).hexdigest();assert source_sha=='fc592dc74e97cc080f00f5f25c877ae9f2dcd3d403321ccd84e3047477bd2e83';saved=torch.load(source,map_location='cpu',weights_only=False)
    train,public,raw,hashes=inputs();n=len(train);x=torch.from_numpy(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:assert z['ids'].tolist()==[r['id'] for r in train+public];points=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in points]);s=torch.from_numpy(encode(points,counts));del points
    truthpoints=np.stack([c.resampled(r['actions'],N) for r in train]);y=torch.from_numpy(encode(truthpoints,np.array([len(r['actions']) for r in train])));auxplan=torch.tensor([plan(r['actions']) for r in train],dtype=torch.long);auxstop=torch.tensor(np.digitize(np.linalg.norm(truthpoints[:,:,:2],axis=2).max(1),[2.,5.]),dtype=torch.long);del truthpoints
    refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu');held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);assert len(fit)==82047 and len(hi)==4287
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();tokens=tokenizer.encode_batch([r['instruction'] for r in train+public]);lengths=np.array([len(t.ids) for t in tokens]);assert lengths.max()<=160;ids=torch.zeros(len(x),160,dtype=torch.long)
    for i,t in enumerate(tokens):ids[i,:len(t.ids)]=torch.tensor(t.ids)
    del tokens
    vision,position=cache();assert set(hashes)<=set(position);slots=np.array([position[h] for h in hashes]);prefix_meta=json.loads((ROOT/'.cache/v67_highres_joint/prefix.json').read_text());configuration=dict(source_sha256=source_sha,prefix_signature=prefix_meta['signature'],epochs=args.epochs,batch=args.batch,seed=11511,train_fit=len(fit),train_held=len(hi),image_size=[224,140],token_limit=160,ema=.998,architecture='DINOv2-Base last four blocks, MiniLM last three blocks, whole-route attention, frozen confirmed actor and full-route risk/auxiliary perception targets')
    configpath=DEST/'configuration.json'
    if configpath.exists():assert json.loads(configpath.read_text())==configuration
    else:configpath.write_text(json.dumps(configuration,indent=2))
    net,copied=model_create(saved);net.to(device);del saved;gc.collect();params=[p for p in net.parameters() if p.requires_grad];named=[(name,p) for name,p in net.named_parameters() if p.requires_grad]
    groups=[]
    for prefix,lr in [('visual.',5e-6),('visual_norm.',5e-6),('language.',1e-6),('vision_project.',1e-4)]:
        group=[p for name,p in named if name.startswith(prefix)]
        if group:groups.append(dict(params=group,lr=lr,base_lr=lr))
    other=[p for name,p in named if not name.startswith(('visual.','visual_norm.','language.','vision_project.'))];groups.append(dict(params=other,lr=5e-5,base_lr=5e-5));optimizer=torch.optim.AdamW(groups,weight_decay=.05,foreach=False);scaler=torch.amp.GradScaler('mps',init_scale=128.);ema=[p.detach().clone() for p in params]
    def batch(ix):
        length=min(160,int(math.ceil(lengths[ix].max()/32)*32));return x[ix].to(device),s[ix].to(device),ids[ix,:length].to(device),torch.tensor(np.asarray(vision[slots[ix]]).copy(),dtype=torch.float32,device=device)
    @torch.no_grad()
    def predictions(indices,model=True):
        net.eval();out=[];probs=[];old=[]
        for begin in range(0,len(indices),args.batch):
            ix=indices[begin:begin+args.batch];xx,ss,tt,vv=batch(ix)
            with torch.autocast('mps',dtype=torch.float16):
                if model:p,l=net(xx,ss,tt,vv)
                else:p,l=net.base(xx,ss)
            out.append(p.float().cpu().numpy());probs.append(l.float().cpu().numpy())
        return np.concatenate(out),np.concatenate(probs)
    def quality(use_ema):
        current=None
        if use_ema:
            current=[p.detach().clone() for p in params]
            with torch.no_grad():torch._foreach_copy_(params,ema)
        values,prob=predictions(hi,model=use_ema);choice=prob.argmax(1);p,count=decode(values[np.arange(len(hi)),choice]);actions=[c.decode(a,int(k)) for a,k in zip(p,count)];value=float(proxy(actions,{k:v[hi] for k,v in refs.items()}).mean())
        if current is not None:
            with torch.no_grad():torch._foreach_copy_(params,current)
            del current
        net.train();return value
    currentpath=DEST/'current.pt';epoch=cursor=step=stale_epochs=0;history=[];best=initial=quality(False);best_epoch=-1;print('Local full-data GPU initializer',initial,'trainable',sum(p.numel() for p in params),'fit',len(fit),'held',len(hi),flush=True)
    if currentpath.exists():
        resumed=torch.load(currentpath,map_location='cpu',weights_only=False);net.load_state_dict(resumed['state']);optimizer.load_state_dict(resumed['optimizer']);scaler.load_state_dict(resumed['scaler']);ema=[v.to(device) for v in resumed['ema']];epoch=resumed['epoch'];cursor=resumed['cursor'];step=resumed['step'];best=resumed['best'];initial=resumed['initial'];history=resumed['history'];stale_epochs=resumed['stale_epochs'];best_epoch=resumed['best_epoch'];torch.set_rng_state(resumed['cpu_rng']);torch.mps.set_rng_state(resumed['mps_rng']);del resumed;print('Resumed full-data GPU',epoch,cursor,'best',best,flush=True)
    else:save(DEST/'best.pt',dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},quality=initial,identity=True,configuration=configuration))
    def checkpoint(ep,pos):
        save(currentpath,dict(state=net.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),ema=ema,epoch=ep,cursor=pos,step=step,best=best,initial=initial,history=history,stale_epochs=stale_epochs,best_epoch=best_epoch,cpu_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state()))
        (ROOT/'reports/v115_mps_training_progress.json').write_text(json.dumps(dict(epoch=ep+1,position=pos,fit=len(fit),step=step,initial=initial,best=best,history=history,seconds=round(time.monotonic()-start),source_preserved=True),indent=2))
    total_steps=int(math.ceil(len(fit)/args.batch))*args.epochs;last_eval=-1;last_print=time.monotonic();epoch_start=time.monotonic()
    for ep in range(epoch,args.epochs if not args.evaluate_only else epoch):
        order=np.random.default_rng(11511+ep).permutation(fit);begin_at=cursor if ep==epoch else 0;epoch_best_before=best;losses=[]
        for begin in range(begin_at,len(order),args.batch):
            net.train();ix=order[begin:begin+args.batch];xx,ss,tt,vv=batch(ix);warm=min(1.,(step+1)/100);cosine=.25+.75*.5*(1+math.cos(math.pi*min(1.,step/max(1,total_steps))))
            for group in optimizer.param_groups:group['lr']=group['base_lr']*warm*cosine
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('mps',dtype=torch.float16):p,l=net(xx,ss,tt,vv)
            yy=y[ix].to(device);reference={k:v[ix].to(device) for k,v in refs.items()};loss=metric_objective(p.float(),l.float(),yy,reference,exact_heading=True)+.1*objective(p.float(),l.float(),yy)+.03*(F.cross_entropy(net.auxiliary_logits[:,:7].float(),auxplan[ix].to(device))+F.cross_entropy(net.auxiliary_logits[:,7:].float(),auxstop[ix].to(device)))
            assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(params,1.);scaler.step(optimizer);scaler.update();step+=1;losses.append(float(loss.detach().cpu()))
            if step%8==0:
                with torch.no_grad():torch._foreach_lerp_(ema,[p.detach() for p in params],1-.998**8)
            pos=begin+len(ix)
            if time.monotonic()-last_print>=25 or begin==begin_at:
                print('Full GPU training',dict(epoch=ep+1,position=pos,total=len(order),loss=losses[-1],seconds=round(time.monotonic()-start),best=best),flush=True);last_print=time.monotonic()
            if step%64==0:checkpoint(ep,pos)
            if pos//args.evaluate_every>max(begin,0)//args.evaluate_every or pos==len(order):
                value=quality(True);entry=dict(epoch=ep+1,position=pos,held=value,initial=initial,seconds=round(time.monotonic()-start));history.append(entry);print('Full GPU image-held quality',entry,flush=True)
                if value>best+.03:
                    best=value;best_epoch=ep
                    with torch.no_grad():
                        current=[p.detach().clone() for p in params];torch._foreach_copy_(params,ema);save(DEST/'best.pt',dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},quality=best,identity=False,configuration=configuration));torch._foreach_copy_(params,current);del current
                checkpoint(ep,pos)
        stale_epochs=stale_epochs+1 if best<=epoch_best_before+.03 else 0;cursor=0;checkpoint(ep+1,0)
        if ep>=2 and stale_epochs>=3:print('Three complete epochs without a held-image gain; retaining best checkpoint.',flush=True);break
    chosen=torch.load(DEST/'best.pt',map_location='cpu',weights_only=False);net.load_state_dict(chosen['state']);del chosen;values,prob=predictions(np.arange(n,len(x)),True);choice=prob.argmax(1);p,count=decode(values[np.arange(len(public)),choice])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldp=z['paths'];oldn=z['counts']
    baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,oldp,oldn)];proposal=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,p,count)];parent_family='v114_depth_walking' if (CACHE/'v114_depth_walking.pkl').exists() else 'v111_depth_walking';parent=__import__('pickle').load((CACHE/(parent_family+'.pkl')).open('rb'))['public_actions'];strengths=[0.,.25,.5,1.];policies=[parent]+[[blend(a,c.resampled(b,33),len(b),w) for a,b in zip(parent,proposal)] for w in strengths[1:]]
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for w,actions in zip(strengths,policies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8)))));print('Full GPU final official tuning',w,tuning[-1],flush=True)
        k=int(np.argmax(tuning));actions=policies[k];before=np.array(list(pool.map(official,[(parent[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(best>initial and k>0 and delta.mean()>0 and ci[0]>0);report=dict(initial=initial,best=best,history=history,parent=parent_family,baseline_walking=float(before.mean()),candidate_walking=float(after.mean()),additional_walking_gain=float(delta.mean()),additional_overall_reweighted_public_gain=float(delta.mean())*8488/15303,ci95=ci,strength=strengths[k],tuning=tuning,accepted=accepted,seconds=round(time.monotonic()-start),configuration=configuration,scope='Full training-fit image set; higher-resolution spatial DINOv2-Base four blocks plus three language blocks, auxiliary perception and complete-route risk. All 4287 training-held instructions select EMA checkpoint; final public tuning and exact reused public audit compare against the latest retained walking prefix. Source V70 and all vehicle improvements remain protected; hidden gain unknown.')
    (ROOT/'reports/v115_mps_grounding.json').write_text(json.dumps(report,indent=2));np.savez_compressed(CACHE/'v115_public_predictions.npz',paths=p,counts=count,choice=choice)
    with (CACHE/'v115_mps_grounding.pkl').open('wb') as f:__import__('pickle').dump(dict(report=report,public_actions=actions if accepted else parent),f)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
