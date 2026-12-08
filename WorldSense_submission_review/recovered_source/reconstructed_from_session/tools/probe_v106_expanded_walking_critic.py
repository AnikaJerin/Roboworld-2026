"""Broaden physical route coverage and learn input-conditioned metric gains."""
import json,time,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v58_multimodal_routes import encode,decode,blend,D,N,prediction_pack,Routes,pack,tensor_pack
from tools.prepare_mobileclip_navigation import selected_rows
from tools.probe_v105_full_walking_critic import Critic,predict
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official
from spatialforge_v86.heading import utility

DEST=ROOT/'.cache/v106_critic';DEST.mkdir(exist_ok=True)
VARIANTS=[dict(name='baseline')]+[dict(name=f'extent_{s}',xy=s) for s in [.7,.85,1.15,1.3]]+[dict(name=f'bend_{a}',bend=a) for a in [-.3,-.15,.15,.3]]+[dict(name=f'heading_{s}',yaw=s) for s in [.8,1.2]]+[dict(name=f'curve_{s}_{a}',xy=s,bend=a) for s in [.85,1.15] for a in [-.15,.15]]+[dict(name=f'duration_{s}',count=s) for s in [.8,1.2]]+[dict(name=f'progress_{s}',time=s) for s in [.85,1.15]]


def change(p,n,variant):
    p=np.asarray(p).copy();n=np.asarray(n).copy();batch=len(p);t=np.linspace(0,1,p.shape[1]);angle=variant.get('bend',0.)
    if angle:
        theta=angle*t;old=p[:,:,:2].copy();p[:,:,0]=np.cos(theta)*old[:,:,0]-np.sin(theta)*old[:,:,1];p[:,:,1]=np.sin(theta)*old[:,:,0]+np.cos(theta)*old[:,:,1]
        a=np.diff(old,axis=1);b=np.diff(p[:,:,:2],axis=1);delta=np.arctan2(b[:,:,1],b[:,:,0])-np.arctan2(a[:,:,1],a[:,:,0]);p[:,1:,2]+=.5*np.arctan2(np.sin(delta),np.cos(delta))
    p[:,:,:2]*=variant.get('xy',1.);p[:,:,2]*=variant.get('yaw',1.);n=np.clip(np.rint(n*variant.get('count',1.)),1,64).astype(int)
    if 'time' in variant:
        q=t**variant['time'];p=np.stack([np.stack([np.interp(q,t,row[:,j]) for j in range(3)],1) for row in p])
    return p,n


def candidates(p,n):
    values=[]
    for variant in VARIANTS:
        q,cnt=change(p,n,variant);values.append(encode(q,cnt))
    return np.stack(values,1)


def transform_action(a,variant):
    if variant==VARIANTS[0]:return np.asarray(a)
    p=c.integrate(a);q,n=change(p[None],np.array([len(a)]),variant);return c.decode(q[0],int(n[0]))


def prepare():
    train,public=selected_rows(0);rows=train+public;n=len(train)
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:hashes=z['hashes'].tolist()
    features=np.load(ROOT/'.cache/v105_critic/features.npy',mmap_mode='r');oldpaths=np.load(ROOT/'.cache/v105_critic/paths.npy',mmap_mode='r');oldlogits=np.load(ROOT/'.cache/v105_critic/logits.npy',mmap_mode='r');k=len(VARIANTS)
    if not (DEST/'ready.json').exists():
        paths=np.lib.format.open_memmap(DEST/'paths.npy',mode='w+',dtype='f2',shape=(len(rows),k,D));labels=np.lib.format.open_memmap(DEST/'labels.npy',mode='w+',dtype='f4',shape=(n,k));refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu');start=time.monotonic()
        with torch.no_grad():
            for begin in range(0,len(rows),256):
                end=min(begin+256,len(rows));ix=np.arange(begin,end);choice=np.asarray(oldlogits[ix]).argmax(1);base=np.asarray(oldpaths[ix],dtype='f4')[np.arange(len(ix)),choice];p,cnt=decode(base);value=candidates(p,cnt);paths[ix]=value
                if begin<n:
                    count=min(end,n)-begin;q,qn=decode(value[:count].reshape(-1,D));pred=prediction_pack(torch.tensor(q,dtype=torch.float32),torch.tensor(qn,dtype=torch.float32));ref={key:v[begin:begin+count].repeat_interleave(k,dim=0) for key,v in refs.items()};labels[begin:begin+count]=utility(pred,ref).reshape(-1,k).numpy()*100
                if begin%16384==0:print('Expanded route labels',begin,'/',len(rows),'seconds',round(time.monotonic()-start),flush=True)
        paths.flush();labels.flush();(DEST/'ready.json').write_text(json.dumps(dict(ids=[r['id'] for r in rows],variants=VARIANTS)))
    meta=json.loads((DEST/'ready.json').read_text());assert meta['variants']==VARIANTS and meta['ids']==[r['id'] for r in rows]
    logits=np.full((len(rows),k),-1.,dtype='f4');logits[:,0]=0.
    return rows,n,hashes,dict(features=features,paths=np.load(DEST/'paths.npy',mmap_mode='r'),logits=logits,labels=np.load(DEST/'labels.npy',mmap_mode='r'))


def main():
    torch.set_num_threads(2);torch.manual_seed(10611);start=time.monotonic();rows,n,hashes,data=prepare();held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]]);fit=np.flatnonzero(~held);hi=np.flatnonzero(held);labels=np.asarray(data['labels']);base=labels[:,0];initial=float(base[hi].mean());oracle=float(labels[hi].max(1).mean());print('Expanded walking initial',initial,'reference-selected diagnostic',oracle,'coverage gain',oracle-initial,flush=True)
    mean=np.asarray(data['features'][fit],dtype='f4').mean(0);scale=np.asarray(data['features'][fit],dtype='f4').std(0).clip(.05);net=Critic();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.1);best=initial;state={key:v.detach().clone() for key,v in net.state_dict().items()};selected_margin=2.;history=[];stale=0
    for epoch in range(12):
        net.train();order=np.random.default_rng(10611+epoch).permutation(fit);losses=[]
        for startbatch in range(0,len(order),512):
            ix=order[startbatch:startbatch+512];x=torch.tensor(np.clip((np.asarray(data['features'][ix],dtype='f4')-mean)/scale,-8,8));p=torch.tensor(np.asarray(data['paths'][ix],dtype='f4'));l=torch.tensor(data['logits'][ix]);truth=torch.tensor(labels[ix]);target=truth-torch.tensor(base[ix])[:,None];score=net(x,p,l)
            loss=.1*F.smooth_l1_loss(score,target,beta=3.)+5*F.kl_div((score/5).log_softmax(1),(truth/5).softmax(1),reduction='batchmean');opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        scores=predict(net,data,hi,mean,scale);attempts=[]
        for margin in [0.,.1,.25,.5,1.,2.]:
            choice=scores.argmax(1);choice=np.where(scores[np.arange(len(hi)),choice]-scores[:,0]>margin,choice,0);attempts.append((float(labels[hi,choice].mean()),margin))
        value,margin=max(attempts);entry=dict(epoch=epoch+1,held=value,margin=margin,loss=float(np.mean(losses)),seconds=round(time.monotonic()-start));history.append(entry);print('Expanded walking critic',entry,flush=True)
        if value>best+.03:best=value;state={key:v.detach().clone() for key,v in net.state_dict().items()};selected_margin=margin;stale=0
        else:stale+=1
        torch.save(dict(state=state,mean=mean,scale=scale,margin=selected_margin,initial=initial,best=best,history=history,variants=VARIANTS),ROOT/'.cache/v106_expanded_walking_critic.pt')
        if stale>=3:break
    net.load_state_dict(state);qi=np.arange(n,len(rows));scores=predict(net,data,qi,mean,scale);choice=scores.argmax(1);choice=np.where(scores[np.arange(len(qi)),choice]-scores[:,0]>selected_margin,choice,0)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:oldp=z['paths'];oldn=z['counts']
    baseline=[blend(a,b,int(k),1.) for a,b,k in zip(anchors,oldp,oldn)];proposal=[transform_action(a,VARIANTS[int(k)]) for a,k in zip(baseline,choice)]
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);strengths=[0.,.25,.5,1.];policies=[baseline]+[[a if k==0 else blend(a,c.resampled(b,33),len(b),w) for a,b,k in zip(baseline,proposal,choice)] for w in strengths[1:]];public=rows[n:];tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for w,actions in zip(strengths,policies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8)))));print('Expanded walking official tuning',w,tuning[-1],flush=True)
        chosen=int(np.argmax(tuning));actions=policies[chosen];before=np.array(list(pool.map(official,[(baseline[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(best>initial and chosen>0 and delta.mean()>0 and ci[0]>0)
    report=dict(initial=initial,best=best,oracle_diagnostic=oracle,history=history,margin=selected_margin,weight=strengths[chosen],tuning=tuning,baseline_walking=float(before.mean()),candidate_walking=float(after.mean()),additional_walking_gain=float(delta.mean()),ci95=ci,accepted=accepted,variants=VARIANTS,switch_fraction=float(np.mean(choice!=0)),seconds=round(time.monotonic()-start),scope='19 physical route variants expand extent/curve/heading/duration/progress coverage. Counterfactual exact-heading metric labels on all 82047 training-fit rows; own-image and actor context predict action quality. Separate 4287 actor-held training rows select checkpoint/margin; public tuning and exact reused public audit check gains. Reference-selected upper bound is diagnostic only. V93 and accepted vehicle corrections retained; hidden gain unknown.')
    (ROOT/'reports/v106_expanded_walking_critic.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v106_expanded_walking_critic.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions if accepted else baseline),f)
    print(json.dumps({k:v for k,v in report.items() if k not in ['history','variants']},indent=2),flush=True)

if __name__=='__main__':main()
