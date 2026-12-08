"""Joint patch/language route-risk adaptation, initialized to exact V63.

Frozen early DINO blocks are cached; its last block and two MiniLM layers are
trainable. Full-data continuous 17-knot route decoding matches submission actions.
"""
import json,time,pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from transformers import BertConfig,BertModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tools.prepare_visual_navigation_adaptation import load_vision
from tools.probe_v58_multimodal_routes import MixtureRoutes,metric_objective,encode,decode,blend,N,D,K,ROOT,c,metrics,interval,inputs,pack,tensor_pack,Routes,paired_utility,score

class GroundedRoutes(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        for p in base.parameters():p.requires_grad_(False)
        vision=load_vision();self.visual=vision.encoder.layer[-1];self.visual_norm=vision.layernorm
        config=BertConfig.from_json_file(str(ROOT/'spatialforge_v16/assets/language_config.json'));config._attn_implementation='eager';self.language=BertModel(config)
        result=self.language.load_state_dict(load_file(str(ROOT/'spatialforge_v16/assets/language.safetensors')),strict=False);assert not [k for k in result.missing_keys if not k.startswith('pooler')]
        for p in self.language.parameters():p.requires_grad_(False)
        for layer in self.language.encoder.layer[-2:]:
            for p in layer.parameters():p.requires_grad_(True)
        self.vision_project=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,192));self.text_project=nn.Linear(384,192)
        self.pose_project=nn.Linear(3,192);self.source_project=nn.Linear(D,192);self.step=nn.Parameter(torch.randn(1,1,N-1,192)*.02);self.mode=nn.Parameter(torch.randn(1,K,1,192)*.02)
        self.self_attention=nn.MultiheadAttention(192,6,batch_first=True,dropout=0)
        self.cross_attention=nn.MultiheadAttention(192,6,batch_first=True,dropout=0)
        self.norm1=nn.LayerNorm(192);self.norm2=nn.LayerNorm(192);self.norm3=nn.LayerNorm(192)
        self.feedforward=nn.Sequential(nn.Linear(192,768),nn.GELU(),nn.Dropout(.15),nn.Linear(768,192))
        self.xy_yaw=nn.Linear(192,3);self.stop=nn.Linear(192,2);self.probability=nn.Linear(192,1)
        for head in [self.xy_yaw,self.stop,self.probability]:nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    def forward(self,x,s,ids,vision_tokens):
        self.base.eval();old,logits=self.base(x,s)
        visual=self.visual(vision_tokens.float());visual=visual[0] if isinstance(visual,tuple) else visual;visual=self.visual_norm(visual)
        mask=ids!=0;text=self.language(input_ids=ids,attention_mask=mask).last_hidden_state
        memory=torch.cat([self.vision_project(visual),self.text_project(text)],1);padding=torch.cat([torch.zeros(visual.shape[:2],dtype=torch.bool,device=x.device),~mask],1)
        q=self.pose_project(old[:,:,:-2].reshape(-1,K,N-1,3))+self.step+self.mode+self.source_project(s)[:,None,None]
        q=q.reshape(-1,K*(N-1),192);h=self.norm1(q);q=q+self.self_attention(h,h,h,need_weights=False)[0]
        h=self.norm2(q);q=q+self.cross_attention(h,memory,memory,key_padding_mask=padding,need_weights=False)[0];q=q+self.feedforward(self.norm3(q));q=q.reshape(-1,K,N-1,192)
        delta=2*self.xy_yaw(q).tanh().reshape(-1,K,D-2);pooled=q.mean(2)
        return old+torch.cat([delta,2*self.stop(pooled).tanh()],2),logits+self.probability(pooled)[...,0]

def visual_cache():
    folder=ROOT/'.cache/visual_navigation';index=json.loads((folder/'index.json').read_text());hashes=sorted(index);position={h:i for i,h in enumerate(hashes)}
    target=ROOT/'.cache/v65_visual_prefixes.npy';meta=target.with_suffix('.json');signature=c.digest(json.dumps(hashes).encode())
    if not meta.exists():
        out=np.lib.format.open_memmap(target,mode='w+',dtype='f2',shape=(len(hashes),65,384));parts={}
        for h,(path,i) in index.items():parts.setdefault(path,[]).append((h,i))
        for path,pairs in parts.items():
            with np.load(path) as z:tokens=z['tokens'];assert tokens.shape[1:]==(65,384);out[[position[h] for h,i in pairs]]=tokens[[i for h,i in pairs]]
        out.flush();c.atomic_json(meta,dict(signature=signature,images=len(hashes),shape=list(out.shape)))
    assert json.loads(meta.read_text())['signature']==signature
    return np.load(target,mmap_mode='r'),position

@torch.no_grad()
def infer(net,x,s,tokens,vision,slots):
    net.eval();values=[];logits=[];aux=[];batch_size=getattr(net,'inference_batch_size',64)
    for begin in range(0,len(x),batch_size):
        end=begin+batch_size;v=torch.tensor(np.asarray(vision[slots[begin:end]]).copy(),dtype=torch.float32,device=x.device);p,l=net(x[begin:end],s[begin:end],tokens[begin:end],v);values.append(p.cpu().numpy());logits.append(l.cpu().numpy())
        if hasattr(net,'auxiliary_logits'):aux.append(net.auxiliary_logits.detach().cpu().numpy())
    if aux:net.last_auxiliary=np.concatenate(aux)
    return np.concatenate(values),np.concatenate(logits)

def main(model_class=GroundedRoutes,cache_function=visual_cache,family='v65_joint_patch_routes',time_budget=600.,visual_lr=1e-5,language_lr=2e-6,head_lr=5e-5,minimum_gain=0.,token_limit=96,batch_size=64,exact_heading=False,auxiliary_weight=0.,warm_path=None,eval_interval=16384):
    torch.set_num_threads(3);torch.manual_seed(6511);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');start=time.monotonic();print('Joint patch/language continuous routes',device,flush=True)
    train,public,raw,hashes=inputs();nt=len(train);saved=torch.load(ROOT/'.cache/v63_full_decoder_routes_seed6311.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'),device=device);del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:oldpoints=z['points'];counts=z['counts']
    points=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in oldpoints]);s=torch.tensor(encode(points,counts),device=device)
    y=torch.tensor(encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train])),device=device)
    aux_plan=aux_stop=None;aux_metrics={}
    if auxiliary_weight:
        from tools.probe_v68_structured_route_posterior import plan
        aux_plan=torch.tensor([plan(r['actions']) for r in train],dtype=torch.long,device=device);aux_stop=torch.tensor(np.digitize(np.exp(y[:,-2].detach().cpu().numpy()),[2.,5.]),dtype=torch.long,device=device)
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();ids=np.zeros((len(x),token_limit),dtype='i8');truncated=0
    for i,t in enumerate(tokenizer.encode_batch([r['instruction'] for r in train+public])):
        if len(t.ids)>token_limit:truncated+=1
        v=t.ids if len(t.ids)<=token_limit else t.ids[:token_limit//2]+t.ids[-(token_limit-token_limit//2):];ids[i,:len(v)]=v
    if token_limit>=160:assert truncated==0,'Full-instruction run unexpectedly needs truncation.'
    tokens=torch.tensor(ids,device=device);vision,position=cache_function();assert set(hashes)<=set(position);slots=np.array([position[h] for h in hashes]);print('Early visual tokens ready',len(position),'images',flush=True)
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]]);fi=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,min(768,len(hi))).astype(int)]
    refs=tensor_pack(pack(Routes([r['actions'] for r in train])),device);base=MixtureRoutes(x.shape[1]);base.load_state_dict(saved['best_state']);net=model_class(base).to(device)
    visual_params=[p for name,p in net.named_parameters() if p.requires_grad and name.startswith(('visual.','visual_norm.'))];language=[p for name,p in net.named_parameters() if p.requires_grad and name.startswith('language.')];other=[p for name,p in net.named_parameters() if p.requires_grad and not name.startswith(('visual.','visual_norm.','language.'))]
    opt=torch.optim.AdamW([{'params':visual_params,'lr':visual_lr},{'params':language,'lr':language_lr},{'params':other,'lr':head_lr}],weight_decay=.06)
    def quality():
        v,l=infer(net,x[hi],s[hi],tokens[hi],vision,slots[hi]);chosen=l.argmax(1);p,n=decode(v[np.arange(len(hi)),chosen]);actions=[c.decode(a,int(k)) for a,k in zip(p,n)]
        scorer=paired_utility
        if exact_heading:
            from tools.differentiable_official_heading import utility
            scorer=utility
        if auxiliary_weight and hasattr(net,'last_auxiliary'):
            aux_metrics.update(turn_plan_accuracy=float(np.mean(net.last_auxiliary[:,:7].argmax(1)==aux_plan[hi].cpu().numpy())),stopping_regime_accuracy=float(np.mean(net.last_auxiliary[:,7:].argmax(1)==aux_stop[hi].cpu().numpy())))
        return float(scorer(tensor_pack(pack(Routes(actions)),device),{name:v[hi] for name,v in refs.items()}).mean()*100)
    initial=quality()
    if not exact_heading:assert abs(initial-47.96556091308594)<1e-3,initial
    best=initial;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};history=[];stale=0;stop=False;print('Exact V63 held replay',initial,flush=True)
    if warm_path is not None:
        value=torch.load(warm_path,map_location='cpu',weights_only=False);loaded=net.load_state_dict(value['best_state'],strict=False);assert not loaded.unexpected_keys and all(k.startswith('auxiliary_head.') for k in loaded.missing_keys);del value
        warm_quality=quality();print('Preserved visual-language warm checkpoint held',warm_quality,flush=True)
        if warm_quality>best+.03:best=warm_quality;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    for epoch in range(2):
        order=np.random.default_rng(6511+epoch).permutation(fi);losses=[]
        for begin in range(0,len(order),batch_size):
            net.train();ix=order[begin:begin+batch_size];visual=torch.tensor(np.asarray(vision[slots[ix]]).copy(),dtype=torch.float32,device=device);p,l=net(x[ix],s[ix],tokens[ix],visual);loss=metric_objective(p,l,y[ix],{name:v[ix] for name,v in refs.items()},exact_heading=exact_heading)
            if auxiliary_weight:loss=loss+auxiliary_weight*(nn.functional.cross_entropy(net.auxiliary_logits[:,:7],aux_plan[ix])+nn.functional.cross_entropy(net.auxiliary_logits[:,7:],aux_stop[ix]))
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(visual_params+language+other,1);assert torch.isfinite(norm);opt.step();losses.append(float(loss.detach()))
            if begin%4096==0:print('Joint patch training',epoch+1,begin,'/',len(order),'loss',losses[-1],'seconds',round(time.monotonic()-start),flush=True)
            if (begin+len(ix))%eval_interval==0 or begin+len(ix)==len(order) or time.monotonic()-start>time_budget:
                value=quality();item=dict(epoch=epoch+1,cursor=begin+len(ix),held=value,initial=initial,seconds=round(time.monotonic()-start),**aux_metrics);history.append(item);print('Joint patch held',item,flush=True)
                if value>best+.03:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
                else:stale+=1
                target=ROOT/f'.cache/{family}.pt';temp=target.with_suffix('.upload');torch.save(dict(best_state=state,state=net.state_dict(),optimizer=opt.state_dict(),history=history,mean=saved['mean'],scale=saved['scale'],cursor=begin+len(ix),epoch=epoch),temp);temp.replace(target)
                if stale>=5 or time.monotonic()-start>time_budget:stop=True;break
        if stop:break
    net.load_state_dict(state);v,l=infer(net,x[nt:],s[nt:],tokens[nt:],vision,slots[nt:]);choice=l.argmax(1);p,n=decode(v[np.arange(len(public)),choice])
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(masks['tune']);audit=np.array(masks['audit'])
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:anchors=pickle.load(f)['base']
    weights=[0.,.25,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w in weights:
            value=float(np.mean(list(pool.map(score,[(public[i],anchors[i],p[i],n[i],w) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Joint patch complete-policy tuning',w,value,flush=True)
        weight=weights[int(np.argmax(tuning))];new=np.array(list(pool.map(score,[(public[i],anchors[i],p[i],n[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:previous=z['candidate']
    gain=new-old;groups=np.array([r['group'] for r in public])[audit];ci=interval(gain,groups);extra=new-previous;extra_ci=interval(extra,groups)
    report=dict(initial_held=initial,best_held=best,history=history,baseline_walking=float(old.mean()),candidate_walking=float(new.mean()),gain=float(gain.mean()),ci95=ci,gain_vs_v63=float(extra.mean()),ci95_vs_v63=extra_ci,weight=weight,tuning=tuning,training_instructions=nt,fit_instructions=len(fi),minimum_additional_walking_gain=minimum_gain,export_supported=bool(best>initial and max(tuning)>43.421344827177755+1e-5 and extra_ci[0]>0 and extra.mean()>=minimum_gain),scope=getattr(net,'scope','Joint last visual transformer block and two contextual language blocks; cross-modal waypoint attention; all training instructions; continuous 17-knot metric-risk routes. Exact V63 initializer, image-held checkpoints and reused public/common-parent audit. Early visual tokens retain the original 112px view; hidden score unknown.'))
    report.update(token_limit=token_limit,truncated_instructions=truncated,batch_size=batch_size,official_heading_training=exact_heading,auxiliary_weight=auxiliary_weight,warm_checkpoint=str(warm_path) if warm_path is not None else None,processed_training_examples=sum(len(fi) for _ in range(epoch))+begin+len(ix),training_time_budget_seconds=time_budget)
    c.atomic_json(ROOT/f'reports/{family}.json',report);np.savez_compressed(ROOT/f'.cache/{family}_public.npz',paths=p,counts=n,choice=choice,candidate=new,baseline=old)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
