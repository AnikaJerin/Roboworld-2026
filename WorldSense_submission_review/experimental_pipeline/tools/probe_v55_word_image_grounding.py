"""Ground contextual instruction words in detailed DINOv2-Base image patches.

The old complete-route utility remains the identity prior; the new cross-modal
branch starts at zero and adds route, stopping and signed-turn supervision.
"""
import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.train_v20_wide_routes import inputs
from tools.probe_v20_domain_utility import representations
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.probe_v21_grounded_energy import candidates
from tools.export_v21_grounded_energy import energy
from tools.probe_vehicle_visual_kernel import c,metrics,interval

class Grounding(nn.Module):
    def __init__(self,d):
        super().__init__();self.image=nn.Sequential(nn.Linear(768,192),nn.LayerNorm(192));self.word=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192));self.position=nn.Parameter(torch.randn(18,192)*.02);self.cross=nn.MultiheadAttention(192,4,.1,batch_first=True);self.norm=nn.LayerNorm(192);layer=nn.TransformerEncoderLayer(192,4,512,.15,activation='gelu',batch_first=True,norm_first=True);self.language=nn.TransformerEncoder(layer,1,enable_nested_tensor=False);self.query=nn.Sequential(nn.Linear(d,128),nn.LayerNorm(128),nn.GELU());self.head=nn.Sequential(nn.Linear(192*2+128+512,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,512));self.aux=nn.Linear(192*2+128,3);nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,image,words,mask,teacher):
        im=self.image(image)+self.position;w=self.word(words);ground=self.cross(w,im,im,need_weights=False)[0];w=self.language(self.norm(w+ground),src_key_padding_mask=~mask);pooled=(w*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True);h=torch.cat([pooled,im.mean(1),self.query(x)],1);return self.head(torch.cat([h,teacher],1)),self.aux(h)

def score(task):
    row,a,p,n=task;return c.score(apply_route_blend(a,p,n,.5),row['actions'],metrics)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic();train,public,allraw,allhash=inputs();allrows=train+public;lookup={r['id']:i for i,r in enumerate(allrows)}
    with np.load(ROOT/'.cache/v55_highres_walking_pilot.npz') as z:ids=z['ids'].tolist();h=z['row_hashes'].tolist();vectors=dict(zip(z['hashes'].tolist(),z['vectors']));image=np.stack([vectors[v][:-768].reshape(18,768) for v in h]).astype('f4')
    image/=np.maximum(1e-8,np.linalg.norm(image,axis=2,keepdims=True));ix=np.array([lookup[rid] for rid in ids]);raw=allraw[ix].copy();del allraw;n=len(ids)-len(public);assert ids[n:]==[r['id'] for r in public];_,teacher=representations(raw,device);weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);normalized=np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4');x=torch.tensor(normalized,device=device);im=torch.tensor(image,device=device);t=torch.tensor(teacher,device=device)
    with np.load(ROOT/'.cache/v55_word_context.npz') as z:
        assert z['ids'].tolist()==ids;words=torch.tensor(z['tokens'].astype('f4'),device=device);mask=torch.tensor(z['mask'],device=device)
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());y=torch.tensor(np.load(ROOT/'.cache/navigation_route_utilities.npy')[np.array(info['row_to_physical'])[ix[:n]]],device=device);truth=[c.integrate(allrows[i]['actions']) for i in ix[:n]];aux=torch.tensor([[np.log(max(.1,np.linalg.norm(p[:,:2],axis=1).max())),np.log1p(np.maximum(np.diff(p[:,2]),0).sum()),np.log1p(np.maximum(-np.diff(p[:,2]),0).sum())] for p in truth],dtype=torch.float32,device=device);held=np.array([int(v[:8],16)%20==0 for v in h[:n]]);fi=torch.tensor(np.flatnonzero(~held),device=device);hi=torch.tensor(np.flatnonzero(held),device=device);baseline=float(y[hi].gather(1,t[hi].argmax(1)[:,None]).mean()*100);states=[];predictions=[];histories=[]
    for seed in [5511,5521]:
        torch.manual_seed(seed);net=Grounding(x.shape[1]).to(device);best=baseline;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.08);stale=0;history=[]
        for epoch in range(18):
            net.train();losses=[]
            for j in fi[torch.randperm(len(fi),device=device)].split(128):
                delta,predaux=net(x[j],im[j],words[j],mask[j],t[j]);v=t[j]+delta;target=y[j]-y[j].mean(1,keepdim=True);near_best=1+4*torch.sigmoid((y[j]-y[j].max(1,keepdim=True).values+.1)/.04);loss=((v-target).square()*near_best).mean()+.005*F.kl_div((v/.08).log_softmax(1),(y[j]/.08).softmax(1),reduction='batchmean')+.02*F.mse_loss(predaux,aux[j])+.02*delta.square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval();values=[]
            with torch.no_grad():
                for j in hi.split(128):v,_=net(x[j],im[j],words[j],mask[j],t[j]);k=(t[j]+v).argmax(1);values.append(y[j].gather(1,k[:,None]).cpu().numpy())
            value=float(np.concatenate(values).mean()*100);item=dict(epoch=epoch+1,loss=float(np.mean(losses)),held_utility=value,baseline=baseline);history.append(item)
            if value>best+.04:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Detailed word-image grounding',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        net.load_state_dict(state);net.eval();values=[]
        with torch.no_grad():
            for begin in range(n,len(ids),128):
                end=min(begin+128,len(ids));v,_=net(x[begin:end],im[begin:end],words[begin:end],mask[begin:end],t[begin:end]);values.append(v.cpu().numpy())
        predictions.append(np.concatenate(values));states.append(state);histories.append(history)
    delta=np.mean(predictions,axis=0);prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);p=book['prototypes'].numpy();pc=book['counts'].numpy();tune=np.array(prior['tune']);audit=np.array(prior['audit']);options=[0.,.25,.5,1.];tuning=[];policies=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for strength in options:
            logits=teacher[n:]+strength*delta;base=[apply_route_blend(a,p[k],pc[k],.5) for a,k in zip(prior['actions'],logits.argmax(1))];pools=[candidates(a,p,pc,order) for a,order in zip(base,np.argsort(logits,axis=1)[:,-8:])];paths=np.stack([v for v,_ in pools]);counts=np.stack([v for _,v in pools]);anchor=np.stack([c.resampled(a,9) for a in base]);scores=energy(weights,raw[n:],paths,counts,anchor);choice=scores.argmax(1);policies.append((base,paths,counts,choice));value=float(np.mean(list(pool.map(score,[(public[i],base[i],paths[i,choice[i]],counts[i,choice[i]]) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Grounded full policy',strength,value,flush=True)
        option=int(np.argmax(tuning));base,paths,counts,choice=policies[option];new=np.array(list(pool.map(score,[(public[i],base[i],paths[i,choice[i]],counts[i,choice[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:old=z['candidate']
    gain=new-old;report=dict(baseline_v40_walking=float(old.mean()),candidate=float(new.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),strength=options[option],tuning=tuning,training_queries=n,held_queries=len(hi),histories=histories,scope='Detailed DINOv2-Base 18-patch image view, contextual word-to-image attention, sequence reasoning, and signed-turn/stopping auxiliaries. Frozen strong route utility is identity prior; image-held-out training-only checkpoint selection. Full exact common-parent V40 walking policy evaluated on reused official audit; hidden score unknown.')
    c.atomic_json(ROOT/'reports/v55_word_image_grounding.json',report);torch.save(dict(states=states,query_mean=weights['mean'],query_scale=weights['scale'],report=report),ROOT/'.cache/v55_word_image_grounding.pt');np.savez_compressed(ROOT/'.cache/v55_word_image_grounding_public.npz',ids=ids[n:],delta=delta,candidate=new);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
