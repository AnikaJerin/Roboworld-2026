"""Adapt navigation-pretrained action weights, not a randomly initialized head."""
import copy,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.omnivla_navigation_encoder import create_policy
from tools.probe_v58_multimodal_routes import MixtureRoutes,metric_objective,encode,decode,infer as base_infer,ROOT,c,metrics,interval,inputs,pack,tensor_pack,Routes,paired_utility,N,D,blend

class NativeRisk(nn.Module):
    def __init__(self,policy):
        super().__init__();self.layers=copy.deepcopy(policy.decoder.output_layers);self.action=copy.deepcopy(policy.action_predictor);self.reference_layers=copy.deepcopy(self.layers).requires_grad_(False);self.reference_action=copy.deepcopy(self.action).requires_grad_(False);self.source=nn.Linear(D,32);nn.init.zeros_(self.source.weight);nn.init.zeros_(self.source.bias);self.stop=nn.Linear(32+D,2);nn.init.zeros_(self.stop.weight);nn.init.zeros_(self.stop.bias)
        for p in self.layers.parameters():p.requires_grad_(True)
        for p in self.action.parameters():p.requires_grad_(True)
    def latent(self,pooled,layers):
        h=torch.cat([pooled,pooled.new_full((len(pooled),1),7.)],1)
        for layer in layers:h=F.relu(layer(h))
        return h
    def poses(self,h,head):
        action=head(h).reshape(-1,8,4);xy=action[:,:,:2].cumsum(1);xy=xy/xy.norm(dim=-1).amax(1).clamp_min(.1)[:,None,None];angle=torch.atan2(action[:,:,3],action[:,:,2]+1e-8);diff=torch.diff(F.pad(angle,(1,0)),dim=1);yaw=torch.atan2(diff.sin(),diff.cos()).cumsum(1)/np.pi;return F.pad(torch.cat([xy,yaw[:,:,None]],2),(0,0,1,0))
    def forward(self,pooled,source):
        with torch.no_grad():reference=self.poses(self.latent(pooled,self.reference_layers),self.reference_action)
        h=self.latent(pooled,self.layers)+self.source(source);current=self.poses(h,self.action);delta=current-reference;delta=F.interpolate(delta.permute(0,2,1),size=N,mode='linear',align_corners=True).permute(0,2,1)
        change=torch.cat([delta[:,1:].reshape(-1,D-2),2*self.stop(torch.cat([h,source],1)).tanh()],1)
        return source+change

@torch.no_grad()
def predict(net,pooled,source):
    net.eval();return np.concatenate([net(pooled[i:i+512],source[i:i+512]).numpy() for i in range(0,len(pooled),512)])

def score(task):
    row,base,p,n,w=task;return c.score(base if not w else blend(base,p,int(n),w),row['actions'],metrics)

def main():
    torch.set_num_threads(3);torch.manual_seed(6911);start=time.monotonic();train,public,raw,hashes=inputs();nt=len(train);saved=torch.load(ROOT/'.cache/v63_full_decoder_routes_seed6311.pt',map_location='cpu',weights_only=False);pooled=torch.tensor(raw[:,2176:3200].copy());x=torch.tensor(np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4'));del raw
    with np.load(ROOT/'.cache/v48_transport_sources.npz') as z:oldpoints=z['points'];counts=z['counts']
    p=np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),v[:,a]) for a in range(3)],1) for v in oldpoints]);oldsource=encode(p,counts);base=MixtureRoutes(x.shape[1]);base.load_state_dict(saved['best_state']);v,l=base_infer(base,x,torch.tensor(oldsource));v=v[np.arange(len(x)),l.argmax(1)];p,n=decode(v);source=encode(p,n);del x,base
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as stream:parent=pickle.load(stream)['base']
    with np.load(ROOT/'.cache/v63_full_decoder_routes_public_seed6311.npz') as z:anchors=[blend(a,p,int(n),1.) for a,p,n in zip(parent,z['paths'],z['counts'])];baseline=z['candidate']
    source[nt:]=encode(np.stack([c.resampled(a,N) for a in anchors]),np.array([len(a) for a in anchors]));s=torch.tensor(source);y=torch.tensor(encode(np.stack([c.resampled(r['actions'],N) for r in train]),np.array([len(r['actions']) for r in train])))
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:nt]]);fi=np.flatnonzero(~held);hi=np.flatnonzero(held);hi=hi[np.linspace(0,len(hi)-1,768).astype(int)];refs=tensor_pack(pack(Routes([r['actions'] for r in train])),'cpu');policy=create_policy('cpu');net=NativeRisk(policy);del policy;opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-5,weight_decay=.04)
    def quality():
        value=predict(net,pooled[hi],s[hi]);p,n=decode(value);actions=[c.decode(v,int(k)) for v,k in zip(p,n)];return float(paired_utility(tensor_pack(pack(Routes(actions)),'cpu'),{name:v[hi] for name,v in refs.items()}).mean()*100)
    net.eval();check=net(pooled[:16],s[:16]);assert torch.max(abs(check-s[:16]))<1e-6;initial=quality();best=initial;state={k:v.detach().clone() for k,v in net.state_dict().items()};history=[];stale=0;print('Native action decoder exact-initializer utility',initial,flush=True)
    for epoch in range(10):
        net.train();losses=[]
        for ix in np.array_split(np.random.default_rng(6911+epoch).permutation(fi),int(np.ceil(len(fi)/512))):
            p=net(pooled[ix],s[ix]);loss=metric_objective(p[:,None],p.new_zeros(len(p),1),y[ix],{name:v[ix] for name,v in refs.items()});assert torch.isfinite(loss);opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1);assert torch.isfinite(norm);opt.step();losses.append(float(loss.detach()))
        value=quality();item=dict(epoch=epoch+1,loss=float(np.mean(losses)),held=value,initial=initial,seconds=round(time.monotonic()-start));history.append(item);print('Native pretrained action risk',item,flush=True)
        if value>best+.03:best=value;state={k:v.detach().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save(dict(state=net.state_dict(),best_state=state,history=history,optimizer=opt.state_dict()),ROOT/'.cache/v69_native_decoder_risk.pt')
        if stale>=4:break
    net.load_state_dict(state);p,n=decode(predict(net,pooled[nt:],s[nt:]));prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit']);weights=[0.,.25,.5,1.];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for w in weights:
            value=float(np.mean(list(executor.map(score,[(public[i],anchors[i],p[i],n[i],w) for i in np.flatnonzero(tune)],chunksize=8))));tuning.append(value);print('Native risk complete-policy tuning',w,value,flush=True)
        weight=weights[int(np.argmax(tuning))];candidate=np.array(list(executor.map(score,[(public[i],anchors[i],p[i],n[i],weight) for i in np.flatnonzero(audit)],chunksize=8)))
    extra=candidate-baseline;ci=interval(extra,np.array([r['group'] for r in public])[audit]);report=dict(initial_held=initial,best_held=best,history=history,weight=weight,tuning=tuning,baseline_v63=float(baseline.mean()),candidate_walking=float(candidate.mean()),gain_vs_v63=float(extra.mean()),ci95_vs_v63=ci,export_supported=bool(best>initial and extra.mean()>=2 and ci[0]>0),scope='Fine-tunes pretrained OmniVLA navigation decoder output layers and native action head. Differences from a frozen copy initialize an exact V63 route fallback; explicit extent/stop corrections, full training data and actual-action metric risk. Source features frozen; public/common-parent audit reused, hidden score unknown.')
    c.atomic_json(ROOT/'reports/v69_native_decoder_risk.json',report);np.savez_compressed(ROOT/'.cache/v69_native_decoder_risk_public.npz',paths=p,counts=n,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
