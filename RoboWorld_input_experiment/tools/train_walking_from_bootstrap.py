"""Train a new six-route walking model on recovered training-set teacher outputs.

This is a replacement model, not the original checkpoint. Test predictions are
not used as training targets. The input source route is rebuilt from the earlier
calibrated predictor because the original source-route generator is missing.
"""
import json,pickle,time,zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,decode
from tools.probe_vehicle_visual_kernel import c
from tools.export_v60_metric_routes import source_representation

ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'.cache/bootstrap_walking_features';OUT=ROOT/'checkpoints/walking_replacement';OUT.mkdir(parents=True,exist_ok=True)

def main():
    torch.set_num_threads(3);torch.manual_seed(7011);started=time.monotonic();device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z: records=json.loads(z.read('records.json'))
    rows=records['rows'];n=len(rows);nt=records['ntrain'];ids=[r['id'] for r in rows];hashes=[r['image_sha'] for r in rows]
    with np.load(ROOT/'.cache/omnivla_bootstrap_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==ids;ground=z['features'].astype('f4')
    language=np.load(WORK/'language.npy',mmap_mode='r');lexical=np.load(WORK/'lexical.npy',mmap_mode='r');mapping={}
    for p in sorted((WORK/'navigation').glob('*.npz')):
        with np.load(p) as z:mapping.update(zip(z['hashes'].tolist(),z['vectors']))
    assert len(language)==len(lexical)==len(ground)==n and all(h in mapping for h in hashes)
    raw=np.lib.format.open_memmap(WORK/'raw_features.npy',mode='w+',dtype='f4',shape=(n,3265))
    for begin in range(0,n,2048):
        end=min(n,begin+2048);raw[begin:end]=np.c_[np.stack([mapping[h] for h in hashes[begin:end]]),language[begin:end],lexical[begin:end],ground[begin:end]]
    raw.flush();del ground,mapping
    fit=np.asarray(records['fit'],dtype='i8');held=np.asarray(records['held'],dtype='i8');sample=held[np.linspace(0,len(held)-1,min(2048,len(held))).astype(int)]
    mean=np.zeros(raw.shape[1],dtype='f8');sumsq=np.zeros_like(mean)
    for begin in range(0,len(fit),4096):
        x=np.asarray(raw[fit[begin:begin+4096]],dtype='f8');mean+=x.sum(0);sumsq+=(x*x).sum(0)
    mean/=len(fit);scale=np.sqrt(np.maximum(0,sumsq/len(fit)-mean*mean)).clip(.02).astype('f4');mean=mean.astype('f4')
    stage=pickle.load(open(ROOT/'.cache/v15_vehicle_fidelity.pkl','rb'));sources=[]
    for begin in range(0,n,2048):
        group=rows[begin:begin+2048];actions,_=c.predict_calibration_v2(stage['bundle'],group,stage['configs']);sources.extend(actions)
    source=encode(np.stack([source_representation(a) for a in sources]),np.asarray([len(a) for a in sources]));del sources
    with np.load('/Users/anika/Documents/Roboworld-2026/WorldSense_v86_bootstrap_recovered/development.npz') as z:target=z['prior'].astype('f4');target_logits=z['logits'].astype('f4')
    assert target.shape==(n,6,50) and target_logits.shape==(n,6)
    net=MixtureRoutes(raw.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.06);best=float('inf');best_state=None;history=[];stale=0
    def tensors(ix):
        q=torch.tensor(np.clip((np.asarray(raw[ix])-mean)/scale,-8,8),device=device);s=torch.tensor(source[ix],device=device);t=torch.tensor(target[ix],device=device);l=torch.tensor(target_logits[ix],device=device);return q,s,t,l
    for epoch in range(12):
        net.train();losses=[];order=np.random.default_rng(7011+epoch).permutation(fit)
        for ix in np.array_split(order,int(np.ceil(len(order)/512))):
            q,s,t,l=tensors(ix);p,logits=net(q,s);loss=F.smooth_l1_loss(p,t,beta=.1)+.1*F.kl_div(F.log_softmax(logits,dim=1),F.softmax(l,dim=1),reduction='batchmean');opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();losses.append(float(loss.detach()))
        net.eval();values=[]
        with torch.inference_mode():
            for ix in np.array_split(sample,int(np.ceil(len(sample)/512))):
                q,s,t,l=tensors(ix);p,logits=net(q,s);values.append(float(F.smooth_l1_loss(p,t,beta=.1)))
        value=float(np.mean(values));history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'held_loss':value});print('Walking replacement',history[-1],'seconds',round(time.monotonic()-started),flush=True)
        if value<best-1e-4:best=value;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save({'best_state':best_state,'mean':mean,'scale':scale,'history':history,'scope':'Replacement trained on recovered training-set teacher outputs and re-encoded images; source routes from earlier calibrated predictor.'},OUT/'model.pt')
        if stale>=3:break
    print('Walking replacement model saved',OUT/'model.pt',flush=True)

if __name__=='__main__':main()
