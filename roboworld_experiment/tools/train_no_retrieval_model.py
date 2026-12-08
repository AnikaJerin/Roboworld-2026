"""Train an input-only route model on released training trajectories.

No validation trajectories or reference bank enter fitting or inference.
The recovered bootstrap images are re-encoded; teacher predictions are unused.
"""
import json,pickle,time,zipfile
from pathlib import Path
import joblib,numpy as np,torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,objective
from tools.probe_vehicle_visual_kernel import c
from tools.export_v60_metric_routes import source_representation

ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'.cache/bootstrap_walking_features';OUT=ROOT/'checkpoints/input_only';OUT.mkdir(parents=True,exist_ok=True)

def text_source(bundle,rows):
    values=bundle['model'].predict(bundle['vectorizer'].transform(r['instruction'] for r in rows));actions=[]
    for v in values:
        points,n=c.fast_decode(v);actions.append(c.decode(points,n))
    return encode(np.stack([source_representation(a) for a in actions]),np.asarray([len(a) for a in actions]))

def main():
    torch.set_num_threads(3);torch.manual_seed(20261208);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');start=time.monotonic()
    with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:data=json.loads(z.read('records.json'))
    nt=data['ntrain'];rows=data['rows'][:nt];refs=data['training_references'];assert len(rows)==len(refs)==86334
    pre=pickle.load(open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb'));fast=joblib.load(next((ROOT/'predecessor').glob('*.joblib')))
    clean={'vectorizer':fast['vectorizer'],'model':fast['model'],'svd':pre['svd'],'scale':pre['scale']}
    with (OUT/'text_models.pkl').open('wb') as f:pickle.dump(clean,f)
    raw=np.load(WORK/'raw_features.npy',mmap_mode='r');fit=np.asarray(data['fit']);held=np.asarray(data['held']);sample=held[np.linspace(0,len(held)-1,min(2048,len(held))).astype(int)]
    mean=np.zeros(raw.shape[1],dtype='f8');sumsq=np.zeros_like(mean)
    for begin in range(0,len(fit),4096):
        a=np.asarray(raw[fit[begin:begin+4096]],dtype='f8');mean+=a.sum(0);sumsq+=(a*a).sum(0)
    mean/=len(fit);scale=np.sqrt(np.maximum(0,sumsq/len(fit)-mean*mean)).clip(.02).astype('f4');mean=mean.astype('f4')
    sources=[]
    for begin in range(0,nt,2048):sources.append(text_source(clean,rows[begin:begin+2048]))
    sources=np.concatenate(sources);targets=encode(np.stack([c.resampled(a,17) for a in refs]),np.asarray([len(a) for a in refs]));del refs
    net=MixtureRoutes(raw.shape[1]).to(device);optimizer=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.06);best=float('inf');state=None;stale=0;history=[]
    def batch(ix):return torch.tensor(np.clip((np.asarray(raw[ix])-mean)/scale,-8,8),device=device),torch.tensor(sources[ix],device=device),torch.tensor(targets[ix],device=device)
    for epoch in range(16):
        net.train();losses=[];order=np.random.default_rng(20261208+epoch).permutation(fit)
        for ix in np.array_split(order,int(np.ceil(len(order)/512))):
            x,s,y=batch(ix);p,l=net(x,s);loss=objective(p,l,y);optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);optimizer.step();losses.append(float(loss.detach()))
        net.eval();values=[]
        with torch.inference_mode():
            for ix in np.array_split(sample,int(np.ceil(len(sample)/512))):
                x,s,y=batch(ix);p,l=net(x,s);values.append(float(objective(p,l,y)))
        value=float(np.mean(values));history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'held_loss':value});print('Input-only training',history[-1],'seconds',round(time.monotonic()-start),flush=True)
        if value<best-1e-4:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save({'best_state':state,'mean':mean,'scale':scale,'history':history,'architecture':'six-route mixture','source':'trained on released training records only; no inference retrieval'},OUT/'model.pt')
        if stale>=3:break
    print('Input-only model saved',flush=True)

if __name__=='__main__':main()
