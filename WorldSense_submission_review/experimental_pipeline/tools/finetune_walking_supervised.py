"""Evaluate a supervised refinement of the new walking replacement model."""
import json,pickle,time,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,objective
from tools.probe_vehicle_visual_kernel import c
from tools.export_v60_metric_routes import source_representation

ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'.cache/bootstrap_walking_features';OUT=ROOT/'checkpoints/walking_supervised'

def main():
    torch.set_num_threads(3);torch.manual_seed(7012);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:d=json.loads(z.read('records.json'))
    rows=d['rows'];nt=d['ntrain'];model=torch.load(ROOT/'checkpoints/walking_replacement/model.pt',map_location='cpu',weights_only=False);raw=np.load(WORK/'raw_features.npy',mmap_mode='r');stage=pickle.load(open(ROOT/'.cache/v15_vehicle_fidelity.pkl','rb'));sources=[]
    for begin in range(0,nt,2048):
        acts,_=c.predict_calibration_v2(stage['bundle'],rows[begin:begin+2048],stage['configs']);sources.extend(acts)
    src=encode(np.stack([source_representation(a) for a in sources]),np.asarray([len(a) for a in sources]));del sources
    references=d['training_references'];target=encode(np.stack([c.resampled(a,17) for a in references]),np.asarray([len(a) for a in references]));fit=np.asarray(d['fit']);held=np.asarray(d['held']);sample=held[np.linspace(0,len(held)-1,min(2048,len(held))).astype(int)]
    net=MixtureRoutes(len(model['mean'])).to(device);net.load_state_dict(model['best_state']);opt=torch.optim.AdamW(net.parameters(),lr=.00003,weight_decay=.06);best=float('inf');state=None;stale=0;history=[]
    def batch(ix):return torch.tensor(np.clip((np.asarray(raw[ix])-model['mean'])/model['scale'],-8,8),device=device),torch.tensor(src[ix],device=device),torch.tensor(target[ix],device=device)
    for epoch in range(6):
        net.train();losses=[];order=np.random.default_rng(7100+epoch).permutation(fit)
        for ix in np.array_split(order,int(np.ceil(len(order)/512))):
            x,s,y=batch(ix);p,l=net(x,s);loss=objective(p,l,y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();losses.append(float(loss.detach()))
        net.eval();values=[]
        with torch.inference_mode():
            for ix in np.array_split(sample,int(np.ceil(len(sample)/512))):
                x,s,y=batch(ix);p,l=net(x,s);values.append(float(objective(p,l,y)))
        value=float(np.mean(values));history.append({'epoch':epoch+1,'training_loss':float(np.mean(losses)),'held_loss':value});print('Supervised walking',history[-1],'seconds',round(time.monotonic()-start),flush=True)
        if value<best-1e-4:best=value;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
        else:stale+=1
        torch.save({'best_state':state,'mean':model['mean'],'scale':model['scale'],'history':history,'scope':'New supervised refinement using recovered training labels and re-encoded images.'},OUT/'model.pt')
        if stale>=3:break
    print('Supervised candidate saved',flush=True)

if __name__=='__main__':main()
