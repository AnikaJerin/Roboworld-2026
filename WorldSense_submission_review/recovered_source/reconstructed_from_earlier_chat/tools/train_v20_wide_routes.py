"""Larger residual route-utility models selected on image-disjoint training holdout."""
import copy,json,pickle,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,selected_rows
from tools.export_v18_walking_heading import RouteUtility


class WideRouteUtility(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.input=nn.Sequential(nn.Linear(dimensions,768),nn.LayerNorm(768),nn.GELU(),nn.Dropout(.25))
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(768),nn.Linear(768,768),nn.GELU(),nn.Dropout(.25),nn.Linear(768,768)) for _ in range(2)])
        self.output=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512))
    def forward(self,x):
        x=self.input(x)
        for block in self.blocks:x=x+.5*block(x)
        return self.output(x)


def inputs():
    train,public=selected_rows(0);rows=train+public;ids=[r['id'] for r in rows]
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==ids
        ground=z['features'].astype('f4');hashes=z['hashes'].tolist()
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:
        assert z['ids'].tolist()==ids
        language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:
        vectors=dict(zip(z['hashes'].tolist(),z['vectors']))
    nav=np.stack([vectors[h] for h in hashes]).astype('f4')
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    lexical=(pre['svd'].transform(pre['vectorizer'].transform(r['instruction'] for r in rows))/pre['scale']).astype('f4')
    return train,public,np.c_[nav,language,lexical,ground],hashes


def main():
    torch.set_num_threads(3)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Wider route-utility training device',device,flush=True)
    train,public,raw,hashes=inputs();n=len(train)
    weights=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    x=torch.tensor(np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4'),device=device);del raw
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text())
    assert info['training_ids']==[r['id'] for r in train]
    labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r')
    target=labels[np.array(info['row_to_physical'])]
    y=torch.tensor(target,device=device)
    held=np.array([int(h[:8],16)%20==0 for h in hashes[:n]])
    fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    histories=[];states=[];predictions=[];start=time.monotonic()
    for seed in [9041,1151]:
        torch.manual_seed(seed);net=WideRouteUtility(x.shape[1]).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.06)
        best=-1;best_state=None;stale=0;history=[]
        checkpoint=ROOT/f'.cache/v20_wide_seed{seed}.pt'
        for epoch in range(32):
            net.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                ix=ix.to(device);value=net(x[ix]);t=y[ix];center=t-t.mean(1,keepdim=True)
                weight=1+4*torch.sigmoid((t-t.max(1,keepdim=True).values+.1)/.04)
                loss=((value-center).square()*weight).mean()+.001*F.kl_div(F.log_softmax(value/.08,dim=-1),F.softmax(t/.08,dim=-1),reduction='batchmean')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.inference_mode():
                values=[]
                for ix in torch.tensor(held).split(512):
                    ix=ix.to(device);k=net(x[ix]).argmax(1);values.append(y[ix].gather(1,k[:,None]).cpu().numpy())
            score=float(np.concatenate(values).mean()*100)
            item=dict(epoch=epoch+1,loss=float(np.mean(losses)),clean_holdout=score);history.append(item)
            if score>best+.02:best=score;best_state=copy.deepcopy({k:v.detach().cpu() for k,v in net.state_dict().items()});stale=0
            else:stale+=1
            torch.save(dict(state=net.state_dict(),best_state=best_state,optimizer=opt.state_dict(),epoch=epoch+1,best=best,seed=seed),checkpoint)
            print('Wide route utility',seed,item,'seconds',round(time.monotonic()-start),flush=True)
            if stale>=5:break
        net.load_state_dict(best_state);net.eval()
        with torch.inference_mode():predictions.append(torch.cat([net(b) for b in x[n:].split(512)]).cpu().numpy())
        states.append(best_state);histories.append(history)
    prediction=np.mean(predictions,axis=0)
    torch.save(dict(states=states,mean=weights['mean'],scale=weights['scale'],prototypes=weights['prototypes'],counts=weights['counts'],dimensions=x.shape[1],architecture='WideRouteUtility',seeds=[9041,1151]),ROOT/'.cache/v20_wide_routes.pt')
    np.savez_compressed(ROOT/'.cache/v20_wide_routes_public.npz',ids=np.array([r['id'] for r in public]),prediction=prediction)
    (ROOT/'reports/v20_wide_training.json').write_text(json.dumps(dict(device=str(device),histories=histories),indent=2))
    print('Wider route models complete',flush=True)


if __name__=='__main__':main()
