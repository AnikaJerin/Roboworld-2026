"""Navigation-pretrained, full-context metric regression over coherent route medoids."""
import argparse,copy,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.prepare_mobileclip_navigation import ROOT,c,selected_rows
from vendor import worldnav_metrics as metrics

class RouteUtility(nn.Module):
    def __init__(self,dimensions):
        super().__init__();self.net=nn.Sequential(nn.Linear(dimensions,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,512))
    def forward(self,x):return self.net(x)

def evaluate(task):
    row,base,path,count=task;prior=c.resampled(base,9)
    return [c.score(base,row['actions'],metrics)]+[c.score(c.decode((1-w)*prior+w*path,int(np.clip(round((1-w)*len(base)+w*count),1,64))),row['actions'],metrics) for w in [.25,.5,1.]]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--visual',action='store_true');parser.add_argument('--distribution',action='store_true');parser.add_argument('--omnivla',action='store_true');args=parser.parse_args();family='navigation_pretrained_routes_visual' if args.visual else 'navigation_pretrained_routes'
    if args.omnivla:family='navigation_pretrained_routes_omnivla'
    if args.distribution:family+='_distribution'
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train,public=selected_rows(0);rows=train+public;n=len(train);ids=[r['id'] for r in rows]
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:assert z['ids'].tolist()==ids;language=z['vectors'].astype('f4')
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:
        vectors=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    navigation=np.stack([vectors[mapping[rid]] for rid in ids]).astype('f4')
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    text=pre['vectorizer'].transform(r['instruction'] for r in rows);lexical=(pre['svd'].transform(text)/pre['scale']).astype('f4')
    x=np.c_[navigation,language,lexical]
    if args.omnivla:
        with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:assert z['ids'].tolist()==ids;x=np.c_[x,z['features'].astype('f4')]
    if args.visual:
        with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:dino=dict(zip(z['groups'].tolist(),z['vectors']))
        with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:
            public_dino=dict(zip(z['ids'].tolist(),z['vectors'][z['indices']]))
        grid=np.stack([dino[r['group']].reshape(-1) if i<n else public_dino[r['id']].reshape(-1) for i,r in enumerate(rows)]).astype('f4')
        projection=(np.random.default_rng(331).standard_normal((6144,384))/np.sqrt(384)).astype('f4')
        spatial=(torch.tensor(grid,device=device)@torch.tensor(projection,device=device)).cpu().numpy();del grid
        info_clip=json.loads((ROOT/'.cache/mobileclip2/active.json').read_text())
        with np.load(info_clip['path']) as z:
            assert z['ids'].tolist()==ids;paired=z['vision'].astype('f4').reshape(len(ids),-1)
        x=np.c_[x,spatial,paired]
    held=np.array([int(mapping[r['id']][:8],16)%20==0 for r in train]);fit=np.flatnonzero(~held);held=np.flatnonzero(held)
    mean=x[fit].mean(0);scale=np.maximum(x[fit].std(0),.02);x=np.clip((x-mean)/scale,-8,8).astype('f4')
    info=json.loads((ROOT/'.cache/navigation_route_utilities.json').read_text());assert info['training_ids']==ids[:n] and info['offset']==len(info['physical_groups'])
    labels=np.load(ROOT/'.cache/navigation_route_utilities.npy',mmap_mode='r');targets=labels[np.array(info['row_to_physical'])]
    book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=False);paths=book['prototypes'].numpy();counts=book['counts'].numpy()
    q=torch.tensor(x[n:],device=device);x=torch.tensor(x[:n],device=device);y=torch.tensor(targets,device=device)
    states=[];predictions=[];histories=[];started=time.monotonic()
    for seed in [1871,2957]:
        torch.manual_seed(seed);net=RouteUtility(x.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.03)
        best=-1;state=None;stale=0;history=[]
        checkpoint=ROOT/f'.cache/{family}_seed{seed}.pt'
        for epoch in range(18):
            net.train();losses=[]
            for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(512):
                ix=ix.to(device);value=net(x[ix]);target=y[ix];center=target-target.mean(1,keepdim=True)
                weight=1+4*torch.sigmoid((target-target.max(1,keepdim=True).values+.1)/.04)
                loss=((value-center).square()*weight).mean()+.001*F.kl_div(F.log_softmax(value/.08,dim=-1),F.softmax(target/.08,dim=-1),reduction='batchmean')
                if args.distribution:loss=.25*((value-center).square()*weight).mean()+.02*F.kl_div(F.log_softmax(value/.1,dim=-1),F.softmax(target/.04,dim=-1),reduction='batchmean')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.inference_mode():
                values=[]
                for ix in torch.tensor(held).split(1024):
                    ix=ix.to(device);chosen=net(x[ix]).argmax(1);values.append(y[ix].gather(1,chosen[:,None]).cpu().numpy())
                score=float(np.concatenate(values).mean()*100)
            history.append(dict(epoch=epoch+1,train=float(np.mean(losses)),clean_holdout_proxy=score));print('Navigation route utility',seed,history[-1],'seconds',round(time.monotonic()-started,1),flush=True)
            if score>best+.02:best=score;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            torch.save(dict(state=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,best_state=state,best=best),checkpoint)
            if stale>=4:break
        net.load_state_dict(state);net.eval()
        with torch.inference_mode():predictions.append(torch.cat([net(batch) for batch in q.split(1024)]).cpu().numpy())
        states.append(state);histories.append(history)
    prediction=np.mean(predictions,axis=0);chosen=prediction.argmax(1)
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());assert [r['id'] for r in public]==[r['id'] for r in prior['rows']]
    with ProcessPoolExecutor(max_workers=3) as pool:scores=np.array(list(pool.map(evaluate,[(r,a,paths[k],counts[k]) for r,a,k in zip(public,prior['actions'],chosen)],chunksize=8)))
    tune=np.array(prior['tune']);audit=np.array(prior['audit']);option=int(scores[tune].mean(0).argmax());gain=scores[audit,option]-scores[audit,0]
    from tools.probe_vehicle_visual_kernel import interval
    report=dict(baseline=float(scores[audit,0].mean()),candidate=float(scores[audit,option].mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),option=option,tuning=scores[tune].mean(0).tolist(),audit=scores[audit].mean(0).tolist(),histories=histories,scope='Clean image-group-disjoint training checkpoint selection with target-free navigation/full-context features. Coherent route selection predicts competition utilities, never averaged waypoints. Public comparison is the 49.728 proxy; current V15 per-episode validation is unavailable; hidden score unknown.')
    c.atomic_json(ROOT/f'reports/{family}.json',report)
    torch.save(dict(states=states,mean=mean,scale=scale,prototypes=book['prototypes'],counts=book['counts'],option=option,dimensions=x.shape[1]),ROOT/f'.cache/{family}.pt')
    np.savez_compressed(ROOT/f'.cache/{family}_public.npz',ids=np.array(ids[n:]),chosen=chosen,scores=scores,prediction=prediction)
    print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
