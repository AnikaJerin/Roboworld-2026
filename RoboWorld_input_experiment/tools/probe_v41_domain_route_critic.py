"""Fine-tune a pretrained continuous-route critic on additional walking data.

Unlike prototype-only residual kernels, this scores arbitrary submitted routes,
including the incumbent, with a target-free anchor fixed identically at deployment.
"""
import copy,json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from tools.probe_training_route_energy import RouteEnergy
from tools.probe_v20_domain_utility import representations
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,interval
from tools.export_v18_walking_heading import apply_route_blend

def final_pool(base,paths,counts,order):
    actions=[base]
    for w in [.5,1.]:
        actions.extend(apply_route_blend(base,paths[k],counts[k],w) for k in order)
    return np.stack([c.resampled(a,9) for a in actions]),np.array([len(a) for a in actions]),actions

def score(task):
    row,base,actions=task
    return [c.score(base,row['actions'],metrics),c.score(actions,row['actions'],metrics)]

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');started=time.monotonic();rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());public=prior['rows'];lookup={r['id']:i for i,r in enumerate(rows)};qi=np.array([lookup[r['id']] for r in public])
    with np.load(ROOT/'.cache/v37_all_seen_base.npz') as z:basic=np.c_[z['navigation'].astype('f4'),z['language'].astype('f4'),z['lexical']];hashes=z['hashes']
    with np.load(ROOT/'.cache/omnivla_all_seen_grounding_inputs.npz') as z:raw=np.c_[basic,z['features'].astype('f4')]
    _,teacher=representations(raw,device);weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False);x=torch.tensor(np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4'),device=device);del raw
    excluded=set(hashes[qi]);qgroups={r['group'] for r in public};fit=np.array([i for i,r in enumerate(rows) if hashes[i] not in excluded and r['group'] not in qgroups]);held=np.array([int(str(hashes[i])[:8],16)%5==0 for i in fit]);fi=torch.tensor(fit[~held],device=device);hi=torch.tensor(fit[held],device=device)
    with np.load(ROOT/'.cache/v35_seen_metric_labels.npz') as z:labels=dict(zip(z['groups'].tolist(),z['labels']))
    y=torch.tensor(np.stack([labels[r['group']] for r in rows]),dtype=torch.float32,device=device);book=torch.load(ROOT/'.cache/complete_route_dictionary.pt',map_location='cpu',weights_only=True);paths=book['prototypes'].to(device=device,dtype=torch.float32);counts=book['counts'].to(device=device,dtype=torch.float32);selected=torch.tensor(teacher.argmax(1),device=device);anchor=paths[selected]
    rng=np.random.default_rng(4141);held_choices=torch.tensor(rng.integers(0,512,size=(len(hi),64)),device=device);held_choices[:,0]=selected[hi];hp=paths[held_choices];hn=counts[held_choices];hy=y[hi].gather(1,held_choices)
    states=[];histories=[]
    for seed,initial in zip([4141,6262],weights['states']):
        torch.manual_seed(seed);net=RouteEnergy(x.shape[1]).to(device);net.load_state_dict(initial);original={k:v.detach().clone() for k,v in net.named_parameters()};opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.04);best=-np.inf;best_state=None;history=[];stale=0
        for epoch in range(18):
            net.train();losses=[]
            for ix in fi[torch.randperm(len(fi),device=device)].split(128):
                choice=torch.randint(512,(len(ix),32),device=device);choice[:,0]=selected[ix];p=paths[choice];n=counts[choice];target=y[ix].gather(1,choice);value=net(x[ix],p,anchor[ix],n);gain=(value-value[:,:1]).tanh();truth=target-target[:,:1]
                regularizer=sum((p-original[k]).square().sum() for k,p in net.named_parameters())/sum(p.numel() for p in net.parameters())
                loss=F.mse_loss(gain,truth)+.01*(-(truth/.12).softmax(1)*(gain/.12).log_softmax(1)).sum(1).mean()+.1*regularizer
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();losses.append(float(loss.detach()))
            net.eval();values=[]
            with torch.inference_mode():
                for begin in range(0,len(hi),128):
                    ix=hi[begin:begin+128];k=net(x[ix],hp[begin:begin+len(ix)],anchor[ix],hn[begin:begin+len(ix)]).argmax(1);values.append(hy[begin:begin+len(ix)].gather(1,k[:,None]).cpu().numpy())
            quality=float(np.concatenate(values).mean()*100);item=dict(epoch=epoch+1,loss=float(np.mean(losses)),image_disjoint_domain_utility=quality);history.append(item)
            if quality>best+.03:best=quality;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            print('Domain route critic',seed,item,'seconds',round(time.monotonic()-started),flush=True)
            if stale>=4:break
        states.append(best_state);histories.append(history)
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:baseline=pickle.load(f)
    assert baseline['ids']==[r['id'] for r in public];base=baseline['base'];order=np.argsort(teacher[qi],axis=1)[:,-16:];pool=[final_pool(a,paths.cpu().numpy(),counts.cpu().numpy(),o) for a,o in zip(base,order)];p=torch.tensor(np.stack([v[0] for v in pool]),dtype=torch.float32,device=device);n=torch.tensor(np.stack([v[1] for v in pool]),dtype=torch.float32,device=device);scores=[]
    for state in states:
        net=RouteEnergy(x.shape[1]).to(device);net.load_state_dict(state);net.eval();values=[]
        with torch.inference_mode():
            for begin in range(0,len(qi),256):
                end=min(begin+256,len(qi));values.append(net(x[qi[begin:end]],p[begin:end],anchor[qi[begin:end]],n[begin:end]).cpu().numpy())
        scores.append(np.concatenate(values))
    values=np.tanh(np.array(scores)-np.array(scores)[:,:,:1]);mean=values.mean(0);std=values.std(0);tune=np.array(prior['tune']);audit=np.array(prior['audit']);tuning=[];choices=[];options=[None,0.,.005,.01,.025]
    with ProcessPoolExecutor(max_workers=3) as executor:
        for penalty in options:
            v=mean-.5*std;v[:,0]+=0 if penalty is None else penalty;choice=np.zeros(len(public),dtype=int) if penalty is None else v.argmax(1);choices.append(choice)
            result=list(executor.map(score,[(public[i],base[i],pool[i][2][choice[i]]) for i in np.flatnonzero(tune)],chunksize=8));value=float(np.array(result)[:,1].mean());tuning.append(value);print('Domain critic policy',penalty,value,flush=True)
        option=int(np.argmax(tuning));choice=choices[option]
        result=np.array(list(executor.map(score,[(public[i],base[i],pool[i][2][choice[i]]) for i in np.flatnonzero(audit)],chunksize=8)))
    # Retaining the incumbent must retain its original action boundaries exactly.
    candidate=np.array([c.score(pool[i][2][choice[i]],public[i]['actions'],metrics) for i in np.flatnonzero(audit)])
    gain=candidate-result[:,0];report=dict(baseline=float(result[:,0].mean()),candidate=float(candidate.mean()),gain=float(gain.mean()),ci95=interval(gain,np.array([r['group'] for r in public])[audit]),penalty=options[option],tuning=tuning,options=options,fit_queries=len(fi),held_queries=len(hi),retention_fraction=float(np.mean(choice==0)),histories=histories,scope='Candidate-conditioned pretrained critic fine-tuned on extra released walking data; all original public groups and image hashes excluded. Image-disjoint domain checkpoint selection. Exact final blended candidates scored, incumbent retained unchanged when selected; public paired audit historically reused, hidden score unknown.')
    c.atomic_json(ROOT/'reports/v41_domain_route_critic.json',report);torch.save(dict(states=states,mean=weights['mean'],scale=weights['scale'],report=report),ROOT/'.cache/v41_domain_route_critic.pt');np.savez_compressed(ROOT/'.cache/v41_domain_route_critic_public.npz',ids=[r['id'] for r in public],choice=choice,scores=scores,candidate=candidate);print(json.dumps({k:v for k,v in report.items() if k!='histories'},indent=2),flush=True)

if __name__=='__main__':main()
