"""Full-bank spatial/language complete-route decisions on the retained walking policy."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,load,baseline
from tools.train_v20_wide_routes import inputs
from tools.probe_v58_multimodal_routes import MixtureRoutes,blend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official
from tools.probe_v87_vehicle_posterior import policies

FOLDER=ROOT/'.cache/v91_walking_posterior'


def normalize(x):
    x=np.asarray(x,dtype='f4');return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))


def prepare():
    FOLDER.mkdir(exist_ok=True)
    if (FOLDER/'ready.json').exists():return
    train,public,raw,hashes=inputs();n=len(train)
    saved=torch.load(ROOT/'checkpoints/confirmed_v70/model.pt',map_location='cpu',weights_only=False)
    standardized=np.clip((raw-saved['mean'])/saved['scale'],-8,8).astype('f4')
    raw=standardized*saved['scale']+saved['mean']
    net=MixtureRoutes(raw.shape[1]);net.load_state_dict(saved['best_state']);net.eval()
    with torch.no_grad():latent=torch.cat([net.query(torch.tensor(x)) for x in np.array_split(standardized,int(np.ceil(len(raw)/512)))]).numpy()
    blocks={name:normalize(raw[:,a:b]) for name,a,b in [('nav',0,256),('text',256,1024),('lexical',1024,1152),('goal',1152,2176),('context',2176,3200)]}
    blocks['latent']=normalize(latent)
    with np.load(ROOT/'spatialforge_v18/navigation_features.npz') as z:
        groups=z['groups'].tolist();pictures=normalize(z['vectors'].reshape(len(groups),-1));mapping={g:i for i,g in enumerate(groups)}
    train_picture=np.array([mapping[r['group']] for r in train])
    with np.load(ROOT/'.cache/anchored_public_dino_grid4.npz') as z:
        public_picture=normalize(z['vectors']);lookup=dict(zip(z['ids'].tolist(),z['indices'].tolist()))
    public_index=np.array([lookup[r['id']] for r in public]);image_similarity=public_picture@pictures.T
    neighbors={};scores={}
    for name in ['spatial_language','grounded_joint','trained_semantic']:
        neighbors[name]=[];scores[name]=[]
    for begin in range(0,len(public),64):
        end=min(len(public),begin+64);q=slice(n+begin,n+end)
        dino=image_similarity[public_index[begin:end]][:,train_picture]
        similarity={name:blocks[name][q]@blocks[name][:n].T for name in blocks}
        kernels={
            'spatial_language':4*dino+4*similarity['text']+2*similarity['nav']+similarity['lexical'],
            'grounded_joint':4*dino*similarity['text']+2*similarity['goal']+2*similarity['context']+similarity['lexical'],
            'trained_semantic':4*similarity['latent']+2*similarity['text']+2*dino+similarity['nav'],
        }
        for name,kernel in kernels.items():
            same=np.array(hashes[n+begin:n+end])[:,None]==np.array(hashes[:n])[None,:]
            kernel[same]=-np.inf
            ix=np.argpartition(kernel,-16,axis=1)[:,-16:]
            order=np.argsort(np.take_along_axis(kernel,ix,axis=1),axis=1)[:,::-1]
            ix=np.take_along_axis(ix,order,axis=1)
            neighbors[name].append(ix);scores[name].append(np.take_along_axis(kernel,ix,axis=1))
        if begin%256==0:print('Walking route retrieval',end,'/',len(public),flush=True)
    info=dict(train=train,public=public,hashes=hashes,train_picture=train_picture)
    with (FOLDER/'records.pkl').open('wb') as f:pickle.dump(info,f)
    np.savez_compressed(FOLDER/'bank.npz',pictures=pictures.astype('f2'),**{k:v[:n].astype('f2') for k,v in blocks.items()})
    with (FOLDER/'neighbors.pkl').open('wb') as f:pickle.dump({name:(np.concatenate(neighbors[name]),np.concatenate(scores[name])) for name in neighbors},f)
    (FOLDER/'ready.json').write_text(json.dumps(dict(train=n,public=len(public))))


def main():
    torch.set_num_threads(3);start=time.monotonic();prepare()
    with (FOLDER/'records.pkl').open('rb') as f:records=pickle.load(f)
    with (FOLDER/'neighbors.pkl').open('rb') as f:families=pickle.load(f)
    data=load();base=baseline(data)[data['ntrain']:];rows=records['public']
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());tune=np.array(prior['tune']);audit=np.array(prior['audit'])
    options=[None];all_actions=[base];tuning=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        tuning.append(float(np.mean(list(pool.map(official,[(base[i],rows[i]['actions']) for i in np.flatnonzero(tune)],chunksize=8)))))
        for family,(neighbors,scores) in families.items():
            paths,choices=policies(base,neighbors,scores,[r['actions'] for r in records['train']],temperatures=(.05,.2,1.),exact_heading=True)
            for temperature,actions,choice in zip([.05,.2,1.],paths,choices):
                for amount in [.1,.25,.5,1.]:
                    candidate=[a if int(k)==0 else blend(a,c.resampled(b,17),len(b),amount) for a,b,k in zip(base,actions,choice)]
                    setting=dict(family=family,temperature=temperature,blend=amount,overrides=float(np.mean(choice!=0)))
                    value=float(np.mean(list(pool.map(official,[(candidate[i],rows[i]['actions']) for i in np.flatnonzero(tune)],chunksize=8))))
                    options.append(setting);all_actions.append(candidate);tuning.append(value)
                    print('Walking posterior tuning',setting,value,flush=True)
        selected=int(np.argmax(tuning));actions=all_actions[selected]
        old=np.array(list(pool.map(official,[(base[i],rows[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new=np.array(list(pool.map(official,[(actions[i],rows[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    delta=new-old;ci=interval(delta,np.array([r['group'] for r in rows])[audit])
    report=dict(baseline_v90_walking=float(old.mean()),candidate=float(new.mean()),gain=float(delta.mean()),ci95=ci,
                selected=options[selected],options=options,tuning=tuning,accepted=bool(selected>0 and delta.mean()>0 and ci[0]>0),
                target_two_overall_points_established=False,training_routes=len(records['train']),seconds=round(time.monotonic()-start),
                scope='Full 86334-instruction released training bank. Own initial-image DINO/NoMaD and own-instruction/context features retrieve coherent training routes; exact initial-image matches excluded. Expected utility uses verified analytic heading and ordered turn cost; final public tuning/audit uses exact official metrics. Public historically reused, hidden gain unknown. V90 vehicle predictions remain intact.')
    (ROOT/'reports/v91_walking_posterior.json').write_text(json.dumps(report,indent=2))
    with (FOLDER/'candidate.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions),f)
    print(json.dumps({k:v for k,v in report.items() if k not in ['options','tuning']},indent=2),flush=True)


if __name__=='__main__':main()
