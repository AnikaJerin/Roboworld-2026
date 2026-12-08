"""Export verified full-data goal-conditioned route scoring; preserve V19."""
import hashlib,json,zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.export_v18_walking_heading import ROOT,apply_route_blend
from tools.export_v19_best_routes import build_test_features_base
from tools.export_v19_verified import predict
from tools.probe_v20_domain_utility import public_inputs
from tools.probe_v21_grounded_energy import candidates
from tools.probe_training_route_energy import RouteEnergy
from spatialforge_v14 import fresh_routes as c

SOURCE_SHA='8da885a1255fe2ffc2673a47ae0837d9559a75d1a40577bc07180c07b58e4cac'


def energy(weights,raw,paths,counts,anchor):
    x=torch.tensor(np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4'))
    p=torch.tensor(paths,dtype=torch.float32);n=torch.tensor(counts,dtype=torch.float32);a=torch.tensor(anchor,dtype=torch.float32)
    values=[]
    for state in weights['states']:
        net=RouteEnergy(x.shape[1]);net.load_state_dict(state);net.eval();result=[]
        with torch.inference_mode():
            for begin in range(0,len(x),512):
                end=min(begin+512,len(x));result.append(net(x[begin:end],p[begin:end],a[begin:end],n[begin:end]).numpy())
        values.append(np.concatenate(result))
    return np.mean(values,axis=0)


def update(task):
    rid,base,path,count,weight=task
    return rid,np.asarray(apply_route_blend(base,path,count,weight)).tolist()


def main():
    torch.set_num_threads(3)
    report=json.loads((ROOT/'reports/v21_grounded_energy.json').read_text())
    assert report['gain']>0 and report['ci95'][0]>0
    weights=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    source=ROOT/'submission_v19_omni_base_verified_experimental.zip';assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCE_SHA
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    original={e['episode_id']:e['actions'] for e in payload['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:ids=z['ids'].tolist()
    assert len(ids)==len(set(ids))==8664
    # Independently replay all public scores from the saved model, not only its report.
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text())
    with np.load(ROOT/'.cache/v21_grounded_energy_public.npz') as z:
        pp=z['paths'];pn=z['counts'];expected=z['scores']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_public.npz') as z:pb=z['prediction']
    with np.load(ROOT/'.cache/navigation_pretrained_routes_omnivla_public.npz') as z:pl=(pb+z['prediction'])/2
    old=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    prototypes=old['prototypes'].numpy();prototype_counts=old['counts'].numpy()
    public_base=[apply_route_blend(a,prototypes[k],prototype_counts[k],.5) for a,k in zip(prior['actions'],pl.argmax(1))]
    anchors=np.stack([c.resampled(a,9) for a in public_base])
    actual=energy(weights,public_inputs(prior['rows']),pp,pn,anchors)
    error=float(np.max(np.abs(actual-expected)));assert error<1e-4,error
    assert np.array_equal(actual.argmax(1),expected.argmax(1)), 'Public model choices differ'
    print('Public model replay passed; max score error',error,flush=True)
    nav_path=ROOT/'.cache/test_navigation_inputs.npz';basic=build_test_features_base(ids,nav_path)
    with np.load(nav_path) as z:hashes=dict(zip(z['ids'].tolist(),z['hashes'].tolist()))
    with np.load(ROOT/'.cache/omnivla_test_grounding_inputs.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};ix=[lookup[rid] for rid in ids]
        assert z['hashes'][ix].tolist()==[hashes[rid] for rid in ids]
        goal=z['features'][ix].astype('f4')
    raw=np.c_[basic,goal]
    bw=torch.load(ROOT/'.cache/navigation_pretrained_routes.pt',map_location='cpu',weights_only=False)
    logits=(predict(bw,basic)+predict(old,raw))/2
    pools=[candidates(original[rid],prototypes,prototype_counts,top) for rid,top in zip(ids,np.argsort(logits,axis=1)[:,-8:])]
    paths=np.stack([p for p,_ in pools]);counts=np.stack([n for _,n in pools]);anchor=np.stack([c.resampled(original[rid],9) for rid in ids])
    value=energy(weights,raw,paths,counts,anchor);chosen=value.argmax(1)
    tasks=[(rid,original[rid],paths[i,k],counts[i,k],report['weight']) for i,(rid,k) in enumerate(zip(ids,chosen))]
    with ProcessPoolExecutor(max_workers=3) as pool:corrected=dict(pool.map(update,tasks,chunksize=32))
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in corrected:e['actions']=corrected[rid]
        else:assert e['actions']==original[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-10 and np.abs(a[:,2]).max()<=np.pi+1e-10
    assert len(payload['episodes'])==len(original)==15303
    output=ROOT/'submission_v21_grounded_route_energy_experimental.zip';assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None and json.loads(z.read('test.json'))==payload
    assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCE_SHA
    evidence=dict(source=source.name,source_live_score=53.107198,source_sha256=SOURCE_SHA,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),measurement={k:v for k,v in report.items() if k!='histories'},public_model_replay_max_error=error,public_choices_equal=True,
        walking_episodes=8664,vehicle_predictions_preserved=6639,training_instructions=86334,training_seeds=[3841,6911],scope='Experimental local paired improvement; public comparator uses the common reproducible parent, audit reused. Hidden score unknown. No guarantee of 54–61.')
    c.atomic_json(output.with_suffix('.evidence.json'),evidence)
    print(output,flush=True);print(json.dumps(evidence,indent=2),flush=True)


if __name__=='__main__':main()
