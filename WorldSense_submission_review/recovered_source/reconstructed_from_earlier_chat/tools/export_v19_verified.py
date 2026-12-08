"""Export a separately measured V19, preserving confirmed V18 byte-for-byte."""
import hashlib
import json
import pickle
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from tools.export_v18_walking_heading import ROOT, RouteUtility, apply_route_blend
from tools.export_v19_best_routes import build_test_features_base, apply_stopping_correction
from spatialforge_v14 import fresh_routes as c

V18_HASH='03b772ba6bcf7b9f56b81f06bb758518521fbc7befbf87fb4f95beb86fa3b66d'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load_payload(path):
    with zipfile.ZipFile(path) as z:return json.loads(z.read('test.json'))


def predict(weights,raw):
    x=np.clip((raw-weights['mean'])/weights['scale'],-8,8).astype('f4')
    values=[]
    for state in weights['states']:
        net=RouteUtility(x.shape[1]);net.load_state_dict(state);net.eval()
        with torch.inference_mode():values.append(torch.cat([net(b) for b in torch.from_numpy(x).split(512)]).numpy())
    return np.mean(values,axis=0)


def update(task):
    rid,base,path,count,stop,weight=task
    result=apply_route_blend(base,path,count,.5)
    if weight:result=apply_stopping_correction(result,stop,0,weight)
    return rid,np.asarray(result).tolist()


def public_replay(base_weights,omni_weights):
    """Check exported model computation against the exact audited cached logits."""
    from tools.prepare_mobileclip_navigation import selected_rows
    _,rows=selected_rows(0);ids=[r['id'] for r in rows]
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:
        vectors=dict(zip(z['hashes'].tolist(),z['vectors']));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    nav=np.stack([vectors[mapping[rid]] for rid in ids]).astype('f4')
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};language=z['vectors'][[lookup[rid] for rid in ids]].astype('f4')
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    lexical=(pre['svd'].transform(pre['vectorizer'].transform(r['instruction'] for r in rows))/pre['scale']).astype('f4')
    basic=np.c_[nav,language,lexical]
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};ground=z['features'][[lookup[rid] for rid in ids]].astype('f4')
    checks={}
    for family,weights,raw in [('navigation_pretrained_routes',base_weights,basic),('navigation_pretrained_routes_omnivla',omni_weights,np.c_[basic,ground])]:
        actual=predict(weights,raw)
        with np.load(ROOT/f'.cache/{family}_public.npz') as z:
            assert z['ids'].tolist()==ids
            expected=z['prediction'];error=float(np.max(np.abs(actual-expected)))
            assert error<1e-4,(family,error)
            assert np.array_equal(actual.argmax(1),expected.argmax(1)),family
        checks[family]=dict(max_logit_error=error,all_public_choices_equal=True)
    return checks


def main():
    torch.set_num_threads(3)
    report=json.loads((ROOT/'reports/v19_paired.json').read_text())
    selected=report['export_selected'];measurement=report['comparisons'][selected]
    assert selected>0 and measurement['group_ci95'][0]>0, 'No supported paired improvement; preserve V18.'
    source=ROOT/'submission_v18_walking_heading_experimental.zip'
    assert sha(source)==V18_HASH
    output=ROOT/'submission_v19_omni_base_verified_experimental.zip'
    assert not output.exists(),f'Refusing to overwrite {output}'
    parent=ROOT/'submission_navigation_grounded_vehicle_unpadded_experimental.zip'
    payload=load_payload(source);old={e['episode_id']:e['actions'] for e in payload['episodes']}
    parent_actions={e['episode_id']:e['actions'] for e in load_payload(parent)['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:ids=z['ids'].tolist()
    assert len(ids)==len(set(ids))==8664
    nav_path=ROOT/'.cache/test_navigation_inputs.npz'
    basic=build_test_features_base(ids,nav_path)
    with np.load(nav_path) as z:hashes=dict(zip(z['ids'].tolist(),z['hashes'].tolist()))
    with np.load(ROOT/'.cache/omnivla_test_grounding_inputs.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())}
        assert len(lookup)==15303
        positions=[lookup[rid] for rid in ids]
        assert z['hashes'][positions].tolist()==[hashes[rid] for rid in ids]
        ground=z['features'][positions].astype('f4')
    base_weights=torch.load(ROOT/'.cache/navigation_pretrained_routes.pt',map_location='cpu',weights_only=False)
    omni_weights=torch.load(ROOT/'.cache/navigation_pretrained_routes_omnivla.pt',map_location='cpu',weights_only=False)
    checks=public_replay(base_weights,omni_weights)
    print('Public model replay passed',checks,flush=True)
    base_logits=predict(base_weights,basic);omni_logits=predict(omni_weights,np.c_[basic,ground])
    choice=(base_logits+omni_logits).argmax(1)
    paths=base_weights['prototypes'].numpy();counts=base_weights['counts'].numpy()
    assert np.array_equal(paths,omni_weights['prototypes'].numpy())
    # Replay protected V18 on every walking test episode before replacing its upgrade.
    with ProcessPoolExecutor(max_workers=3) as pool:
        replay=list(pool.map(update_v18,[(parent_actions[rid],paths[k],counts[k]) for rid,k in zip(ids,base_logits.argmax(1))],chunksize=32))
    max_error=0.
    for rid,a in zip(ids,replay):
        assert np.shape(a)==np.shape(old[rid]),rid
        max_error=max(max_error,float(np.max(np.abs(np.asarray(a)-old[rid]))))
    assert max_error<1e-5,max_error
    stopping=np.zeros(len(ids),dtype='f4');stop_weight=report['stopping_weight']
    if stop_weight:
        with (ROOT/'.cache/grounded_stopping_signal.pkl').open('rb') as f:model=pickle.load(f)['model']
        # Stopping model was trained in LANGUAGE, NAVIGATION, LEXICAL, GOAL order.
        raw=np.c_[basic[:,256:1024],basic[:,:256],basic[:,1024:],ground]
        stopping=(np.clip((raw-model['mean'])/model['std'],-8,8)@model['coef']+model['ymean'])[:,0]
    tasks=[(rid,parent_actions[rid],paths[k],counts[k],s,stop_weight) for rid,k,s in zip(ids,choice,stopping)]
    with ProcessPoolExecutor(max_workers=3) as pool:corrected=dict(pool.map(update,tasks,chunksize=32))
    vehicles=set(old)-set(ids);assert len(vehicles)==6639
    for episode in payload['episodes']:
        rid=episode['episode_id']
        if rid in corrected:episode['actions']=corrected[rid]
        else:assert episode['actions']==old[rid]
    seen=set();max_planar=0.;max_yaw=0.
    for episode in payload['episodes']:
        rid=episode['episode_id'];assert rid not in seen;seen.add(rid)
        a=np.asarray(episode['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64
        assert np.isfinite(a).all()
        planar=float(np.linalg.norm(a[:,:2],axis=1).max());yaw=float(np.abs(a[:,2]).max())
        assert planar<=2.45+1e-10 and yaw<=np.pi+1e-10,(rid,planar,yaw)
        max_planar=max(max_planar,planar);max_yaw=max(max_yaw,yaw)
    assert seen==set(parent_actions) and len(seen)==15303
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    assert sha(source)==V18_HASH
    with zipfile.ZipFile(output) as z:
        assert z.namelist()==['test.json'] and z.testzip() is None
        assert json.loads(z.read('test.json'))==payload
    evidence=dict(output=output.name,sha256=sha(output),source_v18_sha256=V18_HASH,source_live_score=52.485316,
        paired_report=report,model_public_replay=checks,v18_test_replay_max_error=max_error,
        walking_episodes=len(ids),vehicle_episodes_preserved=len(vehicles),max_planar=max_planar,max_abs_yaw=max_yaw,
        scope='Experimental candidate. Local gain is a paired public proxy measurement, not a guaranteed live gain. No claim of 54–60 achieved.')
    c.atomic_json(output.with_suffix('.evidence.json'),evidence)
    print(json.dumps(evidence,indent=2),flush=True)


def update_v18(task):return apply_route_blend(*task,weight=.25)


if __name__=='__main__':main()
