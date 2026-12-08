"""Package measured cumulative changes while preserving the confirmed V70 ZIP."""
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

from tools.cumulative_routes import ROOT,CACHE,load,transform
from tools.probe_v58_multimodal_routes import MixtureRoutes,decode,blend,c


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def joint_predictions(data, saved):
    from tools.probe_v65_joint_patch_routes import GroundedRoutes
    from tools.prepare_visual_navigation_adaptation import load_vision
    from tools.navigation_image_inputs import initial_camera_view
    net=GroundedRoutes(MixtureRoutes(data['query'].shape[1]))
    net.load_state_dict(saved['best_state']);net.eval()
    wanted=set(data['ids']);instructions={};images={}
    with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:hashes=dict(zip(z['ids'].tolist(),z['hashes'].tolist()))
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for rid in data['ids']:
            name=f'test/{rid}/traj_data.pkl'
            instructions[rid]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
            h=hashes[rid]
            if h not in images:
                with Image.open(io.BytesIO(z.read(f'test/{rid}/0.jpg'))) as im:
                    images[h]=np.asarray(initial_camera_view(im)[0].resize((112,112)))
    unique=sorted(images);position={h:i for i,h in enumerate(unique)}
    visual=load_vision().requires_grad_(False);tokens=[]
    with torch.no_grad():
        for a in range(0,len(unique),64):
            pixels=np.stack([images[h] for h in unique[a:a+64]]).astype('f4')/255
            pixels=(pixels-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
            output=visual(torch.tensor(pixels).permute(0,3,1,2),output_hidden_states=True)
            tokens.append(output.hidden_states[-2].numpy())
            if a%512==0:print('Joint test spatial features',a,'/',len(unique),flush=True)
    visual_tokens=np.concatenate(tokens);del visual,images,tokens
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
    ids=np.zeros((len(data['ids']),160),dtype='i8')
    for i,t in enumerate(tokenizer.encode_batch([instructions[rid] for rid in data['ids']])):
        assert len(t.ids)<=160,'Full instruction required.'
        ids[i,:len(t.ids)]=t.ids
    values=[];logits=[]
    with torch.no_grad():
        for a in range(0,len(ids),64):
            rid=data['ids'][a:a+64];slots=[position[hashes[r]] for r in rid]
            p,l=net(torch.tensor(data['query'][a:a+64]),torch.tensor(data['source'][a:a+64]),
                    torch.tensor(ids[a:a+64]),torch.tensor(visual_tokens[slots]))
            values.append(p.numpy());logits.append(l.numpy())
            if a%1024==0:print('Joint full-route test inference',a,'/',len(ids),flush=True)
    values=np.concatenate(values);logits=np.concatenate(logits)
    return decode(values[np.arange(len(ids)),logits.argmax(1)])


def main():
    torch.set_num_threads(3)
    source=ROOT/'submission_v70_heading_experimental.zip'
    assert sha(source)=='e6a0a4b14ca59034056c64947cc4790fac6f7388890bd9f100729a20f44da719'
    output=ROOT/'submission_v85_cumulative_best_experimental.zip'
    assert not output.exists(),'Preserve existing submission.'
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    original={e['episode_id']:e['actions'] for e in payload['episodes']}
    data=load('test');walking=data['updates'];vehicle=set(original)-walking
    assert len(walking)==8488 and len(vehicle)==6815
    reports={name:json.loads((ROOT/f'reports/{name}.json').read_text()) for name in
             ['v75_cumulative_selection','v76_cumulative_calibration','v77_cumulative_actor','v80_cumulative_vehicle_refined','v79_cumulative_grounding','v82_cumulative_vehicle_shape','v84_cumulative_vehicle_timing']}
    # The rejected selection/calibration/actor policies must not silently enter export.
    assert not any(reports[name]['accepted'] for name in ['v75_cumulative_selection','v76_cumulative_calibration','v77_cumulative_actor'])
    updates={}
    joint=reports['v79_cumulative_grounding']
    if joint['export_supported']:
        saved=torch.load(ROOT/'.cache/v79_cumulative_grounding.pt',map_location='cpu',weights_only=False)
        # Replay public spatial-token inference before touching the hidden inputs.
        from tools.probe_v65_joint_patch_routes import GroundedRoutes,infer,visual_cache
        development=load();n=development['ntrain'];public=development['rows'][n:]
        tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
        ids=np.zeros((len(public),160),dtype='i8')
        for i,t in enumerate(tokenizer.encode_batch([r['instruction'] for r in public])):
            assert len(t.ids)<=160;ids[i,:len(t.ids)]=t.ids
        vision,positions=visual_cache();slots=np.array([positions[h] for h in development['hashes'][n:]])
        net=GroundedRoutes(MixtureRoutes(data['query'].shape[1]));net.load_state_dict(saved['best_state'])
        v,l=infer(net,torch.tensor(development['query'][n:]),torch.tensor(development['source'][n:]),torch.tensor(ids),vision,slots)
        paths,counts=decode(v[np.arange(len(public)),l.argmax(1)])
        with np.load(ROOT/'.cache/v79_cumulative_grounding_public.npz') as z:
            error=float(np.max(abs(paths-z['paths'])));assert error<1e-4 and np.array_equal(counts,z['counts'])
        del net,vision
        paths,counts=joint_predictions(data,saved)
        with zipfile.ZipFile(ROOT/'submission_v54_highres_vehicle_experimental.zip') as z:
            parent={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
        updates.update({rid:blend(parent[rid],p,int(n),joint['weight']).tolist()
                        for rid,p,n in zip(data['ids'],paths,counts) if rid in walking})
    vehicle_report=reports['v80_cumulative_vehicle_refined']
    if vehicle_report['accepted']:
        parameters=reports['v84_cumulative_vehicle_timing']['parameters']
        updates.update({rid:transform(original[rid],**parameters).tolist() for rid in vehicle})
    changed_walking=changed_vehicle=0
    for e in payload['episodes']:
        rid=e['episode_id'];e['actions']=updates.get(rid,e['actions'])
        a=np.asarray(e['actions'])
        assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
        if e['actions']!=original[rid]:
            if rid in walking:changed_walking+=1
            else:changed_vehicle+=1
    assert payload['split']=='test' and len(payload['episodes'])==15303
    assert {e['episode_id'] for e in payload['episodes']}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    assert changed_walking+changed_vehicle>0
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    evidence=dict(source=source.name,source_live=54.413333,output=output.name,sha256=sha(output),
                  walking_changed=changed_walking,vehicle_changed=changed_vehicle,episodes=15303,
                  stages=reports,hidden_score=None,target_60_6_established=False,
                  scope='Preserves confirmed V70 and applies only retained complete-policy changes. '
                        'Vehicle/walking action sets are disjoint, so their direct combination has no branch interference. '
                        'Local audit gains do not establish hidden-test gain or top-five rank.')
    # Evaluate the retained combination on matched public episodes. This pooled
    # public audit has its own domain mixture and is not a hidden-test forecast.
    with np.load(ROOT/'.cache/v70_exact_heading_routes_public.npz') as z:walking_old=z['candidate']
    walking_new=walking_old
    if joint['export_supported']:
        with np.load(ROOT/'.cache/v79_cumulative_grounding_public.npz') as z:walking_new=z['candidate']
    with np.load(CACHE/'vehicle_scores.npz') as z:
        vehicle_old=z['baseline'];vehicle_new=z['candidate'] if vehicle_report['accepted'] else z['baseline']
    if reports['v82_cumulative_vehicle_shape']['accepted']:
        with np.load(CACHE/'vehicle_shape_scores.npz') as z:vehicle_new=z['candidate']
    if reports['v84_cumulative_vehicle_timing']['accepted']:
        with np.load(CACHE/'vehicle_timing_scores.npz') as z:vehicle_new=z['candidate']
    evidence['matched_pooled_public_audit']=dict(
        walking_episodes=len(walking_old),vehicle_episodes=len(vehicle_old),
        baseline=float(np.r_[walking_old,vehicle_old].mean()),
        candidate=float(np.r_[walking_new,vehicle_new].mean()),
        gain=float(np.r_[walking_new-walking_old,vehicle_new-vehicle_old].mean()),
        limitation='Public audit domain proportions differ from the hidden test; do not interpret as a leaderboard forecast.')
    output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps({k:v for k,v in evidence.items() if k!='stages'},indent=2),flush=True)


if __name__=='__main__':main()
