"""Separate V21 successor: cross-validated routing repair and expanded vehicle fit."""
import hashlib,io,json,pickle,zipfile,time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from tools.probe_vehicle_visual_kernel import ROOT,c,baseline_data,fit_kernel,predict_kernel,apply_option
from tools.probe_v15_vehicle_fidelity import encode,route
from tools.probe_v32_joint_vehicle_refit import corrected
from tools.export_v18_walking_heading import couple_heading

SOURCE_SHA='22d9de37c262529de50eed95346d2d8ee6c7200c97dcbad42ebf5a0ccf98701f'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def recover_features(ids,photos,hashes,folder):
    pending={hashes[rid]:photos[rid] for rid in ids if not (folder/(hashes[rid]+'.npy')).exists()}
    if not pending:return
    import open_clip
    from PIL import Image
    from torch.nn import functional as F
    from timm.utils import reparameterize_model
    from tools.prepare_visual_navigation_adaptation import load_vision
    from tools.nomad_initial_encoder import create_encoder,encode_initial,preprocess_images
    from tools.navigation_image_inputs import initial_camera_view
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');vision=load_vision().eval().requires_grad_(False).to(device);nav=create_encoder(device)
    paired,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'),image_mean=(0,0,0),image_std=(1,1,1));paired=reparameterize_model(paired.eval().requires_grad_(False),inplace=True).to(device);size=paired.visual.image_size
    if isinstance(size,int):size=(size,size)
    keys=list(pending)
    for start in range(0,len(keys),32):
        group=keys[start:start+32];images=[initial_camera_view(Image.open(io.BytesIO(pending[h])))[0] for h in group]
        with torch.inference_mode():
            x=np.stack([np.asarray(im.resize((112,112))) for im in images]).astype('f4')/255;x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4');raw=vision(torch.tensor(x,device=device).permute(0,3,1,2)).last_hidden_state[:,1:].reshape(-1,8,8,384);d=F.normalize(raw.reshape(-1,4,2,4,2,384).mean((2,4)).flatten(1),dim=-1)
            raw=paired.visual.trunk.forward_features(torch.stack([preprocess(im.resize(size,Image.Resampling.BICUBIC)) for im in images]).to(device));grid=F.adaptive_avg_pool2d(raw,(4,4)).permute(0,2,3,1).reshape(len(raw),16,-1);v=F.normalize(F.normalize(paired.visual.head(paired.visual.trunk.head.fc(grid)).float(),dim=-1).flatten(1),dim=-1);n=F.normalize(encode_initial(nav,preprocess_images(images).to(device)),dim=-1)
        parts=[p.cpu().numpy().astype('f2').astype('f4') for p in [d,v,n]];parts=[p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-8) for p in parts];values=np.concatenate(parts,axis=1)/np.sqrt(3)
        for h,value in zip(group,values):
            tmp=folder/(h+'.tmp')
            with tmp.open('wb') as f:np.save(f,value.astype('f4'),allow_pickle=False)
            tmp.replace(folder/(h+'.npy'))
        print('Additional routed initial-image features',min(start+32,len(keys)),'/',len(keys),flush=True)

def main():
    torch.set_num_threads(3);started=time.monotonic();report=json.loads((ROOT/'reports/v39_visual_routing_vehicle_refit.json').read_text());assert report['gain']>0 and report['physical_ci95'][0]>0
    source=ROOT/'submission_v21_grounded_route_energy_experimental.zip';assert digest(source)==SOURCE_SHA
    output=ROOT/'submission_v40_visual_routing_refit_experimental.zip';assert not output.exists(),'Existing output preserved'
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    original={e['episode_id']:e['actions'] for e in payload['episodes']}
    with zipfile.ZipFile(ROOT/'submission_v15_joint_experimental.zip') as z:v15={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:walking=set(z['ids'].tolist())
    with np.load(ROOT/'.cache/v38_test_routing.npz') as z:probability=dict(zip(z['ids'].tolist(),z['probability']))
    repairs={rid for rid in walking if probability[rid]>=.99};ids=sorted((set(original)-walking)|repairs);assert len(repairs)==176
    instructions={};photos={};wanted=set(ids)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name);rid=p.parent.name
            if rid not in wanted:continue
            if p.name=='traj_data.pkl':instructions[rid]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
            elif p.name=='0.jpg':photos[rid]=z.read(name)
    assert set(photos)==set(instructions)==wanted;hashes={rid:c.digest(blob) for rid,blob in photos.items()};oldpath=ROOT/'.cache/vehicle_visual_kernel_auto.pkl';folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/digest(oldpath);folder.mkdir(parents=True,exist_ok=True);recover_features(ids,photos,hashes,folder)
    with oldpath.open('rb') as f:old=pickle.load(f)
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage1=pickle.load(f)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows);text=data['x'];y=np.stack([encode(r) for r in rows]);values=stage1['bundle']['model'].predict(stage1['bundle']['vectorizer'].transform(r['instruction'] for r in rows));anchors=[c.apply_calibration(v,stage1['configs']['unseen']) for v in values]
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:pic=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    h=[mapping[r['id']] for r in rows];photo=np.array([np.concatenate([p.astype('f4')/max(np.linalg.norm(p.astype('f4')),1e-8) for p in [*pic[v],nav[v]]])/np.sqrt(3) for v in h],dtype='f4');fold=np.array([int(c.digest(('v32-inner:'+str(v)).encode())[:8],16)%5 for v in h]);oof=np.zeros((len(rows),29))
    for k in range(5):
        fit=fold!=k;query=~fit;assert not set(np.array(h)[fit])&set(np.array(h)[query]);oof[query]=Ridge(alpha=3).fit(text[fit],y[fit]).predict(text[query])
    fitbase=[route(a,v) for a,v in zip(anchors,oof)];prior=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in fitbase]);target=np.c_[np.stack([((c.resampled(r['actions'],9)-c.resampled(a,9))[1:]/[9.5,9.5,2]).ravel() for r,a in zip(rows,fitbase)]),[(len(r['actions'])-len(a))/16 for r,a in zip(rows,fitbase)]];kernel=(text@text.T).toarray()+16*(photo@photo.T).astype('f8')+.25*(prior@prior.T);model=fit_kernel(kernel,target,30.);ridge=Ridge(alpha=3).fit(text,y)
    ck=dict(ridge=ridge,model=model,text_reference=text,picture_reference=photo,prior_reference=prior,fit_ids=[r['id'] for r in rows],report=report,routing_threshold=.99)
    with (ROOT/'.cache/v40_vehicle_refit.pkl').open('xb') as f:pickle.dump(ck,f)
    queries=[dict(id=rid,instruction=instructions[rid]) for rid in ids];qt=stage1['vectorizer'].transform(r['instruction'] for r in queries);encoded=ridge.predict(qt);av=stage1['bundle']['model'].predict(stage1['bundle']['vectorizer'].transform(r['instruction'] for r in queries));ab=[c.apply_calibration(v,stage1['configs']['unseen']) for v in av];newbase=[route(a,v) for a,v in zip(ab,encoded)];corrected_actions={};replay_error=0.;count_weight=report['count_weights'][report['choice']];assert count_weight is not None
    for start in range(0,len(ids),128):
        group=ids[start:start+128];qphoto=np.stack([np.load(folder/(hashes[rid]+'.npy'),allow_pickle=False) for rid in group]);qp=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in newbase[start:start+len(group)]]);querykernel=(qt[start:start+len(group)]@text.T).toarray()+16*(qphoto@photo.T).astype('f8')+.25*(qp@prior.T);delta=predict_kernel(model,querykernel)
        for rid,a,d in zip(group,newbase[start:start+len(group)],delta):corrected_actions[rid]=np.asarray(corrected(a,d,count_weight)).tolist()
        original_ix=[j for j,rid in enumerate(group) if rid not in repairs]
        if original_ix:
            oldprior=np.stack([(c.resampled(v15[group[j]],9)[1:]/[9.5,9.5,2]).ravel() for j in original_ix]);oldkernel=(qt[start:start+len(group)][original_ix]@old['text_reference'].T).toarray()+16*(qphoto[original_ix]@old['picture_reference'].T).astype('f8')+.25*(oldprior@old['prior_reference'].T);old_delta=predict_kernel(old['model'],oldkernel)
            for j,d in zip(original_ix,old_delta):
                rid=group[j];replay=couple_heading(v15[rid],apply_option(v15[rid],d,('xy',1.),1),.5);replay_error=max(replay_error,float(np.max(abs(np.asarray(replay)-original[rid]))))
        if start%1024==0:print('Separate V40 export',start,'/',len(ids),'seconds',round(time.monotonic()-started),flush=True)
    assert replay_error<1e-5,replay_error
    changed=0
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in corrected_actions:e['actions']=corrected_actions[rid];changed+=1
        else:assert e['actions']==original[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all();assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-10 and abs(a[:,2]).max()<=np.pi+1e-10
    assert len(payload['episodes'])==len(original)==15303 and set(original)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None and json.loads(z.read('test.json'))==payload
    assert digest(source)==SOURCE_SHA
    evidence=dict(source=source.name,source_live_score=53.323692,source_sha256=SOURCE_SHA,sha256=digest(output),measurement=report,visual_routing=json.loads((ROOT/'reports/v38_visual_routing.json').read_text()),test_walking_to_vehicle_repairs=len(repairs),test_vehicle_updated=6639,walking_preserved=len(walking)-len(repairs),predictions_changed=changed,source_vehicle_replay_max_error=replay_error,training_released_vehicle_instructions=4500,hidden_test_score=None,limitation='Positive paired public cross-validation gain is not a guaranteed live gain. Final deployment refits all released vehicle labels; this full refit cannot be scored independently on those same labels. Confirmed V21 is preserved. Uses released validation labels; exact eligibility is subject to organizer interpretation of training-data configuration rules.')
    c.atomic_json(output.with_suffix('.evidence.json'),evidence);print('NEW SUBMISSION',output,flush=True);print(json.dumps(evidence,indent=2),flush=True)

if __name__=='__main__':main()
