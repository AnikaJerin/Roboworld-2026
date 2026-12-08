"""Export the audited RGB vehicle correction over the exact confirmed V15 ZIP."""
import io,json,pickle,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from tools.probe_vehicle_visual_kernel import ROOT,c,OPTIONS,predict_kernel,apply_option
from tools.navigation_image_inputs import initial_camera_view

SOURCE_SHA='42c8c8c92bf96352eae8d5464cf4b31aff44b3a1167babe234025566cb6bfcdd'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    import open_clip
    from timm.utils import reparameterize_model
    from tools.prepare_visual_navigation_adaptation import load_vision
    from tools.nomad_initial_encoder import create_encoder,encode_initial,preprocess_images
    family='vehicle_visual_kernel_auto'
    with (ROOT/f'.cache/{family}.pkl').open('rb') as f:checkpoint=pickle.load(f)
    report=checkpoint['report'];assert report['vehicle_gain']>0 and report['physical_ci95'][0]>0,'No supported vehicle audit improvement'
    padding_check=json.loads((ROOT/'reports/navigation_image_padding_verification.json').read_text())
    assert padding_check['public_physical_images_checked']==1500 and padding_check['public_images_changed']==0,'Re-audit required if camera normalization changes public inputs'
    source=ROOT/'submission_v15_joint_experimental.zip';assert digest(source)==SOURCE_SHA
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    original={e['episode_id']:e['actions'] for e in payload['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:walking=set(z['ids'].tolist())
    ids=sorted(set(original)-walking);wanted=set(ids);assert len(ids)==6639 and len(walking)==8664
    photos={};instructions={}
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name);rid=p.parent.name
            if rid not in wanted:continue
            if p.suffix.lower() in ('.jpg','.jpeg') and p.stem.isdigit() and int(p.stem)==0:
                assert rid not in photos;photos[rid]=z.read(name)
            elif p.name=='traj_data.pkl':instructions[rid]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(photos)==set(instructions)==set(ids)
    representation,image_weight,alpha,option=checkpoint['selection']
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');torch.set_num_threads(3)
    vision=paired=nav=None
    if representation in ('mixed','all'):
        vision=load_vision().eval().requires_grad_(False).to(device)
        paired,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'),image_mean=(0,0,0),image_std=(1,1,1))
        paired=reparameterize_model(paired.eval().requires_grad_(False),inplace=True).to(device)
        size=paired.visual.image_size
        if isinstance(size,int):size=(size,size)
    if representation in ('nomad','all'):nav=create_encoder(device)
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/digest(ROOT/f'.cache/{family}.pkl');folder.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:old=pickle.load(f)
    text=old['vectorizer'].transform(instructions[rid] for rid in ids)
    hashes=[c.digest(photos[rid]) for rid in ids];features={}
    for start in range(0,len(ids),32):
        group=ids[start:start+32];needed={hashes[i]:photos[ids[i]] for i in range(start,start+len(group)) if hashes[i] not in features}
        pending={h:b for h,b in needed.items() if not (folder/(h+'.npy')).exists()}
        if pending:
            images=[initial_camera_view(Image.open(io.BytesIO(b)))[0] for b in pending.values()];parts=[]
            with torch.inference_mode():
                if vision is not None:
                    x=np.stack([np.asarray(im.resize((112,112))) for im in images]).astype('f4')/255
                    x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
                    raw=vision(torch.tensor(x,device=device).permute(0,3,1,2)).last_hidden_state[:,1:].reshape(-1,8,8,384)
                    d=F.normalize(raw.reshape(-1,4,2,4,2,384).mean((2,4)).flatten(1),dim=-1)
                    raw=paired.visual.trunk.forward_features(torch.stack([preprocess(im.resize(size,Image.Resampling.BICUBIC)) for im in images]).to(device))
                    grid=F.adaptive_avg_pool2d(raw,(4,4)).permute(0,2,3,1).reshape(len(raw),16,-1)
                    v=F.normalize(F.normalize(paired.visual.head(paired.visual.trunk.head.fc(grid)).float(),dim=-1).flatten(1),dim=-1)
                    parts.extend([d,v])
                if nav is not None:parts.append(F.normalize(encode_initial(nav,preprocess_images(images).to(device)),dim=-1))
            # Match the audit's f16 feature cache followed by f32 block normalization.
            parts=[p.cpu().numpy().astype('f2').astype('f4') for p in parts]
            parts=[p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-8) for p in parts]
            values=np.concatenate(parts,axis=1)/np.sqrt(len(parts))
            for h,value in zip(pending,values):
                tmp=folder/(h+'.tmp')
                with tmp.open('wb') as f:np.save(f,value.astype('f4'),allow_pickle=False)
                tmp.replace(folder/(h+'.npy'))
        for h in needed:features[h]=np.load(folder/(h+'.npy'),allow_pickle=False)
        if start%512==0:print('Resumable vehicle test RGB features',start,'/',len(ids),flush=True)
    picture=np.stack([features[h] for h in hashes]);reference=checkpoint['picture_reference']
    assert picture.shape[1]==reference.shape[1]
    corrected={};norm=np.array([9.5,9.5,2])
    for start in range(0,len(ids),128):
        group=ids[start:start+128];photo=picture[start:start+len(group)]@reference.T
        prior=np.stack([(c.resampled(original[rid],9)[1:]/norm).ravel() for rid in group])
        kernel=(text[start:start+len(group)]@checkpoint['text_reference'].T).toarray()+image_weight**2*photo.astype('f8')+.25*(prior@checkpoint['prior_reference'].T)
        prediction=predict_kernel(checkpoint['model'],kernel)
        support=np.clip((photo.max(1)-checkpoint['support_threshold']+.05)/.05,0,1)
        for rid,delta,s in zip(group,prediction,support):corrected[rid]=np.asarray(apply_option(original[rid],delta,OPTIONS[option],s)).tolist()
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in corrected:e['actions']=corrected[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45000001 and abs(a[:,2]).max()<=np.pi+1e-9
        if rid in walking:assert e['actions']==original[rid]
    assert len(payload['episodes'])==len(original)==15303 and set(original)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    assert digest(source)==SOURCE_SHA
    output=ROOT/'submission_navigation_grounded_vehicle_unpadded_experimental.zip';assert not output.exists(),'Existing output preserved; use a new filename'
    temporary=output.with_suffix('.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,allow_nan=False,separators=(',',':')))
    with zipfile.ZipFile(temporary) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    temporary.replace(output)
    c.atomic_json(output.with_suffix('.evidence.json'),dict(source=source.name,source_sha256=SOURCE_SHA,confirmed_source_live_score=49.881207,validation=report,image_normalization='Remove sustained near-white canvas borders before the same audited full-camera-view resize. Public validation images must pass unchanged.',walking_predictions_preserved=8664,vehicle_predictions_updated=6639,output_sha256=digest(output),hidden_test_score=None,limitation='Public vehicle audit improvement is measured; overall hidden-test gain cannot be guaranteed. Walking branch remains exact confirmed V15.'))
    print('New separate submission:',output,flush=True)

if __name__=='__main__':main()
