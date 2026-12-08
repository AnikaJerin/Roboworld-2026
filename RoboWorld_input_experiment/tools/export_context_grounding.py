"""Export only a measured contextual component upgrade, preserving the confirmed V15 ZIP."""
import io,json,hashlib,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.probe_mobileclip_word_grounding import ROOT,c,ContextGrounding

V15_WALKING_MEAN=43.765235860635556

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    import open_clip,pickle
    from timm.utils import reparameterize_model
    report=json.loads((ROOT/'reports/mobileclip_word_grounding_full.json').read_text())
    assert report['candidate']>=V15_WALKING_MEAN+1,'Full-data component has not established a substantial walking mean gain over V15. Existing submissions preserved.'
    assert report['ci95'][0]>0 and report['policy'][0]!='retain','No positive paired evidence against the reproducible benchmark.'
    source=ROOT/'submission_v15_joint_experimental.zip';source_hash=sha(source)
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    with zipfile.ZipFile(ROOT/'submission_word_grounded_combined_experimental.zip') as z:anchors={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    indexed={e['episode_id']:e for e in payload['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as d:ids=d['ids'].tolist();old=d['residual']
    wanted=set(ids);assert len(wanted)==8664
    archive=ROOT/'.cache/worldnav_test.zip'
    if not archive.exists():
        import gdown
        tmp=archive.with_suffix('.download');assert gdown.download(id='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v',output=str(tmp),quiet=False,use_cookies=False)
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        tmp.replace(archive)
    photos={};instruction={}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p=Path(name);rid=p.parent.name
            if rid not in wanted:continue
            if p.name=='0.jpg':photos[rid]=z.read(name)
            elif p.name=='traj_data.pkl':instruction[rid]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(photos)==set(instruction)==wanted
    with open(ROOT/'spatialforge_v15/assets/preprocessing.pkl','rb') as f:pre=pickle.load(f)
    text=pre['vectorizer'].transform(instruction[rid] for rid in ids)
    prior=np.c_[pre['svd'].transform(text)/pre['scale'],pre['base'].predict(text)].astype('f4')
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');torch.set_num_threads(3)
    encoder,_,preprocess=open_clip.create_model_and_transforms('MobileCLIP2-S0',pretrained=str(ROOT/'.cache/model_weights/mobileclip2_s0.safetensors'),image_mean=(0,0,0),image_std=(1,1,1))
    encoder.eval().requires_grad_(False);encoder=reparameterize_model(encoder,inplace=True).to(device);encoder.text.output_tokens=True
    tokenizer=open_clip.get_tokenizer('MobileCLIP2-S0');size=encoder.visual.image_size
    if isinstance(size,int):size=(size,size)
    ck=ROOT/'.cache/mobileclip_word_grounding_full.pt';weights=torch.load(ck,map_location='cpu',weights_only=True)
    models=[]
    for state in weights['states']:
        net=ContextGrounding(regions=16);net.load_state_dict(state);models.append(net.to(device).eval())
    folder=ROOT/'.cache/context_test_predictions'/sha(ck);folder.mkdir(parents=True,exist_ok=True)
    def tokens(values):
        encoded=tokenizer(values).to(device);_,states=encoder.text(encoded)
        proj=encoder.text.text_projection;states=proj(states) if isinstance(proj,nn.Linear) else states@proj
        states=F.normalize(states.float(),dim=-1).cpu();result=[]
        for value,count in zip(states,(encoded.argmax(1)+1).cpu()):
            result.append(F.normalize(F.adaptive_avg_pool1d(value[:int(count)].T[None],16)[0].T,dim=-1))
        return torch.stack(result)
    from PIL import Image
    result=[];visual_cache={}
    with torch.inference_mode():
        for start in range(0,len(ids),64):
            group=ids[start:start+64];path=folder/f'{start:06d}.npy'
            if path.exists():new=np.load(path,allow_pickle=False)
            else:
                hashes=[c.digest(photos[rid]) for rid in group];unique={}
                for rid,h in zip(group,hashes):
                    if h not in visual_cache and h not in unique:
                        with Image.open(io.BytesIO(photos[rid])) as im:unique[h]=preprocess(im.convert('RGB').resize(size,Image.Resampling.BICUBIC))
                if unique:
                    raw=encoder.visual.trunk.forward_features(torch.stack(list(unique.values())).to(device))
                    grid=F.adaptive_avg_pool2d(raw,(4,4)).permute(0,2,3,1).reshape(len(raw),16,-1)
                    projected=encoder.visual.head(encoder.visual.trunk.head.fc(grid))
                    visual_cache.update(zip(unique,F.normalize(projected.float(),dim=-1).cpu()))
                image=torch.stack([visual_cache[h] for h in hashes]).half().to(device)
                values=[instruction[rid] for rid in group];word=tokens(values)
                long=[i for i,s in enumerate(values) if len(s.split())>45]
                if long:word[long,-4:]=tokens([' '.join(values[i].split()[32:]) for i in long])[:,-4:]
                word=word.half().to(device);query=torch.tensor(prior[start:start+len(group)],device=device)
                new=torch.stack([net(image,word,query) for net in models]).mean(0).cpu().numpy()
                tmp=path.with_suffix('.tmp')
                with tmp.open('wb') as f:np.save(f,new,allow_pickle=False)
                tmp.replace(path)
            assert new.shape==(len(group),8,3) and np.isfinite(new).all();result.extend(new)
            if start%512==0:print('Resumable test corrections',start,'/',len(ids),flush=True)
    mode,weight=report['policy']
    for i,rid in enumerate(ids):
        value=.375*(result[i]-old[i])*weight if mode=='replace' else weight*result[i]-.375*old[i]
        difference=np.pad(value,((1,0),(0,0)))*[2.7,2.7,2]
        a=anchors[rid];p=c.integrate(a)
        for axis in range(3):p[:,axis]+=np.interp(np.linspace(0,1,len(p)),np.linspace(0,1,9),difference[:,axis])
        indexed[rid]['actions']=c.decode(p,len(a)).tolist()
    assert set(indexed)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    for e in payload['episodes']:
        a=np.array(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45000001 and abs(a[:,2]).max()<=np.pi+1e-9
    with zipfile.ZipFile(source) as z:original={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    assert all(indexed[rid]['actions']==a for rid,a in original.items() if rid not in wanted)
    assert sha(source)==source_hash
    output=ROOT/'submission_contextual_spatial_grounding_experimental.zip';assert not output.exists(),'Output already exists; select a new filename.'
    tmp=output.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,allow_nan=False))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None and z.namelist()==['test.json']
    tmp.replace(output)
    c.atomic_json(output.with_suffix('.evidence.json'),dict(source_best=source.name,source_best_sha256=source_hash,source_reported_live_score=49.881207,validation=report,comparison_with_reported_v15_walking_mean=report['candidate']-V15_WALKING_MEAN,vehicles_preserved=6639,hidden_score=None,limitations='No per-episode V15 validation predictions remain, so its paired CI cannot be calculated. Public audit is reused. No hidden score guarantee.'))
    print('New separate experimental submission',output,flush=True)

if __name__=='__main__':main()
