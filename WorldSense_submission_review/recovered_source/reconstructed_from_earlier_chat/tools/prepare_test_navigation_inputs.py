"""Cache only test I0 and instruction features with camera-canvas normalization."""
import io,json,pickle,zipfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from transformers import BertConfig,BertModel
from tokenizers import Tokenizer
from safetensors.torch import load_file
from tools.prepare_mobileclip_navigation import ROOT,c
from tools.nomad_initial_encoder import create_encoder,encode_initial,preprocess_images
from tools.prepare_visual_navigation_adaptation import load_vision
from tools.navigation_image_inputs import initial_camera_view

def main():
    destination=ROOT/'.cache/test_navigation_inputs.npz'
    if destination.exists():
        with np.load(destination) as z:assert len(z['ids'])==15303
        print('Initial-image and full-instruction test inputs already cached',flush=True);return
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');photos={};instructions={}
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name);rid=p.parent.name
            if p.name=='0.jpg':photos[rid]=z.read(name)
            elif p.name=='traj_data.pkl':instructions[rid]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    ids=sorted(photos);assert set(ids)==set(instructions)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    assets=ROOT/'spatialforge_v16/assets';model=BertModel(BertConfig.from_json_file(str(assets/'language_config.json')));result=model.load_state_dict(load_file(str(assets/'language.safetensors')),strict=False);assert not [k for k in result.missing_keys if not k.startswith('pooler')];model.eval().requires_grad_(False).to(device)
    tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();tokens=[e.ids for e in tokenizer.encode_batch([instructions[rid] for rid in ids])];assert max(map(len,tokens))<=512;order=sorted(range(len(ids)),key=lambda i:len(tokens[i]));language=np.empty((len(ids),768),dtype='f2')
    with torch.inference_mode():
        for start in range(0,len(ids),128):
            ix=order[start:start+128];length=max(len(tokens[i]) for i in ix);raw=np.zeros((len(ix),length),dtype='i8')
            for j,i in enumerate(ix):raw[j,:len(tokens[i])]=tokens[i]
            word=torch.tensor(raw,device=device);mask=word!=0;hidden=model(input_ids=word,attention_mask=mask).last_hidden_state.float();count=mask.sum(1);full=(hidden*mask[:,:,None]).sum(1)/count[:,None];tail_mask=mask&(torch.arange(length,device=device)[None]>=count[:,None]-16);tail=(hidden*tail_mask[:,:,None]).sum(1)/tail_mask.sum(1)[:,None];language[ix]=torch.cat([F.normalize(full,dim=-1),F.normalize(tail,dim=-1)],1).cpu().numpy().astype('f2')
    del model
    nav=create_encoder(device);vision=load_vision().eval().requires_grad_(False).to(device);hashes=[c.digest(photos[rid]) for rid in ids];unique={}
    for rid,h in zip(ids,hashes):unique.setdefault(h,photos[rid])
    keys=list(unique);dino=[];navigation=[]
    with torch.inference_mode():
        for start in range(0,len(keys),64):
            group=keys[start:start+64];images=[]
            for h in group:
                with Image.open(io.BytesIO(unique[h])) as im:images.append(initial_camera_view(im)[0].copy())
            navigation.append(F.normalize(encode_initial(nav,preprocess_images(images).to(device)).float(),dim=-1).cpu().numpy().astype('f2'))
            x=np.stack([np.asarray(im.resize((112,112))) for im in images]).astype('f4')/255;x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4');raw=vision(torch.tensor(x,device=device).permute(0,3,1,2)).last_hidden_state[:,1:].reshape(-1,8,8,384);grid=raw.reshape(-1,4,2,4,2,384).mean((2,4)).flatten(1);dino.append(F.normalize(grid,dim=-1).cpu().numpy().astype('f2'))
            if start%512==0:print('Camera-normalized test image inputs',start,'/',len(keys),flush=True)
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    lexical=(pre['svd'].transform(pre['vectorizer'].transform(instructions[rid] for rid in ids))/pre['scale']).astype('f4');lookup={h:i for i,h in enumerate(keys)};temporary=destination.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,ids=np.array(ids),hashes=np.array(hashes),indices=np.array([lookup[h] for h in hashes]),unique_hashes=np.array(keys),navigation=np.concatenate(navigation),dino=np.concatenate(dino),language=language,lexical=lexical,max_instruction_tokens=max(map(len,tokens)))
    temporary.replace(destination);print('Test input features complete; no instruction truncation or future observations',flush=True)
if __name__=='__main__':main()
