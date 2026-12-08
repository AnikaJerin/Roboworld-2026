"""Build walking training inputs from the recovered re-encoded bootstrap images."""
import io,json,pickle,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import BertConfig,BertModel
from tokenizers import Tokenizer
from safetensors.torch import load_file
from tools.nomad_initial_encoder import create_encoder,encode_initial,preprocess_images
from tools.navigation_image_inputs import initial_camera_view

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'.cache/bootstrap_walking_features'
DEST.mkdir(parents=True,exist_ok=True)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');start=time.monotonic()
    with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:
        data=json.loads(z.read('records.json'));rows=data['rows'];hashes=[r['image_sha'] for r in rows];keys=list(dict.fromkeys(hashes));nav_folder=DEST/'navigation';nav_folder.mkdir(exist_ok=True)
        model=create_encoder(device)
        for begin in range(0,len(keys),64):
            group=keys[begin:begin+64];path=nav_folder/f'{begin:06d}.npz'
            if path.exists():continue
            images=[]
            for h in group:
                with Image.open(io.BytesIO(z.read('images/'+h+'.jpg'))) as im:images.append(initial_camera_view(im)[0].copy())
            with torch.inference_mode(): values=F.normalize(encode_initial(model,preprocess_images(images).to(device)).float(),dim=-1).cpu().numpy().astype('f2')
            np.savez_compressed(path,hashes=np.asarray(group),vectors=values)
            if begin%2048==0:print('Bootstrap navigation images',begin,'/',len(keys),'seconds',round(time.monotonic()-start),flush=True)
        del model
    language_path=DEST/'language.npy'
    if not language_path.exists():
        assets=ROOT/'spatialforge_v16/assets';model=BertModel(BertConfig.from_json_file(str(assets/'language_config.json')))
        result=model.load_state_dict(load_file(str(assets/'language.safetensors')),strict=False);assert not [k for k in result.missing_keys if not k.startswith('pooler')]
        model.eval().requires_grad_(False).to(device);tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();tokens=[v.ids for v in tokenizer.encode_batch([r['instruction'] for r in rows])];order=sorted(range(len(rows)),key=lambda i:len(tokens[i]));language=np.empty((len(rows),768),dtype='f2')
        with torch.inference_mode():
            for begin in range(0,len(order),128):
                ix=order[begin:begin+128];length=max(len(tokens[i]) for i in ix);raw=np.zeros((len(ix),length),dtype='i8')
                for j,i in enumerate(ix):raw[j,:len(tokens[i])]=tokens[i]
                word=torch.tensor(raw,device=device);mask=word!=0;hidden=model(input_ids=word,attention_mask=mask).last_hidden_state.float();count=mask.sum(1);full=(hidden*mask[:,:,None]).sum(1)/count[:,None];tail_mask=mask&(torch.arange(length,device=device)[None]>=count[:,None]-16);tail=(hidden*tail_mask[:,:,None]).sum(1)/tail_mask.sum(1)[:,None];language[ix]=torch.cat([F.normalize(full,dim=-1),F.normalize(tail,dim=-1)],1).cpu().numpy().astype('f2')
                if begin%8192==0:print('Bootstrap instruction features',begin,'/',len(order),flush=True)
        np.save(language_path,language)
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    lexical=(pre['svd'].transform(pre['vectorizer'].transform(r['instruction'] for r in rows))/pre['scale']).astype('f4');np.save(DEST/'lexical.npy',lexical)
    (DEST/'manifest.json').write_text(json.dumps({'ids':[r['id'] for r in rows],'hashes':hashes,'training_count':data['ntrain'],'source':'Recovered bootstrap; images were re-encoded, not original JPEG bytes.'}))
    print('Bootstrap base features saved',len(rows),flush=True)

if __name__=='__main__':main()
