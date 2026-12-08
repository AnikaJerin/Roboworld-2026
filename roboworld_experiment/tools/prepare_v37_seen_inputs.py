"""Complete additional released walking inputs without altering older caches."""
import io,json,pickle,zipfile,time
import numpy as np
import torch
from torch.nn import functional as F
from transformers import BertConfig,BertModel
from tokenizers import Tokenizer
from safetensors.torch import load_file
from PIL import Image
from tools.prepare_mobileclip_navigation import ROOT,c
from tools.nomad_initial_encoder import create_encoder,encode_initial,preprocess_images

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen');ids=[r['id'] for r in rows];started=time.monotonic()
    with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:mapping=dict(zip(z['ids'].tolist(),z['hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    model=create_encoder(device);pending={}
    def flush():
        if not pending:return
        with torch.inference_mode():v=F.normalize(encode_initial(model,preprocess_images(list(pending.values())).to(device)).float(),dim=-1).cpu().numpy().astype('f2')
        nav.update(zip(pending,v));pending.clear()
    for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts/val_seen').glob('*.zip')):
        with zipfile.ZipFile(path) as z:
            for part in json.loads(z.read('_manifest.json'))['parts']:
                if part['name']!='0.jpg':continue
                h=part['sha256']
                if h in nav or h in pending:continue
                with Image.open(io.BytesIO(z.read(part['key']))) as im:pending[h]=im.convert('RGB').copy()
                if len(pending)==64:flush()
    flush();del model
    navigation=np.stack([nav[mapping[rid]] for rid in ids]);print('Complete seen navigation features',navigation.shape,'seconds',round(time.monotonic()-started),flush=True)
    with np.load(ROOT/'.cache/navigation_contextual_text.npz') as z:language=dict(zip(z['ids'].tolist(),z['vectors']))
    assets=ROOT/'spatialforge_v16/assets';model=BertModel(BertConfig.from_json_file(str(assets/'language_config.json')));result=model.load_state_dict(load_file(str(assets/'language.safetensors')),strict=False);assert not [k for k in result.missing_keys if not k.startswith('pooler')];model.eval().requires_grad_(False).to(device)
    tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();missing=[r for r in rows if r['id'] not in language];tokens=[e.ids for e in tokenizer.encode_batch([r['instruction'] for r in missing])];assert max(map(len,tokens))<=512;order=sorted(range(len(missing)),key=lambda i:len(tokens[i]))
    with torch.inference_mode():
        for start in range(0,len(order),128):
            ix=order[start:start+128];length=max(len(tokens[i]) for i in ix);raw=np.zeros((len(ix),length),dtype='i8')
            for j,i in enumerate(ix):raw[j,:len(tokens[i])]=tokens[i]
            word=torch.tensor(raw,device=device);mask=word!=0;hidden=model(input_ids=word,attention_mask=mask).last_hidden_state.float();count=mask.sum(1);full=(hidden*mask[:,:,None]).sum(1)/count[:,None];tail_mask=mask&(torch.arange(length,device=device)[None]>=count[:,None]-16);tail=(hidden*tail_mask[:,:,None]).sum(1)/tail_mask.sum(1)[:,None];value=torch.cat([F.normalize(full,dim=-1),F.normalize(tail,dim=-1)],1).cpu().numpy().astype('f2');language.update((missing[i]['id'],v) for i,v in zip(ix,value))
    language=np.stack([language[rid] for rid in ids]);del model
    with (ROOT/'spatialforge_v15/assets/preprocessing.pkl').open('rb') as f:pre=pickle.load(f)
    lexical=(pre['svd'].transform(pre['vectorizer'].transform(r['instruction'] for r in rows))/pre['scale']).astype('f4')
    np.savez_compressed(ROOT/'.cache/v37_all_seen_base.npz',ids=ids,hashes=[mapping[rid] for rid in ids],navigation=navigation,language=language,lexical=lexical);print('Complete seen base features saved','seconds',round(time.monotonic()-started),flush=True)

if __name__=='__main__':main()
