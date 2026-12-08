"""Full contextual word features for a bounded visual-grounding pilot."""
import numpy as np
import torch
from transformers import BertConfig,BertModel
from tokenizers import Tokenizer
from safetensors.torch import load_file
from tools.prepare_mobileclip_navigation import ROOT,selected_rows

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(4096);rows=train+public;assets=ROOT/'spatialforge_v16/assets';model=BertModel(BertConfig.from_json_file(str(assets/'language_config.json')));r=model.load_state_dict(load_file(str(assets/'language.safetensors')),strict=False);assert not [k for k in r.missing_keys if not k.startswith('pooler')];model.eval().requires_grad_(False).to(device);tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();tokens=[e.ids for e in tokenizer.encode_batch([r['instruction'] for r in rows])];tokens=[t if len(t)<=96 else t[:48]+t[-48:] for t in tokens];mask=np.zeros((len(rows),96),dtype=bool);values=np.empty((len(rows),96,384),dtype='f2')
    with torch.no_grad():
        for begin in range(0,len(rows),64):
            end=min(begin+64,len(rows));word=np.zeros((end-begin,96),dtype='i8')
            for j,t in enumerate(tokens[begin:end]):word[j,:len(t)]=t
            attention=word!=0;mask[begin:end]=attention;v=model(input_ids=torch.tensor(word,device=device),attention_mask=torch.tensor(attention,device=device)).last_hidden_state;values[begin:end]=v.cpu().numpy().astype('f2')
            if begin%2048==0:print('Contextual grounding words',begin,'/',len(rows),flush=True)
    np.savez_compressed(ROOT/'.cache/v55_word_context.npz',ids=[r['id'] for r in rows],tokens=values,mask=mask);print('Contextual word pilot inputs complete',flush=True)

if __name__=='__main__':main()
