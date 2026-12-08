"""Single-I0, language-only adapter for the official compact navigation policy."""
import sys,argparse,hashlib,importlib,requests
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/OmniVLA/inference'))
from model_omnivla_edge import OmniVLA_edge

class TextEncoder(nn.Module):
    def __init__(self,source):
        super().__init__();self.token_embedding=source.token_embedding;self.positional_embedding=source.positional_embedding;self.transformer=source.transformer;self.ln_final=source.ln_final;self.text_projection=source.text_projection
    def forward(self,tokens):
        x=self.token_embedding(tokens)+self.positional_embedding
        x=self.transformer(x.permute(1,0,2)).permute(1,0,2);x=self.ln_final(x)
        return x[torch.arange(len(x),device=x.device),tokens.argmax(-1)]@self.text_projection

def create_policy(device):
    model=OmniVLA_edge(context_size=5,len_traj_pred=8,learn_angle=True,obs_encoder='efficientnet-b0',obs_encoding_size=1024,late_fusion=False,mha_num_attention_heads=4,mha_num_attention_layers=4,mha_ff_dim_factor=4)
    state=torch.load(ROOT/'.cache/model_weights/omnivla-edge.pth',map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False).to(device)

def create_models(device):
    import clip
    full,_=clip.load('ViT-B/32',device='cpu',jit=False,download_root=str(ROOT/'.cache/model_weights/clip_openai'))
    text=TextEncoder(full.float()).eval().requires_grad_(False).to(device);del full
    return create_policy(device),text

def preprocess(images,size):
    x=np.stack([np.asarray(im.convert('RGB').resize((size,size))) for im in images]).astype('f4')/255
    x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
    return torch.from_numpy(x).permute(0,3,1,2)

@torch.no_grad()
def observation_features(model,pixels):
    value=model.obs_encoder.extract_features(pixels);value=model.obs_encoder._avg_pooling(value).flatten(1);return model.compress_obs_enc(model.obs_encoder._dropout(value))

@torch.no_grad()
def encode_language_navigation(model,observations,large_pixels,text_features,check=False):
    language=model.compress_goal_enc_lan(model.film_model(large_pixels,text_features).flatten(1))
    b=len(language);context=observations[:,None].expand(-1,6,-1);tokens=torch.cat([context,language.new_zeros(b,3,1024),language[:,None]],1)
    ids=torch.full((b,),7,dtype=torch.long,device=language.device);mask=model.all_masks[7].to(language.device).expand(b,-1)
    value=model.decoder.sa_decoder(model.decoder.positional_encoding(tokens),src_key_padding_mask=mask)
    pooled=(value*model.avg_pool_mask[7].to(language.device)[None,:,None]).mean(1)
    latent=torch.cat([pooled,ids[:,None]],1)
    for layer in model.decoder.output_layers:latent=F.relu(layer(latent))
    action=model.action_predictor(latent).reshape(b,8,4);action=torch.cat([action[:,:,:2].cumsum(1),F.normalize(action[:,:,2:],dim=-1)],-1);distance=model.dist_predictor(latent)
    if check:
        direct=model.decoder(tokens,mask,model.avg_pool_mask.to(language.device),ids);error=float((direct-latent).abs().max());assert error<2e-4,error
        noisy=tokens.clone();noisy[:,6:9]=torch.randn_like(noisy[:,6:9])*10
        changed=model.decoder(noisy,mask,model.avg_pool_mask.to(language.device),ids);goal_error=float((changed-direct).abs().max());assert goal_error<2e-4,goal_error
        print('Language-only adapter verified',dict(decoder_replay_error=error,unavailable_goal_invariance_error=goal_error),flush=True)
    return torch.cat([language,pooled,latent,action.flatten(1),distance],1),action,distance

def main():
    import clip
    parser=argparse.ArgumentParser();parser.add_argument('--fetch-text',action='store_true');parser.add_argument('--verify-policy',action='store_true');args=parser.parse_args()
    if args.verify_policy:
        import time
        torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model=create_policy(device)
        pixels=torch.randn(16,3,96,96,device=device);large=torch.randn(16,3,224,224,device=device);words=torch.randn(16,512,device=device)
        started=time.monotonic();obs=observation_features(model,pixels);value,_,_=encode_language_navigation(model,obs,large,words,check=True)
        assert value.shape==(16,2113) and torch.isfinite(value).all();print('Policy first-batch seconds',time.monotonic()-started,'feature shape',tuple(value.shape),flush=True)
        started=time.monotonic();value,_,_=encode_language_navigation(model,obs,large,words);value.cpu();print('Policy warmed language batch seconds',time.monotonic()-started,flush=True);return
    if args.fetch_text:
        url=importlib.import_module('clip.clip')._MODELS['ViT-B/32'];folder=ROOT/'.cache/model_weights/clip_openai';folder.mkdir(exist_ok=True);destination=folder/'ViT-B-32.pt';expected=url.split('/')[-2]
        if not destination.exists():
            temporary=destination.with_suffix('.download');total=0
            with requests.get(url,stream=True,timeout=(30,60)) as response:
                response.raise_for_status()
                with temporary.open('wb') as f:
                    for chunk in response.iter_content(4*1024*1024):
                        f.write(chunk);total+=len(chunk)
                        if total%(40*1024*1024)<4*1024*1024:print('Official CLIP download MB',round(total/1e6,1),flush=True)
            assert hashlib.sha256(temporary.read_bytes()).hexdigest()==expected;temporary.replace(destination)
        assert hashlib.sha256(destination.read_bytes()).hexdigest()==expected
        print('Official CLIP text weights cached and SHA verified',flush=True);return
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model,text=create_models(device);print('Compact navigation policy loaded',device,flush=True)
if __name__=='__main__':main()
