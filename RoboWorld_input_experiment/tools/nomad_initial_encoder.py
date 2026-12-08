"""Official navigation-pretrained encoder adapted to the one-initial-image interface."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/visualnav-transformer/train'))
from vint_train.models.nomad.nomad_vint import NoMaD_ViNT

def create_encoder(device):
    encoder=NoMaD_ViNT(context_size=3,obs_encoding_size=256,mha_num_attention_heads=4,mha_num_attention_layers=4,mha_ff_dim_factor=4)
    state=torch.load(ROOT/'.cache/model_weights/nomad.pth',map_location='cpu',weights_only=True)
    assert isinstance(state,dict) and state,'Unexpected pretrained checkpoint format'
    if all(k.startswith('module.') for k in state):state={k[7:]:v for k,v in state.items()}
    weights={k[len('vision_encoder.'):]:v for k,v in state.items() if k.startswith('vision_encoder.')}
    assert weights,'Checkpoint does not contain the official vision encoder'
    encoder.load_state_dict(weights,strict=True)
    return encoder.eval().requires_grad_(False).to(device)

def encode_initial(encoder,pixels):
    # Identical I0 copies replace unavailable history; the real goal image is masked.
    value=encoder.obs_encoder.extract_features(pixels)
    value=encoder.obs_encoder._avg_pooling(value).flatten(1)
    value=encoder.obs_encoder._dropout(value)
    value=encoder.compress_obs_enc(value)
    context=value[:,None].expand(-1,encoder.context_size+1,-1)
    tokens=torch.cat([context,value.new_zeros(len(value),1,encoder.goal_encoding_size)],1)
    tokens=encoder.positional_encoding(tokens)
    mask=encoder.goal_mask.to(pixels.device).expand(len(value),-1)
    tokens=encoder.sa_encoder(tokens,src_key_padding_mask=mask)
    return (tokens*encoder.avg_pool_mask[1].to(pixels.device)[None,:,None]).mean(1)

def preprocess_images(images):
    x=np.stack([np.asarray(image.convert('RGB').resize((96,96))) for image in images]).astype('f4')/255
    x=(x-np.array([.485,.456,.406],dtype='f4'))/np.array([.229,.224,.225],dtype='f4')
    return torch.from_numpy(x).permute(0,3,1,2)

def validate_single_frame_adapter(encoder,device):
    torch.manual_seed(314);pixels=torch.randn(2,3,96,96,device=device)
    with torch.inference_mode():
        direct=encoder(pixels.repeat(1,4,1,1),torch.zeros_like(pixels),torch.ones(2,dtype=torch.long,device=device))
        adapted=encode_initial(encoder,pixels)
        another_goal=encoder(pixels.repeat(1,4,1,1),torch.randn_like(pixels),torch.ones(2,dtype=torch.long,device=device))
    error=float((direct-adapted).abs().max());goal_error=float((direct-another_goal).abs().max())
    assert error<2e-4 and goal_error<2e-4,(error,goal_error)
    return dict(single_frame_replay_max_error=error,masked_goal_invariance_max_error=goal_error,inputs='Only I0, repeated as temporal context; no goal or future image')
