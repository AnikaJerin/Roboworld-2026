"""Four DINOv2-Base visual blocks plus three contextual language blocks."""
import json
import numpy as np
from torch import nn
from tools.prepare_v67_highres_joint_prefix import FOLDER,load_base
from tools.probe_v65_joint_patch_routes import GroundedRoutes,main as run

class LateVision(nn.Module):
    def __init__(self,layers):super().__init__();self.layers=nn.ModuleList(layers)
    def forward(self,h):
        for layer in self.layers:
            h=layer(h);h=h[0] if isinstance(h,tuple) else h
        return h

class HighResRoutes(GroundedRoutes):
    def __init__(self,base):
        super().__init__(base);vision=load_base();self.visual=LateVision(list(vision.encoder.layer[-4:]));self.visual_norm=vision.layernorm;self.vision_project=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,192))
        for p in self.language.encoder.layer[-3].parameters():p.requires_grad_(True)
        self.inference_batch_size=32
        self.scope='Joint four DINOv2-Base blocks and three contextual MiniLM blocks with patch/word/waypoint attention; unpadded 224x140 camera and 161 visual tokens; full 86K instructions with no text truncation and actual-action continuous metric loss. Exact V63 initializer, image-disjoint checkpoint choice and historically reused common-parent public audit; hidden score unknown.'

def cache():
    state=json.loads((FOLDER/'prefix.json').read_text());assert len(state['complete'])==len(state['hashes']);assert state['shape'][1:]==[161,768]
    return np.load(FOLDER/'prefix.npy',mmap_mode='r'),{h:i for i,h in enumerate(state['hashes'])}

if __name__=='__main__':run(model_class=HighResRoutes,cache_function=cache,family='v67_highres_joint_routes',time_budget=1200.,visual_lr=1e-5,language_lr=5e-6,head_lr=5e-5,minimum_gain=2.,token_limit=160,batch_size=32)
