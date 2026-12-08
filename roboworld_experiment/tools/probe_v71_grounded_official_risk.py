"""High-resolution joint grounding with official turn-order/location training."""
import torch
from torch import nn
from tools.probe_v67_highres_joint_routes import HighResRoutes,cache
from tools.probe_v65_joint_patch_routes import main as run
from tools.prepare_mobileclip_navigation import ROOT

class TaskGroundedRoutes(HighResRoutes):
    def __init__(self,base):
        super().__init__(base);self.auxiliary_head=nn.Sequential(nn.Linear(1152,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,10));self.visual_norm.register_forward_hook(self.capture_visual);self.language.register_forward_hook(self.capture_language)
        self.scope='High-resolution DINOv2-Base four-block and MiniLM three-block adaptation with full instructions; verified official movement/ordered spatial-turn loss and explicit seven-plan/three-stopping-regime perception supervision. Auxiliary labels use training actions only; input-only route generation retains exact V63 initializer. Twenty-four-point Frechet approximation and historically reused common-parent audit remain; hidden score unknown.'
    def capture_visual(self,module,args,output):self.current_visual=output[:,0]
    def capture_language(self,module,args,output):self.current_language=output.last_hidden_state[:,0]
    def forward(self,*args):
        p,l=super().forward(*args);self.auxiliary_logits=self.auxiliary_head(torch.cat([self.current_visual,self.current_language],1));return p,l

if __name__=='__main__':run(model_class=TaskGroundedRoutes,cache_function=cache,family='v71_grounded_official_risk',time_budget=900.,visual_lr=1e-5,language_lr=5e-6,head_lr=5e-5,minimum_gain=2.,token_limit=160,batch_size=32,exact_heading=True,auxiliary_weight=.05,warm_path=ROOT/'.cache/v67_highres_joint_routes.pt',eval_interval=8192)
