"""Jointly adapt spatial vision and language while preserving the V70 initializer."""
from tools.probe_v65_joint_patch_routes import main, ROOT

if __name__=='__main__':
    main(family='v79_cumulative_grounding',time_budget=720.,visual_lr=5e-6,
         language_lr=1e-6,head_lr=2e-5,token_limit=160,batch_size=64,
         exact_heading=True,eval_interval=8192,
         initializer=ROOT/'checkpoints/confirmed_v70/model.pt',
         incumbent_public=ROOT/'.cache/v70_exact_heading_routes_public.npz',
         incumbent_tuning=43.57820292074755)
