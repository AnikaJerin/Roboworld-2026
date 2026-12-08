"""Fit the recorded vehicle action critic against recovered training references."""
import torch
from tools.cumulative_routes import ROOT
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.vehicle_cumulative_inputs import training_inputs
from tools.probe_v109_vehicle_action_critic import add_geometry,fit_critic

torch.set_num_threads(2)
exp=Experiment()
fit=training_inputs(exp)
model=fit_critic(add_geometry(fit['x'],fit['base']),fit['base'],[r['actions'] for r in exp.rows],exp.hashes,ROOT/'checkpoints/retained_v109/full_model.pkl')
print('Vehicle action critic fitted',flush=True)
