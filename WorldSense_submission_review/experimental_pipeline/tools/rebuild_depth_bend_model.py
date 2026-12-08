"""Fit the recorded depth-aware bend correction using recovered references."""
import pickle
import numpy as np
import torch
from tools.cumulative_routes import ROOT
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.vehicle_cumulative_inputs import training_inputs
from tools.probe_v110_depth_vehicle import augment,fit_bend
from tools.extract_v110_depth_features import folder

torch.set_num_threads(2)
exp=Experiment();training=training_inputs(exp)
reference=folder(504,camera=False)
depth=np.stack([np.load(reference/(h+'.npz'))['vector'] for h in exp.hashes])
x=augment(training['x'],training['base'],depth)
with (ROOT/'checkpoints/confirmed_v93/full_models.pkl').open('rb') as f:old=pickle.load(f)
control=dict(model=old['regressors']['bend'],calibration_error=old['calibration']['bend']['error'],quantile=old['calibration']['bend']['quantile'])
model=fit_bend(x,training['base'],[r['actions'] for r in exp.rows],exp.hashes,control)
p=ROOT/'checkpoints/retained_v110/full_bend.pkl'
with p.open('wb') as f:pickle.dump(model,f)
print('Depth bend model fitted:',model['source'],model['quality'],flush=True)
