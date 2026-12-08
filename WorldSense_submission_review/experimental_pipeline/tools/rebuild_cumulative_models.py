"""Refit the recorded cumulative vehicle controller from its recovered inputs."""
import json,shutil,time
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.export_v93_cumulative_improved import PROTECTED,training
import torch

torch.set_num_threads(3)
start=time.monotonic()
PROTECTED.mkdir(parents=True,exist_ok=True)
experiment=Experiment()
print('Cumulative model input rows:',len(experiment.rows),flush=True)
model=training(experiment)
output=PROTECTED.parent/'confirmed_v93'
output.mkdir(parents=True,exist_ok=True)
shutil.copy2(PROTECTED/'full_models.pkl',output/'full_models.pkl')
print('Cumulative controller fitted; seconds',round(time.monotonic()-start),flush=True)
print('Controller:',model['controller']['name'],model['controller']['threshold'],flush=True)
