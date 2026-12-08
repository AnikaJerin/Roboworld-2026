"""Apply the fitted image router to test features extracted from official inputs."""
import pickle
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT
with (ROOT/'.cache/v38_visual_routing.pkl').open('rb') as f:model=pickle.load(f)['model']
with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:
 ids=z['ids'].tolist();features=z['dino'][z['indices']].astype('f4')
features/=np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-8)
prob=model.predict_proba(features*10)[:,1]
np.savez_compressed(ROOT/'.cache/v38_test_routing.npz',ids=np.asarray(ids),probability=prob)
print('Image router completed',len(ids),'episodes',flush=True)
