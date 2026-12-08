"""Restore the vehicle-query image features using the recorded three encoders."""
import hashlib,json,zipfile
from pathlib import Path
from tools.export_v40_visual_routing_refit import ROOT,recover_features

import numpy as np
with np.load(ROOT/'.cache/test_walking_ids.npz') as z:initial=set(z['ids'].tolist())
with np.load(ROOT/'.cache/v38_test_routing.npz') as z:prob=dict(zip(z['ids'].tolist(),z['probability']))
walking={rid for rid in initial if prob[rid]<.99}
photos={}
with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
    for name in z.namelist():
        p=Path(name);rid=p.parent.name
        if p.name=='0.jpg' and rid not in walking:
            photos[rid]=z.read(name)
ids=sorted(photos);assert len(ids)==6815
hashes={rid:hashlib.sha256(blob).hexdigest() for rid,blob in photos.items()}
model=ROOT/'.cache/vehicle_visual_kernel_auto.pkl'
folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256(model.read_bytes()).hexdigest()
folder.mkdir(parents=True,exist_ok=True)
recover_features(ids,photos,hashes,folder)
assert all((folder/(hashes[rid]+'.npy')).is_file() for rid in ids)
print('Vehicle-query pictures complete:',len(ids),'episodes',len(set(hashes.values())),'images',flush=True)
