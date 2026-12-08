"""Derive the recorded instruction-gate route split from official test inputs."""
import io,pickle,zipfile
from pathlib import Path
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c

with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage=pickle.load(f)
with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
    rows=[(Path(n).parent.name,c.RestrictedNumpy(io.BytesIO(z.read(n))).load()['instruction'].strip()) for n in z.namelist() if Path(n).name=='traj_data.pkl']
rows.sort();assert len(rows)==15303
p=stage['bundle']['gate'].predict_proba(stage['bundle']['gate_vectorizer'].transform(s for _,s in rows))[:,1]
ids=[rid for (rid,_),value in zip(rows,p) if value<.5]
np.savez_compressed(ROOT/'.cache/test_walking_ids.npz',ids=np.asarray(ids))
print('Instruction gate walking episodes',len(ids),flush=True)
