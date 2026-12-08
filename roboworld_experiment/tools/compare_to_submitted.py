"""Compare episode trajectories against the submitted archive without requiring labels."""
import json,sys,zipfile
from pathlib import Path
import numpy as np

def load(path):
    path=Path(path)
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            return json.loads(z.read('test.json'))
    return json.loads(path.read_text())

candidate=load(sys.argv[1]);reference=load('/Users/anika/Downloads/submission_v116_cumulative_retained.zip')
a={r['episode_id']:np.asarray(r['actions'],dtype=float) for r in candidate['episodes']}
b={r['episode_id']:np.asarray(r['actions'],dtype=float) for r in reference['episodes']}
assert len(a)==len(candidate['episodes']) and len(b)==len(reference['episodes'])
common=sorted(a.keys()&b.keys());same=[k for k in common if np.array_equal(a[k],b[k])];lengths=[k for k in common if a[k].shape==b[k].shape]
valid=all(v.ndim==2 and v.shape[1]==3 and 1<=len(v)<=64 and np.isfinite(v).all() for v in a.values())
report={'candidate_episodes':len(a),'reference_episodes':len(b),'matching_episode_ids':len(common),'identical_trajectories':len(same),'same_action_count':len(lengths),'mean_absolute_action_difference_same_length':float(np.mean(np.concatenate([np.abs(a[k]-b[k]).ravel() for k in lengths]))) if lengths else None,'valid_finite_action_shapes':valid,'scope':'Trajectory comparison only. This does not establish competition score.'}
print(json.dumps(report,indent=2))
if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
