"""Independent artifact and cumulative-retention check for exported V93."""
import hashlib,json,math,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(name):
    with zipfile.ZipFile(ROOT/name) as z:
        assert z.namelist()==['test.json'] and z.testzip() is None
        raw=z.read('test.json');payload=json.loads(raw)
    assert payload['split']=='test' and len(payload['episodes'])==15303
    rows={r['episode_id']:r['actions'] for r in payload['episodes']}
    assert len(rows)==15303 and set(rows)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    return rows

def main():
    source=ROOT/'submission_v90_posterior_experimental.zip'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='739f4624cb51c09dab146b93dec7048229dead86781085a24ec7db8268445e8a'
    old=read(source.name);name='submission_v93_cumulative_improved.zip';new=read(name)
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids'])
    assert len(walking)==8488 and all(new[rid]==old[rid] for rid in walking)
    changed=[rid for rid in new if new[rid]!=old[rid]];assert changed and not set(changed)&walking
    maxstep=0.;maxyaw=0.
    for rid,actions in new.items():
        a=np.asarray(actions,dtype=float)
        assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all(),rid
        maxstep=max(maxstep,float(np.linalg.norm(a[:,:2],axis=1).max()));maxyaw=max(maxyaw,float(abs(a[:,2]).max()))
    assert maxstep<=2.45+1e-9 and maxyaw<=math.pi+1e-9
    evidence=json.loads((ROOT/name).with_suffix('.evidence.json').read_text())
    assert evidence['output_sha256']==hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    assert evidence['vehicle_changed']==len(changed) and evidence['walking_preserved']==8488 and evidence['hidden_score'] is None
    audit=evidence['measurement'];stages=audit['retained_stages']
    assert len(stages)==3 and all(s['report']['accepted'] for s in stages)
    assert all(s['report'].get('weight',s['report'].get('strength'))==.5 for s in stages)
    assert abs(stages[0]['additional_vehicle_audit_gain']-.2951727899304418)<1e-12
    assert abs(sum(s['additional_vehicle_audit_gain'] for s in stages)-audit['combined_vehicle_audit_gain'])<1e-10
    assert abs((audit['v93']-audit['baseline_v90'])-audit['combined_vehicle_audit_gain'])<1e-10
    result=dict(passed=True,episodes=len(new),walking_exactly_preserved=len(walking),vehicle_changed=len(changed),max_planar_step=maxstep,max_abs_yaw=maxyaw,
                sha256=evidence['output_sha256'],source_replay_max_error=evidence['v90_replay_error'],combined_vehicle_audit_gain=audit['combined_vehicle_audit_gain'],hidden_score=None)
    (ROOT/'reports/v93_submission_independent_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
