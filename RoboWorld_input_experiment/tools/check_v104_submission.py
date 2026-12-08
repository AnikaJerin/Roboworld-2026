"""Independent format, source integrity, retention and score-accounting checks."""
import hashlib,json,math,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==['test.json'] and z.testzip() is None
        payload=json.loads(z.read('test.json'))
    rows={r['episode_id']:r['actions'] for r in payload['episodes']}
    assert payload['split']=='test' and len(rows)==len(payload['episodes'])==15303
    assert set(rows)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    return rows

def main():
    source=ROOT/'submission_v93_cumulative_improved.zip';output=ROOT/'submission_v104_cumulative_improved.zip'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='5eb78b54220972afe1f36797b627898684d7bd09f3a6d15ae1cbc325e0bbaa2b'
    old=read(source);new=read(output);report=json.loads(output.with_suffix('.evidence.json').read_text());updates=json.loads((ROOT/'.cache/cumulative_v70/v104_vehicle_updates.json').read_text());walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids'])
    assert len(walking)==8488 and all(old[rid]==new[rid] for rid in walking)
    assert set(updates['updates'])==set(old)-walking and all(new[rid]==a for rid,a in updates['updates'].items())
    assert updates['model_sha256']==hashlib.sha256((ROOT/'checkpoints/candidate_v104/vehicle_models.pkl').read_bytes()).hexdigest()
    changed=[rid for rid in new if new[rid]!=old[rid]];assert changed and not set(changed)&walking
    maxstep=maxyaw=0.
    for rid,actions in new.items():
        a=np.asarray(actions,dtype=float);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all(),rid
        maxstep=max(maxstep,float(np.linalg.norm(a[:,:2],axis=1).max()));maxyaw=max(maxyaw,float(abs(a[:,2]).max()))
    assert maxstep<=2.45+1e-9 and maxyaw<=math.pi+1e-9
    assert report['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert report['output_sha256']==hashlib.sha256(output.read_bytes()).hexdigest()
    assert report['confirmed_base_score']==55.145586 and report['target_overall']==57.145586
    assert len(changed)==report['vehicle_changed'] and report['walking_changed']==0 and report['hidden_score'] is None and not report['target_two_overall_points_established']
    gain=sum(s['additional_vehicle_gain'] for s in report['retained_vehicle_stages']);assert all(s['accepted'] for s in report['retained_vehicle_stages'])
    assert abs(gain-report['vehicle_audit']['additional_gain'])<1e-9
    assert abs(gain*6815/15303-report['overall_reweighted_public_gain'])<1e-12
    progress=json.loads((ROOT/'reports/current_navigation_progress.json').read_text());assert progress['best_confirmed_live']==55.145586 and progress['best_confirmed_submission']==source.name and progress['latest_candidate_live_score'] is None
    result=dict(passed=True,episodes=len(new),walking_exactly_preserved=len(walking),vehicle_changed=len(changed),max_planar_step=maxstep,max_abs_yaw=maxyaw,source_unchanged=True,output_sha256=report['output_sha256'],additional_vehicle_public_gain=gain,overall_reweighted_public_gain=report['overall_reweighted_public_gain'],overall_reweighted_vehicle_ci95=report['overall_reweighted_vehicle_ci95'],hidden_score=None,target_two_overall_points_established=False)
    (ROOT/'reports/v104_submission_independent_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
