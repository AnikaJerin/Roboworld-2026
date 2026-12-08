"""Export only retained increments from confirmed V93, with overall-weighted evidence."""
import hashlib,json,pickle,zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import c,interval

SOURCE='submission_v93_cumulative_improved.zip'
SOURCE_SHA='5eb78b54220972afe1f36797b627898684d7bd09f3a6d15ae1cbc325e0bbaa2b'
OUTPUT='submission_v104_cumulative_improved.zip'

def load(path):
    with path.open('rb') as f:return pickle.load(f)


def main():
    source=ROOT/SOURCE;assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCE_SHA
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    old={r['episode_id']:r['actions'] for r in payload['episodes']};vehicle=json.loads((CACHE/'v104_vehicle_updates.json').read_text());assert vehicle['source_sha256']==SOURCE_SHA
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);assert len(walking)==8488 and set(vehicle['updates'])==set(old)-walking
    updates=dict(vehicle['updates']);walking_stages=[]
    for family in ['v99_walking_mixture','v100_walking_spatial_correction','v101_spatial_adapter','v103_indomain_walking_posterior','v105_full_walking_critic','v106_expanded_walking_critic','v107_held_walking_critic']:
        path=ROOT/'reports'/(family+'.json');assert path.exists(),path
    # The expanded full-data critic is the only still-eligible walking update. Earlier
    # walking probes all failed their acceptance gates and cannot be stacked.
    assert not json.loads((ROOT/'reports/v105_full_walking_critic.json').read_text())['accepted']
    assert not json.loads((ROOT/'reports/v107_held_walking_critic.json').read_text())['accepted']
    critic=json.loads((ROOT/'reports/v106_expanded_walking_critic.json').read_text());critic_export=CACHE/'v106_walking_updates.json'
    if critic['accepted']:
        assert critic_export.exists(),'Export accepted critic predictions before combining'
        part=json.loads(critic_export.read_text());assert part['source_sha256']==SOURCE_SHA and set(part['updates'])==walking
        updates.update(part['updates']);walking_stages.append(dict(name='expanded full-data route critic',report=critic))
    # Directly audit the combined retained vehicle policy against V93 on the
    # identical cohort, rather than adding separate-parent point estimates.
    dev=load(CACHE/'vehicle_development.pkl');base=load(CACHE/'v96_weighted_bend.pkl')['public_actions'];candidate=load(CACHE/'v98_cumulative_reference_features.pkl')['public_actions'];ai=np.flatnonzero(dev['audit'])
    with ProcessPoolExecutor(max_workers=2) as pool:
        before=np.array(list(pool.map(official,[(base[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(candidate[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;vehicle_gain=float(delta.mean());ci=interval(delta,dev['groups'][dev['audit']]);assert abs(vehicle_gain-sum(s['additional_vehicle_gain'] for s in vehicle['stages']))<1e-9 and ci[0]>0
    walking_gain=critic['additional_walking_gain'] if critic['accepted'] else 0.;vw=6815/15303;ww=8488/15303;overall_gain=vw*vehicle_gain+ww*walking_gain
    changed_vehicle=changed_walking=0;maxstep=maxyaw=0.
    for row in payload['episodes']:
        rid=row['episode_id']
        if rid in updates:row['actions']=updates[rid]
        if rid in walking:changed_walking+=row['actions']!=old[rid]
        else:changed_vehicle+=row['actions']!=old[rid]
        a=np.asarray(row['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        maxstep=max(maxstep,float(np.linalg.norm(a[:,:2],axis=1).max()));maxyaw=max(maxyaw,float(abs(a[:,2]).max()))
    assert maxstep<=2.45+1e-9 and maxyaw<=np.pi+1e-9
    assert len(payload['episodes'])==15303 and len({r['episode_id'] for r in payload['episodes']})==15303 and payload['split']=='test'
    assert {r['episode_id'] for r in payload['episodes']}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    if not critic['accepted']:assert changed_walking==0 and all(old[rid]==next(r['actions'] for r in payload['episodes'] if r['episode_id']==rid) for rid in sorted(walking)[:8])
    output=ROOT/OUTPUT;assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    previous_vehicle_gain=1.0440348058946167;prior_live_gain=.307896
    report=dict(source=SOURCE,source_sha256=SOURCE_SHA,confirmed_base_score=55.145586,confirmed_base_submission_id=1074088,target_overall=57.145586,
                output=OUTPUT,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),vehicle_changed=changed_vehicle,walking_changed=changed_walking,max_planar_step=maxstep,max_abs_yaw=maxyaw,
                retained_vehicle_stages=vehicle['stages'],retained_walking_stages=walking_stages,
                vehicle_audit=dict(baseline=float(before.mean()),candidate=float(after.mean()),additional_gain=vehicle_gain,ci95=ci,episodes=len(ai)),
                overall_reweighted_public_gain=overall_gain,weighting=dict(vehicle=vw,walking=ww),additional_walking_audit_gain=walking_gain,
                overall_reweighted_vehicle_ci95=[float(bound)*vw for bound in ci],
                previous_transfer=dict(vehicle_audit_gain=previous_vehicle_gain,reweighted_overall_gain=vw*previous_vehicle_gain,confirmed_overall_gain=prior_live_gain,transfer_ratio=prior_live_gain/(vw*previous_vehicle_gain)),
                diagnostic_only_transfer_adjusted_gain=overall_gain*prior_live_gain/(vw*previous_vehicle_gain),
                target_two_overall_points_established=False,hidden_score=None,hidden_gain=None,
                limitation='Public audits have been repeatedly reused; sector-specific gains are reweighted to the test composition and are not leaderboard gains. Prior confirmed transfer was weaker. Full-data training and reference-bank probes were rejected when validation failed. Only accepted sequential vehicle stages and any independently accepted walking stage are exported. A +2.0 hidden gain is not established.')
    output.with_suffix('.evidence.json').write_text(json.dumps(report,indent=2));(ROOT/'reports/v104_cumulative_validation.json').write_text(json.dumps(report,indent=2))
    (ROOT/'checkpoints/candidate_v104/retained.json').write_text(json.dumps(report,indent=2))
    progress=json.loads((ROOT/'reports/current_navigation_progress.json').read_text());progress.update(status='v104_ready_for_leaderboard',active_jobs={},latest_candidate=OUTPUT,latest_candidate_sha256=report['output_sha256'],latest_candidate_live_score=None,next='Keep confirmed V93; evaluate V104 as an incremental candidate. Merge any accepted Colab walking output with the latest retained vehicle updates.',latest_candidate_reweighted_public_gain=overall_gain)
    (ROOT/'reports/current_navigation_progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps({k:report[k] for k in ['output','vehicle_changed','walking_changed','overall_reweighted_public_gain','hidden_score','target_two_overall_points_established']},indent=2))

if __name__=='__main__':main()
