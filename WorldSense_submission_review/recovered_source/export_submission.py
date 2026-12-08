"""Freeze all accepted cumulative increments and independently verify the ZIP."""
import hashlib,json,pickle,zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import interval


def load(path):
    with path.open('rb') as f:return pickle.load(f)


def main():
    source=ROOT/'submission_v104_cumulative_improved.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='46b00e2944f2c2ff74389975cf2091788cb513e9cebda3b62ad2e66202d3c258';p109=CACHE/'v109_vehicle_updates.json';p110=CACHE/'v110_vehicle_updates.json';a=json.loads(p109.read_text());b=json.loads(p110.read_text());assert a['source_sha256']==sha and b['parent_updates_sha256']==hashlib.sha256(p109.read_bytes()).hexdigest();assert b['source_v104_sha256']==sha
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids'])
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    old={r['episode_id']:r['actions'] for r in payload['episodes']};assert set(b['updates'])==set(old)-walking and len(walking)==8488
    gpu=json.loads((ROOT/'reports/v115_mps_grounding.json').read_text());updates=dict(b['updates'])
    if gpu['accepted']:
        wp=json.loads((CACHE/'v115_walking_updates.json').read_text());assert wp['source_v104_sha256']==sha and set(wp['updates'])==walking;updates.update(wp['updates'])
    dev=load(CACHE/'vehicle_development.pkl');baseline=load(CACHE/'v96_weighted_bend.pkl')['public_actions'];current=load(CACHE/'v110_depth_vehicle.pkl')['public_actions'];ai=np.flatnonzero(dev['audit'])
    with ProcessPoolExecutor(max_workers=2) as pool:
        before=np.array(list(pool.map(official,[(baseline[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(current[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    vdelta=after-before;vgain=float(vdelta.mean());ci=interval(vdelta,dev['groups'][dev['audit']]);retained=.1390714907345708;g109=a['report']['additional_overall_reweighted_public_gain'];g110=b['report']['additional_overall_reweighted_public_gain'];assert abs(vgain*6815/15303-retained-g109-g110)<1e-9;assert ci[0]>0
    wgain=gpu['additional_walking_gain'] if gpu['accepted'] else 0.;overall=vgain*6815/15303+wgain*8488/15303;cv=cw=0;maxstep=maxyaw=0.
    for row in payload['episodes']:
        rid=row['episode_id']
        if rid in updates:row['actions']=updates[rid]
        changed=row['actions']!=old[rid]
        if rid in walking:cw+=changed
        else:cv+=changed
        value=np.asarray(row['actions'],dtype=float);assert value.ndim==2 and value.shape[1]==3 and 1<=len(value)<=64 and np.isfinite(value).all();maxstep=max(maxstep,float(np.linalg.norm(value[:,:2],axis=1).max()));maxyaw=max(maxyaw,float(abs(value[:,2]).max()))
    assert payload['split']=='test' and len(payload['episodes'])==len(old)==15303 and set(old)=={f'LCVN_test_{i:05d}' for i in range(1,15304)};assert maxstep<=2.45+1e-9 and maxyaw<=np.pi+1e-9
    if not gpu['accepted']:assert cw==0 and all(row['actions']==old[row['episode_id']] for row in payload['episodes'] if row['episode_id'] in walking)
    output=ROOT/'submission_v116_cumulative_retained.zip';assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:
        assert z.namelist()==['test.json'] and z.testzip() is None;reloaded=json.loads(z.read('test.json'));assert reloaded==payload
    evidence=dict(source=source.name,source_sha256=sha,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),confirmed_leaderboard_base='submission_v93_cumulative_improved.zip',confirmed_leaderboard_score=55.145586,
        retained_overall_weighted_public_gain=retained,new_vehicle_selector_gain=g109,new_depth_curve_gain=g110,new_walking_gain_overall=wgain*8488/15303,cumulative_overall_weighted_public_gain=overall,
        direct_vehicle_audit=dict(baseline=float(before.mean()),candidate=float(after.mean()),gain=vgain,ci95=ci,episodes=len(ai)),gpu_walking=gpu,
        vehicle_changed_vs_v104=cv,walking_changed_vs_v104=cw,walking_preserved=8488-cw,episodes=15303,max_planar_step=maxstep,max_abs_yaw=maxyaw,camera_format_qa=b['camera_format_qa'],
        hidden_score=None,hidden_gain=None,target_two_overall_points_established=False,limitation='Sequential increments verified together against V93 on the same reused public vehicle cohort; sector gains reweighted by test composition. Full-data GPU walking is included only if it passes the paired public gate. This does not establish a private leaderboard gain.')
    output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2));(ROOT/'reports/v116_cumulative_validation.json').write_text(json.dumps(evidence,indent=2));protected=ROOT/'checkpoints/retained_v116';protected.mkdir(exist_ok=True);(protected/'retained.json').write_text(json.dumps(evidence,indent=2))
    progress=json.loads((ROOT/'reports/current_navigation_progress.json').read_text());progress.update(status='v116_ready_for_leaderboard',active_jobs={},latest_candidate=output.name,latest_candidate_sha256=evidence['output_sha256'],latest_candidate_live_score=None,retained_overall_weighted_public_gain=overall,retained_vehicle_audit_gain_vs_v93=vgain,next='Evaluate V116 on the leaderboard; keep confirmed V93 and all protected predecessors. Merge accepted Colab walking predictions only after checking its validation report.');(ROOT/'reports/current_navigation_progress.json').write_text(json.dumps(progress,indent=2))
    print(json.dumps(dict(output=str(output),episodes=15303,vehicle_changed=cv,walking_changed=cw,cumulative_overall_weighted_public_gain=overall,hidden_score=None,sha256=evidence['output_sha256']),indent=2),flush=True)

if __name__=='__main__':main()
