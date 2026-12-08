"""Freeze the accepted cumulative prefix before further experiments."""
import hashlib,json,pickle,zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_cumulative_selection import official
from tools.probe_vehicle_visual_kernel import interval


def load(path):
    with path.open('rb') as f:return pickle.load(f)


def main():
    source=ROOT/'submission_v104_cumulative_improved.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='46b00e2944f2c2ff74389975cf2091788cb513e9cebda3b62ad2e66202d3c258';part=json.loads((CACHE/'v109_vehicle_updates.json').read_text());assert part['source_sha256']==sha and part['report']['accepted']
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    old={r['episode_id']:r['actions'] for r in payload['episodes']};walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);assert set(part['updates'])==set(old)-walking;changed=0
    for r in payload['episodes']:
        rid=r['episode_id']
        if rid in part['updates']:r['actions']=part['updates'][rid];changed+=r['actions']!=old[rid]
        else:assert r['actions']==old[rid]
        a=np.asarray(r['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
    assert len(payload['episodes'])==15303 and len(old)==15303 and changed>0
    dev=load(CACHE/'vehicle_development.pkl');baseline=load(CACHE/'v96_weighted_bend.pkl')['public_actions'];latest=load(CACHE/'v109_vehicle_action_critic.pkl')['public_actions'];ai=np.flatnonzero(dev['audit'])
    with ProcessPoolExecutor(max_workers=2) as pool:
        before=np.array(list(pool.map(official,[(baseline[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(latest[i],dev['rows'][i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;gain=float(delta.mean())*6815/15303;previous=.1390714907345708;additional=part['report']['additional_overall_reweighted_public_gain'];assert abs(gain-previous-additional)<1e-9;ci=interval(delta,dev['groups'][dev['audit']]);assert ci[0]>0
    output=ROOT/'submission_v109_cumulative_retained.zip';assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    evidence=dict(source=source.name,source_sha256=sha,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),confirmed_base='submission_v93_cumulative_improved.zip',confirmed_base_score=55.145586,retained_overall_weighted_public_gain=previous,additional_overall_weighted_public_gain=additional,cumulative_overall_weighted_public_gain=gain,cumulative_vehicle_audit_gain=float(delta.mean()),vehicle_audit_ci95=ci,vehicle_changed_vs_v104=changed,walking_preserved=8488,hidden_score=None,hidden_gain=None,target_two_overall_points_established=False,limitation='Direct cumulative comparison on the same reused public vehicle audit, reweighted to the test composition; not a leaderboard gain.')
    output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2));(ROOT/'checkpoints/retained_v109/submission.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(dict(output=str(output),changed=changed,cumulative_overall_weighted_public_gain=gain),indent=2),flush=True)

if __name__=='__main__':main()
