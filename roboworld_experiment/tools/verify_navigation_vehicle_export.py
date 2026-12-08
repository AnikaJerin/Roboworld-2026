"""Independently replay saved vehicle audit inference and validate the exported archive."""
import json,pickle,zipfile
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,metrics,baseline_data,predict_kernel,apply_option,OPTIONS

def main():
    with (ROOT/'.cache/vehicle_visual_kernel_auto.pkl').open('rb') as f:ck=pickle.load(f)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows)
    with np.load(ROOT/'.cache/vehicle_visual_features.npz') as z:pictures=dict(zip(z['hashes'].tolist(),zip(z['dino'],z['paired'])));mapping=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()))
    with np.load(ROOT/'.cache/nomad_initial_features.npz') as z:nav=dict(zip(z['hashes'].tolist(),z['vectors']))
    representation,image_weight,alpha,option=ck['selection'];audit=np.flatnonzero(data['audit']);ix=audit[np.linspace(0,len(audit)-1,24).astype(int)]
    def feature(i):
        h=mapping[rows[i]['id']];parts=[]
        if representation in ('mixed','all'):parts.extend(pictures[h])
        if representation in ('nomad','all'):parts.append(nav[h])
        return (np.concatenate([p.astype('f4')/np.linalg.norm(p.astype('f4')) for p in parts])/np.sqrt(len(parts))).astype('f4')
    picture=np.stack([feature(i) for i in ix]);photo=picture@ck['picture_reference'].T
    prior=np.stack([(c.resampled(data['base'][i],9)[1:]/[9.5,9.5,2]).ravel() for i in ix])
    kernel=(data['x'][ix]@ck['text_reference'].T).toarray()+image_weight**2*photo.astype('f8')+.25*(prior@ck['prior_reference'].T)
    prediction=predict_kernel(ck['model'],kernel);support=np.clip((photo.max(1)-ck['support_threshold']+.05)/.05,0,1)
    selected=np.array([c.score(apply_option(data['base'][i],d,OPTIONS[option],s),rows[i]['actions'],metrics) if data['probability'][i]>=.5 else c.score(data['base'][i],rows[i]['actions'],metrics) for i,d,s in zip(ix,prediction,support)])
    with np.load(ROOT/'.cache/vehicle_visual_kernel_auto_audit.npz') as z:
        locations={rid:j for j,rid in enumerate(z['ids'].tolist())};pos=[locations[rows[i]['id']] for i in ix]
        error=float(np.max(abs(prediction-z['prediction'][pos])));score_error=float(np.max(abs(selected-z['selected'][pos])))
    assert error<1e-5 and score_error<.001,(error,score_error)
    output=ROOT/'submission_navigation_grounded_vehicle_unpadded_experimental.zip'
    with zipfile.ZipFile(output) as z:
        assert z.namelist()==['test.json'] and z.testzip() is None;payload=json.loads(z.read('test.json'))
    with zipfile.ZipFile(ROOT/'submission_v15_joint_experimental.zip') as z:old={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:walking=set(z['ids'].tolist())
    ids=[e['episode_id'] for e in payload['episodes']];assert len(ids)==len(set(ids))==15303 and set(ids)==set(old)
    changed=0
    for e in payload['episodes']:
        rid=e['episode_id'];a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45000001 and abs(a[:,2]).max()<=np.pi+1e-9
        if rid in walking:assert e['actions']==old[rid]
        changed+=e['actions']!=old[rid]
    report=dict(replayed_audit_episodes=len(ix),maximum_correction_replay_error=error,maximum_official_score_replay_error=score_error,submission_episodes=15303,walking_preserved=len(walking),changed_vehicle_episodes=changed,zip_crc_and_schema='passed',action_range='passed',hidden_test_score=None)
    c.atomic_json(ROOT/'reports/navigation_vehicle_export_verification.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
