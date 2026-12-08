"""Export separately: measured nonlinear vehicle candidate, exact V19 walking retained."""
import argparse,hashlib,io,json,pickle,zipfile
from pathlib import Path
import numpy as np
from tools.export_v18_walking_heading import ROOT,couple_heading
from tools.probe_vehicle_visual_kernel import c,predict_kernel,apply_option

SOURCE_SHA='8da885a1255fe2ffc2673a47ae0837d9559a75d1a40577bc07180c07b58e4cac'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['v20_vehicle_rbf','v20_vehicle_additive'],required=True);args=parser.parse_args()
    with (ROOT/f'.cache/{args.family}.pkl').open('rb') as f:ck=pickle.load(f)
    report=ck['report'];assert report['gain']>0 and ck['selection']['blend']>0
    source=ROOT/'submission_v19_omni_base_verified_experimental.zip';assert digest(source)==SOURCE_SHA
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    original={e['episode_id']:e['actions'] for e in payload['episodes']}
    with zipfile.ZipFile(ROOT/'submission_v15_joint_experimental.zip') as z:v15={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    with np.load(ROOT/'spatialforge_v15/assets/test_words.npz') as z:walking=set(z['ids'].tolist())
    ids=sorted(set(original)-walking);assert len(ids)==6639
    with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:hashes=dict(zip(z['ids'].tolist(),z['hashes'].tolist()))
    current_path=ROOT/'.cache/vehicle_visual_kernel_auto.pkl'
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/digest(current_path)
    instructions={};wanted=set(ids)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:
                instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:text_model=pickle.load(f)
    text=text_model['vectorizer'].transform(instructions[rid] for rid in ids)
    with current_path.open('rb') as f:current=pickle.load(f)
    assert ck['fit_ids']==current['fit_ids']
    assert np.array_equal(ck['picture_reference'],current['picture_reference'])
    selected=ck['selection'];corrected={};replay_error=0.
    for start in range(0,len(ids),128):
        group=ids[start:start+128]
        picture=np.stack([np.load(folder/(hashes[rid]+'.npy'),allow_pickle=False) for rid in group])
        photo=picture@ck['picture_reference'].T
        prior=np.stack([(c.resampled(v15[rid],9)[1:]/[9.5,9.5,2]).ravel() for rid in group])
        text_part=(text[start:start+len(group)]@ck['text_reference'].T).toarray()
        prior_part=.25*(prior@ck['prior_reference'].T)
        kernel=text_part+prior_part+16*selected.get('rbf_weight',1.)*np.exp((photo.astype('f8')-1)/selected['temperature'])
        if selected.get('additive',False):kernel+=16*photo.astype('f8')
        delta=predict_kernel(ck['model'],kernel)
        # Independently reproduce the exact deployed comparator on every vehicle ID.
        old_kernel=text_part+prior_part+16*photo.astype('f8')
        old_delta=predict_kernel(current['model'],old_kernel)
        for rid,d,old_d in zip(group,delta,old_delta):
            replay=couple_heading(v15[rid],apply_option(v15[rid],old_d,('xy',1.),1),.5)
            replay_error=max(replay_error,float(np.max(np.abs(np.asarray(replay)-original[rid]))))
            candidate=couple_heading(v15[rid],apply_option(v15[rid],d,('xy',1.),1),.5)
            weight=selected['blend'];n=len(original[rid])
            result=c.decode((1-weight)*c.resampled(original[rid],n+1)+weight*c.resampled(candidate,n+1),n)
            corrected[rid]=np.asarray(result).tolist()
        if start%1024==0:print('Export vehicle candidate',start,'/',len(ids),flush=True)
    assert replay_error<1e-5,replay_error
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in corrected:e['actions']=corrected[rid]
        else:assert e['actions']==original[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-10 and np.abs(a[:,2]).max()<=np.pi+1e-10
    assert len(payload['episodes'])==15303 and len({e['episode_id'] for e in payload['episodes']})==15303
    output=ROOT/f'submission_{args.family}_experimental.zip';assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    assert digest(source)==SOURCE_SHA
    evidence=dict(sha256=digest(output),source_v19_sha256=SOURCE_SHA,source_live_score=53.107198,walking_predictions_preserved=8664,vehicle_predictions_changed=6639,v19_vehicle_replay_max_error=replay_error,measurement=report,
        limitation='Positive local vehicle point estimate; confidence interval includes zero. Experimental candidate, not statistically established improvement and no guaranteed live gain or 54–61 claim.')
    c.atomic_json(output.with_suffix('.evidence.json'),evidence)
    print(output,flush=True);print(json.dumps(evidence,indent=2),flush=True)


if __name__=='__main__':main()
