"""Separate successor to confirmed V40, preserving all walking predictions."""
import argparse,hashlib,io,json,pickle,zipfile
from pathlib import Path
import numpy as np
from tools.probe_vehicle_visual_kernel import ROOT,c,fit_kernel,predict_kernel
from tools.probe_v15_vehicle_fidelity import route
from tools.probe_v32_joint_vehicle_refit import corrected

SHA='38c6523cf200083514651b5fec6f45b73a95fbd263e59191afe24dd2b4efb1ae'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['v52_highres_vehicle','v53_highres_base_vehicle'],required=True);args=parser.parse_args();family=args.family;report=json.loads((ROOT/f'reports/{family}_refit.json').read_text());assert report['gain_vs_v40']>0 and report['v40_physical_ci95'][0]>0 and report['tuning'][report['choice']]>report['v40_tuning'];weight=report['highres_weight'];source=ROOT/'submission_v40_visual_routing_refit_experimental.zip';assert digest(source)==SHA
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    original={e['episode_id']:e['actions'] for e in payload['episodes']}
    with np.load(ROOT/f'.cache/{family}_test.npz') as z:
        ids=z['ids'].tolist();vectors=dict(zip(z['hashes'].tolist(),z['vectors']));qh=z['row_hashes'].tolist();high_test=np.stack([vectors[h] for h in qh]).astype('f4')
    assert len(ids)==6815 and set(ids)<=set(original);high_test/=np.maximum(1e-8,np.linalg.norm(high_test,axis=1,keepdims=True))
    with (ROOT/'.cache/v40_vehicle_refit.pkl').open('rb') as f:old=pickle.load(f)
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage1=pickle.load(f)
    with np.load(ROOT/f'.cache/{family}.npz') as z:
        assert z['ids'].tolist()==old['fit_ids'];v=dict(zip(z['hashes'].tolist(),z['vectors']));high=np.stack([v[h] for h in z['row_hashes'].tolist()]).astype('f4')
    high/=np.maximum(1e-8,np.linalg.norm(high,axis=1,keepdims=True));text=old['text_reference'];photo=old['picture_reference'];prior=old['prior_reference'];kernel=(text@text.T).toarray()+16*(photo@photo.T).astype('f8')+.25*(prior@prior.T);m=old['model'];centered=kernel-m['mean'][None]-m['mean'][:,None]+m['overall'];centered.flat[::len(centered)+1]+=30.;target=m['ymean']+centered@m['coef']
    # Independently verify recovered fitting targets against the actual reference geometry.
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');assert old['fit_ids']==[r['id'] for r in rows];expected=np.stack([(c.resampled(r['actions'],9)[1:]/[9.5,9.5,2]).ravel() for r in rows])-prior;error=float(np.max(abs(target[:,:24]-expected)));assert error<1e-7,error
    model=fit_kernel(kernel+weight*(high@high.T).astype('f8'),target,30.);wanted=set(ids);instructions={}
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted;queries=[dict(id=rid,instruction=instructions[rid]) for rid in ids];qt=stage1['vectorizer'].transform(r['instruction'] for r in queries);encoded=old['ridge'].predict(qt);av=stage1['bundle']['model'].predict(stage1['bundle']['vectorizer'].transform(r['instruction'] for r in queries));ab=[c.apply_calibration(v,stage1['configs']['unseen']) for v in av];base=[route(a,v) for a,v in zip(ab,encoded)];folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/digest(ROOT/'.cache/vehicle_visual_kernel_auto.pkl');results={};replay_error=0.
    for begin in range(0,len(ids),128):
        end=min(begin+128,len(ids));group=ids[begin:end];qp=np.stack([(c.resampled(a,9)[1:]/[9.5,9.5,2]).ravel() for a in base[begin:end]]);qphoto=np.stack([np.load(folder/(h+'.npy'),allow_pickle=False) for h in qh[begin:end]]);oldk=(qt[begin:end]@text.T).toarray()+16*(qphoto@photo.T).astype('f8')+.25*(qp@prior.T);old_delta=predict_kernel(m,oldk);new_delta=predict_kernel(model,oldk+weight*(high_test[begin:end]@high.T).astype('f8'))
        for rid,a,d,od in zip(group,base[begin:end],new_delta,old_delta):
            replay=np.asarray(corrected(a,od,1.));replay_error=max(replay_error,float(np.max(abs(replay-original[rid]))));results[rid]=np.asarray(corrected(a,d,report['count_weights'][report['choice']])).tolist()
        if begin%1024==0:print('High-resolution successor',begin,'/',len(ids),flush=True)
    assert replay_error<1e-5,replay_error
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in results:e['actions']=results[rid]
        else:assert e['actions']==original[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-10 and abs(a[:,2]).max()<=np.pi+1e-10
    assert len(payload['episodes'])==len(original)==15303
    output=ROOT/'submission_v54_highres_vehicle_experimental.zip';assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None and json.loads(z.read('test.json'))==payload
    assert digest(source)==SHA
    evidence=dict(source=source.name,source_live_score=54.051457,source_sha256=SHA,sha256=digest(output),measurement=report,source_v40_replay_max_error=replay_error,fitting_target_recovery_max_error=error,walking_predictions_unchanged=8488,vehicle_updated=6815,hidden_score=None,scope='Only initial RGB and own instruction; higher-resolution visual evidence added to the same cross-fitted route/duration correction. Exact V40 walking/routing retained. Positive paired vehicle validation gain; no guaranteed overall live gain, 60+ score or top-five ranking.')
    c.atomic_json(output.with_suffix('.evidence.json'),evidence)
    with (ROOT/f'.cache/v54_highres_vehicle.pkl').open('xb') as f:pickle.dump(dict(model=model,highres_reference=high,old=old,report=report,family=family),f)
    print('NEW ZIP',output,flush=True);print(json.dumps(evidence,indent=2),flush=True)

if __name__=='__main__':main()
