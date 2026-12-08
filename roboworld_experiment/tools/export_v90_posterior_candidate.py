"""Export an explicitly experimental combined candidate; hidden score is unknown."""
import hashlib,io,json,pickle,time,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v87_vehicle_posterior import policies
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c


def main():
    torch.set_num_threads(3);started=time.monotonic()
    report=json.loads((ROOT/'reports/v90_combined_posterior_validation.json').read_text())
    assert report['gain']>0 and report['ci95'][0]>0
    # Incremental gain vs V85 is uncertain. Do not silently promote this as a
    # confirmed best; this file is a higher-point-estimate experimental policy.
    assert report['increment_uncertain']
    chosen=json.loads((ROOT/'reports/v87_vehicle_posterior.json').read_text())['selected']
    assert chosen==dict(language_weight=1.,temperature=1.,blend=.25,switched_fraction=chosen['switched_fraction'])
    source=ROOT/'submission_v85_cumulative_best_experimental.zip';source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    assert source_sha=='21f94adc47da58b163d92c2ced0198b969770facdb9f624ad0e346394e58ca94'
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    old={e['episode_id']:e['actions'] for e in payload['episodes']}
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids'])
    ids=sorted(set(old)-walking);assert len(ids)==6815
    with (ROOT/'.cache/v54_highres_vehicle.pkl').open('rb') as f:model=pickle.load(f)
    reference=model['old'];text=reference['text_reference'];photo=reference['picture_reference'];high=model['highres_reference']
    with (ROOT/'.cache/v15_vehicle_fidelity.pkl').open('rb') as f:stage1=pickle.load(f)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');refactions=[r['actions'] for r in rows]
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_test.npz') as z:
        hashes=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()));vectors=dict(zip(z['hashes'].tolist(),z['vectors']))
    wanted=set(ids);instructions={}
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:
                instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256((ROOT/'.cache/vehicle_visual_kernel_auto.pkl').read_bytes()).hexdigest()
    updates={};cache=CACHE/'v90_test';cache.mkdir(exist_ok=True)
    for begin in range(0,len(ids),128):
        group=ids[begin:begin+128];path=cache/f'{begin:06d}.json'
        if path.exists():
            part=json.loads(path.read_text());assert part['source']==source_sha and part['ids']==group
        else:
            qt=stage1['vectorizer'].transform(instructions[rid] for rid in group)
            picture=np.stack([np.load(folder/(hashes[rid]+'.npy'),allow_pickle=False) for rid in group])
            hi=np.stack([vectors[hashes[rid]] for rid in group]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True))
            kernel=(qt@text.T).toarray()+16*(picture@photo.T).astype('f8')+4*(hi@high.T).astype('f8')
            neighbors=np.argsort(kernel,axis=1)[:,-16:][:,::-1];similarities=np.take_along_axis(kernel,neighbors,axis=1)
            proposal,choices=policies([old[rid] for rid in group],neighbors,similarities,refactions,temperatures=(1.,))
            actions=[old[rid] if int(choice)==0 else blend(old[rid],c.resampled(a,17),len(a),.25).tolist()
                     for rid,a,choice in zip(group,proposal[0],choices[0])]
            part=dict(source=source_sha,ids=group,actions=actions)
            temp=path.with_suffix('.upload');temp.write_text(json.dumps(part,separators=(',',':'),allow_nan=False));temp.replace(path)
        updates.update(zip(part['ids'],part['actions']))
        if begin%1024==0:print('Experimental posterior export',begin,'/',len(ids),'seconds',round(time.monotonic()-started),flush=True)
    changed=0
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in updates:e['actions']=updates[rid];changed+=int(e['actions']!=old[rid])
        else:assert e['actions']==old[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
    assert payload['split']=='test' and len(payload['episodes'])==15303 and len(updates)==6815 and changed>0
    assert {e['episode_id'] for e in payload['episodes']}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    output=ROOT/'submission_v90_posterior_experimental.zip';assert not output.exists()
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    evidence=dict(source=source.name,source_sha256=source_sha,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                  walking_preserved=8488,vehicle_changed=changed,measurement=report,hidden_score=None,
                  target_60_6_established=False,substantial_hidden_gain_established=False,
                  limitation='Experimental higher-point-estimate policy. Incremental gain vs V85 is uncertain; combined gain vs V70 on a reused public vehicle audit is positive. Does not demonstrate a 60+ score or top-five rank.')
    output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(dict(output=str(output),vehicle_changed=changed,walking_preserved=8488,seconds=round(time.monotonic()-started),hidden_score=None,target_60_6_established=False),indent=2),flush=True)


if __name__=='__main__':main()
