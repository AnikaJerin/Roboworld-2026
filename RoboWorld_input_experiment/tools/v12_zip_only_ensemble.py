"""CPU-only experimental ensemble of existing submissions; no quality claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile
import numpy as np


def load_submission(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist()==['test.json'] and archive.testzip() is None
        value=json.loads(archive.read('test.json'))
    assert value['split']=='test'
    rows=value['episodes'];expected={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    assert len(rows)==15303 and {r['episode_id'] for r in rows}==expected
    mapping={}
    for row in rows:
        actions=np.asarray(row['actions'],dtype=np.float64)
        assert actions.ndim==2 and actions.shape[1]==3 and 1<=len(actions)<=64 and np.isfinite(actions).all()
        mapping[row['episode_id']]=actions
    return mapping


def integrate(actions):
    poses=np.zeros((len(actions)+1,3),dtype=np.float64)
    for i,(dx,dy,dyaw) in enumerate(actions):
        yaw=poses[i,2]
        poses[i+1]=poses[i]+[math.cos(yaw)*dx-math.sin(yaw)*dy,math.sin(yaw)*dx+math.cos(yaw)*dy,math.atan2(math.sin(dyaw),math.cos(dyaw))]
    return poses


def resample(poses,count):
    return np.stack([np.interp(np.linspace(0,1,count),np.linspace(0,1,len(poses)),poses[:,i]) for i in range(3)],axis=-1)


def decode(poses):
    actions=[]
    for first,last in zip(poses[:-1],poses[1:]):
        dx,dy=last[:2]-first[:2];yaw=first[2]
        actions.append([math.cos(yaw)*dx+math.sin(yaw)*dy,-math.sin(yaw)*dx+math.cos(yaw)*dy,math.atan2(math.sin(last[2]-yaw),math.cos(last[2]-yaw))])
    return np.asarray(actions)


def within_range(actions):
    result=actions.copy()
    for a in result:
        distance=math.hypot(a[0],a[1])
        if distance>2.45:a[:2]*=2.45/distance
        a[2]=(a[2]+math.pi)%(2*math.pi)-math.pi
    return result


def combine(anchor,others):
    """Use only same-episode predictions. No cross-episode instruction/target use."""
    a=resample(integrate(anchor),65)
    extent=max(.25,float(np.linalg.norm(a[:,:2],axis=-1).max()))
    accepted=[]
    for other in others:
        b=resample(integrate(other),65)
        discrepancy=float(np.linalg.norm(b[:,:2]-a[:,:2],axis=-1).mean())/extent
        endpoint=float(np.linalg.norm(b[-1,:2]-a[-1,:2]))/extent
        yaw=np.arctan2(np.sin(b[:,2]-a[:,2]),np.cos(b[:,2]-a[:,2]))
        if discrepancy<=.35 and endpoint<=.5 and float(np.abs(yaw).mean())<=.5:
            b[:,2]=a[:,2]+yaw;accepted.append(b)
    if not accepted:return within_range(anchor),0
    # Fixed conservative weight chosen WITHOUT private scores or labels. This is unvalidated.
    route=.8*a+.2*np.mean(accepted,axis=0)
    route-=route[0]
    result=within_range(decode(resample(route,len(anchor)+1)))
    return result,len(accepted)


def create_candidate(v9_path,other_paths,output):
    anchor=load_submission(v9_path);others=[load_submission(p) for p in other_paths]
    episodes=[];changed=0;agreements=0
    for key,actions in anchor.items():
        updated,count=combine(actions,[source[key] for source in others])
        agreements+=count;changed+=int(not np.array_equal(actions,updated))
        assert len(updated)==len(actions) and np.isfinite(updated).all()
        assert all(math.hypot(a[0],a[1])<=2.45000000001 and abs(a[2])<=math.pi+1e-9 for a in updated)
        episodes.append(dict(episode_id=key,actions=updated.tolist()))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    assert output.resolve() not in {Path(p).resolve() for p in [v9_path,*other_paths]},'Never overwrite a source submission'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('test.json',json.dumps(dict(split='test',episodes=episodes),separators=(',',':'),allow_nan=False))
    load_submission(output)
    report=dict(version='v12-zip-only-ensemble',experimental=True,measured_improvement=False,target_score=60,score_prediction=None,anchor_weight=.8,source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [v9_path,*other_paths]},episodes_changed=changed,accepted_other_predictions=agreements,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),limitations='No validation predictions for v9 were available, so agreement thresholds and weights are unvalidated. This candidate can score below v9. No training, checkpoint recovery, GPU, test labels or other-episode instructions are used. A target of 60 is not a predicted score.')
    output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v9',required=True,type=Path)
    parser.add_argument('--other',required=True,nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(create_candidate(args.v9,args.other,args.output),indent=2))
