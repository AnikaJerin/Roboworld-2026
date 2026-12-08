"""Replay vehicle corrections from saved features and compare all outputs."""
import hashlib, json, pickle, zipfile
from pathlib import Path
import numpy as np
import torch
from tools.cumulative_routes import ROOT, CACHE
from tools.probe_v98_cumulative_reference_features import predict, apply
from tools.probe_v109_vehicle_action_critic import add_geometry, decide
from tools.probe_v106_expanded_walking_critic import VARIANTS, transform_action
from tools.probe_v58_multimodal_routes import blend
from tools.probe_v110_depth_vehicle import augment
from tools.probe_v96_weighted_bend import endpoint_angle, wrap, bend
from tools.probe_vehicle_visual_kernel import c
from tools.extract_v110_depth_features import folder

def read_pickle(p):
    with p.open('rb') as f: return pickle.load(f)

def diff(actual, expected):
    shape = sum(a.shape != b.shape for a,b in zip(actual,expected))
    maxima = [float(np.max(np.abs(a-b))) for a,b in zip(actual,expected) if a.shape == b.shape]
    return {'shape_mismatches':shape,'max_abs_difference':max(maxima,default=0.),'exact':sum(np.array_equal(a,b) for a,b in zip(actual,expected))}

def main():
    torch.set_num_threads(2)
    query=read_pickle(CACHE/'v112_test_inputs.pkl'); ids=query['ids']; bases=query['base']; x=query['x']
    with zipfile.ZipFile(ROOT/'submission_v93_cumulative_improved.zip') as z:
        prior={r['episode_id']:r['actions'] for r in json.loads(z.read('test.json'))['episodes']}
    model=read_pickle(ROOT/'checkpoints/candidate_v104/vehicle_models.pkl')
    actual=[]
    for start in range(0,len(ids),128):
        end=min(start+128,len(ids)); actions=[np.asarray(prior[r]) for r in ids[start:end]]
        for stage in model['models']:
            pp=predict(stage['model'],x[start:end]); actions=[apply(stage['kind'],a,b,p,stage['strength']) for a,b,p in zip(actions,bases[start:end],pp)]
        actual.extend(actions)
    saved104=json.loads((CACHE/'v104_vehicle_updates.json').read_text())['updates']
    result={'incremental':diff(actual,[np.asarray(saved104[r]) for r in ids])}
    critic=read_pickle(ROOT/'checkpoints/retained_v109/full_model.pkl')
    choice=decide(critic,add_geometry(x,bases));strength=json.loads((ROOT/'reports/v109_vehicle_action_critic.json').read_text())['strength']
    actions=[a if k==0 else blend(a,c.resampled(transform_action(b,VARIANTS[int(k)]),33),len(transform_action(b,VARIANTS[int(k)])),strength) for a,b,k in zip(actual,bases,choice)]
    saved109=json.loads((CACHE/'v109_vehicle_updates.json').read_text())['updates']
    result['critic']=diff(actions,[np.asarray(saved109[r]) for r in ids])
    depthfolder=folder(504,camera=True)
    depth=np.stack([np.load(depthfolder/(h+'.npz'))['vector'] for h in query['hashes']])
    depthmodel=read_pickle(ROOT/'checkpoints/retained_v110/full_bend.pkl')
    inputs=augment(x,bases,depth) if depthmodel['source']=='depth' else x[:,:154]
    pred=predict(depthmodel,inputs)[:,0]
    stage=next(s for s in json.loads((ROOT/'reports/v110_depth_vehicle.json').read_text())['stages'] if s['accepted'])
    final=[bend(a,float(np.clip(stage['strength']*wrap(endpoint_angle(b)+float(np.clip(p,-.25,.25))-endpoint_angle(a)),-.15,.15))) for a,b,p in zip(actions,bases,pred)]
    saved110=json.loads((CACHE/'v110_vehicle_updates.json').read_text())['updates']
    result['depth']=diff(final,[np.asarray(saved110[r]) for r in ids])
    candidate=json.loads((ROOT/'roboworld/test.json').read_text()); out={r['episode_id']:np.asarray(r['actions']) for r in candidate['episodes']}
    result['final_vehicle_predictions']=diff(final,[out[r] for r in ids]); result['episodes']=len(ids)
    result['inputs']='Saved V93 and V85 predictions, test and validation-derived features; not a complete replay from test inputs.'
    path=ROOT/'roboworld/weight_replay.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
