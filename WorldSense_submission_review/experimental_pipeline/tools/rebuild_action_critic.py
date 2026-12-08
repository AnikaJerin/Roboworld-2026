"""Fit/export accepted V109 correction on top of immutable V104."""
import hashlib,json,pickle,zipfile
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.vehicle_cumulative_inputs import training_inputs,test_inputs
from tools.probe_v109_vehicle_action_critic import add_geometry,fit_critic,decide
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c


def main():
    torch.set_num_threads(2);report=json.loads((ROOT/'reports/v109_vehicle_action_critic.json').read_text());assert report['accepted'];source=ROOT/'submission_v93_cumulative_improved.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest()
    with zipfile.ZipFile(source) as z:old={r['episode_id']:r['actions'] for r in json.loads(z.read('test.json'))['episodes']}
    prior=json.loads((CACHE/'v104_vehicle_updates.json').read_text())
    old.update(prior['updates'])
    exp=Experiment();fit=training_inputs(exp);modelpath=ROOT/'checkpoints/retained_v109/full_model.pkl';model=fit_critic(add_geometry(fit['x'],fit['base']),fit['base'],[r['actions'] for r in exp.rows],exp.hashes,modelpath);query=test_inputs(exp);choice=decide(model,add_geometry(query['x'],query['base']));updates={}
    for rid,base,k in zip(query['ids'],query['base'],choice):
        a=np.asarray(old[rid]);new=a if k==0 else blend(a,c.resampled(transform_action(base,VARIANTS[int(k)]),33),len(transform_action(base,VARIANTS[int(k)])),report['strength']);updates[rid]=new.tolist();assert 1<=len(new)<=64 and np.isfinite(new).all() and np.linalg.norm(new[:,:2],axis=1).max()<=2.45+1e-9 and abs(new[:,2]).max()<=np.pi+1e-9
    result=dict(source=source.name,source_sha256=sha,updates=updates,report=report,model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),variant_counts=np.bincount(choice,minlength=len(VARIANTS)).tolist());path=CACHE/'v109_vehicle_updates.json';temp=path.with_suffix('.upload');temp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));temp.replace(path);print('Preserved V104 and added V109 vehicle updates',len(updates),result['variant_counts'],flush=True)

if __name__=='__main__':main()
