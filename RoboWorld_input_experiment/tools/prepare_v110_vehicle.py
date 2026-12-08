"""Export accepted depth-bend increment without losing V104/V109 predictions."""
import hashlib,json,pickle
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.vehicle_cumulative_inputs import training_inputs,test_inputs
from tools.probe_v110_depth_vehicle import augment,fit_bend
from tools.probe_v98_cumulative_reference_features import load,predict
from tools.probe_v96_weighted_bend import endpoint_angle,wrap,bend
from tools.extract_v110_depth_features import folder


def main():
    torch.set_num_threads(2);report=json.loads((ROOT/'reports/v110_depth_vehicle.json').read_text());stages=[s for s in report['stages'] if s['accepted']];assert len(stages)==1 and stages[0]['kind']=='bend';stage=stages[0];parent_path=CACHE/'v109_vehicle_updates.json';parent=json.loads(parent_path.read_text());exp=Experiment();training=training_inputs(exp);query=test_inputs(exp)
    reference_dir=folder(504,camera=False);test_dir=folder(504,camera=True);train_depth=np.stack([np.load(reference_dir/(h+'.npz'))['vector'] for h in exp.hashes]);test_depth=np.stack([np.load(test_dir/(h+'.npz'))['vector'] for h in query['hashes']]);x=augment(training['x'],training['base'],train_depth);q=augment(query['x'],query['base'],test_depth);path=ROOT/'checkpoints/retained_v110/full_bend.pkl'
    if path.exists():model=load(path)
    else:
        old=load(ROOT/'checkpoints/confirmed_v93/full_models.pkl');control=dict(model=old['regressors']['bend'],calibration_error=old['calibration']['bend']['error'],quantile=old['calibration']['bend']['quantile']);model=fit_bend(x,training['base'],[r['actions'] for r in exp.rows],exp.hashes,control)
        with path.open('wb') as f:pickle.dump(model,f)
    predicted=predict(model,q if model['source']=='depth' else query['x'][:,:154])[:,0];updates={}
    for rid,anchor,p in zip(query['ids'],query['base'],predicted):
        a=np.asarray(parent['updates'][rid]);angle=float(np.clip(stage['strength']*wrap(endpoint_angle(anchor)+float(np.clip(p,-.25,.25))-endpoint_angle(a)),-.15,.15));new=bend(a,angle);updates[rid]=new.tolist();assert np.isfinite(new).all() and 1<=len(new)<=64 and np.linalg.norm(new[:,:2],axis=1).max()<=2.45+1e-9 and abs(new[:,2]).max()<=np.pi+1e-9
    result=dict(parent_updates_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),source_v104_sha256=parent['source_sha256'],updates=updates,report=stage,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reference_encoder=str(reference_dir),test_encoder=str(test_dir),camera_format_qa=json.loads((ROOT/'reports/v110_camera_format_qa.json').read_text()),hidden_gain=None)
    output=CACHE/'v110_vehicle_updates.json';temp=output.with_suffix('.upload');temp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));temp.replace(output);print('Retained V104/V109 and added accepted depth bend',len(updates),'full-data model',model['source'],model['quality'],flush=True)

if __name__=='__main__':main()
