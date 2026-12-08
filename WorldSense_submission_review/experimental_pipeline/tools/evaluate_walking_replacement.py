"""Score the new walking model on the recovered public walking audit."""
import json,pickle,zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,decode,infer
from tools.probe_vehicle_visual_kernel import c
from tools.probe_cumulative_selection import official
from tools.export_v60_metric_routes import source_representation

ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(3)
    with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:d=json.loads(z.read('records.json'))
    rows=d['rows'][d['ntrain']:];idx=np.flatnonzero(d['audit']);model=torch.load(ROOT/'checkpoints/walking_replacement/model.pt',map_location='cpu',weights_only=False);net=MixtureRoutes(len(model['mean']));net.load_state_dict(model['best_state']);net.eval()
    raw=np.load(ROOT/'.cache/bootstrap_walking_features/raw_features.npy',mmap_mode='r');x=np.clip((np.asarray(raw[d['ntrain']+idx])-model['mean'])/model['scale'],-8,8).astype('f4');stage=pickle.load(open(ROOT/'.cache/v15_vehicle_fidelity.pkl','rb'));base,_=c.predict_calibration_v2(stage['bundle'],[rows[i] for i in idx],stage['configs']);source=encode(np.stack([source_representation(a) for a in base]),np.asarray([len(a) for a in base]));v,l=infer(net,torch.tensor(x),torch.tensor(source));p,n=decode(v[np.arange(len(idx)),l.argmax(1)]);actions=[c.decode(a,int(k)) for a,k in zip(p,n)];truth=[d['public'][i]['actions'] for i in idx];old=[d['public_incumbent'][i] for i in idx]
    with ProcessPoolExecutor(max_workers=3) as pool:
        new=list(pool.map(official,zip(actions,truth),chunksize=8));baseline=list(pool.map(official,zip(old,truth),chunksize=8))
    result={'episodes':len(idx),'walking_replacement_score':float(np.mean(new)),'recorded_incumbent_score':float(np.mean(baseline)),'difference':float(np.mean(new)-np.mean(baseline)),'scope':'Public walking audit; replacement model uses re-encoded bootstrap images and teacher targets, not original weights.'};(ROOT/'reports/walking_replacement_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
