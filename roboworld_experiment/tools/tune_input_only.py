import json,pickle,zipfile,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,decode,infer,blend
from tools.probe_vehicle_visual_kernel import c
from tools.train_no_retrieval_model import text_source
from tools.probe_cumulative_selection import official
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(3)
 with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:d=json.loads(z.read('records.json'))
 rows=d['rows'][d['ntrain']:];idx=np.flatnonzero(d['audit']);model=torch.load(ROOT/'checkpoints/input_only/model.pt',map_location='cpu',weights_only=False);net=MixtureRoutes(len(model['mean']));net.load_state_dict(model['best_state']);net.eval();bundle=pickle.load(open(ROOT/'checkpoints/input_only/text_models.pkl','rb'));raw=np.load(ROOT/'.cache/bootstrap_walking_features/raw_features.npy',mmap_mode='r');x=np.clip((np.asarray(raw[d['ntrain']+idx])-model['mean'])/model['scale'],-8,8).astype('f4'); selected=[rows[i] for i in idx];s=text_source(bundle,selected);v,l=infer(net,torch.tensor(x),torch.tensor(s));paths,n=decode(v[np.arange(len(idx)),l.argmax(1)]);pred=bundle['model'].predict(bundle['vectorizer'].transform(r['instruction'] for r in selected));base=[]
 for v in pred:
  q,k=c.fast_decode(v);base.append(c.decode(q,k))
 truth=[d['public'][i]['actions'] for i in idx];groups=[r.get('group',r['id']) for r in selected]; tune=np.array([int(hashlib.sha256(str(g).encode()).hexdigest()[:8],16)%2==0 for g in groups]);results=[]
 with ProcessPoolExecutor(max_workers=3) as pool:
  for weight in [0,.25,.5,.75,1]:
   actions=[blend(a,p,k,weight) for a,p,k in zip(base,paths,n)];scores=np.array(list(pool.map(official,zip(actions,truth),chunksize=8)));result={'weight':weight,'tune':float(scores[tune].mean()),'held':float(scores[~tune].mean())};results.append(result);print(result,flush=True)
 report={'tune_count':int(tune.sum()),'held_count':int((~tune).sum()),'selected':max(results,key=lambda r:r['tune']),'candidates':results,'method':'Image-group-disjoint split of previously defined walking audit; tuning for weight only.'};(ROOT/'reports/input_only_blend_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
