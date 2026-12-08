import json,pickle,zipfile,io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,decode,infer
from tools.probe_vehicle_visual_kernel import c
from tools.train_no_retrieval_model import text_source
from tools.probe_cumulative_selection import official
ROOT=Path(__file__).resolve().parents[1]
def main():
 torch.set_num_threads(3); model=torch.load(ROOT/'checkpoints/input_only/model.pt',map_location='cpu',weights_only=False); net=MixtureRoutes(len(model['mean'])); net.load_state_dict(model['best_state']);net.eval(); text=pickle.load(open(ROOT/'checkpoints/input_only/text_models.pkl','rb'))
 with zipfile.ZipFile('/Users/anika/Downloads/bootstrap.zip') as z:d=json.loads(z.read('records.json'))
 idx=np.flatnonzero(d['audit']); rows=d['rows'][d['ntrain']:]; raw=np.load(ROOT/'.cache/bootstrap_walking_features/raw_features.npy',mmap_mode='r'); x=np.clip((np.asarray(raw[d['ntrain']+idx])-model['mean'])/model['scale'],-8,8).astype('f4'); s=text_source(text,[rows[i] for i in idx]); v,l=infer(net,torch.tensor(x),torch.tensor(s)); p,n=decode(v[np.arange(len(idx)),l.argmax(1)]); actions=[c.decode(a,int(k)) for a,k in zip(p,n)]; truth=[d['public'][i]['actions'] for i in idx];old=[d['public_incumbent'][i] for i in idx]
 with ProcessPoolExecutor(max_workers=3) as pool:
  score=list(pool.map(official,zip(actions,truth),chunksize=8)); baseline=list(pool.map(official,zip(old,truth),chunksize=8))
 result={'episodes':len(idx),'score':float(np.mean(score)),'recorded_incumbent_score':float(np.mean(baseline)),'scope':'Walking audit only; held-out labels used for evaluation only.'};print(json.dumps(result),flush=True);(ROOT/'reports/input_only_validation.json').write_text(json.dumps(result,indent=2))
 with np.load(ROOT/'.cache/test_navigation_inputs.npz') as a,np.load(ROOT/'.cache/omnivla_test_grounding_inputs.npz') as b:
  ids=a['ids'].tolist();assert ids==b['ids'].tolist();features=np.concatenate([a['navigation'][a['indices']],a['language'],a['lexical'],b['features']],1).astype('f4')
 with zipfile.ZipFile('/Users/anika/Downloads/worldnav_test.zip') as z:
  records={Path(name).parent.name:c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip() for name in z.namelist() if name.endswith('/traj_data.pkl')}
 assert set(ids)==set(records);out=[]
 for start in range(0,len(ids),512):
  ix=ids[start:start+512];x=np.clip((features[start:start+len(ix)]-model['mean'])/model['scale'],-8,8).astype('f4');s=text_source(text,[{'instruction':records[i]} for i in ix]);v,l=infer(net,torch.tensor(x),torch.tensor(s));p,n=decode(v[np.arange(len(ix)),l.argmax(1)]);out.extend({'episode_id':i,'actions':c.decode(q,int(k)).tolist()} for i,q,k in zip(ix,p,n))
  print('Predict',len(out),flush=True)
 path=ROOT/'roboworld/input_only_test.json';path.write_text(json.dumps({'split':'test','episodes':out},separators=(',',':')))
 with zipfile.ZipFile('/Users/anika/Downloads/submission_v116_cumulative_retained.zip') as z:ref=json.loads(z.read('test.json'))
 original={r['episode_id']:r['actions'] for r in ref['episodes']};same=sum(original[r['episode_id']]==r['actions'] for r in out);length=sum(len(original[r['episode_id']])==len(r['actions']) for r in out);print(json.dumps({'episodes':len(out),'same_trajectories':same,'different_trajectories':len(out)-same,'same_length':length}),flush=True)
if __name__=='__main__':main()
