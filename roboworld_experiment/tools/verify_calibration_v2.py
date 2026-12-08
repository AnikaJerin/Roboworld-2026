"""Verify portable v2 confirmation scores and actual submission structure."""
import ast,json,pickle,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
 nb=json.loads((ROOT/'notebooks/SpatialForge_Measured_Fast_Routes_v2.ipynb').read_text());scope={}
 for i in [3,4,5,7]:exec(''.join(nb['cells'][i]['source']),scope)
 for cell in nb['cells']:
  if cell['cell_type']=='code':
   source=''.join(cell['source'])
   if not source.startswith('%'):ast.parse(source)
 report=json.loads((ROOT/'reports/calibration_v2_measurement.json').read_text())
 with open('/tmp/domain_route_bundle.pkl','rb') as f:v,m,gv,g,policies,_=pickle.load(f)
 bundle=dict(vectorizer=v,model=m,gate_vectorizer=gv,gate=g,policies=policies)
 load=scope['records_from_metadata'];data={split:load('/tmp/'+split+'.pt',split) for split in ['validation_seen','validation_unseen']}
 with tempfile.TemporaryDirectory() as d:
  result=scope['verify_calibration_v2'](bundle,data,report['configs'],report,scope['metrics'],d)
  assert all(abs(r['difference'])<1e-8 for r in result.values())
 rows=data['validation_unseen'][:50]
 actual,_=scope['predict_calibration_v2'](bundle,rows,report['configs'])
 changed=[dict(r,actions=np.full((3,3),np.nan),domain='incorrect') for r in rows]
 altered,_=scope['predict_calibration_v2'](bundle,changed,report['configs'])
 assert all(np.array_equal(a,b) for a,b in zip(actual,altered))
 original=ROOT/'submission_measured_fast_experimental.zip'
 assert scope['digest'](original.read_bytes())=='831d56c7a79606806afacaf5a4eacabb06ca49c71f388eaecef3416fb0fd86a8'
 out=ROOT/'submission_measured_fast_v2_experimental.zip'
 with scope['zipfile'].ZipFile(out) as z:
  assert z.namelist()==['test.json'] and z.testzip() is None
  payload=json.loads(z.read('test.json'))
 episodes=payload['episodes'];assert payload['split']=='test' and len(episodes)==15303
 assert {r['episode_id'] for r in episodes}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
 arrays=[np.asarray(r['actions']) for r in episodes]
 assert all(a.ndim==2 and a.shape[1]==3 and len(a)>0 and np.isfinite(a).all() for a in arrays)
 motion=max(np.linalg.norm(a[:,:2],axis=1).max() for a in arrays);yaw=max(abs(a[:,2]).max() for a in arrays)
 assert motion<=2.45000001 and yaw<=np.pi+1e-9
 evidence=dict(confirmation_reproduced=result,baseline_zip_unchanged=True,changing_target_and_domain_does_not_change_inference=True,notebook_code_compiles=True,actual_test_episodes=15303,all_ids_once=True,max_translation=float(motion),max_abs_yaw=float(yaw),output_sha256=scope['digest'](out.read_bytes()),new_hidden_test_score_unknown=True)
 (ROOT/'reports/calibration_v2_verification.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
