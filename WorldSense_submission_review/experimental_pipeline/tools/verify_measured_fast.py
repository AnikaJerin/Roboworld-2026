"""Reproduce the measured policy via the portable notebook implementation."""
import ast,json,pickle,tempfile
from pathlib import Path
import numpy as np
import spatialforge_v14.fresh_routes as m
from tools.measure_domain_routes import variants,TAG
ROOT=Path(__file__).resolve().parents[1]
exec((ROOT/'spatialforge_v14/measured_domain.py').read_text(),m.__dict__)

def main():
 with open('/tmp/domain_route_bundle.pkl','rb') as f:v,model,gv,gate,policies,_=pickle.load(f)
 bundle=dict(vectorizer=v,model=model,gate_vectorizer=gv,gate=gate,policies=policies,identity='cpu-verification')
 differences=[]
 for split in ['seen','unseen']:
  rows=m.records_from_metadata('/tmp/validation_'+split+'.pt','validation_'+split)[::37]
  actual,prob=m.predict_fast_bundle(bundle,rows)
  y=model.predict(v.transform(r['instruction'] for r in rows));prob2=gate.predict_proba(gv.transform(r['instruction'] for r in rows))[:,1]
  assert np.array_equal(prob,prob2)
  for a,value,p in zip(actual,y,prob):
   expected=variants(value)[policies['unseen' if p>=.5 else 'seen']]
   differences.append(float(np.max(np.abs(a-expected))))
  altered=[dict(r,actions=np.ones((5,3))*500,group='unknown',domain='wrong') for r in rows]
  b,pp=m.predict_fast_bundle(bundle,altered)
  assert all(np.array_equal(x,y) for x,y in zip(actual,b)) and np.array_equal(prob,pp)
 assert max(differences)==0
 with tempfile.TemporaryDirectory() as d:
  rows=[dict(id=f'LCVN_test_{i:05d}',instruction='Drive straight along the dirt path and stop.') for i in range(1,15304)]
  path=m.export_fast_bundle(bundle,rows,d,dict(synthetic_test=True))
  with m.zipfile.ZipFile(path) as z:
   assert z.namelist()==['test.json'];payload=json.loads(z.read('test.json'));assert len(payload['episodes'])==15303
   for r in payload['episodes']:
    a=np.asarray(r['actions']);assert np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45000001
    assert abs(a[:,2]).max()<=np.pi+1e-9
 for cell in json.loads((ROOT/'notebooks/SpatialForge_Measured_Fast_Routes.ipynb').read_text())['cells']:
  if cell['cell_type']=='code':
   s=''.join(cell['source'])
   if not s.startswith('%'):ast.parse(s)
 report=dict(portable_policy_matches_measured_predictions=True,episodes_compared=len(differences),maximum_action_difference=max(differences),changing_reference_actions_and_true_domain_does_not_change_prediction=True,synthetic_complete_zip_15303_validated=True,notebook_code_compiles=True)
 (ROOT/'reports/measured_fast_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
