"""Export only after a supported paired audit; preserve the 46.019226 ZIP."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle
from pathlib import Path
import spatialforge_v14.fresh_routes as core
ROOT=Path(__file__).resolve().parents[1]
exec((ROOT/'spatialforge_v14/measured_domain.py').read_text(),core.__dict__)
exec((ROOT/'spatialforge_v14/calibration_v2.py').read_text(),core.__dict__)

def main():
 report=json.loads((ROOT/'reports/calibration_v2_measurement.json').read_text());assert report['supported_upgrade']
 original=ROOT/'submission_measured_fast_experimental.zip';sha=core.digest(original.read_bytes());assert sha=='831d56c7a79606806afacaf5a4eacabb06ca49c71f388eaecef3416fb0fd86a8'
 with open('/tmp/domain_route_bundle.pkl','rb') as f:vec,model,gv,gate,policies,_=pickle.load(f)
 bundle=dict(vectorizer=vec,model=model,gate_vectorizer=gv,gate=gate,policies=policies)
 # Baseline configuration must be identical to the original decoder before changing parameters.
 records=core.records_from_metadata('/tmp/validation_unseen.pt','validation_unseen')[::97]
 values=model.predict(vec.transform(r['instruction'] for r in records))
 for v in values:
  a=core.fast_policy(v,'learned_s2.5_h0.5');b=core.apply_calibration(v,core.calibration_policies('unseen')['current_vehicle'])
  assert core.np.array_equal(a,b)
 rows=core.test_instruction_rows('/tmp/spatialforge_measured_test')
 out=core.export_calibration_v2(bundle,rows,report['configs'],ROOT,report)
 assert core.digest(original.read_bytes())==sha
 with core.zipfile.ZipFile(out) as z:
  assert z.namelist()==['test.json'] and z.testzip() is None
  episodes=json.loads(z.read('test.json'))['episodes'];assert len(episodes)==15303
  assert {e['episode_id'] for e in episodes}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
 print(json.dumps(dict(output=str(out),sha256=core.digest(out.read_bytes()),episodes=len(episodes),baseline_zip_unchanged=True),indent=2))
if __name__=='__main__':main()
