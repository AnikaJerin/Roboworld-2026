"""Export measured first-party model from official test instructions, never submits."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle
from pathlib import Path
import spatialforge_v14.fresh_routes as m
ROOT=Path(__file__).resolve().parents[1]
exec((ROOT/'spatialforge_v14/measured_domain.py').read_text(),m.__dict__)

def main():
 with open('/tmp/domain_route_bundle.pkl','rb') as f:v,model,gv,gate,policies,_=pickle.load(f)
 report=json.loads((ROOT/'reports/domain_route_measurement.json').read_text())
 bundle=dict(vectorizer=v,model=model,gate_vectorizer=gv,gate=gate,policies=policies,identity=m.digest((ROOT/'reports/domain_route_measurement.json').read_bytes()))
 work=Path('/tmp/spatialforge_measured_test');work.mkdir(exist_ok=True)
 rows=m.test_instruction_rows(work)
 out=m.export_fast_bundle(bundle,rows,ROOT,report)
 print(json.dumps(dict(output=str(out),episodes=len(rows),bytes=out.stat().st_size,sha256=m.digest(out.read_bytes())),indent=2))
if __name__=='__main__':main()
