"""Cold-fit the standalone notebook code and reproduce measured confirmation scores."""
import json,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT/'notebooks/SpatialForge_Measured_Fast_Routes.ipynb').read_text());scope={}
# Execute bundled runtime and metric/evidence cells, without Colab/UI/download cells.
for i in [3,4,5]:exec(''.join(nb['cells'][i]['source']),scope)
load=scope['records_from_metadata'];data={n:load('/tmp/'+n+'.pt',n) for n in scope['EXPECTED']}
with tempfile.TemporaryDirectory() as directory:
 model=scope['fit_fast_bundle'](data,directory,scope['MEASUREMENT'])
 report=scope['verify_fast_confirmation'](model,data,scope['metrics'],directory,scope['MEASUREMENT'])
 assert all(abs(v['difference'])<1e-8 for v in report.values()),report
 (ROOT/'reports/measured_fast_cold_reproduction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
