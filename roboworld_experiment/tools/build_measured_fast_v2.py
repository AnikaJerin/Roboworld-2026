"""Keep a standalone fresh-Drive recipe for the supported measured calibration."""
import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
report=json.loads((ROOT/'reports/calibration_v2_measurement.json').read_text());assert report['supported_upgrade']
nb=json.loads((ROOT/'notebooks/SpatialForge_Measured_Fast_Routes.ipynb').read_text())
nb['metadata']['colab']['name']='SpatialForge_Measured_Fast_Routes_v2.ipynb'
header='''# SpatialForge — Measured Fast Routes v2
The previous ZIP scored **46.019226 on Codabench** (participant screenshot, submission 1068000). This v2 changes only route calibration, preserving the fitted route predictor and instruction classifier. Its own hidden-test score is unknown.

A heading adjustment and a partial adjustment toward a typical vehicle travel extent were selected on the same original tuning groups. Settings were frozen before comparing with the 46-point model on confirmation and remaining validation groups. The embedded report gives the exact paired scores and route-group bootstrap intervals. Public validation was examined during earlier work; these measurements are exploratory and are not a top-five or 60-point guarantee.

**CPU and a fresh Drive are sufficient. No previous files or GPU training are required.** The existing CPU recipe fits the route predictor in seconds locally; Colab/download times vary. This notebook stores fitted weights and outputs in Drive, while approximately 105MB metadata and 383MB test ZIP stay on temporary storage. It reproduces both baseline and v2 confirmation predictions before creating the new experimental ZIP. Nothing is submitted automatically.

Sources: [official task/scoring](https://github.com/roboworld2026/track1), [pinned public metadata](https://huggingface.co/datasets/fly1113/LCVN/tree/072ffe9f5e993d89c2b1ce4dceaede96945ba17b).
'''
nb['cells'][0]['source']=header.splitlines(True)
# Keep model recipe, cache identity, baseline score reproduction unchanged.
nb['cells']=nb['cells'][:7]
def code(s):
 ast.parse(s);nb['cells'].append(dict(cell_type='code',metadata={},source=s.splitlines(True),execution_count=None,outputs=[]))
code((ROOT/'spatialforge_v14/calibration_v2.py').read_text())
code('V2_MEASUREMENT=json.loads('+repr(json.dumps(report))+')\nCONFIGS=V2_MEASUREMENT[\'configs\']\nprint(json.dumps(V2_MEASUREMENT,indent=2))\nif REPRODUCE_CONFIRMATION:\n    V2_REPRODUCED=verify_calibration_v2(bundle,DATA,CONFIGS,V2_MEASUREMENT,metrics,STORE)\n    print(json.dumps(V2_REPRODUCED,indent=2))\n    assert all(abs(v[\'difference\'])<.5 for v in V2_REPRODUCED.values()),\'V2 reproduction differs. Inspect report before export.\'\n')
nb['cells'].append(dict(cell_type='markdown',metadata={},source=['## Export the new experimental ZIP\n','The original 46-point ZIP is preserved. This creates `submission_measured_fast_v2_experimental.zip`, with every test ID exactly once and finite bounded actions. The local measurements do not predict a hidden-test score.\n']))
code('''if GENERATE_EXPERIMENTAL_SUBMISSION:
    TEST_ROWS=test_instruction_rows(WORK)
    OUT=export_calibration_v2(bundle,TEST_ROWS,CONFIGS,STORE,V2_MEASUREMENT)
    print('Experimental ZIP:',OUT)
    from google.colab import files
    files.download(str(OUT))
''')
p=ROOT/'notebooks/SpatialForge_Measured_Fast_Routes_v2.ipynb';p.write_text(json.dumps(nb,indent=1));print(p)
