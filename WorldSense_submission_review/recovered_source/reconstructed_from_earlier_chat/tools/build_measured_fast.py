"""Bundle the measured route policy into a fresh-drive, CPU-only Colab."""
import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
base=(ROOT/'spatialforge_v14/fresh_routes.py').read_text();fast=(ROOT/'spatialforge_v14/measured_domain.py').read_text();metric=(ROOT/'vendor/worldnav_metrics.py').read_text()
measurement=json.loads((ROOT/'reports/domain_route_measurement.json').read_text());audit_path=ROOT/'reports/domain_route_audit.json';audit=json.loads(audit_path.read_text()) if audit_path.exists() else None
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):
 if not s.startswith('%'):ast.parse(s)
 cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))
md('''# SpatialForge — Measured Fast Route Calibration
**Actual local public-validation measurement; not a promised hidden-test score or top-five result.**

The first 768-episode confirmation measured **seen 38.54 / unseen 59.76**, compared with the identical uncalibrated text model's **38.55 / 29.43**. These are different episodes/evaluation sets from v9's **36.340085 hidden-test score**, so they do not prove a win over v9.

This model learns routes from public training instructions/actions, then uses a small instruction classifier to choose a motion calibration. Vehicle-like requests use longer, less-turning routes; other requests keep the original learned geometry. The classifier never receives the true test domain, actions, goal, image metadata or other test queries. Calibration and classifier fitting use only predetermined validation tuning groups; confirmation is kept apart within this experiment. Public validation has been inspected in earlier experiments, so this is exploratory evidence.

**Fresh Drive and CPU are sufficient.** No old files, checkpoint, GPU, BGE embedding run or Qwen download is needed. The model fit took 15 seconds on the local machine used for measurement; Colab runtime/download times can differ. Downloads are approximately 105MB of public metadata and 383MB of official test inputs. Model/cache/submission files go to a new Drive folder; large archives remain on temporary Colab storage.

Run from the top. The notebook reproduces the confirmation scores before making an explicitly experimental submission ZIP. It never submits automatically. The ZIP has all 15,303 IDs and only `test.json`.

Sources: [official task and metric](https://github.com/roboworld2026/track1), [public metadata pinned revision](https://huggingface.co/datasets/fly1113/LCVN/tree/072ffe9f5e993d89c2b1ce4dceaede96945ba17b).''')
code("%pip -q install 'scikit-learn==1.7.2' 'gdown>=5.2,<6' pillow requests tqdm joblib threadpoolctl")
code('''import os,pathlib,json,time,numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(limits=2)
from google.colab import drive
drive.mount('/content/drive')
WORK=pathlib.Path('/content/spatialforge_measured_fast');WORK.mkdir(exist_ok=True)
STORE=pathlib.Path('/content/drive/MyDrive/SpatialForge_measured_fast');STORE.mkdir(parents=True,exist_ok=True)
REPRODUCE_CONFIRMATION=True
GENERATE_EXPERIMENTAL_SUBMISSION=True
''')
code(base)
code(fast)
code("import types\nmetrics=types.ModuleType('official_metrics')\nexec("+repr(metric)+",metrics.__dict__)\nMEASUREMENT=json.loads("+repr(json.dumps(measurement))+')\nAUDIT=json.loads('+repr(json.dumps(audit))+')\nprint(json.dumps(dict(confirmation=MEASUREMENT[\'confirmation\'],remaining_route_audit=AUDIT),indent=2))')
code('''DATA=fetch_metadata(WORK)
bundle=fit_fast_bundle(DATA,STORE,MEASUREMENT)
print('Fixed measured policies:',bundle['policies'])
if REPRODUCE_CONFIRMATION:
    REPRODUCED=verify_fast_confirmation(bundle,DATA,metrics,STORE,MEASUREMENT)
    print(json.dumps(REPRODUCED,indent=2))
    assert all(abs(v['difference'])<.5 for v in REPRODUCED.values()),'Validation reproduction differs materially. Inspect report before exporting.'
atomic_json(STORE/'measured_evidence.json',dict(measurement=MEASUREMENT,audit=AUDIT,hidden_test_score_unknown=True,paired_v9_comparison=False))
''')
md('''## Generate the experimental ZIP
This exports the exact frozen policy measured above, not a policy chosen using test answers. It does not assert a 60-point overall score or a win over v9. Your existing best submission remains evidence of its own hidden-test result; the new submission is an experiment with measured public-validation support.

Leave this cell running until the ZIP download starts. If a session ends, run the notebook from the top using the same Drive account; the fitted model is cached. No multi-day training is performed.''')
code('''if GENERATE_EXPERIMENTAL_SUBMISSION:
    TEST_ROWS=test_instruction_rows(WORK)
    OUT=export_fast_bundle(bundle,TEST_ROWS,STORE,MEASUREMENT)
    print('Experimental ZIP:',OUT,'MiB:',round(OUT.stat().st_size/1024**2,2))
    from google.colab import files
    files.download(str(OUT))
''')
path=ROOT/'notebooks/SpatialForge_Measured_Fast_Routes.ipynb'
path.write_text(json.dumps(dict(cells=cells,metadata=dict(colab=dict(name=path.name),kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5),indent=1));print(path)
