"""Build a standalone notebook: all runtime code and exact public metric bundled."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):
    if not s.lstrip().startswith('%'):ast.parse(s)
    cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))
md('''# SpatialForge v14 — Fresh Drive / No Training
This is an **unmeasured experiment**, not a promised 60-point submission. The best observed test score remains **v9: 36.340085**. No paired v9 validation predictions are available, so this notebook cannot claim to beat v9.

Select **T4 GPU**, then run from the top. No v7/v9/v11 folder, checkpoint or upload is needed. Public training metadata supplies a route library; a frozen BGE encoder retrieves candidates; a frozen Qwen3-VL-4B model selects a route using the initial RGB and instruction. It never trains a large model. A small candidate diagnostic runs before loading the visual model. If its candidates are poor, stop instead of committing another long run.

Only metadata, embeddings, selected initial images and prediction caches go to Drive. Model weights stay on the temporary Colab disk. Validation still scans the 7.4GB/20.3GB remote TARs to find requested images; these TARs are not saved to Drive. No large training TAR is downloaded. All pilot scores use the bundled official public metric and the same range-limited actions as export. A pilot is not full validation or a hidden-test guarantee.

Sources: [official toolkit](https://github.com/roboworld2026/track1), [public metadata](https://huggingface.co/datasets/fly1113/LCVN/tree/072ffe9f5e993d89c2b1ce4dceaede96945ba17b), [BGE model](https://huggingface.co/BAAI/bge-base-en-v1.5), [Qwen model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).''')
code("%pip -q install 'transformers==4.57.6' 'accelerate>=1.10,<2' 'bitsandbytes>=0.48,<0.50' 'scikit-learn>=1.6,<1.9' 'gdown>=5.2,<6' pillow requests tqdm")
code('''import os, pathlib, json, hashlib, gc, torch
from google.colab import drive
drive.mount('/content/drive')
WORK=pathlib.Path('/content/spatialforge_v14');WORK.mkdir(exist_ok=True)
STORE=pathlib.Path('/content/drive/MyDrive/SpatialForge_v14_fresh');STORE.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']=str(WORK/'hf_cache')
assert torch.cuda.is_available(), 'Select Runtime → Change runtime type → T4 GPU.'
PILOT_GROUPS=32  # 96 episodes per domain, about half for untouched confirmation.
ALLOW_LOW_CEILING_EXPERIMENT=False
FORCE_EXPERIMENTAL_EXPORT=False
print('GPU:',torch.cuda.get_device_name(0));print('Persistent folder:',STORE)
''')
source=(ROOT/'spatialforge_v14/fresh_routes.py').read_text();metric=(ROOT/'vendor/worldnav_metrics.py').read_text()
code(source)
code("import types\nmetrics=types.ModuleType('official_worldnav_metrics')\nexec("+repr(metric)+",metrics.__dict__)\nprint('Bundled metric SHA256:',hashlib.sha256("+repr(metric)+".encode()).hexdigest())")
md('''## Public route metadata and instruction retrieval
This downloads approximately 105MB of metadata, with a pinned checksum and a restricted loader. Its reconstructed actions matched all 10,806 original seen-validation records locally within 0.000001. Three instruction styles of one physical route are grouped together. Validation actions are used only to score predictions; the retrieval bank contains training records only.''')
code('''DATA=fetch_metadata(WORK)
train=DATA['training']
PILOT={s:pilot_rows(DATA['validation_'+s],PILOT_GROUPS) for s in ['seen','unseen']}
TRAIN_EMBEDDINGS,TEXT_INFO=encode_text(train,STORE)
PILOT_EMBEDDINGS={s:encode_text(rows,STORE)[0] for s,rows in PILOT.items()}
bank=RouteBank(train,TRAIN_EMBEDDINGS)
print('Training routes:',len({r['group'] for r in train}),'instructions:',len(train))
DIAGNOSTIC=candidate_diagnostic(bank,PILOT,PILOT_EMBEDDINGS,metrics,STORE)
print(json.dumps(DIAGNOSTIC,indent=2))
''')
md('''## Stop early if this candidate library cannot support the target
The diagnostic chooses routes with the known validation answer, solely to inspect candidate coverage. It is not a deployable score. A weak ceiling means visual selection alone is unlikely to reach the target. The default stops before loading the visual model if either small domain diagnostic is below 60. Set the override only if you explicitly want to study a weak candidate bank.''')
code('''assert ALLOW_LOW_CEILING_EXPERIMENT or all(v['candidate_selection_oracle']>=60 for v in DIAGNOSTIC.values()), 'Candidate diagnostic below 60. Stop here: this experiment does not support the target. No training or test submission has started.'
IMAGES={s:initial_images(rows,'val_'+s,STORE) for s,rows in PILOT.items()}
selector=VisualSelector(STORE)
# A measured smoke test before the complete pilot.
import time
s='seen';r=PILOT[s][0];ids=bank.candidates(r,PILOT_EMBEDDINGS[s][0]);t=time.monotonic()
choice=selector.select(r,ids,bank,IMAGES[s][r['id']]);seconds=time.monotonic()-t
print('Smoke-test route option:',choice,'seconds:',round(seconds,2))
print('Single-query timing only; cached first queries and hardware can change total time.')
''')
md('''## Bounded validation pilot
Scores four policies: first retrieved route, a coherent route medoid, a three-route mean, and frozen visual selection. Select on tuning image groups only; report separate confirmation groups for each domain. This is still a small pilot and does not establish improvement over v9. Results and visual selections are cached to resume after interruption.''')
code('''RESULTS={s:evaluate_pilot(bank,rows,PILOT_EMBEDDINGS[s],IMAGES[s],selector,metrics,STORE/s) for s,rows in PILOT.items()}
V14_REPORT=select_policy(RESULTS,STORE)
V14_REPORT['text_model']=TEXT_INFO
V14_REPORT['visual_model_revision']=selector.revision
atomic_json(STORE/'v14_validation.json',V14_REPORT)
print(json.dumps(V14_REPORT,indent=2))
from google.colab import files
files.download(str(STORE/'v14_validation.json'))
''')
md('''## Optional experimental submission
Default export is blocked because this notebook has only a pilot. Inspect the report first. An explicit experimental export requires `FORCE_EXPERIMENTAL_EXPORT=True` in the settings cell (or set it below). This does not change validation flags or establish a 60-point score. It downloads official test inputs and creates only `test.json` in the ZIP, with all 15,303 IDs and valid action ranges. It never submits automatically.

Export runs in 20-minute chunks. Rerun its cell until a download link appears. After a disconnected session, run from the top with the same Drive folder; saved embeddings and model decisions are reused. The frozen models reload, but no training is performed.''')
code('''assert FORCE_EXPERIMENTAL_EXPORT, 'Inspect v14_validation.json first. Experimental export requires FORCE_EXPERIMENTAL_EXPORT=True.'
TEST_ROWS=test_inputs(WORK)
TEST_EMBEDDINGS,_=encode_text(TEST_ROWS,STORE)
OUT=export_submission(TEST_ROWS,TEST_EMBEDDINGS,bank,selector,V14_REPORT,STORE,force=FORCE_EXPERIMENTAL_EXPORT,budget_minutes=20)
if OUT is not None:
    print('Experimental ZIP:',OUT)
    from google.colab import files
    files.download(str(OUT))
''')
notebook=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v14_FreshDrive_NoTraining.ipynb'),kernelspec=dict(display_name='Python 3',language='python',name='python3'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
path=ROOT/'notebooks/SpatialForge_v14_FreshDrive_NoTraining.ipynb';path.write_text(json.dumps(notebook,indent=1));print(path)
