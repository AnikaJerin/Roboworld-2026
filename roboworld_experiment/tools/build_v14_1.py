"""Package fresh-Drive and existing-runtime paths for the small supervised readout."""
import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
base=(ROOT/'spatialforge_v14/fresh_routes.py').read_text();patch=(ROOT/'spatialforge_v14/fast_improvement.py').read_text()
run='''required=['train','TRAIN_EMBEDDINGS','PILOT','PILOT_EMBEDDINGS','bank','metrics','STORE']
missing=[name for name in required if name not in globals()]
assert not missing,'Run the v14 metadata/embedding cell first. Missing: '+', '.join(missing)
UPGRADE_STORE=STORE/'supervised_geometry';UPGRADE_STORE.mkdir(parents=True,exist_ok=True)
geometry_model=fit_geometry(train,TRAIN_EMBEDDINGS,UPGRADE_STORE)
V14_1_REPORT=evaluate_improvement(bank,geometry_model,PILOT,PILOT_EMBEDDINGS,metrics,UPGRADE_STORE)
print(json.dumps(V14_1_REPORT,indent=2))
print('Paired improvement over original v14 baselines:',V14_1_REPORT['confirmation_beats_all_v14_baselines_both_domains'])
print('60 on both pilot confirmation domains:',V14_1_REPORT['confirmation_60_both_domains'])
from google.colab import files
files.download(str(UPGRADE_STORE/'v14_1_validation.json'))
'''
(ROOT/'notebooks/SpatialForge_v14_1_Upgrade_Cell.py').write_text('# Paste this complete file into ONE NEW cell after your v14 diagnostic.\n# No need to rerun embeddings or override the failed oracle gate.\n'+patch+'\n'+run)
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s):
 if not s.startswith('%'):ast.parse(s)
 cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
md('''# SpatialForge v14.1 — Small supervised geometry model
**No measured claim of beating v9 or reaching 60 yet.** V14's first retrieval diagnostic failed on unseen routes. This revision learns route geometry from the public training actions, searches 64 distinct training routes at three distance scales, and evaluates direct, reranked and blended predictions. Large pretrained encoders remain frozen; no visual model is loaded.

**Already ran v14?** Use `SpatialForge_v14_1_Upgrade_Cell.py` as a new cell in that runtime. It reuses the existing embeddings and skips the failed oracle gate. No new download is needed for that path.

**Fresh Drive?** Select T4 and run this notebook from the top. It needs no earlier project files. The roughly eight-minute embedding run observed in your v14 session is repeated only if that cache is absent. The small readout fit has not been timed on your T4; it uses a linear solve, not a multi-day gradient-training run.

Validation actions are used only for scoring/tuning, never to generate a query's prediction. Model regularization is selected using training route groups only. Official validation route groups are split into tuning and confirmation; these public validation data have been examined in earlier experiments, so confirmation is exploratory. This does not prove generalization or a hidden-test score. Three old v14 policies are retained as paired baselines.

Sources: [official task and metric](https://github.com/roboworld2026/track1), [public metadata](https://huggingface.co/datasets/fly1113/LCVN/tree/072ffe9f5e993d89c2b1ce4dceaede96945ba17b), [BGE encoder](https://huggingface.co/BAAI/bge-base-en-v1.5).''')
code("%pip -q install 'transformers==4.57.6' 'scikit-learn>=1.6,<1.9' 'gdown>=5.2,<6' pillow requests tqdm")
code('''import os,pathlib,json,hashlib,torch
from google.colab import drive
drive.mount('/content/drive')
WORK=pathlib.Path('/content/spatialforge_v14');WORK.mkdir(exist_ok=True)
STORE=pathlib.Path('/content/drive/MyDrive/SpatialForge_v14_fresh');STORE.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']=str(WORK/'hf_cache')
assert torch.cuda.is_available(),'Select T4 for the initial embedding run.'
PILOT_GROUPS=32
FORCE_EXPERIMENTAL_EXPORT=False
''')
code(base)
metric=(ROOT/'vendor/worldnav_metrics.py').read_text()
code("import types\nmetrics=types.ModuleType('official_metrics')\nexec("+repr(metric)+",metrics.__dict__)")
code('''DATA=fetch_metadata(WORK);train=DATA['training']
PILOT={s:pilot_rows(DATA['validation_'+s],PILOT_GROUPS) for s in ['seen','unseen']}
TRAIN_EMBEDDINGS,TEXT_INFO=encode_text(train,STORE)
PILOT_EMBEDDINGS={s:encode_text(rows,STORE)[0] for s,rows in PILOT.items()}
bank=RouteBank(train,TRAIN_EMBEDDINGS)
''')
code(patch)
code(run)
md('''## Optional experimental export
Inspect `v14_1_validation.json` first. If confirmation does not improve both domains, the method has not established an improvement. None of these results is a paired comparison with v9. No 60-point test score is promised.

Set `FORCE_EXPERIMENTAL_EXPORT=True` only to request an experimental ZIP. Export is resumable in 20-minute chunks and never uploads a submission. Re-run the cell until the complete ZIP downloads. The ZIP contains only `test.json`, with all 15,303 IDs and bounded finite local actions.''')
code('''assert FORCE_EXPERIMENTAL_EXPORT,'Inspect the report first. Experimental export requires FORCE_EXPERIMENTAL_EXPORT=True.'
TEST_ROWS=test_inputs(WORK)
TEST_EMBEDDINGS,_=encode_text(TEST_ROWS,STORE)
OUT=export_improvement(TEST_ROWS,TEST_EMBEDDINGS,bank,geometry_model,V14_1_REPORT,UPGRADE_STORE,force=True)
if OUT is not None:
    from google.colab import files
    files.download(str(OUT))
''')
path=ROOT/'notebooks/SpatialForge_v14_1_Supervised_Geometry.ipynb'
path.write_text(json.dumps(dict(cells=cells,metadata=dict(colab=dict(name=path.name),kernelspec=dict(display_name='Python 3',language='python',name='python3'),accelerator='GPU'),nbformat=4,nbformat_minor=5),indent=1));print(path)
