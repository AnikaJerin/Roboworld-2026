"""Package a no-training rescue experiment using only the retained v11 artifacts."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=json.loads((ROOT/'notebooks/SpatialForge_v11_FreshDrive_Navigation.ipynb').read_text())
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.strip().splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip().splitlines(True)))
def old(i):return ''.join(source['cells'][i]['source'])
def defs(text,names):
 lines=text.splitlines(True)
 return '\n\n'.join(''.join(lines[min([n.lineno]+[d.lineno for d in n.decorator_list])-1:n.end_lineno]) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names)

md('''# SpatialForge v13 — existing v11 checkpoint inference rescue

**NO TRAINING. NO v7/v9 checkpoints required.** Use the completed `SpatialForge_v11_fresh` folder already retained in Drive. This is a bounded experiment, **not a verified 60+ model**. Your best measured competition submission remains v9 at 36.340085; v11 scored 28.909814 and v12 ZIP-only scored 36.180313.

V13 tests a new possibility before spending more training time: the existing final v11 checkpoint may outperform its older selected backup, and better sampling or sample selection may outperform the four-sample, twelve-step v11 inference. The public Tiresias method motivates testing diverse proposal/selection separately; this notebook does **not** reproduce Tiresias or claim its results. It uses your existing v11 model only.

The default pilot uses 32 image groups per split (usually about 96 instructions each), at most TWO existing weight sets, and a 45-minute generation budget per call. It compares the original inference, 32 samples/32 steps, learned scoring, posterior medoids, central means, and zero-noise generation. These are candidate settings, not proven improvements. Completed sampling banks persist across interruption. **No optimizer, gradient update, or training checkpoint write occurs.** Model download, data reconstruction, scoring and test inference are additional work, so 45 minutes is not a guarantee for the whole notebook.

The exact previously evaluated v11 backup is located by a parameter hash before a large model download. Compact seen/unseen inputs are restored from `raw_parts`. Missing validation inputs can be rebuilt with `ALLOW_VALIDATION_DOWNLOAD=True`: this streams the corresponding public archive (seen 7.4 GB, unseen 20.3 GB) and retains initial frames/metadata only. No full video TAR is stored and no training inputs are downloaded. Use the same configuration and pretrained revision as v11.
''')
code(old(1))
setup=old(2).replace("PERSIST.mkdir(parents=True,exist_ok=True)","assert PERSIST.is_dir(),'Mount the Drive containing your completed SpatialForge_v11_fresh folder'")
setup=setup.replace("WORK=Path('/content/spatialforge_v11')","WORK=Path('/content/spatialforge_v13')")
setup=setup.replace("print('No old experiment is needed. Data and trainable checkpoints persist here; public model weights stay on local Colab disk.')","print('Existing v11 checkpoints and validation inputs required. No training will run.')")
setup+='''
NEW_STORE=PERSIST/'v13_inference';NEW_STORE.mkdir(exist_ok=True)
BASELINE_HASH='818134ac0c083fea335daaf493fb45d3ea58bddb065b87af663cf36376c2d1a8'
MAX_CHECKPOINTS=2
PILOT_IMAGE_GROUPS_PER_SPLIT=32
PILOT_SECONDS=45*60
NEW_SAMPLES=32;NEW_STEPS=32
FORCE_EXPERIMENTAL_EXPORT=False
ALLOW_VALIDATION_DOWNLOAD=True  # Only missing seen/unseen data; never train.tar.
DISTANCE_SCALE=1.5;LENGTH_SCALE=1.25  # Fixed settings from your completed v11_validation.json.
METHODS=['original','critic','mean','medoid','value_medoid','central_mean','zero']
METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
'''
code(setup)
code(old(3))
code(old(4))
code('_v13_download_validation_raw=prepare_raw  # Preserve the existing resumable validation downloader before the read-only wrapper.')
code('''configuration=json.loads((PERSIST/'configuration.json').read_text())
for key,value in dict(model_version=MODEL_VERSION,model_id=MODEL_ID,data_revision=DATA_REVISION,points=POINTS,max_actions=MAX_ACTIONS,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS,max_context=MAX_CONTEXT,lora_rank=LORA_RANK,lora_last_layers=LORA_LAST_LAYERS,head_width=HEAD_WIDTH,route_unit=ROUTE_UNIT,seed=SEED,system_prompt=SYSTEM_PROMPT).items():
    assert configuration[key]==value,'Different v11 setting: '+key
MODEL_REV=configuration['model_revision']
CONFIG_TAG=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
INFERENCE_TAG=hashlib.sha256(json.dumps([CONFIG_TAG,4,12,'flow-euler-length-alternatives-v1']).encode()).hexdigest()
''')
for i in [6,7,8,12,13,14]:code(old(i))
code(defs(old(16),{'record_seed'}))
code(defs((ROOT/'spatialforge_v12/fast_upgrade.py').read_text(),{'cap_actions','fast_metrics'}).replace('def cap_actions(', 'def range_safe_actions(').replace('def fast_metrics(', 'def range_safe_metrics(').replace('integrate(cap_actions(', 'integrate(range_safe_actions('))
code(defs(old(17),{'test_records'}))
code((ROOT/'spatialforge_v13/inference_rescue.py').read_text())
md('''## Read-only preflight — before the 3B model download

The checkpoint saved with the highest historical score does not necessarily contain those historical best weights. V13 compares actual parameter hashes and reports each file's stored epoch/offset; it does not infer quality from its filename. The v11 baseline hash is pinned to your supplied validation report. All source checkpoints remain untouched.
''')
code('''SAVED_MODELS=inspect_saved_models()
RUN_TAG=SAVED_MODELS[0]['run_tag']
print(json.dumps(SAVED_MODELS,indent=2))
VALIDATION_ROWS={s:load_split(s) for s in ['val_seen','val_unseen']}
print('Compact validation data complete. Source checkpoint files will not be changed.')
''')
md('''## Load the existing model for inference only

Select T4 for this cell. Public pretrained weights are downloaded to LOCAL runtime disk, then your saved navigation weights are loaded. The model loader enables PEFT's original compatibility settings, but every forward pass below runs under inference mode. No training cell from v11 is included.
''')
code('''assert DEVICE=='cuda','Select an NVIDIA T4 for inference; CPU preflight does not load the 3B model.'
model,nav_processor=build_navigation_model()
BANK_TAG=hashlib.sha256(json.dumps([MODEL_REV,CONFIG_TAG,INFERENCE_TAG,NEW_SAMPLES,NEW_STEPS,METHODS,'v13-bank-v1',torch.__version__,torch.cuda.get_device_name(0)]).encode()).hexdigest()
''')
md('''## Run the short paired pilot

Selection maximizes the minimum tuning gain across the two splits. Confirmation uses other image groups; all paraphrases/shared starting images stay together. Each route uses only its own initial image and instruction, with independent sampling seeds. No instructions are shared between test episodes. Old public validation has been inspected already, so these partitions are a practical diagnostic, not a pristine benchmark.

If the budget is reached, rerun this cell to reuse saved banks. **If the pilot does not reach 60, do not run the full data or export simply because a small improvement occurred.** Save the report and keep v9 as your best submission. Local points are not guaranteed to transfer to hidden test episodes.
''')
code('''V13_REPORT=run_inference_pilot()
if V13_REPORT is not None:
    print('Paired pilot improvement:',V13_REPORT['validation_pass'],'Local 60 target:',V13_REPORT['local_60_target_met'])
''')
md('''## Full validation — disabled unless the pilot supports the target

This requires an explicit change to `RUN_FULL_VALIDATION=True`, and the pilot must show confirmed improvement and 60 on both confirmation splits. No training happens. Full validation and later test sampling can still need substantial inference time; use pilot timing to judge the cost. Banks resume after interruption. Do not confuse inference time with retraining.
''')
code('''RUN_FULL_VALIDATION=False
if RUN_FULL_VALIDATION:
    assert V13_REPORT is not None and V13_REPORT['validation_pass'] and V13_REPORT['local_60_target_met'],'Stop: pilot has not justified a 60-target full inference run.'
    PILOT_IMAGE_GROUPS_PER_SPLIT=0
    full_report=run_inference_pilot()
    if full_report is not None:V13_REPORT=full_report
''')
md('''## Submission — standard gate and explicit experimental export

Default export requires full local validation supporting improvement and the 60 target. If you explicitly want the pilot candidate anyway, set `FORCE_EXPERIMENTAL_EXPORT=True`: the report stays unchanged and the filename/provenance mark the output experimental. No score is guaranteed. Validation and submission use the same selected checkpoint, calibration, selection method, local action conversion, and conservative 2.45 m translation cap. Only the selected method is generated at export, so a selected zero-noise route does not repeat the 32-sample search. The public test ZIP is about 383 MB. Nothing is uploaded to CodaBench automatically.
''')
code('''OUT=None
if V13_REPORT is not None and (V13_REPORT['export_ready'] or FORCE_EXPERIMENTAL_EXPORT):
    OUT=export_inference_rescue(V13_REPORT,force=FORCE_EXPERIMENTAL_EXPORT)
else:
    print('No submission generated. Keep your 36.340085 v9 entry. The 60 target has not been demonstrated by this experiment.')
''')
md('''## What has and has not been verified

Notebook syntax, NumPy selection/action checks and gate logic can be checked locally. Full-size CUDA sampling speed, GPU memory and actual navigation gains are unmeasured until you execute the pilot. The original v11 model architecture already ran on your T4, but a larger inference sample bank is new. Do not delete v11 source checkpoints or your v9 submission.

Sources: [WorldNav toolkit](https://github.com/roboworld2026/track1), [Tiresias paper](https://arxiv.org/abs/2611.10392), [Tiresias implementation](https://github.com/UWMILab/Tiresias). Tiresias is motivation for separating proposal generation and selection; its checkpoints or reported scores are not included here. The paper's aggregate metrics are not a verified WorldNav composite score.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v13-inference-{i}'.encode()).hexdigest()[:12]
n=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v13_NoTraining_Rescue.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
for i,c in enumerate(cells):
 if c['cell_type']=='code':
  text=''.join(c['source'])
  if not text.startswith('%'):compile(text,f'cell-{i}','exec')
p=ROOT/'notebooks/SpatialForge_v13_NoTraining_Rescue.ipynb';p.write_text(json.dumps(n,indent=1));print(p,'cells:',len(cells))
