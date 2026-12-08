"""Build a checkpoint-only quality audit without re-running the v7 training loop."""
import pathlib,json,ast,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
v7=json.loads((root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
code7=[''.join(c['source']) for c in v7['cells'] if c['cell_type']=='code']
def find(prefix):return next(s for s in code7 if s.startswith(prefix))
def defs(path,names):
 s=path.read_text();tree=ast.parse(s)
 return '\n\n'.join(ast.get_source_segment(s,node) for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names)
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.strip().splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.strip().splitlines(True),execution_count=None,outputs=[]))
md('''# SpatialForge v8 — find the route-quality bottleneck before another training run

**Uses your existing v7 checkpoints. It does not train or overwrite either large model.** No `independent_validation.json` is required. It searches for the lost report, restores compatible saved weights, and diagnoses route-generation quality versus mode-selection quality on released validation labels.

Your submitted score is 34.920263, full-route fidelity 0.428748, and heading/turn fidelity 0.846167. These metrics point to route geometry as a major gap; they do not identify its cause. This notebook scores all four token-model hypotheses, the control head, and two simple blends. It compares the learned selector with a **validation-only oracle** (the best generated candidate after looking at its reference). The oracle is a finite-candidate diagnostic, not a usable test policy or a predicted leaderboard score.

If a much better hypothesis is already present but poorly selected, a reranker is a sensible next experiment. If all candidates remain poor, we need better route generation. A global XY-scale calibration is selected only on tuning groups and checked on separate confirmation groups. It is compared with the selected token policy, **not** the previous retrieval blend, so it cannot by itself prove a gain over 34.92.

Default: randomly sample 32 initial-image groups from each tuning/confirmation fold per official split, retaining all their instruction variants. This is a pilot diagnostic; set `GROUPS_PER_FOLD=0` for complete split coverage after reviewing the pilot. No test submission is generated. No 60+ score is claimed.
''')
code('%pip -q install "transformers==4.57.6" "scikit-learn>=1.3,<2" pillow tqdm requests safetensors huggingface_hub')
code('''from pathlib import Path
import os,json,io,pickle,hashlib,shutil,math,random,zipfile,gc,sqlite3,requests,tarfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm.auto import tqdm
from huggingface_hub import HfApi
from transformers import CLIPModel,CLIPProcessor,AutoTokenizer,AutoModel
from google.colab import drive
drive.mount('/content/drive')
MODEL_STORE=Path('/content/drive/MyDrive/SpatialForge_v7_fresh')
assert (MODEL_STORE/'runs').is_dir(), 'Mount the account containing the retained v7 model checkpoints.'
WORK=Path('/content/spatialforge_v8');WORK.mkdir(parents=True,exist_ok=True)
IMAGES=WORK/'images';IMAGES.mkdir(exist_ok=True)
# Only small diagnostic outputs persist here. No duplicate model checkpoints are saved.
REPORT_STORE=MODEL_STORE/'v8_diagnostics';REPORT_STORE.mkdir(exist_ok=True)
# Model feature caches are temporary/local by default to protect Drive quota.
STORE=WORK/'feature_cache';STORE.mkdir(exist_ok=True)
# Complete validation input databases are reusable and add approximately 1–2 GiB, depending on files.
PERSIST_VALIDATION_INPUTS=True
DRIVE=(MODEL_STORE/'v8_validation_inputs') if PERSIST_VALIDATION_INPUTS else (WORK/'validation_inputs')
DRIVE.mkdir(parents=True,exist_ok=True)
GROUPS_PER_FOLD=32
RUN_CHOICE={} # If several runs exist, set e.g. {'token':'token_<folder suffix>', 'control':'control_<folder suffix>'}.
POINTS=33;MAX_ACTIONS=64;MICROBATCH=4;SEED=2026
DATA_REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
print('Device:',DEVICE,'Temporary disk GiB:',round(shutil.disk_usage(WORK).free/1024**3,1))
assert shutil.disk_usage(WORK).free>6*1024**3
for base in [MODEL_STORE,Path('/content/spatialforge_v7')]:
    if not base.exists():continue
    for path in base.rglob('*validation*.json'):
        try:
            report=json.loads(path.read_text())
            print('Recovered report:',path)
            print(json.dumps(report,indent=2))
            destination=REPORT_STORE/('recovered_'+path.name)
            if path.resolve()!=destination.resolve():destination.write_text(json.dumps(report,indent=2))
        except (OSError,json.JSONDecodeError) as e:print('Unreadable report:',path,type(e).__name__)
print('A missing old report does not prevent checkpoint-only diagnostics.')
''')
code(find('class NumpyOnlyUnpickler'))
code((root/'spatialforge_v7/archive.py').read_text())
# load_records only, not training archive preparation/split construction.
s=find('def load_records');tree=ast.parse(s)
code(ast.get_source_segment(s,next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='load_records')))
code(find('def integrate('))
md('''## Restore public encoders and learned weights

Public encoder revisions come from the retained `model_revisions.json`; this is necessary because frozen encoder weights were omitted from the compact training checkpoint. This notebook reads `best.pt` or compatible backups, checks parameter names/shapes and finite values, and never initializes a new training run. Reports include the exact weights hash, selected checkpoint path and saved epoch.
''')
code('''revision_path=MODEL_STORE/'model_revisions.json'
assert revision_path.exists(), 'Restore model_revisions.json from your backup so the frozen encoders exactly match training.'
revisions=json.loads(revision_path.read_text())
CLIP_ID='openai/clip-vit-base-patch32';TEXT_ID='distilbert/distilbert-base-uncased'
CLIP_REV=revisions[CLIP_ID];TEXT_REV=revisions[TEXT_ID]
FEATURE_TAG=f'clip-spatial4x4-plus-cls-v1:{CLIP_REV}:transformers-4.57.6'
processor=CLIPProcessor.from_pretrained(CLIP_ID,revision=CLIP_REV,use_fast=False)
text_tokenizer=AutoTokenizer.from_pretrained(TEXT_ID,revision=TEXT_REV)
''')
# All feature helpers are pure definitions here. No model download/encoding is run prematurely.
code(defs(root/'spatialforge_v7/features.py',{'stream_hash','cache_features','encode_instruction','RouteDataset','collate_routes'}))
code((root/'spatialforge_v7/model.py').read_text())
code(find("METRIC_TAG='"))
code(defs(root/'spatialforge_v7/training.py',{'episode_metrics'} )+'\nMETRIC_NAMES='+repr(['score','sr','ate','rpe','full_route','heading_turn']))
code(defs(root/'spatialforge_v7/evaluation.py',{'blend_predictions','group_bootstrap'}))
metrics=defs(root/'spatialforge_v7/evaluation.py',{'cached_metrics'})
# Store only small persistent metric shards, not corpus features.
metrics=metrics.replace("directory=STORE/'metrics'/label", "directory=REPORT_STORE/'metric_shards'/label")
code(metrics)
code((root/'spatialforge_v8/diagnostics.py').read_text())
code('''control_model=PooledControl(POINTS,MAX_ACTIONS)
control_model,CONTROL_INFO=read_existing_checkpoint(control_model,'control')
encoder=AutoModel.from_pretrained(TEXT_ID,revision=TEXT_REV)
for p in encoder.parameters():p.requires_grad=False
for layer in encoder.transformer.layer[-2:]:
    for p in layer.parameters():p.requires_grad=True
token_model=TokenRoutePolicy(encoder,points=POINTS,modes=4,max_actions=MAX_ACTIONS)
token_model,TOKEN_INFO=read_existing_checkpoint(token_model,'token')
del encoder;gc.collect()
summary=dict(control=CONTROL_INFO,token=TOKEN_INFO)
(REPORT_STORE/'checkpoint_summary.json').write_text(json.dumps(summary,indent=2))
print('Checkpoints restored. No training has run.')
''')
md('''## Run a pilot oracle audit and calibration

Both complete validation archives must be scanned because prefix sampling can be biased by source/order. The old zero-padded `0000.jpg` issue is fixed. Only initial frames and metadata are retained. Completed input databases, candidate shards, and score batches resume across sessions. Large encoded feature matrices stay on temporary Colab disk.

The word **oracle** below means reference-aware scoring on labeled validation examples only. Do not interpret it as an achievable model score; no reference-aware candidate choice may be used for hidden test inference. Calibration selects one global rule/scale from tuning groups, then reports separate confirmation results.
''')
code('''V8_REPORT=diagnostic_run()
print(json.dumps(V8_REPORT,indent=2))
from google.colab import files
files.download(str(WORK/'v8_diagnostic.json'))
''')
md('''## Next decision

Share `v8_diagnostic.json` before starting another long training job. Large oracle-selection gaps justify testing a training-only reranker. Low candidate oracle scores indicate that candidate selection cannot repair the local generation gap; improving route-shape losses, model grounding, training coverage, or using a stronger feasible pretrained navigation model needs investigation. Global calibration alone is unlikely to turn a 34.92 method into 60.

No trained weights or source checkpoint files are modified. This diagnostic does not rebuild the previous route-retrieval blend and therefore cannot establish a score improvement over the submitted 34.920263 method. All reported performance here is local labeled-validation evidence, not CodaBench test results. Storage usage and synthetic logic are checked locally; actual v7 checkpoint inference and validation values must run in your Colab.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v8-audit-{i}'.encode()).hexdigest()[:12]
n=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v8_Checkpoint_Diagnostics.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
p=root/'notebooks/SpatialForge_v8_Checkpoint_Diagnostics.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
