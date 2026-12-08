"""Build a genuinely different frozen-VLM grounded route experiment with a stage budget."""
import pathlib,json,ast,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
v7=json.loads((root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
codes=[''.join(c['source']) for c in v7['cells'] if c['cell_type']=='code']
def find(prefix):return next(s for s in codes if s.startswith(prefix))
def defs(path,names):
 s=path.read_text();t=ast.parse(s)
 # AST node spans start at "def", excluding decorators. Preserve their source too.
 lines=s.splitlines(keepends=True)
 return '\n\n'.join(''.join(lines[min([x.lineno]+[d.lineno for d in x.decorator_list])-1:x.end_lineno]).rstrip() for x in t.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names)
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.strip().splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip().splitlines(True)))
md('''# SpatialForge v9 — jointly grounded vision-language features and explicit travel extent

**This is a new experiment, not a 60+ model claim.** The executed v8 report shows identical parent/refined weight hashes and zero gain. Unseen validation has SR 0.0370, ATE 2.9565, route fidelity 0.4060, and heading/turn fidelity 0.9563. Good heading with poor endpoint success motivates investigating distance/extent and domain generalization; it does not prove scale alone is responsible.

V9 replaces separate CLIP image and DistilBERT language features with a **jointly pretrained Qwen2.5-VL-3B-Instruct** representation of the actual image/instruction pair. It caches grounded features, then trains a small new route head that predicts dimensionless shape and logarithmic travel extent separately. Scene-conditioned scale calibration uses image-derived clusters fitted on training inputs, and released validation tuning labels for hyperparameter selection. Test-time scene assignment uses only initial image features, never the test ID or hidden target.

The 3B VLM stays frozen. This avoids repeatedly backpropagating through a large model on a free T4. The public pretrained weights must be downloaded locally; they are not copied into your Drive checkpoints. The new small head needs training because v7's head is incompatible with these features. V7 weights remain untouched and provide a reference comparison.

Start with `STAGE='pilot'`: 6,000 randomly hash-selected route groups (all their instruction styles), plus sampled validation image groups. If the pilot gives useful evidence, change to `STAGE='full'`. Existing per-example VLM features are reused, and a compatible smaller-stage head can warm-start the larger stage. Pilot evaluation does **not** generate a test submission. Actual T4 memory/time and real gains still require execution.
''')
code('%pip -q install "transformers==4.57.6" "accelerate>=1,<2" "bitsandbytes>=0.46,<1" "scikit-learn>=1.3,<2" "gdown>=5,<6" pillow tqdm requests safetensors huggingface_hub joblib')
code('''from pathlib import Path
import os,json,io,pickle,hashlib,shutil,math,random,zipfile,gc,sqlite3,requests,tarfile,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm.auto import tqdm
from huggingface_hub import HfApi
from transformers import AutoProcessor,AutoTokenizer,AutoModel,CLIPModel,CLIPProcessor
from google.colab import drive
drive.mount('/content/drive')
MODEL_STORE=Path('/content/drive/MyDrive/SpatialForge_v7_fresh')
assert (MODEL_STORE/'runs').is_dir(), 'Mount the Drive containing your retained v7 checkpoints for the reference comparison.'
NEW_STORE=MODEL_STORE/'v9_grounded';NEW_STORE.mkdir(exist_ok=True)
WORK=Path('/content/spatialforge_v9');WORK.mkdir(exist_ok=True)
IMAGES=WORK/'images';IMAGES.mkdir(exist_ok=True)
STORE=WORK/'legacy_clip_cache';STORE.mkdir(exist_ok=True)
REPORT_STORE=NEW_STORE
# Reuse the compact inputs already completed by v8. No raw TAR is stored.
DRIVE=MODEL_STORE/'v8_validation_inputs';DRIVE.mkdir(exist_ok=True)
STAGE='pilot'  # Change to 'full' only after reviewing the pilot report.
assert STAGE in {'pilot','full'}
MAX_TRAIN_ROUTE_GROUPS=6000 if STAGE=='pilot' else 0
VALIDATION_GROUPS_PER_FOLD=64 if STAGE=='pilot' else 0
HEAD_EPOCHS=20 if STAGE=='pilot' else 25
INTERNAL_SCORE_EXAMPLES=256 if STAGE=='pilot' else 512
HEAD_PATIENCE=4;HEAD_BATCH_SIZE=128;SAVE_EVERY_UPDATES=100
WARM_START_SMALLER_STAGE=True;NEW_RUN_SUFFIX=''
POINTS=33;MAX_ACTIONS=64;MICROBATCH=4;SEED=2026
DATA_REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'
V7_ALPHA=.5  # The actual old_selected_alpha in your supplied completed v8 report.
MIN_CONFIRM_GAIN=5.;SCENE_GROUPS=6
TARGET_VALIDATION_SCORE=60.
MIN_CALIBRATION_GROUPS=12;MIN_CALIBRATION_GAIN=1.
TEST_DRIVE_FILE_ID='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5u4A7v'
# Correct public file ID from the working v7 notebook.
TEST_DRIVE_FILE_ID='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v'
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
assert DEVICE=='cuda','Select an NVIDIA T4 runtime.'
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
assert shutil.disk_usage(WORK).free>16*1024**3
VLM_ID='Qwen/Qwen2.5-VL-3B-Instruct'
revision_file=NEW_STORE/'grounded_configuration.json'
previous=json.loads(revision_file.read_text()) if revision_file.exists() else {}
VLM_REV=previous.get('model_revision') or HfApi().model_info(VLM_ID).sha
GROUND_DIM=2048
MIN_PIXELS=64*28*28;MAX_PIXELS=128*28*28
USE_4BIT=False  # Frozen FP16 inference first; 4-bit is optional if needed and uses a separate feature namespace.
GROUND_SYSTEM='You are a visual navigation assistant. Relate the initial scene to the route instruction.'
GROUND_PREFIX='Consider the path, landmarks, turn order, relative directions and travel extent. Route instruction: '
GROUND_TAG=hashlib.sha256(json.dumps([VLM_ID,VLM_REV,MIN_PIXELS,MAX_PIXELS,USE_4BIT,GROUND_SYSTEM,GROUND_PREFIX,'nine-grounded-token-v1','transformers4.57.6']).encode()).hexdigest()
revision_file.write_text(json.dumps(dict(model=VLM_ID,model_revision=VLM_REV,feature_tag=GROUND_TAG,stage=STAGE,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS,four_bit=USE_4BIT),indent=2))
grounder=None;ground_processor=None
RUN_CHOICE={}
print('Stage:',STAGE,'GPU:',torch.cuda.get_device_name(),'local disk GiB:',round(shutil.disk_usage(WORK).free/1024**3,1))
print('The frozen VLM download uses local disk. Feature/checkpoint caches use Drive; monitor the quota before full expansion.')
''')
code(find('class NumpyOnlyUnpickler'))
code((root/'spatialforge_v7/archive.py').read_text())
s=find('def load_records');t=ast.parse(s)
code(ast.get_source_segment(s,next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='load_records')))
code(find('def integrate('))
code(find("METRIC_TAG='"))
# Checkpoint/model helpers for the exact v7 comparison; no old model is trained.
code((root/'spatialforge_v7/model.py').read_text())
code(defs(root/'spatialforge_v8/diagnostics.py',{'read_existing_checkpoint'}))
code('''source_revisions=json.loads((MODEL_STORE/'model_revisions.json').read_text())
CLIP_ID='openai/clip-vit-base-patch32';TEXT_ID='distilbert/distilbert-base-uncased'
CLIP_REV=source_revisions[CLIP_ID];TEXT_REV=source_revisions[TEXT_ID]
FEATURE_TAG=f'clip-spatial4x4-plus-cls-v1:{CLIP_REV}:transformers-4.57.6'
processor=CLIPProcessor.from_pretrained(CLIP_ID,revision=CLIP_REV,use_fast=False)
text_tokenizer=AutoTokenizer.from_pretrained(TEXT_ID,revision=TEXT_REV)
control_model=PooledControl(POINTS,MAX_ACTIONS)
control_model,CONTROL_INFO=read_existing_checkpoint(control_model,'control')
encoder=AutoModel.from_pretrained(TEXT_ID,revision=TEXT_REV)
for p in encoder.parameters():p.requires_grad=False
for layer in encoder.transformer.layer[-2:]:
    for p in layer.parameters():p.requires_grad=True
token_model=TokenRoutePolicy(encoder,points=POINTS,modes=4,max_actions=MAX_ACTIONS)
token_model,TOKEN_INFO=read_existing_checkpoint(token_model,'token')
for info in [CONTROL_INFO,TOKEN_INFO]:info['tag']=info['tag']+'_'+info['weights_hash'][:16]
assert TOKEN_INFO['weights_hash']=='5fe642ddc76a718f486dfe522869985311bc46123d0fd738735f7505e4d4331e', 'Reference checkpoint differs from your submitted v7 model; review RUN_CHOICE before comparing.'
del encoder;gc.collect()
print('V7 weights restored for comparison only. New grounded model features come from a different public VLM.')
''')
code(defs(root/'spatialforge_v7/features.py',{'stream_hash','cache_features','encode_instruction','RouteDataset','collate_routes'}))
code(defs(root/'spatialforge_v7/training.py',{'episode_metrics','predict_dataset'})+'\nMETRIC_NAMES='+repr(['score','sr','ate','rpe','full_route','heading_turn']))
eval_defs=defs(root/'spatialforge_v7/evaluation.py',{'blend_predictions','cached_prediction','cached_metrics','group_bootstrap','build_control_retrieval_bank','control_retrieval_prediction'})
eval_defs=eval_defs.replace("directory=STORE/'predictions'","directory=NEW_STORE/'reference_predictions'").replace("directory=STORE/'metrics'","directory=NEW_STORE/'metrics'")
# Reuse compatible v8/v7 prediction shards to avoid needless reference-model inference.
needle="        if not path.exists():\n            p,l=predict_dataset"
replace="""        if not path.exists():
            for source_root in [MODEL_STORE/'v8_refinement'/'predictions',MODEL_STORE/'predictions']:
                source=source_root/model_tag/(key+'.npz')
                if source.exists():
                    with np.load(source,allow_pickle=False) as prior:
                        assert prior['points'].shape==(len(part),POINTS,3) and np.isfinite(prior['points']).all()
                    shutil.copyfile(source,path);break
        if not path.exists():
            p,l=predict_dataset"""
assert needle in eval_defs;eval_defs=eval_defs.replace(needle,replace)
code(eval_defs)
md('''## New pretrained grounding and staged feature cache

Qwen processes the image and instruction jointly. The frozen model supplies one fused final-context token, four spatially pooled image tokens, and four ordered text-context tokens. The model is not asked to invent numeric route labels. Only the released training trajectories supervise the new route head.

Each content-keyed example is committed to a compact feature database; expanding from pilot to full does not invalidate completed encodings. Feature extraction runs one example at a time and reports measured time after its first 16 new examples. The 3B model is then unloaded before head training. FP16 and optional 4-bit feature sets use separate namespaces; keep the chosen mode fixed when resuming.
''')
code((root/'spatialforge_v9/grounding.py').read_text())
code('''def records_fingerprint(records):
    h=hashlib.sha256()
    for r in records:h.update(json.dumps([r['id'],r['image_hash'],r['instruction'],r['actions']],separators=(',',':')).encode())
    return h.hexdigest()
rows=load_records(prepare_archive('train',0),'train',86439)
# Exact old bank split is retained for matched v7 reference inference.
old_internal=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in rows])
train_indices=np.flatnonzero(~old_internal)
training_rows=pilot_rows(rows,MAX_TRAIN_ROUTE_GROUPS)
NEW_TRAIN_KEY=records_fingerprint(training_rows)
internal=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in training_rows])
fit_indices=np.flatnonzero(~internal);holdout_indices=np.flatnonzero(internal)
assert len(fit_indices)>1000 and len(holdout_indices)>=128
assert {training_rows[i]['image_hash'] for i in fit_indices}.isdisjoint({training_rows[i]['image_hash'] for i in holdout_indices})
NEW_SPLIT_KEY=hashlib.sha256(fit_indices.tobytes()+holdout_indices.tobytes()).hexdigest()
GROUND_FEATURES=grounded_features(training_rows)
unload_grounder()
print('Stage rows:',len(training_rows),'training:',len(fit_indices),'internal holdout:',len(holdout_indices))
''')
md('''## Train the shape-and-distance head

This is a new small head trained on jointly grounded features, not another modification of v7's loss. It separately supervises dimensionless route shape and log travel extent, includes length/heading supervision, and learns which hypothesis to select. The frozen 3B backbone is never trained here. Checkpoints retain optimizer/RNG/cursor state and compatible smaller-stage weights can warm-start a larger stage.
''')
code((root/'spatialforge_v9/model.py').read_text())
code((root/'spatialforge_v7/checkpoints.py').read_text())
code((root/'spatialforge_v9/training.py').read_text())
code('''dataset=GroundedDataset(training_rows,GROUND_FEATURES)
scale_bias=float(np.median([np.log(max(.01,np.linalg.norm(integrate(training_rows[i]['actions'])[:,:2],axis=-1).max())) for i in fit_indices]))
grounded_model=GroundedShapeScalePolicy(GROUND_DIM,points=POINTS,modes=4,max_actions=MAX_ACTIONS,scale_bias=scale_bias)
grounded_model,GROUND_INFO=train_grounded_head(grounded_model,dataset,fit_indices,holdout_indices)
print('Grounded head ready; frozen VLM remains unloaded.')
''')
md('''## Compare with v7 and calibrate travel extent using observable scene groups

Scene clusters are fitted without labels on the training image features only. Scales from 0.5× to 3× are selected separately for well-supported groups using validation tuning examples. This addresses a limitation of v8's single 0.8–1.2 global scale; it can correct different scene regimes without applying a hidden split label at test time. Too-small groups keep 1× scale. No gradient training uses validation trajectories.

Calibration and the final v7/new blend select on tuning groups, then score separate confirmation groups. The report includes raw extent ratios, reference and new scores, confidence intervals and a local 60-target indicator. The earlier confirmation sets have already been inspected, so repeated experiments can overfit them. Pilot evidence is provisional; full-stage export requires complete validation and meaningful gains on both splits.
''')
code((root/'spatialforge_v9/evaluation.py').read_text())
code('''SCENE_BUNDLE=fit_scene_groups(GROUND_FEATURES,training_rows,fit_indices)
# This cache is only for the exact old reference bank, not training the new model.
clip=CLIPModel.from_pretrained(CLIP_ID,revision=CLIP_REV).to(DEVICE).eval()
train_features=cache_features(rows)
del clip;gc.collect();torch.cuda.empty_cache()
V9_REPORT=validate_grounded()
from google.colab import files
files.download(str(WORK/'v9_validation.json'))
print('Pilot/full improvement check:',V9_REPORT['validation_pass'],'Full export ready:',V9_REPORT['export_ready'])
''')
md('''## Full-stage export

If the pilot shows a promising improvement, change `STAGE='full'` at the top and rerun. Per-example grounded caches are reused, and the compatible pilot head can warm-start full training. Full-stage confirmation requires a five-point gain, positive paired-group confidence bounds, and at least 60 local score on both splits before export. Passing this gate does not guarantee a 60+ test score. The ZIP contains only `test.json`; nothing is uploaded to CodaBench automatically.
''')
code((root/'spatialforge_v9/export.py').read_text())
md('''## Evidence and limits

Keep the current 34.920263 submission and retained v7 models. Share `v9_validation.json` from the pilot before spending the full-stage budget. Actual improvements, T4 memory/time and hidden-test score are unmeasured. The pretrained model is frozen: this upgrades the representation, but cannot guarantee sufficient grounding for this navigation benchmark.

Sources checked: [Qwen2.5-VL-3B model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [Transformers Qwen2.5-VL documentation](https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl), [WorldNav toolkit](https://github.com/roboworld2026/track1). Tests use tiny real Transformer configurations, synthetic records and the current notebook source; they do not establish actual model quality or full-size CUDA compatibility.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v9-grounded-{i}'.encode()).hexdigest()[:12]
n=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v9_Grounded_ShapeScale.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
p=root/'notebooks/SpatialForge_v9_Grounded_ShapeScale.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
