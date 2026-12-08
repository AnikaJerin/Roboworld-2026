"""Build a self-contained full-library route-ranking notebook for a retained-v7 Drive."""
import ast, hashlib, json, pathlib
root=pathlib.Path(__file__).resolve().parents[1]
v7=json.loads((root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
codes=[''.join(c['source']) for c in v7['cells'] if c['cell_type']=='code']
def find(prefix):return next(s for s in codes if s.startswith(prefix))
def definitions(path,names):
    source=path.read_text();lines=source.splitlines(keepends=True)
    return '\n\n'.join(''.join(lines[min([n.lineno]+[d.lineno for d in n.decorator_list])-1:n.end_lineno]).rstrip() for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names)
cells=[]
def md(source):cells.append(dict(cell_type='markdown',metadata={},source=source.strip().splitlines(True)))
def code(source):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.strip().splitlines(True)))
md('''# SpatialForge v10 — full training-route library and task-trained candidate selection

**An experimental route-ranking system, not a demonstrated 60+ model.** Your measured v9 pilot improved unseen confirmation from 34.28 to 38.40 but regressed seen from 33.29 to 30.36. It trained on 4,500 instructions; v7 used roughly 82,000. The official toolkit also states that unseen validation is TartanDrive, a source absent from training. Those are material limits on the previous experiment, not proof that more v9 training will reach 60.

V10 uses **all eligible training instructions and routes by default**, a BGE sentence encoder for language retrieval, CLIP scene similarity, explicit turn-order cues, distinct-route retrieval, six travel scales, and a trainable image/language/route value critic. It chooses an actual coherent candidate rather than averaging nearest routes. Gradient training uses released TRAIN targets only. V7 stays unchanged and is a real fallback option.

The first experiment is an **official-metric candidate-ceiling diagnostic** on a small tuning sample. It uses labels to ask whether ANY proposed candidate could achieve 60. That oracle is explicitly not an inference method or test score. If even its upper confidence bound is below 60, training stops by default because a selector cannot fix missing candidates. This check can save another fruitless training run.

Use a **T4 and the Drive with your retained v7 `runs/` and `model_revisions.json`**. No v8/v9 models, Qwen downloads, or lost validation report are required. Existing compact raw databases are read through checked LOCAL copies. New feature/teacher/candidate caches use immutable verified shards, never a feature SQLite database on mounted Drive. Do not delete v7 weights.

This notebook requires actual Colab execution. Its CPU/tiny-model checks do not establish ranking quality, full T4 speed, a 60+ result, or top-five rank.
''')
code('%pip -q install "transformers==4.57.6" "huggingface-hub>=0.34,<1" "scikit-learn>=1.3,<2" "gdown>=5,<6" pillow tqdm requests safetensors scipy')
code('''from pathlib import Path
import os,json,io,pickle,hashlib,shutil,math,random,zipfile,gc,sqlite3,requests,tarfile,time,tempfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm.auto import tqdm
from scipy.stats import spearmanr
from huggingface_hub import HfApi
from transformers import AutoTokenizer,AutoModel,CLIPModel,CLIPProcessor
from google.colab import drive
drive.mount('/content/drive')
MODEL_STORE=Path('/content/drive/MyDrive/SpatialForge_v7_fresh')
assert (MODEL_STORE/'runs').is_dir(),'Mount the Drive with retained v7 checkpoints.'
V10_STORE=MODEL_STORE/'v10_route_ranker';V10_STORE.mkdir(exist_ok=True)
WORK=Path('/content/spatialforge_v10');WORK.mkdir(exist_ok=True)
IMAGES=WORK/'images';IMAGES.mkdir(exist_ok=True)
DRIVE=WORK/'raw_inputs';DRIVE.mkdir(exist_ok=True)
# Same runtime: reuse v9's existing LOCAL CLIP cache. Fresh runtime: rebuild locally.
prior=Path('/content/spatialforge_v9/legacy_clip_cache')
STORE=prior if prior.is_dir() else WORK/'legacy_clip_cache';STORE.mkdir(exist_ok=True)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
assert DEVICE=='cuda','Select a T4 GPU runtime.'
SEED=2026;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
POINTS=33;MAX_ACTIONS=64;MICROBATCH=4
DATA_REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'
CANDIDATES=24;SCALES=[.5,.75,1.,1.5,2.,3.]
RANK_BATCH=32;RANK_EPOCHS=16;RANK_PATIENCE=4;SAVE_EVERY_UPDATES=100
NEW_RUN_SUFFIX=''
# All TRAIN queries are prepared; the 5% image-group holdout is excluded from fitting/library.
# Official validation is NEVER used for critic gradient training.
VALIDATION_GROUPS_PER_PART=64  # 0 enables full validation after the sampled experiment.
PROBE_IMAGE_GROUPS=12
STOP_ON_LOW_CANDIDATE_CEILING=True
TARGET_SCORE=60.;MIN_CONFIRM_GAIN=2.;V7_ALPHA=.5
FORCE_EXPERIMENTAL_EXPORT=False  # Set True only to explicitly export a failed/sampled experiment.
TEST_DRIVE_FILE_ID='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v'
CANDIDATE_VERSION='v10-diverse-bge-clip-cues-v1'
TEACHER_VERSION='v10-dfrechet17-time-heading-approx-v1'
CRITIC_VERSION='v10-full-train-listwise-route-value-v1'
BGE_ID='BAAI/bge-base-en-v1.5';BGE_DIM=768;BGE_BATCH=32
configuration_file=V10_STORE/'encoder_configuration.json'
config=json.loads(configuration_file.read_text()) if configuration_file.exists() else {}
BGE_REV=config.get('revision') or HfApi().model_info(BGE_ID,token=False).sha
SEMANTIC_TAG=hashlib.sha256(json.dumps([BGE_ID,BGE_REV,'normalized-cls-ordered-windows510-stride384-v1']).encode()).hexdigest()
configuration_file.write_text(json.dumps(dict(model=BGE_ID,revision=BGE_REV,semantic_tag=SEMANTIC_TAG),indent=2))
bge_model=None;bge_tokenizer=None;RUN_CHOICE={}
assert shutil.disk_usage(WORK).free>20*1024**3,'Need at least 20 GiB local disk for checked raw copies and local matrices.'
print('GPU:',torch.cuda.get_device_name(),'local disk GiB:',round(shutil.disk_usage(WORK).free/1024**3,1))
print('Keep the same Drive/configuration to resume. All eligible training rows are used; no 4,500-example cap.')
''')
code(find('class NumpyOnlyUnpickler'))
code((root/'spatialforge_v7/archive.py').read_text().replace('def prepare_archive(', 'def stream_v10_archive('))
code('''_stream_archive_v10=stream_v10_archive
def prepare_archive(split,limit=0):
    # Mounted-Drive SQLite is never our active writer. Reuse only a checked local copy.
    local=DRIVE/(split+'_initial_only.sqlite')
    expected={'train':86439,'val_seen':10806,'val_unseen':4500}[split]
    if not local.exists():
        roots=[MODEL_STORE/'v8_validation_inputs',MODEL_STORE,MODEL_STORE/'v10_prepared_inputs']
        for source_root in roots:
            source=source_root/local.name
            if not source.exists():continue
            temporary=local.with_suffix('.copying')
            shutil.copyfile(source,temporary)
            try:
                with sqlite3.connect('file:'+str(temporary)+'?mode=ro',uri=True) as con:
                    assert con.execute('PRAGMA quick_check').fetchall()==[('ok',)]
                    row=con.execute("SELECT value FROM state WHERE key='complete'").fetchone()
                    assert row and row[0]=='1'
                    revision=con.execute("SELECT value FROM state WHERE key='revision'").fetchone()
                    assert revision and revision[0]==DATA_REVISION
                    count=con.execute("SELECT COUNT(*) FROM parts a JOIN parts b ON a.parent=b.parent WHERE a.name='0.jpg' AND b.name='traj_data.pkl'").fetchone()[0]
                    assert count==expected
                os.replace(temporary,local);globals().setdefault('_V10_INPUT_SOURCE_CHECKED',set()).add(split);print('Reusing checked local copy:',source);break
            except (sqlite3.DatabaseError,AssertionError) as error:
                print('Source retained; this raw cache was not usable:',source,type(error).__name__)
                temporary.unlink(missing_ok=True)
    result=_stream_archive_v10(split,limit)
    # If no complete persistent copy existed, persist one verified snapshot after preparation.
    existing=split in globals().setdefault('_V10_INPUT_SOURCE_CHECKED',set())
    if not existing:
        destination=MODEL_STORE/'v10_prepared_inputs'/local.name;destination.parent.mkdir(exist_ok=True)
        temporary=destination.with_suffix('.upload');shutil.copyfile(local,temporary)
        assert stream_hash(local)==stream_hash(temporary)
        os.replace(temporary,destination)
        globals()['_V10_INPUT_SOURCE_CHECKED'].add(split)
    return result
''')
code((root/'spatialforge_v10/features.py').read_text())
source=find('def load_records');node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='load_records')
code(ast.get_source_segment(source,node))
code(find('def integrate('))
code(find("METRIC_TAG='"))
code((root/'spatialforge_v7/model.py').read_text())
code(definitions(root/'spatialforge_v8/diagnostics.py',{'read_existing_checkpoint'}))
code('''revisions=json.loads((MODEL_STORE/'model_revisions.json').read_text())
CLIP_ID='openai/clip-vit-base-patch32';TEXT_ID='distilbert/distilbert-base-uncased'
CLIP_REV=revisions[CLIP_ID];TEXT_REV=revisions[TEXT_ID]
FEATURE_TAG=f'clip-spatial4x4-plus-cls-v1:{CLIP_REV}:transformers-4.57.6'
processor=CLIPProcessor.from_pretrained(CLIP_ID,token=False,revision=CLIP_REV,use_fast=False)
text_tokenizer=AutoTokenizer.from_pretrained(TEXT_ID,token=False,revision=TEXT_REV)
control_model,CONTROL_INFO=read_existing_checkpoint(PooledControl(POINTS,MAX_ACTIONS),'control')
encoder=AutoModel.from_pretrained(TEXT_ID,token=False,revision=TEXT_REV)
for parameter in encoder.parameters():parameter.requires_grad=False
for layer in encoder.transformer.layer[-2:]:
    for parameter in layer.parameters():parameter.requires_grad=True
token_model,TOKEN_INFO=read_existing_checkpoint(TokenRoutePolicy(encoder,points=POINTS,modes=4,max_actions=MAX_ACTIONS),'token')
assert TOKEN_INFO['weights_hash']=='5fe642ddc76a718f486dfe522869985311bc46123d0fd738735f7505e4d4331e','Reference weights differ from your measured v7 model.'
assert CONTROL_INFO['weights_hash']=='d6890675a171bbe389274729ff2c2d2f49b5cd46c380a1fda4941fb8ee31abb4','Reference control weights differ.'
for info in [CONTROL_INFO,TOKEN_INFO]:info['tag']+='_'+info['weights_hash'][:16]
del encoder;gc.collect()
''')
code(definitions(root/'spatialforge_v7/features.py',{'stream_hash','cache_features','encode_instruction','RouteDataset','collate_routes'}))
code(definitions(root/'spatialforge_v7/training.py',{'episode_metrics','predict_dataset'})+'\nMETRIC_NAMES='+repr(['score','sr','ate','rpe','full_route','heading_turn']))
evaluation=definitions(root/'spatialforge_v7/evaluation.py',{'blend_predictions','cached_prediction','cached_metrics','group_bootstrap','build_control_retrieval_bank','control_retrieval_prediction'})
evaluation=evaluation.replace("directory=STORE/'predictions'","directory=V10_STORE/'reference_predictions'").replace("directory=STORE/'metrics'","directory=V10_STORE/'metrics'")
code(evaluation)
code((root/'spatialforge_v10/candidates.py').read_text())
code((root/'spatialforge_v10/critic.py').read_text())
code((root/'spatialforge_v7/checkpoints.py').read_text())
code((root/'spatialforge_v10/evaluation.py').read_text())
md('''## Prepare the complete training library, then check candidate coverage

The route library excludes the internal held-out initial-image groups. Query retrieval additionally excludes the query's exact image group and all its instruction variants, so training examples cannot simply retrieve their own route. Training ranker supervision is generated from TRAIN targets only. The diagnostic below uses a small **validation tuning** subset to measure the ceiling of the fixed candidate generator. Confirmation and audit groups do not select candidates with their labels.

If a split's diagnostic upper confidence bound is below 60, the next cell stops before training by default. That result would call for a better candidate generator or navigation-adapted backbone; it would not justify claiming that extra epochs will solve the task. `candidate_diagnostic.json` is saved even when stopped. Sampled bounds are exploratory, not a mathematical bound on the full dataset.
''')
code('''rows=load_records(prepare_archive('train',0),'train',86439)
heldout=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in rows])
train_indices=np.flatnonzero(~heldout);rank_holdout=np.flatnonzero(heldout)
assert {rows[i]['image_hash'] for i in train_indices}.isdisjoint({rows[i]['image_hash'] for i in rank_holdout})
TRAIN_FINGERPRINT=v10_digest([(r['image_hash'],r['instruction'],r['actions']) for r in rows])
train_semantics=semantic_features(rows);unload_bge()
train_features=reference_features(rows)
train_images=np.array(train_features['image'][train_features['row_to_image']],dtype=np.float32)
LIBRARY=make_route_library(rows,train_indices,train_semantics,train_features)
print('Library:',len(LIBRARY['routes']),'distinct TRAIN routes;',len(LIBRARY['text']),'TRAIN instruction documents')
VALIDATION_SETS=prepare_v10_validation()
LIBRARY_DIAGNOSTIC=audit_route_library(VALIDATION_SETS)
from google.colab import files
files.download(str(V10_STORE/'candidate_diagnostic.json'))
if LIBRARY_DIAGNOSTIC['stop_before_training']:
    raise RuntimeError('The sampled candidate ceiling does not support the 60 target on both splits. Training stopped to save your GPU budget. Inspect candidate_diagnostic.json; oracle choices cannot be submitted.')
''')
md('''## Train the small route-value model on all eligible training queries

No v7/v9 main model is retrained. The critic learns to rank distinct candidate routes and their travel scales using image/language inputs and route geometry. Its listwise labels use a fast approximate discrete Fréchet/heading/time-boundary score. This is explicitly **not** the official continuous metric; the diagnostic reports its agreement with official metrics. Final validation and export decisions use the official implementation.

This stage uses all training queries and a fixed 5% image-group holdout; there is no 4,500-row pilot cap. It can still need multiple sessions. Immutable candidate/teacher shards and verified optimizer/RNG/cursor checkpoints are reused after interruption. Do not change scales, batch size or source revisions while resuming a run.
''')
code('''TRAIN_DOCUMENTS=candidate_documents(rows,train_semantics,train_images,LIBRARY,'train')
TRAIN_TEACHERS=ranking_teachers(rows,TRAIN_DOCUMENTS,LIBRARY,'train')
critic,CRITIC_INFO=train_route_critic(RouteValueCritic(BGE_DIM),rows,train_semantics,train_images,TRAIN_DOCUMENTS,LIBRARY,TRAIN_TEACHERS,train_indices,rank_holdout)
print('Training complete; v7 source checkpoints remain unchanged.')
''')
md('''## Select on tuning only; score confirmation and audit separately

The policy list includes the unchanged v7 reference. It may choose a new-route blend, distance scale, and an input-only scene-support threshold, using tuning scores only. The chosen policy is then frozen before scoring the separate confirmation and audit groups. New partitions do not undo prior inspection of these public splits.

Start with the sampled evaluation. If the report supports improvement, set `VALIDATION_GROUPS_PER_PART=0` and rerun validation preparation/diagnostic and this validation cell for complete official splits. The unchanged training library and critic checkpoints can be reused. Default export requires full validation, positive confidence bounds and at least a two-point gain on both confirmation/audit parts of both splits, plus local scores of 60 or more. None of that guarantees a hidden-test score.
''')
code('''V7_BANK=build_control_retrieval_bank()
V10_REPORT=validate_v10(VALIDATION_SETS)
from google.colab import files
files.download(str(V10_STORE/'v10_validation.json'))
''')
md('''## Generate a Phase 2 ZIP

Default export respects the measured-validation gate. For an explicitly requested unvalidated experiment, set `FORCE_EXPERIMENTAL_EXPORT=True` and rerun only the export cell. The original report remains unchanged and export provenance records the override. The ZIP contains only `test.json`, covers all 15,303 IDs and is downloaded; the notebook does not upload it to CodaBench.
''')
code((root/'spatialforge_v10/export.py').read_text())
md('''## Research, evidence and limits

- [Official toolkit](https://github.com/roboworld2026/track1): complete-route scoring, train/unseen source separation and submission schema.
- [LCVN paper](https://arxiv.org/html/2603.26741v1): navigation-adapted autoregressive/world-model approaches; its published LCVN-Uni training used four 80 GB A100s. This notebook does not reproduce that training on a free T4.
- [BGE model card](https://huggingface.co/BAAI/bge-base-en-v1.5): sentence embedding retrieval, normalized CLS pooling. It is not a navigation-trained policy.

No official trained navigation checkpoint with a verified 60 competition Score was established during this audit. The route critic and candidate generator are a new experimental design. Their actual T4 memory/time, validation performance and hidden-test Score remain unmeasured locally. Passing local structural/tiny-model tests is not evidence of a leaderboard improvement. Retain your best submitted result.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v10-route-ranker-{i}'.encode()).hexdigest()[:12]
notebook=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v10_Route_Ranker.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
path=root/'notebooks/SpatialForge_v10_Route_Ranker.ipynb';path.write_text(json.dumps(notebook,indent=1));print(path)
