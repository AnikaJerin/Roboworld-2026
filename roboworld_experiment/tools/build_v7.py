"""Build the standalone notebook; it embeds every helper and needs no earlier notebook at runtime."""
import ast,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
reference=json.loads((root/'notebooks/SpatialForge_v5_T4_Resume.ipynb').read_text())
original_code=[''.join(c['source']) for c in reference['cells'] if c['cell_type']=='code']
def find(prefix):return next(s for s in original_code if s.startswith(prefix))
def functions(source,names):
 tree=ast.parse(source)
 return '\n\n'.join(ast.get_source_segment(source,node) for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names)
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.strip().splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=s.strip().splitlines(True)))
md('''# SpatialForge v7 — fresh-account training and evaluation

**Self-contained for Track 1 / Phase 2 on a Colab T4. No v3/v5/v6 checkpoint, transfer ZIP, or earlier notebook is required.** Start with an empty persistent folder in any Google account. Download this notebook, upload it to Colab, choose T4, mount that account's Drive, then run in order. Reconnecting to the same Drive resumes data preparation, feature shards, mini-epoch training cursors, and validation batches.

**60 is your target, not a promised or demonstrated score.** The historical best was 27.096260; the v5 submission scored 26.891357. This notebook makes a substantial architectural change, but its actual improvement must be measured. It trains a pooled-feature control from scratch, then a spatial-image/language-token Transformer policy with partial language-encoder fine-tuning and four alternative routes. A learned mode selector chooses a route at inference without access to reference targets. It avoids assuming the average of different possible routes is correct.

Training uses only released training targets and initial observations. The official validation splits are reserved for tuning/confirmation and do not enter gradient training. Hidden test targets, future test observations, and test-ID-to-route inference are not used. A local gain against the fresh control is not proof of a gain over your historical submitted v5 model.

This is an experiment designed for a T4, not a reproduction of the much larger official world models. Complete archive streaming transfers about 85 GB across train and validation, but only initial images/metadata are stored. Expect multiple sessions for preparation, training, and geometric scoring. Drive caches are compact; no raw video archive is retained. Exact completion time and peak T4 usage have not been measured.
''')
code('%pip -q install "transformers==4.57.6" "scikit-learn>=1.3,<2" "gdown>=5,<6" pillow tqdm requests safetensors huggingface_hub')
code('''from pathlib import Path
import os,json,io,tarfile,pickle,hashlib,shutil,math,random,zipfile,gc,sqlite3,requests
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm.auto import tqdm
from huggingface_hub import HfApi
from google.colab import drive
drive.mount('/content/drive')
# A new folder is created automatically. No old checkpoint upload is requested.
STORE=Path('/content/drive/MyDrive/SpatialForge_v7_fresh')
STORE.mkdir(parents=True,exist_ok=True)
DRIVE=STORE
WORK=Path('/content/spatialforge_v7');WORK.mkdir(parents=True,exist_ok=True)
IMAGES=WORK/'images';IMAGES.mkdir(exist_ok=True)
SEED=2026
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE=='cuda':torch.cuda.manual_seed_all(SEED)
assert DEVICE=='cuda', 'Select Runtime > Change runtime type > T4 GPU, then rerun.'
print('GPU:',torch.cuda.get_device_name(),'Available local disk GiB:',round(shutil.disk_usage(WORK).free/1024**3,1))
assert shutil.disk_usage(WORK).free>12*1024**3, 'At least 12 GiB temporary disk is needed for compact local feature matrices.'
DATA_REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'
POINTS=33
MAX_ACTIONS=64  # Current model limit, not asserted as the official competition maximum.
MODEL_VERSION='spatial-token-bestof4-v1'
NEW_RUN_SUFFIX=''  # Change only to explicitly start a separate training run.
MICROBATCH=4
ACCUMULATE=8
TOKEN_EPOCHS=12
CONTROL_EPOCHS=20
PATIENCE=3
SAVE_EVERY_UPDATES=100
INTERNAL_SCORE_EXAMPLES=128
MIN_CONFIRM_GAIN=2.0  # Desired local gain on BOTH confirmation splits, not a test-score guarantee.
EXPORT_ONLY_IF_VALIDATED=True
TEST_DRIVE_FILE_ID='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v'
(STORE/'configuration.json').write_text(json.dumps(dict(model=MODEL_VERSION,data_revision=DATA_REVISION,microbatch=MICROBATCH,accumulate=ACCUMULATE,seed=SEED),indent=2))
''')
md('''## Compact data preparation, with automatic cursor resume

Only initial images and trajectory metadata are kept. A committed cursor and its data are saved together. If a session disconnects, rerunning continues from the last committed TAR boundary. Full archive preparation is required: no 12,000-record pilot cap. The helper rejects ignored Range requests instead of corrupting the compact database. NumPy-only pickle loading restricts what record metadata can instantiate.
''')
code(find('class NumpyOnlyUnpickler'))
prep=functions(find('import sqlite3, requests'),{'prepare_archive'})
# Return only the database path, no old-session state.
code(prep)
code('''def load_records(db,split,expected):
    records=[];failures=[]
    query="SELECT a.parent,a.blob,b.blob FROM parts a JOIN parts b ON a.parent=b.parent WHERE a.name='0.jpg' AND b.name='traj_data.pkl' ORDER BY a.parent"
    with sqlite3.connect(db) as con:
        done=con.execute("SELECT value FROM state WHERE key='complete'").fetchone()
        assert done and done[0]=='1', 'Archive not complete; rerun preparation.'
        for parent,image_blob,meta_blob in tqdm(con.execute(query),desc='Loading '+split):
            try:
                metadata=NumpyOnlyUnpickler(io.BytesIO(meta_blob)).load()
                actions=local_actions(metadata)
                text=metadata['instruction']
                assert isinstance(text,str) and text.strip()
                image_hash=hashlib.sha256(image_blob).hexdigest()
                image=IMAGES/(image_hash+'.jpg')
                if not image.exists():image.write_bytes(image_blob)
                records.append(dict(id=parent,image=str(image),image_hash=image_hash,instruction=text.strip(),actions=actions.tolist()))
            except Exception as e:failures.append(dict(id=parent,error=str(e)))
    (STORE/(split+'_rejected.json')).write_text(json.dumps(failures,indent=2))
    assert len(records)==expected, f'{split}: recovered {len(records)} of {expected} expected records. Inspect rejection report and input schema; do not silently train on partial data.'
    return records

def records_fingerprint(records):
    h=hashlib.sha256()
    for r in records:h.update(json.dumps([r['id'],r['image_hash'],r['instruction'],r['actions']],separators=(',',':')).encode())
    return h.hexdigest()

train_db=prepare_archive('train',0)
rows=load_records(train_db,'train',86439)
TRAIN_KEY=records_fingerprint(rows)
# Keep all instruction variants sharing an initial image in the same internal fold.
internal=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in rows])
train_indices=np.flatnonzero(~internal);internal_indices=np.flatnonzero(internal)
assert len(train_indices)>1000 and len(internal_indices)>128
assert {rows[i]['image_hash'] for i in train_indices}.isdisjoint({rows[i]['image_hash'] for i in internal_indices})
SPLIT_KEY=hashlib.sha256(train_indices.tobytes()+internal_indices.tobytes()).hexdigest()
print('Complete training records:',len(rows),'Gradient-training rows:',len(train_indices),'Internal holdout:',len(internal_indices))
''')
geometry=functions(find('POINTS=33'),{'integrate','targets'})+'\n\n'+functions(find('def decode_actions'),{'decode_actions'})
code(geometry)
md('''## Cache spatial image tokens and the pooled control features

CLIP supplies a CLS token plus a 4×4 spatial grid, rather than one pooled image vector for the main policy. Identical initial images are encoded once. Shards persist on Drive; large matrices are assembled into local memory-mapped files in bounded batches. The pooled control intentionally uses CLIP's old 77-token text representation. The new policy receives all instruction tokens through ordered windows and a partly trainable DistilBERT encoder.
''')
code((root/'spatialforge_v7/features.py').read_text())
code('''train_features=cache_features(rows)
train_dataset=RouteDataset(rows,train_features)
print('Unique images:',len(train_features['vision']),'Spatial matrix:',train_features['vision'].shape)
print('Longest instruction window count:',max(len(x) for x in train_dataset.tokens))
del clip;gc.collect();torch.cuda.empty_cache()
''')
md('''## Train the control and the new policy

The new policy fine-tunes the last two DistilBERT layers and learns a small cross-attention route decoder. Four route hypotheses use a best-of-four training loss plus learned mode classification; inference selects by the learned mode scores. XY shape error is normalized by reference route span during training, so large-scale routes do not dominate every minibatch. Length and heading are supervised too. This is a plausible design change, not an established performance result.

Checkpoints contain trainable weights, optimizer, AMP scaler, next-sample cursor, RNG state, and data/split/model fingerprints. Frozen public weights are reloaded at pinned revisions. Each save is validated locally, checked byte-for-byte after copying to Drive, and keeps a previous readable checkpoint. No checkpoint is required on a fresh run. If every existing checkpoint is damaged, the notebook stops clearly; changing `NEW_RUN_SUFFIX` explicitly starts a separate run while keeping data/features reusable.

Microbatch 4 with accumulation 8 is the conservative default. Smaller microbatches can reduce GPU use, but change the suffix before changing training hyperparameters for a controlled new experiment. Colab has not been benchmarked for this architecture yet.
''')
code((root/'spatialforge_v7/model.py').read_text())
metrics=(root/'vendor/worldnav_metrics.py').read_text()
code("METRIC_TAG='"+hashlib.sha256(metrics.encode()).hexdigest()+"'\n"+metrics)
code((root/'spatialforge_v7/checkpoints.py').read_text())
code((root/'spatialforge_v7/training.py').read_text())
code('''# The control is trained here; this is not a dependency on a historical v5 checkpoint.
control_model=PooledControl(POINTS,MAX_ACTIONS)
control_model,CONTROL_INFO=train_model(control_model,train_dataset,train_indices,internal_indices,'control',CONTROL_EPOCHS)

encoder=AutoModel.from_pretrained(TEXT_ID,revision=TEXT_REV)
for parameter in encoder.parameters():parameter.requires_grad=False
for layer in encoder.transformer.layer[-2:]:
    for parameter in layer.parameters():parameter.requires_grad=True
token_model=TokenRoutePolicy(encoder,points=POINTS,modes=4,max_actions=MAX_ACTIONS)
# Runtime shape/gradient checks occur before the long training loop.
sample=collate_routes([train_dataset[train_indices[0]],train_dataset[train_indices[1]]])
token_model=token_model.to(DEVICE)
with torch.no_grad():
    output=token_model(sample['vision'].to(DEVICE),sample['input_ids'].to(DEVICE),sample['attention_mask'].to(DEVICE))
    assert output[0].shape==(2,4,POINTS,3) and torch.isfinite(output[0]).all()
print('Main model shape check passed; trainable parameters:',sum(p.numel() for p in token_model.parameters() if p.requires_grad))
del sample,output
# Remove the extra encoder reference; the model retains its own reference.
del encoder
token_model,TOKEN_INFO=train_model(token_model,train_dataset,train_indices,internal_indices,'token',TOKEN_EPOCHS)
''')
md('''## Independent official validation and a measured improvement check

Both full released validation splits are prepared. Their targets never enter training. Image-hash groups split each into tuning and confirmation halves; only tuning selects a model blend. Confirmation reports per-split composite Score and paired image-group bootstrap confidence intervals against the fresh pooled control. By default, both splits need a positive confidence lower bound and at least a two-point mean gain before test export.

Prediction shards and metric batches persist independently so long scoring runs can resume. Prediction caches include a hash of the actual trained weights. A passing local comparison does not predict a 60 test score, prove a gain over the historical v5 weights, or guarantee top five. Repeated experiments can eventually overfit confirmation data too; retain the full reports.
''')
code((root/'spatialforge_v7/evaluation.py').read_text())
code('''VALIDATION_REPORT=run_independent_validation()
print('Saved report:',STORE/'independent_validation.json')
print('Test export enabled by measured local improvement:',VALIDATION_REPORT['validation_pass'])
''')
md('''## Test inputs and submission export

The initial test bundle link is inherited from your previously working notebook; verify it against the official Track 1 toolkit if access fails. Test reference trajectories are withheld and are not read. The notebook checks all 15,303 expected IDs and exports only `test.json` inside `submission_v7.zip`. ZIP structure checks do not establish trajectory quality. Nothing is uploaded to CodaBench automatically.

If the local improvement check fails, the default stops export and preserves `independent_validation.json` for analysis. Exporting a candidate despite a failed check is possible only by explicitly setting `EXPORT_ONLY_IF_VALIDATED=False`; doing so creates no evidence that it is better.
''')
code((root/'spatialforge_v7/export.py').read_text())
md('''## What to share after the run

Share `independent_validation.json`, the final per-epoch training lines, and any crash traceback. Do not describe this as a proven substantial score improvement until those results exist. No files from an earlier account are required; for later portability, copy this notebook's `SpatialForge_v7_fresh` Drive folder into the new account and set `STORE` to that folder.

Official references: [Track 1 toolkit and submission contract](https://github.com/roboworld2026/track1), [LCVN implementation](https://github.com/UWMILab/LCVN), [CLIP documentation](https://huggingface.co/docs/transformers/model_doc/clip), [DistilBERT model](https://huggingface.co/distilbert/distilbert-base-uncased). Released metric calculations are embedded from the toolkit demonstration retrieved November 14, 2026.

Verification scope: notebook syntax and synthetic model/gradient/checkpoint/geometry tests are checked locally. Actual public-data training, T4 peak memory/runtime, independent validation scores, and CodaBench performance have not been measured by the assistant.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v7-{i}'.encode()).hexdigest()[:12]
n=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v7_Fresh_T4.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
p=root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
