"""Build a fresh-drive, resumable multimodal-adapter navigation experiment."""
import ast,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
v7=json.loads((root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
codes=[''.join(c['source']) for c in v7['cells'] if c['cell_type']=='code']
def find(prefix):return next(s for s in codes if s.startswith(prefix))
def definitions(path,names):
    source=path.read_text();lines=source.splitlines(keepends=True)
    return '\n\n'.join(''.join(lines[min([node.lineno]+[d.lineno for d in node.decorator_list])-1:node.end_lineno]).rstrip() for node in ast.parse(source).body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names)
cells=[]
def md(source):cells.append(dict(cell_type='markdown',metadata={},source=source.strip().splitlines(True)))
def code(source):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.strip().splitlines(True)))
md('''# SpatialForge v11 — fresh-Drive navigation adapter training

**Starts from public pretrained weights on an EMPTY Drive. No v7/v8/v9/v10 weights, files, reports, prior variables, or uploads are required.** Choose a T4, mount the account's Drive, and run in order. Old files are never deleted. Use a new folder or a new account without copying old experiments.

**This is a new unmeasured experiment, not a 60+ checkpoint or promise.** Your actual best remains v9 at 36.340085; v10 regressed to 35.251270. V11 changes the learning setup: it trains LoRA adapters INSIDE the joint image-language model using navigation losses, generates complete route samples with conditional flow matching, and learns a cross-attention route scorer. V9 kept the multimodal encoder frozen and v10 used a small scorer over frozen embeddings.

The backbone is public Qwen2.5-VL-3B, loaded in 4-bit for a T4. Only language-attention adapters in the last 12 language layers and the new route head train. The vision backbone stays frozen. This does not reproduce the larger official world-model systems or establish their performance. Full-size CUDA memory/speed and actual navigation gains still require execution; a backward/memory preflight runs before long training.

Complete training requires **multiple Colab sessions**. Defaults save and end a training chunk after roughly 45 minutes, at an optimizer boundary. Rerun the training cell or the notebook to continue. Validation/inference have similar session budgets and reusable shards. Completing one chunk is not completing training. Each training unit is visited with one instruction style per epoch; six default epochs cover its three styles twice, equivalent to two passes over the instruction rows. There is no 4,500-example cap.

The task uses only one initial image and an instruction at inference. Public TRAIN targets supervise learning; public validation calibrates/reports results. Test targets, intermediate observations and episode-ID-to-route rules are not used. A local score or oracle cannot guarantee a hidden-test score or a top-five rank.
''')
code('%pip -q install "transformers==4.57.6" "peft==0.18.0" "accelerate>=1,<2" "bitsandbytes==0.48.2" "huggingface-hub>=0.34,<1" "gdown>=5,<6" pillow tqdm requests safetensors scipy')
code('''from pathlib import Path
import os,io,json,pickle,hashlib,math,random,shutil,sqlite3,zipfile,tarfile,tempfile,time,gc,ast
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from tqdm.auto import tqdm
import requests
from huggingface_hub import HfApi
from google.colab import drive
drive.mount('/content/drive')
PERSIST=Path('/content/drive/MyDrive/SpatialForge_v11_fresh')
PERSIST.mkdir(parents=True,exist_ok=True)
WORK=Path('/content/spatialforge_v11');WORK.mkdir(exist_ok=True)
IMAGES=WORK/'images';IMAGES.mkdir(exist_ok=True)
PREPARE_ONLY=False  # True permits compact archive preparation on a CPU runtime first.
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
SEED=2026;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
if DEVICE=='cuda':torch.cuda.manual_seed_all(SEED)
POINTS=33;MAX_ACTIONS=64  # Model capacity, not a claimed official action limit.
DATA_REVISION='ecf02ef425398b3cf5bd76a729fae1edd928ed98'
RAW_VERSION='v11-immutable-initial-parts-v1'
EXPECTED=dict(train=86439,val_seen=10806,val_unseen=4500)
MODEL_ID='Qwen/Qwen2.5-VL-3B-Instruct'
MODEL_VERSION='v11-navigation-qlora-route-flow-crossattention-v1'
MIN_PIXELS=64*28*28;MAX_PIXELS=96*28*28
MAX_CONTEXT=768;LORA_RANK=8;LORA_LAST_LAYERS=12;HEAD_WIDTH=256;ROUTE_UNIT=1.
SYSTEM_PROMPT='You are a navigation policy. Ground the ordered instruction in the initial scene, including landmarks, turn order, route shape, travel extent and stopping.'
ACCUMULATE=8;GROUP_EPOCHS=6
SESSION_SECONDS=45*60;SAVE_EVERY_UPDATES=25;EVAL_EVERY_UPDATES=100
INTERNAL_GROUPS=16
FLOW_SAMPLES=4;FLOW_STEPS=12
VALIDATION_SESSION_SECONDS=45*60;INFERENCE_SESSION_SECONDS=45*60
TARGET_SCORE=60.;FORCE_EXPERIMENTAL_EXPORT=False
NEW_RUN_SUFFIX=''
TEST_DRIVE_FILE_ID='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v'
assert shutil.disk_usage(WORK).free>25*1024**3,'Need at least 25 GiB local disk; raw video TAR files will not be stored.'
print('Persistent folder:',PERSIST,'Device:',DEVICE,'Local disk GiB:',round(shutil.disk_usage(WORK).free/1024**3,1))
print('No old experiment is needed. Data and trainable checkpoints persist here; public model weights stay on local Colab disk.')
''')
code(find('class NumpyOnlyUnpickler'))
code((root/'spatialforge_v11/storage.py').read_text())
code('''previous_path=PERSIST/'configuration.json'
previous=json.loads(previous_path.read_text()) if previous_path.exists() else {}
assert previous.get('data_revision',DATA_REVISION)==DATA_REVISION,'This folder belongs to another dataset revision; choose a new PERSIST folder.'
MODEL_REV=previous.get('model_revision') or HfApi().model_info(MODEL_ID,token=False,timeout=30).sha
configuration=dict(model_version=MODEL_VERSION,model_id=MODEL_ID,model_revision=MODEL_REV,data_revision=DATA_REVISION,points=POINTS,max_actions=MAX_ACTIONS,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS,max_context=MAX_CONTEXT,lora_rank=LORA_RANK,lora_last_layers=LORA_LAST_LAYERS,head_width=HEAD_WIDTH,route_unit=ROUTE_UNIT,accumulate=ACCUMULATE,seed=SEED,system_prompt=SYSTEM_PROMPT,transformers='4.57.6',peft='0.18.0',bitsandbytes='0.48.2',run_suffix=NEW_RUN_SUFFIX)
CONFIG_TAG=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
INFERENCE_TAG=hashlib.sha256(json.dumps([CONFIG_TAG,FLOW_SAMPLES,FLOW_STEPS,'flow-euler-length-alternatives-v1']).encode()).hexdigest()
write_json_verified(PERSIST/'configurations'/(CONFIG_TAG+'.json'),configuration)
write_json_verified(PERSIST/'configuration.json',configuration)
''')
code(find('def integrate('))
code(find("METRIC_TAG='"))
code('''def check_published_metrics():
    expected={'success_rate','absolute_trajectory_error','relative_pose_error','full_route_fidelity','heading_and_turn_fidelity'}
    try:
        response=requests.get('https://raw.githubusercontent.com/roboworld2026/track1/main/demonstration.py',timeout=(15,30));response.raise_for_status()
    except requests.RequestException as error:
        print('Live metric check unavailable:',type(error).__name__,'Using bundled verified source SHA:',METRIC_TAG)
        return
    tree=ast.parse(response.text)
    remote={n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in expected}
    # Compare the downloaded code fingerprint with the bundled published script; never execute remote changes.
    digest=hashlib.sha256(response.content).hexdigest()
    assert remote.keys()==expected and digest==METRIC_TAG,'Published scoring source changed. Stop and review the change before spending GPU time.'
    print('Published scoring source verified:',digest)
check_published_metrics()
METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
''')
code(definitions(root/'spatialforge_v7/training.py',{'episode_metrics'}))
md('''## Compact data preparation and restoration

The released training TAR is about 57.6 GB; both validation archives add about 27.7 GB of transfer. Only initial JPEGs and trajectory metadata are saved. A fresh Drive must transfer/scan the archives once; it cannot inherit data you deleted from another account.

Each committed raw shard includes its archive cursor and checksum. A new session rebuilds a LOCAL index from those shards and continues at the committed cursor. Initial names `0.jpg` and `0000.jpg` are canonicalized. No active SQLite database is written on mounted Drive. Missing/corrupt source records stop preparation instead of quietly training on an incomplete split.

CPU preparation is possible with `PREPARE_ONLY=True`. Switching to a GPU runtime may lose local files, but persistent compact shards restore them. Dataset preparation is separate from the learned model and does not affect which labels are permitted for training.
''')
code('''rows=load_split('train')
TRAIN_FINGERPRINT=hashlib.sha256(json.dumps([(r['image_hash'],r['instruction'],r['actions']) for r in rows],separators=(',',':')).encode()).hexdigest()
RUN_TAG=hashlib.sha256(json.dumps([CONFIG_TAG,TRAIN_FINGERPRINT,INFERENCE_TAG,'image-group-holdout-v11']).encode()).hexdigest()
print('Complete training inputs:',len(rows),'Run:',RUN_TAG[:24])
''')
code(definitions(root/'spatialforge_v9/grounding.py',{'pool_grounded_tokens'}))
code(definitions(root/'spatialforge_v10/critic.py',{'approximate_route_scores','critic_ranking_loss'}))
code((root/'spatialforge_v11/model.py').read_text())
code((root/'spatialforge_v7/checkpoints.py').read_text())
code((root/'spatialforge_v11/training.py').read_text())
code((root/'spatialforge_v11/evaluation.py').read_text())
md('''## Load the public backbone and train navigation adapters

Only the small LoRA adapters and new flow/scoring head are optimized. Images and language pass through the jointly conditioned backbone during navigation training; there is no stale frozen-feature cache. The complete instruction is retained in ordered bounded-context windows. A real backward pass on a short and a longest instruction checks gradients before the training chunk.

The flow head learns a distribution over full routes. A cross-attention scorer learns from wrong-turn, distance, timing, noisy and unrelated-TRAIN-route alternatives. Its fast ranking teacher is approximate, not an oracle available at test time. Exact published metrics select internal checkpoints and evaluate official validation.

The pretrained 3B model is a substantial download and navigation training is more expensive than v10's MLP. Actual T4 timing is not established. Plan for many sessions, not a promised one-session run. The 45-minute chunk budget is checked after optimizer steps; preflight, evaluation and checkpoint writes add time. Resume with unchanged configuration; an increased epoch budget extends the same plan.
''')
code('''if PREPARE_ONLY:
    print('Preparation-only mode finished. Select T4 and set PREPARE_ONLY=False to train; saved inputs will be restored.')
else:
    assert DEVICE=='cuda','Select T4 for adapter training.'
    if globals().get('_V11_LOADED_CONFIG')!=(str(PERSIST),RUN_TAG):
        if 'model' in globals():del model
        gc.collect();torch.cuda.empty_cache()
        model,nav_processor=build_navigation_model();_V11_LOADED_CONFIG=(str(PERSIST),RUN_TAG)
    fit_groups,holdout_groups=route_groups(rows)
    print('Training groups:',len(fit_groups),'internal holdout groups:',len(holdout_groups))
    TRAIN_INFO=train_navigation_chunk(model,nav_processor,rows,fit_groups,holdout_groups)
''')
md('''## Full validation and calibration

After the complete training plan finishes, this cell predicts every episode of both released validation splits. Distance/length calibration uses fixed initial-image groups covering about 25% of each split. The remaining groups provide confirmation metrics. Earlier experiments already inspected these public data, so this is not a pristine holdout.

Prediction and official-metric shards survive session boundaries. If the time budget expires, the cell returns without an error; rerun it to continue. Local target status requires confirmation scores of at least 60 on **both** splits, but passing does not guarantee the private test result. No score forecast is produced. This standalone notebook does not claim improvement over an old model it cannot load.
''')
code('''V11_REPORT=None
if not PREPARE_ONLY:
    V11_REPORT=validate_navigation(model,nav_processor,TRAIN_INFO)
''')
md('''## Phase 2 submission

The test download is automatic. Inference uses ONLY initial RGB plus instruction, without target actions. The ZIP contains only `test.json`, with all 15,303 test IDs exactly once, finite `[forward,left,yaw_radians]` arrays and canonical wrapped yaw updates. The server remains the authority on acceptance and hidden-test Score.

Default export waits for complete training, complete validation and the local target. If you explicitly want an unvalidated submission, set `FORCE_EXPERIMENTAL_EXPORT=True` and rerun this cell. The report stays unchanged and the filename/provenance mark it experimental. Predictions are resumable and do not retrain the model. Nothing is uploaded automatically.
''')
code('''OUT=None
if not PREPARE_ONLY:
    OUT=export_navigation(model,nav_processor,TRAIN_INFO,V11_REPORT,force=FORCE_EXPERIMENTAL_EXPORT)
''')
md('''## Optional checkpoint backup and moving accounts

Do not clear your old Drive before backing up your best checkpoint and submission ZIP. V11 does not need those old files, but deleting them removes your ability to recover that model. No cleanup command is run here.

After a best checkpoint exists, manually run `export_portable_checkpoint()` to download adapters/head, optimizer/cursor state and configuration. It excludes raw data and public backbone weights. A completely fresh Drive needs no upload; resuming an already-trained v11 run on another Drive requires copying its persistent folder or restoring that backup and rebuilding/retransferring the input data. Avoid calling a new account a continuation unless the required checkpoint is present.
''')
md('''## Verified sources and remaining limits

[Official toolkit and score/schema](https://github.com/roboworld2026/track1), [published scoring code](https://github.com/roboworld2026/track1/blob/main/demonstration.py), [LCVN implementation](https://github.com/UWMILab/LCVN), [Qwen model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [PEFT quantized-adapter training](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/quantization).

Research reviewed: [LCVN](https://arxiv.org/abs/2603.26741) for the matching open-loop task and navigation adaptation; [Flow Matching](https://arxiv.org/abs/2210.02747), [pi0](https://arxiv.org/abs/2410.24164) and [Diffusion Policy](https://arxiv.org/abs/2303.04137) for conditional sequence generation; [OpenVLA-OFT](https://openvla-oft.github.io/) for efficient adaptation and language-conditioning lessons; [FAST](https://arxiv.org/abs/2501.09747) as an alternative action representation; [LaTraNav](https://arxiv.org/abs/2610.11622) for language-conditioned flow planning. Their different robot tasks, action spaces and benchmark scores are not transferred as WorldNav performance claims. This is an experimental adaptation of those ideas, not their official implementation or a released competition-winning checkpoint.

Requirements checked: Track 1 Phase 2 uses one initial RGB/instruction, current-local-frame actions, no external observations, test-only `test.json` at ZIP root and 15,303 IDs. Published Score depends strongly on whole-route fidelity; correct heading alone is insufficient. `MAX_ACTIONS=64` is this model's capacity, not an asserted platform limit. The CodaBench Terms & Conditions/action-limit panel could not be independently retrieved here; this notebook conservatively trains only on released TRAIN labels and never uses hidden test annotations. Check the platform's current terms before submission.

Functional tests use the actual public processor, tiny real Qwen+LoRA forward/backward, synthetic archive/resume data, checkpoints and export fixtures. They do NOT establish full-size 4-bit CUDA compatibility or a measured navigation score. The longest-input preflight tests your actual GPU before a long training chunk. No 60+, 90+, top-five result, exact completion time or full T4 memory measurement has been demonstrated for v11.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v11-navigation-adapters-{i}'.encode()).hexdigest()[:12]
notebook=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v11_FreshDrive_Navigation.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
path=root/'notebooks/SpatialForge_v11_FreshDrive_Navigation.ipynb';path.write_text(json.dumps(notebook,indent=1));print(path)
