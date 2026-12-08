"""Executable regression checks; no performance claim or full-size weight download."""
import ast, gc, hashlib, io, json, os, pathlib, shutil, sqlite3, tempfile, time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm.auto import tqdm

ROOT=pathlib.Path(__file__).resolve().parents[1]
Path=pathlib.Path
torch.set_num_threads(2)
torch.manual_seed(31)
ns=globals()
for source in ['grounding.py','model.py','training.py','evaluation.py']:
    exec(compile((ROOT/'spatialforge_v9'/source).read_text(),source,'exec'),ns)

# Quantization retains block-local accuracy, including non-multiple widths and outliers.
for width in [32,129,2048]:
    value=np.random.default_rng(width).normal(size=(25,width)).astype(np.float32)
    value[0,0]=100
    restored=unpack_grounded(pack_grounded(value),25,width).astype(np.float32)
    padded=np.pad(value,((0,0),(0,(-width)%128))).reshape(25,-1,128)
    bound=np.repeat(np.abs(padded).max(-1)/254,128,axis=1)[:,:width]+.035
    assert np.all(np.abs(value-restored)<=bound)
assert not unpack_grounded(pack_grounded(np.zeros((25,32))),25,32).any()

# Real Transformer head: origin, finite stationary targets and gradients in all heads.
head=GroundedShapeScalePolicy(32,dim=32,points=9,max_actions=8)
features=torch.randn(3,25,32)
output=head(features)
assert output[0].shape==(3,4,9,3)
assert torch.equal(output[0][:,:,0],torch.zeros(3,4,3))
target=torch.zeros(3,9,3);target[1,:,0]=torch.linspace(0,4,9);target[2,:,1]=torch.linspace(0,2,9)
loss=shape_scale_loss(*output,target,torch.tensor([1,4,8]));loss.backward()
assert torch.isfinite(loss)
for module in [head.project,head.shape,head.extent,head.length,head.choose]:
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in module.parameters())
points,lengths=choose_grounded(*output)
assert points.shape==(3,9,3) and ((lengths>=1)&(lengths<=8)).all()

with tempfile.TemporaryDirectory() as temp:
    NEW_STORE=Path(temp)/'persistent';NEW_STORE.mkdir()
    WORK=Path(temp)/'runtime';WORK.mkdir()
    GROUND_TAG='test-features';GROUND_DIM=32;DEVICE='cpu'
    calls=[]
    def ensure_grounder():pass
    def encode_grounded(record):
        calls.append(record['id'])
        return np.full((25,32),int(record['id'])+.25,dtype=np.float16)
    records=[dict(id=str(i),image_hash=str(i),instruction='forward') for i in range(4)]
    a=grounded_features(records[:2]);assert calls==['0','1'];del a
    # A new runtime rebuilds the local matrix from the persistent cache without re-encoding.
    shutil.rmtree(WORK/'grounded_matrices')
    b=grounded_features(records);assert calls==['0','1','2','3']
    np.testing.assert_allclose(b[:,0,0],np.arange(4)+.25,atol=.02);del b
    shutil.rmtree(WORK/'grounded_matrices')
    with sqlite3.connect(NEW_STORE/'grounded_features.sqlite') as con:
        con.execute("UPDATE features SET checksum='broken' WHERE key=?",(grounding_key(records[0]),))
    try:grounded_features(records)
    except AssertionError:pass
    else:raise AssertionError('Damaged persistent cache was accepted')

# Structurally corrupt SQLite files are retained while a separate cache resumes work.
with tempfile.TemporaryDirectory() as temp:
    NEW_STORE=Path(temp)/'persistent';NEW_STORE.mkdir()
    WORK=Path(temp)/'runtime';WORK.mkdir()
    damaged=NEW_STORE/'grounded_features.sqlite'
    damaged.write_bytes(b'broken database bytes');original_bytes=damaged.read_bytes()
    recovered=grounded_features(records[:2]);del recovered
    assert damaged.read_bytes()==original_bytes
    recovery=NEW_STORE/'grounded_features_recovery_1.sqlite'
    assert recovery.exists()
    with sqlite3.connect(recovery) as con:
        assert con.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        assert con.execute('SELECT COUNT(*) FROM features').fetchone()[0]==2
    # The same runtime keeps local completed matrices and does not re-encode.
    before=len(calls);grounded_features(records[:2]);assert len(calls)==before

# Confirmation labels cannot affect calibration selection.
SCENE_GROUPS=2
records=[dict(image_hash=str(i)) for i in range(48)]
confirm=np.array([False]*24+[True]*24)
scenes=np.tile(np.repeat([0,1],12),2)
scales=[.5,1.,2.]
metrics={str(s):np.zeros((48,6)) for s in scales}
for scale in scales:
    metrics[str(scale)][:,0]=10
    metrics[str(scale)][scenes==(0 if scale==.5 else 1),0]=30 if scale!=1 else 10
result=dict(records=records,confirm=confirm,scene=scenes,scale_metrics=metrics)
selected,_=select_scene_scales({'seen':result},scales,12,1)
assert selected=={0:.5,1:2.}
for value in metrics.values():value[confirm,0]=np.random.default_rng(2).normal(1000,100,24)
assert select_scene_scales({'seen':result},scales,12,1)[0]==selected
assert select_scene_scales({'seen':result},scales,13,1)[0]=={0:1.,1:1.}
p=np.ones((2,9,3));scaled=apply_scene_scales(p,[0,1],selected)
assert (scaled[0,:,:2]==.5).all() and (scaled[1,:,:2]==2).all() and (scaled[:,:,2]==1).all()

# Train, restore and expand the actual small-head loop with real checkpoint files.
exec(compile((ROOT/'spatialforge_v7/checkpoints.py').read_text(),'checkpoints.py','exec'),ns)
with tempfile.TemporaryDirectory() as temp:
    NEW_STORE=Path(temp)/'persistent';NEW_STORE.mkdir()
    WORK=Path(temp)/'runtime';WORK.mkdir()
    DEVICE='cpu';GROUND_TAG='tiny-grounding';DATA_REVISION='tiny-data'
    SEED=31;HEAD_BATCH_SIZE=2;HEAD_EPOCHS=1;HEAD_PATIENCE=2
    INTERNAL_SCORE_EXAMPLES=2;SAVE_EVERY_UPDATES=1;NEW_RUN_SUFFIX=''
    NEW_TRAIN_KEY='pilot';NEW_SPLIT_KEY='split';WARM_START_SMALLER_STAGE=True
    def targets(actions):return np.asarray(actions,dtype=np.float32)
    def episode_metrics(pred,n,record):return [40-float(np.square(pred-record['actions']).mean()),0,0,0,0,0]
    training_rows=[dict(actions=np.zeros((9,3),dtype=np.float32)) for _ in range(8)]
    tiny_features=np.random.default_rng(4).normal(size=(12,25,32)).astype(np.float16)
    # Length denotes real action count. Use three steps interpolated to nine route points.
    def targets(actions):return np.zeros((9,3),dtype=np.float32)
    for r in training_rows:r['actions']=np.zeros((3,3),dtype=np.float32)
    def episode_metrics(pred,n,record):return [40-float(np.square(pred).mean()),0,0,0,0,0]
    factory=lambda:GroundedShapeScalePolicy(32,dim=32,points=9,max_actions=8)
    dataset=GroundedDataset(training_rows,tiny_features[:8])
    trained,info=train_grounded_head(factory(),dataset,np.arange(6),np.array([6,7]))
    first_hash=info['weights_hash']
    resumed,again=train_grounded_head(factory(),dataset,np.arange(6),np.array([6,7]))
    assert first_hash==again['weights_hash'],'Completed run restarted or changed weights'
    # Expanding data starts a new run and imports the compatible smaller-stage weights.
    training_rows=training_rows+[dict(actions=np.zeros((3,3),dtype=np.float32)) for _ in range(4)]
    NEW_TRAIN_KEY='full';expanded_dataset=GroundedDataset(training_rows,tiny_features)
    expanded,full=train_grounded_head(factory(),expanded_dataset,np.arange(10),np.array([10,11]))
    ck=torch.load(Path(full['directory'])/'last.pt',weights_only=True)
    assert ck['warm_start'] and ck['training_rows']==12 and ck['epoch']==1
    assert ck['history'][0]['note']=='smaller-stage warm start'

# End-to-end selection/report gates with controlled predictions (not quality evidence).
saved={name:ns.get(name) for name in ['grounded_features','unload_grounder','cached_grounded_predictions','predict_scene_groups','cache_features','cached_prediction','control_retrieval_prediction','build_control_retrieval_bank','write_result']}
POINTS=9;MAX_ACTIONS=8;SCENE_GROUPS=1;MIN_CALIBRATION_GROUPS=1;MIN_CALIBRATION_GAIN=1
MIN_CONFIRM_GAIN=5;TARGET_VALIDATION_SCORE=60;VALIDATION_GROUPS_PER_FOLD=0
V7_ALPHA=.5;GROUND_INFO={'tag':'test'};CONTROL_INFO=TOKEN_INFO={'tag':'source'}
METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
records=[dict(id=str(i),image_hash=str(i),instruction='forward',actions=[[1,0,0]]) for i in range(40)]
prepare_archive=lambda split,n:split
load_records=lambda *args:records
validation_records=lambda records,n:records
build_control_retrieval_bank=lambda:(None,None,None)
grounded_features=lambda records:np.zeros((len(records),25,32))
unload_grounder=lambda:None
GroundedDataset=lambda records,features:records
predict_scene_groups=lambda bundle,features:np.zeros(len(features),dtype=int)
SCENE_BUNDLE={};grounded_model=control_model=token_model=None
base=np.zeros((40,9,3),dtype=np.float32)
new=base.copy();new[:,:,0]=np.linspace(0,1,9)
cached_grounded_predictions=lambda *args:(new.copy(),np.ones(40,dtype=int))
class FakeClip:
    @classmethod
    def from_pretrained(cls,*args,**kwargs):return cls()
    def to(self,*args):return self
    def eval(self):return self
CLIPModel=FakeClip;CLIP_ID=CLIP_REV='test'
cache_features=lambda records:np.zeros((len(records),2))
RouteDataset=lambda records,features:records
cached_prediction=lambda *args:(base.copy(),np.ones(40,dtype=int))
control_retrieval_prediction=lambda *args:(base.copy(),np.ones(40,dtype=int))
def blend_predictions(a,b,alpha):return (1-alpha)*a+alpha*b
def cached_metrics(records,p,l,label):
    result=np.zeros((len(records),6));result[:,0]=np.clip(10+60*p[:,-1,0],0,100)
    return result
group_bootstrap=lambda delta,groups:[float(delta.mean()-.1),float(delta.mean()+.1)]
integrate=lambda actions:np.array([[0,0,0],[1,0,0]])
write_result=lambda *args:None
STAGE='pilot'
report=validate_grounded()
assert report['validation_pass'] and report['local_60_target_met'] and not report['export_ready']
STAGE='full';report=validate_grounded();assert report['export_ready']
TARGET_VALIDATION_SCORE=101
assert not validate_grounded()['export_ready'],'Export accepted a missed local target'

# Actual pinned processor, image patch preparation and tiny real multimodal forward.
processor_dir=Path('/tmp/spatialforge-qwen-processor')
if processor_dir.exists():
    from transformers import AutoProcessor,Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
    processor=AutoProcessor.from_pretrained(processor_dir,local_files_only=True,use_fast=False,min_pixels=50176,max_pixels=100352)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Walk forward and turn left.'}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs=processor(text=[prompt],images=[Image.new('RGB',(320,224),color=(50,100,150))],return_tensors='pt')
    config=Qwen2_5_VLConfig(text_config=dict(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,rope_scaling={'type':'mrope','mrope_section':[1,1,2]}),vision_config=dict(hidden_size=32,intermediate_size=64,depth=2,num_heads=4,out_hidden_size=32,patch_size=14,spatial_merge_size=2,temporal_patch_size=2,window_size=56,fullatt_block_indexes=[0]),image_token_id=151655,video_token_id=151656,vision_start_token_id=151652,vision_end_token_id=151653)
    vlm=Qwen2_5_VLForConditionalGeneration(config).eval()
    with torch.inference_mode():
        hidden=vlm.model(**inputs,use_cache=False).last_hidden_state
        fused=pool_grounded_tokens(hidden,inputs['input_ids'],inputs['attention_mask'],inputs['image_grid_thw'],config.image_token_id)
        changed=dict(inputs);changed['pixel_values']=inputs['pixel_values']+1
        second=vlm.model(**changed,use_cache=False).last_hidden_state
    assert fused.shape==(25,32) and torch.isfinite(fused).all()
    assert not torch.allclose(hidden,second),'Visual inputs did not influence the joint encoder'
    print('Actual processor and tiny Qwen multimodal forward passed')
else:raise RuntimeError('Processor fixture missing; do not silently skip multimodal verification')

notebook=json.loads((ROOT/'notebooks/SpatialForge_v9_Grounded_ShapeScale.ipynb').read_text())
reference_source=next(''.join(c['source']) for c in notebook['cells'] if 'def predict_dataset(' in ''.join(c['source']))
assert '@torch.inference_mode()\ndef predict_dataset' in reference_source,'Notebook builder dropped the inference decorator'
reference_namespace=dict(torch=torch,np=np,DataLoader=DataLoader,DEVICE='cpu',collate_routes=lambda items:{'control':torch.stack(items)})
exec(reference_source,reference_namespace)
class TinyReferencePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.linear=torch.nn.Linear(4,6)
    def forward(self,x):
        assert not torch.is_grad_enabled(),'Reference prediction built a gradient graph'
        return self.linear(x).reshape(-1,2,3),torch.ones(len(x),4)
reference_points,reference_lengths=reference_namespace['predict_dataset'](TinyReferencePolicy(),[torch.ones(4) for _ in range(3)],range(3),'control',2)
assert reference_points.shape==(3,2,3) and reference_lengths.shape==(3,)
for i,cell in enumerate(notebook['cells']):
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        if not source.startswith('%'):compile(source,f'notebook-cell-{i}','exec')
print('PASS: v9 head/loss, resumable feature cache, quantization, calibration isolation, real multimodal processor/forward and notebook syntax')
