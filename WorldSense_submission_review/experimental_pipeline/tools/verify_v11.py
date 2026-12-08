"""Actual multimodal LoRA/flow forward-backward, raw-shard recovery and training resume.

Tiny random weights/records only. This is NOT a navigation quality measurement,
full-size 4-bit CUDA test, or evidence of a score improvement.
"""
import ast,gc,hashlib,io,json,math,os,pathlib,pickle,random,shutil,sqlite3,tarfile,tempfile,time,types,zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from tqdm.auto import tqdm
import requests
ROOT=pathlib.Path(__file__).resolve().parents[1];Path=pathlib.Path
torch.set_num_threads(2);torch.manual_seed(21)
ns=globals()
v7=json.loads((ROOT/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
for cell in v7['cells']:
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        if source.startswith('class NumpyOnlyUnpickler') or source.startswith('def integrate(') or source.startswith("METRIC_TAG='"):exec(source,ns)
def load_definitions(path,names):
    source=path.read_text();lines=source.splitlines(keepends=True)
    for node in ast.parse(source).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            exec(''.join(lines[min([node.lineno]+[d.lineno for d in node.decorator_list])-1:node.end_lineno]),ns)
load_definitions(ROOT/'spatialforge_v7/training.py',{'episode_metrics'})
load_definitions(ROOT/'spatialforge_v9/grounding.py',{'pool_grounded_tokens'})
load_definitions(ROOT/'spatialforge_v10/critic.py',{'approximate_route_scores','critic_ranking_loss'})
exec((ROOT/'spatialforge_v7/checkpoints.py').read_text(),ns)
for name in ['storage.py','model.py','training.py','evaluation.py']:
    exec(compile((ROOT/'spatialforge_v11'/name).read_text(),name,'exec'),ns)
DEVICE='cpu';POINTS=9;MAX_ACTIONS=8;ROUTE_UNIT=1.;SEED=21
RAW_VERSION='fixture';DATA_REVISION='fixture-revision';RUN_TAG='fixture-run';INFERENCE_TAG='fixture-inference'
FLOW_SAMPLES=2;FLOW_STEPS=2;HEAD_WIDTH=32

# Coordinate conventions and the exact metric have identity/rotation invariants.
truth=np.array([[.3,0.,.2],[.4,.1,-.1],[.2,0.,0.]],dtype=np.float32)
points=torch.tensor(targets(truth))[None]
np.testing.assert_allclose(decode_route(encode_route(points)).numpy(),points.numpy(),atol=2e-6)
assert episode_metrics(targets([[1.,0.,0.]]*4),4,dict(actions=[[1.,0.,0.]]*4))[0]>99.99

# Persistent compact ZIPs survive the loss of every local index/image file.
with tempfile.TemporaryDirectory() as folder:
    PERSIST=Path(folder)/'drive';PERSIST.mkdir();WORK=Path(folder)/'local';WORK.mkdir();IMAGES=WORK/'images';IMAGES.mkdir()
    image=io.BytesIO();Image.new('RGB',(56,56),color=(20,80,140)).save(image,format='JPEG')
    payload=pickle.dumps(dict(position=[[0.,0.],[1.,0.],[2.,.1]],yaw=[[0.],[0.],[.1]],instruction='Walk forward and turn left.'))
    con=open_raw_index('train')
    commit_raw_parts('train',con,{('train/item_00001','0.jpg'):image.getvalue()},0,512)
    commit_raw_parts('train',con,{('train/item_00001','traj_data.pkl'):payload},512,1024)
    con.close();(WORK/'train_raw.sqlite').unlink()
    con=open_raw_index('train');assert restore_raw_shards('train',con)==1024
    assert con.execute('SELECT COUNT(*) FROM parts').fetchone()[0]==2;con.close()
    EXPECTED={'train':1}
    loaded=load_split('train');assert len(loaded)==1 and len(loaded[0]['actions'])==2
    assert initial_part('0000.jpg')=='0.jpg' and initial_part('0.jpeg')=='0.jpg' and initial_part('1.jpg') is None
    # A truncated shard is rejected; it never becomes a silently incomplete training corpus.
    damaged=next((PERSIST/'raw_parts/train').glob('*.zip'));original=damaged.read_bytes();damaged.write_bytes(b'broken')
    (WORK/'train_raw.sqlite').unlink();con=open_raw_index('train')
    try:restore_raw_shards('train',con)
    except zipfile.BadZipFile:pass
    else:raise AssertionError('Corrupt raw shard was accepted')
    finally:con.close()
    damaged.write_bytes(original)

# Exercise real TAR offsets and an interrupted HTTP Range stream, without network.
with tempfile.TemporaryDirectory() as folder:
    PERSIST=Path(folder)/'drive';PERSIST.mkdir();WORK=Path(folder)/'local';WORK.mkdir();IMAGES=WORK/'images';IMAGES.mkdir()
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode='w') as archive:
        for i in range(130):
            for name,blob in [('0000.jpg',image.getvalue()),('1.jpg',b'x'*16384),('traj_data.pkl',payload)]:
                member=tarfile.TarInfo(f'train/item_{i:05d}/'+name);member.size=len(blob);archive.addfile(member,io.BytesIO(blob))
    source=data.getvalue()
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        selected=[member for member in archive if initial_part(member.name.rsplit('/',1)[-1])]
    boundary=selected[255].offset_data+((selected[255].size+511)//512)*512
    calls=[]
    class FailingRead(io.BytesIO):
        def read(self,size=-1):
            if self.tell()>boundary+8192:raise urllib3.exceptions.ProtocolError('fixture connection broken')
            return super().read(size)
    class Response:
        def __init__(self,start,fail):
            self.status_code=206 if start else 200
            self.headers={'Content-Length':str(len(source)-start),'Content-Range':f'bytes {start}-{len(source)-1}/{len(source)}'}
            self.raw=FailingRead(source) if fail else io.BytesIO(source[start:])
        def raise_for_status(self):pass
        def __enter__(self):return self
        def __exit__(self,*args):self.raw.close()
    actual_requests=requests
    def get(url,headers,**kwargs):
        start=int(headers.get('Range','bytes=0-').split('=')[1].split('-')[0]);calls.append(start)
        return Response(start,len(calls)==1)
    requests=types.SimpleNamespace(get=get,RequestException=actual_requests.RequestException)
    EXPECTED={'train':130}
    try:
        database=prepare_raw('train')
        assert len(calls)==2 and calls[1]==boundary and calls[1]>0
        with sqlite3.connect(database) as con:assert con.execute("SELECT COUNT(*) FROM parts WHERE name='0.jpg'").fetchone()[0]==130
    finally:requests=actual_requests

# Actual public processor and actual Qwen2.5-VL + PEFT, without full-size weights.
from transformers import AutoProcessor,Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig,TaskType,get_peft_model,prepare_model_for_kbit_training
processor=AutoProcessor.from_pretrained('/tmp/spatialforge-qwen-processor',local_files_only=True,use_fast=False,min_pixels=56*56,max_pixels=56*56)
config=Qwen2_5_VLConfig(text_config=dict(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,rope_scaling={'type':'mrope','mrope_section':[1,1,2]}),vision_config=dict(hidden_size=32,intermediate_size=64,depth=1,num_heads=4,out_hidden_size=32,patch_size=14,spatial_merge_size=2,temporal_patch_size=2,window_size=56,fullatt_block_indexes=[0]),image_token_id=151655,video_token_id=151656,vision_start_token_id=151652,vision_end_token_id=151653)
base=Qwen2_5_VLForConditionalGeneration(config).model
base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
selected=[name for name,_ in base.named_modules() if 'language_model.layers.' in name and name.endswith(('.q_proj','.v_proj'))]
backbone=get_peft_model(base,LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,r=2,lora_alpha=4,lora_dropout=0.,target_modules=selected,bias='none'))
model=NavigationAdapterPolicy(backbone,hidden_size=32,width=32)
MAX_CONTEXT=96;SYSTEM_PROMPT='Follow the navigation instruction.'
with tempfile.TemporaryDirectory() as folder:
    WORK=Path(folder)/'local';WORK.mkdir();PERSIST=Path(folder)/'drive';PERSIST.mkdir();IMAGES=WORK/'images';IMAGES.mkdir()
    path=IMAGES/'sample.jpg';Image.new('RGB',(56,56),color=(30,100,150)).save(path)
    record=dict(id='sample',image=str(path),image_hash=sha_file(path),instruction='Walk forward and turn left.',actions=truth.tolist())
    inputs=processor_inputs(record,processor)
    assert inputs and all(x['input_ids'].shape[1]<=MAX_CONTEXT for x in inputs)
    # Long text is passed completely through ordered windows; no tokenizer truncation.
    long=dict(record,instruction='Walk forward then turn left. '*25)
    windows=processor_inputs(long,processor)
    assert len(windows)>1 and all(x['input_ids'].shape[1]<=MAX_CONTEXT for x in windows)
    # Real gradient reaches language adapters as well as both route heads.
    target=torch.tensor(targets(truth))[None];length=torch.tensor([len(truth)])
    bad=target.clone();bad[...,1]*=-1
    frozen={name:p.detach().clone() for name,p in model.named_parameters() if not p.requires_grad}
    model.train();loss,detail=model(inputs,target,length,bad);assert torch.isfinite(loss);loss.backward()
    for prefix in ['backbone','head.flow','head.value_decoder']:
        parameters=[p for name,p in model.named_parameters() if name.startswith(prefix) and p.requires_grad]
        assert any(p.grad is not None and p.grad.abs().sum()>0 and torch.isfinite(p.grad).all() for p in parameters),prefix
    assert any('lora_' in name and p.grad is not None and p.grad.abs().sum()>0 for name,p in model.named_parameters())
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3);optimizer.step();optimizer.zero_grad(set_to_none=True)
    for name,p in model.named_parameters():
        if name in frozen:assert torch.equal(p,frozen[name]),'Frozen backbone changed'
    del frozen,optimizer
    model.zero_grad(set_to_none=True)
    long_loss,_=model(windows[:2],target,length,bad);assert torch.isfinite(long_loss);long_loss.backward();model.zero_grad(set_to_none=True)
    first,n=model.generate_route(inputs,123);second,n2=model.generate_route(inputs,123)
    np.testing.assert_array_equal(first,second);assert n==n2 and first.shape==(POINTS,3) and np.isfinite(first).all()
    assert np.all(first[0]==0) and 1<=n<=MAX_ACTIONS
    # Navigation preflight is a backward test and never changes parameters.
    records=[dict(record,id=str(i),image_hash=str(i),instruction='Go left.' if i%2 else 'Go forward.') for i in range(24)]
    fit,holdout=route_groups(records)
    assert fit and holdout
    for group in fit+holdout:assert len({records[i]['image_hash'] for i in group})==1
    duplicate_annotations=records+[dict(records[fit[0][0]],id='duplicate_'+str(i),instruction='variant '+str(i)) for i in range(5)]
    duplicate_fit,duplicate_hold=route_groups(duplicate_annotations)
    units=duplicate_fit+duplicate_hold
    visited={group[epoch%len(group)] for epoch in range(3) for group in units}
    assert visited==set(range(len(duplicate_annotations))) and max(map(len,units))<=3
    before=trainable_hash(model);navigation_preflight(model,processor,records,fit[:2]);assert trainable_hash(model)==before
    # The actual session training loop stops after a boundary and resumes its cursor.
    ACCUMULATE=2;GROUP_EPOCHS=1;SESSION_SECONDS=-1;EVAL_EVERY_UPDATES=100;SAVE_EVERY_UPDATES=1;INTERNAL_GROUPS=1
    small_fit=fit[:3];small_hold=holdout[:1]
    status=train_navigation_chunk(model,processor,records,small_fit,small_hold)
    assert not status['training_complete'] and status['sample_offset']==2
    SESSION_SECONDS=100
    status=train_navigation_chunk(model,processor,records,small_fit,small_hold)
    assert status['training_complete'] and status['epoch']==1
    previous=trainable_hash(model)
    completed=train_navigation_chunk(model,processor,records,small_fit,small_hold)
    assert completed['training_complete'] and trainable_hash(model)==previous
    assert (Path(completed['directory'])/'best.pt').exists()
    # Unlabeled inference reads no actions and reuses prediction shards.
    unlabeled=[{key:value for key,value in record.items() if key!='actions'}]
    predicted=predict_records(model,processor,unlabeled,'test-fixture')
    np.testing.assert_array_equal(predicted[0],predict_records(model,processor,unlabeled,'test-fixture')[0])
    out=WORK/'test.json';write_prediction_json(unlabeled,*predicted,'test',out)
    payload=json.loads(out.read_text());assert len(payload['episodes'])==1 and payload['split']=='test'
    assert all(-math.pi<=a[2]<math.pi for a in payload['episodes'][0]['actions'])

notebook=json.loads((ROOT/'notebooks/SpatialForge_v11_FreshDrive_Navigation.ipynb').read_text())
for index,cell in enumerate(notebook['cells']):
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        if not source.startswith('%'):compile(source,f'notebook-{index}','exec')
        assert 'SpatialForge_v7_fresh' not in source and 'read_existing_checkpoint' not in source
print('PASS: v11 fresh-Drive data shards/recovery/corruption, actual public processor + real tiny Qwen/LoRA gradients, frozen weights, complete context windows, deterministic flow generation, preflight, session cursor resume, completed-run reuse, unlabeled inference, JSON schema and self-contained notebook syntax. No full-size CUDA or navigation-quality claim.')
