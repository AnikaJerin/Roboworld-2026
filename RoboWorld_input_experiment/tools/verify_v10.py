"""Meaningful CPU tests of v10 math, exclusion, teacher, training and checkpoint recovery."""
import ast,gc,hashlib,io,json,math,os,pathlib,pickle,random,shutil,sqlite3,tempfile,time,types,zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm.auto import tqdm
from scipy.stats import spearmanr

ROOT=pathlib.Path(__file__).resolve().parents[1];Path=pathlib.Path
torch.set_num_threads(2);torch.manual_seed(11)
ns=globals()
feature_source=(ROOT/'spatialforge_v7/features.py').read_text()
stream_node=next(n for n in ast.parse(feature_source).body if isinstance(n,ast.FunctionDef) and n.name=='stream_hash')
exec(ast.get_source_segment(feature_source,stream_node),ns)
for file in ['features.py','candidates.py','critic.py','evaluation.py']:
    exec(compile((ROOT/'spatialforge_v10'/file).read_text(),file,'exec'),ns)
exec(compile((ROOT/'spatialforge_v7/checkpoints.py').read_text(),'checkpoints.py','exec'),ns)
notebook=json.loads((ROOT/'notebooks/SpatialForge_v10_Route_Ranker.ipynb').read_text())
for cell in notebook['cells']:
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        if not source.startswith('%'):compile(source,'notebook-cell','exec')
        if source.startswith('def integrate('):exec(source,ns)
        if source.startswith("METRIC_TAG='"):exec(source,ns)
        if 'def episode_metrics(' in source:exec(source,ns)
        if source.startswith('def blend_predictions('):exec(source,ns)
source=''.join(c['source'][0] for c in notebook['cells'] if c['cell_type']=='code')
assert '@torch.inference_mode()\ndef predict_dataset' in next(''.join(c['source']) for c in notebook['cells'] if 'def predict_dataset(' in ''.join(c['source']))

DEVICE='cpu';POINTS=9;MAX_ACTIONS=64;SEED=11
CANDIDATES=4;SCALES=[.5,1.,2.];BGE_DIM=8
CANDIDATE_VERSION='test';SEMANTIC_TAG='test-text';FEATURE_TAG='test-image'
TEACHER_VERSION='test-teacher';CRITIC_VERSION='test-critic';RANK_BATCH=2
RANK_EPOCHS=1;RANK_PATIENCE=2;SAVE_EVERY_UPDATES=2;NEW_RUN_SUFFIX=''

# Exact geometry round trips and both teachers' identity behaviour.
actions=np.asarray([[1.,0.,.2],[.6,0.,-.1],[.4,.2,0.]],dtype=np.float32)
p=targets(actions)
assert np.isfinite(integrate(decode_actions(p,len(actions)))).all()
straight=np.asarray([[1.,0.,0.]]*4,dtype=np.float32)
reference=torch.tensor(targets(straight))[None]
candidate=reference[:,None].repeat(1,3,1,1)
candidate[:,1,:,:2]*=3;candidate[:,2,:,:2]*=-1
labels=approximate_route_scores(candidate,torch.full((1,3),4),reference,torch.tensor([4]))
assert labels[0,0]>99.99 and labels[0,1]<labels[0,0] and labels[0,2]<labels[0,0]
assert ((labels>=0)&(labels<=100)).all()
stationary=torch.zeros(1,1,POINTS,3)
assert approximate_route_scores(stationary,torch.ones(1,1,dtype=torch.long),stationary[:,0],torch.ones(1,dtype=torch.long)).item()>99.99
assert episode_metrics(targets(straight),4,dict(actions=straight.tolist()))[0]>99.99
assert instruction_cues('Turn left then right for 12 meters.').shape==(32,)
assert not np.array_equal(instruction_cues('left then right'),instruction_cues('right then left'))

with tempfile.TemporaryDirectory() as temp:
    WORK=Path(temp)/'local';WORK.mkdir();V10_STORE=Path(temp)/'persistent';V10_STORE.mkdir()
    # Checked immutable file copies reject damage and preserve the damaged version on rebuild.
    shard=V10_STORE/'sample.npz'
    write_v10_npz(shard,values=np.arange(12,dtype=np.float32))
    np.testing.assert_array_equal(read_v10_npz(shard)['values'],np.arange(12))
    shard.write_bytes(b'bad zip');assert read_v10_npz(shard) is None
    write_v10_npz(shard,values=np.ones(4));assert list(V10_STORE.glob('sample.npz.previous-*'))

    rng=np.random.default_rng(3);records=[]
    for group in range(10):
        for style in range(3):
            moves=[[.3+group*.1,0.,.05*(group%3-1)]]*4
            records.append(dict(id=f'{group}-{style}',image_hash=f'image-{group}',instruction=f'go {group} forward style {style}',actions=moves))
    semantics=rng.normal(size=(30,8)).astype(np.float32);semantics/=np.linalg.norm(semantics,axis=-1,keepdims=True)
    image=rng.normal(size=(10,4)).astype(np.float32);image/=np.linalg.norm(image,axis=-1,keepdims=True)
    images=np.repeat(image,3,axis=0)
    clip_features=dict(image=image,row_to_image=np.repeat(np.arange(10),3))
    fit=np.arange(24);heldout=np.arange(24,30)
    bank=make_route_library(records,fit,semantics,clip_features)
    assert len(bank['routes'])==8 and len(bank['text'])==24
    docs=candidate_documents(records,semantics,images,bank,'fixture')
    for row,document in zip(records,docs):
        assert len(set(bank['doc_route'][document]))==CANDIDATES
        assert not np.any(bank['image_hashes'][document]==row['image_hash'])
    # Candidate selection cannot read target actions, even if supplied on labeled queries.
    modified=[dict(r,actions=[[999,999,3]]) for r in records]
    np.testing.assert_array_equal(docs,candidate_documents(modified,semantics,images,bank,'fixture'))
    routes,n=expanded_routes(bank,docs)
    assert routes.shape==(30,12,POINTS,3) and np.isfinite(routes).all()
    teachers=ranking_teachers(records,docs,bank,'fixture')
    assert teachers.shape==(30,12) and np.isfinite(teachers).all()
    np.testing.assert_array_equal(teachers,ranking_teachers(records,docs,bank,'fixture-reuse'))
    model=RouteValueCritic(8,4,width=16)
    inputs,_,_=critic_inputs([0,1],records,semantics,images,docs,bank)
    value=model(*inputs);assert value.shape==(2,12)
    loss=critic_ranking_loss(value,torch.tensor(teachers[:2]));loss.backward()
    assert torch.isfinite(loss)
    for layer in [model.text,model.image,model.route,model.score]:
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in layer.parameters())
    TRAIN_FINGERPRINT=v10_digest([(r['image_hash'],r['actions']) for r in records])
    model,info=train_route_critic(RouteValueCritic(8,4,width=16),records,semantics,images,docs,bank,teachers,fit,heldout)
    again,second=train_route_critic(RouteValueCritic(8,4,width=16),records,semantics,images,docs,bank,teachers,fit,heldout)
    assert info['weights_hash']==second['weights_hash'],'Completed run unexpectedly retrained'
    selected,count,meta=rank_routes(model,records,semantics,images,docs,bank)
    assert selected.shape==(30,POINTS,3) and count.shape==(30,) and np.isfinite(meta).all()
    for row,document in enumerate(docs):
        expected=expanded_routes(bank,document[None])[0][0]
        assert any(np.array_equal(selected[row],route) for route in expected),'Selector averaged candidate coordinates'
    # A zero-byte newest checkpoint falls back to a valid previous/best checkpoint.
    last=Path(info['directory'])/'last.pt';last.write_bytes(b'')
    recovered,third=train_route_critic(RouteValueCritic(8,4,width=16),records,semantics,images,docs,bank,teachers,fit,heldout)
    assert third['weights_hash']==info['weights_hash']

# Real tiny BERT tests CLS pooling, complete long-instruction windows and immutable reuse.
with tempfile.TemporaryDirectory() as temp:
    from transformers import BertConfig,BertModel,BertTokenizerFast
    WORK=Path(temp)/'local';WORK.mkdir();V10_STORE=Path(temp)/'persistent';V10_STORE.mkdir()
    vocab=Path(temp)/'vocab.txt';vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ngo\nleft\nright\n')
    bge_tokenizer=BertTokenizerFast(vocab_file=str(vocab),do_lower_case=True)
    bge_model=BertModel(BertConfig(vocab_size=8,hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64)).eval()
    BGE_DIM=32;BGE_BATCH=2;SEMANTIC_TAG='tiny-bert'
    for parameter in bge_model.parameters():parameter.requires_grad=False
    calls=[]
    hook=bge_model.register_forward_pre_hook(lambda module,args,kwargs:calls.append(kwargs['input_ids'].shape),with_kwargs=True)
    encoded=encode_bge_texts(['go '*900+'left','go right'])
    assert encoded.shape==(2,32) and np.isfinite(encoded).all()
    assert sum(shape[0] for shape in calls)>=4,'Long instruction was silently truncated'
    query=[dict(instruction='go left'),dict(instruction='go right'),dict(instruction='go left')]
    matrix=semantic_features(query);np.testing.assert_array_equal(matrix[0],matrix[2]);del matrix
    original=np.array(semantic_features(query))
    reordered=[query[1],query[0],query[2]]
    np.testing.assert_allclose(semantic_features(reordered),original[[1,0,2]],atol=0,rtol=0)
    before=len(calls);shutil.rmtree(WORK/'semantic_matrices')
    semantic_features(query);assert len(calls)==before,'Immutable text shards were not reused'
    hook.remove()

# The default zero-blend policy must remain available; support gating uses inputs only.
old=np.zeros((2,POINTS,3),dtype=np.float32);old[:,:,0]=np.linspace(0,4,POINTS)
new=old.copy();new[:,:,1]=2
p,n=apply_v10_policy(old,np.array([4,4]),new,np.array([8,8]),np.array([.7,.9]),dict(alpha=.5,scale=1.,support_below=.8))
np.testing.assert_array_equal(p[1],old[1]);assert n[1]==4 and n[0]==6
np.testing.assert_array_equal(apply_v10_policy(old,np.array([4,4]),new,np.array([8,8]),np.array([.7,.9]),dict(alpha=0.,scale=1.,support_below=1.01))[0],old)
for r in [dict(image_hash=str(i)) for i in range(50)]:
    assert validation_partition(r)==validation_partition(dict(r,instruction='different style',actions=[[99,0,0]]))
print('PASS: v10 immutable recovery, complete BERT windows, image-group exclusion, target-blind retrieval, route diversity, surrogate geometry, critic gradients/training/resume, corrupt-checkpoint fallback, coherent selection, baseline option and notebook syntax')
