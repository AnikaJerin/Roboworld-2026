"""CPU checks for real v12 feature recovery, metric gating, and exported-action limits."""
import ast
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('audit',ROOT/'tools/audit_v11_cached_routes.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
space=globals()
exec((ROOT/'spatialforge_v12/fast_upgrade.py').read_text(),space)
for name in ['integrate','decode_actions','success_rate','absolute_trajectory_error','relative_pose_error','full_route_fidelity','heading_and_turn_fidelity']:
    space[name]=getattr(audit,name)

def definitions(path,names):
    source=path.read_text()
    for n in ast.parse(source).body:
        if isinstance(n,ast.FunctionDef) and n.name in names:exec(ast.get_source_segment(source,n),space)

definitions(ROOT/'spatialforge_v9/grounding.py',{'pack_grounded','unpack_grounded'})
definitions(ROOT/'spatialforge_v7/evaluation.py',{'blend_predictions','group_bootstrap'})
stream_hash=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
tqdm=lambda x,**kw:x
grounding_key=lambda r:hashlib.sha256((GROUND_TAG+r['instruction']).encode()).hexdigest()
unload_grounder=lambda:None
GROUND_TAG='test-only-frozen-grounding';GROUND_DIM=2048
encode_grounded=lambda r:np.full((25,GROUND_DIM),r['value'],dtype=np.float16)

with tempfile.TemporaryDirectory() as folder:
    folder=Path(folder);WORK=folder/'local';WORK.mkdir();SOURCE_STORE=folder/'source';SOURCE_STORE.mkdir();NEW_STORE=folder/'new';NEW_STORE.mkdir()
    records=[dict(instruction='go left',value=.25),dict(instruction='go right',value=-.5)]
    SESSION_DEADLINE=0
    try:grounded_features(records);raise AssertionError('Budget not enforced')
    except FastBudgetReached:pass
    SESSION_DEADLINE=time.monotonic()+60
    features=grounded_features(records);original=np.array(features)
    assert original.shape==(2,25,2048) and np.allclose(original[:,0,0],[.25,-.5],atol=.001)
    assert len(list((NEW_STORE/'frozen_features').glob('*.zip')))==1
    del features
    _V12_FEATURE_DB.close();_V12_FEATURE_DB=None
    WORK=folder/'new-runtime';WORK.mkdir()
    encode_grounded=lambda r:(_ for _ in ()).throw(AssertionError('Recovery tried re-encoding'))
    assert np.array_equal(grounded_features(records),original)
    _V12_FEATURE_DB.close();_V12_FEATURE_DB=None
    print('PASS: feature budget, immutable ZIP persistence, fresh-runtime recovery without re-encoding')

    points=np.stack([np.linspace(0,20,33),np.zeros(33),np.linspace(0,5,33)],axis=-1)
    actions=cap_actions(points,3)
    assert all(math.hypot(a[0],a[1])<=2.45000000001 and abs(a[2])<=math.pi for a in actions)
    print('PASS: actual export-action translation and yaw limits')

    SEED=2026;METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
    VALIDATION_GROUPS_PER_FOLD=64;reference_model='reference';CANDIDATE_INFO={'weights_hash':'candidate'}
    checkpoint_hash=lambda model:'reference-hash'
    target=np.stack([np.linspace(0,3,33),np.zeros(33),np.zeros(33)],axis=-1).astype(np.float32)
    row=dict(actions=decode_actions(target,12))
    result={}
    for split in ['val_seen','val_unseen']:
        records=[dict(row,id=str(i),image_hash=str(i)) for i in range(8)]
        p=np.repeat(target[None],8,axis=0)
        result[split]=dict(records=records,v7=p*.5,v7_n=np.full(8,12),parent_head=p*.5,parent_n=np.full(8,12),new_head=p.copy(),new_n=np.full(8,12),confirm=np.array([False]*4+[True]*4))
    report=select_fast_policy(result)
    assert report['validation_pass'] and not report['export_ready'] and report['selected']['head_mix']>0
    assert all(v['gain']>1 and v['paired_image_bootstrap_95'][0]>0 for v in report['splits'].values())
    for v in result.values():v['new_head']=v['parent_head'].copy()
    report=select_fast_policy(result)
    assert not report['validation_pass'] and report['selected']['head_mix']==0
    print('PASS: paired official-metric improvement gate; pilot cannot authorize standard export; unchanged parent retained when candidate fails')

notebook=json.loads((ROOT/'notebooks/SpatialForge_v12_V9_Fast_Upgrade.ipynb').read_text())
calls=[]
for i,c in enumerate(notebook['cells']):
    if c['cell_type']!='code':continue
    text=''.join(c['source'])
    if text.startswith('%'):continue
    compile(text,f'cell-{i}','exec')
    tree=ast.parse(text)
    for node in tree.body:
        # Only top-level calls, not unused inherited function definitions.
        if isinstance(node,(ast.Assign,ast.Expr)):
            calls.extend(n.func.id for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name))
assert 'train_fast_head' in calls and 'train_grounded_head' not in calls and 'train_navigation_chunk' not in calls
setup=''.join(notebook['cells'][2]['source'])
assert setup.index('Missing:')<setup.index('HfApi().model_info')
assert 'MAX_HEAD_UPDATES=300' in setup and 'HEAD_SECONDS=10*60' in setup
print('PASS: all notebook code compiles; missing-reference check precedes model lookup; no old/end-to-end training invoked')
