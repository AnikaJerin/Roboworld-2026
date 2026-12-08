"""CPU correctness checks. Does not test full-size CUDA sampling or navigation quality."""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
class TorchDecoratorOnly:
    def inference_mode(self):return lambda function:function
torch=TorchDecoratorOnly()
exec((ROOT/'spatialforge_v13/inference_rescue.py').read_text(),globals())
spec=importlib.util.spec_from_file_location('audit',ROOT/'tools/audit_v11_cached_routes.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
for name in ['integrate','decode_actions','success_rate','absolute_trajectory_error','relative_pose_error','full_route_fidelity','heading_and_turn_fidelity']:
    globals()[name]=getattr(audit,name)
source=(ROOT/'spatialforge_v12/fast_upgrade.py').read_text()
for node in ast.parse(source).body:
    if isinstance(node,ast.FunctionDef) and node.name in {'cap_actions','fast_metrics'}:
        text=ast.get_source_segment(source,node).replace('def cap_actions(', 'def range_safe_actions(').replace('def fast_metrics(', 'def range_safe_metrics(').replace('integrate(cap_actions(', 'integrate(range_safe_actions(')
        exec(text,globals())

POINTS=33;MAX_ACTIONS=64;NEW_SAMPLES=8;NEW_STEPS=32;BANK_TAG='fixture-only';BASELINE_HASH='baseline';SEED=2026
DISTANCE_SCALE=1.;LENGTH_SCALE=1.;METHODS=['original','critic','mean','medoid','value_medoid','central_mean','zero']
METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
PILOT_SECONDS=60;PILOT_IMAGE_GROUPS_PER_SPLIT=32
tqdm=lambda x,**kwargs:x

def sha_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def copy_verified(local,dest):
    import shutil
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(local,dest);assert sha_file(local)==sha_file(dest)
def write_json_verified(path,value):path.write_text(json.dumps(value,indent=2))

truth=np.stack([np.linspace(0,3,33),np.zeros(33),np.zeros(33)],axis=-1).astype(np.float32)
bank_routes=np.repeat(truth[None],8,axis=0);bank_routes[-1,:,1]=np.linspace(0,12,33)
scores=np.zeros((8,3),dtype=np.float32);scores[-1,1]=100
counts=np.full((8,3),12,dtype=np.int64)
value=dict(original=truth[None],original_n=np.array([12]),routes=bank_routes[None],counts=counts[None],scores=scores[None],zero=truth[None],zero_n=np.array([12]))
p,n=select_bank(value,0,'critic');assert p[-1,1]==12
for method in ['medoid','central_mean']:
    p,n=select_bank(value,0,method);assert np.allclose(p,truth) and n==12
assert np.allclose(select_bank(value,0,'original')[0],truth)
angles=np.repeat(truth[None],2,axis=0);angles[0,1:,2]=math.pi-.02;angles[1,1:,2]=-math.pi+.02
assert abs(abs(average_routes(angles)[-1,2])-math.pi)<1e-4
print('PASS: critic/medoid/central-mean selection; circular yaw averaging; original reference retained')

counter=0
def fake_bank(record):
    global counter
    counter+=1
    route=truth.copy() if LOADED=='candidate' else truth*.5
    return dict(original=truth*.5,original_n=np.array(12),routes=np.repeat(route[None],8,axis=0),counts=counts.copy(),scores=np.zeros((8,3),dtype=np.float32),zero=route.copy(),zero_n=np.array(12))
infer_bank=fake_bank
LOADED='baseline'

google=types.ModuleType('google');colab=types.ModuleType('google.colab');colab.files=types.SimpleNamespace(download=lambda path:None)
google.colab=colab;sys.modules['google']=google;sys.modules['google.colab']=colab

with tempfile.TemporaryDirectory() as folder:
    WORK=Path(folder)/'local';WORK.mkdir();NEW_STORE=Path(folder)/'persistent';NEW_STORE.mkdir()
    rows=[dict(id=str(i),image_hash=str(i),instruction='straight',actions=decode_actions(truth,12)) for i in range(24)]
    info=dict(hash='baseline',path='fixture',run_tag='fixture',epoch=3,offset=0)
    assert cached_banks(info,rows,0) is None and counter==0
    first=cached_banks(info,rows,time.monotonic()+60);assert counter==24
    second=cached_banks(info,rows,time.monotonic()+60);assert counter==24
    assert all(np.array_equal(first[k],second[k]) for k in first)
    print('PASS: inference budget, verified persistent banks, repeated calls reuse every completed sample')

    VALIDATION_ROWS=dict(val_seen=rows,val_unseen=[dict(r,id='unseen-'+r['id']) for r in rows])
    SAVED_MODELS=[info,dict(info,hash='candidate')]
    def load_saved_model(info):
        global LOADED
        LOADED=info['hash']
    V13_REPORT=run_inference_pilot()
    assert V13_REPORT['training'] is False and V13_REPORT['selected']['weights_hash']=='candidate'
    assert V13_REPORT['validation_pass'] and V13_REPORT['local_60_target_met'] and not V13_REPORT['export_ready']
    assert all(v['paired_image_bootstrap_95'][0]>0 for v in V13_REPORT['splits'].values())
    assert export_inference_rescue(V13_REPORT) is None
    print('PASS: paired official-metric selection; pilot report cannot authorize a submission')

    original_selected_route=selected_route
    selected_calls=[]
    selected_route=lambda r,method:(selected_calls.append((r['id'],method)) or (truth.copy(),12))
    assert cached_selected_predictions(info,rows,'zero',0) is None
    selected_output=cached_selected_predictions(info,rows,'zero',time.monotonic()+60)
    assert len(selected_calls)==len(rows) and selected_output[0].shape==(len(rows),33,3)
    cached_selected_predictions(info,rows,'zero',time.monotonic()+60)
    assert len(selected_calls)==len(rows)
    print('PASS: selected-method cache, budget stop, and resume without full search or repeated predictions')

    # Exercise the real export for ALL expected IDs with synthetic model outputs.
    # Only the model outputs/test-input loader are fixtures; ZIP and action validation run unchanged.
    full_report=json.loads(json.dumps(V13_REPORT));full_report.update(full_validation=True,export_ready=True)
    records=[dict(id=f'LCVN_test_{i:05d}',image_hash=str(i),instruction='straight') for i in range(1,15304)]
    test_records=lambda:records
    cached_selected_predictions=lambda info,records,method,deadline:(np.repeat(truth[None],15303,axis=0),np.full(15303,12))
    out=export_inference_rescue(full_report)
    with zipfile.ZipFile(out) as archive:
        assert archive.namelist()==['test.json'] and archive.testzip() is None
        exported=json.loads(archive.read('test.json'))
    assert len(exported['episodes'])==15303
    assert {e['episode_id'] for e in exported['episodes']}=={r['id'] for r in records}
    for e in exported['episodes']:
        for a in e['actions']:
            assert len(a)==3 and np.isfinite(a).all() and math.hypot(a[0],a[1])<=2.45000000001 and abs(a[2])<=math.pi+1e-9
    print('PASS: real export with all 15303 IDs, finite actions, server-range checks, root-only ZIP and provenance')
    before=json.dumps(V13_REPORT,sort_keys=True)
    experimental=export_inference_rescue(V13_REPORT,force=True)
    assert experimental.name=='submission_v13_experimental.zip'
    assert json.dumps(V13_REPORT,sort_keys=True)==before
    provenance=json.loads(experimental.with_suffix('.audit.json').read_text())
    assert provenance['experimental'] and provenance['explicit_override'] and not provenance['report']['export_ready']
    print('PASS: explicit experimental override preserves failed pilot flags and records provenance')

    import sqlite3
    EXPECTED=dict(val_seen=1,val_unseen=1,train=1)
    def open_raw_index(split):
        con=sqlite3.connect(WORK/(split+'_raw.sqlite'))
        con.execute('CREATE TABLE IF NOT EXISTS parts(parent TEXT,name TEXT,blob BLOB,PRIMARY KEY(parent,name))')
        return con
    restore_raw_shards=lambda split,con:0
    repair_calls=[]
    def _v13_download_validation_raw(split):
        assert split in {'val_seen','val_unseen'}
        repair_calls.append(split)
        con=open_raw_index(split)
        con.executemany('INSERT INTO parts VALUES (?,?,?)',[('fixture','0.jpg',b'jpg'),('fixture','traj_data.pkl',b'meta')]);con.commit();con.close()
        return WORK/(split+'_raw.sqlite')
    ALLOW_VALIDATION_DOWNLOAD=True
    assert prepare_raw('val_unseen').is_file() and repair_calls==['val_unseen']
    prepare_raw('val_unseen');assert repair_calls==['val_unseen']
    try:prepare_raw('train');raise RuntimeError('Training archive repair was allowed')
    except AssertionError:pass
    assert repair_calls==['val_unseen']
    ALLOW_VALIDATION_DOWNLOAD=False
    try:prepare_raw('val_seen');raise RuntimeError('Opt-out was ignored')
    except AssertionError:pass
    assert repair_calls==['val_unseen']
    repair=(ROOT/'notebooks/SpatialForge_v13_Repair_Validation.py').read_text()
    compile(repair,'validation-repair','exec')
    assert "_v13_rebuild_validation_only('val_unseen')" in repair
    print('PASS: missing-validation repair, existing data reuse, download opt-out, training-data download forbidden, standalone repair syntax')

notebook=json.loads((ROOT/'notebooks/SpatialForge_v13_NoTraining_Rescue.ipynb').read_text())
texts=[]
for i,c in enumerate(notebook['cells']):
    if c['cell_type']!='code':continue
    text=''.join(c['source']);texts.append(text)
    if not text.startswith('%'):compile(text,f'cell-{i}','exec')
all_code='\n'.join(texts)
for forbidden in ['loss.backward(','.backward()','torch.optim.','train_navigation_chunk(','train_grounded_head(','train_fast_head(','save_run(']:
    assert forbidden not in all_code,forbidden
assert 'MODEL_STORE' not in all_code and 'v9_grounded' not in all_code
assert 'RUN_FULL_VALIDATION=False' in all_code
assert all_code.index('SAVED_MODELS=inspect_saved_models()')<all_code.index('model,nav_processor=build_navigation_model()')
print('PASS: notebook syntax; checkpoint preflight before backbone download; no training/optimizer/source-checkpoint writes; no missing-v9 dependency')
