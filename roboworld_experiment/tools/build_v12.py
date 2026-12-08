"""Build a bounded reference-first v9 continuation, not another end-to-end VLM run."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=json.loads((ROOT/'notebooks/SpatialForge_v9_Grounded_ShapeScale.ipynb').read_text())
reference=json.loads(Path('/Users/anika/Downloads/v9_validation.json').read_text())
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.strip().splitlines(True)))
def code(text):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.strip().splitlines(True)))
def old(i):return ''.join(source['cells'][i]['source'])
def defs(text,names):
 lines=text.splitlines(True)
 return '\n\n'.join(''.join(lines[min([n.lineno]+[d.lineno for d in n.decorator_list])-1:n.end_lineno]) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names)

md('''# SpatialForge v12 — bounded v9 head upgrade

**Target: improve the actual retained v9 model cheaply. This is an unmeasured candidate, not a verified 60+ model.** V9 scored 36.340085; v11 scored 28.909814. V9 blended 75% of the v7 system with 25% of a shape/extent head over frozen Qwen image-language features. This notebook returns to that approach.

**Required:** the retained `SpatialForge_v7_fresh` folder, including its v7 checkpoints AND `v9_grounded/runs/grounded_9ece330ce08ab58a588e/best.pt` and the original pilot scene calibration. The v9 test submission ZIP alone cannot reconstruct a trained model. The first configuration cell stops cheaply if these artifacts are missing. No v7/v9/v11 model is retrained to replace a missing file.

Use T4. The Qwen backbone stays completely frozen. V12 starts from the exact v9 head, expands its training subset from 1,500 to 3,000 physical-route groups, reuses original grounded features, and fine tunes ONLY the small head at a low learning rate. **Total new optimization is capped at 300 updates**, with a 10-minute training budget per call and a 45-minute session budget for new feature encoding. These are execution limits, not measured wall-clock forecasts; model downloads, raw-index reconstruction, data transfer, scoring and test inference add time. No four-day training plan is scheduled.

The original v9 weights are hashed and preserved. A zero-update parent is a valid fallback. Pilot evaluation compares baseline and candidate on exactly the same seen/unseen episodes, selects blending on tuning image groups and reports separate confirmation gains and bootstrap intervals. Repeated public validation is not a pristine benchmark. No test labels, cross-episode instruction sharing or ID-to-route rules are used. Nothing is submitted automatically.
''')
code(old(1))
setup=old(2)
setup=setup.replace("NEW_STORE=MODEL_STORE/'v9_grounded';NEW_STORE.mkdir(exist_ok=True)","SOURCE_STORE=MODEL_STORE/'v9_grounded'\nNEW_STORE=MODEL_STORE/'v12_fast';NEW_STORE.mkdir(exist_ok=True)")
setup=setup.replace("WORK=Path('/content/spatialforge_v9')","WORK=Path('/content/spatialforge_v12')")
setup=setup.replace("MAX_TRAIN_ROUTE_GROUPS=1500 if STAGE=='pilot' else 0","MAX_TRAIN_ROUTE_GROUPS=3000  # Fixed 2x v9 pilot expansion; full validation does not expand training again.")
setup=setup.replace("VALIDATION_GROUPS_PER_FOLD=64 if STAGE=='pilot' else 0","VALIDATION_GROUPS_PER_FOLD=64  # Set to 0 ONLY after a promising paired pilot.")
setup=setup.replace("revision_file=NEW_STORE/'grounded_configuration.json'","revision_file=SOURCE_STORE/'grounded_configuration.json'")
setup=setup.replace("revision_file.write_text(","(NEW_STORE/'grounded_configuration.json').write_text(")
setup=setup.replace("WARM_START_SMALLER_STAGE=True;NEW_RUN_SUFFIX=''","WARM_START_SMALLER_STAGE=False;NEW_RUN_SUFFIX='v12-fast'")
marker="VLM_ID='Qwen/Qwen2.5-VL-3B-Instruct'"
preflight="""REFERENCE_REPORT=json.loads(REFERENCE_REPORT_JSON)
REFERENCE_PATH=SOURCE_STORE/'runs'/'grounded_9ece330ce08ab58a588e'/'best.pt'
SCENE_PATH=SOURCE_STORE/'reports'/REFERENCE_REPORT['grounded_head']['tag']/'pilot'/'scene_groups.joblib'
required=[REFERENCE_PATH,SCENE_PATH,SOURCE_STORE/'grounded_configuration.json',MODEL_STORE/'model_revisions.json',MODEL_STORE/'runs'/'control_279446f72aea84ae337f'/'best.pt',MODEL_STORE/'runs'/'token_1d395564e640d4e0a2a7'/'best.pt']
missing=[str(p) for p in required if not p.is_file()]
assert not missing,'STOP: no large download or training has started. Copy your original v9 artifacts first. Missing: '+', '.join(missing)
reference_payload=torch.load(REFERENCE_PATH,map_location='cpu',weights_only=True)
reference_digest=hashlib.sha256()
for name,value in reference_payload['weights'].items():
    reference_digest.update(name.encode());reference_digest.update(value.detach().contiguous().cpu().numpy().tobytes())
assert reference_digest.hexdigest()==REFERENCE_REPORT['grounded_head']['weights_hash'],'STOP: reference weights differ from submitted v9; no backbone download/training started.'
del reference_payload
HEAD_BATCH_SIZE=64;MAX_HEAD_UPDATES=300;HEAD_SECONDS=10*60
SESSION_DEADLINE=time.monotonic()+45*60
V11_INPUTS=Path('/content/drive/MyDrive/SpatialForge_v11_fresh')
PERSIST=V11_INPUTS
EXPECTED=dict(train=86439,val_seen=10806,val_unseen=4500)
RAW_VERSION='v11-immutable-initial-parts-v1'
FORCE_EXPERIMENTAL_EXPORT=False
"""
setup=setup.replace(marker,preflight+'\n'+marker)
code('REFERENCE_REPORT_JSON='+repr(json.dumps(reference))+'\n'+setup+"\nassert GROUND_TAG==REFERENCE_REPORT['grounded_head']['feature_tag'],'Original v9 grounded configuration differs; do not regenerate incompatible features.'")
for i in [3,5,6,7,8,9,10,11,12,13]:code(old(i))
code((ROOT/'spatialforge_v11/storage.py').read_text())
code(old(15))
code(old(18))
code(old(19))
code(old(20))
code(old(23))
code((ROOT/'spatialforge_v12/fast_upgrade.py').read_text())
md('''## Verify the actual v9 head before feature extraction

The checkpoint must match the original reported hash, not merely have a matching filename. Keep the original folder intact. New artifacts go into `v12_fast`. The prior SQLite feature databases are copied locally for read-only recovery; new features are saved in verified immutable ZIP shards. An interrupted feature pass can reuse completed new encodings.
''')
code("reference_model=restore_v9_reference()\nSCENE_BUNDLE=joblib.load(SCENE_PATH)\nassert SCENE_BUNDLE['feature_tag']==GROUND_TAG\nprint('Verified submitted-v9 head:',checkpoint_hash(reference_model))")
code(defs(old(16),{'records_fingerprint'}))
code('''rows=load_records(prepare_archive('train',0),'train',86439)
old_internal=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in rows])
train_indices=np.flatnonzero(~old_internal)
original_pilot=pilot_rows(rows,1500)
assert SCENE_BUNDLE['training_key']==records_fingerprint(original_pilot),'Scene calibration is not the original v9 pilot bundle'
training_rows=pilot_rows(rows,MAX_TRAIN_ROUTE_GROUPS)
NEW_TRAIN_KEY=records_fingerprint(training_rows)
internal=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in training_rows])
fit_indices=np.flatnonzero(~internal);holdout_indices=np.flatnonzero(internal)
assert {training_rows[i]['image_hash'] for i in fit_indices}.isdisjoint({training_rows[i]['image_hash'] for i in holdout_indices})
NEW_SPLIT_KEY=hashlib.sha256(fit_indices.tobytes()+holdout_indices.tobytes()).hexdigest()
SESSION_DEADLINE=time.monotonic()+45*60
GROUND_FEATURES=grounded_features(training_rows)
dataset=GroundedDataset(training_rows,GROUND_FEATURES)
print('Expanded rows:',len(training_rows),'original pilot:',len(original_pilot))
''')
md('''## Bounded small-head update

There is no navigation backpropagation through Qwen. At most 300 new optimizer updates are performed across all resumptions of this run. The unchanged v9 head is scored first and remains the fallback if internal scoring does not improve. Time budgets are checked between operations; they cannot interrupt blocked Drive I/O or a running GPU kernel. A budget interruption never means a new run starts automatically.
''')
code("SESSION_DEADLINE=time.monotonic()+45*60\ncandidate_model,CANDIDATE_INFO=train_fast_head(reference_model,dataset,fit_indices,holdout_indices)\nprint(json.dumps(CANDIDATE_INFO,indent=2))")
md('''## Matched v9 comparison — both validation domains

This computes the actual old v9 blend, using its pinned v7 weights, original scene scales and alpha 0.25. New-head mixture and v7/new-head blending are selected on tuning image groups only, with the unchanged v9 baseline explicitly available. Pilot confirmation requires at least one point gain and a positive paired image-bootstrap lower bound on BOTH splits. The report separately states whether 60 was reached. Do not infer a hidden-test score from this check.

If the pilot fails, stop; do not expand training or submit by default. If it passes, set `VALIDATION_GROUPS_PER_FOLD=0` and rerun this evaluation cell for full validation, reusing features and the same trained models.
''')
code('''SESSION_DEADLINE=time.monotonic()+45*60
clip=CLIPModel.from_pretrained(CLIP_ID,token=False,revision=CLIP_REV).to(DEVICE).eval()
train_features=cache_features(rows)
del clip;gc.collect();torch.cuda.empty_cache()
old_bank,old_routes,old_lengths=build_control_retrieval_bank()
RESULTS={}
for split,expected in [('val_seen',10806),('val_unseen',4500)]:
    records=validation_records(load_records(prepare_archive(split,0),split,expected),VALIDATION_GROUPS_PER_FOLD)
    features=grounded_features(records)
    parent,parent_n=predict_fast(reference_model,features)
    new,new_n=predict_fast(candidate_model,features)
    scene=predict_scene_groups(SCENE_BUNDLE,features)
    scales={int(k):v for k,v in REFERENCE_REPORT['scene_scales'].items()}
    parent=apply_scene_scales(parent,scene,scales);new=apply_scene_scales(new,scene,scales)
    clip=CLIPModel.from_pretrained(CLIP_ID,token=False,revision=CLIP_REV).to(DEVICE).eval()
    old_features=cache_features(records)
    del clip;gc.collect();torch.cuda.empty_cache()
    old_dataset=RouteDataset(records,old_features,with_targets=False)
    head,head_n=cached_prediction(control_model,old_dataset,'control',CONTROL_INFO['tag'])
    token,token_n=cached_prediction(token_model,old_dataset,'token',TOKEN_INFO['tag'])
    retrieved,retrieved_n=control_retrieval_prediction(old_features,old_bank,old_routes,old_lengths)
    base=blend_predictions(retrieved,head,.5);base_n=np.clip(np.rint(.5*retrieved_n+.5*head_n),1,64).astype(np.int64)
    old=blend_predictions(base,token,V7_ALPHA);old_n=np.clip(np.rint((1-V7_ALPHA)*base_n+V7_ALPHA*token_n),1,64).astype(np.int64)
    confirm=np.asarray([int(hashlib.sha256(('v12-confirm:'+r['image_hash']).encode()).hexdigest()[:8],16)%2==0 for r in records])
    assert confirm.any() and (~confirm).any()
    RESULTS[split]=dict(records=records,v7=old,v7_n=old_n,parent_head=parent,parent_n=parent_n,new_head=new,new_n=new_n,confirm=confirm)
V12_REPORT=select_fast_policy(RESULTS)
print(json.dumps(V12_REPORT,indent=2))
from google.colab import files
files.download(str(NEW_STORE/'v12_validation.json'))
''')
md('''## Export only after reviewing the paired evidence

Default export requires full validation, confirmed improvement over v9, and local 60 on both splits. `FORCE_EXPERIMENTAL_EXPORT=True` permits an explicitly experimental export after completed validation; it does not change scores or the report. Test inference may take additional GPU time even though no training occurs. All policies use only the given episode's initial image and instruction. Translations are capped at 2.45 m in both validation and export, addressing the server limit that rejected v11.
''')
export=defs((ROOT/'spatialforge_v11/evaluation.py').read_text(),{'test_records'})
export=export.replace('NumpyOnlyUnpickler','NumpyOnlyUnpickler').replace('sha_file(image)','stream_hash(image)')
code(export)
code('''def export_fast_upgrade():
    assert checkpoint_hash(reference_model)==V12_REPORT['reference_head_hash']
    assert checkpoint_hash(candidate_model)==V12_REPORT['candidate']['weights_hash']
    if not V12_REPORT['export_ready'] and not FORCE_EXPERIMENTAL_EXPORT:
        print('No export: inspect paired v12_validation.json. No hidden-test gain is established.');return None
    selected=V12_REPORT['selected']
    if selected['head_mix']==0:
        print('The tuning set selected unchanged v9. Keep your existing v9 submission; no new test inference needed.');return None
    records=test_records();SESSION_DEADLINE_OLD=globals()['SESSION_DEADLINE']
    globals()['SESSION_DEADLINE']=time.monotonic()+45*60
    features=grounded_features(records)
    parent,parent_n=predict_fast(reference_model,features);new,new_n=predict_fast(candidate_model,features)
    scene=predict_scene_groups(SCENE_BUNDLE,features);scales={int(k):v for k,v in REFERENCE_REPORT['scene_scales'].items()}
    parent=apply_scene_scales(parent,scene,scales);new=apply_scene_scales(new,scene,scales)
    mix=selected['head_mix'];alpha=selected['v7_head_alpha']
    head=blend_predictions(parent,new,mix);head_n=np.clip(np.rint((1-mix)*parent_n+mix*new_n),1,64).astype(np.int64)
    clip_local=CLIPModel.from_pretrained(CLIP_ID,token=False,revision=CLIP_REV).to(DEVICE).eval()
    globals()['clip']=clip_local;old_features=cache_features(records)
    del globals()['clip'];del clip_local;gc.collect();torch.cuda.empty_cache()
    ds=RouteDataset(records,old_features,with_targets=False)
    ctrl,ctrl_n=cached_prediction(control_model,ds,'control',CONTROL_INFO['tag'])
    tok,tok_n=cached_prediction(token_model,ds,'token',TOKEN_INFO['tag'])
    retrieved,retrieved_n=control_retrieval_prediction(old_features,old_bank,old_routes,old_lengths)
    base=blend_predictions(retrieved,ctrl,.5);base_n=np.clip(np.rint(.5*retrieved_n+.5*ctrl_n),1,64).astype(np.int64)
    old=blend_predictions(base,tok,V7_ALPHA);old_n=np.clip(np.rint((1-V7_ALPHA)*base_n+V7_ALPHA*tok_n),1,64).astype(np.int64)
    points=blend_predictions(old,head,alpha);lengths=np.clip(np.rint((1-alpha)*old_n+alpha*head_n),1,64).astype(np.int64)
    episodes=[dict(episode_id=r['id'],actions=cap_actions(p,n)) for r,p,n in zip(records,points,lengths)]
    assert len(episodes)==15303 and {e['episode_id'] for e in episodes}=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    for e in episodes:
        for a in e['actions']:assert len(a)==3 and np.isfinite(a).all() and math.hypot(a[0],a[1])<=2.45000000001 and abs(a[2])<=math.pi+1e-9
    payload=json.dumps(dict(split='test',episodes=episodes),separators=(',',':'),allow_nan=False)
    out=NEW_STORE/('submission_v12.zip' if V12_REPORT['export_ready'] else 'submission_v12_experimental.zip')
    local=WORK/'submission-stage.zip'
    with zipfile.ZipFile(local,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',payload)
    with zipfile.ZipFile(local) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    verified_copy(local,out);json_report(out.with_suffix('.export.json'),dict(report=V12_REPORT,sha256=stream_hash(out),explicit_override=FORCE_EXPERIMENTAL_EXPORT))
    globals()['SESSION_DEADLINE']=SESSION_DEADLINE_OLD
    files.download(str(out));return out
OUT=export_fast_upgrade()
''')
md('''## Evidence and limits

This notebook has not been run on the full-size T4 model and does not establish a better competition score. It implements a bounded experiment and a matched comparison, rather than asking for another end-to-end training run. The original v9 model, calibration, features and v7 blend are required to substantiate a gain over v9. If missing, stop at preflight and recover the old folder; do not retrain v7/v9 to satisfy the assertion.

Sources: [WorldNav toolkit](https://github.com/roboworld2026/track1), [official LCVN implementation](https://github.com/UWMILab/LCVN), and your original v9_validation.json (reference weights and blend settings). The public metric implementation is bundled; private-server equivalence and hidden-test score cannot be guaranteed.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v12-fast-{i}'.encode()).hexdigest()[:12]
notebook=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v12_V9_Fast_Upgrade.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
path=ROOT/'notebooks/SpatialForge_v12_V9_Fast_Upgrade.ipynb';path.write_text(json.dumps(notebook,indent=1))
for i,c in enumerate(cells):
 if c['cell_type']=='code':
  s=''.join(c['source'])
  if not s.startswith('%'):compile(s,f'cell-{i}','exec')
print(path,'cells',len(cells))
