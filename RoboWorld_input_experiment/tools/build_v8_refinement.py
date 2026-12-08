"""Build a full checkpoint-refinement workflow; no old validation report or training reset."""
import ast,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
v8=json.loads((root/'notebooks/SpatialForge_v8_Checkpoint_Diagnostics.ipynb').read_text())
v7=json.loads((root/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
code7=[''.join(c['source']) for c in v7['cells'] if c['cell_type']=='code']
def find(prefix):return next(s for s in code7 if s.startswith(prefix))
def definitions(path,names):
 s=path.read_text();tree=ast.parse(s)
 return '\n\n'.join(ast.get_source_segment(s,node) for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names)
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.strip().splitlines(True)))
def code(s):cells.append(dict(cell_type='code',metadata={},source=s.strip().splitlines(True),execution_count=None,outputs=[]))
md('''# SpatialForge v8 — score-aligned refinement from your retained v7 weights

**Requires your retained v7 checkpoints and `model_revisions.json`; does not require the missing validation JSON.** It never overwrites the v7 models and never starts the main models from random initialization. This is an additional fine-tuning experiment, not zero training and not a promised 60+ score.

Your submitted score is **34.920263**, with full-route fidelity **0.428748** and heading/turn fidelity **0.846167**. Route geometry is the larger observed gap. V7 trained against an average route-error proxy, while the released score depends on full-route distance and excess travel. V8 adds a discrete Fréchet-distance surrogate, endpoint/shape/turn/excess-travel terms, and a stronger quality-based mode-selection term. Discrete Fréchet is a training surrogate; it is not identical to the official continuous metric.

The default is **up to three additional epochs at 10× lower learning rates**, starting from your saved v7 best weights. It first saves the parent model's internal validation result as the baseline checkpoint, so a worse refinement can fall back to the parent. Checkpoint selection uses 512 internal holdout examples rather than 128. No control-model retraining is performed.

Afterward it reconstructs the v7 baseline and compares refined candidates on the same complete official validation inputs and image-group folds. Model blending and XY-scale calibration use tuning groups only; confirmation results include paired grouped confidence intervals. The prior confirmation set has already been inspected, so repeated experimentation can overfit it. No hidden test references or test-ID mappings are used.

**A score of 60 is not established.** This notebook is a concrete metric-aligned experiment with a measured comparison, not a guarantee. It can fail to improve; the report and parent weights are retained in that case.
''')
# Reuse configuration/encoder/data definitions from the checkpoint-only notebook, with a separate output tree.
for c in v8['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if s.startswith('%pip'):code(s)
 elif s.startswith('from pathlib import Path'):
  s=s.replace("WORK=Path('/content/spatialforge_v8')","WORK=Path('/content/spatialforge_v8_refine')")
  s=s.replace("REPORT_STORE=MODEL_STORE/'v8_diagnostics'","REPORT_STORE=MODEL_STORE/'v8_refinement'")
  s=s.replace('GROUPS_PER_FOLD=32','GROUPS_PER_FOLD=0')
  s+='''\nREFINE_EPOCHS=3
PATIENCE=2
SAVE_EVERY_UPDATES=100
INTERNAL_SCORE_EXAMPLES=512
ACCUMULATE=8
NEW_RUN_SUFFIX=''  # Change explicitly only if all refinement checkpoints are corrupt or for a new experiment.
MIN_CONFIRM_GAIN=2.0
EXPORT_ONLY_IF_VALIDATED=True
TEST_DRIVE_FILE_ID='1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v'
assert DEVICE=='cuda', 'Fine-tuning requires an NVIDIA GPU; select T4.'
'''
  code(s)
 elif s.startswith('class NumpyOnlyUnpickler') or s.startswith('# Archive reader v2') or s.startswith('def load_records') or s.startswith('def integrate(') or s.startswith('revision_path=MODEL_STORE') or s.startswith('def stream_hash') or s.startswith('"""Spatial-token') or s.startswith("METRIC_TAG='"):
  code(s)
# Loader only: no oracle/diagnostic run needed to begin refinement.
code(definitions(root/'spatialforge_v8/diagnostics.py',{'read_existing_checkpoint'}))
code('''import copy
control_model=PooledControl(POINTS,MAX_ACTIONS)
control_model,CONTROL_INFO=read_existing_checkpoint(control_model,'control')
encoder=AutoModel.from_pretrained(TEXT_ID,revision=TEXT_REV)
for p in encoder.parameters():p.requires_grad=False
for layer in encoder.transformer.layer[-2:]:
    for p in layer.parameters():p.requires_grad=True
token_model=TokenRoutePolicy(encoder,points=POINTS,modes=4,max_actions=MAX_ACTIONS)
token_model,V7_TOKEN_INFO=read_existing_checkpoint(token_model,'token')
# Keep the exact parent in CPU memory for matched validation, without copying it back to Drive.
v7_token_model=copy.deepcopy(token_model).cpu().eval()
for info in [CONTROL_INFO,V7_TOKEN_INFO]:info['tag']=info['tag']+'_'+info['weights_hash'][:16]
del encoder;gc.collect()
print('V7 parent models restored; their source files will not be changed.')
''')
md('''## Rebuild reusable training inputs and local features

Because the large data/feature caches were deleted, these must be downloaded/encoded again. That does not discard trained weights. Archive scans retain only initial frames/metadata; no raw 57.6 GB TAR is stored. Compact input databases persist under `v8_validation_inputs`; corpus feature matrices stay on temporary Colab disk. The complete retained project plus new caches must fit within your available Drive space. The archive reader handles `0000.jpg` and validates split coverage.
''')
code('''def records_fingerprint(records):
    h=hashlib.sha256()
    for r in records:h.update(json.dumps([r['id'],r['image_hash'],r['instruction'],r['actions']],separators=(',',':')).encode())
    return h.hexdigest()
rows=load_records(prepare_archive('train',0),'train',86439)
TRAIN_KEY=records_fingerprint(rows)
internal=np.asarray([int(hashlib.sha256(('v7-internal:'+r['image_hash']).encode()).hexdigest()[:8],16)%20==0 for r in rows])
train_indices=np.flatnonzero(~internal);internal_indices=np.flatnonzero(internal)
assert len(train_indices)>1000 and len(internal_indices)>=INTERNAL_SCORE_EXAMPLES
assert {rows[i]['image_hash'] for i in train_indices}.isdisjoint({rows[i]['image_hash'] for i in internal_indices})
SPLIT_KEY=hashlib.sha256(train_indices.tobytes()+internal_indices.tobytes()).hexdigest()
clip=CLIPModel.from_pretrained(CLIP_ID,revision=CLIP_REV).to(DEVICE).eval()
train_features=cache_features(rows)
train_dataset=RouteDataset(rows,train_features)
del clip;gc.collect();torch.cuda.empty_cache()
print('Prepared',len(rows),'rows; existing model weights retained.')
''')
md('''## Fine-tune the saved model with route-distance-aligned supervision

Only the already trainable last two language layers and route decoder are updated. The frozen public weights retain their pinned revisions. Optimizer state starts fresh for this refinement schedule; a new refinement checkpoint then saves its own optimizer, AMP scaler and next-sample cursor every 100 updates. Reconnecting and rerunning restores the refinement cursor. V7 checkpoint directories remain read-only.
''')
code((root/'spatialforge_v8/refinement.py').read_text())
code((root/'spatialforge_v7/checkpoints.py').read_text())
training=(root/'spatialforge_v7/training.py').read_text()
training=training.replace('lr=2e-5),dict(params=head,lr=2e-4)','lr=2e-6),dict(params=head,lr=2e-5)')
# Initialize best to the actual parent score, not -1, so an unhelpful fine-tune cannot replace the parent.
marker="    for epoch in range(state['epoch'],epochs):"
initial='''    if state['best_score']<0 and state['epoch']==0 and state['offset']==0:
        p,l=predict_dataset(model,dataset,evaluation_indices,kind,batch_size=4)
        initial=np.asarray([episode_metrics(q,n,dataset.records[i]) for q,n,i in zip(p,l,evaluation_indices)])
        state['best_score']=float(initial[:,0].mean())
        state['history'].append(dict(epoch=0,internal_score=state['best_score'],note='retained v7 parent before refinement'))
        save_run(directory,'best.pt',model,optimizer,scaler,state,run_tag)
        save_run(directory,'last.pt',model,optimizer,scaler,state,run_tag)
        print('Parent internal Score:',state['best_score'])
'''
assert marker in training;training=training.replace(marker,initial+'\n'+marker)
code(training)
code('''MODEL_VERSION='v8-frechet-refine-v1:parent-'+V7_TOKEN_INFO['weights_hash'][:16]
# The existing loop calls this global loss name; no architecture/parameter names change.
multimodal_route_loss=score_aligned_loss
feature_store=STORE
STORE=REPORT_STORE
try:
    token_model,new_info=train_model(token_model,train_dataset,train_indices,internal_indices,'token',REFINE_EPOCHS)
finally:
    STORE=feature_store
h=hashlib.sha256()
for name,p in token_model.named_parameters():
    if p.requires_grad:h.update(name.encode());h.update(p.detach().contiguous().cpu().numpy().tobytes())
TOKEN_INFO=dict(new_info,weights_hash=h.hexdigest(),parent_weights_hash=V7_TOKEN_INFO['weights_hash'])
print('Refinement complete or resumed. Source v7 models remain unchanged.')
''')
md('''## Full comparison with the reconstructed v7 method

This section compares the same parent v7 weights, four-expert head, training retrieval bank, and fold rule against the refined method. It reconstructs the old blend choice on tuning groups because the original report is not required. If the historical submission manually overrode its blend, this reconstruction may differ from that ZIP. Scale/blend searches select on tuning groups; confirmation scores do not select the winner.

Candidate predictions and metric batches persist as small shards. Model feature caches remain local. A new report is saved after each split and downloaded at the end, independently of notebook autosave.
''')
eval_source=(root/'spatialforge_v7/evaluation.py').read_text();tree=ast.parse(eval_source)
names={'blend_predictions','cached_prediction','cached_metrics','group_bootstrap','build_control_retrieval_bank','control_retrieval_prediction'}
eval_defs='\n\n'.join(ast.get_source_segment(eval_source,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names)
eval_defs=eval_defs.replace("directory=STORE/'predictions'","directory=REPORT_STORE/'predictions'").replace("directory=STORE/'metrics'","directory=REPORT_STORE/'metrics'")
code(eval_defs)
code((root/'spatialforge_v8/validation.py').read_text())
code('''VALIDATION_REPORT=validate_refinement()
from google.colab import files
files.download(str(WORK/'v8_refinement_validation.json'))
print('Export gate:',VALIDATION_REPORT['validation_pass'])
''')
md('''## Export a Phase 2 candidate only after measured improvement

The default requires at least a two-point confirmation gain and a positive grouped-bootstrap lower confidence bound on both splits compared with reconstructed v7. Passing this local check does not predict a 60 hidden-test score. If it fails, the parent models are still available and the report explains the result. No upload to CodaBench is performed automatically.
''')
export=(root/'spatialforge_v7/export.py').read_text()
export=export.replace("TEST_ZIP=STORE/'worldnav_test.zip'","TEST_ZIP=WORK/'worldnav_test.zip'")
export=export.replace("predicted,predicted_length=cached_prediction(token_model,test_dataset,'token',TOKEN_INFO['tag'])", "predicted,predicted_length=cached_prediction(token_model,test_dataset,'token',TOKEN_INFO['tag'])\npredicted=predicted.copy();predicted[...,:2]*=float(VALIDATION_REPORT['selected_scale'])")
export=export.replace("OUT=STORE/'submission_v7.zip'","OUT=REPORT_STORE/'submission_v8.zip'")
code(export)
md('''## What to send back

Send `v8_refinement_validation.json` before spending further runs. It reports the reconstructed v7 and refined scores, full-route fidelity, goal success, selected scale/blend, and confidence intervals. Keep the current 34.920263 submission as the known result until a stronger candidate is officially scored.

Tests cover synthetic discrete Fréchet values and gradients, model loss/gradient compatibility, checkpoint recovery and parent retention, plus notebook syntax. Actual dataset fine-tuning, T4 wall time, and score improvement still require execution. This is a testable route-quality change, not a demonstrated substantial score gain or a 60+ guarantee.
''')
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v8-refine-{i}'.encode()).hexdigest()[:12]
n=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v8_Score_Refinement.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
p=root/'notebooks/SpatialForge_v8_Score_Refinement.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
