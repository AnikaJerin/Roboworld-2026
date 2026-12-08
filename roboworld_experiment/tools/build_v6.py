"""Generate a validation-gated follow-up using v5's persistent caches."""
import json,hashlib,pathlib
root=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((root/'notebooks/SpatialForge_v5_T4_Resume.ipynb').read_text())
cells=n['cells'];out=[]
def cell(kind,s):
 c=dict(cell_type=kind,metadata={},source=s.strip().splitlines(True))
 if kind=='code':c.update(execution_count=None,outputs=[])
 return c
for c in cells:
 s=''.join(c['source'])
 if c['cell_type']=='markdown':
  if s.startswith('# SpatialForge v5'):
   s='''# SpatialForge v6 — complete data, full instructions, independent validation

**Track 1 Phase 2. Unmeasured experiment, no top-five claim.** The supplied v5 run scored 26.891357, below the older 27.096260 submission. It stopped preparation at 12,236 records / about 4% archive bytes and skipped independent official validation. This notebook removes that pilot default, reuses the v5 Drive database/features, preserves full instructions through ordered CLIP chunks, and blocks export unless the candidate improves on v5 on an untouched confirmation fold from both released validation splits.

Choose a T4 GPU. Run in order; preparation, feature encoding, and training may need several Colab sessions. Keep the same Drive directory. Streaming reads the full archive but retains only initial images and metadata. This saves disk space, not network transfer. Training remains a small frozen-feature policy, not a reproduction of the much larger official world model. More data or full-text features may help or hurt; the independent check decides whether this candidate is worth a submission.

The v5 baseline uses the supplied run's checkpoint and its exact 12,236-record retrieval bank. The earlier 27.096260 model cannot be reproduced from the submitted ZIP alone, so beating this v5 baseline does **not** prove a gain over that older best model. Keep your older best submission.
'''
  elif s.startswith('## Prepare a compact'):
   s='''## Finish the archive, resuming from the saved cursor

`PREPARE_RECORDS=0` means continue through the entire archive. The prior `Archive finished: 0` output was a deliberate pilot stop, not proof of corruption. No future frames are saved. Data and cursor commit together; interruption repeats at most an uncommitted block. The final completion check must pass before training. A full pass includes every raw record, but records that violate the existing 1–64-action model constraint are still listed in the rejection report.
'''
  elif s.startswith('## Optional small-head'):
   s='''## Train the expanded-feature head, with resume and early stopping

V5's known checkpoint is retained for comparison. The v6 head starts its own compatible run and stops after five epochs without internal validation-loss improvement. It saves its optimizer, epoch, torch RNG, and best/last weights. Increasing epochs resumes the same run. Full-instruction features have a different shape, so old weights are not silently loaded into this model.
'''
  elif s.startswith('## Independent official validation'):
   s='''## Required independent seen/unseen evaluation

Prepare both complete validation archives with the same cursor/cache mechanism. Use image-hash groups to divide each official split into a tuning fold and an untouched confirmation fold. No validation targets enter gradient training or retrieval. Blend selection uses only the tuning fold; export requires a positive paired, image-group-bootstrap confidence bound on **each** confirmation split compared with the exact v5 baseline.

This is local development evidence, not proof of leaderboard improvement. The default evaluates the full released splits and can be slow because the released geometric scorer is computationally intensive; completed per-image-group scores are cached on Drive. Repeatedly changing models after inspecting confirmation results eventually overfits that set too.
'''
  elif s.startswith('## Build a validated submission'):
   s='''## Export only after the validation gate passes

If the gate fails, stop here and inspect `v6_independent_validation.json`; no new ZIP is produced. The selected retrieval bank contains all prepared training rows. Full test coverage and finite action triples are checked. Passing this gate establishes a local improvement over this v5 run, not top-five readiness or a proven improvement over the older 27.096260 model.
'''
  elif s.startswith('## Next experiments'):
   s='''## Report back before treating the candidate as competitive

Share `v6_independent_validation.json` and the printed training/data summaries. Keep the older best leaderboard submission. If the gate fails, changing the export assertion would defeat the evidence check; investigate the official split results instead. If the gate passes, the exported ZIP is a reasonable next controlled test, with no promised test score.

Sources: [WorldNav toolkit](https://github.com/roboworld2026/track1), [LCVN](https://github.com/UWMILab/LCVN). Existing 77-token CLIP features, compact records, and v5 weights are reused. V6 adds full-instruction ordered chunks and a new compatible head. Full archive parsing, GPU training, and official evaluation must still run in Colab; only local syntax and synthetic logic checks have been performed by the assistant.
'''
  out.append(cell('markdown',s));continue
 if s.startswith('from google.colab import drive'):
  s=s.replace('PREPARE_RECORDS=12000','PREPARE_RECORDS=0')
  s+='''
# Known submitted v5 run; this exact baseline must remain available.
BASELINE_KEY='81b80b1948f05425030bf5ba411d14a5495ad895dc197621e50de7e694318c7d'
BASELINE_RUN='86ba533e376013c48903'
BASELINE_CHECKPOINT=DRIVE/'runs'/BASELINE_RUN/'best.pt'
assert BASELINE_CHECKPOINT.exists(), 'Keep the supplied v5 run checkpoint on Drive for a fair comparison.'
V6=DRIVE/'v6';V6.mkdir(exist_ok=True)
'''
 if s.startswith('import sqlite3, requests'):
  marker="TRAIN_DB=prepare_archive('train',PREPARE_RECORDS)"
  snapshot='''# Snapshot the existing v5 retrieval bank before extending its database.
baseline_manifest=V6/'v5_bank_ids.json'
if not baseline_manifest.exists():
    assert (DRIVE/'train_initial_only.sqlite').exists(), 'v5 compact database is required.'
    with sqlite3.connect(DRIVE/'train_initial_only.sqlite') as baseline_con:
        ids=[r[0] for r in baseline_con.execute("SELECT parent FROM parts GROUP BY parent HAVING COUNT(*)=2 ORDER BY parent")]
    assert len(ids)==12236, 'Database no longer matches the supplied v5 run. Preserve/recover its original bank rather than using a different baseline.'
    baseline_manifest.write_text(json.dumps(ids))
'''
  s=s.replace(marker,snapshot+'\n'+marker)
  s=s.replace("con=sqlite3.connect(TRAIN_DB)","con=sqlite3.connect(TRAIN_DB)\nassert con.execute(\"SELECT value FROM state WHERE key='complete'\").fetchone()[0]=='1', 'Preparation incomplete; rerun this cell before training.'")
 if s.startswith('rows=[];rejected=[]'):
  s+='''
baseline_ids=set(json.loads(baseline_manifest.read_text()))
baseline_rows=[r for r in rows if r['id'] in baseline_ids]
baseline_fingerprint=hashlib.sha256(json.dumps([(r['id'],r['image_hash'],r['instruction'],r['actions']) for r in baseline_rows],separators=(',',':')).encode()).hexdigest()
assert baseline_fingerprint==BASELINE_KEY, 'Baseline bank fingerprint mismatch; comparison would not be valid.'
print('Exact v5 baseline records recovered:',len(baseline_rows))
'''
 if s.startswith('from transformers import CLIPModel'):
  # Pin CLIP to the exact supplied v5 revision for comparable caches.
  s=s.replace("CLIP_REVISION=HfApi().model_info(CLIP_ID).sha", "CLIP_REVISION='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'")
  s+='''
V5_FEATURE_VERSION=FEATURE_VERSION
v5_cached_features=cached_features
Xall_v5=Xall.copy()
# Image features are shared; token chunk features retain every instruction token.
TEXT_SLOTS=8
LONG_VERSION=FEATURE_VERSION+':ordered-all-token-chunks-8-v1'
@torch.inference_mode()
def long_text_features(items):
    directory=V6/'long_text_features';directory.mkdir(exist_ok=True)
    results=[]
    for begin in tqdm(range(0,len(items),128),desc='Persistent full-instruction shards'):
        batch=items[begin:begin+128]
        key=hashlib.sha256(json.dumps([LONG_VERSION,[(r['id'],r['instruction']) for r in batch]]).encode()).hexdigest()
        path=directory/(key+'.npy')
        if not path.exists():
            encoded=processor.tokenizer([r['instruction'] for r in batch],add_special_tokens=False,truncation=False)['input_ids']
            payload=[];owners=[];slots=[]
            for owner,tokens in enumerate(encoded):
                chunks=[tokens[t:t+75] for t in range(0,len(tokens),75)] or [[]]
                for j,chunk in enumerate(chunks):
                    payload.append([processor.tokenizer.bos_token_id]+chunk+[processor.tokenizer.eos_token_id])
                    owners.append(owner)
                    slots.append(min(j,TEXT_SLOTS-1) if len(chunks)<=TEXT_SLOTS else min(TEXT_SLOTS-1,j*TEXT_SLOTS//len(chunks)))
            sums=np.zeros((len(batch),TEXT_SLOTS,512),dtype=np.float32)
            counts=np.zeros((len(batch),TEXT_SLOTS,1),dtype=np.float32)
            for j in range(0,len(payload),32):
                token_batch=processor.tokenizer.pad({'input_ids':payload[j:j+32]},padding=True,return_attention_mask=True,return_tensors='pt')
                features=clip.get_text_features(**{k:v.to(DEVICE) for k,v in token_batch.items()})
                if not isinstance(features,torch.Tensor):features=features.pooler_output
                features=F.normalize(features.float(),dim=-1).cpu().numpy()
                for z,feature in enumerate(features,j):
                    sums[owners[z],slots[z]]+=feature;counts[owners[z],slots[z]]+=1
            value=(sums/np.maximum(counts,1)).reshape(len(batch),-1)
            assert np.isfinite(value).all()
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,value)
            os.replace(tmp,path)
        value=np.load(path,allow_pickle=False)
        assert value.shape==(len(batch),TEXT_SLOTS*512)
        results.append(value)
    return np.concatenate(results)
def expanded_features(items,base=None):
    base=v5_cached_features(items) if base is None else base
    return np.concatenate([base[:,:512],long_text_features(items)],axis=1)
Xall=expanded_features(rows,Xall_v5)
Xtr=Xall[tr];Xva=Xall[va]
FEATURE_VERSION=LONG_VERSION
print('Expanded feature shape:',Xall.shape)
'''
 if s.startswith('NearestNeighbors=FastCosineIndex'):
  s=s.replace('V=Xtr.shape[1]//2','V=512')
 if s.startswith('class RouteExpert'):
  # Preserve the original model's class before defining the new input split.
  baseline_definition=s+'\nV5Head=SpatialForgeV3\n'
  new_definition=s.replace('half=dim//2','half=512').replace('nn.Linear(half,384),nn.LayerNorm(384),nn.GELU())\n        self.fuse','nn.Linear(dim-half,384),nn.LayerNorm(384),nn.GELU())\n        self.fuse').replace("x[:,:x.shape[1]//2]","x[:,:512]").replace("x[:,x.shape[1]//2:]","x[:,512:]")
  # V5Head.forward resolves global RouteExpert only at instantiation; same architecture is retained.
  s=baseline_definition+'''\nbaseline_model=V5Head(1024).to(DEVICE)
baseline_model.load_state_dict(torch.load(BASELINE_CHECKPOINT,map_location='cpu',weights_only=True)['state_dict'])
baseline_model.eval()
'''+new_definition
 if s.startswith('TRAIN_HEAD=True'):
  s=s.replace('EPOCHS=30','EPOCHS=25').replace("':head-v1'","':head-v6-fulltext-v1'").replace("RUN=DRIVE/'runs'/RUN_KEY", "RUN=V6/'runs'/RUN_KEY")
  s=s.replace('start_epoch=0;best_loss', 'stale_epochs=0\nPATIENCE=5\nstart_epoch=0;best_loss')
  s=s.replace("start_epoch=ck['epoch'];best_loss=ck['best_loss'];history=ck['history']", "start_epoch=ck['epoch'];best_loss=ck['best_loss'];history=ck['history']\n    stale_epochs=ck.get('stale_epochs',0)")
  s=s.replace('for epoch in range(start_epoch,EPOCHS):',"for epoch in range(start_epoch,EPOCHS):\n        if stale_epochs>=PATIENCE:\n            print('Early stopping: validation loss stopped improving.');break")
  s=s.replace('improved=value<best_loss;best_loss=min(best_loss,value)', 'improved=value<best_loss-1e-5;best_loss=min(best_loss,value)\n        stale_epochs=0 if improved else stale_epochs+1')
  s=s.replace('ck=dict(run_key=', 'ck=dict(stale_epochs=stale_epochs,run_key=')
 if s.startswith('def head_predict(X)'):
  s=s.replace("(DRIVE/'selection.json')", "(V6/'internal_selection.json')")
 if s.startswith('EVALUATE_OFFICIAL='):
  # replaced below by mandatory validation selector
  s=(root/'tools/v6_validation_cell.txt').read_text()
 if s.startswith('OUT=WORK/'):
  s=s.replace("OUT=WORK/'submission.zip'", "assert VALIDATION_GATE, 'No export: independent validation failed to establish improvement. Inspect v6_independent_validation.json.'\nOUT=WORK/'submission_v6.zip'")
  s=s.replace('Xtest=cached_features(queries)','Xtest=expanded_features(queries)')
  s=s.replace("DRIVE/'submission_v5.zip'","V6/'submission_v6.zip'")
 out.append(cell('code',s))
n['cells']=out;n['metadata']['colab']['name']='SpatialForge_v6_FullData_Validation.ipynb'
for i,c in enumerate(out):c['id']=hashlib.sha256(f'v6-{i}'.encode()).hexdigest()[:12]
p=root/'notebooks/SpatialForge_v6_FullData_Validation.ipynb';p.write_text(json.dumps(n,indent=1));print(p)
