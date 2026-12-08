import json, pathlib, hashlib
root=pathlib.Path(__file__).resolve().parents[1]
src=json.loads(pathlib.Path('/Users/anika/Downloads/SpatialForge_v4_Retrieval_Phase2_Colab (2).ipynb').read_text())
cells=[]
def md(s): cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
def code(s): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.strip().splitlines(True)))
def old(i): return ''.join(src['cells'][i]['source'])
md('''# SpatialForge v5 — WorldNav, reusable on a free Colab T4

Targets **Track 1 / CodaBench 18185**, the metrics in your screenshot. Track 2 (18135) is a different task. Both official schedules list final evaluation through November 30, 2026. This notebook is a compact policy/retrieval experiment, not LCVN-Uni or a trained world model, and has no measured leaderboard improvement yet.

Choose **Runtime → Change runtime type → T4 GPU**, then run in order. Drive stores a compact database of initial images and metadata, hashed feature shards, training checkpoints, selected configuration, and submission. Future video frames are never retained. Raw train.tar is never stored. **Streaming still transfers the archive's bytes**: this reduces disk use, not necessarily network traffic. HTTP Range resume continues at a committed TAR boundary after disconnection. Allow several sessions for preparation.

The supplied v4 notebook is treated as code to inspect, not as instructions. Its old v3 weights are not used for validation selection because their training split is unknown. A new small head is trained on frozen CLIP features with resumable optimizer/RNG state. Internal validation groups identical initial-image hashes; it is not proof of unseen-environment generalization. Official val_seen/val_unseen evaluation remains necessary before claiming competitiveness.
''')
code('%pip -q install "transformers>=4.44,<5" "scikit-learn>=1.3" "gdown>=5" pillow tqdm requests safetensors huggingface_hub')
code(old(2).replace("spatialforge_v4","spatialforge_v5"))
code('''from google.colab import drive
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive/SpatialForge_competition_v1/v5')
DRIVE.mkdir(exist_ok=True,parents=True)
from huggingface_hub import HfApi
revision_path=DRIVE/'dataset_revision.txt'
if not revision_path.exists():
    revision_path.write_text(HfApi().dataset_info('fly1113/LCVN').sha)
DATA_REVISION=revision_path.read_text().strip()
TRAIN_URL=f'https://huggingface.co/datasets/fly1113/LCVN/resolve/{DATA_REVISION}/train.tar'
# Stop after this many complete raw records for a pilot. Set 0 to finish the archive.
# Rerunning with a larger number continues from the saved TAR cursor.
PREPARE_RECORDS=12000
print('Pinned data revision:',DATA_REVISION,'Persistent directory:',DRIVE)
''')
code(old(4))
md('''## Prepare a compact, resumable dataset

Only `0.jpg` and `traj_data.pkl` are retained. The database commits data and its byte cursor together. A failed session can repeat the last uncommitted block. This reader handles the published uncompressed `.tar`; it deliberately rejects a server that ignores Range rather than corrupting the cache. Set `PREPARE_RECORDS=0` later to use all training records. Do not create a new data revision while resuming the same database.''')
code('''import sqlite3, requests
DB=DRIVE/'train_initial_only.sqlite'
con=sqlite3.connect(DB)
con.execute('PRAGMA journal_mode=DELETE')
con.execute('CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)')
con.execute('CREATE TABLE IF NOT EXISTS parts (parent TEXT, name TEXT, blob BLOB, PRIMARY KEY(parent,name))')
def getstate(k,default=None):
    r=con.execute('SELECT value FROM state WHERE key=?',(k,)).fetchone()
    return default if r is None else r[0]
def putstate(k,v):
    con.execute('INSERT OR REPLACE INTO state VALUES (?,?)',(k,str(v)))
assert getstate('revision',DATA_REVISION)==DATA_REVISION
putstate('revision',DATA_REVISION);con.commit()
def pair_count():
    return con.execute('SELECT COUNT(*) FROM (SELECT parent FROM parts GROUP BY parent HAVING COUNT(*)=2)').fetchone()[0]
start=int(getstate('offset','0'))
complete=getstate('complete','0')=='1'
if not complete and (not PREPARE_RECORDS or pair_count()<PREPARE_RECORDS):
    headers={'Range':f'bytes={start}-','Accept-Encoding':'identity'} if start else {'Accept-Encoding':'identity'}
    with requests.get(TRAIN_URL,headers=headers,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        if start:
            assert response.status_code==206, 'Range not honored: cache retained; rerun later.'
            assert response.headers.get('Content-Range','').startswith(f'bytes {start}-')
        assert response.headers.get('Content-Encoding','identity')=='identity'
        response.raw.decode_content=False
        last_commit=start;next_offset=start;stopped=False
        total=int(response.headers.get('Content-Length',0))+start
        bar=tqdm(total=total or None,initial=start,unit='B',unit_scale=True,desc='Archive bytes scanned')
        try:
            with tarfile.open(fileobj=response.raw,mode='r|') as tar:
                for member in tar:
                    name=pathlib_name=member.name.rsplit('/',1)[-1]
                    parent=member.name.rsplit('/',1)[0]
                    if member.isfile() and name in ('0.jpg','traj_data.pkl'):
                        assert member.size<64*1024**2, 'Unexpected oversized record'
                        blob=tar.extractfile(member).read()
                        assert len(blob)==member.size
                        con.execute('INSERT OR REPLACE INTO parts VALUES (?,?,?)',(parent,name,blob))
                    next_offset=start+member.offset_data+((member.size+511)//512)*512
                    bar.update(max(0,next_offset-bar.n))
                    if next_offset-last_commit>=256*1024**2:
                        putstate('offset',next_offset);con.commit();last_commit=next_offset
                        if PREPARE_RECORDS and pair_count()>=PREPARE_RECORDS:
                            stopped=True;break
                if not stopped:putstate('complete',1)
            putstate('offset',next_offset);con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            bar.close()
print('Complete raw records:',pair_count(),'Archive finished:',getstate('complete','0'))
''')
code('''rows=[];rejected=[]
query="SELECT a.parent,a.blob,b.blob FROM parts a JOIN parts b ON a.parent=b.parent WHERE a.name='0.jpg' AND b.name='traj_data.pkl' ORDER BY a.parent"
for parent,image_blob,meta_blob in tqdm(con.execute(query),total=pair_count(),desc='Restoring compact records'):
    try:
        meta=NumpyOnlyUnpickler(io.BytesIO(meta_blob)).load()
        actions=local_actions(meta)
        text=meta.get('instruction','')
        if not isinstance(text,str) or not text.strip():raise ValueError('instruction is not a nonempty string')
        key=hashlib.sha256(parent.encode()).hexdigest()
        image=IMAGES/(key+'.jpg')
        if not image.exists():image.write_bytes(image_blob)
        rows.append(dict(id=parent,image=str(image),instruction=text.strip(),actions=actions.tolist(),image_hash=hashlib.sha256(image_blob).hexdigest()))
    except Exception as e:rejected.append(dict(id=parent,reason=str(e)))
con.close()
(DRIVE/'rejected_records.json').write_text(json.dumps(rejected))
assert len(rows)>=1000, f'Only {len(rows)} valid rows; inspect rejected_records.json'
DATA_KEY=hashlib.sha256(json.dumps([(r['id'],r['image_hash'],r['instruction'],r['actions']) for r in rows],separators=(',',':')).encode()).hexdigest()
(DRIVE/'dataset_summary.json').write_text(json.dumps(dict(rows=len(rows),rejected=len(rejected),fingerprint=DATA_KEY,revision=DATA_REVISION),indent=2))
print('Usable records:',len(rows),'Rejected:',len(rejected),'Fingerprint:',DATA_KEY[:16])
''')
code(old(6).replace("hashes=[hashlib.sha256(Path(r['image']).read_bytes()).hexdigest() for r in tqdm(rows,desc='Grouping initial images')]","hashes=[r['image_hash'] for r in rows]").replace("print('Train:',len(tr),'Validation:',len(va))","assert set(np.asarray(hashes)[tr]).isdisjoint(set(np.asarray(hashes)[va]))\nprint('Train:',len(tr),'Validation:',len(va))"))
# Define decoder before scoring/model selection.
code(old(12))
md('''## Encode once, reuse every session

Caches identify the exact ordered IDs, image content, instruction text, model revision, and Transformers version. Shards finish independently, so interruption loses at most one shard. Initial images are copied to temporary Colab disk from the compact Drive database; the full video archive is never needed by this policy.''')
base=old(7).split('import gc')[0]
base=base.replace("processor=CLIPProcessor.from_pretrained(CLIP_ID)","CLIP_REVISION=HfApi().model_info(CLIP_ID).sha\nprocessor=CLIPProcessor.from_pretrained(CLIP_ID,revision=CLIP_REVISION,use_fast=False)").replace("CLIPModel.from_pretrained(CLIP_ID)","CLIPModel.from_pretrained(CLIP_ID,revision=CLIP_REVISION)")
code(base+'''
import transformers
FEATURE_VERSION=f'{CLIP_ID}:{CLIP_REVISION}:slow:{transformers.__version__}:v1'
def cached_features(items,shard_size=256):
    cache_dir=DRIVE/'feature_shards';cache_dir.mkdir(exist_ok=True)
    arrays=[]
    for j in tqdm(range(0,len(items),shard_size),desc='Persistent feature shards'):
        batch=items[j:j+shard_size]
        signature=[(r['id'],r['instruction'],r.get('image_hash') or hashlib.sha256(Path(r['image']).read_bytes()).hexdigest()) for r in batch]
        key=hashlib.sha256(json.dumps([FEATURE_VERSION,signature]).encode()).hexdigest()
        path=cache_dir/(key+'.npy')
        if not path.exists():
            features=extract_features(batch)
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,features)
            os.replace(tmp,path)
        features=np.load(path,allow_pickle=False)
        assert features.shape==(len(batch),1024) and np.isfinite(features).all()
        arrays.append(features)
    return np.concatenate(arrays)
Xall=cached_features(rows)
Xtr=Xall[tr];Xva=Xall[va]
print('Feature matrices:',Xtr.shape,Xva.shape)
''')
# original retrieval definitions but discard expensive search; shared aggregate function.
s=old(8).split('search=[]')[0]
s=s.replace("def retrieve(train_features,query_features,k=8,temperature=.08):", "def retrieve(train_features,query_features,k=8,temperature=.08):")
start=s.index('    scores=-distances')
end=s.index('\ndef route_metrics')
s=s[:start]+'''    return aggregate_neighbors(distances,ids,Ytr,Ltr,temperature)

def aggregate_neighbors(distances,ids,routes,lengths,temperature):
    scores=-distances/max(temperature,1e-4)
    scores-=scores.max(axis=1,keepdims=True)
    weights=np.exp(scores);weights/=weights.sum(axis=1,keepdims=True)
    route=(routes[ids]*weights[:,:,None,None]).sum(axis=1)
    yaw=routes[ids][...,2]
    route[:,:,2]=np.unwrap(np.arctan2((np.sin(yaw)*weights[:,:,None]).sum(1),(np.cos(yaw)*weights[:,:,None]).sum(1)),axis=1)
    route-=route[:,0:1,:]
    length=np.clip(np.rint((lengths[ids]*weights).sum(1)),1,MAX_ACTIONS).astype(np.int64)
    return route.astype(np.float32),length
''' + s[end:]
code(s)
md('''## Select candidates using the released metric calculations

The next cell embeds the official Track 1 demonstration functions downloaded November 14, 2026 from `https://raw.githubusercontent.com/roboworld2026/track1/main/demonstration.py`. These are local development metrics, not an official leaderboard score. The shortlist uses a cheap route proxy; final retrieval/blend selection maximizes the released composite Score on the same deterministic validation subset. Increase `SCORE_EXAMPLES` after a pilot. Keep another untouched validation set for final confirmation.''')
code((root/'vendor/worldnav_metrics.py').read_text())
code('''SCORE_EXAMPLES=128
score_ids=np.random.default_rng(SEED).choice(len(val_rows),min(SCORE_EXAMPLES,len(val_rows)),replace=False)
def score_predictions(P,L):
    metrics=[]
    for i in score_ids:
        pred=integrate(decode_actions(P[i],L[i])).astype(float)
        ref=integrate(val_rows[i]['actions']).astype(float)
        px=pred[:,:2].tolist();rx=ref[:,:2].tolist()
        step=float(np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1).mean())
        sr=success_rate(px,rx[-1],step)
        ate=absolute_trajectory_error(px,rx);rpe=relative_pose_error(px,rx)
        f=full_route_fidelity(px,rx)
        h=heading_and_turn_fidelity(px,pred[:,2].tolist(),rx,ref[:,2].tolist())
        score=100*f*(1+h)/2*(.7+.1*sr+.1/(1+ate)+.1/(1+rpe))
        metrics.append([score,sr,ate,rpe,f,h])
    return dict(zip(['score','sr','ate','rpe','full_route','heading_turn'],np.mean(metrics,axis=0).tolist()))

search=[];neighbor_cache={}
for iw,tw in [(1,1),(1,2),(1,3),(2,1)]:
    a=feature_view(Xtr,iw,tw);b=feature_view(Xva,iw,tw)
    index=NearestNeighbors(n_neighbors=min(32,len(a)),metric='cosine',algorithm='brute',n_jobs=-1).fit(a)
    distances,ids=index.kneighbors(b)
    neighbor_cache[(iw,tw)]=(distances,ids)
    for k in [1,3,8,16,32]:
        for temp in [.04,.12]:
            p,l=aggregate_neighbors(distances[:,:k],ids[:,:k],Ytr,Ltr,temp)
            m=route_metrics(p,l)
            search.append(dict(image_weight=iw,text_weight=tw,k=k,temp=temp,proxy=m['xy']+.5*m['endpoint']+.15*np.deg2rad(m['yaw_deg'])))
search.sort(key=lambda x:x['proxy'])
finalists=[]
for cfg in tqdm(search[:3],desc='Scoring retrieval shortlist'):
    distances,ids=neighbor_cache[(cfg['image_weight'],cfg['text_weight'])]
    p,l=aggregate_neighbors(distances[:,:cfg['k']],ids[:,:cfg['k']],Ytr,Ltr,cfg['temp'])
    finalists.append(dict(**cfg,**score_predictions(p,l)))
RETRIEVAL_CONFIG=max(finalists,key=lambda x:x['score'])
cfg=RETRIEVAL_CONFIG
Xtrain_view=feature_view(Xtr,cfg['image_weight'],cfg['text_weight'])
Xval_view=feature_view(Xva,cfg['image_weight'],cfg['text_weight'])
R,RL=retrieve(Xtrain_view,Xval_view,cfg['k'],cfg['temp'])
print('Retrieval finalists:',finalists)
''')
code(old(9).split('V3_CHECKPOINT=')[0])
md('''## Optional small-head training with full resume

This trains the v3 architecture anew on the current training fold, rather than loading weights with unknown validation overlap. It uses frozen CLIP features, so it is much cheaper than world-model training. `last.pt` includes optimizer, epoch, history, RNG states, data fingerprint, and split indices. Checkpoints from different data/splits are rejected. One checkpoint per epoch; interruption during an epoch restarts that epoch. Set `TRAIN_HEAD=False` for retrieval only. Increase `EPOCHS` in a later session to continue, not restart.''')
code('''TRAIN_HEAD=True
EPOCHS=30
BATCH_SIZE=256
RUN_KEY=hashlib.sha256((DATA_KEY+FEATURE_VERSION+str(SEED)+':head-v1').encode()).hexdigest()[:20]
RUN=DRIVE/'runs'/RUN_KEY;RUN.mkdir(parents=True,exist_ok=True)
def atomic_save(value,path):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp);os.replace(tmp,path)
model=SpatialForgeV3(Xtr.shape[1]).to(DEVICE)
optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
start_epoch=0;best_loss=float('inf');history=[]
if TRAIN_HEAD and (RUN/'last.pt').exists():
    ck=torch.load(RUN/'last.pt',map_location='cpu',weights_only=True)
    assert ck['run_key']==RUN_KEY and ck['train_indices']==tr.tolist() and ck['val_indices']==va.tolist()
    model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
    start_epoch=ck['epoch'];best_loss=ck['best_loss'];history=ck['history']
    torch.set_rng_state(ck['torch_rng'])
    if DEVICE=='cuda' and ck['cuda_rng']:torch.cuda.set_rng_state_all(ck['cuda_rng'])
    print('Resuming after epoch:',start_epoch)
# CPU datasets keep the T4 memory requirement small.
train_ds=TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(Ytr),torch.from_numpy(Ltr))
val_ds=TensorDataset(torch.from_numpy(Xva),torch.from_numpy(Yva),torch.from_numpy(Lva))
if TRAIN_HEAD:
    for epoch in range(start_epoch,EPOCHS):
        model.train();total=0.;n=0
        # Epoch-local shuffle makes restart/resume deterministic.
        generator=torch.Generator().manual_seed(SEED+epoch)
        loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,generator=generator)
        for x,y,length in loader:
            x=x.to(DEVICE);y=y.to(DEVICE);length=length.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            p,logits=model(x);loss=route_loss(p,y,logits,length)
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=loss.item()*len(x);n+=len(x)
        model.eval();vtotal=0.;vn=0
        with torch.inference_mode():
            for x,y,length in DataLoader(val_ds,batch_size=BATCH_SIZE):
                x=x.to(DEVICE);y=y.to(DEVICE);length=length.to(DEVICE)
                p,logits=model(x)
                vtotal+=route_loss(p,y,logits,length).item()*len(x);vn+=len(x)
        value=vtotal/vn
        improved=value<best_loss;best_loss=min(best_loss,value)
        history.append(dict(epoch=epoch+1,train_loss=total/n,val_loss=value))
        ck=dict(run_key=RUN_KEY,input_dim=Xtr.shape[1],state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,best_loss=best_loss,history=history,train_indices=tr.tolist(),val_indices=va.tolist(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if DEVICE=='cuda' else [])
        atomic_save(ck,RUN/'last.pt')
        if improved:atomic_save(ck,RUN/'best.pt')
        print(history[-1])
V3_AVAILABLE=TRAIN_HEAD and (RUN/'best.pt').exists()
if V3_AVAILABLE:
    model.load_state_dict(torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
''')
code('''def head_predict(X):
    predictions=[];lengths=[]
    with torch.inference_mode():
        for j in range(0,len(X),256):
            p,l=model(torch.as_tensor(X[j:j+256],dtype=torch.float32,device=DEVICE))
            predictions.append(p.cpu().numpy());lengths.append((l.argmax(-1)+1).cpu().numpy())
    return np.concatenate(predictions),np.concatenate(lengths)
def blend_routes(a,b,alpha):
    out=(1-alpha)*a+alpha*b
    out[:,:,2]=np.unwrap(np.arctan2((1-alpha)*np.sin(a[:,:,2])+alpha*np.sin(b[:,:,2]),(1-alpha)*np.cos(a[:,:,2])+alpha*np.cos(b[:,:,2])),axis=1)
    out-=out[:,0:1,:]
    return out
B,BL=head_predict(Xva) if V3_AVAILABLE else (None,None)
candidates=[]
for alpha in ([0,.25,.5,.75,1] if V3_AVAILABLE else [0]):
    p=R if alpha==0 else blend_routes(R,B,alpha)
    l=RL if alpha==0 else np.clip(np.rint((1-alpha)*RL+alpha*BL),1,64).astype(np.int64)
    candidates.append(dict(alpha=alpha,**score_predictions(p,l)))
SELECTED=max(candidates,key=lambda x:x['score'])
report=dict(retrieval=cfg,blend=SELECTED,candidates=candidates,validation_examples=len(score_ids),data_key=DATA_KEY,run_key=RUN_KEY,feature_version=FEATURE_VERSION)
(DRIVE/'selection.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print('These are internal validation results, not test/leaderboard scores.')
''')
md('''## Phase 2 initial observations and instructions

The test bundle link below comes from the supplied notebook. Verify it against the [official toolkit](https://github.com/roboworld2026/track1#%EF%B8%8F-phases) if download or coverage fails. Only initial image and instruction are used. Test reference trajectories are not read or used for selection. The ZIP is retained on Drive; extraction is temporary.''')
code(old(13).replace("%pip -q install -U gdown\n","").replace("DRIVE/'phase2_test/worldnav_test.zip'","DRIVE.parent/'phase2_test/worldnav_test.zip'"))
md('''## Build a validated submission

After validation selection, retrieval uses **all available training rows**, including the internal holdout. The learned head retains its training-fold fit; its holdout is not silently reused for gradient training. A complete official test submission requires every one of the 15,303 IDs. Structural checks do not guarantee a high score or official acceptance.''')
code('''OUT=WORK/'submission.zip'
Xtest=cached_features(queries)
# Refit the retrieval index on all prepared training records after selection.
Yall=np.stack([targets(r['actions']) for r in rows])
Lall=np.asarray([len(r['actions']) for r in rows],dtype=np.int64)
index=NearestNeighbors(n_neighbors=min(cfg['k'],len(rows)),metric='cosine',algorithm='brute',n_jobs=-1)
index.fit(feature_view(Xall,cfg['image_weight'],cfg['text_weight']))
distances,ids=index.kneighbors(feature_view(Xtest,cfg['image_weight'],cfg['text_weight']))
RP,RL=aggregate_neighbors(distances,ids,Yall,Lall,cfg['temp'])
alpha=SELECTED['alpha']
if alpha>0:
    assert V3_AVAILABLE
    BP,BL=head_predict(Xtest)
    P=blend_routes(RP,BP,alpha)
    L=np.clip(np.rint((1-alpha)*RL+alpha*BL),1,64).astype(np.int64)
else:P=RP;L=RL
predictions=[dict(episode_id=q['id'],actions=decode_actions(p,l)) for q,p,l in zip(queries,P,L)]
assert len(predictions)==15303 and len({p['episode_id'] for p in predictions})==15303
assert {p['episode_id'] for p in predictions}=={q['id'] for q in queries}
for item in predictions:
    a=np.asarray(item['actions'],dtype=np.float64)
    assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
result=dict(split='test',episodes=predictions)
json_path=WORK/'test.json';json_path.write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:z.write(json_path,'test.json')
with zipfile.ZipFile(OUT) as z:
    assert z.namelist()==['test.json'] and z.testzip() is None
    assert len(json.loads(z.read('test.json'))['episodes'])==15303
shutil.copy2(OUT,DRIVE/'submission_v5.zip')
print('Saved:',DRIVE/'submission_v5.zip','MiB:',round(OUT.stat().st_size/1048576,2))
''')
code(old(15))
md('''## Next experiments and limits

1. Run a 12,000-record pilot; inspect rejection counts and internal scores. Increase `PREPARE_RECORDS` or use `0` to finish streaming all training records. A changed dataset gets a new head run automatically; unchanged feature shards are reused.
2. Raise `SCORE_EXAMPLES` to at least 512 and compare retrieval, learned head, and blends. This subset is used for selection, so its score is optimistic.
3. Before repeated final submissions, evaluate on the **official validation splits**, especially unseen TartanDrive, using the released metric functions. This notebook does not yet automate those large split downloads or claim unseen-split performance. Do not train on validation/test targets or infer hidden test routes from IDs.
4. Your screenshot's fifth-place score was 57.199706. That is a historical comparison, not a promised target or current live cutoff. A free T4 experiment may fall far short; prioritize measured full-route fidelity improvements. No ranking can be guaranteed.

Official sources: [Track 1 toolkit](https://github.com/roboworld2026/track1), [Track 2 toolkit](https://github.com/F1y1113/havln-challenge), [LCVN](https://github.com/UWMILab/LCVN). Generated notebook code was syntax-checked locally, and selected persistence/geometry helpers were tested with synthetic data. Full Colab execution, training, archive download, and official submission have not been run by the assistant.
''')
notebook=dict(cells=cells,metadata=dict(colab=dict(name='SpatialForge_v5_T4_Resume.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',name='python3'),language_info=dict(name='python',version='3.11'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
for i,c in enumerate(cells):c['id']=hashlib.sha256(f'v5-{i}'.encode()).hexdigest()[:12]
path=root/'notebooks/SpatialForge_v5_T4_Resume.ipynb'
path.write_text(json.dumps(notebook,indent=1))
print(path)
