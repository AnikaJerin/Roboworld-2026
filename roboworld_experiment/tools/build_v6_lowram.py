"""Patch v6 memory allocation without changing cached feature identities or run keys."""
import pathlib,json,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((root/'notebooks/SpatialForge_v6_FullData_Validation.ipynb').read_text())
helper='''# Local disk-backed matrices; original content-addressed Drive shards stay unchanged.
def assemble_shards(paths,nrows,width,label):
    digest=hashlib.sha256(json.dumps([label,[str(p) for p in paths],nrows,width]).encode()).hexdigest()
    directory=WORK/'matrices';directory.mkdir(exist_ok=True)
    dest=directory/(digest+'.npy')
    if not dest.exists():
        tmp=dest.with_suffix('.tmp.npy')
        matrix=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(nrows,width))
        offset=0
        for path in paths:
            shard=np.load(path,mmap_mode='r',allow_pickle=False)
            assert shard.ndim==2 and shard.shape[1]==width
            matrix[offset:offset+len(shard)]=shard
            offset+=len(shard)
        assert offset==nrows
        matrix.flush();del matrix
        os.replace(tmp,dest)
    matrix=np.load(dest,mmap_mode='r',allow_pickle=False)
    assert matrix.shape==(nrows,width)
    return matrix

def disk_take(X,indices,label):
    indices=np.asarray(indices,dtype=np.int64)
    digest=hashlib.sha256((DATA_KEY+label+str(X.shape)).encode()+indices.tobytes()).hexdigest()
    directory=WORK/'matrices';directory.mkdir(exist_ok=True)
    dest=directory/(digest+'.npy')
    if not dest.exists():
        tmp=dest.with_suffix('.tmp.npy')
        result=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(indices),X.shape[1]))
        for j in range(0,len(indices),256):result[j:j+256]=X[indices[j:j+256]]
        result.flush();del result
        os.replace(tmp,dest)
    return np.load(dest,mmap_mode='r',allow_pickle=False)

class LazyWeightedFeatures:
    def __init__(self,X,iw,tw):
        self.X=X;self.iw=iw;self.tw=tw;self.shape=X.shape
    def __len__(self):return len(self.X)
    def __getitem__(self,index):
        # Retrieval calls this only with bounded slices, never the complete bank.
        x=np.asarray(self.X[index],dtype=np.float32)
        scalar=x.ndim==1
        if scalar:x=x[None,:]
        out=np.empty_like(x)
        for start,end,weight in [(0,512,self.iw),(512,x.shape[1],self.tw)]:
            block=x[:,start:end]
            norm=np.maximum(np.linalg.norm(block,axis=1,keepdims=True),1e-12)
            out[:,start:end]=weight*block/norm
        out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
        return out[0] if scalar else out

def release_training_memory():
    # Retain model, baseline_model, mmap matrices, row metadata, and all Drive artifacts.
    for name in ['index','a','b','train_feat','val_feat','neighbor_cache','train_ds','val_ds','optimizer','ck','loader']:
        globals().pop(name,None)
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    try:
        import psutil
        print('Process RAM GiB:',round(psutil.Process().memory_info().rss/1024**3,2))
    except ImportError:pass
    if torch.cuda.is_available():
        print('GPU allocated GiB:',round(torch.cuda.memory_allocated()/1024**3,2))
'''
new=[]
for c in n['cells']:
 s=''.join(c['source'])
 if c['cell_type']=='markdown' and s.startswith('# SpatialForge v6'):
  s='''# SpatialForge v6.1 — low-RAM recovery

Your executed v6 completed **86,439 training records**, produced full-instruction feature shards, and saved a head checkpoint through epoch 8. This notebook keeps the same Drive paths, data/feature fingerprints, and training run key. **Use the same account and folder to recover that work.** Restart the Colab runtime, choose a T4, and run this replacement notebook from the top. Archive preparation should immediately report finished; existing feature shards and checkpoints are reused. Temporary disk-backed matrices may be reconstructed without re-encoding completed shards.

The prior implementation held several multi-gigabyte feature copies and normalization intermediates in RAM. This revision assembles features into memory-mapped local files, normalizes retrieval features in bounded batches, releases search/training allocations before independent validation, and reduces training/inference batch sizes. A missing saved traceback means RAM exhaustion is a likely cause, not a confirmed diagnosis. A free-Colab time limit or GPU allocation limit can still interrupt a session; completed Drive shards, checkpoints and metric batches remain reusable.

This changes memory handling, not the model objective. It does not establish a score improvement or top-five performance. The independent validation gate is retained. Test score remains unknown.
'''
 if c['cell_type']=='code' and s.startswith('class FastCosineIndex'):
  s=s.replace('self.bank=F.normalize(torch.as_tensor(X,dtype=torch.float32,device=DEVICE),dim=1)', '''self.bank=torch.empty((len(X),X.shape[1]),dtype=torch.float32,device=DEVICE)
        with torch.inference_mode():
            for j in range(0,len(X),256):
                block=torch.as_tensor(np.array(X[j:j+256],dtype=np.float32,copy=True),device=DEVICE)
                self.bank[j:j+len(block)]=F.normalize(block,dim=1)''')
  s=s.replace('range(0,len(X),128)','range(0,len(X),32)').replace('X[j:j+128]','np.array(X[j:j+32],dtype=np.float32,copy=True)')
 if c['cell_type']=='code' and s.startswith('from transformers import CLIPModel'):
  new.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=helper.splitlines(True)))
  # Avoid accumulating arrays and np.concatenate over the entire data corpus.
  s=s.replace('arrays=[]','paths=[]').replace('arrays.append(features)','paths.append(path)')
  s=s.replace('return np.concatenate(arrays)',"return assemble_shards(paths,len(items),1024,_feature_version)")
  s=s.replace('features=np.load(path,allow_pickle=False)','features=np.load(path,mmap_mode=\'r\',allow_pickle=False)')
  s=s.replace('Xall_v5=Xall.copy()','Xall_v5=Xall')
  s=s.replace('results=[]','paths=[]').replace('results.append(value)','paths.append(path)')
  s=s.replace('return np.concatenate(results)',"return assemble_shards(paths,len(items),TEXT_SLOTS*512,LONG_VERSION)")
  s=s.replace('value=np.load(path,allow_pickle=False)',"value=np.load(path,mmap_mode='r',allow_pickle=False)")
  old="    return np.concatenate([base[:,:512],long_text_features(items)],axis=1)"
  replacement='''    text=long_text_features(items)
    key=hashlib.sha256(json.dumps([LONG_VERSION,[(r['id'],r['instruction'],r.get('image_hash') or hashlib.sha256(Path(r['image']).read_bytes()).hexdigest()) for r in items]]).encode()).hexdigest()
    directory=WORK/'matrices';directory.mkdir(exist_ok=True)
    dest=directory/(key+'_expanded.npy')
    if not dest.exists():
        tmp=dest.with_suffix('.tmp.npy')
        result=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(items),512+TEXT_SLOTS*512))
        for j in range(0,len(items),256):
            result[j:j+256,:512]=base[j:j+256,:512]
            result[j:j+256,512:]=text[j:j+256]
        result.flush();del result
        os.replace(tmp,dest)
    return np.load(dest,mmap_mode='r',allow_pickle=False)'''
  assert old in s;s=s.replace(old,replacement)
  s=s.replace('Xtr=Xall[tr];Xva=Xall[va]',"Xtr=disk_take(Xall,tr,'train:'+FEATURE_VERSION);Xva=disk_take(Xall,va,'val:'+FEATURE_VERSION)")
 if c['cell_type']=='code' and s.startswith('NearestNeighbors=FastCosineIndex'):
  start=s.index('def feature_view(');end=s.index('\ndef retrieve(',start)
  s=s[:start]+'''def feature_view(X,image_weight,text_weight):
    return LazyWeightedFeatures(X,image_weight,text_weight)
''' + s[end:]
 if c['cell_type']=='code' and s.startswith('TRAIN_HEAD=True'):
  s=s.replace('BATCH_SIZE=256','BATCH_SIZE=64')
  s=s.replace("train_ds=TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(Ytr),torch.from_numpy(Ltr))\nval_ds=TensorDataset(torch.from_numpy(Xva),torch.from_numpy(Yva),torch.from_numpy(Lva))", '''class FeatureDataset(torch.utils.data.Dataset):
    def __init__(self,X,Y,L):self.X=X;self.Y=Y;self.L=L
    def __len__(self):return len(self.X)
    def __getitem__(self,i):
        return torch.from_numpy(np.array(self.X[i],copy=True)),torch.from_numpy(np.array(self.Y[i],copy=True)),torch.tensor(int(self.L[i]),dtype=torch.long)
train_ds=FeatureDataset(Xtr,Ytr,Ltr)
val_ds=FeatureDataset(Xva,Yva,Lva)''')
 if c['cell_type']=='code' and s.startswith('def head_predict(X)'):
  s=s.replace('range(0,len(X),256)','range(0,len(X),64)').replace('torch.as_tensor(X[j:j+256]', 'torch.as_tensor(np.array(X[j:j+64],copy=True)')
 if c['cell_type']=='code' and s.startswith('# Mandatory independent validation'):
  s='release_training_memory()\n'+s
  s=s.replace('range(0,len(X),256)','range(0,len(X),64)').replace('torch.as_tensor(X[j:j+256]', 'torch.as_tensor(np.array(X[j:j+64],copy=True)')
  s=s.replace('baseline_features=Xall_v5[baseline_indices]',"baseline_features=disk_take(Xall_v5,baseline_indices,'baseline-v5')")
 if c['cell_type']=='code' and s.startswith('assert VALIDATION_GATE'):
  # Validation's full indexes need not coexist with the test retrieval bank.
  s=s.replace("OUT=WORK/'submission_v6.zip'", "for name in ['new_index','baseline_index','index']:\n    globals().pop(name,None)\ngc.collect()\nif torch.cuda.is_available():torch.cuda.empty_cache()\nOUT=WORK/'submission_v6.zip'")
 c=dict(c);c['source']=s.splitlines(True)
 if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
 new.append(c)
n['cells']=new;n['metadata']['colab']['name']='SpatialForge_v6_1_LowRAM_Recovery.ipynb'
for i,c in enumerate(new):c['id']=hashlib.sha256(f'v61-{i}'.encode()).hexdigest()[:12]
p=root/'notebooks/SpatialForge_v6_1_LowRAM_Recovery.ipynb'
p.write_text(json.dumps(n,indent=1));print(p)
