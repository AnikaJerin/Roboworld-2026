import ast,json,pathlib,tempfile,os,hashlib,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((root/'notebooks/SpatialForge_v6_1_LowRAM_Recovery.ipynb').read_text())
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
for i,s in enumerate(code):
 ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')),filename=f'cell-{i}')
helper=next(s for s in code if s.startswith('# Local disk-backed matrices'))
with tempfile.TemporaryDirectory() as tmp:
 env=dict(np=np,hashlib=hashlib,json=json,WORK=pathlib.Path(tmp),DATA_KEY='synthetic',os=os)
 exec(helper,env)
 paths=[]
 expected=np.random.default_rng(1).normal(size=(17,1024)).astype(np.float32)
 for j in range(0,17,6):
  p=pathlib.Path(tmp)/f'shard{j}.npy';np.save(p,expected[j:j+6]);paths.append(p)
 matrix=env['assemble_shards'](paths,17,1024,'test')
 assert isinstance(matrix,np.memmap)
 np.testing.assert_array_equal(matrix,expected)
 resumed=env['assemble_shards'](paths,17,1024,'test')
 np.testing.assert_array_equal(resumed,expected)
 take=env['disk_take'](matrix,[16,1,5],'test-subset')
 assert isinstance(take,np.memmap)
 np.testing.assert_array_equal(take,expected[[16,1,5]])
 for iw,tw in [(1,1),(1,2),(2,1)]:
  x=expected.copy();a=x[:,:512];b=x[:,512:]
  a=a/np.linalg.norm(a,axis=1,keepdims=True);b=b/np.linalg.norm(b,axis=1,keepdims=True)
  reference=np.concatenate([iw*a,tw*b],axis=1);reference/=np.linalg.norm(reference,axis=1,keepdims=True)
  lazy=env['LazyWeightedFeatures'](matrix,iw,tw)
  assert lazy.shape==matrix.shape
  np.testing.assert_allclose(lazy[:4],reference[:4],atol=2e-8)
  np.testing.assert_allclose(lazy[5],reference[5],atol=2e-8)
features=next(s for s in code if s.startswith('from transformers'))
assert 'Xall_v5=Xall.copy()' not in features
assert 'Xtr=Xall[tr]' not in features
assert 'return np.concatenate(arrays)' not in features
assert 'return np.concatenate(results)' not in features
train=next(s for s in code if s.startswith('TRAIN_HEAD'))
assert "':head-v6-fulltext-v1'" in train
assert 'BATCH_SIZE=64' in train
assert 'FeatureDataset(Xtr,Ytr,Ltr)' in train
validation=next(s for s in code if s.startswith('release_training_memory()'))
assert 'VALIDATION_GATE' in validation
assert all(not c.get('outputs') for c in n['cells'])
print(f'PASS: {len(code)} cells parse; mmap assembly/reuse; disk subsets; bounded feature normalization matches original; checkpoint keys preserved; validation gate retained.')
