import ast,json,pathlib,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((root/'notebooks/SpatialForge_v6_FullData_Validation.ipynb').read_text())
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
for i,s in enumerate(code):
 ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')),filename=f'v6-cell-{i}')
env={'np':np,'SEED':2026}
for s in code:
 tree=ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')))
 for node in tree.body:
  if isinstance(node,ast.FunctionDef) and node.name in {'instruction_chunks','paired_group_interval'}:
   exec(compile(ast.Module(body=[node],type_ignores=[]),'helpers','exec'),env)
for size in [0,1,75,76,150,600,601,900,2000]:
 tokens=list(range(size));chunks=env['instruction_chunks'](tokens)
 assert [t for slot,chunk in chunks for t in chunk]==tokens
 assert all(0<=slot<8 and len(chunk)<=75 for slot,chunk in chunks)
 assert [slot for slot,chunk in chunks]==sorted(slot for slot,chunk in chunks)
low,high=env['paired_group_interval'](np.ones(10),['a']*5+['b']*5,200)
assert low==high==1
low,high=env['paired_group_interval'](-np.ones(10),['a']*5+['b']*5,200)
assert low==high==-1
prep=next(s for s in code if s.startswith('import sqlite3'))
assert prep.index('Portable transfer bundle')<prep.index("TRAIN_DB=prepare_archive('train',PREPARE_RECORDS)")
assert 'PREPARE_RECORDS=0' in next(s for s in code if s.startswith('from google.colab'))
features=next(s for s in code if s.startswith('from transformers'))
assert 'def cached_features(items,shard_size=256,_feature_version=FEATURE_VERSION)' in features
assert 'json.dumps([_feature_version,signature])' in features
assert 'assert VALIDATION_GATE' in next(s for s in code if s.startswith('assert VALIDATION_GATE'))
assert all(not c.get('outputs') for c in n['cells'])
print(f'PASS: {len(code)} cells parse; full token coverage; ordered chunk bounds; grouped confidence intervals; full-data default; migration-before-expansion; cache version binding; export gate.')
