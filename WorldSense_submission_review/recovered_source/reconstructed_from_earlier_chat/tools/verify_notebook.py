"""Check notebook syntax plus actual TAR Range resume and route geometry on synthetic data."""
import ast, contextlib, io, json, pathlib, sqlite3, tarfile, tempfile, types
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
n=json.loads((ROOT/'notebooks/SpatialForge_v5_T4_Resume.ipynb').read_text())
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
for i,s in enumerate(code):
 ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')),filename=f'cell-{i}')
class Bar:
 def __init__(self,**kw):self.n=kw.get('initial',0)
 def update(self,n):self.n+=n
 def close(self):pass
archive=io.BytesIO()
with tarfile.open(fileobj=archive,mode='w',format=tarfile.USTAR_FORMAT) as t:
 for i in range(4):
  for name in ['0.jpg','unused.jpg','traj_data.pkl']:
   b=(str(i)+name).encode()*20
   m=tarfile.TarInfo(f'train/id{i}/{name}');m.size=len(b);t.addfile(m,io.BytesIO(b))
raw=archive.getvalue();ranges=[]
class Response:
 def __init__(self,start):
  self.status_code=206 if start else 200
  self.headers={'Content-Length':str(len(raw)-start),'Content-Range':f'bytes {start}-{len(raw)-1}/{len(raw)}'}
  self.raw=io.BytesIO(raw[start:])
 def raise_for_status(self):pass
 def __enter__(self):return self
 def __exit__(self,*args):pass
def get(url,headers,**kw):
 start=int(headers.get('Range','bytes=0-')[6:].split('-')[0]);ranges.append(start)
 return Response(start)
s=next(s for s in code if 'def prepare_archive(' in s)
tree=ast.parse(s)
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='prepare_archive')
with tempfile.TemporaryDirectory() as tmp:
 env=dict(DRIVE=pathlib.Path(tmp),DATA_REVISION='synthetic',requests=types.SimpleNamespace(get=get),sqlite3=sqlite3,tarfile=tarfile,tqdm=Bar)
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'reader','exec'),env)
 with contextlib.redirect_stdout(io.StringIO()):
  db=env['prepare_archive']('train',limit=1,commit_bytes=1024)
  with sqlite3.connect(db) as con:
   offset=int(con.execute("SELECT value FROM state WHERE key='offset'").fetchone()[0])
   assert offset>0
  env['prepare_archive']('train',limit=0,commit_bytes=1024)
 with sqlite3.connect(db) as con:
  assert con.execute('SELECT COUNT(*) FROM parts').fetchone()[0]==8
  assert con.execute("SELECT value FROM state WHERE key='complete'").fetchone()[0]=='1'
  assert con.execute("SELECT blob FROM parts WHERE parent='train/id3' AND name='0.jpg'").fetchone()[0]==b'30.jpg'*20
 assert ranges==[0,offset],ranges
# Extract pure numerical functions without executing notebook side effects.
env={'np':np,'POINTS':33,'MAX_ACTIONS':64}
names={'integrate','targets','decode_actions','aggregate_neighbors','blend_routes'}
for s in code:
 tree=ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')))
 for node in tree.body:
  if isinstance(node,ast.FunctionDef) and node.name in names:
   exec(compile(ast.Module(body=[node],type_ignores=[]),'geometry','exec'),env)
a=np.array([[1,0,.2],[.5,.1,-.4],[.2,0,.1]])
route=env['integrate'](a)
np.testing.assert_allclose(env['decode_actions'](route,len(a)),a,atol=1e-6)
p=np.stack([env['targets'](a)]*2)
np.testing.assert_allclose(env['blend_routes'](p,p,.4),p,atol=1e-6)
y,l=env['aggregate_neighbors'](np.array([[0.]]),np.array([[0]]),p,np.array([3,3]),.1)
np.testing.assert_allclose(y[0],p[0],atol=1e-6);assert l.tolist()==[3]
metric={};exec((ROOT/'vendor/worldnav_metrics.py').read_text(),metric)
xy=route[:,:2].tolist();yaw=route[:,2].tolist()
assert metric['full_route_fidelity'](xy,xy)==1
assert metric['absolute_trajectory_error'](xy,xy)==0
assert abs(metric['heading_and_turn_fidelity'](xy,yaw,xy,yaw)-1)<1e-9
print(f'PASS: {len(code)} code cells parsed; TAR resume preserves records; action round-trip, circular blend, retrieval identity, and metric identity verified.')
