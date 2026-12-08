"""Regression tests for the actual zero-padded unseen layout and old-cache repair."""
import contextlib,io,pathlib,sqlite3,tarfile,tempfile,types,json,ast
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Bar:
 def __init__(self,**kw):self.n=kw.get('initial',0)
 def update(self,n):self.n+=n
 def close(self):pass
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as tar:
 for i in range(4500):
  for name,blob in [('0000.jpg',b'initial-'+str(i).encode()),('0001.jpg',b'future'),('traj_data.pkl',b'meta-'+str(i).encode())]:
   member=tarfile.TarInfo(f'val_unseen/id{i}/{name}');member.size=len(blob);tar.addfile(member,io.BytesIO(blob))
raw=buf.getvalue();requests=[]
class Response:
 def __init__(self,start):
  self.raw=io.BytesIO(raw[start:]);self.raw.decode_content=False
  self.status_code=206 if start else 200
  self.headers={'Content-Length':str(len(raw)-start),'Content-Range':f'bytes {start}-{len(raw)-1}/{len(raw)}'}
 def raise_for_status(self):pass
 def __enter__(self):return self
 def __exit__(self,*args):pass
def get(url,headers,**kw):
 start=int(headers.get('Range','bytes=0-')[6:].split('-')[0]);requests.append(start);return Response(start)
def environment(tmp):
 env=dict(DRIVE=pathlib.Path(tmp),Path=pathlib.Path,sqlite3=sqlite3,requests=types.SimpleNamespace(get=get),DATA_REVISION='synthetic',tqdm=Bar,tarfile=tarfile)
 exec((ROOT/'spatialforge_v7/archive.py').read_text(),env)
 return env
with tempfile.TemporaryDirectory() as tmp:
 env=environment(tmp)
 for name in ['0.jpg','00.jpg','0000.jpg','00000.JPEG']:assert env['initial_frame_name'](name)=='0.jpg'
 for name in ['1.jpg','0001.jpg','foo.jpg','0.png']:assert env['initial_frame_name'](name) is None
 with contextlib.redirect_stdout(io.StringIO()):
  db=env['prepare_archive']('val_unseen',limit=12,commit_bytes=4096)
  with sqlite3.connect(db) as con:
   cursor=int(con.execute("SELECT value FROM state WHERE key='offset'").fetchone()[0]);assert cursor>0
   assert con.execute("SELECT value FROM state WHERE key='complete'").fetchone()[0]=='0'
  env['prepare_archive']('val_unseen',0)
 with sqlite3.connect(db) as con:
  assert con.execute("SELECT COUNT(*) FROM parts WHERE name='0.jpg'").fetchone()[0]==4500
  assert con.execute('SELECT COUNT(*) FROM parts').fetchone()[0]==9000
  assert con.execute("SELECT value FROM state WHERE key='complete'").fetchone()[0]=='1'
 assert requests[-1]==cursor,'Resume did not use committed TAR boundary'
 # Reproduce the user's old complete-but-no-images database without deleting saved metadata.
 with sqlite3.connect(db) as con:
  con.execute("DELETE FROM parts WHERE name='0.jpg'")
  con.execute("DELETE FROM state WHERE key='frame_parser'")
  con.execute("UPDATE state SET value='1' WHERE key='complete'")
  con.execute("UPDATE state SET value=? WHERE key='offset'",(str(len(raw)-1024),))
 with contextlib.redirect_stdout(io.StringIO()):env['prepare_archive']('val_unseen',0)
 assert requests[-1]==0,'Broken completed cache was not rewound'
 with sqlite3.connect(db) as con:
  assert con.execute('SELECT COUNT(*) FROM parts').fetchone()[0]==9000
  assert con.execute("SELECT blob FROM parts WHERE parent='val_unseen/id0' AND name='traj_data.pkl'").fetchone()[0]==b'meta-0'
 before=len(requests)
 with contextlib.redirect_stdout(io.StringIO()):env['prepare_archive']('val_unseen',0)
 assert len(requests)==before,'Healthy complete cache downloaded again'
 # A prematurely ended archive must never be marked complete.
 raw=raw[:3*1024]
 with tempfile.TemporaryDirectory() as bad:
  broken=environment(bad)
  with contextlib.redirect_stdout(io.StringIO()):
   try:broken['prepare_archive']('val_unseen',0)
   except (RuntimeError,tarfile.ReadError):pass
   else:raise AssertionError('Incomplete coverage accepted')
  with sqlite3.connect(pathlib.Path(bad)/'val_unseen_initial_only.sqlite') as con:
   value=con.execute("SELECT value FROM state WHERE key='complete'").fetchone()
   assert value is None or value[0]!='1'
for file in ['SpatialForge_v7_Fresh_T4.ipynb','SpatialForge_v7_1_Unseen_Repair.ipynb']:
 n=json.loads((ROOT/'notebooks'/file).read_text())
 for i,c in enumerate(n['cells']):
  if c['cell_type']=='code':ast.parse('\n'.join(x for x in ''.join(c['source']).splitlines() if not x.startswith('%')),filename=f'{file}:{i}')
print('PASS: zero-padded initial frames; future-frame exclusion; Range resume; 4500-record coverage; repair of old metadata-only complete cache; healthy-cache reuse; incomplete-archive rejection; notebook syntax.')
