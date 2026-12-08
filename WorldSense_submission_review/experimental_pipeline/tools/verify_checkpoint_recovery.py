"""Exercise checkpoint fallback/promotion with synthetic serialized payloads; no Torch needed."""
import contextlib,io,json,pathlib,tempfile,shutil,os,hashlib,types,ast
root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory:
 run=pathlib.Path(directory)/'run';run.mkdir()
 env=dict(RUN=run,WORK=pathlib.Path(directory),Path=pathlib.Path,torch=types.SimpleNamespace(save=lambda value,path:path.write_text(json.dumps(value))),shutil=shutil,os=os,hashlib=hashlib)
 exec((root/'tools/checkpoint_recovery_cell.txt').read_text(),env)
 def read(path):
  if not path.stat().st_size:raise EOFError()
  return json.loads(path.read_text())
 env['read_checkpoint']=read
 def ck(epoch,loss):return dict(epoch=epoch,best_loss=loss)
 (run/'last.pt').write_bytes(b'')
 (run/'best.pt').write_text(json.dumps(ck(3,1.0)))
 with contextlib.redirect_stdout(io.StringIO()):
  assert env['recover_checkpoint']()['epoch']==3
  (run/'last.prev.pt').write_text(json.dumps(ck(7,1.0)))
  assert env['recover_checkpoint']()['epoch']==7
  assert env['recover_checkpoint'](prefer_best=True)['epoch']==3
  env['atomic_save'](ck(8,.9),run/'last.pt')
 assert read(run/'last.pt')['epoch']==8
 assert list(run.glob('last.pt.corrupt-*'))
 env['atomic_save'](ck(9,.8),run/'last.pt')
 assert read(run/'last.prev.pt')['epoch']==8
 assert read(run/'last.pt')['epoch']==9
 original=shutil.copyfile
 def truncate(src,dst):pathlib.Path(dst).write_bytes(b'broken')
 env['shutil']=types.SimpleNamespace(copyfile=truncate)
 try:env['atomic_save'](ck(10,.7),run/'last.pt')
 except IOError:pass
 else:raise AssertionError('Truncated transfer accepted')
 assert read(run/'last.pt')['epoch']==9
 assert read(run/'last.prev.pt')['epoch']==8
 for p in run.glob('*.pt'):p.write_bytes(b'')
 with contextlib.redirect_stdout(io.StringIO()):
  try:env['recover_checkpoint']()
  except RuntimeError:pass
  else:raise AssertionError('All-corrupt run silently restarted')
n=json.loads((root/'notebooks/SpatialForge_v6_2_Checkpoint_Recovery.ipynb').read_text())
for i,c in enumerate(n['cells']):
 if c['cell_type']=='code':ast.parse('\n'.join(x for x in ''.join(c['source']).splitlines() if not x.startswith('%')),filename=str(i))
print('PASS: corrupt-last fallback; latest-epoch resume; best selection; previous-file rotation; corruption quarantine; truncated-transfer rejection; all-corrupt stop; notebook syntax. Torch serialization remains to be checked in Colab.')
