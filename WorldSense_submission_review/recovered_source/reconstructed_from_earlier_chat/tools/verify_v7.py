"""Real Torch/Transformers synthetic forward, gradient, resume and corruption tests."""
import ast,json,pathlib,importlib.util,types,tempfile,hashlib,shutil,os,contextlib,io
import numpy as np
import torch
from transformers import DistilBertConfig,DistilBertModel
ROOT=pathlib.Path(__file__).resolve().parents[1]
torch.set_num_threads(2);torch.manual_seed(2026)
spec=importlib.util.spec_from_file_location('v7model',ROOT/'spatialforge_v7/model.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
encoder=DistilBertModel(DistilBertConfig(vocab_size=64,max_position_embeddings=32,n_layers=2,n_heads=4,dim=32,hidden_dim=64,dropout=0.,attention_dropout=0.))
# Verify checkpoint restore excludes frozen weights safely.
for p in encoder.embeddings.parameters():p.requires_grad=False
model=m.TokenRoutePolicy(encoder,vision_dim=32,dim=32,points=9,modes=3,max_actions=8)
vision=torch.randn(2,17,32);ids=torch.randint(0,64,(2,2,8));mask=torch.ones_like(ids);mask[0,1]=0
routes,length_logits,mode_logits=model(vision,ids,mask)
assert routes.shape==(2,3,9,3) and length_logits.shape==(2,3,8) and mode_logits.shape==(2,3)
assert torch.isfinite(routes).all()
np.testing.assert_allclose(routes.detach().numpy()[:,:,0],0,atol=1e-7)
target=torch.zeros(2,9,3);target[:,:,0]=torch.linspace(0,2,9);lengths=torch.tensor([5,8])
loss=m.multimodal_route_loss(routes,length_logits,mode_logits,target,lengths)
assert torch.isfinite(loss);loss.backward()
for name in ['vision_projection.weight','text_projection.weight','mode_score.2.weight']:
 grad=dict(model.named_parameters())[name].grad
 assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,name
assert encoder.transformer.layer[-1].ffn.lin1.weight.grad is not None
assert encoder.embeddings.word_embeddings.weight.grad is None
p,l=m.select_route(routes,length_logits,mode_logits)
assert p.shape==(2,9,3) and l.min()>=1 and l.max()<=8
control=m.PooledControl(points=9,max_actions=8)
cp,cl=control(torch.randn(2,1024));control_loss=m.control_loss(cp,cl,target,lengths)
control_loss.backward();assert torch.isfinite(control_loss)
optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
optimizer.step();optimizer.zero_grad(set_to_none=True)
scaler=torch.amp.GradScaler('cuda',enabled=False)
with tempfile.TemporaryDirectory() as tmp:
 env=dict(torch=torch,hashlib=hashlib,os=os,shutil=shutil,Path=pathlib.Path,WORK=pathlib.Path(tmp),DEVICE='cpu')
 exec((ROOT/'spatialforge_v7/checkpoints.py').read_text(),env)
 directory=pathlib.Path(tmp)/'run';state=dict(epoch=0,offset=8,best_score=12.,stale=0,history=[],updates=2)
 with contextlib.redirect_stdout(io.StringIO()):
  assert env['restore_run'](directory,model,optimizer,scaler,'test') is None
  env['save_run'](directory,'last.pt',model,optimizer,scaler,state,'test')
  state['offset']=16
  env['save_run'](directory,'last.pt',model,optimizer,scaler,state,'test')
  env['save_run'](directory,'best.pt',model,optimizer,scaler,state,'test')
  expected={name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
  with torch.no_grad():
   for p in model.parameters():
    if p.requires_grad:p.add_(1)
  restored=env['restore_run'](directory,model,optimizer,scaler,'test')
  assert restored['offset']==16
  for name,value in expected.items():torch.testing.assert_close(dict(model.named_parameters())[name],value)
  # Real empty Torch file triggers fallback; best remains available.
  (directory/'last.pt').write_bytes(b'')
  restored=env['restore_run'](directory,model,optimizer,scaler,'test')
  assert restored['offset']==16
  (directory/'best.pt').write_bytes(b'')
  restored=env['restore_run'](directory,model,optimizer,scaler,'test')
  assert restored['offset']==8
  (directory/'last.prev.pt').write_bytes(b'')
  try:env['restore_run'](directory,model,optimizer,scaler,'test')
  except RuntimeError:pass
  else:raise AssertionError('Unreadable run silently reset')
# Syntax and self-contained fresh-account invariants.
n=json.loads((ROOT/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
for i,s in enumerate(code):ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')),filename=f'cell-{i}')
joined='\n'.join(code)
for forbidden in ['BASELINE_CHECKPOINT','BASELINE_RUN','files.upload()','spatialforge_v5_transfer.zip','86ba533e376013c48903']:
 assert forbidden not in joined,forbidden
assert 'prepare_archive(\'train\',0)' in joined
assert all(not c.get('outputs') for c in n['cells'])
print('PASS: real tiny-DistilBERT forward; padded text-window handling; finite multi-route/control loss and gradients; learned-mode selection; optimizer/checkpoint round-trip; empty-file fallback; all-corrupt stop; notebook syntax; no old checkpoint or transfer dependencies.')
