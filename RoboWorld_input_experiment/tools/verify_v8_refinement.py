"""Real Torch regression tests for metric surrogate, gradients, parent retention and checkpoint reads."""
import ast,json,pathlib,hashlib,importlib.util,tempfile,types,contextlib,io,os,shutil
import numpy as np
import torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
torch.set_num_threads(2);torch.manual_seed(2026)
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
refine=load(ROOT/'spatialforge_v8/refinement.py','refine')
def reference_frechet(p,q):
 d=np.linalg.norm(p[:,None,:]-q[None,:,:],axis=-1)
 ca=np.zeros_like(d)
 for i in range(len(p)):
  for j in range(len(q)):
   if i==j==0:ca[i,j]=d[i,j]
   elif i==0:ca[i,j]=max(ca[i,j-1],d[i,j])
   elif j==0:ca[i,j]=max(ca[i-1,j],d[i,j])
   else:ca[i,j]=max(d[i,j],min(ca[i-1,j],ca[i-1,j-1],ca[i,j-1]))
 return ca[-1,-1]
rng=np.random.default_rng(8)
for n,m in [(1,1),(1,5),(5,1),(3,7),(7,3),(9,9),(33,17)]:
 p=rng.normal(size=(3,n,2)).astype(np.float32);q=rng.normal(size=(3,m,2)).astype(np.float32)
 actual=refine.discrete_frechet(torch.tensor(p),torch.tensor(q)).numpy()
 expected=np.array([reference_frechet(a,b) for a,b in zip(p,q)])
 np.testing.assert_allclose(actual,expected,atol=1e-5)
route=torch.randn(2,9,2,requires_grad=True);truth=torch.randn(2,9,2)
distance=refine.discrete_frechet(route,truth);distance.sum().backward()
assert torch.isfinite(route.grad).all() and route.grad.abs().sum()>0
same=torch.randn(2,9,2)
np.testing.assert_allclose(refine.discrete_frechet(same,same).numpy(),0,atol=1e-3)
# Fine-tuning loss is compatible with the actual policy and propagates finite gradients.
from transformers import DistilBertModel,DistilBertConfig
model_source=load(ROOT/'spatialforge_v7/model.py','v7policy')
encoder=DistilBertModel(DistilBertConfig(vocab_size=32,dim=32,hidden_dim=64,n_layers=2,n_heads=4,max_position_embeddings=32))
for p in encoder.embeddings.parameters():p.requires_grad=False
model=model_source.TokenRoutePolicy(encoder,vision_dim=32,dim=32,points=9,modes=4,max_actions=8)
output=model(torch.randn(2,17,32),torch.randint(0,32,(2,1,8)),torch.ones(2,1,8,dtype=torch.long))
target=torch.zeros(2,9,3);target[...,0]=torch.linspace(0,2,9)
loss=refine.score_aligned_loss(*output,target,torch.tensor([8,8]));loss.backward()
assert torch.isfinite(loss)
assert model.route.weight.grad is not None and torch.isfinite(model.route.weight.grad).all()
assert model.mode_score[-1].weight.grad.abs().sum()>0
# Basic optimization sanity: a badly shortened one-mode route can reduce the new loss.
parameter=torch.nn.Parameter(target[:1,None].clone()*.3)
logits=torch.nn.Parameter(torch.zeros(1,1,8));mode=torch.zeros(1,1)
optimizer=torch.optim.Adam([parameter,logits],lr=.03)
initial=float(refine.score_aligned_loss(parameter,logits,mode,target[:1],torch.tensor([8])))
for _ in range(30):
 optimizer.zero_grad();value=refine.score_aligned_loss(parameter,logits,mode,target[:1],torch.tensor([8]));value.backward();optimizer.step()
final=float(refine.score_aligned_loss(parameter,logits,mode,target[:1],torch.tensor([8])))
assert final<initial,(initial,final)
# Actual v7 loader: directory tag is the first 20 characters, checkpoint tag is all 64.
with tempfile.TemporaryDirectory() as tmp:
 full_tag='a'*64;directory=pathlib.Path(tmp)/'runs'/('control_'+full_tag[:20]);directory.mkdir(parents=True)
 control=model_source.PooledControl(points=9,max_actions=8)
 weights={name:p.detach().clone() for name,p in control.named_parameters() if p.requires_grad}
 payload=dict(tag=full_tag,weights=weights,best_score=40.,epoch=4,history=[])
 torch.save(payload,directory/'best.pt');(directory/'last.pt').write_bytes(b'')
 env=dict(torch=torch,np=np,hashlib=hashlib,json=json,gc=__import__('gc'),MODEL_STORE=pathlib.Path(tmp),RUN_CHOICE={})
 s=(ROOT/'spatialforge_v8/diagnostics.py').read_text();tree=ast.parse(s)
 node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='read_existing_checkpoint')
 exec(compile(ast.Module(body=[node],type_ignores=[]),'reader','exec'),env)
 with contextlib.redirect_stdout(io.StringIO()):loaded,info=env['read_existing_checkpoint'](control,'control')
 assert info['tag']==full_tag and info['epoch']==4
# Generated notebooks and explicit baseline safeguard.
for file in ['SpatialForge_v8_Checkpoint_Diagnostics.ipynb','SpatialForge_v8_Score_Refinement.ipynb']:
 n=json.loads((ROOT/'notebooks'/file).read_text())
 sources=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
 for i,s in enumerate(sources):ast.parse('\n'.join(x for x in s.splitlines() if not x.startswith('%')),filename=f'{file}:{i}')
 assert all(not c.get('outputs') for c in n['cells'])
 if 'Score_Refinement' in file:
  combined='\n'.join(sources)
  assert 'Parent internal Score:' in combined
  assert "save_run(directory,'best.pt',model,optimizer,scaler,state,run_tag)" in combined
  assert 'lr=2e-6),dict(params=head,lr=2e-5)' in combined
  assert 'INTERNAL_SCORE_EXAMPLES=512' in combined
  assert 'train_model(control_model' not in combined
print('PASS: discrete Frechet against reference DP across shapes; finite gradients; policy/loss compatibility; synthetic shortening repair; real checkpoint 20/64-tag loading; parent checkpoint safeguard; lower refinement LRs; no control retraining; notebook syntax.')
