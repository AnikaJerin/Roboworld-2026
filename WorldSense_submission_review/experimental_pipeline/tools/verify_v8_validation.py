"""Test tuning/confirmation comparison and export decision without real-data performance claims."""
import pathlib,json,tempfile,hashlib,shutil,os,types,contextlib,io
import numpy as np
import torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
class FakeEncoder:
 def to(self,*args):return self
 def eval(self):return self
class FakeCLIP:
 @staticmethod
 def from_pretrained(*args,**kwargs):return FakeEncoder()
records=[dict(id=str(i),image_hash=hashlib.sha256(str(i//3).encode()).hexdigest(),actions=[[.2,0,0]]*8) for i in range(90)]
target=np.zeros((len(records),33,3),dtype=np.float32);target[:,:,0]=np.linspace(0,1.6,33)
with tempfile.TemporaryDirectory() as tmp:
 env=dict(np=np,torch=torch,hashlib=hashlib,shutil=shutil,os=os,json=json,gc=__import__('gc'),SEED=2026,Path=pathlib.Path,WORK=pathlib.Path(tmp),REPORT_STORE=pathlib.Path(tmp),DEVICE='cpu',CLIPModel=FakeCLIP,CLIP_ID='toy',CLIP_REV='toy',MICROBATCH=4,POINTS=33,MAX_ACTIONS=64,MIN_CONFIRM_GAIN=5.,METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn'],CONTROL_INFO={'tag':'toy-control'},V7_TOKEN_INFO={'tag':'toy-old'},TOKEN_INFO={'tag':'toy-new'},control_model='control',v7_token_model='old',token_model='new')
 import ast
 source=(ROOT/'spatialforge_v7/evaluation.py').read_text();tree=ast.parse(source)
 for node in tree.body:
  if isinstance(node,ast.FunctionDef) and node.name in {'blend_predictions','group_bootstrap'}:
   exec(compile(ast.Module(body=[node],type_ignores=[]),'helpers','exec'),env)
 env['build_control_retrieval_bank']=lambda:(None,None,None)
 env['prepare_archive']=lambda split,limit:split
 env['load_records']=lambda db,split,expected:records
 env['cache_features']=lambda records:None
 env['RouteDataset']=lambda records,features:records
 env['control_retrieval_prediction']=lambda *args:(target*.4,np.full(len(records),8))
 quality={'new':1.}
 def predict(model,*args):
  scale=.4 if model=='control' else .5 if model=='old' else quality['new']
  return target*scale,np.full(len(records),8)
 env['cached_prediction']=predict
 def metrics(records,p,lengths,label):
  error=np.linalg.norm(p[:,-1,:2]-target[:,-1,:2],axis=-1)/1.6
  score=100*np.maximum(0,1-error)
  return np.stack([score,np.ones(len(records)),error,np.zeros(len(records)),score/100,np.ones(len(records))],axis=1)
 env['cached_metrics']=metrics
 exec((ROOT/'spatialforge_v8/validation.py').read_text(),env)
 with contextlib.redirect_stdout(io.StringIO()):result=env['validate_refinement']()
 assert result['validation_pass'] and result['local_60_target_met']
 assert result['old_selected_alpha']==1.
 assert all(v['mean_gain']>40 for v in result['splits'].values())
 assert (pathlib.Path(tmp)/'v8_refinement_validation.json').exists()
 quality['new']=.1
 with contextlib.redirect_stdout(io.StringIO()):result=env['validate_refinement']()
 assert not result['validation_pass']
 assert all(v['mean_gain']<0 for v in result['splits'].values())
print('PASS: matched old/new fold comparison; tuning-only rule selection; paired confidence checks; substantial-gain threshold; rejection of worse candidates; durable report writes. Scores above are synthetic fixtures, not model performance.')
