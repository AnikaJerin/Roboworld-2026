"""Exercise the actual experimental export pipeline with three synthetic episodes."""
import ast, gc, hashlib, json, os, pathlib, pickle, shutil, sys, tempfile, types, zipfile
import numpy as np
import torch

root=pathlib.Path(__file__).resolve().parents[1]
source=(root/'spatialforge_v9/export.py').read_text()
compile(source,'export.py','exec')
tree=ast.parse(source)
tree.body=tree.body[:-1]  # Invoke explicitly below.
class SmallFixture(ast.NodeTransformer):
    def visit_Constant(self,node):
        if isinstance(node.value,int) and node.value in (15303,15304):return ast.copy_location(ast.Constant(3 if node.value==15303 else 4),node)
        return node
tree=ast.fix_missing_locations(SmallFixture().visit(tree))
downloads=[]
colab=types.ModuleType('google.colab');colab.files=types.SimpleNamespace(download=downloads.append)
sys.modules['google.colab']=colab
sys.modules.setdefault('google',types.ModuleType('google')).colab=colab
with tempfile.TemporaryDirectory() as folder:
    WORK=pathlib.Path(folder)/'work';WORK.mkdir()
    NEW_STORE=pathlib.Path(folder)/'persistent';NEW_STORE.mkdir()
    V9_REPORT=dict(stage='pilot',export_ready=False,validation_pass=False,selected_alpha=.25,scene_scales={'0':1.5},grounded_head={'tag':'pilot-head'},reference={'tag':'source-head'},splits={'seen':{'mean_gain':-2.93}})
    original=json.dumps(V9_REPORT,sort_keys=True)
    with zipfile.ZipFile(WORK/'worldnav_test.zip','w') as archive:
        for i in range(1,4):
            directory=f'test/LCVN_test_{i:05d}/'
            archive.writestr(directory+'0.jpg',b'fixture-image')
            archive.writestr(directory+'traj_data.pkl',pickle.dumps({'instruction':'forward'}))
    NumpyOnlyUnpickler=pickle.Unpickler
    stream_hash=lambda image:hashlib.sha256(image.read_bytes()).hexdigest()
    grounded_features=lambda records:np.zeros((len(records),25,32))
    unload_grounder=lambda:None
    predict_scene_groups=lambda bundle,features:np.zeros(len(features),dtype=int)
    SCENE_BUNDLE={};grounded_model=control_model=token_model=None
    GroundedDataset=RouteDataset=lambda records,features,with_targets:records
    route=np.zeros((3,2,3),dtype=np.float32);route[:,1,0]=1
    cached_grounded_predictions=lambda *args:(route.copy(),np.full(3,2))
    def apply_scene_scales(p,scene,scales):
        result=p.copy();result[...,:2]*=scales[0];return result
    class CLIPModel:
        @classmethod
        def from_pretrained(cls,*args,**kwargs):return cls()
        def to(self,*args):return self
        def eval(self):return self
    CLIP_ID=CLIP_REV='fixture';DEVICE='cpu'
    cache_features=lambda records:np.zeros((len(records),2))
    cached_prediction=lambda *args:(np.zeros_like(route),np.full(3,2))
    build_control_retrieval_bank=lambda:(None,None,None)
    control_retrieval_prediction=lambda *args:(np.zeros_like(route),np.full(3,2))
    blend_predictions=lambda a,b,alpha:(1-alpha)*a+alpha*b
    CONTROL_INFO=TOKEN_INFO={'tag':'reference'};V7_ALPHA=.5;MAX_ACTIONS=64
    decode_actions=lambda p,n:p.tolist()
    exec(compile(tree,'export-small-fixture','exec'),globals())
    assert export_grounded_submission() is None
    assert not list(NEW_STORE.glob('*.zip'))
    output=export_grounded_submission(force=True)
    assert output.name=='submission_v9_pilot_experimental.zip'
    assert json.dumps(V9_REPORT,sort_keys=True)==original
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist()==['test.json'] and archive.testzip() is None
        payload=json.loads(archive.read('test.json'))
    assert payload['split']=='test' and len(payload['episodes'])==3
    assert payload['episodes'][0]['actions'][1][0]==.375
    manifest=json.loads(output.with_suffix('.export.json').read_text())
    assert manifest['explicit_override'] and manifest['experimental']
    assert not manifest['validation_pass'] and not manifest['export_ready']
    assert downloads==[str(output)]
compile((root/'notebooks/SpatialForge_v9_Export_Pilot.py').read_text(),'pilot-export-cell','exec')
print('PASS: default gate, explicit override, old/new blend, ZIP schema, unchanged validation evidence, export provenance and download callback')
