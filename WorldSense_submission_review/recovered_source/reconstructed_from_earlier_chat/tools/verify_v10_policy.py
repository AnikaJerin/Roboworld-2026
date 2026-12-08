"""Actual official-metric validation selection and real ZIP export on small synthetic data."""
import ast,gc,hashlib,json,math,os,pathlib,pickle,shutil,sys,tempfile,time,types,zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm
from scipy.stats import spearmanr
ROOT=pathlib.Path(__file__).resolve().parents[1];Path=pathlib.Path
ns=globals();POINTS=9;MAX_ACTIONS=64;SEED=11
notebook=json.loads((ROOT/'notebooks/SpatialForge_v10_Route_Ranker.ipynb').read_text())
for cell in notebook['cells']:
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        if source.startswith('def integrate(') or source.startswith("METRIC_TAG='") or source.startswith('def blend_predictions('):exec(source,ns)
        if 'def episode_metrics(' in source:
            # The function definitions need DataLoader only if prediction is actually called.
            exec(source,ns)
for file in ['features.py','evaluation.py']:
    exec(compile((ROOT/'spatialforge_v10'/file).read_text(),file,'exec'),ns)
# Exercise the real reference helper and real Dataset on unlabeled TEST records.
# Earlier export fixtures replaced this helper and missed its default-target bug.
feature_source=(ROOT/'spatialforge_v7/features.py').read_text()
for node in ast.parse(feature_source).body:
    if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in {'RouteDataset','collate_routes'}:
        exec(ast.get_source_segment(feature_source,node),ns)
encode_instruction=lambda text:[[1,4,2]]
text_tokenizer=types.SimpleNamespace(pad_token_id=0,cls_token_id=1,sep_token_id=2)
unlabeled=[dict(id=str(i),image_hash=str(i),instruction='forward') for i in range(3)]
test_features=dict(vision=np.zeros((3,17,8)),image=np.zeros((3,4)),text=np.zeros((3,4)),row_to_image=np.arange(3))
control_model=token_model=None;CONTROL_INFO=TOKEN_INFO={'tag':'fixture'};V7_ALPHA=.5;V7_BANK=(None,None,None)
def cached_prediction(model,dataset,*args):
    items=[dataset[i] for i in range(len(dataset))]
    assert not dataset.with_targets and all('target' not in r for r in items)
    batch=collate_routes(items);assert 'target' not in batch
    return np.zeros((len(dataset),POINTS,3),dtype=np.float32),np.ones(len(dataset),dtype=np.int64)
control_retrieval_prediction=lambda features,*args:(np.zeros((len(features['text']),POINTS,3)),np.ones(len(features['text']),dtype=np.int64))
test_points,test_lengths=v7_reference_prediction(unlabeled,test_features)
assert test_points.shape==(3,POINTS,3) and test_lengths.shape==(3,)
def stream_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
def cached_metrics(records,points,lengths,label):return np.asarray([episode_metrics(p,n,r) for r,p,n in zip(records,points,lengths)])
def old_prediction(records,features):
    p=np.repeat(targets([[1.,0.,0.]]*4)[None],len(records),axis=0)
    return p,np.full(len(records),4)
def new_prediction(model,records,*args):
    p,n=old_prediction(records,None);p[...,:2]*=-1
    return p,n,np.zeros((len(records),3))
v7_reference_prediction=old_prediction;rank_routes=new_prediction
LIBRARY={'tag':'fixture','image':np.ones((1,4),dtype=np.float32)/2}
LIBRARY_DIAGNOSTIC={'type':'synthetic test only'};CRITIC_VERSION='fixture';CRITIC_INFO={'weights_hash':'fixture'}
critic=None;CONTROL_INFO=TOKEN_INFO={'tag':'fixture'};V7_ALPHA=.5
VALIDATION_GROUPS_PER_PART=0;MIN_CONFIRM_GAIN=2.;TARGET_SCORE=60.
records=[dict(id=str(i),image_hash=str(i),instruction='go straight',actions=[[1.,0.,0.]]*4) for i in range(48)]
partition=np.asarray([validation_partition(r) for r in records]);assert set(partition)=={0,1,2}
def fixture(records):return dict(records=records,semantic=np.zeros((len(records),8)),clip={},images=np.zeros((len(records),4)),documents=np.zeros((len(records),4),dtype=np.int64),partition=np.asarray([validation_partition(r) for r in records]))
with tempfile.TemporaryDirectory() as folder:
    WORK=Path(folder)/'work';WORK.mkdir();V10_STORE=Path(folder)/'drive';V10_STORE.mkdir()
    report=validate_v10({'seen':fixture(records),'unseen':fixture(records)})
    assert report['chosen_policy']['alpha']==0 and not report['validation_pass'] and not report['export_ready']
    assert report['splits']['seen']['confirmation']['v7']['score']>99.99
    # Audit-label perturbation must not change a tuning-selected policy.
    altered=[dict(r,actions=[[-4.,0.,0.]]*4) if validation_partition(r)==2 else r for r in records]
    second=validate_v10({'seen':fixture(altered),'unseen':fixture(altered)})
    assert second['chosen_policy']==report['chosen_policy']
    # Use the same actual export function, reducing ONLY the manifest size for the fixture.
    export_source=(ROOT/'spatialforge_v10/export.py').read_text();tree=ast.parse(export_source);tree.body=tree.body[:-1]
    class SmallFixture(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (15303,15304):return ast.copy_location(ast.Constant(3 if node.value==15303 else 4),node)
            return node
    tree=ast.fix_missing_locations(SmallFixture().visit(tree))
    exec(compile(tree,'export-small-fixture','exec'),ns)
    V10_REPORT=report;before=json.dumps(report,sort_keys=True)
    downloads=[];colab=types.ModuleType('google.colab');colab.files=types.SimpleNamespace(download=downloads.append)
    sys.modules['google.colab']=colab;sys.modules.setdefault('google',types.ModuleType('google')).colab=colab
    with zipfile.ZipFile(WORK/'worldnav_test.zip','w') as archive:
        for i in range(1,4):
            folder=f'test/LCVN_test_{i:05d}/';archive.writestr(folder+'0.jpg',b'fixture-image')
            archive.writestr(folder+'traj_data.pkl',pickle.dumps({'instruction':'go straight'}))
    NumpyOnlyUnpickler=pickle.Unpickler
    semantic_features=lambda rows:np.zeros((len(rows),8))
    unload_bge=lambda:None
    reference_features=lambda rows:dict(image=np.zeros((len(rows),4)),row_to_image=np.arange(len(rows)))
    candidate_documents=lambda rows,*args:np.zeros((len(rows),4),dtype=np.int64)
    assert export_v10() is None
    output=export_v10(force=True)
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist()==['test.json'] and archive.testzip() is None
        payload=json.loads(archive.read('test.json'))
    assert payload['split']=='test' and len(payload['episodes'])==3
    assert all(len(r['actions'])==4 and np.isfinite(r['actions']).all() for r in payload['episodes'])
    assert downloads==[str(output)] and json.dumps(report,sort_keys=True)==before
    provenance=json.loads((V10_STORE/(output.stem+'.export.json')).read_text())
    assert provenance['experimental'] and provenance['explicit_override']
print('PASS: actual official-metric policy selection, true v7 fallback, audit isolation, default export gate, explicit export override, ZIP schema, coverage, manifest and unchanged validation report')
