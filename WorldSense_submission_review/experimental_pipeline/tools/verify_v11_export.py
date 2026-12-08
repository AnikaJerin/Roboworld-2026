"""Exact-metric validation, prediction/metric resume, test isolation and real ZIP export."""
import ast,gc,hashlib,io,json,math,os,pathlib,pickle,shutil,sqlite3,sys,tarfile,tempfile,time,types,zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from tqdm.auto import tqdm
ROOT=pathlib.Path(__file__).resolve().parents[1];Path=pathlib.Path
ns=globals();POINTS=9;MAX_ACTIONS=8;DEVICE='cpu';SEED=21
v7=json.loads((ROOT/'notebooks/SpatialForge_v7_Fresh_T4.ipynb').read_text())
for cell in v7['cells']:
    if cell['cell_type']=='code':
        source=''.join(cell['source'])
        if source.startswith('class NumpyOnlyUnpickler') or source.startswith('def integrate(') or source.startswith("METRIC_TAG='"):exec(source,ns)
source=(ROOT/'spatialforge_v7/training.py').read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='episode_metrics')
exec(ast.get_source_segment(source,node),ns)
for file in ['storage.py','training.py','evaluation.py']:
    exec(compile((ROOT/'spatialforge_v11'/file).read_text(),file,'exec'),ns)
RUN_TAG='fixture';INFERENCE_TAG='fixture-inference';METRIC_NAMES=['score','sr','ate','rpe','full_route','heading_turn']
MODEL_VERSION='fixture';MODEL_REV='fixture';TARGET_SCORE=60
VALIDATION_SESSION_SECONDS=300;INFERENCE_SESSION_SECONDS=300
class TinyPolicy(nn.Module):
    def __init__(self):super().__init__();self.parameter=nn.Parameter(torch.ones(1));self.calls=0
    def generate_route(self,inputs,seed):
        assert set(inputs)=={'instruction'},'Prediction consumed extra test fields'
        self.calls+=1
        return targets([[1.,0.,0.]]*4),4
model=TinyPolicy();processor=None
def processor_inputs(record,processor):return {'instruction':record['instruction']}
records=[dict(id=str(i),image_hash=str(i),instruction='go forward',actions=[[1.,0.,0.]]*4) for i in range(48)]
def load_split(split):return [dict(row,id=split+'_'+row['id']) for row in records]
downloads=[];colab=types.ModuleType('google.colab');colab.files=types.SimpleNamespace(download=downloads.append)
sys.modules['google.colab']=colab;sys.modules.setdefault('google',types.ModuleType('google')).colab=colab
with tempfile.TemporaryDirectory() as folder:
    WORK=Path(folder)/'local';WORK.mkdir();PERSIST=Path(folder)/'drive';PERSIST.mkdir()
    info=dict(training_complete=True,weights_hash=trainable_hash(model))
    assert validate_navigation(model,processor,dict(training_complete=False)) is None
    report=validate_navigation(model,processor,info)
    assert report['export_ready'] and report['selected_calibration']==dict(distance_scale=1.,length_scale=1.)
    assert all(v['episodes']==48 and v['confirmation']['score']>99.99 for v in report['splits'].values())
    # Actual prediction chunks must resume, not recompute completed examples.
    extra=[dict(row,id='extra_'+row['id'],instruction='go straight') for row in records]
    before=model.calls
    assert predict_records(model,processor,extra,'budget-fixture',budget_seconds=-1) is None
    assert model.calls-before==16
    p,n=predict_records(model,processor,extra,'resume-fixture')
    assert model.calls-before==48
    # Metadata identifiers do not seed action generation.
    assert record_seed(extra[0])==record_seed(dict(extra[0],id='unrelated-id'))
    # Actual official-metric chunks must resume too.
    many=[dict(records[0],id='many_'+str(i)) for i in range(130)]
    points=np.repeat(targets(records[0]['actions'])[None],130,axis=0);lengths=np.full(130,4)
    assert official_metrics_cached(many,points,lengths,'budget',deadline=time.monotonic()-1) is None
    metrics=official_metrics_cached(many,points,lengths,'resume')
    assert metrics.shape==(130,6) and (metrics[:,0]>99.99).all()
    # Shrink only the episode manifest constants for a small physical test ZIP fixture.
    source=(ROOT/'spatialforge_v11/evaluation.py').read_text();tree=ast.parse(source)
    class SmallFixture(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (15303,15304):return ast.copy_location(ast.Constant(3 if node.value==15303 else 4),node)
            return node
    tree=ast.fix_missing_locations(SmallFixture().visit(tree));exec(compile(tree,'small-export-fixture','exec'),ns)
    with zipfile.ZipFile(WORK/'worldnav_test.zip','w') as archive:
        for i in range(1,4):
            prefix=f'test/LCVN_test_{i:05d}/'
            archive.writestr(prefix+'0.jpg',b'initial-image-fixture')
            # Unexpected target-like fields must not be returned to inference.
            archive.writestr(prefix+'traj_data.pkl',pickle.dumps(dict(instruction='go forward',position='FORBIDDEN',actions=[[float('nan'),0,0]])))
            archive.writestr(prefix+'1.jpg',b'FORBIDDEN-FUTURE-IMAGE')
    query=test_records();assert all(set(row)=={'id','image','image_hash','instruction'} for row in query)
    failed=dict(report,export_ready=False)
    assert export_navigation(model,processor,info,failed) is None
    before=json.dumps(failed,sort_keys=True)
    output=export_navigation(model,processor,info,failed,force=True)
    assert output.name=='submission_v11_experimental.zip'
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist()==['test.json'] and archive.testzip() is None
        payload=json.loads(archive.read('test.json'))
    assert len(payload['episodes'])==3 and payload['split']=='test'
    assert {row['episode_id'] for row in payload['episodes']}=={f'LCVN_test_{i:05d}' for i in range(1,4)}
    provenance=json.loads(output.with_suffix('.export.json').read_text())
    assert provenance['experimental'] and provenance['explicit_override'] and provenance['submission_sha']==sha_file(output)
    assert json.dumps(failed,sort_keys=True)==before
    # A report cannot authorize exporting some other set of weights.
    with torch.no_grad():model.parameter.add_(1)
    try:export_navigation(model,processor,info,report,force=True)
    except AssertionError as error:assert 'weights differ' in str(error)
    else:raise AssertionError('Mismatched inference weights accepted')
print('PASS: full exact-metric validation/calibration, training-complete gate, bounded prediction/metric resume, target/future-image isolation, ZIP manifest/actions/schema, override provenance, unchanged report and weight-identity guard. Synthetic fixtures only.')
