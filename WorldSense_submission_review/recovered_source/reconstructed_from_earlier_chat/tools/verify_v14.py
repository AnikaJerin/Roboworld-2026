"""CPU checks; explicitly does not measure pretrained model route quality."""
import io,json,pathlib,pickle,tempfile,zipfile,tarfile
import numpy as np
from spatialforge_v14.fresh_routes import *
ROOT=pathlib.Path(__file__).resolve().parents[1]

def main():
    evidence={}
    for name,count in EXPECTED.items():
        rows=records_from_metadata('/tmp/'+name+'.pt',name)
        assert len(rows)==count and len({r['group'] for r in rows})==count//3
    evidence['metadata_counts_and_physical_route_groups']='pass'
    seen=records_from_metadata('/tmp/validation_seen.pt','validation_seen')
    from tools.measure_text_routes import read_compact
    raw={r['id']:r for r in read_compact('val_seen')}
    errors=[]
    for row in seen:
        r=raw[row['id']];assert row['instruction']==r['instruction']
        a=row['actions'];b=np.asarray(r['actions']);assert a.shape==b.shape
        errors.append(float(np.abs(a-b).max()))
    assert max(errors)<1e-6;evidence['original_seen_actions_compared']=len(errors);evidence['maximum_action_difference']=max(errors)
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d);zpath=p/'hostile.pt'
        with zipfile.ZipFile(zpath,'w') as z:z.writestr('bad/data.pkl',b'cos\nsystem\n.')
        try:load_metadata(zpath);raise AssertionError('Unsafe global accepted')
        except pickle.UnpicklingError:pass
        evidence['restricted_loader_rejects_execution']='pass'
        action=capped([[20,20,30],[-20,0,-30]])
        assert np.linalg.norm(action[:,:2],axis=1).max()<=2.45000001
        assert abs(action[:,2]).max()<=np.pi
        a=np.array([[1.,0.,.2],[.5,.2,-.1],[.3,-.2,.3]])
        assert np.max(np.abs(decode(integrate(a),len(a))-a))<1e-12
        evidence['local_frame_geometry_and_export_range']='pass'
        # Image-group split consistency and failure to mark a weak pilot exportable.
        values=[]
        for i in range(16):
            values.append(dict(id=str(i),group=str(i//2),scores=dict(retrieval=30,medoid=31,mean3=32,visual=33,candidate_oracle=60)))
        report=select_policy({'seen':values,'unseen':values},p)
        assert report['chosen_policy']=='visual' and not report['export_eligible'] and not report['pilot_60_both_domains']
        assert not report['measured_against_v9'];evidence['pilot_gate_preserves_unmeasured_status']='pass'
        # Exercise the complete 15,303 episode ZIP path with synthetic valid routes.
        image=p/'dummy.jpg';image.write_bytes(b'dummy')
        class FakeBank:
            records=[dict(id='train',instruction='go',actions=np.array([[.1,0,0]]))]
            embeddings=np.array([[1.]])
            def candidates(self,*a):return [0]
            def predictions(self,*a):return {'retrieval':self.records[0]['actions']}
        records=[dict(id=f'LCVN_test_{i:05d}',instruction='go',image=str(image)) for i in range(1,15304)]
        out=export_submission(records,np.ones((15303,1)),FakeBank(),None,dict(chosen_policy='retrieval'),p,force=True,budget_minutes=20)
        with zipfile.ZipFile(out) as z:
            assert z.namelist()==['test.json'];payload=json.loads(z.read('test.json'))
            assert len(payload['episodes'])==15303 and payload['split']=='test'
        evidence['complete_zip_packaging_synthetic_15303']='pass'
        try:export_submission([],[],FakeBank(),None,{},p);raise AssertionError('Ungated export')
        except AssertionError as error:assert 'Unproven pilot' in str(error)
    for cell in json.loads((ROOT/'notebooks/SpatialForge_v14_FreshDrive_NoTraining.ipynb').read_text())['cells']:
        if cell['cell_type']=='code':
            src=''.join(cell['source'])
            if not src.startswith('%'):compile(src,'notebook','exec')
    evidence['notebook_code_compile']='pass'
    evidence['gpu_model_loading_tested']=False;evidence['quality_improvement_measured']=False
    (ROOT/'reports/v14_cpu_verification.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
