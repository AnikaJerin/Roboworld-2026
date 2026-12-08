"""Structural and inference tests. No real-embedding quality claim."""
import ast,json,tempfile,time
from pathlib import Path
import numpy as np
import spatialforge_v14.fresh_routes as m
ROOT=Path(__file__).resolve().parents[1]
exec((ROOT/'spatialforge_v14/fast_improvement.py').read_text(),m.__dict__)

def main():
    rng=np.random.default_rng(3);rows=[];embeddings=[]
    # Correlated synthetic routes check that a readout learns motion from inputs.
    for i in range(360):
        x=rng.normal(size=8).astype(np.float32);x/=np.linalg.norm(x)
        a=np.tile([.5+.15*x[0],.05*x[1],.025*x[2]],(8,1))
        rows.append(dict(id=str(i),group=str(i//3),instruction='Walk straight ahead' if x[0]>0 else 'Proceed forward',actions=a));embeddings.append(x)
    embeddings=np.stack(embeddings)
    with tempfile.TemporaryDirectory() as d:
        reg=m.fit_geometry(rows,embeddings,d);p=reg.predict(embeddings[:12],rows[:12]);cached=m.fit_geometry(rows,embeddings,d)
        assert np.array_equal(reg.weights,cached.weights)
        assert all(np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45000001 for a in p)
        bank=m.RouteBank(rows,embeddings)
        query=dict(id='query',group='new',instruction='Walk straight ahead')
        first8=bank.candidates(query,embeddings[0],8);expanded=bank.candidates(query,embeddings[0],64)
        assert first8==expanded[:8] and len({rows[i]['group'] for i in expanded})==64
        learned=reg.predict(embeddings[:1],[query])[0]
        predictions=m.improved_predictions(bank,query,embeddings[0],learned)
        changed=dict(query,actions=np.ones((9,3))*500)
        altered=m.improved_predictions(bank,changed,embeddings[0],learned)
        assert all(np.array_equal(predictions[k],altered[k]) for k in predictions)
        original=bank.predictions(first8)
        for k in original:assert np.array_equal(original[k],predictions[k])
        assert set(predictions)=={'retrieval','medoid','mean3','learned','geometry_reranked','geometry_blend'}
        for a in predictions.values():assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45000001 and abs(a[:,2]).max()<=np.pi
        try:m.export_improvement([],[],bank,reg,{},d);raise RuntimeError('Expected rejection')
        except AssertionError as e:assert 'experimental' in str(e)
    for path in ['notebooks/SpatialForge_v14_1_Upgrade_Cell.py','spatialforge_v14/fast_improvement.py']:
        ast.parse((ROOT/path).read_text())
    nb=json.loads((ROOT/'notebooks/SpatialForge_v14_1_Supervised_Geometry.ipynb').read_text())
    for c in nb['cells']:
        src=''.join(c['source'])
        if c['cell_type']=='code' and not src.startswith('%'):ast.parse(src)
    report=dict(synthetic_geometry_fit_and_cache='pass',old_eight_candidates_retained='pass',original_three_policy_predictions_unchanged='pass',validation_actions_do_not_enter_inference='pass',all_policies_finite_and_range_checked='pass',explicit_experimental_export_required='pass',notebook_and_paste_cell_compile='pass',gpu_execution_tested=False,real_embedding_quality_measured=False)
    (ROOT/'reports/v14_1_cpu_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
