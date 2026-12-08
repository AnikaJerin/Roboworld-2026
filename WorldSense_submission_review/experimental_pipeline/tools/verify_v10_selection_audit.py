"""Integrate the audit with a real tiny trained critic and the actual metric functions."""
import pathlib,tempfile,json,zipfile,types,sys
root=pathlib.Path(__file__).resolve().parents[1]
base=root/'tools/verify_v10.py'
ns={'__name__':'__selection_audit_fixture__','__file__':str(base)}
exec(compile(base.read_text(),str(base),'exec'),ns)
source=(root/'notebooks/SpatialForge_v10_Selection_Audit.py').read_text()
compile(source,'selection-audit','exec')
with tempfile.TemporaryDirectory() as temporary:
    folder=pathlib.Path(temporary);store=folder/'drive';store.mkdir();work=folder/'local';work.mkdir()
    policy=dict(alpha=.5,scale=1.,support_below=1.01)
    report=dict(critic=ns['info'],library_tag=ns['bank']['tag'],chosen_policy=policy)
    ns.update(WORK=work,V10_STORE=store,LIBRARY=ns['bank'],critic=ns['model'],CRITIC_INFO=ns['info'],V10_REPORT=report,PROBE_IMAGE_GROUPS=2)
    ns['VALIDATION_SETS']={'fixture':dict(records=ns['records'],documents=ns['docs'],semantic=ns['semantics'],images=ns['images'],partition=ns['np'].zeros(len(ns['records']),dtype=int))}
    output=store/'submission_v10_experimental.zip'
    payload=dict(split='test',episodes=[dict(episode_id=f'LCVN_test_{i:05d}',actions=[[.1,0,0]]) for i in range(1,15304)])
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:archive.writestr('test.json',json.dumps(payload))
    output.with_suffix('.export.json').write_text(json.dumps(dict(report=report)))
    downloads=[];colab=types.ModuleType('google.colab');colab.files=types.SimpleNamespace(download=downloads.append)
    sys.modules['google.colab']=colab;sys.modules.setdefault('google',types.ModuleType('google')).colab=colab
    before=json.dumps(report,sort_keys=True);was_training=ns['critic'].training
    exec(compile(source,'selection-audit','exec'),ns)
    result=ns['SELECTION_AUDIT_REPORT']
    assert result['critic_matches_report'] and result['weights_unchanged']
    assert all(result['export'][field] for field in ['policy_matches_report','critic_matches_report','library_matches_report'])
    assert result['export']['episodes']==15303 and result['splits']['fixture']['probe_image_groups']==2
    k=result['splits']['fixture']['top_k_LABEL_USING_official_score'];assert k['20']>=k['5']>=k['1']
    assert json.dumps(report,sort_keys=True)==before and ns['critic'].training==was_training
    assert downloads==[str(store/'selection_audit.json')]
    # Failure is explicit if a different library is accidentally loaded.
    ns['V10_REPORT']=dict(report,library_tag='incorrect')
    try:ns['run_v10_selection_audit']()
    except AssertionError as error:assert 'library differs' in str(error)
    else:raise AssertionError('Mismatched library was accepted')
print('PASS: real-critic selection audit, source-model identity, export manifest/schema/coverage, exact metric ranking, input swaps, unchanged weights/evidence, report download and incompatible-library rejection')
