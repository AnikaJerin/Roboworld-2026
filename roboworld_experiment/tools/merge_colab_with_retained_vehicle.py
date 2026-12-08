"""Merge a validated V86 walking export with the latest retained vehicle policy."""
import argparse,hashlib,json,math,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==['test.json'] and z.testzip() is None
        data=json.loads(z.read('test.json'))
    rows={r['episode_id']:r['actions'] for r in data['episodes']}
    assert data['split']=='test' and len(rows)==len(data['episodes'])==15303
    assert set(rows)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    return data,rows

def main():
    latest=ROOT/'submission_v116_cumulative_retained.zip'
    if not latest.exists():latest=ROOT/'submission_v104_cumulative_improved.zip'
    parser=argparse.ArgumentParser();parser.add_argument('--trained-zip',type=Path,required=True);parser.add_argument('--validation-report',type=Path,required=True);parser.add_argument('--vehicle-base',type=Path,default=latest);parser.add_argument('--output',type=Path,default=ROOT/'submission_v118_trained_walking_cumulative.zip');args=parser.parse_args()
    report=json.loads(args.validation_report.read_text());assert report['passed'] and report['gain']>0 and report['ci95'][0]>0,'Colab validation must establish an accepted gain.'
    _,trained=read(args.trained_zip);data,base=read(args.vehicle_base);_,confirmed=read(ROOT/'submission_v93_cumulative_improved.zip');walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);assert len(walking)==8488
    assert all(base[rid]==confirmed[rid] for rid in walking),'This base has another walking improvement. Compare both walking policies on identical validation episodes before merging.'
    changed=0
    for row in data['episodes']:
        rid=row['episode_id']
        if rid in walking:row['actions']=trained[rid];changed+=row['actions']!=base[rid]
        else:assert row['actions']==base[rid]
        a=np.asarray(row['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-8 and abs(a[:,2]).max()<=math.pi+1e-8
    assert changed>0,'Trained ZIP contains no new walking predictions; it may be the fallback baseline.'
    assert not args.output.exists(),'Preserve existing submissions.'
    with zipfile.ZipFile(args.output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(data,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(args.output) as z:assert z.testzip() is None and z.namelist()==['test.json']
    evidence=dict(trained_zip=str(args.trained_zip),vehicle_base=str(args.vehicle_base),walking_changed=changed,vehicle_exactly_preserved=6815,validation=report,output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),hidden_score=None)
    args.output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(dict(output=str(args.output),walking_changed=changed,vehicle_exactly_preserved=6815),indent=2))

if __name__=='__main__':main()
