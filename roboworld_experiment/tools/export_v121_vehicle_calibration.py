"""Freeze the accepted sequential vehicle calibration on confirmed V116."""
import hashlib,json,zipfile
import numpy as np
from tools.cumulative_routes import ROOT,transform

def main():
 source=ROOT/'submission_v116_cumulative_retained.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='86a47b2076c997dac4c8dd6a6feb44fb9e52da801cf89434eb36dc145927db6f';report=json.loads((ROOT/'reports/v121_vehicle_calibration.json').read_text());stages=[s for s in report['stages'] if s['accepted']];assert stages
 with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
 walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);changes=0
 for row in payload['episodes']:
  if row['episode_id'] not in walking:
   before=row['actions'];a=np.asarray(before)
   for stage in stages:a=transform(a,**{stage['parameter']:stage['value']})
   row['actions']=a.tolist();changes+=row['actions']!=before
  a=np.asarray(row['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
 assert len(payload['episodes'])==15303 and len(walking)==8488 and changes>0
 output=ROOT/'submission_v121_cumulative_experimental.zip';assert not output.exists()
 with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
 with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None and json.loads(z.read('test.json'))==payload
 evidence=dict(source=source.name,source_sha256=sha,output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),source_confirmed_score=55.342852,stages=stages,walking_preserved=8488,vehicle_changed=changes,hidden_score=None,limitation='Tiny gain on repeatedly reused vehicle audit, not a demonstrated leaderboard gain or substantial improvement.')
 output.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2));(ROOT/'checkpoints/confirmed_v116/v121_candidate.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2),flush=True)
if __name__=='__main__':main()
