import json,pickle,zipfile
from pathlib import Path
from tools.probe_vehicle_visual_kernel import c,baseline_data
ROOT=Path(__file__).resolve().parents[1]
def main():
 rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows);chosen={r['id']:r['instruction'] for i,r in enumerate(rows) if data['audit'][i]};found=set();out=ROOT/'.cache/vehicle_audit_inputs.zip'
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED) as dst:
  for path in sorted((ROOT/'SpatialForge_v11_fresh/raw_parts/val_unseen').glob('*.zip')):
   with zipfile.ZipFile(path) as z:
    for part in json.loads(z.read('_manifest.json'))['parts']:
     rid=part['parent'].rsplit('/',1)[-1]
     if part['name']=='0.jpg' and rid in chosen and rid not in found:
      dst.writestr(rid+'/0.jpg',z.read(part['key']));dst.writestr(rid+'/traj_data.pkl',pickle.dumps({'instruction':chosen[rid]}));found.add(rid)
   if len(found)==len(chosen):break
 assert set(chosen)==found,(len(chosen),len(found));print('Vehicle evaluation inputs',len(found),out,flush=True)
if __name__=='__main__':main()
