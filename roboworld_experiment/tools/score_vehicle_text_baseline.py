import json,pickle,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import c,baseline_data
from tools.probe_cumulative_selection import official
ROOT=Path(__file__).resolve().parents[1]
def main():
 rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows);rows=[r for i,r in enumerate(rows) if data['audit'][i]];bundle=pickle.load(open(ROOT/'checkpoints/input_only/text_models.pkl','rb'));values=bundle['model'].predict(bundle['vectorizer'].transform(r['instruction'] for r in rows));base=[]
 for v in values:
  p,n=c.fast_decode(v);base.append(c.decode(p,n))
 with ProcessPoolExecutor(max_workers=3) as pool:scores=np.asarray(list(pool.map(official,[(a,r['actions']) for a,r in zip(base,rows)],chunksize=8)))
 tune=np.array([int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%2==0 for r in rows]);print(json.dumps({'overall':float(scores.mean()),'tune':float(scores[tune].mean()),'held':float(scores[~tune].mean())}),flush=True)
if __name__=='__main__':main()
