import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.probe_vehicle_visual_kernel import c,baseline_data
from tools.probe_cumulative_selection import official
ROOT=Path(__file__).resolve().parents[1]
def main():
 rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');data=baseline_data(rows);truth={r['id']:r['actions'] for i,r in enumerate(rows) if data['audit'][i]};pred=json.load(open('/private/tmp/worldnav_vehicle_audit.json'))['episodes'];assert set(truth)=={r['episode_id'] for r in pred}
 with ProcessPoolExecutor(max_workers=3) as pool:scores=list(pool.map(official,[(r['actions'],truth[r['episode_id']]) for r in pred],chunksize=8))
 vehicle=float(np.mean(scores));walk=json.load(open(ROOT/'reports/input_only_blend_validation.json'))['selected']['held'];result={'vehicle_episodes':len(pred),'vehicle_score':vehicle,'walking_held_episodes':382,'walking_score':walk,'weighted_validation_estimate':(walk*8488+vehicle*6815)/15303,'weights':'Prior reported test composition: walking 8488, vehicle 6815','limitation':'Validation-based estimate only, not a hidden leaderboard score; walking and vehicle splits differ and labels are used only for evaluation.'};(ROOT/'reports/input_only_overall_estimate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
