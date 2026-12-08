"""Test timing independently while retaining the accepted vehicle curve scale."""
import json,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,transform
from tools.probe_cumulative_selection import proxy,official
from tools.probe_v58_multimodal_routes import Routes,pack,tensor_pack,interval


def main():
    torch.set_num_threads(3)
    with (CACHE/'vehicle_development.pkl').open('rb') as stream:data=pickle.load(stream)
    previous=json.loads((ROOT/'reports/v82_cumulative_vehicle_shape.json').read_text())
    params=previous['parameters'];rows=data['rows'];actions=data['actions'];tune=data['tune'];audit=data['audit']
    refs=tensor_pack(pack(Routes([r['actions'] for r in rows])),'cpu')
    choices=[.8,.9,.95,1.,1.05,1.1,1.2];screen=[]
    for value in choices:
        scores=proxy([transform(a,**params,time_power=value) for a in actions],refs)
        screen.append(float(scores[tune].mean()))
    value=choices[int(np.argmax(screen))]
    candidate={**params,'time_power':value}
    with ProcessPoolExecutor(max_workers=3) as pool:
        oldt=np.array(list(pool.map(official,[(transform(actions[i],**params),rows[i]['actions']) for i in np.flatnonzero(tune)],chunksize=8)))
        newt=np.array(list(pool.map(official,[(transform(actions[i],**candidate),rows[i]['actions']) for i in np.flatnonzero(tune)],chunksize=8)))
        old=np.array(list(pool.map(official,[(transform(actions[i],**params),rows[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
        new=np.array(list(pool.map(official,[(transform(actions[i],**candidate),rows[i]['actions']) for i in np.flatnonzero(audit)],chunksize=8)))
    delta=new-old;ci=interval(delta,data['groups'][audit]);accepted=bool(value!=1. and newt.mean()>oldt.mean() and delta.mean()>0 and ci[0]>0)
    report=dict(baseline=float(old.mean()),candidate=float(new.mean()),additional_gain=float(delta.mean()),ci95=ci,
                accepted=accepted,parameters=candidate if accepted else params,choices=choices,proxy_tuning=screen,
                exact_tuning_gain=float((newt-oldt).mean()),selected_time_power=value,
                scope='Timing warp applied after retained curve geometry, decoded to the same action count. '
                      'Selected only on public tuning; exact official paired audit. Public reused, hidden unknown.')
    (ROOT/'reports/v84_cumulative_vehicle_timing.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(CACHE/'vehicle_timing_scores.npz',baseline=old,candidate=new)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
