"""Replace old critic rewards with actual-action, ordered/spatial-turn targets."""
import json,time
import numpy as np
import torch
from tools.probe_v58_multimodal_routes import ROOT,c,prediction_pack,pack,Routes
from tools.prepare_mobileclip_navigation import selected_rows
from tools.differentiable_official_heading import utility
from vendor import worldnav_metrics as metrics

def nine_knots(p,n):
    t=torch.linspace(0,1,9,device=n.device)[None]*n[:,None];lo=t.long().clamp(max=63);fraction=t-lo
    def sample(v):
        if v.ndim==3:return v.gather(1,lo[:,:,None].expand(-1,-1,v.shape[-1]))*(1-fraction[:,:,None])+v.gather(1,(lo+1)[:,:,None].expand(-1,-1,v.shape[-1]))*fraction[:,:,None]
        return v.gather(1,lo)*(1-fraction)+v.gather(1,lo+1)*fraction
    return torch.cat([sample(p['xy']),sample(p['yaw'])[:,:,None]],2)

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0);nt=len(train)
    with np.load(ROOT/'.cache/training_route_energy_inputs.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in train+public];paths=z['candidates'][:nt];counts=z['counts'][:nt];old=z['labels']
    assert paths.shape[1:]==(16,9,3);target=ROOT/'.cache/v72_correct_route_rewards.npy';geometry=ROOT/'.cache/v72_actual_route_geometry.npy';meta=ROOT/'.cache/v72_correct_route_rewards.json';start=0
    if meta.exists():
        state=json.loads(meta.read_text());assert state['version']=='official-heading-actual-actions-v1' and state['ids_sha']==c.digest(json.dumps([r['id'] for r in train]).encode());start=state['offset']
    if start==nt:print('Correct route rewards already complete',nt*16,flush=True);return
    labels=np.lib.format.open_memmap(target,mode='r+' if start else 'w+',dtype='f4',shape=(nt,16));actual=np.lib.format.open_memmap(geometry,mode='r+' if start else 'w+',dtype='f4',shape=(nt,16,9,3));references=pack(Routes([r['actions'] for r in train]));began=time.monotonic();checked=False
    with torch.inference_mode():
        for begin in range(start,nt,32):
            end=min(begin+32,nt);b=end-begin;k=16;p=torch.tensor(paths[begin:end].reshape(-1,9,3),device=device);n=torch.tensor(counts[begin:end].reshape(-1),dtype=torch.float32,device=device);pred=prediction_pack(p,n);ref={name:torch.tensor(v[begin:end],device=device)[:,None].expand(-1,k,*v.shape[1:]).reshape(b*k,*v.shape[1:]) for name,v in references.items()};reward=utility(pred,ref);assert torch.isfinite(reward).all() and reward.min()>=-1e-6 and reward.max()<=1.00001
            labels[begin:end]=reward.reshape(b,k).cpu().numpy();actual[begin:end]=nine_knots(pred,n).reshape(b,k,9,3).cpu().numpy()
            if not checked:
                expected=[];new=[];before=[]
                for i in range(min(4,b)):
                    for j in range(4):expected.append(c.score(c.decode(paths[begin+i,j],int(counts[begin+i,j])),train[begin+i]['actions'],metrics));new.append(float(labels[begin+i,j])*100);before.append(float(old[begin+i,j])*100)
                qa=dict(pairs=len(expected),old_reward_mae=float(np.mean(abs(np.array(before)-expected))),correct_reward_mae=float(np.mean(abs(np.array(new)-expected))),scope='Actual clipped/wrapped candidate actions; official heading and 24-point Frechet surrogate; final decisions still use official scorer.');c.atomic_json(ROOT/'reports/v72_reward_reconstruction_qa.json',qa);print('Reward reconstruction QA',qa,flush=True);checked=True
            if end%512==0 or end==nt:
                labels.flush();actual.flush();c.atomic_json(meta,dict(version='official-heading-actual-actions-v1',offset=end,ids_sha=c.digest(json.dumps([r['id'] for r in train]).encode()),shape=list(labels.shape)));print('Corrected critic rewards',end,'/',nt,'seconds',round(time.monotonic()-began),flush=True)
    print('Corrected route rewards complete',nt*16,flush=True)

if __name__=='__main__':main()
