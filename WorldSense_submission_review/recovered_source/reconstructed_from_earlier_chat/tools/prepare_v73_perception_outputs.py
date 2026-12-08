"""Cache own-query perception probabilities from the trained joint encoder."""
import json,time
import numpy as np
import torch
from tokenizers import Tokenizer
from scipy.special import logsumexp
from tools.prepare_mobileclip_navigation import ROOT,selected_rows
from tools.probe_v71_grounded_official_risk import TaskGroundedRoutes
from tools.probe_v58_multimodal_routes import MixtureRoutes,c
from tools.probe_v67_highres_joint_routes import cache
from tools.probe_v68_structured_route_posterior import plan

def main():
    torch.set_num_threads(3);device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');train,public=selected_rows(0)
    with np.load(ROOT/'.cache/omnivla_grounding_inputs.npz') as z:assert z['ids'].tolist()==[r['id'] for r in train+public];hashes=z['hashes'].tolist()
    hi=np.array([i for i,h in enumerate(hashes[:len(train)]) if int(h[:8],16)%20==0]);checkpoint=hi[np.linspace(0,len(hi)-1,768).astype(int)];excluded={hashes[i] for i in checkpoint};rows=[train[i] for i in hi]+public;image_hashes=[hashes[i] for i in hi]+hashes[len(train):];calibration=np.array([h not in excluded for h in image_hashes[:len(hi)]])
    weights=torch.load(ROOT/'.cache/v71_grounded_official_risk.pt',map_location='cpu',weights_only=False);net=TaskGroundedRoutes(MixtureRoutes(3265));net.load_state_dict(weights['best_state']);del weights;net.eval().requires_grad_(False).to(device);vision,position=cache();unique=sorted(set(image_hashes));pictures={};start=time.monotonic()
    with torch.inference_mode():
        for begin in range(0,len(unique),32):
            group=unique[begin:begin+32];v=torch.tensor(np.asarray(vision[[position[h] for h in group]]).copy(),dtype=torch.float32,device=device);features=net.visual_norm(net.visual(v))[:,0].cpu().numpy();pictures.update(zip(group,features))
    tok=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tok.no_padding();tok.no_truncation();ids=np.zeros((len(rows),160),dtype='i8')
    for i,t in enumerate(tok.encode_batch([r['instruction'] for r in rows])):assert len(t.ids)<=160;ids[i,:len(t.ids)]=t.ids
    out=[]
    with torch.inference_mode():
        for begin in range(0,len(rows),64):
            end=min(begin+64,len(rows));t=torch.tensor(ids[begin:end],device=device);text=net.language(input_ids=t,attention_mask=t!=0).last_hidden_state[:,0];v=torch.tensor(np.stack([pictures[h] for h in image_hashes[begin:end]]),device=device);out.append(net.auxiliary_head(torch.cat([v,text],1)).cpu().numpy())
    logits=np.concatenate(out);turn=np.array([plan(r['actions']) for r in rows]);stop=np.array([np.digitize(np.linalg.norm(c.integrate(r['actions'])[:,:2],axis=1).max(),[2.,5.]) for r in rows]);temperatures=[];cal=np.flatnonzero(calibration)
    for values,target in [(logits[:,:7],turn),(logits[:,7:],stop)]:
        grid=[.75,1.,1.5,2.,3.];nll=[float((logsumexp(values[cal]/t,1)-values[cal,target[cal]]/t).mean()) for t in grid];temperatures.append(grid[int(np.argmin(nll))])
    prior=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());sections={}
    for name,index in [('training_image_held',np.arange(len(hi))),('training_calibration',cal),('public_tune',len(hi)+np.flatnonzero(prior['tune'])),('public_audit',len(hi)+np.flatnonzero(prior['audit']))]:
        sections[name]=dict(episodes=len(index),turn_accuracy=float(np.mean(logits[index,:7].argmax(1)==turn[index])),stop_accuracy=float(np.mean(logits[index,7:].argmax(1)==stop[index])))
    np.savez_compressed(ROOT/'.cache/v73_perception_outputs.npz',ids=[r['id'] for r in rows],hashes=image_hashes,training_held_indices=hi,training_calibration=calibration,logits=logits,temperatures=temperatures,public_offset=len(hi))
    report=dict(temperatures=temperatures,sections=sections,seconds=round(time.monotonic()-start),scope='Only own initial-image prefix and full own instruction produce logits. No route/reference input. Temperature calibrated on training-held images excluding actor-checkpoint-selection images. Public labels used only for diagnostic accuracy; not inference.');c.atomic_json(ROOT/'reports/v73_perception_outputs.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
