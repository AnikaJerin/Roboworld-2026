"""Export the positively measured continuous-route successor, preserving V54."""
import argparse,hashlib,json,pickle,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,decode,infer,blend,N,ROOT,c

SOURCE_SHA='dabe912879b70d6924f6f4306db38c86207fccf76ff7216731d416889937776e'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_representation(actions):
    coarse=c.resampled(actions,9)
    return np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),coarse[:,j]) for j in range(3)],1)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',default='v60_metric_routes');parser.add_argument('--seed',type=int,default=6011);args=parser.parse_args()
    assert args.family in ['v60_metric_routes','v63_full_decoder_routes']
    torch.set_num_threads(3);device=torch.device('cpu');root=ROOT/'.cache/v57_portable'
    report=json.loads((ROOT/f'reports/{args.family}_seed{args.seed}.json').read_text())
    assert report['export_supported'] and report['gain']>0 and report['ci95'][0]>0
    assert report['tuning'][[0.,.25,.5,1.].index(report['weight'])]>report['tuning'][0]
    source=ROOT/'submission_v54_highres_vehicle_experimental.zip';assert sha(source)==SOURCE_SHA
    output=ROOT/f'submission_{args.family}_experimental.zip';assert not output.exists(),'Existing submission preserved.'
    saved=torch.load(ROOT/f'.cache/{args.family}_seed{args.seed}.pt',map_location='cpu',weights_only=False)
    original=torch.load(ROOT/'.cache/v21_grounded_energy.pt',map_location='cpu',weights_only=False)
    assert np.array_equal(saved['mean'],original['mean']) and np.array_equal(saved['scale'],original['scale'])
    net=MixtureRoutes(len(saved['mean']));net.load_state_dict(saved['best_state']);net.eval()
    records=json.loads((root/'records.json').read_text());public=records['public'];n_public=len(public)
    # Replay the same complete-policy geometry used for measurement on CPU.
    with np.load(root/'utility.npz') as z:public_query=z['query'][-n_public:]
    with (ROOT/'.cache/v25_matched_decoding.pkl').open('rb') as f:base=pickle.load(f)['base']
    encoded=encode(np.stack([source_representation(a) for a in base]),np.array([len(a) for a in base]))
    values,logits=infer(net,torch.tensor(public_query),torch.tensor(encoded));choice=logits.argmax(1);paths,counts=decode(values[np.arange(n_public),choice])
    with np.load(ROOT/f'.cache/{args.family}_public_seed{args.seed}.npz') as z:
        assert np.array_equal(counts,z['counts']) and np.array_equal(choice,z['choice'])
        replay=float(np.max(abs(paths-z['paths'])));assert replay<1e-4,replay
    with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
    old={e['episode_id']:e['actions'] for e in payload['episodes']}
    records=json.loads((root/'test_records.json').read_text());ids=[r['id'] for r in records['rows']];updates=set(records['update_ids']);assert len(updates)==8488 and len(ids)==8664
    with np.load(root/'test_utility.npz') as z:query=z['query']
    anchors=[old[rid] for rid in ids];encoded=encode(np.stack([source_representation(a) for a in anchors]),np.array([len(a) for a in anchors]))
    values,logits=infer(net,torch.tensor(query),torch.tensor(encoded));choice=logits.argmax(1);paths,counts=decode(values[np.arange(len(ids)),choice])
    updated={rid:blend(a,p,int(n),report['weight']).tolist() for rid,a,p,n in zip(ids,anchors,paths,counts) if rid in updates}
    changed=0
    for e in payload['episodes']:
        rid=e['episode_id']
        if rid in updated:e['actions']=updated[rid];changed+=int(e['actions']!=old[rid])
        else:assert e['actions']==old[rid]
        a=np.asarray(e['actions']);assert a.ndim==2 and a.shape[1]==3 and 1<=len(a)<=64 and np.isfinite(a).all()
        assert np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
    assert len(old)==len(payload['episodes'])==15303 and set(old)=={f'LCVN_test_{i:05d}' for i in range(1,15304)}
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:z.writestr('test.json',json.dumps(payload,separators=(',',':'),allow_nan=False))
    with zipfile.ZipFile(output) as z:assert z.namelist()==['test.json'] and z.testzip() is None
    assert sha(source)==SOURCE_SHA
    evidence=dict(source=source.name,source_sha256=SOURCE_SHA,source_live=54.262228,output_sha256=sha(output),measurement=report,walking_updated=changed,vehicle_preserved=6815,public_prediction_replay_max_error=replay,hidden_score=None,scope='All-training-data continuous 17-waypoint mixture routes optimized against route-score risk. Positive paired walking audit gain; public audit reused and common-parent validation. Actual V54 vehicle predictions preserved. No guaranteed live gain, 60+ score or top-five rank.')
    c.atomic_json(output.with_suffix('.evidence.json'),evidence);print(json.dumps(evidence,indent=2),flush=True)

if __name__=='__main__':main()
