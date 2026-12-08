"""Export an accepted expanded walking critic while preserving confirmed V93."""
import hashlib,json,pickle,zipfile
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,load
from tools.probe_v105_full_walking_critic import Critic
from tools.probe_v106_expanded_walking_critic import candidates,VARIANTS,transform_action
from tools.probe_v58_multimodal_routes import MixtureRoutes,D,decode,blend
from tools.probe_vehicle_visual_kernel import c


def main():
    torch.set_num_threads(2);report=json.loads((ROOT/'reports/v106_expanded_walking_critic.json').read_text());assert report['accepted']
    source=ROOT/'submission_v93_cumulative_improved.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='5eb78b54220972afe1f36797b627898684d7bd09f3a6d15ae1cbc325e0bbaa2b'
    with zipfile.ZipFile(source) as z:old={r['episode_id']:r['actions'] for r in json.loads(z.read('test.json'))['episodes']}
    data=load('test');ids=data['ids'];updates=set(data['updates']);assert len(updates)==8488
    checkpoint=torch.load(ROOT/'.cache/v106_expanded_walking_critic.pt',map_location='cpu',weights_only=False);net=Critic();net.load_state_dict(checkpoint['state']);net.eval();saved=torch.load(ROOT/'checkpoints/confirmed_v70/model.pt',map_location='cpu',weights_only=False);actor=MixtureRoutes(len(saved['mean']));actor.load_state_dict(saved['best_state']);actor.eval()
    with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};slots=z['indices'][[lookup[rid] for rid in ids]];pictures=z['dino'].reshape(-1,4,4,384)
    result={};variant_counts=np.zeros(len(VARIANTS),dtype=int);max_replay=0.
    with torch.no_grad():
        for begin in range(0,len(ids),256):
            end=min(begin+256,len(ids));group=ids[begin:end];x=torch.tensor(data['query'][begin:end]);s=torch.tensor(data['source'][begin:end]);h=actor.net(torch.cat([actor.query(x),s],1));values=s[:,None]+2*actor.route(h).reshape(-1,6,D).tanh();logits=actor.prob(h);mode=logits.argmax(1).numpy();assert np.array_equal(mode,data['logits'][begin:end].argmax(1))
            grid=np.asarray(pictures[slots[begin:end]],dtype='f4');vision=np.c_[grid.mean((1,2)),grid[:,:,:2].mean((1,2))-grid[:,:,2:].mean((1,2)),grid[:,:2].mean((1,2))-grid[:,2:].mean((1,2))]
            features=np.c_[h.numpy(),vision].astype('f2').astype('f4');features=np.clip((features-checkpoint['mean'])/checkpoint['scale'],-8,8)
            base=values.numpy().astype('f2').astype('f4')[np.arange(len(group)),mode];p,n=decode(base);paths=candidates(p,n).astype('f2').astype('f4');prior=np.full(paths.shape[:2],-1.,dtype='f4');prior[:,0]=0.
            scores=net(torch.tensor(features),torch.tensor(paths),torch.tensor(prior)).numpy();choice=scores.argmax(1);choice=np.where(scores[np.arange(len(group)),choice]-scores[:,0]>checkpoint['margin'],choice,0)
            for local,(rid,k) in enumerate(zip(group,choice)):
                if rid not in updates:continue
                original=np.asarray(old[rid]);cached=data['actions'][begin+local][int(mode[local])];assert original.shape==cached.shape
                error=float(np.max(abs(original-cached)));max_replay=max(max_replay,error);assert error<1e-7,error
                proposal=transform_action(original,VARIANTS[int(k)]);a=original if k==0 else blend(original,c.resampled(proposal,33),len(proposal),report['weight']);result[rid]=a.tolist();variant_counts[int(k)]+=1
                assert 1<=len(a)<=64 and np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
            if begin%1024==0:print('Expanded walking export',begin,'/',len(ids),flush=True)
    assert set(result)==updates
    output=dict(source_sha256=sha,updates=result,report=report,variant_counts=variant_counts.tolist(),source_replay_max_error=max_replay,checkpoint_sha256=hashlib.sha256((ROOT/'.cache/v106_expanded_walking_critic.pt').read_bytes()).hexdigest())
    path=CACHE/'v106_walking_updates.json';temp=path.with_suffix('.upload');temp.write_text(json.dumps(output,separators=(',',':'),allow_nan=False));temp.replace(path);print('Expanded walking updates ready',len(result),variant_counts.tolist(),flush=True)

if __name__=='__main__':main()
