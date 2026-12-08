"""Exercise the new causal route model on actual released temporal records."""
import ast,io,json,tarfile,tempfile,zipfile
from pathlib import Path
import numpy as np
import torch
from spatialforge_v18.model import Navigator,transform
from spatialforge_v18.data import compact,pack_latents
from spatialforge_v18 import data as ingestion
from spatialforge_v14 import fresh_routes as c

ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(2);torch.manual_seed(19)
    metadata=c.load_metadata('/tmp/training.pt');rows=c.records_from_metadata('/tmp/training.pt','training')
    by_name={f'training/{s}_{rid}_latent.pt':i for i,(s,rid) in enumerate(zip(metadata['scene'],metadata['trajectory_id']))}
    examples=[];groups=set()
    with tarfile.open('/tmp/worldnav-latent-head.tar') as archive:
        for member in archive:
            if not member.isfile() or member.name not in by_name:continue
            if member.offset_data+member.size>2*1024**2:break
            row=rows[by_name[member.name]]
            if row['group'] in groups:continue
            value=compact(torch.load(io.BytesIO(archive.extractfile(member).read()),map_location='cpu',weights_only=True))
            assert len(value)==len(row['actions'])+1
            examples.append((row,value));groups.add(row['group'])
            if len(examples)==3:break
    assert len(examples)>=2
    with np.load('/tmp/spatialforge-dino-grid4-train.npz') as d:
        lookup=dict(zip(d['ids'],d['indices']));vision=np.stack([d['vectors'][lookup[r['id']]].reshape(16,384) for r,_ in examples])
    n=np.array([len(r['actions']) for r,_ in examples]);a=np.zeros((len(n),64,3),dtype='f4')
    for i,(row,_) in enumerate(examples):a[i,:n[i]]=row['actions']
    z=np.stack([pack_latents(v,int(count)) for (_,v),count in zip(examples,n)])
    mean=z.mean((0,1));std=z.std((0,1)).clip(.1);z=(z-mean)/std
    # The encoder-independent smoke uses fixed contextual tensors; it does not measure a route score.
    language=torch.randn(len(n),16,384)
    tensors=[torch.tensor(vision),language,torch.tensor(a),torch.tensor(n),torch.tensor(z)]
    centers=transform(torch.tensor(np.concatenate([r['actions'] for r,_ in examples]),dtype=torch.float32))[::2]
    model=Navigator(centers,width=32);optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    losses=[]
    for step in range(24):
        model.train();optimizer.zero_grad();loss=model.loss(*tensors,pretrain=step<8,feedback=0)
        assert torch.isfinite(loss);loss.backward()
        for name in ['visual','language','cell','future','token']:
            assert any(p.grad is not None and p.grad.abs().sum()>0 and torch.isfinite(p.grad).all() for p in getattr(model,name).parameters()),name
        torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
    assert losses[-1]<losses[8],losses
    model.eval();prediction=model.generate(*tensors[:2])
    for acts in prediction:
        v=np.array(acts);assert 1<=len(v)<=64 and v.shape[1]==3 and np.isfinite(v).all()
        assert np.linalg.norm(v[:,:2],axis=1).max()<=2.450001 and abs(v[:,2]).max()<=np.pi+1e-6
    # Exact update continuation: model, optimizer and RNG restored, including attention dropout.
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'checkpoint.pt'
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state()),path)
        model.train();optimizer.zero_grad();first=model.loss(*tensors,feedback=.2);first.backward();optimizer.step()
        expected={k:v.detach().clone() for k,v in model.state_dict().items()}
        other=Navigator(centers,width=32);opt=torch.optim.AdamW(other.parameters(),lr=.002)
        ck=torch.load(path,weights_only=True);other.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'])
        other.train();opt.zero_grad();second=other.loss(*tensors,feedback=.2);second.backward();opt.step()
        assert first.detach().equal(second.detach())
        assert all(expected[k].equal(v) for k,v in other.state_dict().items())
    # Explicit STOP must terminate after one action, never before the required first action.
    with torch.no_grad():model.token.weight.zero_();model.token.bias.fill_(-10);model.token.bias[model.stop]=10
    assert all(len(v)==1 for v in model.generate(*tensors[:2]))
    # Exercise TAR cursor resume after a committed shard, using real latent payloads.
    with tempfile.TemporaryDirectory() as temp:
        raw=io.BytesIO();scene='verification-scene';ids=[f'physical_{i}_0' for i in range(258)]
        tensor=io.BytesIO();torch.save(torch.randn(3,4,32,32),tensor)
        with tarfile.open(fileobj=raw,mode='w') as archive:
            for rid in ids:
                blob=tensor.getvalue();member=tarfile.TarInfo(f'training/{scene}_{rid}_latent.pt');member.size=len(blob)
                archive.addfile(member,io.BytesIO(blob))
        source=raw.getvalue();real_get=ingestion.requests.get;real_compact=ingestion.compact;calls=[];counter=[0]
        class Response:
            def __init__(self,start):
                self.raw=io.BytesIO(source[start:]);self.status_code=206 if start else 200
                self.headers={'Content-Range':f'bytes {start}-{len(source)-1}/{len(source)}'}
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def raise_for_status(self):pass
        def get(url,headers,**kwargs):
            start=int(headers.get('Range','bytes=0-')[6:].split('-')[0]);calls.append(start);return Response(start)
        def interrupted(value):
            counter[0]+=1
            if counter[0]==257:raise ConnectionError('simulated loss after the first committed shard')
            return real_compact(value)
        try:
            ingestion.requests.get=get;ingestion.compact=interrupted
            md=dict(scene=[scene]*len(ids),trajectory_id=ids)
            try:ingestion.ingest(md,temp)
            except ConnectionError:pass
            else:raise AssertionError('Interruption did not occur')
            ingestion.compact=real_compact;ingestion.ingest(md,temp)
            assert len(ingestion.load_latents(temp))==258 and calls[-1]>0
        finally:ingestion.requests.get=real_get;ingestion.compact=real_compact
    for p in (ROOT/'spatialforge_v18').glob('*.py'):ast.parse(p.read_text())
    report=dict(real_physical_routes=len(examples),initial_loss=losses[0],policy_first_loss=losses[8],final_loss=losses[-1],frame_action_alignment=True,gradient_paths=True,geometry_limits=True,exact_optimizer_rng_resume=True,explicit_stop=True,tar_commit_resume=True,scope='Functional smoke on actual released VAE sequences, training actions and initial DINO features. Fixed random language features. This is not evidence of validation or hidden-score improvement.')
    c.atomic_json(ROOT/'reports/v18_local_verification.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
