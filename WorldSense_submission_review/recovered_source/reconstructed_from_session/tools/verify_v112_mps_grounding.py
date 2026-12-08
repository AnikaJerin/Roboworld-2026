"""Actual Metal forward/backward checks for high-resolution joint route training."""
import json,time,hashlib,sys
import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from tools.cumulative_routes import ROOT,load
from tools.probe_v58_multimodal_routes import MixtureRoutes,metric_objective,encode,Routes,pack,N
from tools.probe_v67_highres_joint_routes import HighResRoutes
from tools.prepare_v67_highres_joint_prefix import load_base


def main():
    assert torch.backends.mps.is_available();torch.set_num_threads(2);torch.manual_seed(11211);start=time.monotonic();device='mps';data=load();indices=np.array([0,max(range(len(data['rows'])),key=lambda i:len(data['rows'][i]['instruction']))]);source=ROOT/'checkpoints/confirmed_v70/model.pt';saved=torch.load(source,map_location='cpu',weights_only=False);base=MixtureRoutes(data['query'].shape[1]);base.load_state_dict(saved['best_state']);net=HighResRoutes(base).to(device)
    pixels=[]
    for i in indices:
        with Image.open(ROOT/'.cache/v86_portable/images'/(data['hashes'][i]+'.jpg')) as im:pixels.append(np.asarray(im.convert('RGB').resize((224,140),Image.Resampling.BICUBIC)))
    p=torch.tensor(np.stack(pixels),dtype=torch.float32,device=device).permute(0,3,1,2)/255;p=(p-p.new_tensor([.485,.456,.406])[None,:,None,None])/p.new_tensor([.229,.224,.225])[None,:,None,None]
    vision=load_base().requires_grad_(False).to(device)
    with torch.no_grad():
        prefix=vision.embeddings(p)
        for layer in vision.encoder.layer[:8]:
            prefix=layer(prefix);prefix=prefix[0] if isinstance(prefix,tuple) else prefix
    prefix=prefix.detach().clone();del vision;torch.mps.empty_cache()
    tokenizer=Tokenizer.from_file(str(ROOT/'spatialforge_v16/assets/tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation();words=tokenizer.encode_batch([data['rows'][i]['instruction'] for i in indices]);length=max(len(w.ids) for w in words);ids=np.zeros((len(indices),length),dtype='i8')
    for i,w in enumerate(words):ids[i,:len(w.ids)]=w.ids
    ids=torch.tensor(ids,device=device);x=torch.tensor(data['query'][indices],device=device);s=torch.tensor(data['source'][indices],device=device);actions=[data['rows'][i]['actions'] for i in indices];target=torch.tensor(encode(np.stack([__import__('tools.probe_vehicle_visual_kernel',fromlist=['c']).c.resampled(a,N) for a in actions]),np.array([len(a) for a in actions])),device=device);refs={k:torch.tensor(v,device=device,dtype=torch.float32) for k,v in pack(Routes(actions)).items()}
    net.eval()
    with torch.no_grad():
        predicted,logits=net(x,s,ids,prefix);old,oldlogits=net.base(x,s);identity_error=max(float(abs(predicted-old).max().cpu()),float(abs(logits-oldlogits).max().cpu()));assert identity_error==0.,identity_error
    params=[p for p in net.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=3e-5,weight_decay=.08,foreach=False);measurements=[]
    for step in range(3):
        net.train();torch.mps.synchronize();t=time.monotonic();predicted,logits=net(x,s,ids,prefix);loss=metric_objective(predicted,logits,target,refs,exact_heading=True);assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step();torch.mps.synchronize();grads={}
        for name in ['visual.','language.','xy_yaw.']:
            values=[p.grad.float().abs().sum() for key,p in net.named_parameters() if key.startswith(name) and p.grad is not None];grads[name]=float(torch.stack(values).sum().cpu())
        assert all(p.grad is None for p in net.base.parameters());measurements.append(dict(step=step+1,loss=float(loss.detach().cpu()),seconds=time.monotonic()-t,gradients=grads));print('MPS actual high-res training',measurements[-1],flush=True)
    assert all(measurements[-1]['gradients'][name]>0 for name in ['visual.','language.','xy_yaw.'])
    result=dict(passed=True,device=device,image_size=[224,140],vision_prefix_shape=list(prefix.shape),token_length=length,trainable_parameters=sum(p.numel() for p in params),identity_error=identity_error,measurements=measurements,allocated_gb=torch.mps.current_allocated_memory()/1e9,recommended_max_gb=torch.mps.recommended_max_memory()/1e9,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),seconds=time.monotonic()-start)
    (ROOT/'reports/v112_mps_highres_preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    if '--benchmark' in sys.argv:
        benchmark=[];scaler=torch.amp.GradScaler('mps',init_scale=128.)
        for batch in [8,16,32,64]:
            ix=torch.arange(batch,device=device)%len(x);sample_times=[]
            for iteration in range(2):
                optimizer.zero_grad(set_to_none=True);torch.mps.synchronize();t=time.monotonic()
                with torch.autocast('mps',dtype=torch.float16):predicted,logits=net(x[ix],s[ix],ids[ix],prefix[ix])
                loss=metric_objective(predicted.float(),logits.float(),target[ix],{k:v[ix] for k,v in refs.items()},exact_heading=True)
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(params,1.);scaler.step(optimizer);scaler.update();torch.mps.synchronize();sample_times.append(time.monotonic()-t)
            entry=dict(batch=batch,seconds=sample_times,examples_per_second=batch/sample_times[-1],allocated_gb=torch.mps.current_allocated_memory()/1e9,driver_gb=torch.mps.driver_allocated_memory()/1e9,scaler=float(scaler.get_scale()))
            benchmark.append(entry);print('MPS throughput benchmark',entry,flush=True)
        (ROOT/'reports/v112_mps_throughput.json').write_text(json.dumps(dict(passed=True,measurements=benchmark),indent=2))

if __name__=='__main__':main()
