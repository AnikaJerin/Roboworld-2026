"""Meaningful local checks of V86 gradients, fine-route replay and export recovery."""
import json,tempfile,zipfile,copy,contextlib,io
from pathlib import Path
import numpy as np
import torch
from transformers import BertConfig,BertModel,Dinov2Config,Dinov2Model
from safetensors.torch import load_file
from spatialforge_v86.model import SpatialRoutes,encode_actions,decode_with_anchor,physical_points,trainable_state,restore
from spatialforge_v86 import runtime
from spatialforge_v86.risk import Routes,pack,prediction_pack
from spatialforge_v86.common import checkpoint_save,checkpoint_load,sha
from spatialforge_v86.geometry import integrate,decode as decode_points
from tools.build_v86_full_spatial import anchor_arrays,ROOT


def main():
    torch.set_num_threads(3);torch.manual_seed(8611);rng=np.random.default_rng(8611)
    actions=[np.array([[.2,0,.1]]),rng.normal(size=(64,3))*[.15,.08,.08]]
    anchor=anchor_arrays(actions);target=encode_actions(actions)
    prior=np.zeros((2,6,50),dtype='f4');prior[:,:,-2]=np.log(3.);prior[:,:,-1]=np.log(16.)
    logits=np.zeros((2,6),dtype='f4');logits[:,2]=1
    refs={k:torch.tensor(v) for k,v in pack(Routes(actions)).items()}
    vision=Dinov2Model(Dinov2Config(hidden_size=96,num_hidden_layers=2,num_attention_heads=6,intermediate_size=192,image_size=28,patch_size=14))
    text=BertModel(BertConfig(hidden_size=96,num_hidden_layers=2,num_attention_heads=6,intermediate_size=192,vocab_size=128,max_position_embeddings=512))
    model=SpatialRoutes(vision,text,width=96,layers=2,rank=4)
    batch=dict(pixels=torch.randn(2,3,28,42),input_ids=torch.randint(2,128,(2,13)),
               attention_mask=torch.ones(2,13,dtype=torch.bool),prior=torch.tensor(prior),logits=torch.tensor(logits),
               anchor=torch.tensor(anchor['anchor']),base_pose=torch.tensor(anchor['base_pose'],dtype=torch.float32),
               base_count=torch.tensor(anchor['base_count'],dtype=torch.float32),target=torch.tensor(target),reference=refs)
    model.eval()
    with torch.no_grad():paths,prob,aux=runtime.forward(model,batch)
    assert torch.equal(paths[:,2],batch['anchor']) and torch.equal(prob,batch['logits'])
    replay=decode_with_anchor(paths[:,2].numpy(),anchor['base_pose'],anchor['base_count'],anchor['anchor'])
    error=max(float(np.max(abs(a-b))) for a,b in zip(actions,replay));assert error<1e-10,error
    p=physical_points(paths[:,2]);counts=torch.tensor(anchor['base_count'],dtype=torch.float32)
    predicted=prediction_pack(p,counts,base_pose=batch['base_pose'],base_count=counts,base_coarse=physical_points(batch['anchor']))
    maximum=0.
    for i,a in enumerate(replay):
        actual=integrate(a);maximum=max(maximum,float(np.max(abs(predicted['xy'][i,:len(actual)].detach().numpy()-actual[:,:2]))))
    assert maximum<1e-5,maximum
    model.train();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    for _ in range(2):
        optimizer.zero_grad();loss=runtime.loss_on_batch(model,batch,.5,runtime.DEFAULTS)
        loss.backward();g=runtime.gradients(model);assert all(np.isfinite(v) and v>0 for v in g.values()),g
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    state=trainable_state(model);model.eval()
    with torch.no_grad():expected=runtime.forward(model,batch)[0].clone()
    for p in model.parameters():
        if p.requires_grad:p.data.add_(.001)
    restore(model,state)
    with torch.no_grad():assert torch.equal(expected,runtime.forward(model,batch)[0])
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'last.pt';checkpoint_save(path,dict(value=1));checkpoint_save(path,dict(value=2))
        path.write_bytes(b'');assert checkpoint_load(path)['value']==1
    # Execute the actual full-epoch loop and resume it from an optimizer boundary.
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'root';run1=Path(temp)/'uninterrupted';run2=Path(temp)/'resumed'
        root.mkdir();(root/'images').mkdir();run1.mkdir();run2.mkdir()
        from PIL import Image
        Image.new('RGB',(42,28),(80,120,150)).save(root/'images/a.jpg')
        rows=[dict(id=f'qa{i}',instruction=f'walk forward {i}',image_sha='a' if i<2 else f'h{i}') for i in range(6)]
        # A separate held image is mandatory, even in this small workflow test.
        for i in range(2,6):Image.new('RGB',(42,28),(70+i,110,130)).save(root/f'images/h{i}.jpg')
        examples=[np.array([[.15,0,.03],[.15,.01,.02]]) for _ in rows]
        aa=anchor_arrays(examples);pp=np.repeat(prior[:1],6,axis=0);ll=np.repeat(logits[:1],6,axis=0)
        np.savez_compressed(root/'development.npz',prior=pp,logits=ll,target=encode_actions(examples),**aa)
        np.savez_compressed(root/'reference.npz',**pack(Routes(examples)))
        info=dict(rows=rows,ntrain=3,fit=[0,1],held=[2],held_baseline_score=-1.,
                  training_references=[a.tolist() for a in examples[:3]],
                  public_incumbent=[[[3.,0.,0.]] for _ in range(3)],
                  public_references=[a.tolist() for a in examples[3:]],
                  public=[dict(group=f'public{i}') for i in range(3)],tune=[True,True,False],audit=[False,False,True])
        (root/'records.json').write_text(json.dumps(info))
        class FakeTokenizer:
            def __call__(self,texts,**kwargs):return {'input_ids':[[2,3,4,5] for _ in texts]}
        cfg={**runtime.DEFAULTS,'epochs':1,'initial_microbatch':1,'effective_batch':1,'checkpoint_every':1,'ema':.5}
        initial_model=copy.deepcopy(model);initial_state=trainable_state(initial_model)
        snapshots=[];save_function=runtime.checkpoint_save;old_loader=runtime.loader;old_scores=runtime.exact_scores
        def save_capture(path,value):
            if Path(path).name=='last.pt' and value.get('cursor')==1:snapshots.append(copy.deepcopy(value))
            save_function(path,value)
        def serial_loader(dataset,batch_size,workers=2,seed=8611):return old_loader(dataset,batch_size,workers=0,seed=seed)
        runtime.checkpoint_save=save_capture;runtime.loader=serial_loader
        runtime.exact_scores=lambda a,r:np.array([runtime.score_task(pair) for pair in zip(a,r)])
        try:
            trained,tokenizer,micro,training=runtime.train(root,run1,cfg,copy.deepcopy(initial_model),FakeTokenizer(),device='cpu',allow_cpu_for_qa=True)
            assert snapshots and len(training['history'])==1
            expected_checkpoint=checkpoint_load(run1/'last.pt')
            save_function(run2/'last.pt',snapshots[0])
            # A completed run's selected checkpoint is still retained on restart.
            (run2/'best.pt').write_bytes((run1/'best.pt').read_bytes())
            resumed,_,_,_=runtime.train(root,run2,cfg,copy.deepcopy(initial_model),FakeTokenizer(),device='cpu',allow_cpu_for_qa=True)
            got=checkpoint_load(run2/'last.pt')
            assert all(torch.equal(value,got['trainable'][name]) for name,value in expected_checkpoint['trainable'].items())
            assert all(torch.equal(value,got['ema'][name]) for name,value in expected_checkpoint['ema'].items())
            validation=runtime.validate(root,run1,cfg,trained,tokenizer,micro)
            assert validation['passed'] and validation['alpha']==1.
        finally:runtime.checkpoint_save=save_function;runtime.loader=old_loader;runtime.exact_scores=old_scores
    # Exercise actual pretrained encoder adapter wiring, not only tiny random configs.
    vision=Dinov2Model.from_pretrained('facebook/dinov2-base',revision='f9e44c814b77203eaa57a6bdbbd535f21ede1415',
                                      local_files_only=True,cache_dir=str(ROOT/'.cache/model_weights/dinov2-base'))
    config=BertConfig.from_json_file(str(ROOT/'spatialforge_v16/assets/language_config.json'));config._attn_implementation='eager'
    text=BertModel(config);loaded=text.load_state_dict(load_file(str(ROOT/'spatialforge_v16/assets/language.safetensors')),strict=False)
    assert not [k for k in loaded.missing_keys if not k.startswith('pooler')]
    real=SpatialRoutes(vision,text,width=96,layers=1,rank=4)
    actual=dict(batch,pixels=torch.randn(2,3,70,112))
    real.train();loss=runtime.loss_on_batch(real,actual,.5,runtime.DEFAULTS);loss.backward()
    real_grad=runtime.gradients(real);assert all(np.isfinite(v) and v>0 for v in real_grad.values()),real_grad
    # Export all 15303 real IDs with deterministic mock predictions; verify the
    # production merge, vehicle preservation, baseline fallback and cache resume.
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'root';persist=Path(temp)/'run';root.mkdir();persist.mkdir()
        source=ROOT/'submission_v85_cumulative_best_experimental.zip'
        (root/'incumbent_v85.zip').write_bytes(source.read_bytes());(root/'manifest.json').write_text('{}')
        original_hash=sha(root/'incumbent_v85.zip')
        with zipfile.ZipFile(source) as z:payload=json.loads(z.read('test.json'))
        original={e['episode_id']:e['actions'] for e in payload['episodes']}
        walking=json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']
        info=dict(test=[dict(id=rid) for rid in walking],walking_update_ids=walking)
        (root/'records.json').write_text(json.dumps(info));torch.save(dict(test=True),persist/'best.pt')
        fallback=runtime.export(root,persist,{},None,None,1,dict(passed=False))
        assert sha(fallback)==original_hash
        old_dataset,old_predict=runtime.NavigationData,runtime.predict
        class FakeData:
            def __init__(self,root,section,tokenizer,indices):self.indices=indices
        calls=[]
        def fake_predict(model,dataset,batch_size):
            calls.append(len(dataset.indices));result=[]
            for i in dataset.indices:
                a=np.array(original[walking[int(i)]],float);a[:,:2]*=1.001;result.append(a)
            return result
        runtime.NavigationData=FakeData;runtime.predict=fake_predict
        report=dict(passed=True,alpha=1.)
        try:
            with contextlib.redirect_stdout(io.StringIO()):output=runtime.export(root,persist,{},None,None,1,report)
            assert sum(calls)==8488
            with zipfile.ZipFile(output) as z:
                assert z.namelist()==['test.json'] and z.testzip() is None
                new=json.loads(z.read('test.json'))
            changed=sum(e['actions']!=original[e['episode_id']] for e in new['episodes'])
            assert changed==8488 and len(new['episodes'])==15303
            assert all(e['actions']==original[e['episode_id']] for e in new['episodes'] if e['episode_id'] not in set(walking))
            calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):runtime.export(root,persist,{},None,None,1,report)
            assert not calls
            # A damaged cached block must be recomputed, rather than reused.
            block=next((persist/'test_predictions').rglob('000000.json'));block.write_text('{broken')
            calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):runtime.export(root,persist,{},None,None,1,report)
            assert calls==[128]
            assert sha(root/'incumbent_v85.zip')==original_hash
        finally:runtime.NavigationData=old_dataset;runtime.predict=old_predict
    result=dict(passed=True,zero_update_action_error=error,differentiable_decoder_xy_error=maximum,
                tiny_dual_encoder_gradients=g,real_pretrained_base_minilm_gradients=real_grad,
                trainable_restore_exact=True,previous_checkpoint_recovery=True,
                actual_full_epoch_cpu_workflow_tested=True,optimizer_boundary_resume_bit_exact=True,
                exact_public_validation_workflow_tested=True,
                complete_15303_id_export=True,vehicle_6815_preserved=True,
                prediction_cache_reused=True,corrupt_prediction_chunk_recomputed=True,
                cuda_tested=False,dinov2_large_bge_t4_execution_tested=False)
    (ROOT/'reports/v86_local_qa.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
