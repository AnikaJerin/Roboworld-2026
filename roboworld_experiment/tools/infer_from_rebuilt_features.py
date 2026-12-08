"""Run a new experimental pipeline without previous test prediction archives.

Prepared features must be built from the official test ZIP. The walking model is
newly trained; this does not reproduce the original competition-time weights.
"""
import hashlib,io,json,pickle,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.probe_vehicle_visual_kernel import ROOT,c
from tools.probe_v58_multimodal_routes import MixtureRoutes,encode,decode,infer,blend
from tools.export_v60_metric_routes import source_representation
from tools.probe_v94_adaptive_posterior import query_options
from tools.probe_v95_weighted_extent import radius,scale_route
from tools.probe_v96_weighted_bend import endpoint_angle,wrap,bend
from tools.probe_v98_cumulative_reference_features import predict,apply
from tools.export_v93_cumulative_improved import query_context,query_geometry
from tools.probe_v109_vehicle_action_critic import add_geometry,decide
from tools.probe_v106_expanded_walking_critic import VARIANTS,transform_action
from tools.probe_v110_depth_vehicle import augment
from tools.extract_v110_depth_features import folder

def load(path):
    with path.open('rb') as f:return pickle.load(f)

def main():
    torch.set_num_threads(3)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        rows=[]
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl':rows.append({'id':p.parent.name,'instruction':c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()})
    rows.sort(key=lambda r:r['id']);ids=[r['id'] for r in rows];assert len(ids)==15303;byid={r['id']:r for r in rows}
    with np.load(ROOT/'.cache/test_navigation_inputs.npz') as z:
        assert z['ids'].tolist()==ids;nav=z['navigation'][z['indices']].astype('f4');language=z['language'].astype('f4');lexical=z['lexical'].astype('f4')
    with np.load(ROOT/'.cache/omnivla_test_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==ids;ground=z['features'].astype('f4')
    walking_model=torch.load(ROOT/'checkpoints/walking_replacement/model.pt',map_location='cpu',weights_only=False);net=MixtureRoutes(len(walking_model['mean']));net.load_state_dict(walking_model['best_state']);net.eval();stage=load(ROOT/'.cache/v15_vehicle_fidelity.pkl')
    value=[];logits=[]
    for begin in range(0,len(ids),512):
        end=min(begin+512,len(ids));raw=np.c_[nav[begin:end],language[begin:end],lexical[begin:end],ground[begin:end]];x=np.clip((raw-walking_model['mean'])/walking_model['scale'],-8,8).astype('f4');base,_=c.predict_calibration_v2(stage['bundle'],rows[begin:end],stage['configs']);source=encode(np.stack([source_representation(a) for a in base]),np.asarray([len(a) for a in base]));v,l=infer(net,torch.tensor(x),torch.tensor(source));value.append(v);logits.append(l)
    value=np.concatenate(value);logits=np.concatenate(logits);p,n=decode(value[np.arange(len(ids)),logits.argmax(1)]);walking={rid:c.decode(a,int(k)).tolist() for rid,a,k in zip(ids,p,n)}
    with np.load(ROOT/'.cache/test_walking_ids.npz') as z:initial=set(z['ids'].tolist())
    with np.load(ROOT/'.cache/v38_test_routing.npz') as z:routing=dict(zip(z['ids'].tolist(),z['probability']))
    walking_ids={r for r in initial if routing[r]<.99};vehicle_ids=sorted(set(ids)-walking_ids);assert len(walking_ids)==8488 and len(vehicle_ids)==6815
    vehicle_anchor=json.loads((ROOT/'roboworld/vehicle_anchor.json').read_text());assert set(vehicle_anchor)==set(vehicle_ids)
    refs=c.records_from_metadata(ROOT/'.cache/metadata/validation_unseen.pt','validation_unseen');truth=np.stack([c.resampled(r['actions'],9) for r in refs]);reference_actions=[r['actions'] for r in refs]
    visual=load(ROOT/'.cache/v54_highres_vehicle.pkl');ref=visual['old'];controller=load(ROOT/'checkpoints/confirmed_v93/full_models.pkl');increment=load(ROOT/'checkpoints/candidate_v104/vehicle_models.pkl');critic=load(ROOT/'checkpoints/retained_v109/full_model.pkl');depth_model=load(ROOT/'checkpoints/retained_v110/full_bend.pkl')
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_test.npz') as z:hashes=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()));high=dict(zip(z['hashes'].tolist(),z['vectors']))
    feature_folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256((ROOT/'.cache/vehicle_visual_kernel_auto.pkl').read_bytes()).hexdigest();depth_folder=folder(504,camera=True);critic_strength=json.loads((ROOT/'reports/v109_vehicle_action_critic.json').read_text())['strength'];depth_stage=next(s for s in json.loads((ROOT/'reports/v110_depth_vehicle.json').read_text())['stages'] if s['accepted']);updates={}
    for begin in range(0,len(vehicle_ids),128):
        group=vehicle_ids[begin:begin+128];qt=stage['vectorizer'].transform(byid[r]['instruction'] for r in group);pictures=np.stack([np.load(feature_folder/(hashes[r]+'.npy'),allow_pickle=False) for r in group]);hi=np.stack([high[hashes[r]] for r in group]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True));kernel=(qt@ref['text_reference'].T).toarray()+16*(pictures@ref['picture_reference'].T).astype('f8')+4*(hi@visual['highres_reference'].T).astype('f8');base=[np.asarray(vehicle_anchor[r]) for r in group]
        candidates,confidence=query_options(base,kernel,np.arange(len(refs)),reference_actions,truth,[byid[r]['instruction'] for r in group]);context=query_context(kernel,controller['representation']);gate=controller['controller'];pred=gate['model'].predict(controller['scale'].transform(np.c_[confidence,context]));choice=pred.argmax(1);choice=np.where(pred[np.arange(len(group)),choice]>gate['threshold'],choice,1);old=candidates[1];selected=[candidates[int(k)][i] for i,k in enumerate(choice)];actions=[aa if aa.shape==bb.shape and np.allclose(aa,bb,rtol=0,atol=1e-10) else blend(aa,c.resampled(bb,33),len(bb),.5) for aa,bb in zip(old,selected)];geo=query_geometry(context,base);target_radius=np.array([radius(a) for a in base])*np.exp(controller['regressors']['extent'].predict(geo).clip(-.5,.5));actions=[scale_route(a,np.exp(np.clip(.5*np.log(r/radius(a)),-.3,.3))) for a,r in zip(actions,target_radius)];target_angle=np.array([endpoint_angle(a) for a in base])+controller['regressors']['bend'].predict(geo).clip(-.25,.25);actions=[bend(a,float(np.clip(.5*wrap(phi-endpoint_angle(a)),-.15,.15))) for a,phi in zip(actions,target_angle)]
        x=np.c_[query_geometry(query_context(kernel,increment['representation']),base),confidence,increment['svd'].transform(qt)].astype('f4')
        for s in increment['models']:
            pp=predict(s['model'],x);actions=[apply(s['kind'],a,b,q,s['strength']) for a,b,q in zip(actions,base,pp)]
        choices=decide(critic,add_geometry(x,base));actions=[a if k==0 else blend(a,c.resampled(transform_action(b,VARIANTS[int(k)]),33),len(transform_action(b,VARIANTS[int(k)])),critic_strength) for a,b,k in zip(actions,base,choices)]
        depth=np.stack([np.load(depth_folder/(hashes[r]+'.npz'))['vector'] for r in group]);depth_x=augment(x,base,depth) if depth_model['source']=='depth' else x[:,:154];predicted=predict(depth_model,depth_x)[:,0];actions=[bend(a,float(np.clip(depth_stage['strength']*wrap(endpoint_angle(b)+float(np.clip(q,-.25,.25))-endpoint_angle(a)),-.15,.15))) for a,b,q in zip(actions,base,predicted)];updates.update((rid,a.tolist()) for rid,a in zip(group,actions))
        if begin%1024==0:print('Full vehicle inference',begin,'/',len(vehicle_ids),flush=True)
    episodes=[{'episode_id':rid,'actions':walking[rid] if rid in walking_ids else updates[rid]} for rid in ids]
    output=ROOT/'roboworld/full_input_experiment.json';output.write_text(json.dumps({'split':'test','episodes':episodes},separators=(',',':'),allow_nan=False));print('Experimental input-based predictions:',output,flush=True)

if __name__=='__main__':main()
