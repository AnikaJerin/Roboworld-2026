"""Prepare incremental vehicle predictions on top of confirmed V93."""
import hashlib,io,json,pickle,time,zipfile
from pathlib import Path
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE
from tools.probe_v89_nested_metric_vehicle import Experiment
from tools.probe_v94_adaptive_posterior import query_options
from tools.probe_v98_cumulative_reference_features import feature_fit,fit_stage,predict,apply,load
from tools.export_v93_cumulative_improved import query_context,query_geometry
from tools.probe_vehicle_visual_kernel import c


def main():
    torch.set_num_threads(2);start=time.monotonic();stage_data=json.loads((ROOT/'reports/recorded_incremental_stages.json').read_text());stages=[s for s in stage_data['stages'] if s['accepted']];assert stages
    source=ROOT/'submission_v93_cumulative_improved.zip';sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='5eb78b54220972afe1f36797b627898684d7bd09f3a6d15ae1cbc325e0bbaa2b'
    with zipfile.ZipFile(source) as z:old={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    with zipfile.ZipFile(ROOT/'submission_v85_cumulative_best_experimental.zip') as z:anchors={e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    walking=set(json.loads((ROOT/'.cache/v57_portable/test_records.json').read_text())['update_ids']);ids=sorted(set(old)-walking);assert len(ids)==6815
    protected=ROOT/'checkpoints/candidate_v104';protected.mkdir(exist_ok=True);modelpath=protected/'vehicle_models.pkl';exp=Experiment()
    if modelpath.exists():full=load(modelpath)
    else:
        rep=load(ROOT/'checkpoints/confirmed_v93/full_models.pkl')['representation'];fit=np.arange(len(exp.rows));base=exp.nested_teachers(fit);x,svd=feature_fit(exp,fit,base,rep);models=[]
        for stage in stages:
            model=fit_stage(stage['kind'],x,base,[r['actions'] for r in exp.rows],exp.hashes)
            models.append(dict(kind=stage['kind'],strength=stage['strength'],model=model));print('Full incremental vehicle fit',stage['kind'],model['quality'],flush=True)
        full=dict(models=models,svd=svd,representation=rep,stages=stages)
        with modelpath.open('wb') as f:pickle.dump(full,f)
    del exp.kernel
    source_model=load(ROOT/'.cache/v54_highres_vehicle.pkl');reference=source_model['old'];text=reference['text_reference'];photo=reference['picture_reference'];high=source_model['highres_reference']
    with np.load(ROOT/'.cache/v53_highres_base_vehicle_test.npz') as z:hashes=dict(zip(z['ids'].tolist(),z['row_hashes'].tolist()));vectors=dict(zip(z['hashes'].tolist(),z['vectors']))
    instructions={};wanted=set(ids)
    with zipfile.ZipFile(ROOT/'.cache/worldnav_test.zip') as z:
        for name in z.namelist():
            p=Path(name)
            if p.name=='traj_data.pkl' and p.parent.name in wanted:instructions[p.parent.name]=c.RestrictedNumpy(io.BytesIO(z.read(name))).load()['instruction'].strip()
    assert set(instructions)==wanted
    folder=ROOT/'.cache/navigation_vehicle_test_unpadded'/hashlib.sha256((ROOT/'.cache/vehicle_visual_kernel_auto.pkl').read_bytes()).hexdigest();modelsha=hashlib.sha256(modelpath.read_bytes()).hexdigest();cache=CACHE/'v104_vehicle_test';cache.mkdir(exist_ok=True);updates={}
    for begin in range(0,len(ids),128):
        group=ids[begin:begin+128];path=cache/f'{begin:06d}.json'
        if path.exists():part=json.loads(path.read_text());assert part['source']==sha and part['model']==modelsha and part['ids']==group
        else:
            qt=exp.stage1['vectorizer'].transform(instructions[rid] for rid in group);picture=np.stack([np.load(folder/(hashes[rid]+'.npy'),allow_pickle=False) for rid in group]);hi=np.stack([vectors[hashes[rid]] for rid in group]).astype('f4');hi/=np.maximum(1e-8,np.linalg.norm(hi,axis=1,keepdims=True))
            kernel=(qt@text.T).toarray()+16*(picture@photo.T).astype('f8')+4*(hi@high.T).astype('f8');base=[np.asarray(anchors[rid]) for rid in group]
            _,confidence=query_options(base,kernel,np.arange(len(exp.rows)),[r['actions'] for r in exp.rows],exp.truth,[instructions[rid] for rid in group]);context=query_context(kernel,full['representation']);x=np.c_[query_geometry(context,base),confidence,full['svd'].transform(qt)].astype('f4')
            actions=[np.asarray(old[rid]) for rid in group]
            for stage in full['models']:
                predictions=predict(stage['model'],x);actions=[apply(stage['kind'],a,b,p,stage['strength']) for a,b,p in zip(actions,base,predictions)]
            part=dict(source=sha,model=modelsha,ids=group,actions=[a.tolist() for a in actions]);temp=path.with_suffix('.upload');temp.write_text(json.dumps(part,separators=(',',':'),allow_nan=False));temp.replace(path)
        updates.update(zip(part['ids'],part['actions']))
        if begin%1024==0:print('Incremental vehicle export',begin,'/',len(ids),'seconds',round(time.monotonic()-start),flush=True)
    for a in updates.values():
        a=np.asarray(a);assert 1<=len(a)<=64 and a.shape[1]==3 and np.isfinite(a).all() and np.linalg.norm(a[:,:2],axis=1).max()<=2.45+1e-9 and abs(a[:,2]).max()<=np.pi+1e-9
    result=dict(source=source.name,source_sha256=sha,model_sha256=modelsha,updates=updates,stages=stages,hidden_gain=None)
    temp=CACHE/'v104_vehicle_updates.upload';temp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));temp.replace(CACHE/'v104_vehicle_updates.json')
    print('Incremental vehicle updates ready',len(updates),'seconds',round(time.monotonic()-start),flush=True)

if __name__=='__main__':main()
