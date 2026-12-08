"""Coherent route decisions from additional released walking-domain references."""
import json,pickle,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from tools.cumulative_routes import ROOT,CACHE,load,baseline
from tools.probe_v20_domain_utility import representations
from tools.probe_v87_vehicle_posterior import policies
from tools.probe_v58_multimodal_routes import blend
from tools.probe_vehicle_visual_kernel import c,interval
from tools.probe_cumulative_selection import official

FAMILIES={'grounded':(4.,1.,2.),'visual':(8.,1.,0.),'semantic':(2.,2.,4.)}

def normalized(a):return a/np.maximum(1e-8,np.linalg.norm(a,axis=1,keepdims=True))


def reference_data():
    path=CACHE/'v103_reference.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    rows=c.records_from_metadata(ROOT/'.cache/metadata/validation_seen.pt','validation_seen')
    with np.load(ROOT/'.cache/v37_all_seen_base.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];basic=np.c_[z['navigation'].astype('f4'),z['language'].astype('f4'),z['lexical']];hashes=z['hashes']
    with np.load(ROOT/'.cache/omnivla_all_seen_grounding_inputs.npz') as z:
        assert z['ids'].tolist()==[r['id'] for r in rows];raw=np.c_[basic,z['features'].astype('f4')]
    latent,_=representations(raw,torch.device('cpu'))
    with np.load(ROOT/'.cache/v33_all_seen_dino.npz') as z:
        lookup={rid:i for i,rid in enumerate(z['ids'].tolist())};photo=z['vectors'][z['indices'][[lookup[r['id']] for r in rows]]].astype('f4')
    data=dict(rows=rows,hashes=hashes,photo=normalized(photo),language=normalized(basic[:,256:1024]),latent=latent)
    with path.open('wb') as f:pickle.dump(data,f)
    return data


def neighbors(kernel,groups,k=16):
    count=min(kernel.shape[1],128);candidate=np.argpartition(kernel,-count,axis=1)[:,-count:];scores=np.take_along_axis(kernel,candidate,axis=1);order=np.argsort(scores,axis=1)[:,::-1];candidate=np.take_along_axis(candidate,order,axis=1);result=[]
    for row in candidate:
        seen=set();selected=[]
        for j in row:
            if groups[j] in seen:continue
            seen.add(groups[j]);selected.append(j)
            if len(selected)==k:break
        assert len(selected)==k;result.append(selected)
    result=np.asarray(result);return result,np.take_along_axis(kernel,result,axis=1)


def main():
    torch.set_num_threads(2);start=time.monotonic();data=reference_data();current=load();n=current['ntrain'];base=baseline(current)[n:];public=current['rows'][n:];rows=data['rows'];lookup={r['id']:i for i,r in enumerate(rows)};qi=np.array([lookup[r['id']] for r in public]);excluded=set(data['hashes'][qi]);qgroups={r['group'] for r in public}
    fit=np.array([i for i,r in enumerate(rows) if data['hashes'][i] not in excluded and r['group'] not in qgroups]);assert len(fit)==9261
    groups=np.array([r['group'] for r in rows])[fit];meta=[None];allpolicies=[base];refactions=[r['actions'] for r in rows]
    for family,(vw,lw,fw) in FAMILIES.items():
        kernel=vw*(data['photo'][qi]@data['photo'][fit].T)+lw*(data['language'][qi]@data['language'][fit].T)+fw*(data['latent'][qi]@data['latent'][fit].T)
        ix,scores=neighbors(kernel,groups);ix=fit[ix]
        proposed,choices=policies(base,ix,scores,refactions,temperatures=(.25,1.),exact_heading=True,candidate_neighbors=4,candidate_groups=np.array([r['group'] for r in rows]))
        for temperature,actions,choice in zip([.25,1.],proposed,choices):
            for strength in [.1,.25,.5]:
                allpolicies.append([a if int(k)==0 else blend(a,c.resampled(b,33),len(b),strength) for a,b,k in zip(base,actions,choice)]);meta.append(dict(family=family,temperature=temperature,strength=strength,switch_fraction=float(np.mean(choice!=0))))
        print('In-domain walking family prepared',family,'seconds',round(time.monotonic()-start),flush=True)
    masks=json.loads((ROOT/'spatialforge_v15/assets/validation_baseline.json').read_text());ti=np.flatnonzero(masks['tune']);ai=np.flatnonzero(masks['audit']);tuning=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for description,actions in zip(meta,allpolicies):
            tuning.append(float(np.mean(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ti],chunksize=8)))));print('In-domain walking tuning',description,tuning[-1],flush=True)
        chosen=int(np.argmax(tuning));actions=allpolicies[chosen];before=np.array(list(pool.map(official,[(base[i],public[i]['actions']) for i in ai],chunksize=8)));after=np.array(list(pool.map(official,[(actions[i],public[i]['actions']) for i in ai],chunksize=8)))
    delta=after-before;ci=interval(delta,np.array([r['group'] for r in public])[ai]);accepted=bool(chosen>0 and delta.mean()>0 and ci[0]>0)
    report=dict(baseline_walking=float(before.mean()),candidate_walking=float(after.mean()),additional_walking_gain=float(delta.mean()),ci95=ci,selected=meta[chosen],options=meta,tuning=tuning,accepted=accepted,fit_rows=len(fit),seconds=round(time.monotonic()-start),scope='9261 extra released validation-seen instructions; all evaluated public image hashes and route groups excluded. Frozen learned input representations and spatial image features retrieve 16 distinct physical routes; exact-heading expected utility selects coherent routes and extent-aligned variants. Public tuning chooses one family/strength; exact reused public audit checks it. Private inference uses only its own initial image and instruction, with a fixed released reference bank. V93 vehicle retained, hidden gain unknown.')
    (ROOT/'reports/v103_indomain_walking_posterior.json').write_text(json.dumps(report,indent=2))
    with (CACHE/'v103_indomain_walking_posterior.pkl').open('wb') as f:pickle.dump(dict(report=report,public_actions=actions if accepted else base),f)
    print(json.dumps({k:v for k,v in report.items() if k not in ['options','tuning']},indent=2),flush=True)

if __name__=='__main__':main()
