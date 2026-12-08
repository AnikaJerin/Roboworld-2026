"""Reusable V70-anchored experiment data and complete-route transformations."""
import json
import hashlib
import pickle
import zipfile
from pathlib import Path

import numpy as np
import torch

from tools.probe_vehicle_visual_kernel import ROOT,c

CACHE = ROOT / '.cache/cumulative_v70'


def prepare():
    from tools.probe_v58_multimodal_routes import MixtureRoutes,N,encode,decode,infer,inputs,blend
    from tools.export_v60_metric_routes import source_representation
    CACHE.mkdir(exist_ok=True)
    if (CACHE / 'ready.json').exists():
        return
    torch.set_num_threads(3)
    saved = torch.load(ROOT / 'checkpoints/confirmed_v70/model.pt', map_location='cpu', weights_only=False)
    net = MixtureRoutes(len(saved['mean']))
    net.load_state_dict(saved['best_state'])
    train, public, raw, hashes = inputs()
    nt = len(train)
    held = np.flatnonzero([int(h[:8], 16) % 20 == 0 for h in hashes[:nt]])
    selection = held[np.linspace(0, len(held)-1, 768).astype(int)]
    selection_hashes = {hashes[i] for i in selection}
    held = np.array([i for i in held if hashes[i] not in selection_hashes])
    ix = np.r_[held, np.arange(nt, len(raw))]
    query = np.clip((raw[ix]-saved['mean'])/saved['scale'], -8, 8).astype('f4')
    del raw
    with np.load(ROOT / '.cache/v48_transport_sources.npz') as z:
        coarse, counts = z['points'][ix], z['counts'][ix]
    points = np.stack([np.stack([np.interp(np.linspace(0,1,N),np.linspace(0,1,9),p[:,a]) for a in range(3)],1) for p in coarse])
    source = encode(points, counts)
    values, logits = infer(net, torch.tensor(query), torch.tensor(source))
    paths, counts = decode(values.reshape(-1, values.shape[-1]))
    paths = paths.reshape(len(query), 6, N, 3)
    counts = counts.reshape(len(query), 6)
    train_rows = [train[i] for i in held]
    rows = train_rows + public
    actions = [[c.decode(p, int(n)) for p,n in zip(ps, ns)] for ps,ns in zip(paths,counts)]
    # Public predictions use exactly the export anchor and complete blend decoder.
    with (ROOT / '.cache/v25_matched_decoding.pkl').open('rb') as stream:
        anchors = pickle.load(stream)['base']
    for j, anchor in enumerate(anchors):
        i = len(held)+j
        actions[i] = [blend(anchor,p,int(n),1.) for p,n in zip(paths[i],counts[i])]
    with np.load(ROOT / '.cache/v70_exact_heading_routes_public.npz') as z:
        assert np.max(abs(paths[len(held):][np.arange(len(public)), logits[len(held):].argmax(1)]-z['paths'])) < 1e-4
    data = dict(rows=rows, hashes=np.array(hashes)[ix].tolist(), query=query, paths=paths,
                counts=counts, logits=logits, actions=actions, ntrain=len(held), source=source)
    with (CACHE / 'development.pkl').open('wb') as stream:
        pickle.dump(data, stream)
    with zipfile.ZipFile(ROOT / 'submission_v54_highres_vehicle_experimental.zip') as z:
        parent = {e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    portable = ROOT / '.cache/v57_portable'
    records = json.loads((portable / 'test_records.json').read_text())
    ids = [r['id'] for r in records['rows']]
    with np.load(portable / 'test_utility.npz') as z:
        query = z['query']
    anchors = [parent[rid] for rid in ids]
    source = encode(np.stack([source_representation(a) for a in anchors]), np.array([len(a) for a in anchors]))
    values, logits = infer(net, torch.tensor(query), torch.tensor(source))
    paths, counts = decode(values.reshape(-1,values.shape[-1]))
    paths = paths.reshape(len(ids),6,N,3)
    counts = counts.reshape(len(ids),6)
    actions = [[blend(a,p,int(n),1.) for p,n in zip(ps,ns)] for a,ps,ns in zip(anchors,paths,counts)]
    with zipfile.ZipFile(ROOT / 'submission_v70_heading_experimental.zip') as z:
        incumbent = {e['episode_id']:e['actions'] for e in json.loads(z.read('test.json'))['episodes']}
    updates = set(records['update_ids'])
    error = max(float(np.max(abs(np.array(incumbent[rid])-actions[i][logits[i].argmax()]))) for i,rid in enumerate(ids) if rid in updates)
    assert error < 1e-5, error
    with (CACHE / 'test.pkl').open('wb') as stream:
        pickle.dump(dict(ids=ids, query=query, paths=paths, counts=counts, logits=logits,
                         actions=actions, updates=updates, source=source), stream)
    (CACHE / 'ready.json').write_text(json.dumps(dict(train_calibration=len(held),public=len(public),test=len(ids),incumbent_replay_error=error)))
    print((CACHE / 'ready.json').read_text(),flush=True)


def load(section='development'):
    with (CACHE / f'{section}.pkl').open('rb') as stream:
        return pickle.load(stream)


def baseline(data):
    return [a[int(i)] for a,i in zip(data['actions'],data['logits'].argmax(1))]


def calibration_fit(hashes):
    return np.array([int(hashlib.sha256(('v75-cal:'+h).encode()).hexdigest()[:8],16)%5!=0 for h in hashes])


def transform(actions, xy=1., yaw=1., count=1., tangent=0., extent_power=0., lateral=1.,forward=1.,rotation=0.,time_power=1.):
    """Change physical curve and timing, then decode in the current robot frame."""
    if (xy,yaw,count,tangent,extent_power,lateral,forward,rotation,time_power)==(1.,1.,1.,0.,0.,1.,1.,0.,1.):
        return np.asarray(actions)
    p = c.integrate(actions)
    radius = max(.1, float(np.linalg.norm(p[:,:2],axis=1).max()))
    p[:,:2] *= xy*np.clip((radius/3.)**extent_power, .7, 1.4)
    p[:,0] *= forward
    p[:,1] *= lateral
    p[:,2] *= yaw
    if rotation:
        cosine,sine=np.cos(rotation),np.sin(rotation)
        p[:,:2]=p[:,:2]@np.array([[cosine,sine],[-sine,cosine]])
        p[1:,2]+=rotation
    if tangent:
        delta = np.diff(p[:,:2],axis=0)
        direction = np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        direction = np.r_[0.,direction]
        # Preserve the initial observed frame; adjust only body/path offset.
        p[:,2] += tangent*np.arctan2(np.sin(direction-p[:,2]),np.cos(direction-p[:,2]))
    if time_power!=1.:
        progress=np.linspace(0.,1.,len(p))
        p=np.stack([np.interp(progress**time_power,progress,p[:,axis]) for axis in range(3)],axis=1)
    n = int(np.clip(round(len(actions)*count),1,64))
    return c.decode(p,n)


if __name__ == '__main__':
    prepare()
