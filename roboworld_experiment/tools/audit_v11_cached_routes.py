"""Measure inexpensive route corrections on existing v11 caches; never trains/exports."""
import ast
import hashlib
import io
import json
import math
import pickle
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'SpatialForge_v11_fresh'
POINTS = 33


def definitions(path, names):
    source = path.read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(source, node), globals())


for cell in json.loads((ROOT/'notebooks/SpatialForge_v11_FreshDrive_Navigation.ipynb').read_text())['cells']:
    source = ''.join(cell.get('source', []))
    if cell['cell_type'] != 'code' or source.startswith('%'):
        continue
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in {'numeric','local_actions','integrate','targets','decode_actions'}:
            exec(ast.get_source_segment(source, node), globals())
exec((ROOT/'vendor/worldnav_metrics.py').read_text(), globals())
definitions(ROOT/'spatialforge_v7/training.py', {'episode_metrics'})


class RestrictedNumpy(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype')}
        allowed |= {(m, n) for m in ['numpy.core.multiarray','numpy._core.multiarray'] for n in ['_reconstruct','scalar']}
        allowed |= {(m, '_frombuffer') for m in ['numpy.core.numeric','numpy._core.numeric']}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError((module, name))
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            alternate = module.replace('numpy._core', 'numpy.core') if int(np.__version__.split('.')[0]) < 2 else module.replace('numpy.core','numpy._core')
            return super().find_class(alternate, name)


def load_seen():
    parts = {}
    for path in sorted((STORE/'raw_parts/val_seen').glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read('_manifest.json'))
            for member in manifest['parts']:
                blob = archive.read(member['key'])
                assert hashlib.sha256(blob).hexdigest() == member['sha256']
                if member['name'] == '0.jpg':
                    value = hashlib.sha256(blob).hexdigest()
                else:
                    value = RestrictedNumpy(io.BytesIO(blob)).load()
                parts.setdefault(member['parent'], {})[member['name']] = value
    records = []
    for parent, value in sorted(parts.items()):
        if set(value) >= {'0.jpg','traj_data.pkl'}:
            meta = value['traj_data.pkl']
            records.append(dict(id=parent.rsplit('/',1)[-1],image_hash=value['0.jpg'],instruction=meta['instruction'].strip(),actions=local_actions(meta).tolist()))
    assert len(records) == 10806
    return records


def transform(points, kind):
    result = points.astype(float).copy()
    if kind in {'smooth_xy','smooth_all','smooth_yaw'}:
        dims = [0,1] if kind == 'smooth_xy' else [2] if kind == 'smooth_yaw' else [0,1,2]
        # Fixed endpoint-preserving quadratic local average; no reference information.
        for dim in dims:
            v = np.unwrap(result[:,dim]) if dim == 2 else result[:,dim].copy()
            result[1:-1,dim] = .25*v[:-2]+.5*v[1:-1]+.25*v[2:]
    elif kind == 'zero_yaw':
        result[:,2] = 0
    elif kind == 'half_yaw':
        result[:,2] *= .5
    return result


def score_task(task):
    row, p, n, consensus = task
    values = {}
    for kind in ['baseline','smooth_xy','smooth_yaw','smooth_all','zero_yaw','half_yaw']:
        values[kind] = episode_metrics(transform(p,kind),n,row)
    for label,(q,m) in consensus.items():
        values[label] = episode_metrics(q,m,row)
    # Representation ceiling: labels reconstruct themselves through the current decoder.
    values['target_roundtrip'] = episode_metrics(targets(row['actions']),len(row['actions']),row)
    return values


def main():
    report_path = Path('/Users/anika/Downloads/v11_validation.json')
    report = json.loads(report_path.read_text())
    weights = report['training']['weights_hash']
    directory = next((STORE/'predictions').glob(weights+'_*'))
    records = load_seen()
    available = []
    for start in range(0,len(records),16):
        rows = records[start:start+16]
        key = hashlib.sha256(json.dumps([(r['id'],r['image_hash'],r['instruction']) for r in rows]).encode()).hexdigest()
        path = directory/(key+'.npz')
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as saved:
            p = saved['points'].copy(); n = saved['lengths'].copy()
        p[...,:2] *= report['selected_calibration']['distance_scale']
        n = np.clip(np.rint(n*report['selected_calibration']['length_scale']),1,64).astype(int)
        available.extend(zip(rows,p,n))
    # Select whole image groups, split using image-only hashes before evaluating options.
    groups = sorted({r['image_hash'] for r,_,_ in available},key=lambda x:hashlib.sha256(('v11-repair-audit:'+x).encode()).hexdigest())[:128]
    selected = set(groups)
    tasks = []
    peers = {}
    for row,p,n in available:
        peers.setdefault(row['image_hash'],[]).append((p,n))
    for row,p,n in available:
        if row['image_hash'] not in selected:continue
        group = peers[row['image_hash']]
        array = np.stack([x[0] for x in group]).astype(float)
        horizons = np.array([x[1] for x in group])
        # Align yaw angles to this query before averaging. Group and agreement use inputs/predictions only.
        array[...,2] = p[None,:,2]+np.arctan2(np.sin(array[...,2]-p[None,:,2]),np.cos(array[...,2]-p[None,:,2]))
        distance = np.linalg.norm(array[...,:2]-p[None,:,:2],axis=-1).mean(-1)
        extent = max(.25,float(np.linalg.norm(p[...,:2],axis=-1).max()))
        agree = distance/extent < .35
        mean = array.mean(0);count = int(np.clip(np.rint(horizons.mean()),1,64))
        matched = array[agree].mean(0);matched_n = int(np.clip(np.rint(horizons[agree].mean()),1,64))
        tasks.append((row,p,n,dict(image_consensus=(mean,count),agreement_consensus=(matched,matched_n),half_consensus=(.5*p+.5*matched,int(np.rint(.5*n+.5*matched_n))))))
    print('Available cached seen episodes:',len(available),'audit episodes:',len(tasks),flush=True)
    assert len(tasks) >= 100
    with ProcessPoolExecutor(max_workers=4) as executor:
        scores = list(executor.map(score_task,tasks,chunksize=8))
    tuning = set(groups[:64]); output = {}
    names = ['score','sr','ate','rpe','full_route','heading_turn']
    for label in ['tuning','confirmation']:
        use = [i for i,(r,_,_,_) in enumerate(tasks) if (r['image_hash'] in tuning) == (label == 'tuning')]
        output[label] = {kind:dict(zip(names,np.mean([scores[i][kind] for i in use],axis=0).tolist())) for kind in scores[0]}
    chosen = max((k for k in scores[0] if k!='target_roundtrip'),key=lambda k:output['tuning'][k]['score'])
    result = dict(type='No-training post-submission diagnostic',weights_hash=weights,available_seen_episodes=len(available),audit_episodes=len(tasks),image_groups=len(groups),chosen_on_tuning=chosen,results=output,limitations='Partial val_seen cache only; no unseen cache available locally. Prior validation already inspected. No hidden-test prediction, no 60-point claim, no new submission generated.')
    path = ROOT/'reports/v11_cached_route_audit.json'
    path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
