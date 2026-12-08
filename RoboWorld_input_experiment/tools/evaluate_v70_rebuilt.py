"""Evaluate the rebuilt checkpoint using exact official public metrics."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from tools.export_v60_metric_routes import source_representation
from tools.probe_v58_multimodal_routes import ROOT, MixtureRoutes, blend, decode, encode, infer, interval
from tools.probe_v70_exact_heading_routes import score


def main():
    torch.set_num_threads(3)
    portable = ROOT / '.cache/v57_portable'
    public = json.loads((portable / 'records.json').read_text())['public']
    saved = torch.load(ROOT / '.cache/v70_exact_heading_routes.pt', map_location='cpu', weights_only=False)
    net = MixtureRoutes(len(saved['mean']))
    net.load_state_dict(saved['best_state'])
    with np.load(portable / 'utility.npz') as z:
        query = z['query'][-len(public):]
    with (ROOT / '.cache/v25_matched_decoding.pkl').open('rb') as stream:
        parent = pickle.load(stream)['base']
    encoded = encode(np.stack([source_representation(a) for a in parent]), np.array([len(a) for a in parent]))
    values, logits = infer(net, torch.tensor(query), torch.tensor(encoded))
    paths, counts = decode(values[np.arange(len(query)), logits.argmax(1)])
    with np.load(ROOT / '.cache/v63_full_decoder_routes_public_seed6311.npz') as z:
        incumbent = [blend(a, p, int(n), 1.) for a, p, n in zip(parent, z['paths'], z['counts'])]
        baseline = z['candidate']
    masks = json.loads((ROOT / 'spatialforge_v15/assets/validation_baseline.json').read_text())
    tune = np.array(masks['tune'])
    audit = np.array(masks['audit'])
    weights = [None, .5, 1.]
    tuning = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for weight in weights:
            tasks = [(public[i], parent[i], incumbent[i], paths[i], counts[i], weight) for i in np.flatnonzero(tune)]
            tuning.append(float(np.mean(list(pool.map(score, tasks, chunksize=8)))))
        selected = int(np.argmax(tuning))
        weight = weights[selected]
        tasks = [(public[i], parent[i], incumbent[i], paths[i], counts[i], weight) for i in np.flatnonzero(audit)]
        candidate = np.array(list(pool.map(score, tasks, chunksize=8)))
    extra = candidate - baseline
    ci = interval(extra, np.array([r['group'] for r in public])[audit])
    previous = json.loads((ROOT / 'reports/v70_exact_heading_routes.json').read_text())
    report = dict(
        initial_held=previous['initial_held'],
        best_held=max(item['held'] for item in saved['history']),
        history=saved['history'], weight=weight, tuning=tuning,
        baseline_v63=float(baseline.mean()), candidate_walking=float(candidate.mean()),
        gain_vs_v63=float(extra.mean()), ci95_vs_v63=ci,
        export_supported=False, experimental_small_gain=True,
        scope='Rebuilt best checkpoint and independently rescored decoded public routes. '
              'Training stopped after reproducing the earlier best epoch; no claim of a completed new plateau run. '
              'Historically reused common-parent walking audit; hidden transfer unknown. '
              'Earlier two-point research gate not reached.',
    )
    (ROOT / 'reports/v70_rebuilt_export.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(ROOT / '.cache/v70_exact_heading_routes_public.npz', paths=paths, counts=counts, candidate=candidate)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
