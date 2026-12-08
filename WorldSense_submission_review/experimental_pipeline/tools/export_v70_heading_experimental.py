"""Export a modest-gain heading experiment, with replay and format checks.

This intentionally does not claim to meet the earlier two-point research gate.
It is a separate experimental artifact requested by the participant.
"""
import hashlib
import json
import pickle
import zipfile

import numpy as np
import torch

from tools.export_v60_metric_routes import source_representation
from tools.probe_v58_multimodal_routes import (
    ROOT, MixtureRoutes, blend, decode, encode, infer,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(3)
    source = ROOT / 'submission_v63_full_decoder_routes_experimental.zip'
    parent = ROOT / 'submission_v54_highres_vehicle_experimental.zip'
    output = ROOT / 'submission_v70_heading_experimental.zip'
    assert not output.exists(), 'Preserve existing output.'
    source_hash = sha(source)
    assert source_hash == '882b3d1429d9bba753037c9f1f339002e1c92a711496aedb44af6dbf54edde0a'
    assert sha(parent) == 'dabe912879b70d6924f6f4306db38c86207fccf76ff7216731d416889937776e'
    report = json.loads((ROOT / 'reports/v70_rebuilt_export.json').read_text())
    assert report['weight'] is not None
    assert report['best_held'] > report['initial_held']
    assert report['gain_vs_v63'] > 0 and report['ci95_vs_v63'][0] > 0
    assert max(report['tuning'][1:]) > report['tuning'][0]
    saved = torch.load(ROOT / '.cache/v70_exact_heading_routes.pt', map_location='cpu', weights_only=False)
    original = torch.load(ROOT / '.cache/v63_full_decoder_routes_seed6311.pt', map_location='cpu', weights_only=False)
    assert np.array_equal(saved['mean'], original['mean'])
    assert np.array_equal(saved['scale'], original['scale'])
    net = MixtureRoutes(len(saved['mean']))
    net.load_state_dict(saved['best_state'])
    net.eval()
    portable = ROOT / '.cache/v57_portable'

    # Cached queries were already standardized using these exact mean/scale arrays.
    public_rows = json.loads((portable / 'records.json').read_text())['public']
    with np.load(portable / 'utility.npz') as z:
        query = z['query'][-len(public_rows):]
    with (ROOT / '.cache/v25_matched_decoding.pkl').open('rb') as stream:
        anchors = pickle.load(stream)['base']
    encoded = encode(np.stack([source_representation(a) for a in anchors]), np.array([len(a) for a in anchors]))
    values, logits = infer(net, torch.tensor(query), torch.tensor(encoded))
    paths, counts = decode(values[np.arange(len(query)), logits.argmax(1)])
    with np.load(ROOT / '.cache/v70_exact_heading_routes_public.npz') as z:
        replay_error = float(np.max(abs(paths - z['paths'])))
        assert replay_error < 1e-4 and np.array_equal(counts, z['counts'])

    with zipfile.ZipFile(source) as z:
        assert z.namelist() == ['test.json'] and z.testzip() is None
        payload = json.loads(z.read('test.json'))
    old = {e['episode_id']: e['actions'] for e in payload['episodes']}
    with zipfile.ZipFile(parent) as z:
        parent_payload = json.loads(z.read('test.json'))
    parent_actions = {e['episode_id']: e['actions'] for e in parent_payload['episodes']}
    records = json.loads((portable / 'test_records.json').read_text())
    ids = [row['id'] for row in records['rows']]
    updates = set(records['update_ids'])
    assert len(ids) == len(set(ids)) == 8664 and len(updates) == 8488
    assert updates.issubset(ids)
    with np.load(portable / 'test_utility.npz') as z:
        query = z['query']
    assert len(query) == len(ids) and np.isfinite(query).all()
    # Reproduce the training/evaluation V54 anchor, rather than feeding V63 twice.
    anchors = [parent_actions[rid] for rid in ids]
    encoded = encode(np.stack([source_representation(a) for a in anchors]), np.array([len(a) for a in anchors]))
    values, logits = infer(net, torch.tensor(query), torch.tensor(encoded))
    paths, counts = decode(values[np.arange(len(ids)), logits.argmax(1)])
    generated = {
        rid: blend(a, p, int(n), report['weight']).tolist()
        for rid, a, p, n in zip(ids, anchors, paths, counts) if rid in updates
    }
    changed = preserved = 0
    maximum_step = 0.
    for episode in payload['episodes']:
        rid = episode['episode_id']
        if rid in generated:
            episode['actions'] = generated[rid]
            changed += int(episode['actions'] != old[rid])
        else:
            assert episode['actions'] == old[rid]
            preserved += 1
        actions = np.asarray(episode['actions'])
        assert actions.ndim == 2 and actions.shape[1] == 3
        assert 1 <= len(actions) <= 64 and np.isfinite(actions).all()
        step = float(np.linalg.norm(actions[:, :2], axis=1).max())
        maximum_step = max(maximum_step, step)
        assert step <= 2.45 + 1e-9 and abs(actions[:, 2]).max() <= np.pi + 1e-9
    expected = {f'LCVN_test_{i:05d}' for i in range(1, 15304)}
    assert len(payload['episodes']) == len(old) == 15303
    assert {e['episode_id'] for e in payload['episodes']} == expected
    assert changed > 0 and preserved == 6815
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as z:
        z.writestr('test.json', json.dumps(payload, separators=(',', ':'), allow_nan=False))
    with zipfile.ZipFile(output) as z:
        assert z.namelist() == ['test.json'] and z.testzip() is None
        assert json.loads(z.read('test.json')) == payload
    assert sha(source) == source_hash
    evidence = dict(
        output=output.name, sha256=sha(output), episodes=15303,
        walking_changed=changed, other_episodes_preserved=preserved,
        maximum_planar_step=maximum_step, public_replay_max_error=replay_error,
        source=source.name, source_sha256=source_hash,
        source_confirmed_score=54.328217, measurement=report,
        experimental=True, hidden_score=None, target_60_6_demonstrated=False,
        limitation='Small improvement on historically reused public/common-parent walking audit. '
                   'Below previous two-point research gate; exported as an explicit participant-requested experiment. '
                   'No hidden-test improvement or 60.6 score established.',
    )
    output.with_suffix('.evidence.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == '__main__':
    main()
