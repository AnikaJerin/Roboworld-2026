"""Explore short-horizon NavGPT suggestions on the tuning pilot only.

This is a screening tool, not an unbiased score estimate or submission exporter.
"""
import json
from pathlib import Path
import numpy as np
from tools.cumulative_routes import load, baseline, c
from tools.probe_v58_multimodal_routes import metrics

ROOT = Path(__file__).resolve().parents[1]


def proposal(base, waypoints, forward_scale, lateral_sign, weight, horizon):
    # Upstream predicts local absolute waypoints normalized for Habitat. The
    # horizon and coordinate sign are deliberately explored on tuning only.
    waypoints = np.asarray(waypoints, dtype=float)
    if waypoints.shape != (8, 3) or not np.isfinite(waypoints).all():
        raise ValueError('Invalid NavGPT waypoints')
    path = c.resampled(base, 33)
    local = np.vstack([np.zeros(3), waypoints])
    local[:, 0] *= forward_scale
    local[:, 1] *= 0.433 * forward_scale * lateral_sign
    local[:, 2] *= (np.pi * 2 / 3) * lateral_sign
    progress = np.linspace(0, 1, len(path))
    amount = np.clip(progress / horizon, 0, 1)
    target = np.stack([np.interp(amount, np.linspace(0, 1, 9), local[:, k]) for k in range(3)], axis=1)
    anchor_end = np.array([np.interp(horizon, progress, path[:, k]) for k in range(3)])
    # Apply a tapered correction after the pilot segment instead of replacing
    # the entire route with a short-horizon model output.
    correction = target - np.where(progress[:, None] <= horizon, path, anchor_end)
    taper = np.where(progress <= horizon, 1., (1-progress) / (1-horizon))
    adjusted = path + weight * correction * taper[:, None]
    return c.decode(adjusted, len(base))


def main():
    predictions = json.loads((ROOT / 'reports/v128_navgpt_pilot_predictions.json').read_text())
    data = load(); n = data['ntrain']; rows = data['rows'][n:]; bases = baseline(data)[n:]
    selected = [(r, b, predictions[r['id']]) for r, b in zip(rows, bases) if r['id'] in predictions]
    assert len(selected) == len(predictions) >= 16
    old = np.array([c.score(b, r['actions'], metrics) for r, b, _ in selected])
    options = []
    for scale in (0.5, 1., 2., 4.):
        for sign in (-1., 1.):
            for weight in (0.1, 0.25, 0.5, 1.):
                for horizon in (0.2, 0.4, 0.6):
                    new = np.array([c.score(proposal(b, w, scale, sign, weight, horizon), r['actions'], metrics)
                                    for r, b, w in selected])
                    options.append(dict(scale=scale, sign=sign, weight=weight, horizon=horizon,
                                        delta=float((new-old).mean())))
    options.sort(key=lambda x: x['delta'], reverse=True)
    report = dict(pilot_examples=len(selected), baseline=float(old.mean()), top=options[:12],
                  warning='Tuning-screen only; repeated option search and small sample make gains optimistic. Validate on disjoint scenes before exporting.')
    (ROOT / 'reports/v128_navgpt_pilot_screen.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
