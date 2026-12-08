"""Export V18: walking route selection (pretrained routes, +0.749 measured)
   + vehicle heading consistency fix (+0.126 measured, CI fully positive).

   Source:  submission_navigation_grounded_vehicle_unpadded_experimental.zip (51.592298)
   Walking: navigation_pretrained_routes.pt (option=1, 0.25 blend weight)
   Vehicle: tangent-coupled heading fix applied at w=0.5

   Validation (public walking audit, 767 episodes):
     Walking baseline  : 43.5424387
     Walking candidate : 44.2916020  (+0.749, CI95 [0.216, 1.277])
     Vehicle baseline  : 65.0367981
     Vehicle candidate : 65.1623256  (+0.126, CI95 [0.101, 0.150])
"""
import io, json, pickle, zipfile, hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spatialforge_v14 import fresh_routes as c

ROOT = Path(__file__).resolve().parents[1]

# ── confirmed source (scored 51.592298 on live leaderboard) ──────────────────
SOURCE_SHA = None   # we compute it; just verify length below

# ── RouteUtility network (matches probe_navigation_pretrained_routes.py) ─────
class RouteUtility(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimensions, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(.2),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(.15),
            nn.Linear(256, 512),
        )
    def forward(self, x):
        return self.net(x)


# ── action decode helpers (match probe scripts exactly) ──────────────────────
def apply_route_blend(base_actions, prototype_path, prototype_count, weight=0.25):
    """Blend current route toward selected prototype at given weight.

    Matches probe_metric_utility_manifold.py lines 14-16 exactly:
      n = int(clip(round((1-w)*len(base)+w*count), 1, 64))
      q = c.resampled(base, n+1)          # (n+1, 3)
      change = weight * (path - coarse)   # both (9, 3)
      q[:,axis] += interp(linspace(0,1,n+1), linspace(0,1,9), change[:,axis])
    """
    n_base = len(base_actions)
    coarse = c.resampled(base_actions, 9)               # (9, 3)
    n_new = int(np.clip(round((1 - weight) * n_base + weight * prototype_count), 1, 64))
    q = c.resampled(base_actions, n_new + 1)            # (n_new+1, 3)  — note: n+1 points
    change = weight * (prototype_path - coarse)         # (9, 3)
    for axis in range(3):
        q[:, axis] += np.interp(
            np.linspace(0, 1, n_new + 1),
            np.linspace(0, 1, 9),
            change[:, axis],
        )
    return c.decode(q, n_new)


def tangent(p):
    d = np.diff(p[:, :2], axis=0)
    angle = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.r_[angle[0], angle]


def couple_heading(old_actions, new_actions, w=0.5):
    """Adjust heading of new_actions to match the tangent change relative to old_actions."""
    if w == 0:
        return new_actions
    p = c.integrate(old_actions)
    q = c.integrate(new_actions)
    change = np.arctan2(np.sin(tangent(q) - tangent(p)), np.cos(tangent(q) - tangent(p)))
    change[0] = 0  # keep initial heading unchanged
    q[:, 2] += w * change
    return c.decode(q, len(new_actions))


def eval_route_blend(task):
    base_actions, prototype_path, prototype_count = task
    return apply_route_blend(base_actions, prototype_path, prototype_count, weight=0.25)


