"""Metric decision primitives reviewed from the user-supplied diagnosis notebook.
Used as an approximate candidate selector; final evaluation uses vendor official metrics.
"""
import math
import numpy as np
NPTS=24

def wrap(a): return np.arctan2(np.sin(a), np.cos(a))

def actions_from_poses(pos, yaw):
    """Current-frame actions from world poses. Does not read the released 'delta'."""
    pos = np.asarray(pos, float); yaw = np.asarray(yaw, float).reshape(-1)
    d = np.diff(pos, axis=0); c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    return np.stack([c*d[:,0] + s*d[:,1], -s*d[:,0] + c*d[:,1], wrap(np.diff(yaw))], 1)

def integrate(a):
    a = np.asarray(a, float).reshape(-1, 3)
    th = np.concatenate([[0.], np.cumsum(a[:,2])]); c, s = np.cos(th[:-1]), np.sin(th[:-1])
    xy = np.zeros((len(a)+1, 2))
    xy[1:,0] = np.cumsum(c*a[:,0] - s*a[:,1]); xy[1:,1] = np.cumsum(s*a[:,0] + c*a[:,1])
    return xy, th

def sanitize(a, limit=2.45):
    a = np.array(a, float).reshape(-1, 3)[:64]
    assert len(a) >= 1 and np.isfinite(a).all(), 'bad actions'
    r = np.hypot(a[:,0], a[:,1]); a[:,:2] *= np.minimum(1., limit/np.maximum(r, 1e-12))[:,None]
    a[:,2] = wrap(a[:,2])
    return a

class Routes:
    """Pre-computed arrays for a list of action sequences."""
    def __init__(self, seqs, n=NPTS):
        m = len(seqs); self.m = m
        self.pts = np.zeros((m, n, 2)); self.span = np.zeros(m); self.L = np.zeros(m)
        self.count = np.zeros(m, int); self.xy = np.zeros((m, 65, 2))
        self.action_arc = np.zeros((m, 65)); self.action_yaw = np.zeros((m, 65))
        self.s, self.yaw, self.turnp, self.turnn = [], [], np.zeros(m), np.zeros(m)
        for i, a in enumerate(seqs):
            a = np.asarray(a, float)[:64]; xy, th = integrate(a); k = len(a)
            seg = np.hypot(*np.diff(xy, axis=0).T); s = np.concatenate([[0.], np.cumsum(seg)])
            L = s[-1]; q = np.linspace(0, L, n)
            keep = np.concatenate([[True], seg > 1e-12])
            self.pts[i,:,0] = np.interp(q, s[keep], xy[keep,0]); self.pts[i,:,1] = np.interp(q, s[keep], xy[keep,1])
            self.pts[i,-1] = xy[-1]
            self.span[i] = max(np.hypot(xy[:,0], xy[:,1]).max(), 1e-6); self.L[i] = L; self.count[i] = k
            self.xy[i,:k+1] = xy; self.xy[i,k+1:] = xy[-1]
            self.action_arc[i,:k+1] = s; self.action_arc[i,k+1:] = s[-1]
            self.action_yaw[i,:k+1] = th; self.action_yaw[i,k+1:] = th[-1]
            self.s.append(s[keep]); self.yaw.append(th[keep] if keep.sum() > 1 else th[-1:])
            self.turnp[i] = np.clip(a[:,2], 0, None).sum(); self.turnn[i] = -np.clip(a[:,2], None, 0).sum()
        self.endyaw = np.array([integrate(a)[1][-1] for a in seqs])

def proxy_matrix(C, R, chunk=1500):
    """Approximate official score, shape (len(C), len(R)). Used only to choose candidates."""
    n = C.pts.shape[1]; nc, nr = C.m, R.m
    # discrete Frechet over all pairs
    ci, ri = np.divmod(np.arange(nc*nr), nr); fre = np.empty(nc*nr)
    for b in range(0, nc*nr, chunk):
        P = C.pts[ci[b:b+chunk]]; Q = R.pts[ri[b:b+chunk]]
        d = np.sqrt(((P[:,:,None,:] - Q[:,None,:,:])**2).sum(-1))
        row = np.maximum.accumulate(d[:,0,:], axis=1)
        for i in range(1, n):
            new = np.empty_like(row)
            new[:,0] = np.maximum(row[:,0], d[:,i,0])
            best_up = np.minimum(row[:,1:], row[:,:-1])
            for j in range(1, n):
                new[:,j] = np.maximum(d[:,i,j], np.minimum(best_up[:,j-1], new[:,j-1]))
            row = new
        fre[b:b+chunk] = row[:,-1]
    fre = fre.reshape(nc, nr)
    F = np.clip(1 - fre/R.span[None,:], 0, 1) * np.minimum(1, R.L[None,:]/np.maximum(C.L[:,None], 1e-9))
    # heading: compare yaw at equal absolute arc length along the reference
    q = np.linspace(0, 1, n)
    Ry = np.stack([np.interp(q*R.L[j], R.s[j], R.yaw[j]) for j in range(nr)])
    Cy = np.empty((nc, nr, n))
    Q = (q[None,:]*R.L[:,None]).ravel()
    for i in range(nc):
        y = np.interp(Q, C.s[i], C.yaw[i]) if len(C.yaw[i]) > 1 else np.full(Q.shape, C.yaw[i][0])
        y = np.where(Q >= C.s[i][-1], C.endyaw[i], y)
        Cy[i] = y.reshape(nr, n)
    move = ((1 - np.cos(Cy - Ry[None]))/2).mean(-1)
    mismatch = np.abs(C.turnp[:,None]-R.turnp[None,:]) + np.abs(C.turnn[:,None]-R.turnn[None,:])
    H = np.clip(1-move, 0, 1) / (1 + mismatch/(2*math.pi))
    # SR / ATE / RPE are index based and exact
    mask = (np.arange(1, 65)[None,:] <= R.count[:,None]).astype(float)
    ate = np.empty((nc, nr)); rpe = np.empty((nc, nr)); Rd = np.diff(R.xy, axis=1)
    for i in range(nc):
        e = ((C.xy[i][None,1:] - R.xy[:,1:])**2).sum(-1)
        ate[i] = np.sqrt((e*mask).sum(1)/R.count)
        e = ((np.diff(C.xy[i], axis=0)[None] - Rd)**2).sum(-1)
        rpe[i] = np.sqrt((e*mask).sum(1)/R.count)
    end = np.linalg.norm(C.xy[:,None,-1] - R.xy[None,:,-1], axis=-1)
    sr = (end < np.maximum(R.L/R.count, 1.5)[None,:]).astype(float)
    return 100*F*(1+H)/2*(.7 + .1*sr + .1/(1+ate) + .1/(1+rpe))

def resample_progress(a, steps):
    """Resample an action sequence to `steps` actions along normalised time."""
    xy, th = integrate(a); t = np.linspace(0, 1, len(xy)); q = np.linspace(0, 1, steps+1)
    return np.stack([np.interp(q, t, xy[:,0]), np.interp(q, t, xy[:,1]), np.interp(q, t, th)], 1)

def mean_route(seqs, w):
    w = w/w.sum(); steps = int(np.clip(round(float(sum(wi*len(a) for wi, a in zip(w, seqs)))), 1, 64))
    P = sum(wi*resample_progress(a, steps) for wi, a in zip(w, seqs))
    return actions_from_poses(P[:,:2], P[:,2])

def scale_actions(a, s, yaw=1.0):
    b = np.array(a, float); b[:,:2] *= s; b[:,2] *= yaw; return b

def candidate_pool(refs, w, base):
    cand = [np.asarray(refs[i]) for i in range(min(16, len(refs)))]
    for m in (4, 12, len(refs)):
        mr = mean_route(refs[:m], w[:m])
        cand += [scale_actions(mr, s) for s in (0.8, 0.9, 1.0, 1.1)]
    if base is not None:
        cand += [scale_actions(base, s) for s in (1.0, 0.75, 0.85, 0.93, 1.07, 1.18)]
        full = mean_route(refs, w)
        for lam in (0.25, 0.5, 0.75):
            cand.append(mean_route([base, full], np.array([1-lam, lam])))
    return [sanitize(c) for c in cand]

def decide(refs, w, base, beta):
    """Pick the candidate with highest expected (proxy) score. beta = posterior mass on baseline."""
    cand = candidate_pool(refs, w, base)
    R = list(refs); wr = w.copy()
    if base is not None and beta > 0:
        R.append(base); wr = np.append((1-beta)*wr, beta)
    value = proxy_matrix(Routes(cand), Routes(R)) @ wr
    return cand[int(np.argmax(value))]
