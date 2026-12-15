"""BREED-TS, linked genes. BREED grows a row gene by gene; a time series has genes that are
inherited together, so here one gene is a SEGMENT: the next h steps of a linkage group of features.
Everything else is BREED: the candidates of a lineage come from its kin (training positions that a
bagged forest puts in the same leaf as the lineage's recent past), a boosted critic fit once on
real series (every real continuation must win against the continuations of its leave-one-out kin,
softmax tournament loss) scores them, one survives (Gumbel-max).
A candidate carries the kin's MOVES, applied to the lineage's own last value, so a segment keeps
the fine dynamics of a real series and the tournament only has to judge the junction.
Linkage groups: features whose moves are correlated are inherited together, and a group sees the
segments of the groups revealed before it."""
import copy
import time
import numpy as np
import lightgbm as lgb
from joblib import Parallel, delayed
from breed import tabular as core

NCPU = core.NCPU


class Config(core.Config):
    h = 6            # segment length
    k = 3            # steps of the past seen by forest and critic
    m = 2            # steps of the candidate segment seen by the critic
    R = 16
    neg = 3
    nf = 6           # mate forests (each grown for another direction of the next move)
    ptrees = 30
    plevel = 0.25    # share of candidates that carry the kin's levels instead of its moves
    pc = 4           # regime context for kin search: principal components of the last level of all features
    pa = 2           # ... and of their recent activity (mean absolute move)
    loo = 1          # 1: a lineage never receives the true continuation of its own parent (no stitching back)
    nb = 0.1         # a group sees the WHOLE course of revealed features whose moves correlate with its own above this
    nbk = 8          # ... at most this many
    whole = 0        # 1 (windows data): the whole segment is a START gene, grown from nothing, group after group
    pbend = 0.25     # share of candidates that carry the kin's bends onto the lineage's own slope
    wm = -1          # windows mode: -1 auto (several sequences), 0 off, 1 on
    levrho = 0.5     # below this lag-1 autocorrelation a group is carried as levels
    link = 0.0       # 0: one linkage group; >0: groups = connected features with |corr of moves| > link
    eta = 1.0


def _groups(Y, ok, link, pos=None):
    d = Y.shape[1]
    if link <= 0:
        return [list(range(d))]
    D = (Y[1:] - Y[:-1])[ok[1:] & ok[:-1]]
    if pos is not None:          # windows data: what every window does at a given step is not a link between features
        pp = pos[1:][ok[1:] & ok[:-1]]
        D = D.copy()
        for v in np.unique(pp):
            D[pp == v] -= D[pp == v].mean(0)
    Cm = np.abs(np.nan_to_num(np.corrcoef(D.T)))
    lab = np.arange(d)
    for i in range(d):
        for j in range(i):
            if Cm[i, j] > link:
                lab[lab == lab[i]] = lab[j]
    gs = [list(np.where(lab == l)[0]) for l in np.unique(lab)]
    return sorted(gs, key=lambda g: (-len(g), g[0]))


def _neighbours(Y, ok, groups, cfg, pos=None):
    """For every group: positions, in the list of features revealed before it, of its linked neighbours."""
    D = (Y[1:] - Y[:-1])[ok[1:] & ok[:-1]]
    if pos is not None:
        pp = pos[1:][ok[1:] & ok[:-1]]; D = D.copy()
        for v in np.unique(pp):
            D[pp == v] -= D[pp == v].mean(0)
    Cm = np.abs(np.nan_to_num(np.corrcoef(D.T))) if Y.shape[1] > 1 else np.zeros((1, 1))
    out, prevF = [], []
    for F in groups:
        if cfg.nb <= 0 or not prevF:
            out.append([])
        else:
            sc = Cm[np.ix_(F, prevF)].max(0)
            o = np.argsort(-sc)[:cfg.nbk]
            out.append([int(i) for i in o if sc[i] > cfg.nb])
        prevF = prevF + list(F)
    return out


def _prefix(H, Cl, Cm_):
    """H: (n, k, d) past levels, most recent first (NaN if hidden). Cl, Cm_: first-step levels and
    moves of the groups already revealed in this segment."""
    n, k, d = H.shape
    mvs = H[:, :-1] - H[:, 1:]
    return np.c_[H.reshape(n, k * d), mvs.reshape(n, (k - 1) * d), (mvs[:, :-1] - mvs[:, 1:]).reshape(n, -1), Cl, Cm_]


def _cand(H, B, F, m):
    """Critic features of candidate segments B (n, >=m, |F|) at the junction with the past H."""
    n = len(B)
    l1, l2 = H[:, 0][:, F], (H[:, 1][:, F] if H.shape[1] > 1 else np.full((n, len(F)), np.nan))
    return np.c_[B[:, :m].reshape(n, -1), B[:, 0] - l1, B[:, 0] - 2 * l1 + l2,
                 (B[:, 1:m] - B[:, :m - 1]).reshape(n, -1), B[:, -1], B[:, -1] - B[:, 0]]


def _blocks(Y, t, h, F, last, slope=None):
    """Segments starting at positions t, carried onto the lineage: as MOVES onto its last value
    (n, |F|); as BENDS where slope (the lineage's own last move) is given, so the kin's changes of
    slope are added to the lineage's own slope and the junction stays smooth; as LEVELS where last
    is NaN."""
    idx = t[:, None] + np.arange(h)[None]
    B = Y[idx][:, :, F]
    gap = last - Y[t - 1][:, F]
    out = B + gap[:, None, :]
    if slope is not None:
        ds = np.nan_to_num(slope - (Y[t - 1][:, F] - Y[t - 2][:, F]))
        out = out + ds[:, None, :] * (np.arange(h) + 1)[None, :, None]
    return np.where(np.isnan(last)[:, None, :], B, out)


def _ctx(H, cx):
    """Regime of a lineage: a few principal components of where all features are and how much they move."""
    if cx is None:
        return np.zeros((len(H), 0))
    out = [((H[:, 0] - cx["mu"]) / cx["sd"]) @ cx["V1"].T]
    if H.shape[1] > 1 and len(cx["V2"]):
        out.append((np.abs(H[:, :-1] - H[:, 1:]).mean(1) / cx["sa"]) @ cx["V2"].T)
    return np.concatenate(out, 1)


def fit_group(Y, rows, start, tp, F, prevF, cfg, seed, cx=None, lev=False, nbi=()):
    rng = np.random.default_rng(seed)
    s = lambda: int(rng.integers(1 << 30))
    k, h, m = cfg.k, cfg.h, cfg.m
    n = len(rows)
    H = np.stack([Y[rows - i] for i in range(1, k + 1)], 1)
    if start:
        H[:] = np.nan
    Cl = Y[rows][:, prevF]; Ce = Y[rows + h - 1][:, prevF]
    Cm_ = np.c_[Cl - H[:, 0][:, prevF], Ce, Ce - Cl]      # revealed groups: first move, where they land
    if cfg.whole:                              # ... or their whole course when the segment is the whole skeleton
        Cm_ = Y[rows[:, None] + np.arange(1, h)[None]][:, :, prevF].reshape(n, -1)
    elif len(nbi) and not start:               # linked neighbours are seen step by step
        Cm_ = np.c_[Cm_, Y[rows[:, None] + np.arange(h)[None]][:, :, prevF][:, :, list(nbi)].reshape(n, -1)]
    U = _prefix(H[:, :, F], Cl, Cm_)          # kin are sought on the group's own past
    if tp is not None:
        U = np.c_[U, tp]
    if not start:
        U = np.c_[U, _ctx(H, cx)]
    nu = U.shape[1]
    U = np.c_[U, H[:, 0]]                      # the critic also sees the last level of every feature
    real = Y[rows[:, None] + np.arange(h)[None]][:, :, F]
    mv = real[:, 0] if start else real[:, 0] - Y[rows - 1][:, F]
    forests = []
    fc = copy.copy(cfg); fc.ptrees = max(cfg.ptrees // cfg.nf, 2)
    for q in range(cfg.nf):
        w = rng.standard_normal(len(F)) if len(F) > 1 else np.ones(1)
        forests.append(core.Mates(U[:, :nu], (mv / (mv.std(0) + 1e-9)) @ w, fc, s()))
    G = 1 + cfg.neg
    last = H[:, 0][:, F]
    X = [np.c_[U, _cand(H, real, F, m)]]
    for g in range(cfg.neg):
        fo = forests[rng.integers(cfg.nf)]
        a = np.arange(n)
        mi = fo.draw(fo.L_train, a, rng, exclude=a)
        for _ in range(4):                 # kin must be another stretch of the series, not a neighbouring step
            near = np.where(np.abs(rows[mi] - rows) < h)[0]
            if len(near) == 0:
                break
            fo2 = forests[rng.integers(cfg.nf)]
            mi[near] = fo2.draw(fo2.L_train, near, rng, exclude=near)
        near = np.abs(rows[mi] - rows) < h
        mi[near] = rng.integers(0, n, int(near.sum()))
        u = rng.random(n)
        lc = np.where((u < (1.0 if lev else cfg.plevel))[:, None], np.nan, last)      # carrier: level, bend or move
        sl = np.where((u > 1 - cfg.pbend)[:, None], last - H[:, 1][:, F], np.nan) if (cfg.pbend > 0 and not start and not lev) else None
        X.append(np.c_[U, _cand(H, _blocks(Y, rows[mi], h, F, lc, sl), F, m)])
    X = np.stack(X, 1).reshape(n * G, -1)
    lab = np.zeros((n, G)); lab[:, 0] = 1

    def obj(yt, sc):
        S = sc.reshape(-1, G); S = S - S.max(1, keepdims=True)
        p = np.exp(S); p /= p.sum(1, keepdims=True)
        return (p - lab).reshape(-1), np.maximum(p * (1 - p), 1e-6).reshape(-1)
    critic = lgb.LGBMRegressor(objective=obj, n_estimators=cfg.trees, num_leaves=cfg.leaves, learning_rate=cfg.lr,
                               min_child_samples=cfg.min_child, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.9, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=s())
    critic.fit(X, lab.reshape(-1))
    for fo in forests:
        fo.L_train = None
    return dict(F=F, prevF=prevF, forests=forests, critic=critic, start=start, nu=nu, nbi=list(nbi))


def fit(seqs, cfg=None, seed=0):
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    t0 = time.time()
    k, h = cfg.k, cfg.h
    Y = np.concatenate(seqs).astype(float)
    pos = np.concatenate([np.arange(len(s)) for s in seqs]); ln = np.concatenate([np.full(len(s), len(s)) for s in seqs])
    # windows mode: the data are many short series that all start at step 0 of a window, so the
    # position inside the window is part of the prefix and a window starts like a real one starts
    wm = len(seqs) > 1 if cfg.wm < 0 else bool(cfg.wm)
    rows = np.where((pos >= k) & (pos + h <= ln))[0]
    srows = np.where((pos == 0) if wm else ((pos >= 1) & (pos + h <= ln)))[0]
    groups = _groups(Y, pos >= 1, cfg.link, pos if wm else None)
    seeds = rng.integers(1 << 30, size=2 * len(groups))
    cx = None
    d = Y.shape[1]
    if len(groups) > 1 and cfg.pc > 0 and not cfg.whole:
        mu, sd = Y.mean(0), Y.std(0) + 1e-9
        V1 = np.linalg.svd((Y - mu) / sd, full_matrices=False)[2][:min(cfg.pc, d)]
        A = np.abs(Y[rows] - Y[rows - 1]); sa = A.std(0) + 1e-9
        V2 = np.linalg.svd(A / sa - (A / sa).mean(0), full_matrices=False)[2][:min(cfg.pa, d)]
        cx = dict(mu=mu, sd=sd, V1=V1, sa=sa, V2=V2)
    # a group that does not remember its level (low autocorrelation) is inherited as levels, never as moves
    okp = pos >= 1
    rho = np.array([np.corrcoef(Y[okp][:, f], Y[np.where(okp)[0] - 1][:, f])[0, 1] for f in range(Y.shape[1])])
    lev = [bool(np.nanmean(rho[F]) < cfg.levrho) for F in groups]
    nbr = _neighbours(Y, pos >= 1, groups, cfg, pos if wm else None)
    jobs, prevF = [], []
    for gi, F in enumerate(groups):
        if not cfg.whole:
            jobs.append(delayed(fit_group)(Y, rows, False, pos[rows] if wm else None, F, list(prevF), cfg, int(seeds[2 * gi]), cx, lev[gi], nbr[gi]))
        if gi > 0:
            jobs.append(delayed(fit_group)(Y, srows, True, None, F, list(prevF), cfg, int(seeds[2 * gi + 1])))
        prevF += F
    out = Parallel(n_jobs=min(2, len(jobs)))(jobs)
    genes, starts = [], [None]
    for g in out:
        core._threads(g["critic"], NCPU)
        for fo in g["forests"]:
            core._threads(fo.m, NCPU)
        (starts if g["start"] else genes).append(g)
    if cfg.whole:
        genes, pf = [], []
        for F in groups:
            genes.append(dict(F=F, prevF=list(pf), start=False)); pf += F
    return dict(nbr=nbr, lev=lev, cx=cx, genes=genes, starts=starts, Y=Y, rows=rows, srows=srows, wm=wm, cfg=cfg, d=Y.shape[1], lo=Y.min(0),
                hi=Y.max(0), groups=groups, fit_sec=time.time() - t0)
