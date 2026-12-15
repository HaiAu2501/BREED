"""BREED-TS, coarse to fine: the entry point (Config, fit, sample).
A lineage first inherits the SKELETON of its window, then the detail.
Coarse scale: the series read every s steps. For one long series a window's skeleton starts from a
seed of real coarse points and continues with one segment of coarse points per linkage group from
kin (moves carried onto the lineage), a group tournament and the family tournament across groups.
For tables made of independent windows nothing real is given: the whole skeleton is a start gene
per group, and a lineage never takes two genes from the same window.
Fine scale: every interval between two skeleton points receives its interior from kin: a kin
interval's DEVIATION from its own chord is put on the lineage's chord (a bridge, so both ends meet
exactly), chosen by a tournament whose critic is fit once on real intervals against leave-one-out
kin. A lineage never receives the interior of the stretch its skeleton came from."""
import copy
import time
import numpy as np
import lightgbm as lgb
from joblib import Parallel, delayed
from breed import tabular as core
from breed.timeseries import genes, family

NCPU = core.NCPU


class Config(family.Config):
    s = 8            # steps between skeleton points
    kc = 2           # real skeleton points that seed a window
    Rf = 16          # candidates of a fine tournament
    feta = 3.0
    fneg = 3
    Mf = 8           # candidate details per interval in the fine family tournament
    fmask = 0.2      # share of fine rows fit without the previous move / the next chord
    link = 0.3


CM = [None]      # per feature: 1 if the detail is carried as a deviation from the chord, 0 if as levels


def _dev(Y, t, s, F):
    """Interior of the real interval [t, t+s] minus its chord: (n, s-1, |F|)."""
    i = np.arange(1, s)
    A = Y[t][:, F]; D = Y[t + s][:, F] - A
    return Y[t[:, None] + i[None]][:, :, F] - (A[:, None, :] + D[:, None, :] * (i / s)[None, :, None]) * CM[0][F]


def _fpre(A, D, pm, nD, C):
    return np.c_[A, D, pm, nD, C]


def _ffeat(P, dev, D, pm, s):
    n = len(dev)
    first = dev[:, 0] + D / s                       # first fine move of the candidate
    path = dev + (D[:, None, :] * (np.arange(1, s) / s)[None, :, None])
    full = np.concatenate([np.zeros_like(D)[:, None], path, D[:, None]], 1)
    return np.c_[P, dev.reshape(n, -1), first, first - pm, np.abs(np.diff(full, axis=1)).mean(1),
                 np.abs(dev).max(1)]


def _ends(Y, pos, ln, rows, s, F):
    """Chord start, chord, previous fine move and next chord of real intervals; NaN where the series ends."""
    A = Y[rows][:, F]; D = Y[rows + s][:, F] - A
    pm = A - Y[np.maximum(rows - 1, 0)][:, F]
    pm[pos[rows] == 0] = np.nan
    ok = pos[rows] + 2 * s <= ln[rows] - 1
    nD = Y[np.minimum(rows + 2 * s, len(Y) - 1)][:, F] - Y[rows + s][:, F]
    nD[~ok] = np.nan
    return A, D, pm, nD


def fit_fine(Y, pos, ln, rows, s, wm, F, prevF, cfg, seed, cm, nbi=()):
    CM[0] = cm
    rng = np.random.default_rng(seed)
    sd_ = lambda: int(rng.integers(1 << 30))
    n = len(rows)
    A, D, pm, nD = _ends(Y, pos, ln, rows, s, F)
    pm[rng.random(n) < cfg.fmask] = np.nan
    nD[rng.random(n) < cfg.fmask] = np.nan
    dvp = _dev(Y, rows, s, prevF) if prevF else np.zeros((n, s - 1, 0))
    C = np.c_[dvp[:, 0], dvp[:, (s - 1) // 2], dvp[:, -1]]       # detail of the groups revealed before
    if len(nbi):                                                 # ... step by step for linked neighbours
        C = np.c_[C, dvp[:, :, list(nbi)].reshape(n, -1)]
    if wm:
        C = np.c_[C, pos[rows]]
    P = _fpre(A, D, pm, nD, C)
    dev = _dev(Y, rows, s, F)
    forests = []
    fc = copy.copy(cfg); fc.ptrees = max(cfg.ptrees // cfg.nf, 2)
    for q in range(cfg.nf):
        w = rng.standard_normal(len(F)) if len(F) > 1 else np.ones(1)
        tg = dev[:, q % (s - 1)]
        forests.append(core.Mates(P, (tg / (tg.std(0) + 1e-9)) @ w, fc, sd_()))
    G = 1 + cfg.fneg
    Dz = D * cm[F]
    X = [_ffeat(P, dev, Dz, pm, s)]
    a = np.arange(n)
    for g in range(cfg.fneg):
        fo = forests[rng.integers(cfg.nf)]
        mi = fo.draw(fo.L_train, a, rng, exclude=a)
        for _ in range(4):
            near = np.where(np.abs(rows[mi] - rows) < s)[0]
            if len(near) == 0:
                break
            fo2 = forests[rng.integers(cfg.nf)]
            mi[near] = fo2.draw(fo2.L_train, near, rng, exclude=near)
        near = np.abs(rows[mi] - rows) < s
        mi[near] = rng.integers(0, n, int(near.sum()))
        dn = dev[mi]
        X.append(_ffeat(P, dn, Dz, pm, s))
    X = np.stack(X, 1).reshape(n * G, -1)
    lab = np.zeros((n, G)); lab[:, 0] = 1

    def obj(yt, sc):
        S = sc.reshape(-1, G); S = S - S.max(1, keepdims=True)
        p = np.exp(S); p /= p.sum(1, keepdims=True)
        return (p - lab).reshape(-1), np.maximum(p * (1 - p), 1e-6).reshape(-1)
    critic = lgb.LGBMRegressor(objective=obj, n_estimators=cfg.trees, num_leaves=cfg.leaves, learning_rate=cfg.lr,
                               min_child_samples=cfg.min_child, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.9, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=sd_())
    critic.fit(X, lab.reshape(-1))
    for fo in forests:
        fo.L_train = None
    return dict(F=F, prevF=prevF, forests=forests, critic=critic, dev=dev, nbi=list(nbi))


def _fgrow(model, s, A, D, pm, nD, src, rng, tp=None):
    """Detail of one interval (s steps long) for every lineage, group after group. src: (G, n)."""
    cfg = model["cfg"]
    n, d = A.shape; a = np.arange(n); R = cfg.Rf
    rows = model["rows"][s]
    dv_all = np.zeros((n, s - 1, d))
    for gi, g in enumerate(model["fine"][s]):
        F, prevF = g["F"], g["prevF"]
        dvp = dv_all[:, :, prevF]
        C = np.c_[dvp[:, 0], dvp[:, (s - 1) // 2], dvp[:, -1]]
        if len(g["nbi"]):
            C = np.c_[C, dvp[:, :, g["nbi"]].reshape(n, -1)]
        if model["wm"]:
            C = np.c_[C, tp]
        P = _fpre(A[:, F], D[:, F], pm[:, F], nD[:, F], C)
        mi = np.empty((n, R), np.int64); LV = {}
        for q, fo in enumerate(g["forests"]):
            sl = np.arange(q, R, cfg.nf)
            if len(sl):
                LV[q] = fo.leaves(P)
                mi[:, sl] = fo.draw(LV[q], np.repeat(a, len(sl)), rng).reshape(n, len(sl))
        dv = g["dev"][mi.reshape(-1)]
        ban = np.abs(rows[mi] - src[gi][:, None]) < s
        X = _ffeat(np.repeat(P, R, 0), dv, np.repeat(D[:, F] * CM[0][F], R, 0), np.repeat(pm[:, F], R, 0), s)
        lw = cfg.feta * g["critic"].predict(X).reshape(n, R)
        if cfg.loo:
            lw = np.where(ban, -1e9, lw)
        win = (lw + rng.gumbel(size=(n, R))).argmax(1)
        dv_all[:, :, F] = dv.reshape(n, R, s - 1, len(F))[a, win]
    return dv_all


def _fjoint(A, D0, pm, dv, s, tp=None):
    D = D0 * CM[0]
    first = dv[:, 0] + D / s
    path = dv + (D[:, None, :] * (np.arange(1, s) / s)[None, :, None])
    full = np.concatenate([np.zeros_like(D)[:, None], path, D[:, None]], 1)
    X = np.c_[A, D0, dv[:, 0], dv[:, (s - 1) // 2], dv[:, -1], first - pm, np.abs(np.diff(full, axis=1)).mean(1),
              np.abs(dv).max(1)]
    return X if tp is None else np.c_[X, tp]


def fit(seqs, cfg=None, seed=0, L=24):
    cfg = cfg or Config()
    t0 = time.time()
    s = cfg.s
    wm = len(seqs) > 1
    Y = np.concatenate(seqs).astype(float)
    pos = np.concatenate([np.arange(len(q)) for q in seqs]); ln = np.concatenate([np.full(len(q), len(q)) for q in seqs])
    cc = copy.copy(cfg); cc.k = cfg.kc
    if wm:                                   # windows data: skeleton at fixed steps of the window
        pts = list(range(0, L - 1, s))
        if L - 1 - pts[-1] < 3:
            pts = pts[:-1]
        pts = np.array(pts + [L - 1])
        cc.wm = 1; cc.h = len(pts); cc.m = len(pts); cc.k = 2; cc.whole = 1     # the skeleton is one start gene per group
        off = np.cumsum([0] + [len(q) for q in seqs[:-1]])
        coarse = family.fit([q[pts] for q in seqs], cc, seed)
        ctime = (off[:, None] + pts[None]).reshape(-1)
    else:                                    # one long series: every offset gives a skeleton series
        pts = np.arange(0, (int(np.ceil(L / s)) + 2) * s, s)[:int(np.ceil(L / s)) + 2]
        cc.wm = 0; cc.h = len(pts) - cfg.kc    # one skeleton point beyond the window
        coarse = family.fit([Y[o::s] for o in range(s)], cc, seed)
        ctime = np.concatenate([o + s * np.arange(len(Y[o::s])) for o in range(s)])
    lens = sorted(set(int(x) for x in np.diff(pts)))
    rng = np.random.default_rng(seed + 5)
    cm = np.ones(Y.shape[1])
    for F, lv in zip(coarse["groups"], coarse["lev"]):
        if lv:
            cm[F] = 0.0
    CM[0] = cm
    model = dict(coarse=coarse, ctime=ctime, Y=Y, pos=pos, ln=ln, pts=pts, wm=wm, cfg=cfg, d=Y.shape[1], lo=Y.min(0),
                 hi=Y.max(0), cm=cm, fine={}, fj={}, rows={})
    G = len(coarse["groups"])
    nbr = genes._neighbours(Y, pos >= 1, coarse["groups"], cfg, pos if wm else None)
    for sl_ in lens:
        rows = np.where((pos + sl_ <= ln - 1) & ((pos >= 1) | wm))[0]
        seeds = rng.integers(1 << 30, size=G)
        jobs, prevF = [], []
        for gi, F in enumerate(coarse["groups"]):
            jobs.append(delayed(fit_fine)(Y, pos, ln, rows, sl_, wm, F, list(prevF), cfg, int(seeds[gi]), cm, nbr[gi]))
            prevF += F
        fine = Parallel(n_jobs=min(2, len(jobs)))(jobs)
        for g in fine:
            core._threads(g["critic"], NCPU)
            for fo in g["forests"]:
                core._threads(fo.m, NCPU)
        model["fine"][sl_] = fine; model["rows"][sl_] = rows; model["fj"][sl_] = None
        if cfg.Mf > 1 and G > 1:                      # family tournament for the detail
            sub = rows[rng.permutation(len(rows))[:cfg.jrows]]
            n = len(sub)
            A, D, pm, nD = _ends(Y, pos, ln, sub, sl_, list(range(Y.shape[1])))
            pm[rng.random(n) < cfg.fmask] = np.nan
            tp = pos[sub].astype(float) if wm else None
            real = _dev(Y, sub, sl_, list(range(Y.shape[1])))
            X = [_fjoint(A, D, pm, real, sl_, tp)]
            for _ in range(cfg.jneg):
                dvn = _fgrow(model, sl_, A, D, pm, nD, np.tile(sub, (G, 1)), rng, tp)
                X.append(_fjoint(A, D, pm, dvn, sl_, tp))
            X = np.stack(X, 1).reshape(n * (1 + cfg.jneg), -1)
            Gp = 1 + cfg.jneg
            lab = np.zeros((n, Gp)); lab[:, 0] = 1

            def obj(yt, sc):
                S = sc.reshape(-1, Gp); S = S - S.max(1, keepdims=True)
                p = np.exp(S); p /= p.sum(1, keepdims=True)
                return (p - lab).reshape(-1), np.maximum(p * (1 - p), 1e-6).reshape(-1)
            fj = lgb.LGBMRegressor(objective=obj, n_estimators=cfg.trees, num_leaves=cfg.leaves, learning_rate=cfg.lr,
                                   min_child_samples=cfg.min_child, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=1.0, n_jobs=NCPU, verbose=-1, random_state=seed)
            fj.fit(X, lab.reshape(-1))
            model["fj"][sl_] = fj
    model["fit_sec"] = time.time() - t0
    return model


def sample(model, n, L=24, seed=0, chunk=2000):
    return np.concatenate([_sample(model, min(chunk, n - i), L, seed + 7919 * (i // chunk)) for i in range(0, n, chunk)])


def _sample(model, n, L=24, seed=0):
    cfg, d, Y, cm = model["cfg"], model["d"], model["Y"], model["coarse"]
    kc, pts, wm = cfg.kc, model["pts"], model["wm"]
    cc = cm["cfg"]; hc = cc.h
    rng = np.random.default_rng(seed)
    CM[0] = model["cm"]
    a = np.arange(n)
    # ---- skeleton
    Yc, ct = cm["Y"], model["ctime"]
    G = len(cm["genes"])
    M = cc.M if cm["jc"] is not None else 1
    if wm:                                   # windows data: nothing real is given, the skeleton grows from start genes
        kc = 0
        r0 = np.full(n, -10 ** 9)
        Sk = np.full((n, hc, d), np.nan)
        Hr = np.full((n * M, 2, d), np.nan)
        tpc = np.zeros(n * M)
        B, tws = family._grow(cm, Hr, [], tpc, rng, True)
    else:
        crow = cm["rows"]
        r0 = crow[rng.integers(0, len(crow), n)]
        Sk = np.full((n, kc + hc, d), np.nan)
        for i in range(kc):
            Sk[:, i] = Yc[r0 - kc + i]
        H = np.stack([Sk[:, kc - i] for i in range(1, kc + 1)], 1)
        Hr = np.repeat(H, M, 0)
        tpc = np.zeros(n * M)
        B, tws = family._grow(cm, Hr, [np.repeat(r0 - hc, M)] * G, tpc, rng, False)
    if M > 1:
        sc = cc.jeta * cm["jc"].predict(family._joint(Hr, B, tpc)).reshape(n, M)
        win = (sc + rng.gumbel(size=(n, M))).argmax(1)
    else:
        win = np.zeros(n, int)
    Sk[:, kc:] = B.reshape(n, M, hc, d)[a, win]
    don = [tw.reshape(n, M)[a, win] for tw in tws]
    nI = kc + hc - 1
    src = np.empty((G, n, nI), np.int64)        # where, in the real series, each skeleton interval came from
    for gi in range(G):
        for j in range(nI):
            src[gi, :, j] = ct[r0 - kc + j] if j < kc - 1 else ct[don[gi] + (j - kc)]
    # ---- detail
    W = np.full((n, pts[-1] + 1, d), np.nan)
    W[:, pts] = Sk
    for j in range(nI):
        p0, p1 = int(pts[j]), int(pts[j + 1])
        if p0 >= L:
            break
        s = p1 - p0
        i_ = np.arange(1, s)
        Mf = cfg.Mf if model["fj"][s] is not None else 1
        A = W[:, p0]; D = W[:, p1] - A
        pm = A - W[:, p0 - 1] if j > 0 else np.full_like(A, np.nan)
        nD = W[:, pts[j + 2]] - W[:, p1] if j + 2 <= nI else np.full_like(A, np.nan)
        rep = lambda x: np.repeat(x, Mf, 0)
        tp = np.full(n * Mf, float(p0)) if wm else None
        dv = _fgrow(model, s, rep(A), rep(D), rep(pm), rep(nD), np.repeat(src[:, :, j], Mf, 1), rng, tp)
        if Mf > 1:
            sc = cfg.jeta * model["fj"][s].predict(_fjoint(rep(A), rep(D), rep(pm), dv, s, tp)).reshape(n, Mf)
            win = (sc + rng.gumbel(size=(n, Mf))).argmax(1)
            dv = dv.reshape(n, Mf, s - 1, d)[a, win]
        path = (A[:, None] + D[:, None] * (i_ / s)[None, :, None]) * model["cm"] + dv
        W[:, p0 + 1:p1] = np.clip(path, model["lo"], model["hi"])
    return W[:, :L]
