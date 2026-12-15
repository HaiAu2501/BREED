"""BREED-TS, family tournament. On top of the linked genes (genes.py: segments of linkage groups
inherited from kin, a critic per group judges the junction), a lineage grows M complete candidate
segments (all groups) and a joint critic picks the survivor. The joint critic is fit once on real
series: every real segment must win against segments grown from its own real past by the group
tournaments (leave-one-out), softmax tournament loss. It supplies what group-wise kin cannot:
agreement between groups over the whole segment."""
import copy
import time
import numpy as np
import lightgbm as lgb
from breed import tabular as core
from breed.timeseries import genes
from breed.timeseries.genes import _blocks, _cand, _prefix, _ctx

NCPU = core.NCPU


class Config(genes.Config):
    M = 8            # candidate segments per lineage in the family tournament
    jneg = 3
    jrows = 15000
    jeta = 1.0
    link = 0.3
    h = 12
    eta = 3.0


def _grow(model, H, par, t0, rng, start):
    """One segment for every lineage: group after group, kin candidates, group tournament."""
    cfg, Y, d = model["cfg"], model["Y"], model["d"]
    k, h, m, R = cfg.k, cfg.h, cfg.m, cfg.R
    n = len(H); a = np.arange(n)
    Bk = np.full((n, h, d), np.nan)
    tws = []
    rows = model["srows"] if start else model["rows"]
    whole = bool(start and cfg.whole)
    dons = [p + h for p in par[:1]] if whole else []      # whole mode: windows this lineage already took genes from
    for gi in range(len(model["genes"])):
        g = model["starts"][gi] if start else model["genes"][gi]
        F = model["genes"][gi]["F"]
        last = H[:, 0][:, F]
        if g is None:
            tw = rows[rng.integers(0, len(rows), n)]
        else:
            prevF = g["prevF"]
            Cl = Bk[:, 0][:, prevF]; Ce = Bk[:, h - 1][:, prevF]
            if whole:
                Cm_ = Bk[:, 1:][:, :, prevF].reshape(n, -1)
            else:
                Cm_ = np.c_[Cl - H[:, 0][:, prevF], Ce, Ce - Cl]
                if len(g.get("nbi", ())) and not start:
                    Cm_ = np.c_[Cm_, Bk[:, :, prevF][:, :, g["nbi"]].reshape(n, -1)]
            U = _prefix(H[:, :, F], Cl, Cm_)
            if not start:
                if model["wm"]:
                    U = np.c_[U, t0]
                U = np.c_[U, _ctx(H, model["cx"])]
            Uf = U
            U = np.c_[U, H[:, 0]]
            mi = np.empty((n, R), np.int64); LV = {}
            for q, fo in enumerate(g["forests"]):
                sl = np.arange(q, R, cfg.nf)
                if len(sl):
                    LV[q] = fo.leaves(Uf)
                    mi[:, sl] = fo.draw(LV[q], np.repeat(a, len(sl)), rng).reshape(n, len(sl))
            tm = rows[mi.reshape(-1)]
            lc = np.repeat(last, R, 0).reshape(n, R, len(F)).copy()
            lc[:, :int(round(cfg.plevel * R))] = np.nan
            if model["lev"][gi]:
                lc[:] = np.nan
            lc = lc.reshape(n * R, len(F))
            sl = None
            if cfg.pbend > 0 and not start and not model["lev"][gi]:
                sl = np.full((n, R, len(F)), np.nan)
                nb = int(round(cfg.pbend * R))
                sl[:, R - nb:] = (last - H[:, 1][:, F])[:, None, :]
                sl = sl.reshape(n * R, len(F))
            Braw = _blocks(Y, tm, h, F, lc, sl)
            ban = np.zeros((n, R), bool) if whole else np.abs(tm.reshape(n, R) - (par[gi] + h)[:, None]) < h
            for dn in dons:                    # no second gene from a window the lineage already inherited from
                ban |= np.abs(tm.reshape(n, R) - dn[:, None]) < h
            Bm = np.clip(Braw, model["lo"][F], model["hi"][F])
            # the critic judges the candidate as carried (it was fit on unclipped kin); only the survivor is clipped
            X = np.c_[np.repeat(U, R, 0), _cand(np.repeat(H, R, 0), Bm, F, m)]
            lw = cfg.eta * g["critic"].predict(X).reshape(n, R)
            if cfg.loo:
                lw = np.where(ban, -1e9, lw)
            win = (lw + rng.gumbel(size=(n, R))).argmax(1)
            tw = tm.reshape(n, R)[a, win]
            Bk[:, :, F] = Bm.reshape(n, R, h, len(F))[a, win]
        tws.append(tw)
        if whole:
            dons.append(tw)
        if g is None:
            Bk[:, :, F] = np.clip(_blocks(Y, tw, h, F, last), model["lo"][F], model["hi"][F])
    return Bk, tws


def _joint(H, B, tpos):
    l = H[:, 0]
    return np.c_[l, l - H[:, 1], l - H[:, -1], np.nanmax(H, 1) - np.nanmin(H, 1) if not np.isnan(H).all() else H[:, 0], B[:, 0], B[:, 0] - l, B[:, -1], B[:, -1] - B[:, 0], B.max(1) - B.min(1),
                 np.abs(np.diff(B, axis=1)).mean(1), tpos]


def fit(seqs, cfg=None, seed=0):
    cfg = cfg or Config()
    t0 = time.time()
    model = genes.fit(seqs, cfg, seed)
    rng = np.random.default_rng(seed + 1)
    Y, k, h, d = model["Y"], cfg.k, cfg.h, model["d"]
    G = len(model["genes"])
    model["jc"] = None
    model["pos"] = np.concatenate([np.arange(len(s)) for s in seqs])
    if cfg.M > 1 and G > 1:
        pos = np.concatenate([np.arange(len(s)) for s in seqs])
        Xs, ns = [], 0
        model["pos"] = pos
        for start in ((True,) if cfg.whole else (False,)):
            rows = model["srows"] if start else model["rows"]
            sub = rows[rng.permutation(len(rows))[:cfg.jrows]]
            n = len(sub)
            H = np.stack([Y[sub - i] for i in range(1, k + 1)], 1)
            if start:
                H[:] = np.nan
            tp = pos[sub] if model["wm"] else np.zeros(n)
            real = Y[sub[:, None] + np.arange(h)[None]]
            X = [_joint(H, real, tp)]
            for _ in range(cfg.jneg):
                B, _t = _grow(model, H, [sub - h] * G, tp, rng, start)
                X.append(_joint(H, B, tp))
            Xs.append(np.stack(X, 1).reshape(n * (1 + cfg.jneg), -1)); ns += n
        X = np.concatenate(Xs)
        Gp = 1 + cfg.jneg
        lab = np.zeros((ns, Gp)); lab[:, 0] = 1

        def obj(yt, sc):
            S = sc.reshape(-1, Gp); S = S - S.max(1, keepdims=True)
            p = np.exp(S); p /= p.sum(1, keepdims=True)
            return (p - lab).reshape(-1), np.maximum(p * (1 - p), 1e-6).reshape(-1)
        jc = lgb.LGBMRegressor(objective=obj, n_estimators=cfg.trees, num_leaves=cfg.leaves, learning_rate=cfg.lr,
                               min_child_samples=cfg.min_child, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=1.0, n_jobs=NCPU, verbose=-1, random_state=seed)
        jc.fit(X, lab.reshape(-1))
        model["jc"] = jc
    model["fit_sec"] = time.time() - t0
    return model


def sample(model, n, L=24, seed=0, chunk=2000):
    """Lineages are independent, so they are grown in chunks to bound memory."""
    return np.concatenate([_sample(model, min(chunk, n - i), L, seed + 7919 * (i // chunk)) for i in range(0, n, chunk)])


def _sample(model, n, L=24, seed=0):
    """A window starts from a seed of k real steps; everything after it is grown by tournaments."""
    cfg, d, Y = model["cfg"], model["d"], model["Y"]
    k, h = cfg.k, cfg.h
    rng = np.random.default_rng(seed)
    G = len(model["genes"])
    M = cfg.M if model["jc"] is not None else 1
    W = np.full((n, L + h, d), np.nan)
    rows = model["rows"]
    if model["wm"]:
        rows = rows[model["pos"][rows] == k]
    r0 = rows[rng.integers(0, len(rows), n)]
    for i in range(k):
        W[:, i] = Y[r0 - k + i]
    par = [r0 - h for _ in range(G)]            # the seed's own continuation is banned too
    a = np.arange(n)
    t0 = k
    while t0 < L:
        H = np.stack([W[:, t0 - i] for i in range(1, k + 1)], 1)
        Hr = np.repeat(H, M, 0)
        tp = np.full(n * M, float(t0)) if model["wm"] else np.zeros(n * M)
        B, tws = _grow(model, Hr, [np.repeat(p, M) for p in par], tp, rng, False)
        if M > 1:
            sc = cfg.jeta * model["jc"].predict(_joint(Hr, B, tp)).reshape(n, M)
            win = (sc + rng.gumbel(size=(n, M))).argmax(1)
        else:
            win = np.zeros(n, int)
        W[:, t0:t0 + h] = B.reshape(n, M, h, d)[a, win]
        nxt = t0 + h
        if model["wm"] and nxt < L and nxt + h > L:
            nxt = max(L - h, t0 + 1)         # windows data: a segment may only start where real ones do
        par = [tw.reshape(n, M)[a, win] - (h - (nxt - t0)) for tw in tws]
        t0 = nxt
    return W[:, :L]
