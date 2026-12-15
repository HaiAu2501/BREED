"""BREED: rows are grown gene by gene (one column per tournament); no generator is trained.
Fit (once, on real rows only): for gene j a bagged forest maps a prefix to the gene, and the mates of
a row are the training rows that share one of its leaves. Every training row is the survivor of a
tournament against its leave-one-out mates, and a boosted-tree critic is trained with the loss of that
tournament (softmax over the kin group). Genes are independent jobs and are fit in parallel, so one
fit serves any number of samplings.
Sample (pure inference): each lineage draws R candidate values for the next gene from the mates of its
prefix, and the critic picks one sibling per lineage (Gumbel-max tournament). Categorical genes with
at most max_enum values are enumerated; the target gene gets a helper classifier prior; a final rank
projection restores every marginal.
API: fit(table, cfg, seed), sample(model, n, seed), generate(table, n, cfg, seed), Config."""
import os
import time
import numpy as np
import lightgbm as lgb
from joblib import Parallel, delayed
from src.data import RankEncoder

NCPU = int(os.environ.get("NCPU", "4"))


class Config:
    R = 16
    ptrees = 30
    pleaves = 4095
    pmin = 5
    pcol = 1.0           # column share per proposal tree
    max_enum = 64
    trees = 200
    leaves = 31
    lr = 0.1
    min_child = 40
    folds = 2
    neg = 2
    resid = 1
    cat_helper = 2       # helper classifier prior: 0 none, 1 all enumerated genes, 2 target only
    htrees = 150
    cat_project = 1
    project = 1
    eta = 1.0
    seed = 0
    verbose = True


def _clf(cfg, seed, n_est=None):
    return lgb.LGBMClassifier(n_estimators=n_est or cfg.trees, num_leaves=cfg.leaves, learning_rate=cfg.lr,
                              min_child_samples=cfg.min_child, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=seed)


def _reg(seed):
    return lgb.LGBMRegressor(n_estimators=100, num_leaves=31, learning_rate=0.1, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=1, verbose=-1,
                             random_state=seed)


class Mates:
    """Bagged forest prefix -> gene; a mate of a prefix is a training row sharing one of its leaves."""

    def __init__(self, X, y, cfg, seed):
        self.m = lgb.LGBMRegressor(boosting_type="rf", n_estimators=cfg.ptrees, num_leaves=cfg.pleaves,
                                   min_child_samples=cfg.pmin, subsample=0.632, subsample_freq=1,
                                   colsample_bytree=cfg.pcol, n_jobs=1, verbose=-1, random_state=seed)
        self.m.fit(X, y, categorical_feature=[])
        L = self.leaves(X)
        self.T = L.shape[1]
        self.n = len(X)
        self.order, self.start, self.count = [], [], []
        for t in range(self.T):
            self.order.append(np.argsort(L[:, t], kind="stable").astype(np.int32))
            c = np.bincount(L[:, t])
            self.count.append(c); self.start.append(np.r_[0, np.cumsum(c)[:-1]])
        self.L_train = L

    def leaves(self, X):
        return self.m.predict(X, pred_leaf=True).astype(np.int32).reshape(len(X), -1)

    def draw(self, L, rows, rng, exclude=None):
        """Index of one mate for each entry of rows (indices into L). exclude: own training index."""
        t = rng.integers(0, self.T, len(rows))
        out = np.empty(len(rows), np.int64)
        for tt in range(self.T):
            sel = np.where(t == tt)[0]
            if len(sel) == 0:
                continue
            l = L[rows[sel], tt]
            ok = l < len(self.count[tt])
            l = np.where(ok, l, 0)
            c = self.count[tt][l]
            off = np.minimum((rng.random(len(sel)) * c).astype(np.int64), np.maximum(c - 1, 0))
            pick = self.order[tt][self.start[tt][l] + off]
            if exclude is not None:
                same = pick == exclude[sel]
                if same.any():
                    off2 = (off[same] + 1 + (rng.random(int(same.sum())) * np.maximum(c[same] - 1, 1)).astype(np.int64)) % np.maximum(c[same], 1)
                    pick[same] = self.order[tt][self.start[tt][l[same]] + off2]
                    still = pick == exclude[sel]
                    pick[still] = rng.integers(0, self.n, int(still.sum()))
            bad = ~ok | (c == 0)
            pick[bad] = rng.integers(0, self.n, int(bad.sum()))
            out[sel] = pick
        return out


def fit_gene(Gr, j, prev, is_cat, K_cat, is_tgt, fr, cfg, seed):
    """Everything the tournament for gene j needs, fit on real prefixes only."""
    rng = np.random.default_rng(seed)
    s = lambda: int(rng.integers(1 << 30))
    nr = len(Gr)
    cols = list(prev) + [j]
    cat_idx = [i for i, c in enumerate(cols) if is_cat[c]]
    cat_prev = [i for i, c in enumerate(prev) if is_cat[c]]
    U, y = Gr[:, prev], Gr[:, j]
    enum = bool(is_cat[j] and K_cat <= cfg.max_enum)
    g = dict(j=j, prev=list(prev), enum=enum, critics=[], regs=[], helpers=[], y=y)
    t0 = time.time()
    if enum:
        K = K_cat
        g["K"] = K
        g["prior"] = np.log(np.bincount(y.astype(int), minlength=K) / nr + 1e-12)
        use_h = cfg.cat_helper == 1 or (cfg.cat_helper == 2 and is_tgt)
        g["use_h"] = use_h
        for f in range(cfg.folds):
            tr, te = fr != f, fr == f
            Xp = Gr[tr][:, cols]
            Un = np.repeat(U[tr], cfg.neg, 0)
            if use_h:
                yh = y[te].astype(int)
                present = np.unique(yh)
                h = _clf(cfg, s(), cfg.htrees)
                h.fit(U[te], yh, categorical_feature=cat_prev)
                hp = (h, present)
                lpn = _lp(hp, Un, K)
                xn = (lpn + rng.gumbel(size=lpn.shape)).argmax(1).astype(float)
                lpp = _lp(hp, Xp[:, :-1], K)
                Xp = np.c_[Xp, lpp[np.arange(len(Xp)), Xp[:, -1].astype(int)]]
                Xn = np.c_[Un, xn, lpn[np.arange(len(Un)), xn.astype(int)]]
                g["helpers"].append(hp)
            else:
                xn = y[rng.integers(0, nr, len(Un))]
                Xn = np.c_[Un, xn]
            m = _clf(cfg, s())
            m.fit(np.concatenate([Xp, Xn]), np.r_[np.ones(len(Xp)), np.zeros(len(Xn))], categorical_feature=cat_idx)
            g["critics"].append((m, float(np.log(len(Xp) / len(Xn))), dict(raw_score=True)))
    else:
        mates = Mates(U, y, cfg, s())
        g["mates"] = mates
        use_res = bool(cfg.resid and not is_cat[j])
        g["use_res"] = use_res
        oof = np.zeros(nr)
        regs = []
        if use_res:
            for f in range(cfg.folds):
                te = fr == f
                r = _reg(s()); r.fit(U[te], y[te], categorical_feature=cat_prev)
                regs.append(r)
                oof[~te] += r.predict(U[~te]) / (cfg.folds - 1)
            g["regs"] = regs
            g["dev"] = y - oof          # out-of-fold deviation of every training row
        for f in range(cfg.folds):
            tr = np.where(fr != f)[0]

            def group(rows, G):
                """Rows x G candidates: column 0 is the real value, the rest come from leave-one-out mates."""
                a = np.repeat(rows, G - 1)
                mi = mates.draw(mates.L_train, a, rng, exclude=a)
                xn = y[mi]
                hu = regs[f].predict(U[rows]) if use_res else None
                x = np.c_[y[rows], xn.reshape(len(rows), G - 1)].reshape(-1)
                X = np.c_[np.repeat(U[rows], G, 0), x]
                if use_res:
                    X = np.c_[X, x - np.repeat(hu, G)]
                return X

            G = 1 + cfg.neg
            X = group(tr, G)
            lab = np.zeros((len(tr), G)); lab[:, 0] = 1

            def obj(yt, sc):
                S = sc.reshape(-1, G); S = S - S.max(1, keepdims=True)
                p = np.exp(S); p /= p.sum(1, keepdims=True)
                return (p - lab).reshape(-1), np.maximum(p * (1 - p), 1e-6).reshape(-1)
            m = lgb.LGBMRegressor(objective=obj, n_estimators=cfg.trees, num_leaves=cfg.leaves, learning_rate=cfg.lr,
                                  min_child_samples=cfg.min_child, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.9, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=s())
            m.fit(X, lab.reshape(-1), categorical_feature=cat_idx)
            g["critics"].append((m, 0.0, {}))
        mates.L_train = None
    g["fit_sec"] = time.time() - t0
    return g


def _lp(hp, X, K):
    h, present = hp
    pr = np.full((len(X), K), 1e-6)
    pr[:, present] = np.maximum(h.predict_proba(X).reshape(len(X), -1), 1e-6)
    return np.log(pr / pr.sum(1, keepdims=True))


def _threads(m, k):
    m.set_params(n_jobs=k)
    return m


def fit(table, cfg=None, seed=0):
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    enc = RankEncoder(table, seed)
    Zr, Cr = enc.encode(table.train)
    nr, dn, dc = len(Zr), Zr.shape[1], Cr.shape[1]
    ncat = enc.n_cats()
    Gr = np.concatenate([Zr, Cr.astype(float)], 1)
    d = dn + dc
    is_cat = np.r_[np.zeros(dn, bool), np.ones(dc, bool)]
    pos = {c: i for i, c in enumerate(table.columns)}
    names = list(table.num_cols) + list(table.cat_cols)
    order = sorted(range(d), key=lambda j: pos[names[j]])
    tgt = names.index(table.target)
    fr = rng.integers(0, cfg.folds, nr)
    seeds = rng.integers(1 << 30, size=d)
    t0 = time.time()
    jobs = [delayed(fit_gene)(Gr, j, order[:k], is_cat, int(ncat[j - dn]) if is_cat[j] else 0, j == tgt, fr, cfg,
                              int(seeds[k])) for k, j in enumerate(order) if k > 0]
    # widest prefixes first so the long jobs do not queue behind each other at the end
    genes = Parallel(n_jobs=NCPU)(jobs[::-1])[::-1]
    for g in genes:
        for m, _, _ in g["critics"]:
            _threads(m, NCPU)
        for r in g["regs"]:
            _threads(r, NCPU)
        for h, _ in g["helpers"]:
            _threads(h, NCPU)
        if not g["enum"]:
            _threads(g["mates"].m, NCPU)
    return dict(enc=enc, Zr=Zr, Gr=Gr, order=order, genes=genes, dn=dn, d=d, nr=nr, cfg=cfg,
                fit_sec=time.time() - t0)


def sample(model, n, seed=0, log=None):
    cfg, Gr, nr, dn = model["cfg"], model["Gr"], model["nr"], model["dn"]
    rng = np.random.default_rng(seed)
    P = np.zeros((n, model["d"]))
    j0 = model["order"][0]
    P[:, j0] = Gr[rng.permutation(np.resize(np.arange(nr), n)), j0]
    t0 = time.time()
    for g in model["genes"]:
        j, prev = g["j"], g["prev"]
        U = P[:, prev]
        if g["enum"]:
            K = g["K"]
            cand = np.tile(np.arange(K, dtype=float), (n, 1))
            Xo = np.c_[np.repeat(U, K, 0), cand.reshape(-1)]
            logr = np.zeros((n, K)); base = np.tile(g["prior"], (n, 1))
            if g["use_h"]:
                base = np.zeros((n, K))
            for f, (m, off, raw) in enumerate(g["critics"]):
                X = Xo
                if g["use_h"]:
                    lpo = _lp(g["helpers"][f], U, K)
                    base += lpo / len(g["critics"])
                    X = np.c_[Xo, lpo.reshape(-1)]
                logr += (m.predict(X, raw_score=True) - off).reshape(n, K) / len(g["critics"])
            lw = cfg.eta * logr + base
            if cfg.cat_project:
                target = np.exp(g["prior"]); b = np.zeros(K)
                for _ in range(50):
                    pr = np.exp(lw + b - (lw + b).max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
                    b += np.log((target + 1e-9) / (pr.mean(0) + 1e-9))
                lw = lw + b
        else:
            K = cfg.R
            mates = g["mates"]
            L = mates.leaves(U)
            idx = mates.draw(L, np.repeat(np.arange(n), K), rng).reshape(n, K)
            cand = g["y"][idx]
            hs = [r.predict(U) for r in g["regs"]]
            Xo = np.c_[np.repeat(U, K, 0), cand.reshape(-1)]
            logr = np.zeros((n, K))
            for f, (m, off, raw) in enumerate(g["critics"]):
                X = np.c_[Xo, cand.reshape(-1) - np.repeat(hs[f], K)] if g["use_res"] else Xo
                logr += (m.predict(X, **raw) - off).reshape(n, K) / len(g["critics"])
            lw = cfg.eta * logr
        win = (lw + rng.gumbel(size=(n, K))).argmax(1)
        P[:, j] = cand[np.arange(n), win]
        if log is not None:
            w = np.exp(lw - lw.max(1, keepdims=True))
            log.append(dict(col=int(j), K=int(K), ess=float((w.sum(1) ** 2 / (w ** 2).sum(1)).mean()),
                            sec=time.time() - t0))
    Z, C = P[:, :dn].copy(), P[:, dn:].astype(np.int64)
    if cfg.project and dn:
        q = (np.arange(n) + 0.5) / n
        for jj in range(dn):
            o = np.argsort(Z[:, jj] + 1e-9 * rng.standard_normal(n), kind="stable")
            Z[o, jj] = np.sort(model["Zr"][:, jj])[np.minimum((q * nr).astype(int), nr - 1)]
    return model["enc"].decode(Z, C)


def generate(table, n, cfg=None, seed=0, log=None):
    model = fit(table, cfg, seed)
    t0 = time.time()
    out = sample(model, n, seed, log)
    if (cfg or Config()).verbose:
        print(f"fit {model['fit_sec']:.0f}s sample {time.time()-t0:.0f}s", flush=True)
    return out

