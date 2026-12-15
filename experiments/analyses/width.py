"""Width wall (Prop. 1): one generation of selection on whole rows of column noise against BREED, on the first w
columns of News and Default. usage (repo root): python -m experiments.analyses.width   -> results/analyses/width.json"""
import json
from experiments.analyses.common import *
import lightgbm as lgb

WIDTHS = {"news": [4, 8, 12, 16, 24, 32, 48], "default": [4, 6, 9, 12, 18, 24]}


def trend_err(t, a, b, cols):
    """Mean pair-trend error in %, as in the SDMetrics report: correlation for two numbers, else the joint
    frequency table (numbers in 10 equal-width bins of the real column)."""
    codes, err = [{}, {}], []
    for c in cols:
        for k, df in enumerate((a, b)):
            if c in t.num_cols:
                e = np.linspace(t.train[c].min(), t.train[c].max(), 11)[1:-1]
                codes[k][c] = np.searchsorted(e, df[c].values.astype(float), side="right")
            else:
                codes[k][c] = pd.Categorical(df[c], categories=np.sort(t.train[c].unique())).codes
    for i, c in enumerate(cols):
        for d in cols[i + 1:]:
            if c in t.num_cols and d in t.num_cols:
                r = [np.nan_to_num(np.corrcoef(x[c].values.astype(float), x[d].values.astype(float))[0, 1]) for x in (a, b)]
                err.append(abs(r[0] - r[1]) / 2)
            else:
                pair = [np.c_[codes[k][c], codes[k][d]] for k in (0, 1)]
                err.append(tvd(pair[0], pair[1]))
    return 100 * float(np.mean(err))


def whole_row(t, cols, n, lam=4, seed=0):
    """Offspring: every column drawn from its training marginal. Critic: trees, real against offspring. Survivors:
    n offspring drawn in proportion to the estimated density ratio."""
    rng = np.random.default_rng(seed)
    enc = tabular.RankEncoder(t, seed)
    Z, C = enc.encode(t.train)
    nm = list(t.num_cols) + list(t.cat_cols)
    G = np.concatenate([Z, C.astype(float)], 1)[:, [nm.index(c) for c in cols]]
    noise = lambda m: np.stack([G[rng.integers(0, len(G), m), j] for j in range(G.shape[1])], 1)
    Xn = noise(len(G))
    fold = rng.integers(0, 2, len(G)); fn = rng.integers(0, 2, len(Xn))
    cat = [i for i, c in enumerate(cols) if c in t.cat_cols]
    critics = []
    for f in (0, 1):
        m = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.1, min_child_samples=40, verbose=-1,
                               n_jobs=2, random_state=seed + f)
        X = np.concatenate([G[fold == f], Xn[fn == f]])
        m.fit(X, np.r_[np.ones((fold == f).sum()), np.zeros((fn == f).sum())], categorical_feature=cat)
        critics.append((m, np.log((fold == f).sum() / (fn == f).sum())))
    off = noise(lam * n)
    lr = sum(m.predict(off, raw_score=True) - o for m, o in critics) / 2
    w = np.exp(lr - lr.max()); w /= w.sum()
    pick = rng.choice(len(off), n, p=w)
    S = off[pick]
    full = {}
    for i, c in enumerate(cols):
        if c in t.num_cols:
            j = list(t.num_cols).index(c)
            k = np.minimum(np.searchsorted(enc.qhi[j], enc.norm.cdf(S[:, i]), side="left"), len(enc.vals[j]) - 1)
            full[c] = enc.vals[j][k]
        else:
            full[c] = enc.cats[c][S[:, i].astype(int)]
    ess = 1.0 / (w ** 2).sum() / len(w)
    return pd.DataFrame(full), float(ess), float(len(np.unique(pick)) / n)


res = {}
for name, widths in WIDTHS.items():
    t, mod = model(name)
    syn = breed_samples(name, 3)
    _, _, info = trace(mod, 4000, seed=1)
    nm = names(t)
    share = {nm[j]: float(np.mean(1.0 / (i["p"] ** 2).sum(1)) / i["K"]) for j, i in info.items()}  # ESS / R per gene
    rows = []
    for w in widths:
        cols = t.columns[:w]
        ws, ess, uniq = whole_row(t, cols, len(t.train))
        g = [share[c] for c in cols if c in share]
        r = dict(w=w, whole_trend=trend_err(t, t.train, ws, cols), whole_ess=ess, whole_unique=uniq,
                 breed_trend=float(np.mean([trend_err(t, t.train, s, cols) for s in syn])),
                 breed_ess_mean=float(np.mean(g)), breed_ess_min=float(np.min(g)),
                 floor_trend=trend_err(t, t.train, t.train.sample(len(t.train), replace=True, random_state=0), cols))
        rows.append(r)
        say(name, {k: round(v, 5) for k, v in r.items()})
    res[name] = rows
    json.dump(res, open(os.path.join(OUT, "width.json"), "w"))
