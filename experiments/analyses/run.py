"""CPU analyses of BREED (breed/tabular.py), each writing results/analyses/<name>.json.
usage (repo root): NCPU=8 python -m experiments.analyses.run <name[,name..]|all> [tables]
marginals       real vs BREED histograms of every column (one sampling)
associations    pairwise Cramer's V of all columns (numbers in 10 quantile bins), real vs BREED
pca_view        PCA of encoded rows (fit on real), density grids of real, BREED and BREED without selection
per_gene        selection strength of each tournament (1 - ESS/K) against the drop of the column's association error
closest_record  histograms of synthetic-to-train, synthetic-to-holdout, holdout-to-train distances
categories      frequencies of every categorical column, real vs BREED (rare levels; run marginals first)
cost            fit and sampling seconds against rows, columns and CPU cores
conditionals    a number within the two largest groups of a category, with and without selection"""
import copy, json, os, sys, time
import numpy as np
import pandas as pd
from src.data import Table
from breed import tabular as B

OUT = "results/analyses"
os.makedirs(OUT, exist_ok=True)
T6 = ["adult", "default", "shoppers", "magic", "beijing", "news"]


def save(name, obj):
    json.dump(obj, open(f"{OUT}/{name}.json", "w"))
    print("saved", name, flush=True)


def fit(t, **kw):
    cfg = B.Config()
    cfg.verbose = False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return B.fit(t, cfg, seed=0)


def draw(model, n, seed=1000, log=None, **kw):
    m = dict(model)
    m["cfg"] = copy.copy(model["cfg"])
    for k, v in kw.items():
        setattr(m["cfg"], k, v)
    return B.sample(m, n, seed=seed, log=log)


def bins(t, df, c, k=10, edges=None):
    """quantile-bin codes of a numerical column (edges from the real rows) or codes of a categorical one"""
    if c in t.num_cols:
        if edges is None:
            edges = np.unique(np.quantile(t.train[c].astype(float), np.linspace(0, 1, k + 1)[1:-1]))
        return np.searchsorted(edges, df[c].astype(float).values, side="right"), edges
    lev = {v: i for i, v in enumerate(sorted(t.train[c].astype(str).unique()))}
    return np.array([lev.get(v, len(lev)) for v in df[c].astype(str).values]), None


def cramers_v(a, b):
    tab = pd.crosstab(a, b).values.astype(float)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    n = tab.sum()
    e = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / n
    chi2 = ((tab - e) ** 2 / np.maximum(e, 1e-12)).sum()
    return float(np.sqrt(chi2 / n / (min(tab.shape) - 1)))


def assoc(t, df):
    cols = t.columns
    codes = {}
    for c in cols:
        codes[c] = bins(t, df, c, edges=bins(t, t.train, c)[1])[0]
    d = len(cols)
    M = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            M[i, j] = M[j, i] = cramers_v(codes[cols[i]], codes[cols[j]])
    return M


def encode01(t, df):
    """numbers scaled to [0, 1] by the real range, categories one-hot (the DCR space of the benchmark)"""
    parts = []
    for c in t.num_cols:
        lo, hi = t.train[c].min(), t.train[c].max()
        parts.append(((df[c].astype(float).values - lo) / max(hi - lo, 1e-12))[:, None])
    for c in t.cat_cols:
        lev = sorted(t.train[c].astype(str).unique())
        parts.append((df[c].astype(str).values[:, None] == np.array(lev)[None, :]).astype(float))
    return np.hstack(parts)


# ---------------------------------------------------------------- experiments
def marginals(tables):
    """marginals + category frequencies (categories reads the same sampling)"""
    res = {}
    for name in tables:
        t = Table(name)
        syn = draw(fit(t), len(t.train))
        syn.to_csv(f"{OUT}/e1_{name}.csv", index=False)
        cols = {}
        for c in t.num_cols:
            r = t.train[c].astype(float).values
            e = np.histogram_bin_edges(r, 40)
            cols[c] = dict(kind="num", edges=e.tolist(), real=np.histogram(r, e)[0].tolist(),
                           syn=np.histogram(np.clip(syn[c].astype(float), e[0], e[-1]), e)[0].tolist())
        for c in t.cat_cols:
            rv = t.train[c].astype(str).value_counts()
            sv = syn[c].astype(str).value_counts()
            cols[c] = dict(kind="cat", levels=rv.index.tolist(), real=rv.values.tolist(),
                           syn=[int(sv.get(k, 0)) for k in rv.index])
        res[name] = dict(n=len(t.train), target=t.target, cols=cols)
    save("marginals", res)


def associations(tables):
    res = {}
    for name in tables:
        t = Table(name)
        p = f"{OUT}/e1_{name}.csv"
        syn = pd.read_csv(p) if os.path.exists(p) else draw(fit(t), len(t.train))
        res[name] = dict(cols=t.columns, real=assoc(t, t.train).tolist(), syn=assoc(t, syn).tolist())
    save("associations", res)


def pca_view(tables):
    from sklearn.decomposition import PCA
    res = {}
    for name in tables:
        t = Table(name)
        model = fit(t)
        enc = lambda df: encode01(t, df)[:, :len(t.num_cols)] if len(t.num_cols) > 2 else encode01(t, df)
        X = enc(t.train)  # numerical columns only where there are enough of them: one-hot blocks would dominate
        pca = PCA(2, random_state=0).fit(X)
        R = pca.transform(X)
        lo, hi = np.quantile(R, 0.005, 0), np.quantile(R, 0.995, 0)
        ex = [np.linspace(lo[k], hi[k], 61) for k in range(2)]
        grid = lambda P: np.histogram2d(np.clip(P[:, 0], lo[0], hi[0]), np.clip(P[:, 1], lo[1], hi[1]), ex)[0].tolist()
        out = dict(edges=[e.tolist() for e in ex], real=grid(R))
        for tag, kw in (("breed", {}), ("blind", dict(eta=0.0))):
            out[tag] = grid(pca.transform(enc(draw(model, len(t.train), **kw))))
        res[name] = out
    save("pca_view", res)


def per_gene(tables):
    res = []
    for name in tables:
        t = Table(name)
        m = fit(t)
        names = list(t.num_cols) + list(t.cat_cols)
        A = assoc(t, t.train)
        err, log = {}, []
        for tag, kw in (("on", {}), ("off", dict(eta=0.0))):
            S = assoc(t, draw(m, len(t.train), log=log if tag == "on" else None, **kw))
            err[tag] = np.abs(S - A).sum(1) / (len(t.columns) - 1)  # mean association error of each column
        # selection strength of each tournament: 1 - effective number of siblings / number of siblings
        gains = {r["col"]: (r["K"], 1 - r["ess"] / r["K"]) for r in log}
        for k, c in enumerate(t.columns):
            j = names.index(c)
            g = gains.get(j)
            res.append(dict(table=name, col=c, kind="num" if c in t.num_cols else "cat", first=int(j == m["order"][0]),
                            target=int(c == t.target), K=None if g is None else g[0], sel=None if g is None else g[1],
                            err_on=float(err["on"][k]), err_off=float(err["off"][k])))
    save("per_gene", res)


def closest_record(tables):
    from sklearn.neighbors import NearestNeighbors
    res = {}
    for name in tables:
        td = Table(name + "_dcr")
        syn = draw(fit(td), len(td.train))
        Xtr, Xho, Xs = encode01(td, td.train), encode01(td, td.test), encode01(td, syn)
        nn_tr = NearestNeighbors(n_neighbors=2, metric="manhattan", n_jobs=-1).fit(Xtr)
        nn_ho = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(Xho)
        s_tr = nn_tr.kneighbors(Xs, 1)[0][:, 0]
        s_ho = nn_ho.kneighbors(Xs)[0][:, 0]
        h_tr = nn_tr.kneighbors(Xho, 1)[0][:, 0]
        r_tr = nn_tr.kneighbors(Xtr, 2)[0][:, 1]  # real training row to its nearest other training row
        hi = np.quantile(np.r_[s_tr, s_ho, h_tr], 0.99)
        e = np.linspace(0, hi, 50)
        h = lambda v: np.histogram(np.clip(v, 0, hi), e)[0].tolist()
        res[name] = dict(edges=e.tolist(), syn_train=h(s_tr), syn_hold=h(s_ho), hold_train=h(h_tr), train_train=h(r_tr),
                         dcr=float(np.mean(s_tr < s_ho)), exact=float(np.mean(s_tr < 1e-9)),
                         exact_hold=float(np.mean(h_tr < 1e-9)),
                         med=dict(syn_train=float(np.median(s_tr)), hold_train=float(np.median(h_tr))))
        print(name, res[name]["dcr"], res[name]["exact"], flush=True)
    save("closest_record", res)


def categories(tables):
    """category frequencies from the marginals samplings (run marginals first)"""
    res = {}
    for name in tables:
        t = Table(name)
        syn = pd.read_csv(f"{OUT}/e1_{name}.csv")
        for c in t.cat_cols:
            rv = t.train[c].astype(str).value_counts(normalize=True)
            sv = syn[c].astype(str).value_counts(normalize=True)
            res[f"{name}:{c}"] = dict(real=rv.values.tolist(), syn=[float(sv.get(k, 0.0)) for k in rv.index],
                                      unseen=float(1 - sv[sv.index.isin(rv.index)].sum()))
    save("categories", res)


def cost(_tables):
    res = dict(rows=[], cols=[], cores=[])
    t = Table("adult")
    for f in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
        tt = copy.copy(t)
        tt.train = t.train.sample(frac=f, random_state=0).reset_index(drop=True)
        m = fit(tt)
        t0 = time.time(); draw(m, len(tt.train)); s = time.time() - t0
        res["rows"].append(dict(n=len(tt.train), fit=m["fit_sec"], sample=s))
        print(res["rows"][-1], flush=True)
    t = Table("news")
    rest = [c for c in t.columns if c != t.target]
    for k in (6, 12, 24, 36, len(rest)):
        keep = rest[:k] + [t.target]
        tt = copy.copy(t)
        tt.train, tt.test = t.train[keep], t.test[keep]
        tt.columns = keep
        tt.num_cols = [c for c in t.num_cols if c in keep]
        tt.cat_cols = [c for c in t.cat_cols if c in keep]
        tt.int_cols = [c for c in t.int_cols if c in keep]
        m = fit(tt)
        t0 = time.time(); draw(m, len(tt.train)); s = time.time() - t0
        res["cols"].append(dict(d=len(keep), fit=m["fit_sec"], sample=s))
        print(res["cols"][-1], flush=True)
    t = Table("magic")
    for c in (1, 2, 4, 8):
        B.NCPU = c
        m = fit(t)
        t0 = time.time(); draw(m, len(t.train)); s = time.time() - t0
        res["cores"].append(dict(cores=c, fit=m["fit_sec"], sample=s))
        print(res["cores"][-1], flush=True)
    save("cost", res)


COND = [("adult", "age", "relationship"), ("default", "LIMIT_BAL", "EDUCATION"), ("magic", "Alpha", "class"),
        ("beijing", "TEMP", "cbwd")]


def conditionals(_tables):
    """conditional distributions: a numerical column within the two largest groups of a categorical column,
    real vs BREED vs BREED without selection (the critic is what builds this dependence)"""
    res = []
    for name, num, cat in COND:
        t = Table(name)
        m = fit(t)
        syn = dict(breed=draw(m, len(t.train)), blind=draw(m, len(t.train), eta=0.0))
        groups = t.train[cat].astype(str).value_counts().index[:2].tolist()
        v = t.train[num].astype(float)
        e = np.linspace(v.quantile(0.01), v.quantile(0.99), 31)
        out = dict(table=name, num=num, cat=cat, groups=groups, edges=e.tolist())
        for tag, df in [("real", t.train)] + list(syn.items()):
            out[tag] = [np.histogram(np.clip(df.loc[df[cat].astype(str) == g, num].astype(float), e[0], e[-1]), e)[0].tolist()
                        for g in groups]
        res.append(out)
        print(name, num, cat, flush=True)
    save("conditionals", res)


DEFAULT = dict(marginals=T6, associations=["adult", "default", "news"], pca_view=["adult", "default", "beijing"],
               per_gene=T6,
               closest_record=["adult", "default", "magic"], categories=["adult", "default", "shoppers", "beijing"],
               cost=[], conditionals=[])

if __name__ == "__main__":
    which = sys.argv[1]
    exps = list(DEFAULT) if which == "all" else which.split(",")
    for e in exps:
        tables = sys.argv[2].split(",") if len(sys.argv) > 2 else DEFAULT[e]
        t0 = time.time()
        globals()[e](tables)
        print(f"== {e} done in {time.time() - t0:.0f}s", flush=True)
