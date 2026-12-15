"""Analyses of generated tables, one synthetic table (draw 0) per method and table, same encoding for every method,
edges and levels from the real training rows. Each analysis writes results/cost/<name>.json.
BREED draw 0 = breed/tabular.py, default Config, fit seed 0, sampling seed 1000 (runs/cost/breed, from timing.py);
baselines = runs/<method>/<table>/samples/s0.csv (scripts/run_baseline.sh). Table.finalize (clip, integer rounding, known categories) is
applied to every method. usage (repo root): python -m experiments.cost.analyze"""
import json, os, sys, time, warnings
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from src.data import Table

OUT, RUN = "results/cost", "runs/cost"
TABLES = ["adult", "default", "shoppers", "magic", "beijing", "news", "diabetes"]
METHODS = ["breed", "tabddpm", "tabsyn", "tabdiff", "tabdlm", "tabpc", "tabkde", "smote"]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def path(m, name):
    return f"{RUN}/breed/{name}.csv" if m == "breed" else f"runs/{m}/{name}/samples/s0.csv"


def load(t, m):
    if m == "train":
        return t.train
    if m == "test":
        return t.test
    return t.finalize(pd.read_csv(path(m, t.name)))


def edges10(t, c):
    return np.unique(np.quantile(t.train[c].astype(float), np.linspace(0, 1, 11)[1:-1]))


def numbin(t, df, c):
    return np.searchsorted(edges10(t, c), df[c].astype(float).values, side="right")


def tvd1(a, b, k):
    if len(a) == 0:
        return 1.0
    return 0.5 * np.abs(np.bincount(a, minlength=k) / len(a) - np.bincount(b, minlength=k) / len(b)).sum()


# ---------------------------------------------------------------- analyses
def a_cond(t, s):
    pairs = {}
    nb = {x: (numbin(t, s, x), numbin(t, t.test, x), len(edges10(t, x)) + 1) for x in t.num_cols}
    for c in t.cat_cols:
        vc = t.train[c].astype(str).value_counts()
        if len(vc) < 2:
            continue
        sc, rc = s[c].astype(str).values, t.test[c].astype(str).values
        for x in t.num_cols:
            a, b, k = nb[x]
            vals = [tvd1(a[sc == g], b[rc == g], k) for g in vc.index[:2] if (rc == g).any()]
            if vals:
                pairs[f"{c}|{x}"] = float(np.mean(vals))
    return dict(mean=float(np.mean(list(pairs.values()))) if pairs else None, pairs=pairs)


def pca_enc(t, df):
    parts = []
    for c in t.num_cols:
        r = t.train[c].astype(float)
        parts.append(((df[c].astype(float).values - r.mean()) / (r.std() or 1.0))[:, None])
    for c in t.cat_cols:
        lev = np.array(sorted(t.train[c].astype(str).unique()))
        parts.append((df[c].astype(str).values[:, None] == lev[None, :]).astype(float))
    return np.hstack([x.astype(np.float32) for x in parts])      # Diabetes has ~2300 one-hot columns


def a_pca(t, s):
    X = pca_enc(t, t.train)
    p = PCA(2, svd_solver="covariance_eigh").fit(X)
    R = p.transform(X)
    lo, hi = np.quantile(R, 0.005, 0), np.quantile(R, 0.995, 0)
    ex = [np.linspace(lo[k], hi[k], 31) for k in range(2)]

    def grid(df):
        P = p.transform(pca_enc(t, df))
        H = np.histogram2d(np.clip(P[:, 0], lo[0], hi[0]), np.clip(P[:, 1], lo[1], hi[1]), ex)[0]
        return H / H.sum()
    G, Gt = grid(s), grid(t.test)
    out = dict(tvd=float(0.5 * np.abs(G - Gt).sum()))
    if t.name in ("adult", "default", "beijing"):
        out.update(grid=np.round(G, 7).tolist(), edges=[e.tolist() for e in ex], test_grid=np.round(Gt, 7).tolist(),
                   train_grid=np.round(grid(t.train), 7).tolist(), explained=p.explained_variance_ratio_.tolist())
    return out


def a_rare(t, s):
    logs, miss, levels = [], [], {}
    for c in t.cat_cols:
        rv = t.train[c].astype(str).value_counts()
        sv = s[c].astype(str).value_counts()
        for v, k in rv.items():
            if k / len(t.train) >= 0.01:
                continue
            fr, fs = k / len(t.train), sv.get(v, 0) / len(s)
            # half a row of pseudo-count, so that a missing level has a finite ratio
            e = abs(np.log((sv.get(v, 0) + 0.5) / len(s)) - np.log(fr))
            logs.append(e); miss.append(fs == 0)
            levels[f"{c}={v}"] = dict(real=float(fr), syn=float(fs))
    if not logs:
        return dict(n_levels=0, abs_log_ratio=None, missing=None, levels={})
    return dict(n_levels=len(logs), abs_log_ratio=float(np.mean(logs)), missing=float(np.mean(miss)), levels=levels)


def a_tails(t, s):
    cols = {}
    qs = [0.01, 0.05, 0.95, 0.99]
    for c in t.num_cols:
        r = t.train[c].astype(float)
        iqr = r.quantile(0.75) - r.quantile(0.25)
        scale, how = (iqr, "iqr") if iqr > 0 else (r.std() or 1.0, "std")
        q = np.quantile(s[c].astype(float), qs)
        cols[c] = dict(scale=how,
                       vs_test=(np.abs(q - np.quantile(t.test[c].astype(float), qs)) / scale).tolist(),
                       vs_train=(np.abs(q - np.quantile(r, qs)) / scale).tolist())
    out = dict(columns=cols)
    for k in ("vs_test", "vs_train"):
        v = np.array([x[k] for x in cols.values()])
        out[k] = dict(mean=float(v.mean()), median=float(np.median(v.mean(1))),
                      by_quantile=dict(zip(["q01", "q05", "q95", "q99"], v.mean(0).tolist())))
    return out


def rows_as_keys(t, df):
    """rows rounded to the number of decimals of the real column"""
    out = {}
    for c in t.columns:
        if c in t.num_cols:
            r = t.train[c].astype(float).values
            d = next((d for d in range(9) if np.allclose(np.round(r, d), r, rtol=0, atol=10.0 ** -(d + 3))), 8)
            out[c] = np.round(df[c].astype(float).values, d) + 0.0
        else:
            out[c] = df[c].astype(str).str.strip().values
    return pd.util.hash_pandas_object(pd.DataFrame(out), index=False).values


def job(j):
    m, name = j
    t = Table(name)
    s = load(t, m)
    out = dict(rows=len(s))
    if m != "train":
        out["rare"] = a_rare(t, s)
        out["copies"] = float(np.isin(rows_as_keys(t, s), rows_as_keys(t, t.train)).mean())
    if m != "test":
        out["cond"] = a_cond(t, s)
        out["pca"] = a_pca(t, s)
        out["tails"] = a_tails(t, s)
    say("done", m, name)
    return m, name, out


def save(name, obj):
    json.dump(obj, open(f"{OUT}/{name}.json", "w"))
    say("saved", name)


def main():
    jobs = [(m, n) for n in TABLES for m in METHODS + ["train", "test"] if m in ("train", "test") or os.path.exists(path(m, n))]
    jobs.sort(key=lambda j: -["magic", "shoppers", "adult", "beijing", "default", "diabetes", "news"].index(j[1]))
    say(len(jobs), "jobs")
    with Pool(10) as p:
        res = p.map(job, [j for j in jobs if j[1] != "diabetes"], chunksize=1)
    with Pool(3) as p:                              # Diabetes is large in memory: three at a time
        res += p.map(job, [j for j in jobs if j[1] == "diabetes"], chunksize=1)
    meta = dict(tables=TABLES, methods=sorted({m for m, _, _ in res}, key=(METHODS + ["train", "test"]).index))
    for key in ("cond", "pca", "rare", "tails", "copies"):
        d = {}
        for m, n, o in res:
            if key in o:
                d.setdefault(m, {})[n] = o[key]
        save(key, dict(meta, results=d))


if __name__ == "__main__":
    main()
