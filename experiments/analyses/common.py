"""Shared code of width.py, korder.py and lineage.py: tables, cached fits, a traced copy of BREED's sampling pass,
official scores, baseline samples and the figure style. Import this module before anything that loads torch."""
import os, sys, io, glob, json, time, contextlib, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("NCPU", "2")
warnings.filterwarnings("ignore")
sys.path.insert(0, ROOT)
import xgboost, lightgbm            # noqa: F401  (load before torch)
import numpy as np
import pandas as pd
import cloudpickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import Table
from breed import tabular

OUT = os.path.join(ROOT, "results", "analyses")
CACHE = os.path.join(ROOT, "runs", "analyses")          # fitted models and samples
RUNS = os.path.join(ROOT, "runs")                         # baseline draws (scripts/run_baseline.sh)
TABLES = ["adult", "default", "shoppers", "magic", "beijing"]
NICE = {"adult": "Adult", "default": "Default", "shoppers": "Shoppers", "magic": "Magic", "beijing": "Beijing",
        "news": "News", "breed": "BREED (ours)", "tabddpm": "TabDDPM", "tabsyn": "TabSyn", "tabdiff": "TabDiff",
        "tabdlm": "TabDLM", "tabpc": "TabPC", "tabkde": "TabKDE", "real": "Real (train)", "test": "Real (held out)",
        "mates": "Mates only (no critic)"}
COLOR = {"breed": "#d62728", "tabddpm": "#1f77b4", "tabsyn": "#2ca02c", "tabdiff": "#9467bd", "tabdlm": "#ff7f0e",
         "tabpc": "#8c564b", "tabkde": "#7f7f7f", "real": "#000000", "test": "#000000", "mates": "#17becf"}
BASELINES = ["tabddpm", "tabsyn", "tabdiff", "tabdlm", "tabpc", "tabkde"]
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "lines.linewidth": 1.5, "savefig.bbox": "tight", "figure.dpi": 110})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=170)
    plt.close(fig)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def model(name):
    """Table and BREED fit with the paper's settings, cached on disk."""
    os.makedirs(CACHE, exist_ok=True)
    t = Table(name)
    f = os.path.join(CACHE, f"model_{name}.pkl")
    if os.path.exists(f):
        with open(f, "rb") as fh:
            return t, cloudpickle.load(fh)
    cfg = tabular.Config()
    m = tabular.fit(t, cfg, seed=cfg.seed)
    with open(f, "wb") as fh:           # cloudpickle: the tournament objective is a local function
        cloudpickle.dump(m, fh)
    say("fit", name, round(m["fit_sec"], 1), "s")
    return t, m


def breed_samples(name, S=5):
    """S samplings of the training size (same seeds as scripts/run_breed.py)."""
    files = [os.path.join(CACHE, f"{name}_s{s}.csv") for s in range(S)]
    if not all(map(os.path.exists, files)):
        t, m = model(name)
        for s, f in enumerate(files):
            t0 = time.time()
            tabular.sample(m, len(t.train), seed=1000 + s).to_csv(f, index=False)
            open(f + ".sec", "w").write(str(time.time() - t0))
    return [pd.read_csv(f) for f in files]


def baseline_samples(method, name, S=5):
    """First S samplings of a baseline (runs/<method>/<table>/samples, written by scripts/run_baseline.sh)."""
    return [pd.read_csv(os.path.join(RUNS, method, name, "samples", f"s{s}.csv")) for s in range(S)]


def score(name, syn, metrics=("density",)):
    from src.official import evaluate
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return evaluate(name, syn, metrics=metrics)


def trace(mod, n, seed=0, fixed=None, trees=None, project=True):
    """Copy of breed.tabular.sample that also records every tournament.
    fixed: (n x k) encoded values of the first k genes (conditional completion; projections are then off).
    trees: number of boosting rounds of every critic (0 = no critic, a random sibling weighted by the prior).
    Returns (frame, P encoded, info) with info[j] = dict(p=per-lineage selection probabilities, donor=row index)."""
    cfg, Gr, nr, dn = mod["cfg"], mod["Gr"], mod["nr"], mod["dn"]
    rng = np.random.default_rng(seed)
    P = np.zeros((n, mod["d"]))
    order = mod["order"]
    j0 = order[0]
    P[:, j0] = Gr[rng.permutation(np.resize(np.arange(nr), n)), j0]
    k0 = 1
    if fixed is not None:
        k0 = fixed.shape[1]
        P[:, order[:k0]] = fixed
        project = False
    info = {}
    for g in mod["genes"][k0 - 1:]:
        j, prev = g["j"], g["prev"]
        U = P[:, prev]
        extra = {} if trees is None else {"num_iteration": max(trees, 1)}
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
                    lpo = tabular._lp(g["helpers"][f], U, K)
                    base += lpo / len(g["critics"])
                    X = np.c_[Xo, lpo.reshape(-1)]
                if trees != 0:
                    logr += (m.predict(X, raw_score=True, **extra) - off).reshape(n, K) / len(g["critics"])
            lw = cfg.eta * logr + base
            if cfg.cat_project and project:
                target = np.exp(g["prior"]); b = np.zeros(K)
                for _ in range(50):
                    pr = np.exp(lw + b - (lw + b).max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
                    b += np.log((target + 1e-9) / (pr.mean(0) + 1e-9))
                lw = lw + b
            idx = None
        else:
            K = cfg.R
            mates = g["mates"]
            L = mates.leaves(U)
            idx = mates.draw(L, np.repeat(np.arange(n), K), rng).reshape(n, K)
            cand = g["y"][idx]
            hs = [r.predict(U) for r in g["regs"]]
            Xo = np.c_[np.repeat(U, K, 0), cand.reshape(-1)]
            logr = np.zeros((n, K))
            if trees != 0:
                for f, (m, off, raw) in enumerate(g["critics"]):
                    X = np.c_[Xo, cand.reshape(-1) - np.repeat(hs[f], K)] if g["use_res"] else Xo
                    logr += (m.predict(X, **dict(raw, **extra)) - off).reshape(n, K) / len(g["critics"])
            lw = cfg.eta * logr
        win = (lw + rng.gumbel(size=(n, K))).argmax(1)
        P[:, j] = cand[np.arange(n), win]
        w = np.exp(lw - lw.max(1, keepdims=True))
        info[j] = dict(p=(w / w.sum(1, keepdims=True)).astype(np.float32), enum=g["enum"], K=K,
                       donor=None if idx is None else idx[np.arange(n), win])
    Z, C = P[:, :dn].copy(), P[:, dn:].astype(np.int64)
    if cfg.project and dn and project:
        q = (np.arange(n) + 0.5) / n
        for jj in range(dn):
            o = np.argsort(Z[:, jj] + 1e-9 * rng.standard_normal(n), kind="stable")
            Z[o, jj] = np.sort(mod["Zr"][:, jj])[np.minimum((q * nr).astype(int), nr - 1)]
    return mod["enc"].decode(Z, C), P, info


def names(t):
    """Column name of each gene index j."""
    return list(t.num_cols) + list(t.cat_cols)


def binned(t, df, cols=None, q=5):
    """Every column as small integer codes (train quantiles for numbers, train categories, rest merged)."""
    cols = cols or t.columns
    out = np.zeros((len(df), len(cols)), dtype=np.int16)
    for i, c in enumerate(cols):
        if c in t.num_cols:
            edges = np.unique(np.quantile(t.train[c], np.linspace(0, 1, q + 1)[1:-1]))
            out[:, i] = np.searchsorted(edges, df[c].values.astype(float), side="right")
        else:
            top = t.train[c].value_counts().index[:12]
            code = pd.Series(range(len(top)), index=top)
            out[:, i] = df[c].map(code).fillna(len(top)).astype(int).values
    return out


def tvd(a, b):
    """Total variation distance of the joint distribution of the integer columns of a and b."""
    ka = np.zeros(len(a), dtype=np.int64); kb = np.zeros(len(b), dtype=np.int64)
    for i in range(a.shape[1]):
        ka = ka * 32 + a[:, i]; kb = kb * 32 + b[:, i]
    _, inv = np.unique(np.concatenate([ka, kb]), return_inverse=True)
    pa = np.bincount(inv[:len(ka)], minlength=inv.max() + 1) / len(ka)
    pb = np.bincount(inv[len(ka):], minlength=inv.max() + 1) / len(kb)
    return 0.5 * np.abs(pa - pb).sum()
