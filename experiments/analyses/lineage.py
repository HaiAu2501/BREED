"""Genealogy of generated rows: every numerical gene of a BREED row is copied from a donor training row (its mate
that won the tournament). How many different donors build one row, how much can one donor give, and how evenly the
training rows serve as donors. Categorical genes with few values are enumerated and have no donor.
usage (repo root): python -m experiments.analyses.lineage   -> results/analyses/lineage.json"""
import json
from experiments.analyses.common import *

res = {}
for name in TABLES + ["news"]:
    t, mod = model(name)
    n = len(t.train)
    _, _, info = trace(mod, n, seed=1000)
    D = np.stack([i["donor"] for i in info.values() if i["donor"] is not None], 1)   # rows x donor genes
    g = D.shape[1]
    S = np.sort(D, 1)
    distinct = 1 + (np.diff(S, axis=1) != 0).sum(1)
    top = np.ones(n, int); run = np.ones(n, int)
    for k in range(1, g):
        run = np.where(S[:, k] == S[:, k - 1], run + 1, 1)
        top = np.maximum(top, run)
    load = np.sort(np.bincount(D.ravel(), minlength=mod["nr"]))
    lorenz = np.r_[0, np.cumsum(load) / load.sum()]
    gini = float(1 - 2 * np.trapz(lorenz, dx=1 / len(load)))
    res[name] = dict(n=n, donor_genes=g, distinct_hist=np.bincount(distinct, minlength=g + 1).tolist(),
                     top_hist=np.bincount(top, minlength=g + 1).tolist(),
                     mean_distinct_share=float(np.mean(distinct / g)), mean_top_share=float(np.mean(top / g)),
                     half_from_one=float(np.mean(top > g / 2)), rows_used=float(np.mean(load > 0)), gini=gini,
                     lorenz=lorenz[:: max(1, len(lorenz) // 200)].tolist())
    say(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()
               if k in ("donor_genes", "mean_distinct_share", "mean_top_share", "half_from_one", "rows_used", "gini")})
    json.dump(res, open(os.path.join(OUT, "lineage.json"), "w"))
