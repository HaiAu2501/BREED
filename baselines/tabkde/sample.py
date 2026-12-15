"""TabKDE sampling (upstream perturb_vector_with_partial_resampling_with_DCP + decoding): as many rows as the training
split. Each row resamples a training row in copula space and moves it by a random direction u ~ N(0, Cov(Z)),
|u| = 1, scaled by a radius r >= 0 from the fitted mixture. Coordinates that leave [0, 1] are moved again with a new
direction (rescaled by the norm of the previous direction on them); with one coordinate left the previous direction is
reversed once, and if that fails the row starts over with a new radius. Codes go back through the inverse empirical
CDFs, the standardisation and the category ranks.

Change: all rows are processed at once (vectors instead of a Python loop per row and per cell); every row
follows upstream's procedure, the random draws come in another order.

usage: python sample.py --table magic --out s0.csv [--work runs/tabkde/magic] [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common


def radii(gmm, m):
    """m draws r >= 0 from the 1-D mixture (upstream redraws negative ones)."""
    w, mu, sd = gmm.weights_, gmm.means_[:, 0], np.sqrt(gmm.covariances_.reshape(-1))
    r = np.empty(m)
    todo = np.arange(m)
    while len(todo):
        c = np.random.choice(len(w), size=len(todo), p=w)
        r[todo] = np.random.normal(mu[c], sd[c])
        todo = todo[r[todo] < 0]
    return r


def perturb(X, gmm):
    n, d = X.shape
    Sigma = np.cov(X.T)
    direction = lambda m: (lambda u: u / np.linalg.norm(u, axis=1, keepdims=True))(
        np.random.multivariate_normal(np.zeros(d), Sigma, size=m))
    out = np.empty((n, d))
    todo = np.arange(n)  # rows that (re)start: new radius, all coordinates to place
    while len(todo):
        x = X[todo].astype(np.float64)
        m = len(todo)
        r = radii(gmm, m)
        xp = np.zeros((m, d))
        outside = np.ones((m, d), dtype=bool)
        norm = np.ones(m)
        flag = np.zeros(m, dtype=bool)
        u = np.zeros((m, d))
        live = np.arange(m)
        failed = []
        while len(live):
            dead = flag[live]  # the reversed direction did not bring the last coordinate back: start over
            failed.extend(live[dead])
            live = live[~dead]
            one = outside[live].sum(1) == 1
            flag[live[one]] = True
            u[live[one]] *= -1
            fresh = live[~one]
            if len(fresh):
                u[fresh] = direction(len(fresh))
            o = outside[live]
            step = x[live] + (norm[live] * r[live])[:, None] * u[live]
            xp[live] = np.where(o, step, xp[live])
            o = (xp[live] < 0) | (xp[live] > 1)
            outside[live] = o
            norm[live] = np.sqrt((np.where(o, u[live], 0) ** 2).sum(1))
            done = ~o.any(1)
            out[todo[live[done]]] = xp[live[done]]
            live = live[~done]
        todo = todo[np.array(failed, dtype=int)]
    return out


def decode(Z, model, info):
    S = model['sorted']
    n = len(S)
    ecdf = np.arange(1, n + 1) / n
    enc = np.stack([np.interp(Z[:, j], ecdf, S[:, j]) for j in range(S.shape[1])], axis=1)  # inverse empirical CDF
    df = pd.DataFrame(model['scaler'].inverse_transform(enc), columns=model['columns'])
    for col, mapping in model['maps'].items():
        back = {code: cat for cat, code in mapping.items()}
        lo, hi = min(back), max(back)
        df[col] = df[col].round().astype(int).clip(lo, hi).map(back)
    return df[info['column_names']]


if __name__ == '__main__':
    p = common.sample_parser()
    args = p.parse_args()
    work = common.work_dir('tabkde', args.table, args.work)
    info = common.load_info(args.table)
    with open(os.path.join(work, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    for seed, path in common.draws(args):
        common.seed_all(seed)
        t0 = time.time()
        Z = model['Z']
        X = Z[np.random.randint(0, len(Z), common.sample_size(args.table))]  # = DataFrame.sample(n, replace=True)
        decode(perturb(X, model['gmm']), model, info).to_csv(path, index=False)
        print(f'{len(X)} rows in {time.time() - t0:.1f} s -> {path}')
