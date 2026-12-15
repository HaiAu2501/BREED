"""TabKDE (Alishahi et al., arXiv:2605.17642; github.com/tabkde/tabkde-main, commit 9d9e6cc, no licence file) fit,
with upstream's defaults for the TabKDE method:

1. data-aware encoding: numbers stay, each category (and the numerical columns upstream forces to categories on
   Shoppers and Beijing) gets the rank of the summed first principal component of the standardised numerical columns
   over its rows; then every column is standardised;
2. copula encoding: each column becomes its rank / n (ties: average rank, truncated to an integer as upstream);
3. the kernel radius: in 100 random halvings of the training rows, the distances from each held-out row to its nearest
   row of the other half; a 1-D Gaussian mixture with 1..10 components is fitted to them and the one with the lowest
   BIC is kept.

Changes (same quantities): nearest-row distances by chunked torch.cdist on the GPU (upstream: KDTree on the
CPU, cdist on a GPU), no plots, one pickle with everything sample.py needs.

usage: python train.py --table magic [--gpu 0] [--work runs/tabkde/magic]"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common

FORCED_TO_CAT = {'shoppers': ['SpecialDay', 'ProductRelated', 'Informational'], 'beijing': ['Is', 'Ir', 'Iws']}


def rank_map(df, col, v):
    """Categories ranked 1..K by the sum of v over their rows."""
    sums = {c: np.sum(v[np.where(df[col] == c)[0]]) for c in df[col].unique()}
    return {c: rank + 1 for rank, (c, _) in enumerate(sorted(sums.items(), key=lambda item: item[1]))}


def encode(df, info):
    """Upstream DataProcessor.fit (rank encoding, principal-component base vector, standardisation)."""
    names = info['column_names']
    cat_cols = [names[i] for i in info['cat_col_idx']]
    num_cols = [names[i] for i in info['num_col_idx']]
    (num_cols if info['task_type'] == 'regression' else cat_cols).extend(names[i] for i in info['target_col_idx'])
    work_cols = cat_cols + FORCED_TO_CAT.get(common.base_table(info['name']), [])
    v = None
    if num_cols:  # without numerical columns: upstream's fallback (codes 1..K in sorted order)
        v = PCA(n_components=1).fit_transform(StandardScaler().fit_transform(df[num_cols]))
    enc = df[names].copy()
    maps = {}
    for col in work_cols:
        maps[col] = (rank_map(enc, col, v) if v is not None else
                     {c: k for k, c in enumerate(df[col].astype('category').cat.categories, start=1)})
        enc[col] = df[col].map(maps[col]).astype(float)
    enc = enc.astype(float)
    scaler = StandardScaler()
    enc[:] = scaler.fit_transform(enc)
    return enc, maps, scaler


def nearest_distances(A, B, device, chunk=4096):
    B = torch.as_tensor(B, dtype=torch.float32, device=device)
    out = [torch.cdist(torch.as_tensor(A[i:i + chunk], dtype=torch.float32, device=device), B,
                       compute_mode='donot_use_mm_for_euclid_dist').min(dim=1).values
           for i in range(0, len(A), chunk)]
    return torch.cat(out).cpu().numpy()


def fit_radius(Z, device, repeats=100, max_components=10):
    """Gaussian mixture (lowest BIC) of held-out-to-train nearest distances over random halvings."""
    n = len(Z)
    m = int(n * 0.5)
    d = []
    for _ in range(repeats):
        Zs = Z[np.random.permutation(n)]  # = DataFrame.sample(frac=1) with the global numpy generator
        d.append(nearest_distances(Zs[m:], Zs[:m], device))
    d = np.concatenate(d).reshape(-1, 1)
    print(f'mixture fit on {len(d)} distances', flush=True)
    models = [GaussianMixture(n_components=k).fit(d) for k in range(1, max_components + 1)]
    bic = [g.bic(d) for g in models]
    print('BIC-optimal components:', int(np.argmin(bic)) + 1)
    return models[int(np.argmin(bic))]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    args = p.parse_args()
    work = common.work_dir('tabkde', args.table, args.work)
    device = common.device_of(args.gpu)
    info = common.load_info(args.table)
    t0 = time.time()

    df = pd.read_csv(os.path.join(common.data_dir(args.table), 'train.csv'))
    enc, maps, scaler = encode(df, info)
    ranks = enc.rank(method='average').astype(int) / len(enc)  # copula encoding
    gmm = fit_radius(ranks.to_numpy(), device)
    Z = ranks.to_numpy().astype(np.float32)  # sample.py resamples these; upstream reloads them as float32
    model = dict(columns=list(enc.columns), maps=maps, scaler=scaler, Z=Z,
                 sorted=np.sort(enc.to_numpy(), axis=0), gmm=gmm)
    with open(os.path.join(work, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)
    print(f'fit: {time.time() - t0:.1f} s')
