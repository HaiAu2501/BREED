"""TabDLM sampling (cell tokens): as many rows as the training split, 50 joint reverse steps, batches of 4096 rows.
As upstream, a row with a missing value is dropped and rows are drawn until there are enough; numerical columns are
mapped back through their quantile transforms and rounded to the precision of the training column, integer-coded and
True / False categorical columns get their type back.

usage: python sample.py --table magic --out s0.csv [--gpu 0] [--work runs/tabdlm/magic] [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import math
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common
from train import SEED, Table, build


def real_precision(col, coverage=0.999):
    """Smallest k such that >= 99.9% of the training values have at most k decimals (upstream)."""
    s = pd.to_numeric(col, errors='coerce').dropna()
    if s.empty:
        return None
    if np.all(np.isclose(s % 1, 0)):
        return 0
    dec = col.dropna().astype(str).str.split('.').str[1].fillna('').str.len()
    return next((k for k in range(int(dec.max()) + 1) if float((dec <= k).mean()) >= coverage), int(dec.max()))


def value_type(values):
    vals = {str(v).strip() for v in values if not pd.isna(v)}
    if vals and vals <= {'True', 'False'}:
        return 'bool'
    try:
        if vals and all(float(v).is_integer() for v in vals):
            return 'int'
    except ValueError:
        pass
    return 'str'


if __name__ == '__main__':
    p = common.sample_parser()
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--steps', type=int, default=50)
    args = p.parse_args()
    work = common.work_dir('tabdlm', args.table, args.work)
    device = common.device_of(args.gpu)
    compile_on, bf16 = common.speedups(device)

    table = Table(args.table)
    with open(os.path.join(work, 'vocab.pkl'), 'rb') as f:
        assert pickle.load(f) == table.vocab, 'the checkpoint was trained on other categorical values'
    model = build(table, device)
    model.load_state_dict(torch.load(os.path.join(work, 'model.pt'), map_location=device))
    model.eval()
    model.dlm.bf16 = bf16
    if compile_on:
        model.hidden = torch.compile(model.hidden, mode='reduce-overhead')  # CUDA graphs, one per batch shape

    for seed, path in common.draws(args):
        common.seed_all(SEED if seed is None else seed)
        n = common.sample_size(args.table)
        batch = min(args.batch, n)
        parts, have, t0 = [], 0, time.time()
        while have < n:
            drawn = [model.sample(batch, args.steps) for _ in range(math.ceil((n - have) / batch))]
            x_num = torch.cat([d[0] for d in drawn]).cpu().numpy()
            cat = torch.cat([d[1] for d in drawn]).cpu().numpy()
            df = pd.DataFrame({c: table.qt[c].inverse_transform(x_num[:, [j]]).ravel() for j, c in enumerate(table.num_cols)},
                              index=range(len(cat)))
            for j, c in enumerate(table.cat_cols):
                df[c] = [table.original[j][table.vocab[j][k]] for k in cat[:, j]]
            df = df[table.names].dropna()
            parts.append(df)
            have += len(df)
            print(f'{have}/{n} rows, {time.time() - t0:.1f} s', flush=True)
        df = pd.concat(parts, ignore_index=True)[:n]
        for c in table.num_cols:
            k = real_precision(table.train[c])
            if k is not None:
                df[c] = df[c].round(k)
        for c in table.cat_cols:
            t = value_type(table.train[c].unique())
            if t == 'int':
                df[c] = pd.to_numeric(df[c]).round().astype('int64')
            elif t == 'bool':
                df[c] = df[c].astype(str).str.strip().map({'True': True, 'False': False}).astype('boolean')
        df.to_csv(path, index=False)
        print(f'{n} rows in {time.time() - t0:.1f} s -> {path}')
