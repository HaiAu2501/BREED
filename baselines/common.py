"""Shared by the baselines: the tables, their preprocessing and small training helpers.

Preprocessing is the one TabSyn, TabDDPM, TabDiff, TabKDE and SMOTE all copy from TabDDPM's `lib/data.py`
(github.com/yandex-research/tab-ddpm, MIT): mean imputation of missing numbers, quantile normalisation
(QuantileTransformer to a normal, n_quantiles = clip(rows / 30, 10, 1000), seed 0), ordinal codes for the categories
(a category only the test split has gets max + 1), and the target joined to the categorical block (classification) or
to the numerical block (regression) as the first column. TabDiff's integer dequantisation is an option. Only the
options the baselines use are kept.

Paths: data/<table>/ holds the shared split (data/process.py); every baseline writes its checkpoints to a work
folder, runs/<method>/<table>/ unless --work says otherwise.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import sklearn.preprocessing
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def data_dir(table):
    return os.path.join(ROOT, 'data', table)


def load_info(table):
    with open(os.path.join(data_dir(table), 'info.json')) as f:
        return json.load(f)


def base_table(table):
    """The table whose per-table settings apply: the info's 'base' if given, a DCR split's table."""
    base = load_info(table).get('base', table)
    return base[:-4] if base.endswith('_dcr') else base


def work_dir(method, table, work=None):
    path = work or os.path.join(ROOT, 'runs', method, table)
    os.makedirs(path, exist_ok=True)
    return path


def device_of(gpu):
    return torch.device(f'cuda:{gpu}' if torch.cuda.is_available() and gpu >= 0 else 'cpu')


def speedups(device):
    """TF32 matmuls; compilation and bf16 only on a GPU (BREED_TF32=0 / BREED_COMPILE=0 / BREED_BF16=0 turn them off)."""
    tf32 = os.environ.get('BREED_TF32', '1') == '1'
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    cuda = device.type == 'cuda'
    return (cuda and os.environ.get('BREED_COMPILE', '1') == '1',
            cuda and os.environ.get('BREED_BF16', '1') == '1')


def sample_parser():
    """Arguments of every sample.py. --out is one CSV, or with --draws S a folder that receives s<k>.csv for
    k = first, first + stride, ... < S (draws split over GPUs) and the time of each draw in s<k>.sec; a draw
    that already has its s<k>.sec is skipped (run_baseline.sh removes them when the model is retrained)."""
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--work', default=None)
    p.add_argument('--seed', type=int, default=None, help='seed of a single draw; draw k of --draws uses seed k')
    p.add_argument('--draws', type=int, default=None)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--stride', type=int, default=1)
    return p


def draws(args):
    """(seed, csv path) of each draw the arguments ask for; the model is loaded once for all of them."""
    if args.draws is None:
        yield args.seed, args.out
        return
    os.makedirs(args.out, exist_ok=True)
    for k in range(args.first, args.draws, args.stride):
        if os.path.exists(os.path.join(args.out, f's{k}.sec')):  # finished earlier with this checkpoint (resume)
            continue
        t0 = time.time()
        yield k, os.path.join(args.out, f's{k}.csv')
        with open(os.path.join(args.out, f's{k}.sec'), 'w') as f:
            f.write(f'{time.time() - t0:.1f}')


def seed_all(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


def n_rows(n):
    """Rows of a draw: as many as the training split (BREED_SAMPLE_PROPORTION=p draws n / p: short test runs only)."""
    return max(1, n // int(os.environ.get('BREED_SAMPLE_PROPORTION', 1)))


def sample_size(table):
    """Rows of a draw of this table: the training rows, or the number the table's info gives
    as 'sample_num'."""
    info = load_info(table)
    return n_rows(info.get('sample_num', info['train_num']))


def budget():
    """BREED_BUDGET = fraction of the official training length (equal-compute experiment of the paper); 1 = official."""
    return float(os.environ.get('BREED_BUDGET', 1))


def max_epochs(default):
    """Epochs (or steps) to train: the official number times BREED_BUDGET, or BREED_MAX_EPOCHS (short test runs and speed
    checks). Schedules that depend on the length (annealing, cosine decay) follow the shortened length."""
    if 'BREED_MAX_EPOCHS' in os.environ:
        return int(os.environ['BREED_MAX_EPOCHS'])
    return max(1, round(default * budget())) if default else default


# ----------------------------------------------------------------------------------------------------- tables
class Table:
    """X_num / X_cat / y: dicts with 'train' and 'test' arrays after preprocessing; num_transform, int_transform and
    cat_transform invert it."""


class Dequantizer:
    """TabDiff: integer columns get noise before normalisation (only 'none' and 'round' are used here: no noise;
    'round' rounds them back)."""

    def __init__(self, dist, cols, factor):
        self.dist, self.cols, self.factor = dist, cols, factor

    def transform(self, X):
        x = X[:, self.cols]
        if self.dist == 'uniform':
            X[:, self.cols] = x + np.random.uniform(size=x.shape) * self.factor
        elif self.dist == 'beta':
            X[:, self.cols] = x + np.random.beta(self.factor, self.factor, size=x.shape) - 0.5
        return X

    def inverse_transform(self, X):
        x = X[:, self.cols]
        if self.dist == 'uniform':
            X[:, self.cols] = np.floor(x)
        elif self.dist in ('beta', 'round'):
            X[:, self.cols] = np.rint(x)
        return X


def _read(path, split):
    load = lambda name: (np.load(os.path.join(path, f'{name}_{split}.npy'), allow_pickle=True)
                         if os.path.exists(os.path.join(path, f'{name}_{split}.npy')) else None)
    return load('X_num'), load('X_cat'), load('y')


def _concat_y(X, y):
    return y.reshape(-1, 1) if X is None else np.concatenate([y.reshape(-1, 1), X], axis=1)


def load_table(table, cat_encoding=None, concat=True, normalization='quantile', dequant=None, int_dequant_factor=0.0,
               y_only=False, drop_empty=False):
    """TabDDPM's make_dataset + transform_dataset with the settings of the baselines (seed 0). drop_empty: a block
    without columns (Magic has no categorical column) is treated as absent (SMOTE)."""
    path = data_dir(table)
    info = load_info(table)
    regression = info['task_type'] == 'regression'
    has = lambda name: os.path.exists(os.path.join(path, f'{name}_train.npy'))
    X_num = {} if has('X_num') else None
    X_cat = {} if has('X_cat') else None
    y = {}
    for split in ['train', 'test']:
        xn, xc, yy = _read(path, split)
        if y_only:
            xn, xc = xn[:, :0], xc[:, :0]
        if X_num is not None:
            X_num[split] = _concat_y(xn, yy) if (concat and regression) else xn
        if X_cat is not None:
            X_cat[split] = _concat_y(xc, yy) if (concat and not regression) else xc
        y[split] = yy
    if drop_empty:
        X_num = None if X_num is not None and X_num['train'].shape[1] == 0 else X_num
        X_cat = None if X_cat is not None and X_cat['train'].shape[1] == 0 else X_cat

    D = Table()
    D.task_type, D.num_transform, D.int_transform, D.cat_transform = info['task_type'], None, None, None
    if X_num is not None:  # missing numbers -> training mean
        masks = {k: np.isnan(v.astype(float)) for k, v in X_num.items()}
        if any(m.any() for m in masks.values()):
            mean = np.nanmean(X_num['train'].astype(float), axis=0)
            for k, v in X_num.items():
                rows, cols = np.where(masks[k])
                v[rows, cols] = np.take(mean, cols)
        else:
            print('No NaNs in numerical features, skipping')
        int_cols = [] if y_only else info.get('int_col_idx_wrt_num', [])
        if int_cols and dequant is not None:
            D.int_transform = Dequantizer(dequant, int_cols, int_dequant_factor)
            X_num = {k: D.int_transform.transform(v) for k, v in X_num.items()}
        if normalization is not None and all(v.shape[1] > 0 for v in X_num.values()):
            X_num, D.num_transform = _normalize(X_num, normalization)
    if X_cat is not None:
        if all(v.shape[1] > 0 for v in X_cat.values()):
            X_cat, is_num, D.cat_transform = _encode(X_cat, cat_encoding)
            if is_num:  # one-hot: the codes join the numerical block
                X_num = X_cat if X_num is None else {k: np.hstack([X_num[k], X_cat[k]]) for k in X_num}
                X_cat = None
        else:
            X_cat = {k: v.astype(np.int64) for k, v in X_cat.items()}
    if regression:  # y_policy 'default'
        mean, std = float(y['train'].mean()), float(y['train'].std())
        y = {k: (v - mean) / std for k, v in y.items()}
    D.X_num, D.X_cat, D.y = X_num, X_cat, y
    return D


def _normalize(X, normalization):
    if normalization == 'quantile':
        f = sklearn.preprocessing.QuantileTransformer(
            output_distribution='normal', n_quantiles=max(min(X['train'].shape[0] // 30, 1000), 10),
            subsample=int(1e9), random_state=0)
    elif normalization == 'standard':
        f = sklearn.preprocessing.StandardScaler()
    else:
        f = sklearn.preprocessing.MinMaxScaler()
    f.fit(X['train'])
    return {k: f.transform(v) for k, v in X.items()}, f


def _encode(X, encoding):
    """Ordinal codes (unseen test categories -> max + 1), or one-hot (float32) when encoding == 'one-hot'."""
    if encoding == 'one-hot':
        f = sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
        f.fit(X['train'])
        return {k: f.transform(v) for k, v in X.items()}, True, f
    unknown = np.iinfo('int64').max - 3
    f = sklearn.preprocessing.OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=unknown,
                                             dtype='int64').fit(X['train'])
    X = {k: f.transform(v) for k, v in X.items()}
    top = X['train'].max(axis=0)
    for k in X:
        if k != 'train':
            for j in range(X[k].shape[1]):
                X[k][X[k][:, j] == unknown, j] = top[j] + 1
    return X, False, f


def categories_of(X_cat_train):
    return None if X_cat_train is None else [len(set(X_cat_train[:, j])) for j in range(X_cat_train.shape[1])]


def preprocess(table, inverse=False, **kw):
    """TabSyn's preprocess(): ((X_num train, test), (X_cat train, test), categories, d_numerical[, inverses])."""
    D = load_table(table, **kw)
    X_num = (D.X_num['train'], D.X_num['test'])
    X_cat = (D.X_cat['train'], D.X_cat['test'])
    out = (X_num, X_cat, categories_of(X_cat[0]), X_num[0].shape[1])
    if not inverse:
        return out
    num_inv = D.num_transform.inverse_transform if D.num_transform is not None else np.asarray
    cat_inv = D.cat_transform.inverse_transform if D.cat_transform is not None else (lambda x: x)
    if 'dequant' in kw:
        int_inv = D.int_transform.inverse_transform if D.int_transform is not None else (lambda x: x)
        return out + (num_inv, int_inv, cat_inv)
    return out + (num_inv, cat_inv)


def to_dataframe(syn_num, syn_cat, syn_target, info):
    """Columns back in the table's order and names (TabSyn's recover_data + rename)."""
    import pandas as pd
    num, cat = info['num_col_idx'], info['cat_col_idx']
    pos = {int(k): v for k, v in info['idx_mapping'].items()}
    names = {int(k): v for k, v in info['idx_name_mapping'].items()}
    df = pd.DataFrame()
    for i in range(len(num) + len(cat) + len(info['target_col_idx'])):
        if i in set(num):
            df[i] = syn_num[:, pos[i]]
        elif i in set(cat):
            df[i] = syn_cat[:, pos[i] - len(num)]
        else:
            df[i] = syn_target[:, pos[i] - len(num) - len(cat)]
    return df.rename(columns=names)


# ----------------------------------------------------------------------------------------------------- training
class GPUBatches:
    """The training rows stay on the device; each epoch is one random permutation cut into contiguous batches (the
    batches of DataLoader(shuffle=True, drop_last=False), without workers, collation or host-to-device copies).
    Several tensors with the same rows are sliced together and yielded as a tuple."""

    def __init__(self, tensors, batch_size, device, shuffle=True):
        self.single = torch.is_tensor(tensors)
        self.tensors = [t.to(device) for t in ([tensors] if self.single else tensors)]
        self.batch_size, self.shuffle = batch_size, shuffle

    def __len__(self):
        return (self.tensors[0].shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n, dev = self.tensors[0].shape[0], self.tensors[0].device
        idx = torch.randperm(n, device=dev) if self.shuffle else torch.arange(n, device=dev)
        for i in range(0, n, self.batch_size):
            j = idx[i:i + self.batch_size]
            yield self.tensors[0][j] if self.single else tuple(t[j] for t in self.tensors)


@torch.no_grad()
def update_ema(target_params, source_params, rate=0.999):
    targets = [t.detach() for t in target_params]
    if targets:
        torch._foreach_mul_(targets, rate)
        torch._foreach_add_(targets, [s.detach() for s in source_params], alpha=1 - rate)
