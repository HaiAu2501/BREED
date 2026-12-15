"""SMOTE as an unconditional generator, TabSyn's baseline script (github.com/amazon-science/tabsyn, cb5ac0f,
Apache-2.0, baselines/smote): numbers quantile-normalised, categories one-hot; for each class (binclass: the class of
the first row, then the rest), SMOTE (k = 5) is run between the class and twice as many Gaussian noise rows, and the
last synthetic rows (as many as the class has) are kept with the class label. Regression: one SMOTE run over the
whole table with the target as a numerical column. One-hot blocks are decoded by OneHotEncoder.inverse_transform.
Change: multiclass tables get the binclass procedure for every class (upstream covers binclass and regression);
tables without numerical or categorical (Magic) columns are handled. No training stage.

usage: python sample.py --table adult --out s0.csv [--seed k]
       python sample.py --table magic --out samples/ --draws 20 [--first i --stride n]   (draw k uses seed k)"""
import os
import sys
import warnings

import numpy as np
from imblearn.over_sampling import SMOTE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import common

warnings.filterwarnings('ignore')


def smote_class(X, k=5):
    """SMOTE between the rows X (label 0) and 2|X| noise rows (label 1); the last |X| synthetic rows."""
    X_src = np.concatenate((X, np.random.randn(X.shape[0] * 2, X.shape[1])), axis=0)
    y_src = np.concatenate((np.zeros(X.shape[0]), np.ones(X.shape[0] * 2)), axis=0)
    X_res, _ = SMOTE(k_neighbors=k).fit_resample(X_src, y_src)
    return X_res[-X.shape[0]:]


if __name__ == '__main__':
    args = common.sample_parser().parse_args()
    info = common.load_info(args.table)
    task = info['task_type']
    D = common.load_table(args.table, cat_encoding='one-hot', concat=task == 'regression', drop_empty=True)
    num_inverse = D.num_transform.inverse_transform if D.num_transform is not None else (lambda x: x)
    cat_inverse = D.cat_transform.inverse_transform if D.cat_transform is not None else (lambda x: x)
    X = D.X_num['train']
    n_num = len(info['num_col_idx'])

    for seed, path in common.draws(args):
        common.seed_all(seed)
        if task == 'regression':
            k = len(info['target_col_idx'])
            syn = smote_class(X)
            syn_num, syn_cat = num_inverse(syn[:, :n_num + k]), cat_inverse(syn[:, n_num + k:])
            syn_y, syn_num = syn_num[:, :k], syn_num[:, k:]
        else:
            y = D.y['train'].squeeze(1)
            if task == 'binclass':  # upstream: the class of the first row, then the other one
                classes = [y == y[0], y != y[0]]
                parts = [smote_class(X[c.nonzero()[0]]) for c in classes]
            else:  # every class, in order of first appearance
                _, first = np.unique(y, return_index=True)
                classes = [y == c for c in y[np.sort(first)]]
                parts = [smote_class(X[c.nonzero()[0]], k=min(5, int(c.sum()) - 1)) for c in classes]
            syn_num = np.concatenate([num_inverse(s[:, :n_num]) for s in parts], axis=0)
            syn_cat = np.concatenate([cat_inverse(s[:, n_num:]) for s in parts], axis=0)
            syn_y = np.concatenate([y[c] for c in classes], axis=0)[:, np.newaxis]
        df = common.to_dataframe(syn_num, syn_cat, syn_y, info)
        if 'sample_num' in info:  # resample to the requested size
            df = df.iloc[np.random.randint(0, len(df), info['sample_num'])]
        df.to_csv(path, index=False)
        print(f'{len(df)} rows -> {path}')
