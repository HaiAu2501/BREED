"""Dataset access and the shared row encoding used by every method and metric."""
import json, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("DATA_ROOT", ROOT)


class Table:
    """Train/test frames of a table (data/<name>/) plus column roles."""

    def __init__(self, name):
        d = os.path.join(DATA_ROOT, "data", name)
        info = json.load(open(os.path.join(d, "info.json")))
        self.name = name
        self.task = info["task_type"]
        self.train = pd.read_csv(os.path.join(d, "train.csv"))
        self.test = pd.read_csv(os.path.join(d, "test.csv"))
        cols = list(self.train.columns)
        self.columns = cols
        self.target = cols[info["target_col_idx"][0]]
        self.num_cols = [cols[i] for i in info["num_col_idx"]]
        self.cat_cols = [cols[i] for i in info["cat_col_idx"]]
        if self.task == "regression":
            self.num_cols = self.num_cols + [self.target]
        else:
            self.cat_cols = self.cat_cols + [self.target]
        # integer-valued numerical columns are rounded for every method
        self.int_cols = [c for c in self.num_cols
                         if np.allclose(self.train[c].values, np.round(self.train[c].values))]

    def finalize(self, df):
        """Protocol applied to the output of every method: column order, clipping to the
        training range, rounding of integer columns, known categories only."""
        df = df[self.columns].copy()
        for c in self.num_cols:
            lo, hi = self.train[c].min(), self.train[c].max()
            df[c] = np.clip(df[c].astype(float).values, lo, hi)
        for c in self.int_cols:
            df[c] = np.round(df[c].values)
        for c in self.cat_cols:
            df[c] = df[c].astype(self.train[c].dtype)
        return df.reset_index(drop=True)


class Encoder:
    """Numerical columns -> normal scores, categorical columns -> integer codes."""

    def __init__(self, table, seed=0):
        self.t = table
        n = len(table.train)
        self.qt = QuantileTransformer(n_quantiles=min(1000, n), output_distribution="normal",
                                      subsample=10**9, random_state=seed)
        if table.num_cols:
            self.qt.fit(table.train[table.num_cols].values.astype(float))
        self.cats = {c: np.sort(table.train[c].unique()) for c in table.cat_cols}

    def encode(self, df):
        t = self.t
        Z = self.qt.transform(df[t.num_cols].values.astype(float)) if t.num_cols else np.zeros((len(df), 0))
        C = np.zeros((len(df), len(t.cat_cols)), dtype=np.int64)
        for j, c in enumerate(t.cat_cols):
            C[:, j] = np.searchsorted(self.cats[c], df[c].values)
        return Z, C

    def decode(self, Z, C):
        t = self.t
        out = {}
        if t.num_cols:
            X = self.qt.inverse_transform(np.clip(Z, -5.19, 5.19))
            for j, c in enumerate(t.num_cols):
                out[c] = X[:, j]
        for j, c in enumerate(t.cat_cols):
            out[c] = self.cats[c][C[:, j]]
        return t.finalize(pd.DataFrame(out))

    def n_cats(self):
        return [len(self.cats[c]) for c in self.t.cat_cols]

    def metric_space(self, Z, C):
        """Mixed-type Euclidean embedding: normal scores and one-hot codes scaled by 1/sqrt(2)."""
        parts = [Z]
        for j, k in enumerate(self.n_cats()):
            oh = np.zeros((len(C), k), dtype=np.float32)
            oh[np.arange(len(C)), C[:, j]] = 1.0 / np.sqrt(2.0)
            parts.append(oh)
        return np.concatenate(parts, axis=1).astype(np.float32)


class RankEncoder(Encoder):
    """Normal scores by mid-rank: a value shared by a block of rows gets the score of the middle
    of its block, and decoding is the empirical quantile function, so every decoded value is a
    value of the training column (ties, special codes and integer grids are kept exactly)."""

    def __init__(self, table, seed=0):
        from scipy.stats import norm
        self.t = table
        self.norm = norm
        self.vals, self.zmid, self.qhi = [], [], []
        n = len(table.train)
        for c in table.num_cols:
            v, cnt = np.unique(table.train[c].values.astype(float), return_counts=True)
            hi = np.cumsum(cnt) / n
            mid = hi - 0.5 * cnt / n
            self.vals.append(v); self.zmid.append(norm.ppf(mid)); self.qhi.append(hi)
        self.cats = {c: np.sort(table.train[c].unique()) for c in table.cat_cols}

    def encode(self, df):
        t = self.t
        Z = np.zeros((len(df), len(t.num_cols)))
        for j, c in enumerate(t.num_cols):
            Z[:, j] = np.interp(df[c].values.astype(float), self.vals[j], self.zmid[j])
        C = np.zeros((len(df), len(t.cat_cols)), dtype=np.int64)
        for j, c in enumerate(t.cat_cols):
            C[:, j] = np.searchsorted(self.cats[c], df[c].values)
        return Z, C

    def snap_z(self, Z):
        """Scores of the decoded values without building a frame."""
        out = np.empty_like(Z)
        for j in range(Z.shape[1]):
            k = np.minimum(np.searchsorted(self.qhi[j], self.norm.cdf(Z[:, j]), side="left"), len(self.vals[j]) - 1)
            out[:, j] = self.zmid[j][k]
        return out

    def decode(self, Z, C):
        t = self.t
        out = {}
        for j, c in enumerate(t.num_cols):
            k = np.minimum(np.searchsorted(self.qhi[j], self.norm.cdf(Z[:, j]), side="left"), len(self.vals[j]) - 1)
            out[c] = self.vals[j][k]
        for j, c in enumerate(t.cat_cols):
            out[c] = self.cats[c][C[:, j]]
        return t.finalize(pd.DataFrame(out))
