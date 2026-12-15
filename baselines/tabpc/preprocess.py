"""TabPC's preprocessing pipeline (upstream src/preprocessors/ and the type heuristics of src/util.py), in the order
train_scripts/pc_sota.py uses it:

TypeConversion (<= 50 distinct values -> categorical) -> NanHandler (a min / max value that is > 10x as frequent as an
average value becomes a separate 'is_inflated' categorical column and NaN in the original) -> Dequantization (uniform
noise of one unit of the last decimal on integer and quantised columns) -> QuantileNormalizer (normal output, float
columns) -> StringToInt (ordinal codes) -> tensor with a per-column type tag for the input layers.

Each step keeps upstream's fit / transform / reverse_transform. The round-trip checks upstream runs after two
of the transforms (they only raise if the inverse is wrong), storage helpers and unused options are left out."""
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer

CATEGORY_THRESHOLD = 50


# --------------------------------------------------------------------------------------------- type heuristics
def type_features(s):
    s = s.dropna()
    pandas_type = pd.api.types.infer_dtype(s)
    counts = s.value_counts().sort_index()
    f = {'pandas_type': pandas_type, 'total_unique_values': len(counts),
         'fraction_of_unique_values': (counts == 1).sum() / s.size}
    if pandas_type not in ('integer', 'mixed-integer', 'floating'):
        return f
    steps = np.diff(counts.index.sort_values())
    if len(counts) <= 2:
        corr, pvalue = 0.0, 1.0
    elif f['fraction_of_unique_values'] < 1.0 and counts.iloc[1:-1].std() > 0:
        corr, pvalue = stats.pearsonr(counts.iloc[:-1], counts.iloc[1:])
    else:
        corr, pvalue = None, None
    return f | {'min_step': float(steps.min()), 'max_step': float(steps.max()), 'corr': corr, 'corr_pvalue': pvalue}


def infer_type(s):
    """'categorical_<type>', 'quantized_floating', or pandas' inferred type."""
    pandas_type = pd.api.types.infer_dtype(s)
    if pandas_type not in ('integer', 'mixed-integer', 'floating'):
        return pandas_type
    f = type_features(s)
    if f['fraction_of_unique_values'] > 0.5:
        return pandas_type
    numerical = (f['fraction_of_unique_values'] > 0.3 or f['total_unique_values'] > 200
                 or (f['min_step'] != f['max_step'] and f['total_unique_values'] > 10)
                 or f['corr'] is None or (f['corr'] > 0.5 and f['corr_pvalue'] < 0.1))
    if not numerical:
        return 'categorical_' + pandas_type
    return 'quantized_floating' if pandas_type == 'floating' else pandas_type


def types_of(df):
    return {c: infer_type(df[c]) for c in df.columns}


def is_fake_float(s):
    return s.dtype == float and (~s.isna()).all() and (s == s.astype(int)).all()


def decimals_used(x):
    parts = x[~x.isna()].astype(str).str.split('.').str[1].fillna('')
    if (parts == '0').all():  # whole numbers: minus the number of trailing zeros they all share
        v = np.array(x[~x.isna()])
        remainders = np.mod(v.reshape(-1, 1), 10 ** np.arange(1, np.ceil(np.log10(v.max()))))
        digits = np.where(np.all(remainders == 0.0, 0))[0]
        return -(int(digits.max()) + 1 if digits.size else 0)
    return int(parts.str.len().max())


# ------------------------------------------------------------------------------------------------ the steps
class Step:
    def fit(self, x):
        self.original_types = x.dtypes.to_dict()

    def restore_types(self, x):
        for col, dtype in self.original_types.items():
            try:
                x[col] = x[col].astype(dtype)
            except Exception as e:
                print(f'Warning: could not convert column {col} to type {dtype} due to error: {e}')


class TypeConversion(Step):
    def fit(self, x):
        super().fit(x)
        self.types = {}
        for col in x.columns:
            f = type_features(x[col])
            if 'bool' in f['pandas_type']:
                t = 'boolean'
            elif f['total_unique_values'] <= CATEGORY_THRESHOLD:
                t = 'categorical'
            elif f['pandas_type'] in ('categorical', 'object', 'string') or (
                    f['pandas_type'] == 'integer' and f['min_step'] == f['max_step'] and f['corr'] < 0.1):
                t = 'categorical'
            elif is_fake_float(x[col]):
                t = 'integer'
            else:
                t = 'floating'
            self.types[col] = t

    def transform(self, x):
        df = x.copy()
        for col, t in self.types.items():
            if t in ('categorical', 'boolean'):
                if self.original_types[col] == int and df[col].dtype == float:
                    nan = df[col].isna()
                    df[col] = df[col].fillna(0).astype(int).astype(str)
                    df.loc[nan, col] = 'nan'
                else:
                    df[col] = df[col].astype(str)
            elif t == 'integer':
                df[col] = df[col].astype(int) if not any(df[col].isna()) else df[col]
            else:
                df[col] = df[col].astype(float)
        return df

    def reverse(self, x):
        df = x.copy()
        for col, t in self.types.items():
            if t == 'boolean':
                df[col] = df[col] == 'True'
            if (df[col] == 'nan').any():
                df[col] = df[col].replace('nan', None)
        self.restore_types(df)
        return df


class NanHandler(Step):
    """Inflated min / max values only (handle_inflated_values=True, handle_missing_values=False)."""

    @staticmethod
    def inflated(s):
        t = infer_type(s)
        if ('floating' not in t and 'int' not in t) or 'categorical' in t:
            return None
        z = ((s - s.mean()) / s.std()).round(4)
        counts = z.value_counts()
        big = lambda v: counts[v] > 10 * counts.mean()
        out = {k: f(s) for k, f, v in (('min', pd.Series.min, z.min()), ('max', pd.Series.max, z.max())) if big(v)}
        return out or None

    def fit(self, x):
        super().fit(x)
        self.values = {c: v for c in x.columns if (v := self.inflated(x[c])) is not None}
        if self.values:
            print(f'Found inflated values in columns:\n{self.values}')

    def transform(self, x):
        df = x.copy()
        for col, iv in self.values.items():
            flag = f'{col}_is_inflated'
            df[flag] = 'it_is_not'
            for k in ('min', 'max'):
                if k in iv:
                    df.loc[df[col] == iv[k], flag] = k
            df.loc[df[col].isna(), flag] = None
            for k in ('min', 'max'):
                if k in iv:
                    df[col] = df[col].replace(iv[k], np.nan)
        return df

    def reverse(self, x):
        df = x.copy()
        for col, iv in self.values.items():
            flag = f'{col}_is_inflated'
            cast = float if df[col].dtype == float else int
            if 'min' in iv:
                df.loc[df[col] < iv['min'], col] = cast(iv['min'])
            if 'max' in iv:
                df.loc[df[col] > iv['max'], col] = cast(iv['max'])
            for k in ('min', 'max'):
                if k in iv:
                    df.loc[df[flag] == k, col] = cast(iv[k])
            df.loc[df[flag].isna(), col] = None
            df.drop(flag, axis=1, inplace=True)
        self.restore_types(df)
        return df


class Dequantization(Step):
    def fit(self, x):
        super().fit(x)
        cols = [c for c, t in types_of(x).items() if ('int' in t and 'categorical' not in t) or 'quantized' in t]
        print('quantized_columns:', cols)
        self.precision = {c: decimals_used(x[c]) for c in cols}

    def transform(self, x):
        df = x.copy()
        for col, p in self.precision.items():
            df[col] = df[col] + (np.random.uniform(size=len(df[col])) - 0.5) * (10 ** -p)
        return df

    def reverse(self, x):
        df = x.copy()
        for col, p in self.precision.items():
            q = Decimal('0.' + '0' * p)  # as upstream: p <= 0 rounds to whole numbers
            df[col] = df[col].apply(lambda v: float(Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP)))
        self.restore_types(df)
        return df


class QuantileNormalizer(Step):
    """Float columns (not integers) -> normal scores (invertible=False upstream: no outlier extension)."""

    def fit(self, x):
        super().fit(x)
        self.cols = [c for c, t in types_of(x).items() if 'float' in t]
        if self.cols:
            self.qt = QuantileTransformer(output_distribution='normal', n_quantiles=max(min(x.shape[0] // 30, 1000), 10),
                                          subsample=int(1e9)).fit(x[self.cols])

    def transform(self, x):
        df = x.copy()
        if self.cols:
            df[self.cols] = self.qt.transform(x[self.cols])
        return df

    def reverse(self, x):
        df = x.copy()
        if self.cols:
            df[self.cols] = self.qt.inverse_transform(x[self.cols])
        self.restore_types(df)
        return df


class StringToInt(Step):
    def fit(self, x):
        super().fit(x)
        df = x.copy()
        self.bool_cols = []
        for col, t in types_of(df).items():
            if 'bool' in t:
                self.bool_cols.append(col)
                df[col] = df[col].astype(str)
            elif 'categorical' in t:
                df[col] = df[col].astype(str)
        self.encoders = {col: OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(df[[col]].astype(str))
                         for col in df.select_dtypes(include=['object', 'string', 'bool', 'category']).columns}

    def transform(self, x):
        df = x.copy()
        for col, oe in self.encoders.items():
            v = oe.transform(df[[col]].astype(str)).flatten()
            v[v == -1] = None
            df[col] = v
            df[col] = df[col].astype('category')
        return df

    def reverse(self, x):
        df = x.copy()
        for col, oe in self.encoders.items():
            if len(oe.categories_[0]) == 1:  # constant column; the circuit has a
                df[col] = 0                  # second, unused category for it (cirkit needs two)
            assert df[col].isna().sum() == 0, f'NaN codes in column {col}'
            df[col] = oe.inverse_transform(df[[col]].astype(int)).flatten()
        for col in self.bool_cols:
            df[col] = df[col].map(lambda v: v in [True, 'True', '1', 1])
        self.restore_types(df)
        return df


class ToTensor(Step):
    def fit(self, x):
        super().fit(x)
        self.names = list(x.columns)

    def transform(self, df):
        x = torch.from_numpy(df.values.astype('float32')).float()
        return x, {c: pd.api.types.infer_dtype(df[c]) for c in df.columns}  # the type tag picks the input layer

    def reverse(self, x):
        df = pd.DataFrame(x.cpu().numpy(), columns=self.names)
        self.restore_types(df)
        return df


class Pipeline:
    def __init__(self):
        self.steps = [TypeConversion(), NanHandler(), Dequantization(), QuantileNormalizer(), StringToInt(), ToTensor()]

    def fit_transform(self, df):
        self.original_types = df.dtypes.to_dict()
        out = df.copy()
        for s in self.steps:
            s.fit(out)
            out = s.transform(out)
        return out

    def reverse(self, x):
        for s in self.steps[::-1]:
            x = s.reverse(x)
        return x.astype(self.original_types)
