"""Time-series benchmark of TimeGAN (Yoon et al., 2019), also used by Diffusion-TS: windows of 24
steps of a MinMax-scaled series; discriminative score = |acc - 0.5| of a GRU real-vs-synthetic
classifier on a held-out 20%; predictive score = MAE on real windows of a GRU trained on synthetic
windows to predict the last feature one step ahead. Sizes and iteration counts follow TimeGAN's
metrics/ code (hidden = dim/2, batch 128, 2000 / 5000 iterations)."""
import os
import numpy as np
import torch
import torch.nn as nn

DATA = os.environ.get("TS_DATA", "data/timeseries")


def load_series(name):
    """Scaled series (T, d) in time order, as TimeGAN's real_data_loading (MinMax on the whole series)."""
    if name == "sines":
        raise ValueError("sines is made of independent windows: use load_windows")
    f = dict(stocks="stock_data.csv", energy="energy_data.csv", etth="ETTh1.csv")[name]
    import pandas as pd
    df = pd.read_csv(os.path.join(DATA, f))
    if name == "etth":
        df = df.drop(columns=[df.columns[0]])
    X = df.values.astype(float)
    if name in ("stocks", "energy"):
        X = X[::-1]                      # TimeGAN flips the files into chronological order
    X = X - X.min(0)
    return X / (X.max(0) + 1e-7)


def sines(n=10000, L=24, d=5, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0, 0.1, (n, 1, d)); p = rng.uniform(0, 0.1, (n, 1, d))
    return (np.sin(f * np.arange(L)[None, :, None] + p) + 1) * 0.5


def windows(X, L=24):
    return np.stack([X[i:i + L] for i in range(len(X) - L)])


WINDOWED = ("sines", "mujoco")          # tables made of independent windows, not of one long series


def load_windows(name, L=24):
    if name == "mujoco":                # made by make_mujoco.py; MinMax over all windows as Diffusion-TS
        X = np.load(os.path.join(DATA, "mujoco_raw.npy"))
        X = X - X.min((0, 1))
        return X / (X.max((0, 1)) + 1e-7)
    return sines(L=L) if name == "sines" else windows(load_series(name), L)


class _GRU(nn.Module):
    def __init__(self, din, h, seq_out):
        super().__init__()
        self.g = nn.GRU(din, h, batch_first=True); self.o = nn.Linear(h, 1); self.seq = seq_out

    def forward(self, x):
        out, hn = self.g(x)
        return self.o(out) if self.seq else self.o(hn[-1])


def discriminative(real, syn, seed=0, its=2000, bs=128):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = min(len(real), len(syn))
    real = real[rng.permutation(len(real))[:n]]; syn = syn[rng.permutation(len(syn))[:n]]
    k = int(0.8 * n)
    Xtr = torch.tensor(np.concatenate([real[:k], syn[:k]]), dtype=torch.float32)
    ytr = torch.cat([torch.ones(k), torch.zeros(k)])
    Xte = torch.tensor(np.concatenate([real[k:], syn[k:]]), dtype=torch.float32)
    yte = torch.cat([torch.ones(n - k), torch.zeros(n - k)])
    d = real.shape[2]
    m = _GRU(d, max(d // 2, 1), False); opt = torch.optim.Adam(m.parameters())
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(its):
        # TimeGAN draws a real batch and a synthetic batch at every step
        ir = torch.randint(0, k, (bs,)); isy = k + torch.randint(0, k, (bs,))
        idx = torch.cat([ir, isy])
        opt.zero_grad(); lossf(m(Xtr[idx]).squeeze(1), ytr[idx]).backward(); opt.step()
    with torch.no_grad():
        acc = ((m(Xte).squeeze(1) > 0).float() == yte).float().mean().item()
    return abs(acc - 0.5), acc


def predictive(real, syn, seed=0, its=5000, bs=128):
    torch.manual_seed(seed)
    d = real.shape[2]
    S = torch.tensor(syn, dtype=torch.float32); Rl = torch.tensor(real, dtype=torch.float32)
    m = _GRU(d - 1, max(d // 2, 1), True); opt = torch.optim.Adam(m.parameters())
    for _ in range(its):
        b = S[torch.randint(0, len(S), (bs,))]
        pred = torch.sigmoid(m(b[:, :-1, :d - 1]))
        opt.zero_grad(); (pred - b[:, 1:, d - 1:]).abs().mean().backward(); opt.step()
    with torch.no_grad():
        pred = torch.sigmoid(m(Rl[:, :-1, :d - 1]))
        return (pred - Rl[:, 1:, d - 1:]).abs().mean().item()


def score(real, syn, reps=3, seed=0):
    ds = [discriminative(real, syn, seed + r)[0] for r in range(reps)]
    ps = [predictive(real, syn, seed + r) for r in range(reps)]
    return dict(disc=float(np.mean(ds)), disc_sd=float(np.std(ds)), pred=float(np.mean(ps)), pred_sd=float(np.std(ps)))


if __name__ == "__main__":
    import sys, time
    W = load_windows(sys.argv[1])
    rng = np.random.default_rng(1); p = rng.permutation(len(W)); h = len(W) // 2
    t0 = time.time()
    print(sys.argv[1], W.shape, "real vs real:", score(W[p[:h]], W[p[h:]], reps=2), f"{time.time()-t0:.0f}s")
    noisy = np.clip(W[p[h:]] + 0.02 * rng.standard_normal(W[p[h:]].shape), 0, 1)
    print("real vs real + noise .02:", score(W[p[:h]], noisy, reps=2))
