"""Distance from synthetic windows to the nearest real window, against the same distance for real
windows (to real windows at least 24 steps away)."""
import sys, numpy as np, torch
from experiments.timeseries import metrics as M
torch.set_num_threads(4)
name, f = sys.argv[1], sys.argv[2]
Yr = M.load_series(name); s = np.load(f).astype(np.float32)
s = s[np.random.default_rng(0).permutation(len(s))[:1000]]
for lab, sl in (("full 24", slice(0, 24)), ("steps 0-11", slice(0, 12)), ("steps 12-23", slice(12, 24)), ("steps 8-15", slice(8, 16))):
    L = sl.stop - sl.start
    st = np.arange(0, len(Yr) - L, 1 if len(Yr) < 6000 else 2)
    A = torch.tensor(np.stack([Yr[i:i + L] for i in st]).reshape(len(st), -1), dtype=torch.float32)
    S = torch.tensor(s[:, sl].reshape(len(s), -1))
    ds = torch.cat([torch.cdist(S[i:i + 100], A).min(1).values for i in range(0, len(S), 100)]).numpy()
    sub = np.random.default_rng(0).permutation(len(st))[:1000]; dr = []
    for i in sub:
        D = torch.cdist(A[i:i + 1], A)[0]; D[np.abs(st - st[i]) <= 24] = 1e9; dr.append(D.min().item())
    print(f"{name:7s} {lab:11s} syn->real median {np.median(ds):.4f} 5% {np.quantile(ds,.05):.4f} share<1e-3 {(ds<1e-3).mean():.3f} | real->other real median {np.median(dr):.4f} 5% {np.quantile(dr,.05):.4f}", flush=True)
