"""Copy check for tables made of independent windows (Sines, MuJoCo): distance from a synthetic
window to the nearest real window, against the distance from a real window to the nearest OTHER
real window, on the full window and on parts of it."""
import sys, numpy as np, torch
from experiments.timeseries import metrics as M
torch.set_num_threads(2)
name, f = sys.argv[1], sys.argv[2]
R = M.load_windows(name).astype(np.float32); s = np.load(f).astype(np.float32)
rng = np.random.default_rng(0)
s = s[rng.permutation(len(s))[:1000]]; sub = rng.permutation(len(R))[:1000]
for lab, sl in (("full 24", slice(0, 24)), ("steps 0-8", slice(0, 9)), ("steps 8-16", slice(8, 17)), ("steps 16-23", slice(16, 24))):
    A = torch.tensor(R[:, sl].reshape(len(R), -1)); S = torch.tensor(s[:, sl].reshape(len(s), -1))
    ds = torch.cat([torch.cdist(S[i:i + 100], A).min(1).values for i in range(0, len(S), 100)]).numpy()
    D = torch.cdist(A[sub], A); D[np.arange(len(sub)), sub] = 1e9; dr = D.min(1).values.numpy()
    print(f"{name:7s} {lab:11s} syn->real median {np.median(ds):.4f} 5% {np.quantile(ds,.05):.4f} share<1e-3 {(ds<1e-3).mean():.3f} | real->other real median {np.median(dr):.4f} 5% {np.quantile(dr,.05):.4f}", flush=True)
