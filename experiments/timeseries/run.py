"""Fit BREED-TS once on a table, sample as many windows as the table has, score them.
usage (repo root): python -m experiments.timeseries.run <sines|stocks|etth|mujoco|energy> [reps] [k=v,..]
SEED=<n> sets the fit and sampling seed, NCPU the number of cores. Writes the windows to
results/timeseries/<table>[_s<seed>].npy and appends the scores to results/timeseries/log.jsonl."""
import json, os, sys, time
import numpy as np
from breed import timeseries as ts
from experiments.timeseries import metrics as M

name = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
cs = sys.argv[3] if len(sys.argv) > 3 else "-"
SEED = int(os.environ.get("SEED", "0"))
cfg = ts.Config()
if cs != "-":
    for kv in cs.split(","):
        a, b = kv.split("="); setattr(cfg, a, type(getattr(cfg, a))(float(b)))
real = M.load_windows(name)
seqs = list(real) if name in M.WINDOWED else [M.load_series(name)]
model = ts.fit(seqs, cfg, SEED)
t0 = time.time(); syn = ts.sample(model, len(real), seed=SEED); sec = time.time() - t0
os.makedirs("results/timeseries", exist_ok=True)
np.save(f"results/timeseries/{name}{'' if SEED == 0 else '_s%d' % SEED}.npy", syn.astype(np.float32))
r = M.score(real, syn, reps=reps)
r.update(table=name, cfg=cs, seed=SEED, n=len(real), fit_sec=round(model["fit_sec"], 1), sample_sec=round(sec, 1))
print("RESULT", json.dumps(r), flush=True)
open("results/timeseries/log.jsonl", "a").write(json.dumps(r) + "\n")
