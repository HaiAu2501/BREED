"""BREED (breed/tabular.py) on one table with the paper's settings: one fit, S samplings of the training size, written as
runs/breed/<table>/{samples/s<k>.csv, time.json, DONE} so scripts/score.py scores it like a baseline (CPU only).
usage (repo root): python scripts/run_breed.py <table> <S>"""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from src.data import Table
from breed import tabular as mod

name, S = sys.argv[1], int(sys.argv[2])
t = Table(name)
cfg = mod.Config()
model = mod.fit(t, cfg, seed=cfg.seed)
out = f"runs/breed/{name}"
os.makedirs(out + "/samples", exist_ok=True)
tot = 0.0
for s in range(S):
    t0 = time.time()
    syn = mod.sample(model, len(t.train), seed=1000 + s)
    tot += time.time() - t0
    syn.to_csv(f"{out}/samples/s{s}.csv", index=False)
json.dump(dict(method="breed", table=name, samplings=S, train_sec=round(model["fit_sec"], 1),
               sample_sec_total=round(tot, 1), gpu="none (CPU)", cpus=os.cpu_count()), open(f"{out}/time.json", "w"))
open(f"{out}/DONE", "w").close()
print(name, model["fit_sec"], tot / S, flush=True)
