"""Fit BREED once on a table, then draw S synthetic tables. usage: gen.py <table> <S> [k=v ...]"""
import sys, time, json, os
from src.data import Table

name, S = sys.argv[1], int(sys.argv[2])
from breed import tabular as mod
cfg = mod.Config()
for kv in sys.argv[3:]:
    k, v = kv.split("=")
    setattr(cfg, k, type(getattr(cfg, k))(v))
tag = "_".join([name, "breed"] + [a.replace("=", "") for a in sys.argv[3:]])
t = Table(name)
model = mod.fit(t, cfg, seed=cfg.seed)
secs = []
for s in range(S):
    t0 = time.time()
    syn = mod.sample(model, len(t.train), seed=1000 + s)
    secs.append(time.time() - t0)
    syn.to_csv(f"results/main_tables/samples/{tag}_s{s}.csv", index=False)
res = dict(tag=tag, fit_sec=model["fit_sec"], sample_sec=sum(secs) / S, S=S)
print("GEN", json.dumps(res), flush=True)
open("results/main_tables/time.jsonl", "a").write(json.dumps(res) + "\n")
