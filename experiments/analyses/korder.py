"""Higher-order dependence: total variation distance between held-out rows and synthetic rows on the joint
distribution of k columns (numbers in 5 training quantile bins), k = 1..5, mean over 200 random column sets.
usage (repo root): python -m experiments.analyses.korder   -> results/analyses/korder.json"""
import json
from experiments.analyses.common import *

res = {}
for name in TABLES:
    t = Table(name)
    test = binned(t, t.test)
    rng = np.random.default_rng(0)
    d = len(t.columns)
    sets = {k: [rng.choice(d, k, replace=False) for _ in range(200)] for k in range(1, 6)}
    frames = {"real": [t.train], "breed": breed_samples(name, 3)}
    for m in BASELINES:
        frames[m] = baseline_samples(m, name, 3)
    res[name] = {}
    for m, fs in frames.items():
        B_ = [binned(t, f) for f in fs]
        res[name][m] = {k: float(np.mean([tvd(x[:, s], test[:, s]) for x in B_ for s in sets[k]])) for k in sets}
        say(name, m, " ".join(f"{100 * v:.2f}" for v in res[name][m].values()))
    json.dump(res, open(os.path.join(OUT, "korder.json"), "w"))
