"""Wall-clock seconds of BREED (breed/tabular.py, default Config, fit seed 0) on this machine with every core:
one fit and one full-size sampling per table (seed 1000 = draw 0 of the main tables), each table in its own process.
usage (repo root): python -m experiments.cost.timing"""
import json, os, platform, subprocess, sys, time

TABLES = ["adult", "default", "shoppers", "magic", "beijing", "news", "diabetes",
          "abalone", "wine", "bank", "drybean", "gesture"]
OUT, RUN = "results/cost/timing.json", "runs/cost/breed"


def one(name):
    from src.data import Table
    from breed import tabular as B
    t = Table(name)
    cfg = B.Config()
    cfg.verbose = False
    t0 = time.time()
    m = B.fit(t, cfg, seed=0)
    fit = time.time() - t0
    t0 = time.time()
    syn = B.sample(m, len(t.train), seed=1000)
    sec = time.time() - t0
    os.makedirs(RUN, exist_ok=True)
    syn.to_csv(f"{RUN}/{name}.csv", index=False)
    print("RESULT", json.dumps(dict(fit_sec=fit, sample_sec=sec, rows=len(t.train), columns=len(t.columns))))


def main():
    import lightgbm, numpy, pandas, sklearn
    n = os.cpu_count()
    res = dict(machine=dict(cpu=platform.processor() or platform.machine(), cores=n, system=platform.system(),
                            python=platform.python_version(), lightgbm=lightgbm.__version__,
                            numpy=numpy.__version__, sklearn=sklearn.__version__, pandas=pandas.__version__),
               protocol="default Config, fit seed 0, sampling seed 1000, NCPU = all cores, one process per table, "
                        "tables run one after another",
               tables={})
    env = dict(os.environ, NCPU=str(n), OMP_NUM_THREADS=str(n), OMP_WAIT_POLICY="passive")
    for name in TABLES:
        load = os.getloadavg()[0]
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "experiments.cost.timing", name], env=env,
                           capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(name, "FAILED", r.stderr[-2000:], flush=True)
            continue
        res["tables"][name] = dict(json.loads(line[0][7:]), load_before=load)
        print(time.strftime("%H:%M:%S"), name, res["tables"][name], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    one(sys.argv[1]) if len(sys.argv) > 1 else main()
