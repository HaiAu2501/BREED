"""Score every synthetic draw under runs/ with the shared official protocol (TabDiff eval, src/official.py):
Shape and Trend error (%), C2ST (sdmetrics logistic detection), MLE (XGBoost trained on the draw, scored on the
held-out test split: AUROC for classification, RMSE for regression; multiclass also gets accuracy as mle_acc).
One line per draw in runs/<method>/<table>/scores.jsonl; draws already scored are skipped, so it can be rerun at
any time (also while the queue is still producing draws).
usage: python scripts/score.py [--runs runs] [--methods m1,m2] [--tables t1,t2] [--metrics density,c2st,mle] [--workers 4]"""
import argparse, fcntl, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _score(table, path, metrics):
    import pandas as pd
    sys.path.insert(0, ROOT)
    from src.official import evaluate
    t0 = time.time()
    info = json.load(open(os.path.join(ROOT, "data", table, "info.json")))
    out = evaluate(info.get("base", table), pd.read_csv(path), metrics=tuple(metrics))  # scored against the base table if the info names one
    out["score_sec"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--methods", default="")
    ap.add_argument("--tables", default="")
    ap.add_argument("--metrics", default="density,c2st,mle")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    a = ap.parse_args()
    metrics = a.metrics.split(",")
    keep = lambda v, allowed: not allowed or v in allowed.split(",")
    todo, locks = [], []
    for d in sorted(glob.glob(os.path.join(a.runs, "*", "*"))):
        m, t = d.split(os.sep)[-2:]
        if not (keep(m, a.methods) and keep(t, a.tables) and os.path.exists(os.path.join(d, "DONE"))):
            continue
        lock = open(os.path.join(d, "score.lock"), "w")  # one scorer per (method, table) at a time
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{m} {t}: another scorer has it, skipped", flush=True)
            continue
        locks.append(lock)  # held until this process exits
        f = os.path.join(d, "scores.jsonl")
        done = {json.loads(l)["sample"] for l in open(f)} if os.path.exists(f) else set()
        for p in sorted(glob.glob(os.path.join(d, "samples", "s*.csv"))):
            k = int(os.path.basename(p)[1:-4])
            if k not in done:
                todo.append((m, t, k, p, f))
    print(f"{len(todo)} draws to score with {a.workers} workers", flush=True)
    # each worker gets an equal share of the cores unless the caller set a share; more threads
    # than cores makes OpenMP spin-waiting in XGBoost dozens of times slower
    per = os.environ.get("OMP_NUM_THREADS") or str(max(1, (os.cpu_count() or 4) // a.workers))
    per = str(min(int(per), 4))  # several queues score at once; more threads per worker only adds contention
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = per
    os.environ["OMP_WAIT_POLICY"] = "passive"
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_score, t, p, metrics): (m, t, k, f) for m, t, k, p, f in todo}
        for fu in as_completed(futs):
            m, t, k, f = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # a failed draw is reported and left unscored, so a rerun retries it
                print(f"FAILED {m} {t} s{k}: {type(e).__name__}: {e}", flush=True)
                continue
            with open(f, "a") as fh:
                fh.write(json.dumps({"sample": k, **r}) + "\n")
            print(m, t, f"s{k}", {x: round(v, 4) for x, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
