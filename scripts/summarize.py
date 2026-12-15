"""Collect runs/<method>/<table>/{scores.jsonl,time.json} into results/baselines/summary.csv (one row per method and
table: mean and std over draws of every metric, number of draws, training and per-draw sampling seconds) and print
the Table 1 / Table 2 blocks as mean ± std.
usage: python scripts/summarize.py [--runs runs] [--out results/baselines]"""
import argparse, glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE1 = ["adult", "default", "shoppers", "magic", "beijing", "news", "diabetes"]
TABLE2 = ["abalone", "wine", "bank", "drybean", "gesture"]
METRICS = ["shape_err", "trend_err", "c2st", "mle", "mle_acc", "dcr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "baselines"))
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, "*", "*"))):
        m, t = d.split(os.sep)[-2:]
        f = os.path.join(d, "scores.jsonl")
        if not os.path.exists(f):
            continue
        sc = [json.loads(l) for l in open(f)]
        r = {"method": m, "table": t, "n": len(sc)}
        for k in METRICS:
            v = [s[k] for s in sc if k in s]
            if v:
                r[k], r[k + "_std"] = float(np.mean(v)), float(np.std(v))
        tf = os.path.join(d, "time.json")
        if os.path.exists(tf):
            tm = json.load(open(tf))
            r["train_sec"] = tm["train_sec"]
            r["sample_sec"] = round(tm["sample_sec_total"] / max(1, tm["samplings"]), 1)
            r["gpu"] = tm["gpu"]
        rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    cols = ["method", "table", "n"] + [c for k in METRICS for c in (k, k + "_std")] + ["train_sec", "sample_sec", "gpu"]
    with open(os.path.join(a.out, "summary.csv"), "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    by = {(r["method"], r["table"]): r for r in rows}
    for name, tables, mets in (("Table 1", TABLE1, ["shape_err", "trend_err", "c2st", "mle"]),
                               ("Table 2", TABLE2, ["trend_err", "mle", "mle_acc"])):
        print(f"\n{name}")
        for met in mets:
            print(f"  {met}: " + " | ".join(f"{t:>9}" for t in tables))
            for m in sorted({r["method"] for r in rows}):
                cells = []
                for t in tables:
                    r = by.get((m, t))
                    cells.append(f"{r[met]:.3f}±{r[met + '_std']:.3f}" if r and met in r else "-")
                if any(c != "-" for c in cells):
                    print(f"    {m:>8}: " + " | ".join(f"{c:>9}" for c in cells))
    print(f"\nwrote {os.path.join(a.out, 'summary.csv')}")


if __name__ == "__main__":
    main()
