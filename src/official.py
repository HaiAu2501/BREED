"""Official TabDiff (Shi et al., ICLR 2025) evaluation, run from the shared copy in eval/ (taken from
github.com/MinkaiXu/TabDiff, commit 5ecdb33; XGBoost on CPU, RMSE):
Shape, Trend, C2ST, MLE, DCR from eval/metrics.py and alpha-precision / beta-recall from
eval/eval_quality.py (synthcity, separate interpreter SC_PY). Data: data/<name>/ and synthetic/<name>/
written by data/process.py at the repository root."""
import json, os, subprocess, sys, tempfile
import pandas as pd

EVAL_ROOT = os.environ.get("EVAL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SC_PY = os.environ.get("SC_PY", sys.executable)

_AB = r'''
import sys, json, os
sys.argv = ["x", "--dataname", "none"]
os.chdir(sys.argv_real[0])
'''


def evaluate(name, syn, metrics=("density", "c2st")):
    """syn: frame with the columns of data/<name>/train.csv. Returns dict of official scores."""
    cwd = os.getcwd()
    os.chdir(EVAL_ROOT)
    if EVAL_ROOT not in sys.path:
        sys.path.insert(0, EVAL_ROOT)
    try:
        from eval.metrics import TabMetrics
        _fast_dcr(TabMetrics)
        info = json.load(open(f"data/{name}/info.json"))
        out = {}
        base = [m for m in metrics if m in ("density", "c2st", "mle", "dcr")]
        if base:
            tm = TabMetrics(f"synthetic/{name}/real.csv", f"synthetic/{name}/test.csv", None, info, "cpu", base)
            m, ex = tm.evaluate(syn.copy())
            if "density/Shape" in m:
                out["shape_err"] = 100 * (1 - m["density/Shape"]); out["trend_err"] = 100 * (1 - m["density/Trend"])
            for k in ("c2st", "mle", "dcr"):
                if k in m:
                    out[k] = float(m[k])
            if "mle" in m and info["task_type"] == "multiclass":   # official MLE = AUROC; accuracy kept as well
                out["mle_acc"] = float(ex["mle"]["best_acc_scores"]["XGBClassifier"]["accuracy"])
        if "ab" in metrics:
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
                syn.to_csv(f.name, index=False)
            code = ("import sys,os,json;sys.argv=['x','--dataname','%s'];sys.path.insert(0,'eval');"
                    "import runpy;g=runpy.run_path('eval/eval_quality.py',run_name='q');"
                    "a,b=g['evaluate_quality']('synthetic/%s/real.csv','%s','data/%s/info.json');"
                    "print('AB',json.dumps([float(a),float(b)]))") % (name, name, f.name, name)
            r = subprocess.run([SC_PY, "-c", code], capture_output=True, text=True, cwd=EVAL_ROOT)
            os.unlink(f.name)
            line = [l for l in r.stdout.splitlines() if l.startswith("AB ")]
            if not line:
                raise RuntimeError(r.stderr[-2000:])
            a, b = json.loads(line[0][3:])
            out["alpha"], out["beta"] = 100 * a, 100 * b
        return out
    finally:
        os.chdir(cwd)


def _nearest(batch, ref, _cache={}):
    """L1 distance of each batch row to its nearest row of ref, on BREED_DCR_DEVICE (default cpu; cuda:N makes the
    wide tables, e.g. Diabetes, take seconds instead of hours). Same dtype, so the same values."""
    import torch
    dev = os.environ.get("BREED_DCR_DEVICE", "cpu")
    if id(ref) not in _cache:
        _cache[id(ref)] = (ref, ref.to(dev))  # the first item keeps id(ref) from being reused
    return torch.cdist(batch.to(dev), _cache[id(ref)][1], p=1).min(dim=1).values.cpu()


def _fast_dcr(cls):
    """Same DCR as tabdiff/metrics.py (L1 distance on range-scaled numbers and one-hot categories, nearest
    training row against nearest holdout row); only the pairwise distance is computed with torch.cdist
    in small batches, because the official broadcast needs about 10 GB and minutes per table on CPU."""
    if getattr(cls, "_fast", False):
        return
    import inspect, textwrap, eval.metrics as tm
    src = textwrap.dedent(inspect.getsource(cls.evaluate_dcr))
    a = "(batch_syn_data_th[:, None] - real_data_th).abs().sum(dim = 2).min(dim = 1).values"
    b = "(batch_syn_data_th[:, None] - test_data_th).abs().sum(dim = 2).min(dim = 1).values"
    c = "batch_size = 10000 // cat_real_data_oh.shape[1]"
    assert a in src and b in src and c in src
    src = src.replace(a, "_nearest(batch_syn_data_th, real_data_th)")
    src = src.replace(b, "_nearest(batch_syn_data_th, test_data_th)")
    src = src.replace(c, "batch_size = 512")
    tm._nearest = _nearest  # the rebuilt method looks names up in the module
    ns = {}
    exec(src, tm.__dict__, ns)
    cls.evaluate_dcr = ns["evaluate_dcr"]
    cls._fast = True
