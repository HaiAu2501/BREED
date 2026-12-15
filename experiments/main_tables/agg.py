"""Mean and std per tag over samplings. usage: agg.py [substring]"""
import sys, json, collections, numpy as np
sub = sys.argv[1] if len(sys.argv) > 1 else ""
d = collections.defaultdict(lambda: collections.defaultdict(dict))
for l in open("results/main_tables/log.jsonl"):
    r = json.loads(l)
    for k, v in r.items():
        if k not in ("tag", "table", "s", "error"):
            d[r["tag"]][k][r["s"]] = v
for tag in d:
    if sub in tag:
        print(tag, " ".join(f"{k} {np.mean(list(v.values())):.4g}±{np.std(list(v.values())):.2g}({len(v)})" for k, v in d[tag].items()))
