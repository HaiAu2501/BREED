"""Official scores of saved samples. usage: score.py <table> <tag> <metrics> <first> <last>"""
import sys, json, pandas as pd
from src.official import evaluate

name, tag, mets, a, b = sys.argv[1], sys.argv[2], tuple(sys.argv[3].split(",")), int(sys.argv[4]), int(sys.argv[5])
for s in range(a, b):
    for m in mets:
        try:
            r = evaluate(name, pd.read_csv(f"results/main_tables/samples/{tag}_s{s}.csv"), tuple(m.split("+")))
        except Exception as e:
            r = dict(error=str(e)[:200])
        print("SCORE", tag, s, json.dumps(r), flush=True)
        open("results/main_tables/log.jsonl", "a").write(json.dumps(dict(tag=tag, table=name, s=s, **r)) + "\n")
