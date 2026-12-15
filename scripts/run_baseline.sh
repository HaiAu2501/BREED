#!/usr/bin/env bash
# Reproduce one baseline on one table: train once, draw S synthetic tables, record wall-clock times.
# usage: scripts/run_baseline.sh <method> <table> [S=20] [gpu=0]
#   method: smote tabddpm tabsyn tabdiff tabdlm tabpc tabkde  (folders under baselines/), tabpc_full (authors' size)
#   table : adult default shoppers magic beijing news diabetes | abalone wine bank drybean gesture
# Each method is baselines/<method>/train.py (absent for SMOTE) and sample.py; checkpoints go to runs/<method>/<table>/.
# Needs the shared data first: python data/download.py && python data/process.py
# Output: runs/<method>/<table>/{train.log, sample.log, time.json, samples/s<k>.csv, DONE}; scripts/score.py scores them.
# Resumable: a finished training (TRAIN_DONE) is not redone; a finished job (DONE) is skipped.
# Uses the python on PATH (packages: baselines/requirements.txt).
set -euo pipefail
M=$1; T=$2; S=${3:-20}; G=${4:-0}
ROOT=$(cd "$(dirname "$0")/.." && pwd); B=$ROOT/baselines/${M%_full};
[ "$M" = tabpc_full ] && export BREED_TABPC_SIZE=full   # TabPC with the authors' units
 OUT=${RUNS:-$ROOT/runs}/$M/$T   # RUNS: other output root (short test runs)
[ -d "$B" ] || { echo "unknown method $M"; exit 1; }
[ -f "$OUT/DONE" ] && { echo "done already: $OUT"; exit 0; }
mkdir -p "$OUT/samples"
if [ ! -f "$OUT/TRAIN_DONE" ]; then
  t0=$(date +%s.%N)
  if [ -f "$B/train.py" ]; then python "$B/train.py" --table "$T" --gpu "$G" --work "$OUT"; fi > "$OUT/train.log" 2>&1 || { echo "train failed: $OUT/train.log"; tail -5 "$OUT/train.log"; exit 1; }
  python3 -c "print(round($(date +%s.%N) - $t0, 1))" > "$OUT/TRAIN_DONE"
  rm -f "$OUT"/samples/s*.sec   # times of draws of an older model
fi
t1=$(date +%s.%N)
python "$B/sample.py" --table "$T" --gpu "$G" --work "$OUT" --out "$OUT/samples" --draws "$S" > "$OUT/sample.log" 2>&1 || { echo "sampling failed: $OUT/sample.log"; tail -5 "$OUT/sample.log"; exit 1; }
t2=$(date +%s.%N)
# every draw must have the columns of the training split, in the same order, and no missing values
python3 - "$ROOT/data/$T/train.csv" "$OUT/samples" "$S" <<'PY'
import csv, glob, json, os, sys
train, d, S = sys.argv[1], sys.argv[2], int(sys.argv[3])
head = next(csv.reader(open(train)))
files = sorted(glob.glob(os.path.join(d, 's*.csv')))
assert len(files) == S, f'{len(files)} draws, expected {S}'
for f in files:
    rows = list(csv.reader(open(f)))
    assert rows[0] == head, f'{f}: columns {rows[0]} != {head}'
    bad = sum(1 for r in rows[1:] for v in r if v in ('', 'nan', 'NaN', 'inf', '-inf'))
    assert bad == 0, f'{f}: {bad} empty/NaN/inf cells'
    # a full draw has as many rows as the training split (short test runs draw fewer: BREED_SAMPLE_PROPORTION)
    info = json.load(open(os.path.join(os.path.dirname(train), 'info.json')))
    n = info.get('sample_num', info['train_num'])  # 'sample_num' in the info sets another size
    assert os.environ.get('BREED_SAMPLE_PROPORTION') or len(rows) - 1 == n, f'{f}: {len(rows) - 1} rows, expected {n}'
print(f'checked {len(files)} draws, {len(rows) - 1} rows each')
PY
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$G" 2>/dev/null || echo none)
python3 - "$M" "$T" "$S" "$(cat "$OUT/TRAIN_DONE")" "$t1" "$t2" "$gpu" "$(nproc)" "$OUT" > "$OUT/time.json" <<'PY'
import glob, json, sys
m, t, s, tr, t1, t2, gpu, cpus, OUT = sys.argv[1:]
secs = [float(open(f).read()) for f in glob.glob(OUT + "/samples/s*.sec")]   # per-draw times (split draws)
print(json.dumps({"method": m, "table": t, "samplings": int(s), "train_sec": float(tr),
                  "sample_sec_total": round(sum(secs) if len(secs) == int(s) else float(t2) - float(t1), 1), "gpu": gpu, "cpus": int(cpus)}))
PY
touch "$OUT/DONE"; cat "$OUT/time.json"
