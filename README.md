# Evolution Strategies in Place of Diffusion Generate Tabular Data in CPU Seconds

[![arXiv:2612.35702](https://img.shields.io/badge/arXiv-2612.35702-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.35702)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](#install)
[![CPU only](https://img.shields.io/badge/Hardware-CPU_only-00897B?style=flat)](#install)
[![12 datasets](https://img.shields.io/badge/Datasets-12-7952B3?style=flat)](#data)

Evolution strategies for tabular data generation on a CPU. All commands run from the repository root.

## Install
```
pip install -r requirements.txt            # Python 3.11, CPU only
source env.sh                              # sets $PY and thread counts
```

## Data
```
python data/download.py && python data/process.py      # the 12 tables, TabDiff split
```

## BREED on a table
```
mkdir -p results/main_tables/samples
$PY -W ignore -m experiments.main_tables.gen adult 20                                    # fit once, 20 samplings
$PY -W ignore -m experiments.main_tables.score adult adult_breed density+c2st,mle 0 20   # official scores
$PY -m experiments.main_tables.agg adult_breed                                           # mean and std
```
In Python:
```python
from src.data import Table
import breed
t = Table("adult")
model = breed.fit(t)
synthetic = breed.sample(model, len(t.train), seed=0)
```

## Baselines
```
pip install -r baselines/requirements.txt              # after torch for your CUDA; see the file's header
scripts/run_baseline.sh tabdiff adult 20 0             # method, table, samplings, gpu
python scripts/score.py                                # official scores of every draw under runs/
python scripts/summarize.py                            # results/baselines/summary.csv
```

## Analyses
```
NCPU=8 $PY -m experiments.analyses.run all
$PY -m experiments.cost.timing && $PY -m experiments.cost.analyze
```

## BREED-TS (time series)
```
python experiments/timeseries/download.py                                             # Stocks, Energy, ETTh
MUJOCO_GL=disable python experiments/timeseries/make_mujoco.py data/timeseries/mujoco_raw.npy   # needs dm_control
NCPU=4 $PY -W ignore -m experiments.timeseries.run stocks                             # sines|stocks|etth|mujoco|energy
$PY -m experiments.timeseries.copy_check stocks results/timeseries/stocks.npy         # copy_check_windows for sines, mujoco
```
In Python:
```python
from breed import timeseries
model = timeseries.fit([series])           # list of arrays (steps, features), scaled to [0, 1]
windows = timeseries.sample(model, 1000)   # (1000, 24, features)
```

## Layout
- `breed/tabular.py` BREED, `breed/timeseries/` BREED-TS.
- `data/`, `eval/`, `src/` tables, official TabDiff evaluation, loading and scoring wrappers.
- `baselines/` one folder per baseline (sources and changes in `baselines/README.md`).
- `experiments/` drivers by purpose: `main_tables`, `analyses`, `cost`, `timeseries`; outputs in `results/<same name>/`.
- `scripts/` run one baseline or BREED on a table, score and summarise the draws.
