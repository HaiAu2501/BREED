"""Data of the time-series tables into data/timeseries/ (Sines is generated in metrics.py, MuJoCo by make_mujoco.py).
usage (repo root): python experiments/timeseries/download.py"""
import os, urllib.request

OUT = "data/timeseries"
FILES = {
    "stock_data.csv": "https://raw.githubusercontent.com/jsyoon0823/TimeGAN/master/data/stock_data.csv",
    "energy_data.csv": "https://raw.githubusercontent.com/jsyoon0823/TimeGAN/master/data/energy_data.csv",
    "ETTh1.csv": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
}
os.makedirs(OUT, exist_ok=True)
for f, url in FILES.items():
    if not os.path.exists(f"{OUT}/{f}"):
        urllib.request.urlretrieve(url, f"{OUT}/{f}"); print(f)
