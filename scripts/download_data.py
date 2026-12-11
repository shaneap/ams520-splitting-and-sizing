"""Rebuild the frozen data in ./data from the original sources.

You do NOT need this to reproduce the results: the repository already ships with
the exact data used (see data/README.md). Use it only to rebuild or extend the
sample. Yahoo Finance revises adjusted prices when dividends are paid, so a fresh
download can shift reported numbers slightly.

    pip install yfinance requests
    python scripts/download_data.py            # same window as the paper
    python scripts/download_data.py --end 2027-01-01
"""
import argparse, io, os, zipfile
import pandas as pd
import requests
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2004-11-18")   # GLD's first trading day
ap.add_argument("--end", default="2026-10-07")     # exclusive: last day 2026-10-06
ap.add_argument("--only-extra", action="store_true", help="keep prices.csv, rebuild the rest")
a = ap.parse_args()

def get(tickers):
    return yf.download(tickers, start=a.start, end=a.end, auto_adjust=True, progress=False)["Close"]

if not a.only_extra:
    core = get(["SPY", "EFA", "IEF", "TLT", "LQD", "GLD", "^IRX"])
    core.to_csv(os.path.join(DATA, "prices.csv"))
    print("prices.csv", core.shape, core.index[0].date(), "to", core.index[-1].date())

extra = get(["VNQ", "VWO", "TIP", "IWM", "DBC", "^VIX"])
extra.to_csv(os.path.join(DATA, "prices_extra.csv"))
print("prices_extra.csv", extra.shape, extra.index[0].date(), "to", extra.index[-1].date())

url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "F-F_Research_Data_Factors_daily_CSV.zip")
z = zipfile.ZipFile(io.BytesIO(requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).content))
text = z.read(z.namelist()[0]).decode("latin-1")
rows = [l for l in text.splitlines() if l[:8].strip().isdigit() and len(l.split(",")) >= 5]
ff = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date", "MktRF", "SMB", "HML", "RF"])
ff["date"] = pd.to_datetime(ff["date"].astype(str).str.strip(), format="%Y%m%d")
ff = ff.set_index("date").loc[:pd.Timestamp(a.end) - pd.Timedelta(days=1)]
ff.to_csv(os.path.join(DATA, "ff_daily.csv"))
print("ff_daily.csv", ff.shape, ff.index[0].date(), "to", ff.index[-1].date())
