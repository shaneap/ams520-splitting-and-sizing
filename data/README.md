# Data

All data used in the project is in this folder (about 2.2 MB in total), so no
download or external link is needed to reproduce the results. The files are a
frozen snapshot: the price files were downloaded on 2026-10-06 (`prices.csv`)
and 2026-12-08 (`prices_extra.csv`, `ff_daily.csv`), both ending on
**2026-10-06** so every phase uses the same sample.

| File | Contents | Source | Rows | Period |
| --- | --- | --- | --- | --- |
| `prices.csv` | Daily adjusted closes (dividends reinvested) for SPY, EFA, IEF, TLT, LQD, GLD, plus `^IRX`, the 13 week T-bill yield in percent | Yahoo Finance via `yfinance`, `auto_adjust=True` | 5,504 | 2004-11-18 to 2026-10-06 |
| `prices_extra.csv` | Daily adjusted closes for VNQ, VWO, TIP, IWM, DBC (the expanded 11 ETF universe), plus `^VIX` | Yahoo Finance via `yfinance`, `auto_adjust=True` | 5,506 | 2004-11-18 to 2026-10-06 (DBC from 2006-02-06, VWO from 2005-03-10) |
| `ff_daily.csv` | Fama-French daily factors in percent: `MktRF` (US market minus T-bill), `SMB`, `HML`, `RF` | [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | 26,360 | 1926-07-01 to 2026-10-30 in the file; the code uses it only through 2026-10-06, the ETF sample's last day |

MD5 checksums, to confirm you have the exact files used:

```
336788916f3316bbd90376a512e43c63  prices.csv
a4fa4dd10199111e009861a4421b0c70  prices_extra.csv
f9277e3cf804dd08649eba179bcb6c59  ff_daily.csv
```

How each series is used:

* Returns are simple daily returns of the adjusted closes, so they are total returns.
* The risk free rate is `^IRX / 100 / 252` per trading day. It is the Sharpe ratio
  benchmark and the return on the "cash" (T-bill) part of every portfolio.
* `^VIX` is converted to a daily variance forecast, `(VIX / 100)^2 / 252`.
* The long history test uses the US market return `(MktRF + RF) / 100` and `RF / 100`. US markets
  traded on Saturdays before 1952, so its annualized figures use the sample's actual trading days
  per calendar year rather than 252.

To rebuild the files from the original sources, run `python scripts/download_data.py`
(needs `pip install yfinance requests` and an internet connection). Yahoo revises
adjusted prices after dividends, so a fresh download can move reported numbers slightly;
use the files here to reproduce the reported results exactly.
