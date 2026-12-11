# %% [markdown]
# AMS 520 Phase I: data exploration and first baselines (unchanged from the
# Phase I presentation, now reading the frozen data in ./data)
# "How should I split my money, and how much should be in the market right now?"
#
# Layer 1 (allocation): 1/N vs Minimum Variance (Ledoit-Wolf shrinkage) vs
#                       Equal Risk Contribution vs Hierarchical Risk Parity
# Layer 2 (exposure):   forecast next month's SPY volatility (trailing, EWMA,
#                       HAR, gradient boosting) and scale exposure down when
#                       forecast volatility is above normal (capped at 100%)
#
# Run from the repository root:  python src/phase1.py   (or python run_all.py)
# Outputs go to results/phase1 (figures, CSV tables, summary.txt)
# Works as a script or cell by cell in VS Code / Jupyter (# %% cells).

# %% Setup
import os, sys
import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from scipy.spatial.distance import pdist
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor

# ---------------- configuration ----------------
TICKERS = {
    "SPY": "US stocks (S&P 500)",
    "EFA": "International developed stocks",
    "IEF": "7-10y US Treasuries",
    "TLT": "20+y US Treasuries",
    "LQD": "US investment grade corporate bonds",
    "GLD": "Gold",
}
START = "2004-11-18"        # GLD's first trading day, so every ETF has data
DATA_SOURCE = "csv"          # frozen data; "yfinance" re-downloads (results will drift)
LOOKBACK = 756               # ~3 years of daily returns to estimate covariance
COST_BPS = 10                # transaction cost per unit of turnover (0.10%)
MIN_TRAIN_DAYS = 1260        # ~5 years before the first volatility forecast
HORIZON = 22                 # forecast the next ~1 month (22 trading days)
N_BOOT = 2000                # bootstrap replications
SEED = 520
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.environ.get("AMS520_RESULTS", os.path.join(ROOT, "results")), "phase1")
DATA_FILE = os.path.join(os.environ.get("AMS520_DATA", os.path.join(ROOT, "data")), "prices.csv")
os.makedirs(OUT, exist_ok=True)
SHOW = "ipykernel" in sys.modules
rng = np.random.default_rng(SEED)
summary_lines = []

def log(msg=""):
    print(msg)
    summary_lines.append(str(msg))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.show() if SHOW else plt.close(fig)

# %% Step 1: Load data
# Adjusted closes include dividends, so returns are total returns.
# ^IRX is the 13 week T-bill yield, our risk free rate (and the "cash" asset).
if DATA_SOURCE == "yfinance":
    import yfinance as yf
    raw = yf.download(list(TICKERS) + ["^IRX"], start=START,
                      auto_adjust=True, progress=False)["Close"]
    raw.to_csv(DATA_FILE)
else:
    raw = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)

raw = raw.sort_index()
prices = raw[list(TICKERS)].dropna()
rf_daily = (raw["^IRX"].ffill().reindex(prices.index).ffill() / 100 / 252)
rets = prices.pct_change().dropna()
rf_daily = rf_daily.reindex(rets.index).fillna(0)
log(f"Data: {rets.index[0].date()} to {rets.index[-1].date()}, "
    f"{len(rets)} trading days, {len(TICKERS)} ETFs")

# %% Helper metrics
def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()

def perf(r, rf):
    ex = r - rf.reindex(r.index).fillna(0)
    return pd.Series({
        "Ann. return": (1 + r).prod() ** (252 / len(r)) - 1,
        "Ann. volatility": r.std() * np.sqrt(252),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(252),
        "Max drawdown": max_drawdown(r),
    })

# %% Step 2: Summary statistics per ETF
stats = pd.DataFrame({t: perf(rets[t], rf_daily) for t in TICKERS}).T
stats["Skew"] = rets.skew()
stats["Excess kurtosis"] = rets.kurt()
stats.to_csv(f"{OUT}/table1_etf_stats.csv")
log("\n=== Table 1: ETF summary statistics (full sample) ===")
log(stats.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 5))
(1 + rets).cumprod().plot(ax=ax, logy=True)
ax.set_title("Growth of $1 (log scale, dividends reinvested)")
ax.set_ylabel("Value of $1")
save(fig, "fig01_growth.png")

# %% Step 3: Correlations and the HRP tree
corr = rets.corr()
corr.to_csv(f"{OUT}/table2_correlations.csv")
log("\n=== Table 2: Correlation of daily returns ===")
log(corr.round(2).to_string())

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns)
ax.set_yticks(range(len(corr)), corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation of daily returns")
save(fig, "fig02_correlation.png")

def hrp_linkage(c):
    # Lopez de Prado (2016): correlation -> distance, then cluster on the
    # "distance of distances" exactly as in the paper
    dist = np.sqrt(0.5 * (1 - c.values)).clip(0)
    return linkage(pdist(dist), method="single")

fig, ax = plt.subplots(figsize=(7, 4.5))
dendrogram(hrp_linkage(corr), labels=list(corr.columns), ax=ax)
ax.set_title("HRP clustering of ETFs (closer = more alike)")
ax.set_ylabel("Distance")
save(fig, "fig03_dendrogram.png")

# %% Step 4: Volatility clustering (the motivation for Layer 2)
spy = rets["SPY"]
def acf(x, nlags=60):
    x = x - x.mean()
    denom = (x ** 2).sum()
    return np.array([(x[k:] * x[:-k]).sum() / denom for k in range(1, nlags + 1)])

acf_ret = acf(spy.values)
acf_abs = acf(spy.abs().values)
log("\n=== Volatility clustering in SPY ===")
log(f"Avg autocorrelation of returns, lags 1-20:          {acf_ret[:20].mean():.3f}")
log(f"Avg autocorrelation of |returns| (size), lags 1-20: {acf_abs[:20].mean():.3f}")

fig, axes = plt.subplots(2, 1, figsize=(9, 7))
(spy.rolling(21).std() * np.sqrt(252)).plot(ax=axes[0], color="firebrick")
axes[0].set_title("SPY volatility, rolling 1 month (annualized)")
lags = np.arange(1, 61)
axes[1].bar(lags - 0.2, acf_ret, width=0.4, label="Returns (direction)")
axes[1].bar(lags + 0.2, acf_abs, width=0.4, label="|Returns| (size)")
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_title("Autocorrelation: direction is unpredictable, size is persistent")
axes[1].set_xlabel("Lag (trading days)")
axes[1].legend()
save(fig, "fig04_vol_clustering.png")

# %% Step 5: Layer 1 allocation methods
def w_equal(R):
    n = R.shape[1]
    return np.full(n, 1 / n)

def w_minvar(R):
    S = LedoitWolf().fit(R.values).covariance_ * 252 * 100  # rescale so the optimizer behaves
    n = S.shape[0]
    res = minimize(lambda w: w @ S @ w, np.full(n, 1 / n), jac=lambda w: 2 * S @ w,
                   method="SLSQP", bounds=[(0, 1)] * n, options={"ftol": 1e-12, "maxiter": 500},
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x / res.x.sum()

def w_erc(R):
    S = np.cov(R.values, rowvar=False) * 252 * 100
    n = S.shape[0]
    # convex form of risk parity: min 0.5 y'Sy - mean(log y), then normalize
    f = lambda y: 0.5 * y @ S @ y - np.log(y).sum() / n
    g = lambda y: S @ y - 1 / (n * y)
    res = minimize(f, np.full(n, 1.0), jac=g, method="L-BFGS-B",
                   bounds=[(1e-8, None)] * n)
    return res.x / res.x.sum()

def w_hrp(R):
    S = R.cov()
    order = list(R.columns[leaves_list(hrp_linkage(R.corr()))])
    w = pd.Series(1.0, index=order)

    def cluster_var(items):
        sub = S.loc[items, items].values
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return ivp @ sub @ ivp

    clusters = [order]
    while clusters:
        clusters = [c[a:b] for c in clusters
                    for a, b in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            left, right = clusters[i], clusters[i + 1]
            vl, vr = cluster_var(left), cluster_var(right)
            alpha = 1 - vl / (vl + vr)
            w[left] *= alpha
            w[right] *= 1 - alpha
    return w.reindex(R.columns).values

METHODS = {"1/N": w_equal, "MinVar (shrunk)": w_minvar,
           "Equal Risk Contrib.": w_erc, "HRP": w_hrp}

# Rebalance on the last trading day of each month, using only past data
month_ends = rets.index.to_series().groupby(rets.index.to_period("M")).last()
pos = {d: i for i, d in enumerate(rets.index)}
rebal = [d for d in month_ends if pos[d] >= LOOKBACK]
weights = {m: pd.DataFrame(index=rebal, columns=rets.columns, dtype=float) for m in METHODS}
for d in rebal:
    window = rets.iloc[pos[d] - LOOKBACK + 1: pos[d] + 1]
    for m, fn in METHODS.items():
        weights[m].loc[d] = fn(window)

def backtest(W, R, cost_bps=COST_BPS):
    """Hold target weights for a month, let them drift, rebalance, pay costs."""
    out, turnovers, drifted = [], [], None
    dates = list(W.index)
    for i, d in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else R.index[-1]
        period = R.loc[(R.index > d) & (R.index <= end), W.columns]
        if period.empty:
            continue
        w = W.loc[d].values.astype(float)
        tov = 0.0 if drifted is None else np.abs(w - drifted).sum()
        turnovers.append(tov)
        growth = (1 + period).cumprod().values
        value = growth @ w
        r = np.empty(len(value))
        r[0] = value[0] - 1
        r[1:] = value[1:] / value[:-1] - 1
        r[0] -= tov * cost_bps / 1e4
        out.append(pd.Series(r, index=period.index))
        drifted = growth[-1] * w / value[-1]
    return pd.concat(out), np.mean(turnovers)

l1_rets, l1_tov = {}, {}
for m in METHODS:
    l1_rets[m], l1_tov[m] = backtest(weights[m], rets)
l1 = pd.DataFrame({m: perf(l1_rets[m], rf_daily) for m in METHODS}).T
l1["Avg monthly turnover"] = pd.Series(l1_tov)
l1.to_csv(f"{OUT}/table3_layer1_results.csv")
log(f"\n=== Table 3: Layer 1 out of sample, {l1_rets['1/N'].index[0].date()} "
    f"to {l1_rets['1/N'].index[-1].date()}, net of {COST_BPS} bps costs ===")
log(l1.round(3).to_string())

# %% Step 6: Is the difference real? Block bootstrap vs 1/N
def block_bootstrap_idx(n, block=21):
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return idx % n  # circular, keeps volatility clusters intact

def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)

base = (l1_rets["1/N"] - rf_daily.reindex(l1_rets["1/N"].index)).values
rows = {}
for m in METHODS:
    if m == "1/N":
        continue
    x = (l1_rets[m] - rf_daily.reindex(l1_rets[m].index)).values
    dS, vr = [], []
    for _ in range(N_BOOT):
        i = block_bootstrap_idx(len(x))
        dS.append(sharpe(x[i]) - sharpe(base[i]))
        vr.append(x[i].var() / base[i].var())
    rows[m] = {
        "Sharpe diff vs 1/N": round(sharpe(x) - sharpe(base), 3),
        "Sharpe diff 95% CI": f"[{np.percentile(dS, 2.5):.2f}, {np.percentile(dS, 97.5):.2f}]",
        "Variance ratio vs 1/N": round(x.var() / base.var(), 3),
        "Var ratio 95% CI": f"[{np.percentile(vr, 2.5):.2f}, {np.percentile(vr, 97.5):.2f}]",
    }
boot = pd.DataFrame(rows).T
boot.to_csv(f"{OUT}/table4_bootstrap_vs_1N.csv")
log("\n=== Table 4: Bootstrap comparison vs 1/N (CI excluding 0 for Sharpe, "
    "or 1 for variance, means a real difference) ===")
log(boot.to_string())

# %% Step 7: Layer 1 figures
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for m in METHODS:
    w = (1 + l1_rets[m]).cumprod()
    w.plot(ax=axes[0], label=m)
    (w / w.cummax() - 1).plot(ax=axes[1], label=m)
axes[0].set_title("Layer 1: growth of $1, out of sample, after costs")
axes[0].legend()
axes[1].set_title("Drawdown from previous peak")
save(fig, "fig05_layer1_performance.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, m in zip(axes.ravel(), METHODS):
    W = weights[m].astype(float)
    ax.stackplot(W.index, W.T.values, labels=W.columns)
    ax.set_title(m)
    ax.set_ylim(0, 1)
axes[0, 0].legend(loc="upper left", fontsize=7, ncol=3)
fig.suptitle("Portfolio weights over time")
save(fig, "fig06_layer1_weights.png")

# %% Step 8: Layer 2 volatility forecasting
# Target: average daily variance over the NEXT 22 trading days.
r2 = spy ** 2
rv_d = r2
rv_w = r2.rolling(5).mean()
rv_m = r2.rolling(22).mean()
target = rv_m.shift(-HORIZON)
EPS = 1e-8
feat = pd.DataFrame({
    "log_rv_d": np.log(rv_d + EPS),
    "log_rv_w": np.log(rv_w + EPS),
    "log_rv_m": np.log(rv_m + EPS),
})
har_cols = list(feat.columns)
feat["ret_21"] = spy.rolling(21).sum()           # leverage effect: falls raise vol
feat["ret_63"] = spy.rolling(63).sum()
feat["log_tlt_rv_m"] = np.log((rets["TLT"] ** 2).rolling(22).mean() + EPS)
y = np.log(target + EPS)

# EWMA (RiskMetrics, lambda = 0.94)
ewma = np.empty(len(r2))
ewma[0] = r2.iloc[:22].mean()
for t in range(1, len(r2)):
    ewma[t] = 0.94 * ewma[t - 1] + 0.06 * r2.iloc[t - 1]
ewma = pd.Series(ewma, index=r2.index)

valid = feat.dropna().index
fc_dates = [d for d in month_ends if d in valid and pos[d] >= MIN_TRAIN_DAYS]
fc = pd.DataFrame(index=fc_dates,
                  columns=["Trailing 1m", "EWMA", "HAR", "Gradient boosting", "Realized"],
                  dtype=float)
gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3,
                                    min_samples_leaf=50, random_state=SEED)
for d in fc_dates:
    # only train on days whose 22 day target was fully observed by date d
    train = feat.index[(feat.index <= rets.index[pos[d] - HORIZON])]
    train = train[train.isin(valid) & y.loc[train].notna().values]
    Xh = np.column_stack([np.ones(len(train)), feat.loc[train, har_cols].values])
    beta, *_ = np.linalg.lstsq(Xh, y.loc[train].values, rcond=None)
    resid_var = np.var(y.loc[train].values - Xh @ beta)
    x_now = np.r_[1, feat.loc[d, har_cols].values]
    fc.loc[d, "HAR"] = np.exp(x_now @ beta + 0.5 * resid_var)
    gbm.fit(feat.loc[train].values, y.loc[train].values)
    resid_g = y.loc[train].values - gbm.predict(feat.loc[train].values)
    fc.loc[d, "Gradient boosting"] = np.exp(
        gbm.predict(feat.loc[[d]].values)[0] + 0.5 * np.var(resid_g))
    fc.loc[d, "Trailing 1m"] = rv_m.loc[d]
    fc.loc[d, "EWMA"] = ewma.loc[d]
    fc.loc[d, "Realized"] = target.loc[d]

def qlike(real, f):
    q = real / f
    return np.mean(q - np.log(q) - 1)

ev = fc.dropna()
acc = {}
for m in ["Trailing 1m", "EWMA", "HAR", "Gradient boosting"]:
    acc[m] = {
        "QLIKE (lower better)": qlike(ev["Realized"], ev[m]),
        "RMSE of ann. vol": np.sqrt(np.mean((np.sqrt(ev["Realized"] * 252)
                                             - np.sqrt(ev[m] * 252)) ** 2)),
        "Corr(log fcst, log real)": np.corrcoef(np.log(ev[m]), np.log(ev["Realized"]))[0, 1],
    }
acc = pd.DataFrame(acc).T
acc.to_csv(f"{OUT}/table5_vol_forecast_accuracy.csv")
log(f"\n=== Table 5: Volatility forecast accuracy, {len(ev)} monthly forecasts "
    f"({ev.index[0].date()} to {ev.index[-1].date()}) ===")
log(acc.round(4).to_string())

fig, ax = plt.subplots(figsize=(9, 5))
(np.sqrt(ev["Realized"] * 252)).plot(ax=ax, color="black", lw=2, label="Realized (what happened)")
for m in ["Trailing 1m", "HAR", "Gradient boosting"]:
    (np.sqrt(ev[m] * 252)).plot(ax=ax, alpha=0.8, label=m)
ax.set_title("SPY: forecast vs realized next month volatility (annualized)")
ax.legend()
save(fig, "fig07_vol_forecasts.png")

# %% Step 9: Layer 2 volatility managed SPY
# Exposure = typical vol / forecast vol, capped at 100%; the rest sits in T-bills.
# "Typical vol" is the median of everything seen so far, so nothing peeks ahead.
R2 = pd.DataFrame({"SPY": spy, "CASH": rf_daily})
typical = np.sqrt(rv_m).expanding().median()
l2_rets, l2_tov, exposure = {}, {}, {}
for m in ["Trailing 1m", "EWMA", "HAR", "Gradient boosting"]:
    e = (typical.loc[fc.index] / np.sqrt(fc[m].astype(float))).clip(upper=1.0)
    exposure[m] = e
    W = pd.DataFrame({"SPY": e, "CASH": 1 - e})
    l2_rets[m], l2_tov[m] = backtest(W, R2)
W_bh = pd.DataFrame({"SPY": 1.0, "CASH": 0.0}, index=fc.index)
l2_rets["Buy & hold SPY"], l2_tov["Buy & hold SPY"] = backtest(W_bh, R2)
l2 = pd.DataFrame({m: perf(l2_rets[m], rf_daily) for m in l2_rets}).T
l2["Avg exposure"] = pd.Series({m: exposure[m].mean() for m in exposure}).reindex(l2.index).fillna(1.0)
l2["Avg monthly turnover"] = pd.Series(l2_tov)
l2.to_csv(f"{OUT}/table6_layer2_results.csv")
log("\n=== Table 6: Volatility managed SPY vs buy and hold (net of costs) ===")
log(l2.round(3).to_string())

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for m in ["Trailing 1m", "HAR", "Gradient boosting"]:
    exposure[m].plot(ax=axes[0], label=m, drawstyle="steps-post")
axes[0].set_title("Share of money in SPY (rest in T-bills)")
axes[0].set_ylim(0, 1.05)
axes[0].legend()
for m in ["Buy & hold SPY", "Trailing 1m", "HAR", "Gradient boosting"]:
    (1 + l2_rets[m]).cumprod().plot(ax=axes[1], label=m)
axes[1].set_title("Growth of $1")
axes[1].legend()
save(fig, "fig08_layer2_performance.png")

# %% Save the text summary (paste this back into the chat for interpretation)
with open(f"{OUT}/summary.txt", "w") as f:
    f.write("\n".join(summary_lines))
print(f"\nDone. Figures, tables and summary.txt saved to {OUT}")
