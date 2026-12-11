"""Shared code for the AMS 520 project "Splitting and Sizing".

Everything the three phases have in common lives here: configuration, the
frozen data loader, performance metrics, the formal tests (Ledoit-Wolf,
Diebold-Mariano, Newey-West regressions), the four allocation methods,
the backtester and the volatility forecasting features.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from sklearn.covariance import LedoitWolf

# ---------------- configuration ----------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("AMS520_DATA", os.path.join(ROOT, "data"))
RESULTS = os.environ.get("AMS520_RESULTS", os.path.join(ROOT, "results"))

CORE = ["SPY", "EFA", "IEF", "TLT", "LQD", "GLD"]
EXTRA = ["VNQ", "VWO", "TIP", "IWM", "DBC"]   # REITs, EM stocks, TIPS, small caps, commodities
LOOKBACK = 756          # ~3 years of daily returns to estimate covariance
COST_BPS = 10           # transaction cost per unit of turnover (0.10%)
MIN_TRAIN_DAYS = 1260   # ~5 years before the first volatility forecast
HORIZON = 22            # forecast the next ~1 month (22 trading days)
N_BOOT = 2000           # bootstrap replications
SEED = 520
EPS = 1e-8
EXEC_LAG = 1            # trade at the close one trading day AFTER the signal (no same close fills)
LOG_FLOOR = 1e-7        # floor for squared returns before taking logs (a 0.03% daily move)


def flog(x):
    """log with a floor, so a zero return day does not produce log(1e-8) = -18.4."""
    return np.log(np.maximum(x, LOG_FLOOR))

# deck colors, so figures drop straight into the slides
DARK, LIGHT, ORANGE, BLUE = "#14213D", "#F7F5F0", "#D9692B", "#2F6690"
PALETTE = [DARK, ORANGE, BLUE, "#6A994E", "#8C6D46", "#9AA3AF", "#B5179E", "#3A86A8"]


def use_deck_style():
    plt.rcParams.update({
        "figure.facecolor": LIGHT, "axes.facecolor": LIGHT, "savefig.facecolor": LIGHT,
        "axes.edgecolor": DARK, "axes.labelcolor": DARK, "text.color": DARK,
        "xtick.color": DARK, "ytick.color": DARK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.prop_cycle": plt.cycler(color=PALETTE),
        "font.size": 11, "axes.titlesize": 13, "legend.frameon": False,
    })


class Logger:
    """Prints and keeps every line, so each phase can save a text summary."""
    def __init__(self):
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.append(str(msg))

    def save(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def saver(out_dir, show=False):
    os.makedirs(out_dir, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=160)
        plt.show() if show else plt.close(fig)
    return save


# ---------------- data (frozen CSVs in ./data) ----------------
def _read(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing. The repository ships with the frozen data; if you "
            "deleted it, run `python scripts/download_data.py` to rebuild it.")
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def load_core():
    """Six core ETFs plus the 13 week T-bill yield, Nov 2004 to Oct 2026.
    Returns (daily total returns, daily risk free rate)."""
    raw = _read("prices.csv")
    prices = raw[CORE].dropna()
    rets = prices.pct_change().dropna()
    rf = (raw["^IRX"].ffill().reindex(rets.index).ffill() / 100 / 252).fillna(0)
    return rets, rf


def load_extra():
    """Five extra ETFs and VIX on the same calendar as the core data."""
    return _read("prices_extra.csv")


def load_french():
    """Ken French daily US market factors, in percent."""
    return _read("ff_daily.csv")


# ---------------- metrics and formal tests ----------------
def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()

def cvar95(r):
    q = np.quantile(r, 0.05)
    return r[r <= q].mean()

def periods_per_year(r):
    """Trading days per calendar year in this sample (about 252 now, more before 1952 when
    US markets also traded on Saturdays)."""
    years = (r.index[-1] - r.index[0]).days / 365.25
    return len(r) / years


def perf(r, rf, ppy=252):
    """Annualized metrics. ppy = trading days per year; pass ppy="calendar" for samples
    whose trading calendar changed (the Ken French history before 1952)."""
    if ppy == "calendar":
        ppy = periods_per_year(r)
    ex = r - rf.reindex(r.index).fillna(0)
    return pd.Series({
        "Ann. return": (1 + r).prod() ** (ppy / len(r)) - 1,
        "Ann. volatility": r.std() * np.sqrt(ppy),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(ppy),
        "Max drawdown": max_drawdown(r),
        "CVaR 95% (daily)": cvar95(r),
    })

def nw_lags(T):
    return int(np.floor(4 * (T / 100) ** (2 / 9)))

def hac_cov(Y, lags=None):
    """Newey-West (Bartlett) long run covariance of the columns of Y."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    T = len(Y)
    lags = nw_lags(T) if lags is None else lags
    Y = Y - Y.mean(axis=0)
    S = Y.T @ Y / T
    for l in range(1, lags + 1):
        G = Y[l:].T @ Y[:-l] / T
        S += (1 - l / (lags + 1)) * (G + G.T)
    return S

def lw_sharpe_test(x, y):
    """Ledoit & Wolf (2008) HAC test of Sharpe(x) - Sharpe(y), daily excess returns.
    Returns annualized difference, standard error, 95% CI and two sided p-value."""
    x, y = np.asarray(x), np.asarray(y)
    T = len(x)
    m1, m2, g1, g2 = x.mean(), y.mean(), (x ** 2).mean(), (y ** 2).mean()
    s1, s2 = g1 - m1 ** 2, g2 - m2 ** 2
    diff = m1 / np.sqrt(s1) - m2 / np.sqrt(s2)
    grad = np.array([g1 / s1 ** 1.5, -g2 / s2 ** 1.5,
                     -0.5 * m1 / s1 ** 1.5, 0.5 * m2 / s2 ** 1.5])
    Psi = hac_cov(np.column_stack([x, y, x ** 2, y ** 2]))
    se = np.sqrt(grad @ Psi @ grad / T)
    a = np.sqrt(252)
    p = 2 * stats.norm.sf(abs(diff / se))
    return diff * a, se * a, (diff - 1.96 * se) * a, (diff + 1.96 * se) * a, p

def lw_variance_test(x, y):
    """Ledoit & Wolf (2011) HAC test of log Var(x) - log Var(y).
    Returns variance ratio, 95% CI and two sided p-value (H0: ratio = 1)."""
    x, y = np.asarray(x), np.asarray(y)
    T = len(x)
    m1, m2, g1, g2 = x.mean(), y.mean(), (x ** 2).mean(), (y ** 2).mean()
    s1, s2 = g1 - m1 ** 2, g2 - m2 ** 2
    d = np.log(s1) - np.log(s2)
    grad = np.array([-2 * m1 / s1, 2 * m2 / s2, 1 / s1, -1 / s2])
    Psi = hac_cov(np.column_stack([x, y, x ** 2, y ** 2]))
    se = np.sqrt(grad @ Psi @ grad / T)
    p = 2 * stats.norm.sf(abs(d / se))
    return np.exp(d), np.exp(d - 1.96 * se), np.exp(d + 1.96 * se), p

def dm_test(loss_a, loss_b, h=1):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small sample
    correction. Negative statistic = model a has lower loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    T = len(d)
    var = hac_cov(d)[0, 0] / T
    stat = d.mean() / np.sqrt(var)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return stat, p

def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a family of tests (NaNs left as NaN)."""
    p = pd.Series(pvals, dtype=float)
    ok = p.dropna().sort_values()
    m, running, out = len(ok), 0.0, pd.Series(np.nan, index=p.index)
    for i, (k, v) in enumerate(ok.items()):
        running = max(running, min(1.0, (m - i) * v))
        out[k] = running
    return out


def clark_west(y, f_small, f_big):
    """Clark-West (2007) test that a larger model nesting a smaller one forecasts better
    (squared error). One sided: a positive t means the larger model helps."""
    y, fs, fb = map(np.asarray, (y, f_small, f_big))
    adj = (y - fs) ** 2 - ((y - fb) ** 2 - (fs - fb) ** 2)
    T = len(adj)
    t = adj.mean() / np.sqrt(hac_cov(adj)[0, 0] / T)
    return t, stats.norm.sf(t)


def ols_hac(y, X):
    """OLS with Newey-West standard errors. X should include a constant."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    T = len(y)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X / T)
    S = hac_cov(X * e[:, None])
    V = XtX_inv @ S @ XtX_inv / T
    return beta, np.sqrt(np.diag(V)), e

def monthly(r):
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1

def numeric(df):
    """Turn number columns back into floats (tables mixing numbers and CI text)."""
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() == df[c].notna().sum():
            df[c] = conv
    return df

# ---------------- allocation methods and backtester ----------------
def w_equal(R):
    n = R.shape[1]
    return np.full(n, 1 / n)

def w_minvar(R):
    S = LedoitWolf().fit(R.values).covariance_ * 252 * 100
    n = S.shape[0]
    res = minimize(lambda w: w @ S @ w, np.full(n, 1 / n), jac=lambda w: 2 * S @ w,
                   method="SLSQP", bounds=[(0, 1)] * n, options={"ftol": 1e-12, "maxiter": 500},
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x / res.x.sum()

def w_erc(R):
    S = np.cov(R.values, rowvar=False) * 252 * 100
    n = S.shape[0]
    f = lambda y: 0.5 * y @ S @ y - np.log(y).sum() / n
    g = lambda y: S @ y - 1 / (n * y)
    res = minimize(f, np.full(n, 1.0), jac=g, method="L-BFGS-B",
                   bounds=[(1e-8, None)] * n)
    return res.x / res.x.sum()

def hrp_linkage(c, method="single"):
    dist = np.sqrt(np.clip(0.5 * (1 - c.values), 0, None))
    return linkage(pdist(dist), method=method)

def w_hrp(R, method="single"):
    S = R.cov()
    order = list(R.columns[leaves_list(hrp_linkage(R.corr(), method))])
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

def rebal_dates(index, freq="M", min_pos=0):
    p = {d: i for i, d in enumerate(index)}
    ends = index.to_series().groupby(index.to_period(freq)).last()
    return [d for d in ends if p[d] >= min_pos]

def compute_weights(R, fn, dates, lookback):
    p = {d: i for i, d in enumerate(R.index)}
    W = pd.DataFrame(index=dates, columns=R.columns, dtype=float)
    for d in dates:
        W.loc[d] = fn(R.iloc[p[d] - lookback + 1: p[d] + 1])
    return W

def backtest(W, R, cost_bps=COST_BPS, lag=None):
    """Hold target weights until the next rebalance, let them drift, pay costs.
    Weights decided at the close of date d are traded at the close `lag` trading days
    later (EXEC_LAG = 1 by default), so no trade fills at the price that produced its
    signal. Costs are charged on risky assets only: moving money in or out of T-bills
    ("CASH") is not charged twice. Returns daily returns and annualized turnover."""
    lag = EXEC_LAG if lag is None else lag
    if lag:
        idx = {d: i for i, d in enumerate(R.index)}
        moved = [R.index[idx[d] + lag] if idx[d] + lag < len(R.index) else None for d in W.index]
        keep = [m is not None for m in moved]
        W = W.loc[keep].copy()
        W.index = [m for m in moved if m is not None]
    risky = np.array([c != "CASH" for c in W.columns])
    out, tovs, drifted = [], [], None
    dates = list(W.index)
    for i, d in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else R.index[-1]
        period = R.loc[(R.index > d) & (R.index <= end), W.columns]
        if period.empty:
            continue
        w = W.loc[d].values.astype(float)
        tov = 0.0 if drifted is None else np.abs(w - drifted)[risky].sum()
        tovs.append(tov)
        growth = (1 + period).cumprod().values
        value = growth @ w
        r = np.empty(len(value))
        r[0] = value[0] - 1
        r[1:] = value[1:] / value[:-1] - 1
        r[0] -= tov * cost_bps / 1e4
        out.append(pd.Series(r, index=period.index))
        drifted = growth[-1] * w / value[-1]
    r = pd.concat(out)
    years = len(r) / 252
    return r, np.sum(tovs) / years

def eff_n(W):
    W = W.astype(float)
    return (1 / (W ** 2).sum(axis=1)).mean()

def excess(r, rf):
    return r - rf.reindex(r.index).fillna(0)


def active_vs(r, bench, rf):
    """Return over a benchmark at matched market exposure: excess(r) - beta * excess(bench),
    with beta from a daily regression. Its mean is the strategy's alpha over the
    benchmark and its Sharpe is the appraisal (information) ratio."""
    y = excess(r, rf)
    x = excess(bench, rf).reindex(y.index)
    ok = x.notna()
    y, x = y[ok], x[ok]
    beta = np.cov(y, x)[0, 1] / x.var()
    return y - beta * x

