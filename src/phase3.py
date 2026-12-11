# %% [markdown]
# AMS 520 Phase III: the combined system, a regime model, accuracy vs returns, and
# overfitting checks
#
#   Part A  Combined system: the Layer 2 volatility overlay on top of every Layer 1
#           portfolio, from Dec 2007 so 2008 is included. The key benchmark is the same
#           portfolio held at a CONSTANT exposure equal to the overlay's average, so the
#           test isolates timing from simply holding less risk.
#   Part B  A hidden Markov regime model (2 states, stocks and bonds jointly), fit by
#           Baum-Welch on past data only and used through its FILTERED probabilities,
#           as another volatility forecaster and as a view of stock-bond regimes.
#   Part C  Does forecast accuracy translate into portfolio value? Each forecaster is
#           scored under three exposure rules: the pre-registered rule (anchored to the
#           median of past realized volatility, capped at 100%), a rule anchored to each
#           forecaster's own past forecasts, and an uncapped rule (up to 2x).
#   Part D  Probability of Backtest Overfitting (combinatorially symmetric cross
#           validation, Bailey et al. 2017) for each family of variants.
#   Part E  Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014), per family, with a
#           hurdle scaled to each variant's sample length.
#
# Run from the repository root after phase2:  python src/phase3.py
# Outputs go to results/phase3

# %% Setup
import os, sys, time, itertools
import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import *

OUT = os.path.join(RESULTS, "phase3")
P2 = os.path.join(RESULTS, "phase2")
SHOW = "ipykernel" in sys.modules
save = saver(OUT, SHOW)
log = Logger()
use_deck_style()
rng = np.random.default_rng(SEED)
T0 = time.time()
fmt = lambda df: df.to_string(float_format=lambda v: f"{v:.3f}")

for f in ["p2_forecasts.csv", "trials_active_returns.csv", "trials_returns.csv"]:
    if not os.path.exists(os.path.join(P2, f)):
        raise FileNotFoundError(f"results/phase2/{f} not found; run src/phase2.py first.")

rets, rf_daily = load_core()
excess = lambda r: common.excess(r, rf_daily)
pos = {d: i for i, d in enumerate(rets.index)}
active_new, trials_new = {}, {}     # Phase III variants: alpha over benchmark, and excess returns


def sharpe(x):
    x = np.asarray(x)
    return x.mean() / x.std() * np.sqrt(252)


def alpha_vs(r, bench, freq_rf=rf_daily):
    """Monthly regression of r on bench (both in excess of T-bills), HAC errors."""
    mm, mb, mrf = monthly(r), monthly(bench), monthly(freq_rf.reindex(r.index).fillna(0))
    idx = mm.index.intersection(mb.index)
    y, x = (mm - mrf).loc[idx].values, (mb - mrf).loc[idx].values
    beta, se, e = ols_hac(y, np.column_stack([np.ones(len(y)), x]))
    a, ase = beta[0] * 12, se[0] * 12
    return {"Timing alpha (ann.)": a, "Alpha t": beta[0] / se[0],
            "Alpha lo": a - 1.96 * ase, "Alpha hi": a + 1.96 * ase, "Beta": beta[1]}


def window_dd(r, a, b):
    x = r.loc[a:b]
    return max_drawdown(x) if len(x) > 5 else np.nan


def trough_date(r):
    w = (1 + r).cumprod()
    return (w / w.cummax() - 1).idxmin().date()


def dd_gap_ci(r_a, r_b, block=63, reps=1000):
    """Block bootstrap 95% CI for maxDD(a) - maxDD(b), drawdowns as negative numbers, so a
    positive gap means a has the smaller worst loss. Paired days resampled in 3 month blocks."""
    a, b = r_a.values, r_b.reindex(r_a.index).values
    n = len(a)
    out = np.empty(reps)
    for k in range(reps):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        i = ((starts[:, None] + np.arange(block)[None, :]).ravel()[:n]) % n
        wa, wb = np.cumprod(1 + a[i]), np.cumprod(1 + b[i])
        out[k] = (wa / np.maximum.accumulate(wa) - 1).min() - (wb / np.maximum.accumulate(wb) - 1).min()
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


log(f"Data: {rets.index[0].date()} to {rets.index[-1].date()}, {len(rets)} trading days; "
    f"trades fill {EXEC_LAG} trading day after each signal")

# %% Part A: the combined system (overlay on each Layer 1 portfolio)
t = time.time()
rb = rebal_dates(rets.index, "M", LOOKBACK)
weights = {m: compute_weights(rets, fn, rb, LOOKBACK) for m, fn in METHODS.items()}
weights["60/40 (SPY/IEF)"] = pd.DataFrame(0.0, index=rb, columns=rets.columns)
weights["60/40 (SPY/IEF)"][["SPY", "IEF"]] = [0.6, 0.4]
L1 = list(weights)
R = rets.copy()
R["CASH"] = rf_daily


def overlay_forecasts(W):
    """For each rebalance date, rebuild the portfolio's past returns with today's
    weights (past data only), then forecast its next month variance with
    HAR (log, refit every month) and with the trailing month."""
    rows = {}
    for d in W.index:
        hist = rets.iloc[: pos[d] + 1].values @ W.loc[d].values.astype(float)
        r2 = pd.Series(hist ** 2)
        rv_d, rv_w, rv_m = r2, r2.rolling(5).mean(), r2.rolling(22).mean()
        X = np.column_stack([flog(rv_d), flog(rv_w), flog(rv_m)])
        y = flog(rv_m.shift(-HORIZON)).values
        n = len(hist)
        ok = np.arange(n) <= n - 1 - HORIZON
        ok &= ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        Xc = np.column_stack([np.ones(ok.sum()), X[ok]])
        beta, *_ = np.linalg.lstsq(Xc, y[ok], rcond=None)
        rv = np.var(y[ok] - Xc @ beta)
        rows[d] = {"HAR": np.exp(np.r_[1, X[-1]] @ beta + 0.5 * rv),
                   "Trailing 1m": rv_m.iloc[-1],
                   "typical": np.sqrt(rv_m).median()}
    return pd.DataFrame(rows).T


def with_cash(W, e):
    out = W.astype(float).mul(e, axis=0)
    out["CASH"] = 1 - e
    return out


combo_rows, combo_rets, combo_exp, l1_alone = {}, {}, {}, {}
OVERLAYS = ["HAR", "Trailing 1m"]
for m in L1:
    W = weights[m]
    base, _ = backtest(with_cash(W, pd.Series(1.0, index=W.index)), R)
    l1_alone[m] = base
    fo = overlay_forecasts(W)
    for ov in OVERLAYS:
        e = (fo["typical"] / np.sqrt(fo[ov])).clip(upper=1.0)
        r, tov = backtest(with_cash(W, e), R)
        matched, _ = backtest(with_cash(W, pd.Series(e.mean(), index=W.index)), R)
        key = f"{m} + {ov} overlay"
        combo_rets[key], combo_exp[key] = r, e
        combo_rets[f"{key} matched"] = matched
        name = f"L1+L2 | {m} + {ov} overlay | core, 756d, monthly"
        active_new[name] = active_vs(r, base, rf_daily)
        trials_new[name] = excess(r)
        vr, vlo, vhi, pV = lw_variance_test(excess(r).values, excess(base).values)
        vm, vmlo, vmhi, pVm = lw_variance_test(excess(r).values, excess(matched).values)
        dS, _, slo, shi, pS = lw_sharpe_test(excess(r).values, excess(matched).values)
        glo, ghi = dd_gap_ci(r, matched)
        combo_rows[(m, ov)] = {
            **perf(r, rf_daily).to_dict(),
            "Alone: Sharpe": perf(base, rf_daily)["Sharpe"],
            "Alone: Max DD": max_drawdown(base),
            "Matched: Sharpe": perf(matched, rf_daily)["Sharpe"],
            "Matched: Max DD": max_drawdown(matched),
            "Avg exposure": e.mean(), "Turnover / yr": tov,
            "Var ratio vs alone": vr,
            "Var ratio vs matched": vm, "Var lo": vmlo, "Var hi": vmhi, "Var p (matched)": pVm,
            "Sharpe diff vs matched": dS, "Sharpe p (matched)": pS,
            "DD gap vs matched": max_drawdown(r) - max_drawdown(matched), "DD gap lo": glo, "DD gap hi": ghi,
            "Trough": str(trough_date(r)), "Trough alone": str(trough_date(base)),
            **alpha_vs(r, base),
            "2008 DD": window_dd(r, "2007-10-01", "2009-06-30"),
            "2008 DD matched": window_dd(matched, "2007-10-01", "2009-06-30"),
            "2020 DD": window_dd(r, "2020-01-01", "2020-12-31"),
            "2020 DD matched": window_dd(matched, "2020-01-01", "2020-12-31"),
            "2022 DD": window_dd(r, "2022-01-01", "2022-12-31"),
            "2022 DD matched": window_dd(matched, "2022-01-01", "2022-12-31"),
        }
combo = numeric(pd.DataFrame(combo_rows).T)
combo.index.names = ["Layer 1", "Overlay"]
combo.to_csv(f"{OUT}/p3_table1_combined_system.csv")
period = f"{l1_alone['1/N'].index[0].date()} to {l1_alone['1/N'].index[-1].date()}"
log(f"\n=== P3 Table 1: Combined system, {period}, net of {COST_BPS} bps ===")
log("Each Layer 1 portfolio alone, with the volatility overlay, and at a constant "
    "exposure matched to the overlay's average (the fair benchmark)")
log(fmt(combo[["Ann. return", "Ann. volatility", "Sharpe", "Max drawdown", "Avg exposure",
               "Alone: Max DD", "Matched: Sharpe", "Matched: Max DD"]]))
log("\n=== P3 Table 2: Does timing beat the same average exposure? (overlay vs matched) ===")
log("Var ratio < 1 with small p = timing lowers risk beyond holding less. DD gap = overlay "
    "max drawdown minus matched (positive = smaller loss), 95% block bootstrap CI.")
log(fmt(combo[["Var ratio vs matched", "Var lo", "Var hi", "Var p (matched)",
               "Sharpe diff vs matched", "Sharpe p (matched)", "DD gap vs matched", "DD gap lo",
               "DD gap hi", "Timing alpha (ann.)", "Alpha t"]]))
log("\n=== P3 Table 3: Worst drawdown inside each crisis window, overlay vs matched exposure ===")
log(fmt(combo[["2008 DD", "2008 DD matched", "2020 DD", "2020 DD matched",
               "2022 DD", "2022 DD matched", "Trough", "Trough alone"]]))
log(f"(Part A took {time.time() - t:.0f}s)")

# %% Part B: a hidden Markov regime model, fit from scratch (Baum-Welch)
t = time.time()
X_hmm = rets[["SPY", "IEF"]].values * 100       # percent daily returns, stocks and bonds jointly


def _logpdf(X, mu, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)


def _emissions(X, p):
    lb = np.column_stack([_logpdf(X, p["mu"][k], p["cov"][k]) for k in range(len(p["pi"]))])
    mx = lb.max(1, keepdims=True)
    return np.exp(lb - mx), mx.ravel()


def hmm_forward(X, p):
    """Scaled forward pass: filtered state probabilities P(state_t | data up to t)."""
    B, _ = _emissions(X, p)
    T, K = B.shape
    alpha = np.empty((T, K))
    a = p["pi"] * B[0]
    alpha[0] = a / a.sum()
    A = p["A"]
    for t_ in range(1, T):
        a = (alpha[t_ - 1] @ A) * B[t_]
        alpha[t_] = a / a.sum()
    return alpha


def hmm_fit(X, init, n_iter=40, tol=1e-4):
    """Baum-Welch for a Gaussian HMM with full covariances (scaled forward-backward)."""
    p = {k: v.copy() for k, v in init.items()}
    K, prev = len(p["pi"]), -np.inf
    for _ in range(n_iter):
        B, mx = _emissions(X, p)
        T = len(X)
        alpha, c = np.empty((T, K)), np.empty(T)
        a = p["pi"] * B[0]; c[0] = a.sum(); alpha[0] = a / c[0]
        for t_ in range(1, T):
            a = (alpha[t_ - 1] @ p["A"]) * B[t_]; c[t_] = a.sum(); alpha[t_] = a / c[t_]
        beta = np.empty((T, K)); beta[-1] = 1.0
        for t_ in range(T - 2, -1, -1):
            beta[t_] = (p["A"] @ (B[t_ + 1] * beta[t_ + 1])) / c[t_ + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        xi = (alpha[:-1, :, None] * p["A"][None] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
        p["pi"] = gamma[0]
        p["A"] = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
        for k in range(K):
            w = gamma[:, k] / gamma[:, k].sum()
            p["mu"][k] = w @ X
            Z = X - p["mu"][k]
            p["cov"][k] = (Z * w[:, None]).T @ Z + 1e-6 * np.eye(X.shape[1])
        ll = np.log(c).sum() + mx.sum()
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    order = np.argsort([p["cov"][k][0, 0] for k in range(K)])     # state 0 = calm, 1 = turbulent
    return {"pi": p["pi"][order], "A": p["A"][np.ix_(order, order)],
            "mu": p["mu"][order], "cov": p["cov"][order]}


def hmm_init(X):
    calm = np.abs(X[:, 0]) <= np.median(np.abs(X[:, 0]))
    mu = np.array([X[calm].mean(0), X[~calm].mean(0)])
    cov = np.array([np.cov(X[calm].T), np.cov(X[~calm].T)])
    return {"pi": np.array([0.5, 0.5]), "A": np.array([[0.98, 0.02], [0.04, 0.96]]), "mu": mu, "cov": cov}


fc = pd.read_csv(f"{P2}/p2_forecasts.csv", index_col=0, parse_dates=True)
hmm_rows, params, fits = {}, None, {}
for k, d in enumerate(fc.index):
    hist = X_hmm[: pos[d] + 1]
    if params is None or d.month == 1:          # refit every January on all data so far
        params = hmm_fit(hist, params if params is not None else hmm_init(hist),
                         n_iter=100 if params is None else 30)
        fits[d] = params
    pt = hmm_forward(hist, params)[-1]          # filtered: uses data up to d only
    probs, ev2 = pt.copy(), 0.0
    for h in range(HORIZON):                    # expected squared SPY return over next 22 days
        probs = probs @ params["A"]
        ev2 += probs @ (params["cov"][:, 0, 0] + params["mu"][:, 0] ** 2)
    hmm_rows[d] = {"forecast": ev2 / HORIZON / 1e4, "p_turbulent": pt[1]}
hmm = pd.DataFrame(hmm_rows).T
hmm.to_csv(f"{OUT}/p3_hmm_filtered.csv")   # filtered regime probabilities (used by the slides)
fc["HMM regime"] = hmm["forecast"]
last = fits[max(fits)]
reg = pd.DataFrame({
    "SPY vol (ann.)": np.sqrt(last["cov"][:, 0, 0] * 252) / 100,
    "IEF vol (ann.)": np.sqrt(last["cov"][:, 1, 1] * 252) / 100,
    "Stock-bond corr": last["cov"][:, 0, 1] / np.sqrt(last["cov"][:, 0, 0] * last["cov"][:, 1, 1]),
    "Expected length (days)": 1 / (1 - np.diag(last["A"]))}, index=["Calm state", "Turbulent state"])
reg.to_csv(f"{OUT}/p3_table4_hmm_regimes.csv")
log(f"\n=== P3 Table 4: Two state hidden Markov model of SPY and IEF (last refit, {max(fits).date()}) ===")
log(fmt(reg))
ev_h = fc[["HMM regime", "HAR", "Realized"]].dropna()
qh = lambda f: (ev_h["Realized"] / f) - np.log(ev_h["Realized"] / f) - 1
st_h, p_h = dm_test(qh(ev_h["HMM regime"]), qh(ev_h["HAR"]))
log(f"HMM forecast QLIKE {qh(ev_h['HMM regime']).mean():.3f} vs HAR {qh(ev_h['HAR']).mean():.3f}; "
    f"DM stat {st_h:.2f}, p {p_h:.3f} (negative = HMM better)")
log(f"(Part B took {time.time() - t:.0f}s)")

# %% Part C: does forecast accuracy translate into portfolio value, and why?
t = time.time()
spy = rets["SPY"]
rv_m = (spy ** 2).rolling(22).mean()
typical = np.sqrt(rv_m).expanding().median()
R2 = pd.DataFrame({"SPY": spy, "CASH": rf_daily})
base_models = [c for c in fc.columns if c != "Realized"]
blends = []
for w in [0.25, 0.5, 0.75]:     # blends between the trailing month and HAR, in logs
    nm = f"Blend {int(w * 100)}% HAR"
    fc[nm] = np.exp(w * np.log(fc["HAR"]) + (1 - w) * np.log(fc["Trailing 1m"]))
    blends.append(nm)
ORACLE = "Perfect foresight (infeasible)"
fc[ORACLE] = fc["Realized"]
ev = fc.dropna()
typ = typical.loc[ev.index]
q = lambda f: (ev["Realized"] / f) - np.log(ev["Realized"] / f) - 1
bh, _ = backtest(pd.DataFrame({"SPY": 1.0, "CASH": 0.0}, index=ev.index), R2)


def anchor_own(f):
    """Each forecaster judged against the median of its OWN past forecasts (12 month burn
    in on realized typical volatility), so a forecaster that is biased high on average is
    not mechanically under-exposed."""
    s = np.sqrt(f.astype(float)).expanding().median()
    s.iloc[:12] = typ.iloc[:12]
    return s


RULES = {"Median anchor, capped at 1 (pre-registered)": lambda f: (typ / np.sqrt(f.astype(float))).clip(upper=1.0),
         "Own forecast anchor, capped at 1": lambda f: (anchor_own(f) / np.sqrt(f.astype(float))).clip(upper=1.0),
         "Median anchor, uncapped (up to 2x)": lambda f: (typ / np.sqrt(f.astype(float))).clip(upper=2.0)}
MAIN = list(RULES)[0]
e_star = RULES[MAIN](ev["Realized"])
calm = ev["Realized"] < typ ** 2

acc_rows, rule_alpha, mret = {}, {}, {}
for m in base_models + blends + [ORACLE]:
    for rule, fn in RULES.items():
        e = fn(ev[m])
        r, tov = backtest(pd.DataFrame({"SPY": e, "CASH": 1 - e}), R2)
        al = alpha_vs(r, bh)
        rule_alpha[(m, rule)] = al["Timing alpha (ann.)"]
        if rule == MAIN:
            mret[m] = monthly(r) - monthly(rf_daily.reindex(r.index))
            acc_rows[m] = {"QLIKE": q(ev[m]).mean(),
                           "Median fcst / typical^2": np.median(ev[m] / typ ** 2),
                           "Economic error": np.abs(e - e_star).mean(),
                           "False alarm rate": ((e < 0.9) & calm).sum() / calm.sum(),
                           "Avg exposure": e.mean(),
                           "Sharpe": perf(r, rf_daily)["Sharpe"], **al}
        if m != ORACLE and (m in blends or m == "HMM regime" or rule != MAIN):
            tag = f"L2 | {m} | SPY, {rule}"
            active_new[tag] = active_vs(r, bh, rf_daily)
            trials_new[tag] = excess(r)
acc = numeric(pd.DataFrame(acc_rows).T.sort_values("QLIKE"))
acc.to_csv(f"{OUT}/p3_table5_accuracy_vs_performance.csv")
log(f"\n=== P3 Table 5: Forecast accuracy vs portfolio value, SPY, {len(ev)} months "
    f"({ev.index[0].date()} to {ev.index[-1].date()}), pre-registered exposure rule ===")
log("The perfect foresight row knows the variance of the month it is invested in: an "
    "infeasible upper bound, not an achievable target.")
log(fmt(acc[["QLIKE", "Median fcst / typical^2", "Economic error", "False alarm rate",
             "Avg exposure", "Sharpe", "Timing alpha (ann.)", "Alpha t"]]))

ra = pd.Series(rule_alpha).unstack()[list(RULES)]
models9 = [m for m in base_models]
rows = {}
for rule in RULES:
    rows[rule] = {"Spearman(QLIKE, alpha), base models": stats.spearmanr(acc.loc[models9, "QLIKE"], ra.loc[models9, rule]).statistic,
                  "Spearman, with blends": stats.spearmanr(acc.loc[models9 + blends, "QLIKE"], ra.loc[models9 + blends, rule]).statistic,
                  "Alpha range": f"{ra.loc[models9, rule].min():.3f} to {ra.loc[models9, rule].max():.3f}"}
calib = numeric(pd.DataFrame(rows).T)
calib.to_csv(f"{OUT}/p3_table6_calibration_test.csv")
ra.to_csv(f"{OUT}/p3_table6b_alpha_by_rule.csv")
log("\n=== P3 Table 6: Does the accuracy vs alpha link depend on the exposure rule? ===")
log("Negative Spearman = more accurate (lower QLIKE) forecasters earn more alpha")
log(fmt(calib))
log("Timing alpha by forecaster and rule:")
log(fmt(ra.drop(index=ORACLE)))

# Block bootstrap over months (blocks of 12) for the rank correlation under the main rule.
# Each forecast made at the end of month p is paired with the return of month p + 1.
months = ev.index.to_period("M")
qm = pd.DataFrame({m: q(ev[m]).values for m in models9}, index=months + 1)
ym = pd.DataFrame({m: mret[m] for m in models9})
xm = monthly(bh) - monthly(rf_daily.reindex(bh.index))
idx = qm.index.intersection(ym.dropna().index).intersection(xm.index)
qm, ym, xm = qm.loc[idx], ym.loc[idx], xm.loc[idx]
n = len(ym)
bq = []
for _ in range(N_BOOT):
    starts = rng.integers(0, n, size=int(np.ceil(n / 12)))
    i = ((starts[:, None] + np.arange(12)[None, :]).ravel()[:n]) % n
    X = np.column_stack([np.ones(n), xm.values[i]])
    al = np.linalg.lstsq(X, ym.values[i], rcond=None)[0][0]
    bq.append(stats.spearmanr(qm.values[i].mean(0), al).statistic)
rho_main = calib.loc[MAIN, "Spearman(QLIKE, alpha), base models"]
ci_lo, ci_hi = np.nanpercentile(bq, [2.5, 97.5])
log(f"\nPre-registered rule, {len(models9)} base forecasters: Spearman(QLIKE, alpha) = {rho_main:+.2f}, "
    f"95% block bootstrap CI [{ci_lo:.2f}, {ci_hi:.2f}]")
pf = acc.loc[ORACLE]
log(f"Infeasible perfect foresight bound: Sharpe {pf['Sharpe']:.3f}, timing alpha "
    f"{pf['Timing alpha (ann.)']:.3f}; buy and hold Sharpe {perf(bh, rf_daily)['Sharpe']:.3f}")
log(f"(Part C took {time.time() - t:.0f}s)")

# %% Part D: Probability of Backtest Overfitting (CSCV)
t = time.time()
tr_all = pd.concat([pd.read_csv(f"{P2}/trials_returns.csv", index_col=0, parse_dates=True),
                    pd.DataFrame(trials_new)], axis=1)


def dedupe(df):
    """Drop variants whose return series are identical to an earlier one (for example the
    HMM rule capped at 1 and capped at 2 when its exposure never exceeds 1), so they are
    not counted as separate tries."""
    seen, keep = set(), []
    for c in df.columns:
        key = pd.util.hash_pandas_object(df[c].round(12), index=True).sum()
        if key not in seen:
            seen.add(key); keep.append(c)
    return df[keep]


tr_all = dedupe(tr_all)


def pbo(M, S=16):
    """Bailey, Borwein, Lopez de Prado and Zhu (2017). Split the sample into S blocks; for
    every half/half split pick the best in-sample Sharpe and record where it ranks out of
    sample. PBO = share of splits where the in-sample winner is below the OOS median."""
    M = M.values
    T, N = M.shape
    edges = np.linspace(0, T, S + 1).astype(int)
    s1 = np.array([M[a:b].sum(0) for a, b in zip(edges[:-1], edges[1:])])
    s2 = np.array([(M[a:b] ** 2).sum(0) for a, b in zip(edges[:-1], edges[1:])])
    cnt = np.diff(edges)[:, None]
    logits, degr = [], []
    allb = np.arange(S)
    for IS in itertools.combinations(allb, S // 2):
        IS = np.array(IS)
        OS = np.setdiff1d(allb, IS)
        def sr(blocks):
            n_, m1 = cnt[blocks].sum(), s1[blocks].sum(0)
            mu = m1 / n_
            return mu / np.sqrt(s2[blocks].sum(0) / n_ - mu ** 2)
        sr_is, sr_os = sr(IS), sr(OS)
        best = np.argmax(sr_is)
        w = (stats.rankdata(sr_os)[best]) / (N + 1)
        logits.append(np.log(w / (1 - w)))
        degr.append(sr_os[best] * np.sqrt(252))
    logits = np.array(logits)
    return (logits <= 0).mean(), np.median(degr)


families = {
    "Layer 1 allocations (all lookbacks, rebalancing, estimators, 6 ETFs)":
        [c for c in tr_all.columns if c.startswith("L1 |") and "11 ETFs" not in c and "60/40" not in c],
    "Layer 2 timing of SPY (all forecasters and rules)":
        [c for c in tr_all.columns if c.startswith("L2 |") and "SPY" in c],
}
pbo_rows = {}
for fam, cols in families.items():
    M = tr_all[cols].dropna()
    p_, med = pbo(M)
    pbo_rows[fam] = {"Variants": len(cols), "Days": len(M), "From": str(M.index[0].date()),
                     "PBO": p_, "Median OOS Sharpe of IS winner": med}
pbo_t = numeric(pd.DataFrame(pbo_rows).T)
pbo_t.to_csv(f"{OUT}/p3_table7_pbo.csv")
log("\n=== P3 Table 7: Probability of Backtest Overfitting (16 blocks, 12,870 splits) ===")
log("PBO = how often the variant that looks best in one half ranks below median in the "
    "other half. Near 0.5 or above means picking the best backtest is no better than chance.")
log(fmt(pbo_t))
log(f"(Part D took {time.time() - t:.0f}s)")

# %% Part E: Deflated Sharpe Ratio, per family, hurdle scaled to each variant's length
t = time.time()
act = pd.concat([pd.read_csv(f"{P2}/trials_active_returns.csv", index_col=0, parse_dates=True),
                 pd.DataFrame(active_new)], axis=1)
act = dedupe(act.loc[:, act.std() > 0])
g = 0.5772156649
fam_of = lambda c: "Layer 1 (alpha vs 1/N)" if c.startswith("L1 |") else "Timing (alpha vs unmanaged)"


def gumbel(n):
    return (1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * np.e))


def dsr(c, sr_star):
    x = c.dropna()
    T = len(x)
    s = x.mean() / x.std()
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    return stats.norm.cdf((s - sr_star) * np.sqrt(T - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2))


dsr_rows, hurdles, fam_sr = {}, {}, {}
for fam in sorted({fam_of(c) for c in act.columns}):
    cols = [c for c in act.columns if fam_of(c) == fam]
    A = act[cols]
    T_k = A.notna().sum()
    sr_k = A.apply(lambda c: c.dropna().mean() / c.dropna().std())
    z_k = sr_k * np.sqrt(T_k)                     # length free: about N(0, 1) under the null
    N = len(cols)
    cm = A.corr(min_periods=250).values
    rho = np.nanmean(cm[np.triu_indices(N, 1)])
    N_eff = max(rho + (1 - rho) * N, 2)
    hurdles[fam] = (N, N_eff, z_k.std())
    fam_sr[fam] = sr_k * np.sqrt(252)
    for c in sr_k.sort_values(ascending=False).index[:4]:
        h = z_k.std() * gumbel(N) / np.sqrt(T_k[c])          # this variant's own hurdle
        h_eff = z_k.std() * gumbel(N_eff) / np.sqrt(T_k[c])
        dsr_rows[(fam, c)] = {"Ann. info ratio": sr_k[c] * np.sqrt(252), "Days": T_k[c],
                              "Hurdle (ann.)": h * np.sqrt(252),
                              "PSR (no deflation)": dsr(A[c], 0.0),
                              "DSR": dsr(A[c], h), "DSR (eff. N, lenient)": dsr(A[c], h_eff)}
dtab = numeric(pd.DataFrame(dsr_rows).T)
dtab.to_csv(f"{OUT}/p3_table8_deflated_sharpe.csv")
log("\n=== P3 Table 8: Deflated Sharpe Ratio, top 4 variants per family ===")
log("Each variant's alpha over its simple benchmark at matched market exposure. The hurdle is "
    "the best information ratio expected by luck among the family's N tries, scaled to the "
    "variant's own sample length. DSR >= 0.95 would be significant.")
for fam, (N, N_eff, sz) in hurdles.items():
    log(f"  {fam}: N = {N} variants, effective N = {N_eff:.1f}")
log(fmt(dtab))
log(f"(Part E took {time.time() - t:.0f}s)")

# %% Figures
# 1. Combined system: 1/N with the overlay vs 1/N at the same average exposure
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
series = {"1/N alone": l1_alone["1/N"],
          "1/N + HAR overlay": combo_rets["1/N + HAR overlay"],
          "1/N at the same average exposure": combo_rets["1/N + HAR overlay matched"]}
for i, (k, r) in enumerate(series.items()):
    w = (1 + r).cumprod()
    w.plot(ax=axes[0], label=k, color=[DARK, ORANGE, BLUE][i], lw=1.4)
    (w / w.cummax() - 1).plot(ax=axes[1], color=[DARK, ORANGE, BLUE][i], lw=1.2)
axes[0].set_title("Combined system: growth of $1, after costs")
axes[0].legend()
axes[1].set_title("Drawdown from previous peak")
save(fig, "p3_fig01_combined_1N.png")

# 2. Timing vs the same average exposure: variance ratio with 95% CI for each combination
fig, ax = plt.subplots(figsize=(9, 4.8))
labels = []
for i, ((m, ov), row) in enumerate(combo.iterrows()):
    c = ORANGE if ov == "HAR" else BLUE
    ax.plot([row["Var lo"], row["Var hi"]], [i, i], color=c, lw=5, solid_capstyle="butt")
    ax.plot(row["Var ratio vs matched"], i, "o", color=DARK, ms=9)
    labels.append(f"{m.replace(' (shrunk)', '').replace(' (SPY/IEF)', '')}, {ov}")
ax.axvline(1, color=DARK, ls="--", lw=1)
ax.text(1.0, len(labels) - 0.4, " same risk as matched", fontsize=9, va="bottom")
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlabel("Variance of overlay ÷ variance at the same average exposure (95% CI)")
ax.set_title("Timing lowers risk beyond simply holding less")
save(fig, "p3_fig02_overlay_vs_matched.png")

# 3. Accuracy vs alpha under the three exposure rules
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=False)
for ax, rule in zip(axes, RULES):
    xs, ys = acc.loc[models9, "QLIKE"], ra.loc[models9, rule]
    ax.scatter(xs, ys, s=60, color=ORANGE, zorder=3)
    for m in models9:
        ax.annotate(m, (xs[m], ys[m]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("QLIKE, lower = more accurate")
    ax.set_title(f"{rule.split(' (')[0]}\nSpearman {calib.loc[rule, 'Spearman(QLIKE, alpha), base models']:+.2f}", fontsize=11)
axes[0].set_ylabel("Timing alpha vs SPY (annual)")
save(fig, "p3_fig03_accuracy_by_rule.png")

# 4. Deflated Sharpe: each family's information ratios vs its typical luck hurdle
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, (fam, srs) in zip(axes, fam_sr.items()):
    N, N_eff, sz = hurdles[fam]
    ax.hist(srs, bins=15, color=BLUE, alpha=0.85)
    T_med = act[[c for c in act.columns if fam_of(c) == fam]].notna().sum().median()
    ax.axvline(sz * gumbel(N) / np.sqrt(T_med) * np.sqrt(252), color=ORANGE, lw=2.5,
               label=f"Luck hurdle, N = {N} (typical length)")
    ax.axvline(0, color=DARK, lw=1)
    ax.set_title(fam)
    ax.set_xlabel("Annual information ratio over the simple benchmark")
    ax.legend(loc="upper left", fontsize=9)
axes[0].set_ylabel("Number of variants")
save(fig, "p3_fig04_deflated_sharpe.png")

# 5. Maximum drawdown of each Layer 1 portfolio: alone, same average exposure, overlay
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(L1))
vals = {"Alone": [combo.loc[(m, "HAR"), "Alone: Max DD"] for m in L1],
        "Same average exposure, no timing": [combo.loc[(m, "HAR"), "Matched: Max DD"] for m in L1],
        "With HAR overlay": [combo.loc[(m, "HAR"), "Max drawdown"] for m in L1]}
for j, (k, v) in enumerate(vals.items()):
    bars = ax.bar(x + (j - 1) * 0.27, -np.array(v), 0.27, label=k, color=[DARK, BLUE, ORANGE][j])
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, -val, f"{-val:.0%}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, [m.replace(" (shrunk)", "").replace(" (SPY/IEF)", "") for m in L1])
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_ylabel("Maximum drawdown")
ax.set_title(f"Worst peak to trough loss, {period}")
ax.legend(ncol=3, loc="upper left")
ax.set_ylim(0, max(-min(v) for v in vals.values()) * 1.25)
save(fig, "p3_fig05_drawdown_bars.png")

# 6. HMM: filtered probability of the turbulent regime, with SPY's realized volatility
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.fill_between(hmm.index, 0, hmm["p_turbulent"].astype(float), step="post", color=ORANGE, alpha=0.35,
                label="P(turbulent regime), filtered")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Probability")
ax2 = ax.twinx()
ax2.plot(ev.index, np.sqrt(ev["Realized"] * 252), color=DARK, lw=1.2, label="SPY realized vol next month")
ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax2.spines["right"].set_visible(True)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
ax.set_title("Hidden Markov regime model of stocks and bonds (no look ahead)")
save(fig, "p3_fig06_hmm_regimes.png")

log.save(f"{OUT}/summary_phase3.txt")
print(f"\nDone in {(time.time() - T0) / 60:.1f} min. Results in {OUT}")
