# %% [markdown]
# AMS 520 Phase II: formal tests, fairer baselines, tuned models, robustness
#
# Pre-registered before looking at Phase II results:
#   Layer 1 primary:   variance ratio vs 1/N (Ledoit-Wolf 2011 test), max drawdown
#   Layer 1 secondary: Sharpe difference vs 1/N (Ledoit-Wolf 2008 test), CVaR 95%, turnover
#   Layer 1 benchmarks: 1/N and 60/40 (SPY/IEF)
#   Layer 2 primary:   forecast accuracy by QLIKE with Diebold-Mariano tests vs HAR;
#                      portfolio alpha vs SPY (Moreira-Muir regression, HAC errors)
#   Layer 2 benchmarks: buy and hold SPY, and constant exposure matched to each
#                      strategy's average exposure
#   Every variant tried is logged to trials_returns.csv for the Phase III
#   Deflated Sharpe Ratio.
#
# Run from the repository root:  python src/phase2.py   (or python run_all.py)
# Outputs go to results/phase2

# %% Setup
import os, sys, time, itertools
import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import *   # config, metrics, tests, allocation methods, backtester

RUN_LONG_HISTORY = True       # Layer 2 on Ken French market data
OUT = os.path.join(RESULTS, "phase2")
SHOW = "ipykernel" in sys.modules
save = saver(OUT, SHOW)
log = Logger()
use_deck_style()
rng = np.random.default_rng(SEED)
T0 = time.time()
trials = {}   # every variant's daily excess returns
active = {}   # every variant's return minus its simple benchmark, for the Deflated Sharpe Ratio

# %% Step 1: Load the frozen data (core 6 ETFs, 5 extra ETFs, T-bill yield, VIX)
rets, rf_daily = load_core()
extra = load_extra()
vix = extra["^VIX"].ffill().reindex(rets.index).ffill()
prices_x = pd.concat([(1 + rets).cumprod(), extra[EXTRA]], axis=1, join="inner").dropna()
rets_x = prices_x.pct_change().dropna()
excess = lambda r: common.excess(r, rf_daily)

log(f"Core data: {rets.index[0].date()} to {rets.index[-1].date()}, "
    f"{len(rets)} trading days, {len(CORE)} ETFs")
log(f"Expanded universe: {rets_x.index[0].date()} to {rets_x.index[-1].date()}, "
    f"{len(CORE + EXTRA)} ETFs")

# %% Step 2: Layer 1 main results with 60/40 and formal tests
t = time.time()
rb = rebal_dates(rets.index, "M", LOOKBACK)
weights = {m: compute_weights(rets, fn, rb, LOOKBACK) for m, fn in METHODS.items()}
weights["60/40 (SPY/IEF)"] = pd.DataFrame(0.0, index=rb, columns=rets.columns)
weights["60/40 (SPY/IEF)"][["SPY", "IEF"]] = [0.6, 0.4]
L1 = list(weights)

l1_rets, l1_tov = {}, {}
for m in L1:
    l1_rets[m], l1_tov[m] = backtest(weights[m], rets)
    trials[f"L1 | {m} | core, 756d, monthly, 10bps"] = excess(l1_rets[m])
for m in METHODS:     # 60/40 is a benchmark, not a candidate, so it is not logged here
    if m != "1/N":
        active[f"L1 | {m} | core, 756d, monthly, 10bps"] = active_vs(l1_rets[m], l1_rets["1/N"], rf_daily)

tab = pd.DataFrame({m: perf(l1_rets[m], rf_daily) for m in L1}).T
tab["Turnover / yr"] = pd.Series(l1_tov)
tab["Effective N"] = pd.Series({m: eff_n(weights[m]) for m in L1})
tab.to_csv(f"{OUT}/p2_table1_layer1.csv")
log(f"\n=== P2 Table 1: Layer 1, {l1_rets['1/N'].index[0].date()} to "
    f"{l1_rets['1/N'].index[-1].date()}, net of {COST_BPS} bps ===")
log(tab.round(3).to_string())

def formal_tests(rets_dict, base_name):
    base = excess(rets_dict[base_name]).values
    rows = {}
    for m, r in rets_dict.items():
        if m == base_name:
            continue
        x = excess(r).values
        dS, se, lo, hi, pS = lw_sharpe_test(x, base)
        vr, vlo, vhi, pV = lw_variance_test(x, base)
        rows[m] = {"Var ratio": vr, "Var 95% CI": f"[{vlo:.2f}, {vhi:.2f}]", "Var p": pV,
                   "Sharpe diff": dS, "Sharpe 95% CI": f"[{lo:.2f}, {hi:.2f}]", "Sharpe p": pS}
    return numeric(pd.DataFrame(rows).T)

tests_1n = formal_tests(l1_rets, "1/N")
tests_6040 = formal_tests(l1_rets, "60/40 (SPY/IEF)")
tests_1n.to_csv(f"{OUT}/p2_table2_tests_vs_1N.csv")
tests_6040.to_csv(f"{OUT}/p2_table3_tests_vs_6040.csv")
fmt = lambda df: df.to_string(float_format=lambda v: f"{v:.3f}")
log("\n=== P2 Table 2: Ledoit-Wolf HAC tests vs 1/N "
    "(variance: H0 ratio = 1; Sharpe: H0 difference = 0) ===")
log(fmt(tests_1n))
log("\n=== P2 Table 3: Ledoit-Wolf HAC tests vs 60/40 ===")
log(fmt(tests_6040))

# Phase I bootstrap kept as a cross check on the Sharpe test
def block_idx(n, block=21):
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    return ((starts[:, None] + np.arange(block)[None, :]).ravel()[:n]) % n

def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)

base = excess(l1_rets["1/N"]).values
boot = {}
for m in ["MinVar (shrunk)", "Equal Risk Contrib.", "HRP"]:
    x = excess(l1_rets[m]).values
    d = []
    for _ in range(N_BOOT):
        i = block_idx(len(x))
        d.append(sharpe(x[i]) - sharpe(base[i]))
    boot[m] = f"[{np.percentile(d, 2.5):.2f}, {np.percentile(d, 97.5):.2f}]"
log("\nCross check, block bootstrap Sharpe diff CI vs 1/N: " +
    "; ".join(f"{k} {v}" for k, v in boot.items()))

# Is the variance cut allocation skill, or just a lower risk level? Compare each method
# with 1/N diluted with T-bills to the SAME volatility (evaluation only: the dilution k
# uses the full sample volatility, so this is a yardstick, not a tradable strategy).
R_c = rets.copy()
R_c["CASH"] = rf_daily
rm_rows = {}
for m in ["MinVar (shrunk)", "Equal Risk Contrib.", "HRP"]:
    k = excess(l1_rets[m]).std() / excess(l1_rets["1/N"]).std()
    Wd = weights["1/N"] * k
    Wd["CASH"] = 1 - k
    dil, _ = backtest(Wd, R_c)
    dil = dil.loc[l1_rets[m].index]
    rm_rows[m] = {"1/N share kept": k,
                  "Method: Max DD": max_drawdown(l1_rets[m]), "Diluted 1/N: Max DD": max_drawdown(dil),
                  "Method: CVaR 95%": cvar95(l1_rets[m]), "Diluted 1/N: CVaR 95%": cvar95(dil),
                  "Method: Ann. return": perf(l1_rets[m], rf_daily)["Ann. return"],
                  "Diluted 1/N: Ann. return": perf(dil, rf_daily)["Ann. return"]}
rm = pd.DataFrame(rm_rows).T
rm.to_csv(f"{OUT}/p2_table3b_risk_matched_1N.csv")
log("\n=== P2 Table 3b: Each method vs 1/N diluted with T-bills to the same volatility ===")
log(fmt(rm))

# HRP vs equal risk contribution directly (the comparison critics say HRP must win)
v_he = lw_variance_test(excess(l1_rets["HRP"]).values, excess(l1_rets["Equal Risk Contrib."]).values)
s_he = lw_sharpe_test(excess(l1_rets["HRP"]).values, excess(l1_rets["Equal Risk Contrib."]).values)
log(f"\nHRP vs equal risk contribution: variance ratio {v_he[0]:.3f} [{v_he[1]:.2f}, {v_he[2]:.2f}], "
    f"p {v_he[3]:.3f}; Sharpe difference {s_he[0]:+.3f} [{s_he[2]:.2f}, {s_he[3]:.2f}], p {s_he[4]:.3f}")

# Method vs estimator: minimum variance used shrinkage, ERC and HRP the sample covariance.
# Swap the estimators so each method is run with both.
def w_minvar_sample(R):
    S = np.cov(R.values, rowvar=False) * 252 * 100
    n = S.shape[0]
    res = minimize(lambda w: w @ S @ w, np.full(n, 1 / n), jac=lambda w: 2 * S @ w,
                   method="SLSQP", bounds=[(0, 1)] * n, options={"ftol": 1e-12, "maxiter": 500},
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x / res.x.sum()

def w_erc_lw(R):
    S = LedoitWolf().fit(R.values).covariance_ * 252 * 100
    n = S.shape[0]
    f = lambda y: 0.5 * y @ S @ y - np.log(y).sum() / n
    g = lambda y: S @ y - 1 / (n * y)
    res = minimize(f, np.full(n, 1.0), jac=g, method="L-BFGS-B", bounds=[(1e-8, None)] * n)
    return res.x / res.x.sum()

def w_hrp_lw(R):
    S = pd.DataFrame(LedoitWolf().fit(R.values).covariance_, index=R.columns, columns=R.columns)
    sd = np.sqrt(np.diag(S.values))
    C = S / np.outer(sd, sd)
    order = list(R.columns[leaves_list(hrp_linkage(C))])
    w = pd.Series(1.0, index=order)
    def cvar_(items):
        sub = S.loc[items, items].values
        ivp = 1 / np.diag(sub); ivp /= ivp.sum()
        return ivp @ sub @ ivp
    clusters = [order]
    while clusters:
        clusters = [c[a_:b_] for c in clusters for a_, b_ in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            vl, vr = cvar_(clusters[i]), cvar_(clusters[i + 1])
            al = 1 - vl / (vl + vr)
            w[clusters[i]] *= al; w[clusters[i + 1]] *= 1 - al
    return w.reindex(R.columns).values

est_rows = {}
for m, fn_other, lab in [("MinVar (shrunk)", w_minvar_sample, "sample covariance"),
                         ("Equal Risk Contrib.", w_erc_lw, "Ledoit-Wolf covariance"),
                         ("HRP", w_hrp_lw, "Ledoit-Wolf covariance")]:
    r_o, _ = backtest(compute_weights(rets, fn_other, rb, LOOKBACK), rets)
    name = f"{m.replace(' (shrunk)', '')} with {lab}"
    trials[f"L1 | {name} | core, 756d, monthly, 10bps"] = excess(r_o)
    active[f"L1 | {name} | core, 756d, monthly, 10bps"] = active_vs(r_o, l1_rets["1/N"], rf_daily)
    vr_o = lw_variance_test(excess(r_o).values, base)
    sd_o = lw_sharpe_test(excess(r_o).values, base)
    est_rows[name] = {"Var ratio vs 1/N": vr_o[0], "Sharpe": perf(r_o, rf_daily)["Sharpe"],
                      "Sharpe diff vs 1/N": sd_o[0], "Sharpe p": sd_o[4], "Max DD": max_drawdown(r_o)}
est = pd.DataFrame(est_rows).T
est.to_csv(f"{OUT}/p2_table3c_estimator_swap.csv")
log("\n=== P2 Table 3c: Each method with the other covariance estimator ===")
log(fmt(est))
log(f"(Step 3 took {time.time() - t:.0f}s)")

# %% Step 4: Layer 1 robustness: lookback x rebalancing frequency, costs, HRP linkage
t = time.time()
LOOKBACKS = [252, 504, 756, 1260]
FREQS = {"monthly": "M", "quarterly": "Q"}
common_start = rets.index[max(LOOKBACKS)]     # evaluate every config on the same window
sens_rows, wcache = [], {}
for lb, (fname, f) in itertools.product(LOOKBACKS, FREQS.items()):
    dates = rebal_dates(rets.index, f, lb)
    rr = {}
    for m, fn in METHODS.items():
        W = weights[m] if (lb == LOOKBACK and f == "M") else compute_weights(rets, fn, dates, lb)
        wcache[(lb, f, m)] = W
        r, tov = backtest(W, rets)
        r = r.loc[r.index > common_start]
        rr[m] = r
        if not (lb == LOOKBACK and f == "M"):
            trials[f"L1 | {m} | core, {lb}d, {fname}, 10bps"] = excess(r)
    if not (lb == LOOKBACK and f == "M"):
        for m in METHODS:
            if m != "1/N":
                active[f"L1 | {m} | core, {lb}d, {fname}, 10bps"] = active_vs(rr[m], rr["1/N"], rf_daily)
    b = excess(rr["1/N"]).values
    for m in METHODS:
        if m == "1/N":
            continue
        x = excess(rr[m]).values
        vr, vlo, vhi, pV = lw_variance_test(x, b)
        dS, _, lo, hi, pS = lw_sharpe_test(x, b)
        sens_rows.append({"Lookback": lb, "Rebalance": fname, "Method": m,
                          "Var ratio": vr, "Var p": pV, "Sharpe diff": dS, "Sharpe p": pS,
                          "Max DD": max_drawdown(rr[m]), "1/N Max DD": max_drawdown(rr["1/N"])})
sens = pd.DataFrame(sens_rows)
sens.to_csv(f"{OUT}/p2_table4_sensitivity.csv", index=False)
log(f"\n=== P2 Table 4: Sensitivity to lookback and rebalancing, all on "
    f"{common_start.date()} onward (tests vs 1/N) ===")
log(sens.round(3).to_string(index=False))

cost_rows = {}
for c in [0, 10, 25]:
    rr = {m: backtest(weights[m], rets, cost_bps=c)[0] for m in L1}
    cost_rows[f"{c} bps"] = {m: perf(rr[m], rf_daily)["Sharpe"] for m in L1}
costs = pd.DataFrame(cost_rows)
costs.to_csv(f"{OUT}/p2_table5_cost_sensitivity.csv")
log("\n=== P2 Table 5: Sharpe ratio under different trading costs (main config) ===")
log(costs.round(3).to_string())

link_rows, link_rets = {}, {}
for meth in ["single", "average", "complete", "ward"]:
    W = compute_weights(rets, lambda R: w_hrp(R, meth), rb, LOOKBACK)
    r, tov = backtest(W, rets)
    link_rets[meth] = r
    if meth != "single":
        trials[f"L1 | HRP ({meth}) | core, 756d, monthly, 10bps"] = excess(r)
        active[f"L1 | HRP ({meth}) | core, 756d, monthly, 10bps"] = active_vs(r, l1_rets["1/N"], rf_daily)
    vr, vlo, vhi, pV = lw_variance_test(excess(r).values, base)
    dS, _, lo, hi, pS = lw_sharpe_test(excess(r).values, base)
    link_rows[f"HRP ({meth})"] = {**perf(r, rf_daily).to_dict(), "Var ratio vs 1/N": vr,
                                  "Sharpe diff vs 1/N": dS, "Sharpe p": pS}
links = numeric(pd.DataFrame(link_rows).T)
links.to_csv(f"{OUT}/p2_table6_hrp_linkage.csv")
log("\n=== P2 Table 6: HRP with different clustering (linkage) methods ===")
log(links.round(3).to_string())
log(f"(Step 4 took {time.time() - t:.0f}s)")

# %% Step 5: Expanded 11 ETF universe (core results recomputed on the same window)
t = time.time()
rbx = rebal_dates(rets_x.index, "M", LOOKBACK)
xrows, xr = {}, {}
for m, fn in METHODS.items():
    Wx = compute_weights(rets_x, fn, rbx, LOOKBACK)
    r, tov = backtest(Wx, rets_x)
    xr[m] = r
    trials[f"L1 | {m} | 11 ETFs, 756d, monthly, 10bps"] = excess(r)
    if m != "1/N":
        active[f"L1 | {m} | 11 ETFs, 756d, monthly, 10bps"] = active_vs(r, xr["1/N"], rf_daily)
    xrows[(m, "11 ETFs")] = {**perf(r, rf_daily).to_dict(), "Turnover / yr": tov,
                             "Effective N": eff_n(Wx)}
    rc = l1_rets[m].loc[l1_rets[m].index >= r.index[0]]
    xrows[(m, "6 ETFs, same window")] = {**perf(rc, rf_daily).to_dict(), "Turnover / yr": np.nan,
                                         "Effective N": eff_n(weights[m].loc[weights[m].index >= rbx[0]])}
expd = numeric(pd.DataFrame(xrows).T)
expd.to_csv(f"{OUT}/p2_table7_expanded_universe.csv")
bx = excess(xr["1/N"]).values
xt = {}
for m in ["MinVar (shrunk)", "Equal Risk Contrib.", "HRP"]:
    vr, vlo, vhi, pV = lw_variance_test(excess(xr[m]).values, bx)
    dS, _, lo, hi, pS = lw_sharpe_test(excess(xr[m]).values, bx)
    xt[m] = {"Var ratio": vr, "Var p": pV, "Sharpe diff": dS, "Sharpe 95% CI": f"[{lo:.2f}, {hi:.2f}]", "Sharpe p": pS}
xt = numeric(pd.DataFrame(xt).T)
log(f"\n=== P2 Table 7: 11 ETF universe vs core 6 on the same window "
    f"({xr['1/N'].index[0].date()} onward) ===")
log(expd.round(3).to_string())
log("Tests vs 1/N within the 11 ETF universe:")
log(fmt(xt))
log(f"(Step 5 took {time.time() - t:.0f}s)")

# %% Step 6: Subperiods (main config)
PERIODS = {"2008-2013": ("2008-01-01", "2013-12-31"), "2014-2019": ("2014-01-01", "2019-12-31"),
           "2020-2021": ("2020-01-01", "2021-12-31"), "2022": ("2022-01-01", "2022-12-31"),
           "2023 onward": ("2023-01-01", None)}
sub_rows = []
for pname, (a, b) in PERIODS.items():
    rr = {m: l1_rets[m].loc[a:b] for m in L1}
    if len(rr["1/N"]) < 60:
        continue
    for m in L1:
        sub_rows.append({"Period": pname, "Method": m,
                         "Ann. return": (1 + rr[m]).prod() ** (252 / len(rr[m])) - 1,
                         "Sharpe": sharpe(excess(rr[m])), "Max DD": max_drawdown(rr[m]),
                         "Var ratio vs 1/N": excess(rr[m]).var() / excess(rr["1/N"]).var()})
subp = pd.DataFrame(sub_rows)
subp.to_csv(f"{OUT}/p2_table8_subperiods.csv", index=False)
log("\n=== P2 Table 8: Layer 1 by subperiod ===")
log(subp.round(3).to_string(index=False))

# %% Step 7: Layer 1 figures
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
piv_v = sens[sens.Rebalance == "monthly"].pivot(index="Method", columns="Lookback", values="Var ratio")
piv_s = sens[sens.Rebalance == "monthly"].pivot(index="Method", columns="Lookback", values="Sharpe diff")
for ax, piv, title, cmap, center in [(axes[0], piv_v, "Variance ratio vs 1/N", "Blues_r", None),
                                     (axes[1], piv_s, "Sharpe difference vs 1/N", "RdBu", 0)]:
    v = np.nanmax(np.abs(piv.values)) if center == 0 else None
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto",
                   vmin=-v if v else None, vmax=v if v else None)
    ax.set_xticks(range(piv.shape[1]), [f"{c}d" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            rgba = im.cmap(im.norm(piv.values[i, j]))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=11,
                    color="white" if lum < 0.5 else DARK)
    ax.set_title(title)
    ax.set_xlabel("Lookback window")
save(fig, "p2_fig01_sensitivity_heatmap.png")

fig, ax = plt.subplots(figsize=(10, 4.6))
for i, m in enumerate(L1):
    w = (1 + l1_rets[m]).cumprod()
    (w / w.cummax() - 1).plot(ax=ax, label=m, lw=1.4, color=PALETTE[i])
ax.set_title("Layer 1 drawdowns, including the 60/40 benchmark")
ax.set_ylabel("Drawdown")
ax.legend(ncol=3)
save(fig, "p2_fig02_layer1_drawdowns.png")

fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
for ax, m in zip(axes, METHODS):
    W = weights[m].astype(float)
    ax.stackplot(W.index, W.T.values, labels=W.columns, colors=PALETTE[:W.shape[1]])
    ax.set_title(m)
    ax.set_ylim(0, 1)
axes[0].legend(loc="upper left", fontsize=8, ncol=2)
fig.suptitle("Portfolio weights over time")
save(fig, "p2_fig03_layer1_weights.png")

# %% Step 8: Layer 2 forecasting: HAR, VIX, tuned gradient boosting, DM tests
t = time.time()
spy = rets["SPY"]
pos = {d: i for i, d in enumerate(rets.index)}
r2 = spy ** 2
rv_d, rv_w, rv_m = r2, r2.rolling(5).mean(), r2.rolling(22).mean()
target = rv_m.shift(-HORIZON)
y = flog(target)
vix_var = (vix / 100) ** 2 / 252                       # VIX as a daily variance forecast

feat = pd.DataFrame({"log_rv_d": flog(rv_d), "log_rv_w": flog(rv_w), "log_rv_m": flog(rv_m)})
HAR = list(feat.columns)
feat["ret_21"] = spy.rolling(21).sum()
feat["ret_63"] = spy.rolling(63).sum()
feat["log_tlt_rv_m"] = flog((rets["TLT"] ** 2).rolling(22).mean())
GB_BASE = list(feat.columns)
feat["log_vix_var"] = flog(vix_var)
feat["vix_gap"] = feat["log_vix_var"] - feat["log_rv_m"]   # implied minus realized
GB_VIX = GB_BASE + ["log_vix_var", "vix_gap"]
HAR_VIX = HAR + ["log_vix_var"]

ewma = np.empty(len(r2))
ewma[0] = r2.iloc[:22].mean()
for i in range(1, len(r2)):
    ewma[i] = 0.94 * ewma[i - 1] + 0.06 * r2.iloc[i]     # includes today's return
ewma = pd.Series(ewma, index=r2.index)

valid = feat.dropna().index
month_ends = rets.index.to_series().groupby(rets.index.to_period("M")).last()
fc_dates = [d for d in month_ends if d in valid and pos[d] >= MIN_TRAIN_DAYS]

def train_idx(d):
    tr = feat.index[feat.index <= rets.index[pos[d] - HORIZON]]
    return tr[tr.isin(valid) & y.loc[tr].notna().values]

def qlike(real, f):
    q = np.asarray(real) / np.asarray(f)
    return q - np.log(q) - 1

def gbm_fit_predict(tr, cols, params, x_new):
    """Fit gradient boosting on log variance and forecast variance. The lognormal bias
    correction uses OUT OF SAMPLE residuals from a model fit on all but the last year
    of the training window (in sample residuals are too small and shrink the correction)."""
    hold, gap = 252, HORIZON
    g_h = HistGradientBoostingRegressor(random_state=SEED, **params)
    g_h.fit(feat.loc[tr[:-hold - gap], cols].values, y.loc[tr[:-hold - gap]].values)
    rv = np.var(y.loc[tr[-hold:]].values - g_h.predict(feat.loc[tr[-hold:], cols].values))
    g = HistGradientBoostingRegressor(random_state=SEED, **params)
    g.fit(feat.loc[tr, cols].values, y.loc[tr].values)
    return np.exp(g.predict(x_new) + 0.5 * rv), g

# Tune gradient boosting ONCE, using only data before the first forecast. Rolling origin
# validation: fit on everything before each of the last three pre-sample years (with a
# 22 day gap) and score that year, so the choice is not decided by one calm-to-crisis split.
def tune(cols, label):
    tr = train_idx(fc_dates[0])
    folds = [(tr[:-(k * 252) - HORIZON], tr[-(k * 252):len(tr) - (k - 1) * 252]) for k in (3, 2, 1)]
    grid = list(itertools.product([2, 3, 4], [0.03, 0.1], [100, 300], [50, 200]))
    rows = []
    for depth, lr, iters, leaf in grid:
        params = dict(max_depth=depth, learning_rate=lr, max_iter=iters, min_samples_leaf=leaf)
        scores = []
        for fit_i, val_i in folds:
            g = HistGradientBoostingRegressor(random_state=SEED, **params)
            g.fit(feat.loc[fit_i, cols].values, y.loc[fit_i].values)
            rv = np.var(y.loc[fit_i].values - g.predict(feat.loc[fit_i, cols].values))
            f = np.exp(g.predict(feat.loc[val_i, cols].values) + 0.5 * rv)
            scores.append(qlike(target.loc[val_i], f).mean())
        rows.append({**params, "val QLIKE": np.mean(scores)})
    res = pd.DataFrame(rows).sort_values("val QLIKE")
    res.to_csv(f"{OUT}/p2_tuning_{label}.csv", index=False)
    best = res.iloc[0]
    log(f"Tuned {label}: depth {int(best.max_depth)}, learning rate {best.learning_rate}, "
        f"{int(best.max_iter)} trees, min leaf {int(best.min_samples_leaf)} "
        f"(mean QLIKE over 3 rolling validation years {best['val QLIKE']:.3f}, {len(grid)} settings tried)")
    return dict(max_depth=int(best.max_depth), learning_rate=float(best.learning_rate),
                max_iter=int(best.max_iter), min_samples_leaf=int(best.min_samples_leaf))

log("\n=== Gradient boosting tuning (pre-sample only) ===")
P_BASE = tune(GB_BASE, "gbm")
P_VIX = tune(GB_VIX, "gbm_vix")
GBMS = {"GBM (Phase I)": (GB_BASE, dict(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=50)),
        "GBM (tuned)": (GB_BASE, P_BASE),
        "GBM + VIX (tuned)": (GB_VIX, P_VIX)}

MODELS = ["Trailing 1m", "EWMA", "VIX (raw)", "HAR", "HAR + VIX"] + list(GBMS)
fc = pd.DataFrame(index=fc_dates, columns=MODELS + ["Realized"], dtype=float)

def har_fit_predict(tr, cols, d):
    X = np.column_stack([np.ones(len(tr)), feat.loc[tr, cols].values])
    beta, *_ = np.linalg.lstsq(X, y.loc[tr].values, rcond=None)
    rv = np.var(y.loc[tr].values - X @ beta)
    return np.exp(np.r_[1, feat.loc[d, cols].values] @ beta + 0.5 * rv)

for k, d in enumerate(fc_dates):
    tr = train_idx(d)
    fc.loc[d, "Trailing 1m"] = rv_m.loc[d]
    fc.loc[d, "EWMA"] = ewma.loc[d]
    fc.loc[d, "VIX (raw)"] = vix_var.loc[d]
    fc.loc[d, "HAR"] = har_fit_predict(tr, HAR, d)
    fc.loc[d, "HAR + VIX"] = har_fit_predict(tr, HAR_VIX, d)
    for name, (cols, params) in GBMS.items():
        fc.loc[d, name] = gbm_fit_predict(tr, cols, params, feat.loc[[d], cols].values)[0][0]
    fc.loc[d, "Realized"] = target.loc[d]
    if k % 40 == 0:
        print(f"  forecasting {d.date()} ({k + 1}/{len(fc_dates)})")
fc.to_csv(f"{OUT}/p2_forecasts.csv")

ev = fc.dropna()
losses = {m: qlike(ev["Realized"], ev[m]) for m in MODELS}
acc = {}
for m in MODELS:
    stat, p = dm_test(losses[m], losses["HAR"]) if m != "HAR" else (np.nan, np.nan)
    acc[m] = {"QLIKE": losses[m].mean(),
              "RMSE ann. vol": np.sqrt(np.mean((np.sqrt(ev["Realized"] * 252) - np.sqrt(ev[m] * 252)) ** 2)),
              "Corr(log)": np.corrcoef(np.log(ev[m]), np.log(ev["Realized"]))[0, 1],
              "Median fcst/real": np.median(ev[m] / ev["Realized"]),
              "DM stat vs HAR": stat, "DM p": p}
acc = pd.DataFrame(acc).T.sort_values("QLIKE")
acc["DM p (Holm)"] = holm(acc["DM p"])        # 7 comparisons against HAR are one family
acc.to_csv(f"{OUT}/p2_table9_forecast_accuracy.csv")
log(f"\n=== P2 Table 9: Forecast accuracy, {len(ev)} monthly forecasts "
    f"({ev.index[0].date()} to {ev.index[-1].date()}). "
    f"DM: negative = beats HAR; Holm adjusts for testing 7 models against HAR ===")
log(acc.round(4).to_string())

# HAR + VIX nests HAR, so Diebold-Mariano is not the right reference test (Clark and West 2007)
cw = {}
for space, yy, fs, fb in [("log variance", np.log(ev["Realized"]), np.log(ev["HAR"]), np.log(ev["HAR + VIX"])),
                          ("variance", ev["Realized"], ev["HAR"], ev["HAR + VIX"])]:
    t_cw, p_cw = clark_west(yy, fs, fb)
    cw[space] = {"Clark-West t": t_cw, "one sided p": p_cw}
cw = pd.DataFrame(cw).T
cw.to_csv(f"{OUT}/p2_table9b_clark_west.csv")
log("Clark-West test, does adding VIX to HAR help? (positive t = it helps)")
log(fmt(cw))
half = len(ev) // 2
for lab, sl in [("first half", slice(0, half)), ("second half", slice(half, None))]:
    st_h, p_h = dm_test(losses["HAR + VIX"][sl], losses["HAR"][sl])
    log(f"DM HAR + VIX vs HAR, {lab} ({ev.index[sl][0].date()} to {ev.index[sl][-1].date()}): "
        f"stat {st_h:.2f}, p {p_h:.3f}")
gain = losses["HAR"] - losses["HAR + VIX"]
top = pd.Series(gain, index=ev.index).sort_values(ascending=False)
log(f"Share of HAR + VIX's total QLIKE gain from its single best month ({top.index[0].date()}): "
    f"{top.iloc[0] / gain.sum():.0%}")

# Why does gradient boosting add little beyond VIX? Permutation importance of each input
# for GBM + VIX, fit on all training data before the last 3 years and scored on those years.
from sklearn.inspection import permutation_importance
tr_last = train_idx(fc_dates[-1])
fit_i, val_i = tr_last[:-756 - HORIZON], tr_last[-756:]
g_pi = HistGradientBoostingRegressor(random_state=SEED, **P_VIX).fit(feat.loc[fit_i, GB_VIX].values, y.loc[fit_i].values)
pi = permutation_importance(g_pi, feat.loc[val_i, GB_VIX].values, y.loc[val_i].values,
                            n_repeats=20, random_state=SEED, scoring="neg_mean_squared_error")
imp = pd.DataFrame({"MSE increase when shuffled": pi.importances_mean, "sd": pi.importances_std},
                   index=GB_VIX).sort_values("MSE increase when shuffled", ascending=False)
imp.to_csv(f"{OUT}/p2_table9c_gbm_importance.csv")
log(f"\nGBM + VIX permutation importance (log variance MSE, scored {val_i[0].date()} to {val_i[-1].date()}):")
log(fmt(imp))
log(f"(Step 8 took {time.time() - t:.0f}s)")

# %% Step 9: Layer 2 portfolios: matched exposure benchmarks and alpha regressions
R2 = pd.DataFrame({"SPY": spy, "CASH": rf_daily})
typical = np.sqrt(rv_m).expanding().median()

def l2_backtest(fcst):
    e = (typical.loc[fcst.index] / np.sqrt(fcst.astype(float))).clip(upper=1.0)
    W = pd.DataFrame({"SPY": e, "CASH": 1 - e})
    r, tov = backtest(W, R2)
    return r, tov, e

def alpha_reg(r_managed, r_spy, rf):
    mm, ms, mrf = monthly(r_managed), monthly(r_spy), monthly(rf)
    idx = mm.index.intersection(ms.index)
    yv, xv = (mm - mrf).loc[idx].values, (ms - mrf).loc[idx].values
    beta, se, e = ols_hac(yv, np.column_stack([np.ones(len(yv)), xv]))
    a, ase = beta[0] * 12, se[0] * 12
    return {"Alpha (ann.)": a, "Alpha t": beta[0] / se[0],
            "Alpha 95% CI": f"[{a - 1.96 * ase:.3f}, {a + 1.96 * ase:.3f}]",
            "Beta": beta[1], "Appraisal ratio": beta[0] / e.std() * np.sqrt(12)}

l2_rows, l2_rets, exposure = {}, {}, {}
bh, _ = backtest(pd.DataFrame({"SPY": 1.0, "CASH": 0.0}, index=fc.index), R2)
l2_rets["Buy & hold SPY"] = bh
l2_rows["Buy & hold SPY"] = {**perf(bh, rf_daily).to_dict(), "Avg exposure": 1.0}
for m in MODELS:
    r, tov, e = l2_backtest(fc[m])
    l2_rets[m], exposure[m] = r, e
    trials[f"L2 | {m} | SPY, capped 100%"] = excess(r)
    const, _ = backtest(pd.DataFrame({"SPY": e.mean(), "CASH": 1 - e.mean()}, index=fc.index), R2)
    l2_rets[f"{m} matched"] = const
    active[f"L2 | {m} | SPY, capped 100%"] = active_vs(r, const, rf_daily)
    pm, pc = perf(r, rf_daily), perf(const, rf_daily)
    l2_rows[m] = {**pm.to_dict(), "Avg exposure": e.mean(), "Turnover / yr": tov,
                  "Matched: return": pc["Ann. return"], "Matched: Max DD": pc["Max drawdown"],
                  **alpha_reg(r, bh, rf_daily)}
l2 = numeric(pd.DataFrame(l2_rows).T)
l2.to_csv(f"{OUT}/p2_table10_layer2.csv")
log("\n=== P2 Table 10: Volatility managed SPY vs buy and hold and vs a constant "
    "exposure portfolio with the SAME average exposure ===")
log(l2[["Ann. return", "Ann. volatility", "Sharpe", "Max drawdown", "Avg exposure",
        "Matched: return", "Matched: Max DD"]].round(3).to_string())
log("\n=== P2 Table 11: Alpha vs SPY (monthly excess returns, Newey-West errors). "
    "Positive, significant alpha = timing adds value beyond holding less stock ===")
log(fmt(l2[["Alpha (ann.)", "Alpha t", "Alpha 95% CI", "Beta", "Appraisal ratio"]].dropna()))

link = pd.DataFrame({"QLIKE": acc["QLIKE"], "Sharpe": l2["Sharpe"].reindex(acc.index),
                     "Alpha (ann.)": l2["Alpha (ann.)"].reindex(acc.index)})
rho_s = stats.spearmanr(link["QLIKE"], link["Sharpe"]).statistic
rho_a = stats.spearmanr(link["QLIKE"], link["Alpha (ann.)"]).statistic
log(f"\nAccuracy vs performance (Phase III preview), across {len(link)} forecasters: "
    f"rank corr(QLIKE, Sharpe) = {rho_s:.2f}, rank corr(QLIKE, alpha) = {rho_a:.2f} "
    f"(negative = more accurate models do better)")

# %% Step 10: Layer 2 figures
fig, ax = plt.subplots(figsize=(9, 5.4))
order = acc.index
cols = [ORANGE if m == "HAR" else (BLUE if (acc.loc[m, "DM p (Holm)"] < 0.05 and acc.loc[m, "DM stat vs HAR"] < 0)
        else ("#9AA3AF" if acc.loc[m, "DM p (Holm)"] >= 0.05 else DARK)) for m in order]
ax.barh(range(len(order)), acc["QLIKE"], color=cols)
ax.set_yticks(range(len(order)), order)
ax.invert_yaxis()
for i, m in enumerate(order):
    tag = "" if m == "HAR" else f"  p = {acc.loc[m, 'DM p']:.2f}, Holm {acc.loc[m, 'DM p (Holm)']:.2f}"
    ax.text(acc.loc[m, "QLIKE"], i, f" {acc.loc[m, 'QLIKE']:.3f}{tag}", va="center", fontsize=10)
ax.set_xlabel("QLIKE (lower is better)")
ax.set_title("Forecast accuracy vs HAR: Diebold-Mariano p, raw and Holm adjusted for 7 tests")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label="HAR (benchmark)"),
                   Patch(color=BLUE, label="better than HAR after Holm"),
                   Patch(color="#9AA3AF", label="no significant difference after Holm"),
                   Patch(color=DARK, label="worse than HAR after Holm")],
          loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, fontsize=9)
ax.set_xlim(0, acc["QLIKE"].max() * 1.55)
save(fig, "p2_fig04_qlike_dm.png")

fig, ax = plt.subplots(figsize=(9, 4.6))
al = l2.loc[MODELS]
lo = al["Alpha (ann.)"] - 1.96 * al["Alpha (ann.)"] / al["Alpha t"]
hi = al["Alpha (ann.)"] + 1.96 * al["Alpha (ann.)"] / al["Alpha t"]
for i, m in enumerate(MODELS):
    ax.plot([lo[m], hi[m]], [i, i], color=BLUE, lw=5, solid_capstyle="butt")
    ax.plot(al.loc[m, "Alpha (ann.)"], i, "o", color=DARK, ms=10)
ax.axvline(0, color=DARK, ls="--", lw=1)
ax.set_yticks(range(len(MODELS)), MODELS)
ax.invert_yaxis()
ax.set_xlabel("Annual alpha vs SPY (95% CI)")
ax.set_title("Does volatility timing add value beyond holding less stock?")
save(fig, "p2_fig05_layer2_alpha.png")

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(link["QLIKE"], link["Sharpe"], s=80, color=ORANGE, zorder=3)
for m in link.index:
    ax.annotate(m, (link.loc[m, "QLIKE"], link.loc[m, "Sharpe"]), fontsize=9,
                xytext=(5, 4), textcoords="offset points")
ax.axhline(l2.loc["Buy & hold SPY", "Sharpe"], color=DARK, ls="--", lw=1)
ax.text(ax.get_xlim()[1], l2.loc["Buy & hold SPY", "Sharpe"], "buy & hold ", ha="right",
        va="bottom", fontsize=9)
ax.set_xlabel("QLIKE (lower = more accurate)")
ax.set_ylabel("Sharpe ratio of the managed portfolio")
ax.set_title("Forecast accuracy vs portfolio performance")
save(fig, "p2_fig06_accuracy_vs_sharpe.png")

fig, ax = plt.subplots(figsize=(10, 4.2))
for i, m in enumerate(["Trailing 1m", "HAR", "GBM + VIX (tuned)"]):
    exposure[m].plot(ax=ax, drawstyle="steps-post", label=m, color=PALETTE[i], lw=1.3)
ax.set_ylim(0, 1.05)
ax.set_title("Share of money in SPY (rest in T-bills)")
ax.legend(ncol=3)
save(fig, "p2_fig07_exposure.png")

# %% Step 11: Long history: Layer 2 on the US market, data from 1926 (Ken French), trading from 1930 after 5 years of training
if RUN_LONG_HISTORY:
    t = time.time()
    if True:   # no silent skip: a failure here should stop the run
        ff = load_french().loc[:rets.index[-1]]   # same end date as the ETF data
        mkt = (ff["MktRF"] + ff["RF"]) / 100
        rf_ff = ff["RF"] / 100
        p_ff = {d: i for i, d in enumerate(mkt.index)}
        m2 = mkt ** 2
        f_ff = pd.DataFrame({"log_rv_d": flog(m2), "log_rv_w": flog(m2.rolling(5).mean()),
                             "log_rv_m": flog(m2.rolling(22).mean())})
        rvm_ff = m2.rolling(22).mean()
        tgt_ff = rvm_ff.shift(-HORIZON)
        y_ff = flog(tgt_ff)
        valid_ff = f_ff.dropna().index
        me_ff = mkt.index.to_series().groupby(mkt.index.to_period("M")).last()
        dates_ff = [d for d in me_ff if d in valid_ff and p_ff[d] >= MIN_TRAIN_DAYS]
        fc_ff = pd.DataFrame(index=dates_ff, columns=["Trailing 1m", "HAR", "Realized"], dtype=float)
        for d in dates_ff:
            tr = f_ff.index[f_ff.index <= mkt.index[p_ff[d] - HORIZON]]
            tr = tr[tr.isin(valid_ff) & y_ff.loc[tr].notna().values]
            X = np.column_stack([np.ones(len(tr)), f_ff.loc[tr].values])
            b, *_ = np.linalg.lstsq(X, y_ff.loc[tr].values, rcond=None)
            rv = np.var(y_ff.loc[tr].values - X @ b)
            fc_ff.loc[d, "HAR"] = np.exp(np.r_[1, f_ff.loc[d].values] @ b + 0.5 * rv)
            fc_ff.loc[d, "Trailing 1m"] = rvm_ff.loc[d]
            fc_ff.loc[d, "Realized"] = tgt_ff.loc[d]
        ev_ff = fc_ff.dropna()
        st, p = dm_test(qlike(ev_ff["Realized"], ev_ff["Trailing 1m"]), qlike(ev_ff["Realized"], ev_ff["HAR"]))
        typ_ff = np.sqrt(rvm_ff).expanding().median()
        R_ff = pd.DataFrame({"MKT": mkt, "CASH": rf_ff})
        bh_ff, _ = backtest(pd.DataFrame({"MKT": 1.0, "CASH": 0.0}, index=fc_ff.index), R_ff)
        rows = {"Buy & hold market": {**perf(bh_ff, rf_ff, ppy="calendar").to_dict(), "Avg exposure": 1.0}}
        lr = {"Buy & hold market": bh_ff}
        for m in ["Trailing 1m", "HAR"]:
            e = (typ_ff.loc[fc_ff.index] / np.sqrt(fc_ff[m].astype(float))).clip(upper=1.0)
            r, _ = backtest(pd.DataFrame({"MKT": e, "CASH": 1 - e}), R_ff)
            lr[m] = r
            trials[f"L2 | {m} | US market 1930-2026, capped 100%"] = r - rf_ff.reindex(r.index)
            c, _ = backtest(pd.DataFrame({"MKT": e.mean(), "CASH": 1 - e.mean()}, index=fc_ff.index), R_ff)
            active[f"L2 | {m} | US market 1930-2026, capped 100%"] = active_vs(r, c, rf_ff)
            rows[m] = {**perf(r, rf_ff, ppy="calendar").to_dict(), "Avg exposure": e.mean(),
                       "Matched: return": perf(c, rf_ff, ppy="calendar")["Ann. return"],
                       "Matched: Max DD": max_drawdown(c), **alpha_reg(r, bh_ff, rf_ff)}
        lh = numeric(pd.DataFrame(rows).T)
        lh.to_csv(f"{OUT}/p2_table12_long_history.csv")
        log(f"\n=== P2 Table 12: Layer 2 on the US stock market, "
            f"{bh_ff.index[0].date()} to {bh_ff.index[-1].date()} (Ken French data) ===")
        log(fmt(lh.drop(columns=["Alpha 95% CI"], errors="ignore")))
        log(f"DM test, trailing 1m vs HAR (QLIKE), {len(ev_ff)} months: stat {st:.2f}, p {p:.3f}")

        fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        for i, (m, r) in enumerate(lr.items()):
            w = (1 + r).cumprod()
            w.plot(ax=axes[0], logy=True, label=m, color=PALETTE[i], lw=1.2)
            (w / w.cummax() - 1).plot(ax=axes[1], color=PALETTE[i], lw=1.0)
        axes[0].set_title(f"US market {bh_ff.index[0].year} to {bh_ff.index[-1].year}: growth of $1 (log scale)")
        axes[0].legend()
        axes[1].set_title("Drawdown")
        save(fig, "p2_fig08_long_history.png")
        log(f"(Step 11 took {time.time() - t:.0f}s)")

# %% Step 12: Save the trial log (for the Deflated Sharpe Ratio in Phase III)
tr_df = pd.DataFrame(trials)
tr_df.to_csv(f"{OUT}/trials_returns.csv")
pd.DataFrame(active).to_csv(f"{OUT}/trials_active_returns.csv")
sr = tr_df.apply(lambda c: sharpe(c.dropna()))
log(f"\n=== Trial log: {tr_df.shape[1]} variants saved to trials_returns.csv ===")
log(f"Sharpe across all variants: min {sr.min():.2f}, median {sr.median():.2f}, "
    f"max {sr.max():.2f} ({sr.idxmax()})")

log.save(f"{OUT}/summary_phase2.txt")
print(f"\nDone in {(time.time() - T0) / 60:.1f} min. Results in {OUT}")
