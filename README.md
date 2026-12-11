# Splitting and Sizing: Machine Learning for Personal Portfolio Decisions

AMS 520 (Machine Learning in Quantitative Finance), Stony Brook University, Fall 2026
Shane Patandin

Two questions every retail investor faces, answered with rules that are tested
honestly instead of gut calls:

1. **Splitting (Layer 1, allocation).** How should I split my money across what I own?
   Equal weights (1/N) vs minimum variance with Ledoit-Wolf shrinkage vs equal risk
   contribution vs Hierarchical Risk Parity (unsupervised clustering), on six ETFs
   (US and international stocks, two Treasury funds, corporate bonds, gold).
2. **Sizing (Layer 2, exposure).** How much should be in the market right now?
   Forecast next month's volatility (trailing month, EWMA, VIX, HAR, gradient boosting)
   and hold less when volatility is forecast to be high, never more than 100%, with the
   rest in T-bills.

Everything is long only, unlevered, rebalanced monthly, and charged 10 bps per unit
of turnover.

## Key findings

| Research question | Answer | Evidence (`results/`) |
| --- | --- | --- |
| Does HRP beat 1/N, shrunk minimum variance and equal risk contribution out of sample? | **No.** Every risk based method cuts variance (to 0.47, 0.73 and 0.68 of 1/N, all p < 0.001), but 1/N diluted with T-bills to the same volatility has smaller drawdowns, so the cut reflects a lower risk level rather than allocation skill. No method improves the Sharpe ratio (all p > 0.4), and HRP and ERC do not differ significantly on variance or Sharpe. | `phase2/p2_table2_tests_vs_1N.csv`, `p2_table3b_risk_matched_1N.csv`, `p2_table3c_estimator_swap.csv`, `p2_table4` to `p2_table8` |
| Does ML beat HAR at forecasting volatility, and does better accuracy give a better portfolio? | **No and no.** No gradient boosting model or the hidden Markov regime model beats HAR. HAR + VIX has the lowest QLIKE (p = 0.02 alone, 0.12 after Holm for 7 tests); Clark-West confirms VIX adds information in log variance. Accuracy and timing alpha are not reliably linked (Spearman +0.68, 95% CI [−0.72, 0.85]); anchoring each forecaster to its own past forecasts drops it to +0.22, so calibration of the exposure rule matters more than accuracy. | `phase2/p2_table9*`, `phase3/p3_table4` to `p3_table6` |
| Do any gains survive costs, HAC tests and overfitting checks? | **Risk reduction does, return gains do not.** Against the same allocation held at the overlay's average exposure, timing lowers variance on four of five allocations (HAR overlay; 1/N: ratio 0.82, p < 0.001; 60/40: 0.68) and significantly shrinks the worst drawdown for 60/40. No timing alpha is significant (1930 to 2026: t = 1.85). Probability of Backtest Overfitting is 0.60 for allocation and 0.62 for timing, and the best Deflated Sharpe Ratio is 0.74 (0.95 needed). | `phase3/p3_table1` to `p3_table3`, `phase2/p2_table12_long_history.csv`, `phase3/p3_table7_pbo.csv`, `phase3/p3_table8_deflated_sharpe.csv` |

In one line: reducing risk is easy to do reliably; beating simple strategies on risk
adjusted return is not.

**Audit corrections.** After an independent audit, Phases II and III were rerun with: trades
filled at the close one day after each signal; costs charged on the risky leg only (not again on
T-bills); an EWMA that includes the current day; floored logs of squared returns; gradient boosting
tuned on three rolling pre-sample years with an out of sample lognormal bias correction; calendar
based annualization for the pre 1952 Ken French history (Saturday sessions); Holm adjusted and
Clark-West forecast tests; overlay tests against matched exposure; a per family, length scaled
Deflated Sharpe Ratio with duplicate variants removed. Phase I is kept exactly as presented.

## Quick start (reproduce everything)

Requirements: Python 3.10 to 3.13 and about 3 to 5 minutes. Install the exact pinned versions:
gradient boosting results depend on the scikit-learn version. No internet connection is
needed after installing the packages, because the data is included in `data/`.

```bash
git clone https://github.com/shaneap/ams520-splitting-and-sizing.git
cd ams520-splitting-and-sizing

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py
```

`run_all.py` runs the three phases in order and writes every table (CSV), figure (PNG)
and a text summary to `results/`. To run one phase: `python run_all.py --phase 2`
(Phase 3 reads Phase 2's outputs, so run Phase 2 first).

The repository already contains the outputs of a full run in `results/`, so you can
compare your run against them. The random parts (block bootstraps and gradient
boosting) use fixed seeds, so the numbers should match exactly with the pinned
package versions in `requirements.txt`.

## Repository layout

```
├── run_all.py               Runs Phase 1, 2 and 3 in order
├── requirements.txt         Pinned package versions
├── data/                    Frozen input data (2.2 MB) and its README
├── src/
│   ├── common.py            Shared code: data loading, metrics, statistical tests,
│   │                        allocation methods, backtester
│   ├── phase1.py            Phase I: data exploration and first baselines
│   ├── phase2.py            Phase II: formal tests, benchmarks, tuning, robustness
│   └── phase3.py            Phase III: combined system, accuracy vs returns,
│                            Deflated Sharpe Ratio
├── scripts/
│   └── download_data.py     Rebuilds data/ from Yahoo Finance and Ken French (optional)
├── results/                 Outputs of a full run (tables, figures, summaries)
│   ├── phase1/  phase2/  phase3/
└── slides/                  Final and Phase I presentation slides (PDF) and links
```

## Method

### Setup common to every test

* **Out of sample, no look ahead.** Every decision on date *t* uses only data up to *t*.
  Covariances use the last 756 trading days (3 years). Volatility models are refit every
  month on an expanding window, and a training row is only used once its 22 day target has
  been fully observed.
* **Costs.** 10 bps per unit of turnover, charged on every rebalance, including changes in
  exposure. Phase II also reports 0 and 25 bps.
* **Primary metrics, chosen before seeing Phase II results.** Layer 1: variance ratio
  vs 1/N and maximum drawdown (variance is estimated precisely; Sharpe needs far more
  data, as Lo (2002) shows). Layer 2: QLIKE forecast loss and the Moreira-Muir alpha.
  Sharpe is reported as secondary.

### Layer 1: allocation

| Method | Rule |
| --- | --- |
| 1/N | Equal weights (DeMiguel, Garlappi and Uppal 2009) |
| Minimum variance | min w'Σw, weights ≥ 0 summing to 1, with the Ledoit-Wolf shrunk covariance |
| Equal risk contribution | Each asset contributes the same share of portfolio risk |
| HRP | Correlation distance → single linkage tree → recursive bisection (López de Prado 2016) |
| 60/40 | 60% SPY, 40% IEF (Phase II benchmark) |

### Layer 2: exposure

* Target: average squared daily SPY return over the next 22 trading days.
* Forecasters: trailing month, EWMA (λ = 0.94), VIX, HAR in logs (Corsi 2009), HAR + VIX,
  gradient boosting (HAR inputs plus 1 and 3 month returns and TLT volatility; tuned on
  pre-sample data only), gradient boosting + VIX, and a two state Gaussian hidden Markov
  model of SPY and IEF fit from scratch by Baum-Welch and used through filtered
  probabilities only (Phase III).
* Exposure rule: e = min(1, typical volatility / forecast volatility), where typical
  volatility is the median of all past monthly volatilities. The rest is in T-bills.

### Statistical tests

| Question | Test |
| --- | --- |
| Is risk lower than the benchmark? | Ledoit-Wolf (2011) HAC test of the log variance ratio |
| Is the Sharpe ratio different? | Ledoit-Wolf (2008) HAC test; block bootstrap as a cross check |
| Does one forecaster beat HAR? | Diebold-Mariano with the Harvey-Leybourne-Newbold correction, Holm adjusted for 7 models; Clark-West (2007) for the nested HAR + VIX |
| Does timing add value beyond holding less stock? | Monthly regression on the unmanaged portfolio, Newey-West errors (Moreira and Muir 2017); constant exposure benchmark matched to the average exposure |
| Does any edge survive the number of variants tried? | Probability of Backtest Overfitting by CSCV (Bailey et al. 2017); Deflated Sharpe Ratio (Bailey and López de Prado 2014) per family on each variant's alpha over its simple benchmark, hurdle scaled to sample length |

## What each phase produces

| Phase | Script | Main outputs in `results/` |
| --- | --- | --- |
| I | `src/phase1.py` | ETF statistics, correlations, HRP tree, volatility clustering, first Layer 1 and Layer 2 backtests (`phase1/summary.txt`) |
| II | `src/phase2.py` | Ledoit-Wolf tests vs 1/N and 60/40, sensitivity to lookback, rebalancing, costs and HRP linkage, 11 ETF universe, subperiods, tuned forecasters with Diebold-Mariano tests, matched exposure benchmarks and alpha, US market since 1926, log of every variant (`phase2/summary_phase2.txt`) |
| III | `src/phase3.py` | Overlay on every Layer 1 portfolio including 2008, tested against matched exposure; hidden Markov regime model; accuracy vs performance under three exposure rules; Probability of Backtest Overfitting; Deflated Sharpe Ratio (`phase3/summary_phase3.txt`) |

## Data

All inputs are in `data/` with sources, periods and checksums in
[`data/README.md`](data/README.md): Yahoo Finance prices for 11 ETFs, the 13 week T-bill
yield and VIX (2004 to 2026), and Ken French daily market factors (1926 to 2026). The data
is small enough to keep in the repository, so there is no external download. To rebuild it
from the original sources, run `pip install yfinance requests` and then
`python scripts/download_data.py`.

## Limitations

* One sample period (2004 to 2026) and one asset universe chosen with knowledge of how the
  assets did (gold did unusually well). The 11 ETF universe and the 1926 to 2026 market test
  are partial checks.
* Six assets is a small universe for HRP, whose advantages target large, ill conditioned
  covariance matrices.
* Taxes are ignored: the system is meant for a tax advantaged account (IRA or 401k), where
  monthly rebalancing is not taxed.
* Yahoo Finance is not an audited research database. `^IRX` is a discount yield, which
  slightly understates the T-bill return.

## References

* Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2017). The probability of backtest overfitting. *Journal of Computational Finance*.
* Bailey, D. and López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management*.
* Cederburg, S., O'Doherty, M., Wang, F. and Yan, X. (2020). On the performance of volatility-managed portfolios. *Journal of Financial Economics*.
* Clark, T. and West, K. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*.
* Christensen, K., Siggaard, M. and Veliyev, B. (2023). A machine learning approach to volatility forecasting. *Journal of Financial Econometrics*.
* Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
* DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification. *Review of Financial Studies*.
* Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*.
* Harvey, C., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M. and Van Hemert, O. (2018). The impact of volatility targeting. *Journal of Portfolio Management*.
* Ledoit, O. and Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*.
* Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*.
* Ledoit, O. and Wolf, M. (2011). Robust performance hypothesis testing with the variance. *Wilmott*.
* Lo, A. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*.
* López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio Management*.
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.
* Moreira, A. and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*.
* Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
