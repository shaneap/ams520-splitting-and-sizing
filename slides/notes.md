# Speaker notes: final presentation

<!-- Snapshot of the "Splitting and Sizing: Final Presenter Notes" doc, 2026-12-11.
     slides/build_deck.py reads this file: one "## N. Title [m:ss]" section per slide, in order,
     then "## Q&A prep". Bullets support **bold**, *italic* and `code`. -->

16 slides, about 13 minutes. Times in brackets are a rough pace.

## 1. Title and the six ETFs [0:45]
- Most of us here are retail investors: a few stocks, maybe crypto, sizing by gut feeling
- Question: can the tools from this class replace gut calls with rules that hold up under honest testing?
- Real retail constraints: long only, no leverage, trading costs, trades the day after each signal
- The table is the universe: US and international stocks, two Treasury funds, corporate bonds, gold, plus T-bills for whatever isn't invested
- Goal is results that survive statistical testing, not the biggest backtest number

## 2. Two questions [0:45]
- Layer 1, splitting: how do I divide money across what I own?
- Layer 2, sizing: how much should be in the market right now?
- Phase III combines them and runs the overfitting checks
- Assumes an IRA or 401k, so monthly rebalancing isn't taxed

## 3. Four ways to split the money [1:00]
- 1/N: the hard baseline. DeMiguel showed it beats 14 optimizers because they all rely on estimated inputs
- Min variance: lowest risk mix, but the formula inverts the covariance matrix, which blows up estimation noise. Ledoit-Wolf blends the noisy estimate S with a stable target F
- Equal risk contribution: every asset adds the same share of risk
- HRP (the ML piece): turn correlations into distances, build a tree with no labels, give the riskier branch less at each split
- All reestimated monthly from the last 3 years of daily returns

## 4. Forecast the bumpiness, then size [1:00]
- Why it can work: direction of returns is unpredictable, size is persistent
- HAR predicts next month's volatility from the last day, week and month, in logs; VIX added in Phase II
- Also trailing month, EWMA, VIX alone, gradient boosting tuned on pre-sample data, and a hidden Markov model
- Exposure = typical volatility / forecast, capped at 100%, rest in T-bills, traded next day
- QLIKE: zero for a perfect forecast, punishes underestimating risk more

## 5. How each idea is judged [0:45]
- Each question gets the standard test for it; HAC means the tests handle fat tails and autocorrelation
- Holm: testing 7 forecasters gives 7 chances to get lucky, so p values are scaled up
- The key benchmark for timing: the same portfolio at the same average exposure, no timing
- PBO and Deflated Sharpe check whether the best of many backtests is just luck
- Primary metrics were fixed before Phase II, and every variant is logged

## 6. Every method cuts variance; none improves Sharpe [1:00]
- Bars show variance relative to 1/N with 95% intervals; everything left of the dashed line is less risky
- Min variance roughly halves variance (0.47), HRP 0.68, ERC 0.73; all p < 0.001
- But that's mostly holding more bonds. 1/N diluted with T-bills to the same volatility has *smaller* drawdowns (−16% vs −20% for min variance)
- Sharpe: no method beats 1/N; every p is far above 0.05. Say "no detectable difference", since 19 years can't resolve small Sharpe gaps
- HRP vs ERC directly: neither variance (p = 0.07) nor Sharpe (p = 0.11) differs significantly
- Answer to question 1: no

## 7. The pattern holds under every change [0:45]
- Table: Sharpe minus 1/N for every lookback and rebalancing choice, 24 configurations
- Nothing beats 1/N anywhere. HRP with a 1 year lookback is worse at p = 0.03 to 0.05, but that doesn't survive adjusting for 24 tests
- 11 ETFs: risk reduction gets bigger (0.28 to 0.48), still no Sharpe gain
- Costs barely matter; swapping covariance estimators changes nothing
- Caveat to say out loud: six assets is small for HRP, which targets big, badly conditioned problems

## 8. Only VIX adds information [0:50]
- 202 monthly forecasts, Nov 2009 to Aug 2026, all made with past data only
- HAR + VIX is most accurate (QLIKE 0.29 vs 0.37 for HAR): p = 0.02 alone, 0.12 after Holm for 7 tests
- Fragile: February 2020 alone gives 32% of the gain
- Clark-West (right test when one model contains the other): VIX really helps in log variance, t = 6.1
- No gradient boosting model beats HAR, even with VIX (p = 0.19). Feature importance: VIX matters, the extra inputs don't
- Answer to question 2, part one: ML doesn't beat HAR

## 9. A regime model finds regimes [0:50]
- The new ML piece, from the course topics: a two state hidden Markov model on stocks and bonds, fit from scratch with Baum-Welch
- Uses filtered probabilities only (the formula on top): today's state uses data up to today, no look ahead
- Chart: it flags 2011, March 2020 and a long turbulent stretch in 2022
- Table: calm SPY vol 10.5%, about 37 days; turbulent 32.4%, about 13 days
- As a forecaster it's worse than HAR (p = 0.04): its 22 day forecast drifts toward the long run average
- As a timing signal it has the best Sharpe (0.83), mostly from holding less (70%); alpha not significant. A poor forecaster can still look good in a backtest

## 10. Timing shrinks losses, no significant return [0:50]
- Fair comparison: a constant portfolio with the same average stock share (about 84%), plus the alpha regression on top
- Worst loss on SPY: −34% buy and hold, −29% same exposure, −19% with HAR timing
- 1930 to 2026: −72%, −64%, −48%
- No alpha is significant on SPY (best t = 1.1). Over 96 years HAR's alpha is 0.9% a year, t = 1.85: closest of anything, still short of 1.96
- Matches the literature: volatility management shrinks tails, Sharpe gains are small (Cederburg 2020, Harvey 2018)

## 11. Both layers together [0:50]
- The overlay sits on top of each allocation: Layer 1 picks the mix, Layer 2 decides how much goes in. Starts Dec 2007, so 2008 is included
- Compared with the same allocation at the overlay's average exposure, variance is 18% lower for 1/N (ratio 0.82, p < 0.001) and about a third lower for 60/40 (0.68)
- Holds on 4 of 5 allocations; HRP is the exception (not significant)
- Drawdowns shrink everywhere, but significantly only for 60/40: −26% to −17%
- Sharpe is unchanged against the matched benchmark (every p > 0.2)
- This is the cleanest evidence that timing does something beyond just holding less stock

## 12. Accuracy and timing value aren't reliably linked [0:50]
- Phase I puzzle: the least accurate forecaster had the best Sharpe. I first called it "accurate models cry wolf"; the audit showed the evidence can't carry that
- Across nine forecasters the rank correlation is +0.68, but the 95% interval runs from −0.72 to 0.85: no reliable link
- Likely cause: the rule compares each forecast with the *median* past volatility, while good forecasters predict the *mean*, which sits higher because volatility is skewed. HAR runs 1.26x typical, VIX 1.64x, trailing month 0.91x, so better forecasters are mechanically underexposed
- Anchoring each forecaster to its own past forecasts drops the correlation to +0.22; removing the cap doesn't help (+0.80)
- Answer to question 2, part two: accuracy didn't translate into portfolio value; calibration matters more

## 13. No edge survives the overfitting checks [0:45]
- All 80 variants logged, duplicates removed
- PBO: split the data in half 12,870 ways, pick the best variant in one half; it lands below median in the other 60% of the time (allocation) and 62% (timing). Worse than a coin flip
- Deflated Sharpe: best timing variant (60/40 with trailing month overlay) looks significant alone but deflates to 0.74; best allocation variant 0.34; need 0.95
- Answer to question 3: no return gain survives; the risk reduction does

## 14. Answers to the three questions [0:45]
- Q1: No. Variance falls 27% to 53%, but 1/N plus T-bills at the same risk does as well; HRP and ERC are indistinguishable
- Q2: No and no. Only VIX adds information, and even that fades after correcting for multiple tests; accuracy doesn't reliably become alpha
- Q3: Risk reduction survives (beats matched exposure on 4 of 5 allocations); return gains don't (PBO about 0.6, best DSR 0.74)
- Same conclusions as DeMiguel (2009) and Cederburg (2020), under retail constraints with stricter testing
- Land the line: reducing risk is easy to do reliably; beating simple strategies on risk adjusted return is not

## 15. What I'd do with my own money [0:30]
- Split simply: ERC, or 1/N with some T-bills to set the risk level
- Size with last month's volatility, capped at 100%; fancier forecasts didn't help
- Expect smaller crashes, not more return. That matters, because panic selling at the bottom is the classic retail mistake

## 16. Limitations and reproducibility [0:30]
- One 22 year sample and a universe I picked knowing how it did; gold did unusually well
- Taxes ignored (IRA or 401k); Yahoo data isn't audited; six assets is small for HRP
- Repo has code, frozen data, slides and README; `python run_all.py` rebuilds every number in about 3 minutes, byte for byte with the pinned versions
- Thank you, happy to take questions

## Q&A prep
**Isn't this just a list of negative results?**
Yes, deliberately. It separates what's real (risk reduction) from what isn't (return gains), with tests most backtests skip.

**Where's the machine learning?**
HRP clustering, a tuned gradient boosting model with feature importance, and a hidden Markov model fit from scratch. The finding is that VIX's information matters more than model complexity.

**Why did your numbers change from earlier drafts?**
An audit found I was trading at the same close as the signal and charging costs twice on T-bills. I fixed those and other details, reran everything, and Phase I is unchanged.

**Why only six ETFs?**
It's a realistic retail menu. The 11 ETF version gives the same answer, and I note HRP is built for much larger universes.

**Why is the variance cut "not skill"?**
The risk methods hold more bonds. 1/N mixed with T-bills at the same volatility gets the same risk with smaller drawdowns.

**Why Holm, and why Clark-West?**
Holm corrects for testing 7 models against HAR. Clark-West is the right test when one model contains the other, as HAR + VIX contains HAR.

**Why cap exposure at 100%?**
Retail investors rarely use leverage. The uncapped version doesn't change the conclusions.

**What about taxes?**
The setup assumes an IRA or 401k. In a taxable account Layer 2 would be hit hardest, since cutting exposure means selling.

**Is 1930 to 2026 alpha (t = 1.85) basically significant?**
It's the closest result, but it misses 1.96 and wouldn't survive the multiple testing corrections, so I don't claim it.
