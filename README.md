# Reinforcement learning vs classical allocation on the SENSEX 30

A controlled comparison of three ways to allocate capital across the 30
SENSEX stocks:

- **PPO agent** - a deep reinforcement learning policy (Stable-Baselines3)
  trading daily on five technical indicators
- **Equal weight (1/N)** - buy-and-hold and quarterly-rebalanced
- **Minimum variance** - long-only Markowitz, walk-forward covariance,
  rebalanced quarterly

The question: after costs, does a learned policy add risk-adjusted value
over the two classical allocations, and does the answer depend on the
market regime?

The project began as a reimplementation of Yang et al., *Deep
Reinforcement Learning for Automated Stock Trading: An Ensemble
Strategy* (ICAIF 2020), moved from the Dow 30 to the SENSEX 30.

## Findings

1. **No method wins both regimes.** Minimum variance led through the
   2019-21 window that contains the COVID crash (Sharpe 0.91); equal
   weight led on held-out 2022-26 data (0.77), where minimum variance
   fell to 0.29.
2. **The agent did not beat equal weight out of sample.** The final
   configuration scored 0.11 ± 0.11 on the held-out period against
   1/N's 0.77, a gap significant at 5% for two of five seeds.
3. **Validation picked a configuration fitted to one crash.** Removing
   the turbulence gate nearly doubled the agent's validation Sharpe
   (0.51 to 0.95), almost entirely through the 2020 rebound. On the
   held-out period, which has no crash, the two settings were level.
4. **The gated agent's low drawdown was mostly lower exposure.** It
   ran at 11.8% volatility against 1/N's 20.6%. 1/N held at 58% with
   the rest in cash matches that volatility, has the same Sharpe, and a
   drawdown only five points worse.
5. **The turbulence gate hurts every strategy it is applied to.** It
   sells into a crash and misses the rebound, and it flickers: on
   validation its 129 flagged days formed 69 separate halts, most of
   them a single day, each a full exit and re-entry.
6. **Validation could not tell PPO configurations apart.** Three
   further changes, tested over 55 runs, gave no gain beyond the noise
   on validation, and the best of them on validation (Sharpe 1.01) was
   the worst on the test re-check (-0.13). Rankings among PPO
   configurations on three years of validation did not predict the
   next four and a half.

## Protocol

- **Same conditions for every strategy.** ₹10 crore starting capital,
  0.12% cost per trade, the same trading days, scored with the same
  metrics: cumulative return, CAGR, volatility, Sharpe (risk-free 6.5%,
  CAGR in the numerator) and max drawdown.
- **No look-ahead.** The agent retrains every 63 trading days on data
  strictly before the quarter it trades, carrying its portfolio across
  quarters; minimum variance estimates its covariance from a trailing
  year. The universe is fixed as of 2015, so no survivorship bias.
- **Two phases.** Every design decision was made on *validate*; *test*
  was traded once, with the configuration validation chose.

  | phase    | train          | trade                      |
  |----------|----------------|----------------------------|
  | validate | 2016-01 - 2018 | 2019 - 2021 (742 days)     |
  | test     | 2016-01 - 2021 | 2022 - 2026-08 (1,149)     |

- **Seeds.** Identical settings vary by up to ~1 Sharpe across random
  seeds, so every PPO result is a mean over five seeds, and a design
  change was accepted only if it beat about twice its standard error.
- **Significance.** Sharpe differences are tested with a circular block
  bootstrap (10-day blocks), each PPO seed separately.
- **The gate as a factor.** The agent's turbulence gate - halt to cash
  when market turbulence exceeds the 90th percentile of the training
  window - is also applied to the baselines, so its effect is not
  mistaken for the agent's.

## Results

Validate, 2019-2021. PPO rows are means over five seeds, ± standard
error.

| strategy                    | Sharpe        | CAGR  | volatility | max drawdown |
|-----------------------------|---------------|-------|------------|--------------|
| PPO, gate off               | 0.95 ± 0.17   | 31.7% | 25.9%      | -35.8%       |
| PPO, gate on                | 0.51 ± 0.06   | 12.6% | 11.8%      | -16.7%       |
| 1/N buy-hold                | 0.67          | 20.4% | 20.6%      | -37.0%       |
| 1/N quarterly               | 0.71          | 21.6% | 21.4%      | -37.6%       |
| min-variance                | 0.91          | 22.2% | 17.3%      | -25.5%       |
| 1/N + gate                  | 0.46          | 13.4% | 15.0%      | -27.8%       |
| 1/N at PPO-gated vol (58%)  | 0.52          | 12.7% | 11.8%      | -22.0%       |

Test, 2022 - August 2026. Gate off is the final configuration.

| strategy                    | Sharpe        | CAGR  | volatility | max drawdown | turnover/yr |
|-----------------------------|---------------|-------|------------|--------------|-------------|
| **PPO, gate off**           | **0.11 ± 0.11** | 8.4% | 17.3%     | -26.2%       | 75%         |
| PPO, gate on                | 0.18 ± 0.07   | 9.0%  | 13.6%      | -20.7%       | -           |
| 1/N buy-hold                | 0.77          | 18.0% | 15.1%      | -22.3%       | 7%          |
| 1/N quarterly               | 0.73          | 16.9% | 14.1%      | -18.6%       | 24%         |
| min-variance                | 0.29          | 9.8%  | 11.5%      | -18.2%       | 86%         |
| 1/N + gate                  | 0.60          | 14.6% | 13.4%      | -18.3%       | 514%        |

On test, PPO trails 1/N buy-hold by 0.65 Sharpe with the gate off and
0.59 with it on, significant at 5% for two and three of five seeds
respectively. Against minimum variance no seed differs significantly,
and on validate no PPO difference is significant for any seed. A
max-Sharpe Markowitz portfolio was also scored and came last among the
ungated strategies in both phases.

![Growth and drawdown on the test phase](docs/figures/compare_test_equity.png)

![Sharpe by year on the test phase](docs/figures/compare_test_years.png)

Validation figures: [growth and drawdown](docs/figures/compare_validate_equity.png),
[Sharpe by year](docs/figures/compare_validate_years.png).

## Limitations

- **Short samples.** Three and four-and-a-half years leave most Sharpe
  differences statistically indistinguishable; the ranking of the
  three methods is suggestive, not established.
- **One market, one universe.** Thirty large Indian stocks, fixed as of
  2015.
- **The test phase is not perfectly clean.** The gate-on test runs were
  made before the validate/test split existed. They were not used to
  choose the final configuration, which was tested once.
- **The volatility-matched baseline uses hindsight.** Its cash fraction
  is chosen to match the agent's realised volatility, so it is a
  diagnostic, not a strategy.
- **Sharpe uses CAGR in the numerator**, as the paper does, rather than
  the mean of daily excess returns. Every strategy goes through the same
  function, so comparisons are unaffected.
- **Execution is idealised.** Fractional shares and close-price fills
  for every strategy alike.

## Improvements tried

After the main comparison, three changes aimed at the agent's diagnosed
weaknesses were tested on validate - each alone, then every
combination - against the final gate-off configuration. Five seeds
each, 55 runs in all (`python -m rl.sweep`).

- **Tilt around 1/N** (`--action-mode tilt`). Each action sets a
  stock's weight within (1 ± k) x 1/N instead of placing a trade, and
  the agent starts fully invested at equal weight.
- **Risk-penalised reward** (`--reward-mode risk`). The day's return
  less λ times its square, so volatility costs reward.
- **Relative features** (`--feature-set relative`). Portfolio weights
  and each stock's daily rank across the 30 on the five indicators plus
  1-, 3- and 12-1-month momentum and 21-day volatility, in place of raw
  prices and share counts.

| configuration (validate)        | Sharpe        | turnover/yr |
|---------------------------------|---------------|-------------|
| control: PPO, gate off          | 0.95 ± 0.17   | -           |
| risk, λ = 1 / 3 / 10            | 0.79 / 0.87 / 1.01 | 211-291% |
| relative features               | 0.77 ± 0.04   | 381%        |
| tilt, k = 0.25 / 0.5 / 0.75     | 0.65 / 0.60 / 0.50 | 339-1,161% |
| tilt + risk                     | 0.67 ± 0.01   | 315%        |
| tilt + relative, all three      | 0.61          | 585%        |
| risk + relative                 | 0.58 ± 0.07   | 503%        |
| 1/N buy-hold / min-variance     | 0.67 / 0.91   | 14% / 100%  |

- **No change beat the control by more than its noise.** The best, risk
  λ = 10, was +0.06 against a noise threshold of about 0.4.
- **The tilt did what it was built to do, and no more.** It pinned the
  agent to 1/N and cut the spread across seeds from ±0.17 to ±0.01, but
  learned no edge: a barely trained smoke run scored 0.70, above every
  fully trained tilt. The day-to-day wobble in its targets traded 3-12 times the book
  a year, and the costs explain most of why larger tilts did worse.
- **Combining the five seeds into one book helps.** Each seed holds a
  fifth of the capital; their different bets partly cancel, adding
  0.05-0.16 Sharpe through lower volatility for every untilted
  configuration (tilted seeds already agree, so it adds nothing).
- **The validation winner failed on test.** Re-checked on the test
  period - already seen, so not a held-out result - risk λ = 10 scored
  -0.13 ± 0.23 (combined -0.09) against the control's 0.11 and 1/N's
  0.77. Both combined PPO books trail 1/N significantly (p = 0.00 and
  0.02).

## What I would try next

- **The same comparison on other markets** - the Nifty 50 and the Dow
  30 - with the configurations fixed in advance, to test whether the
  findings hold beyond one index.
- **A longer history or a larger universe**, since three years of
  validation could not separate configurations.
- **Turbulence as an observation** rather than a mechanical override,
  so the agent can learn when caution pays.

## Running it

```bash
python -m data_pipeline.main                  # download prices
python -m data_pipeline.modules.preprocessor  # indicators, turbulence
python -m portfolio.mean_variance             # baselines, full sample
python -m rl.train_ppo --seed 0 --tag run0    # one walk-forward run
python -m rl.evaluate --tag run0              # score one run
python -m rl.compare --phase validate         # pooled comparison
python -m rl.manifest                         # every run, grouped
```

`train_ppo` takes `--phase`, `--reward-mode`, `--turbulence-gate`,
`--action-mode` and `--feature-set`; `rl.sweep` runs the improvement
sweep.
Each run writes a manifest with its full configuration, git commit and
a hash of the data under `rl/results/runs/`; `rl.compare` writes a
markdown report and figures to `rl/results/`.

## Layout

```
data_pipeline/   download, calendar alignment, indicators, turbulence
portfolio/       backtester, 1/N, min-variance, max-Sharpe
rl/              environment, training, evaluation, comparison, manifests
tests/           pytest suite
docs/figures/    figures used in this README
```
