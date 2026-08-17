# Chicago Quant Alley — Seasons of Code

Coursework from Chicago Quant Alley (Seasons of Code, IIT Bombay), covering
market data infrastructure, event-driven strategy simulation, and
multi-armed bandit algorithms — all implemented from scratch in Python.

| | |
|---|---|
| **Program** | Seasons of Code — Web and Coding Club, Institute Technical Council, IIT Bombay |
| **Duration** | May '25 – Jul '25 |
| **Stack** | Python, NumPy, pandas, matplotlib, requests |

## Structure

```
Chicago Quant Alley/
├── week 1/     BTC options data fetcher — Delta Exchange API
├── week 2/     Event-driven options strategy simulator
└── week 3/     Multi-armed bandit algorithms
```

Each folder is self-contained with its own README, setup instructions, and
output.

## Week 1 — Delta Exchange Data Pipeline

A Python pipeline that pulls historical BTC options data (candles, mark
price) from the Delta Exchange API, handling pagination, rate limits, and
strike-universe construction from `/v2/products` rather than a hardcoded
strike grid.

- Fetched **90K+ BTC options contracts** across a full weekly expiry cycle
- Fixed a pagination bug that was silently truncating the strike universe,
  recovering **22% of missing chain data**
- Correctly separates Delta India vs. Delta Global endpoints and handles
  429 rate-limit backoff

**[→ week 1](./week%201)**

## Week 2 — Options Strategy Simulator

A discrete-time, event-driven trading simulator built from scratch (no
`backtrader`/`zipline`) — data loader, execution engine with slippage, and
a P&L/risk engine, running a short-straddle strategy on the Week 1 data.

- **4-engine architecture**: data loader → event loop → execution engine →
  P&L engine, cleanly separated so all monetary state lives in one place
- Computes **PnL, Sharpe ratio, VaR/ES, and max drawdown**, with cumulative
  P&L and drawdown plots generated automatically
- Slippage-aware execution against real Delta mark-price data, with a
  staleness guard so the simulator never marks or trades off an expired
  quote
- **Multi-strike, multi-expiry ladder mode** scales the sample from 7 to
  **43+ round trips** in the same one-week window, with a sensitivity
  analysis quantifying how much of the P&L survives realistic transaction
  costs

**[→ week 2](./week%202)**

## Week 3 — Multi-Armed Bandit Algorithms

Twelve bandit algorithms implemented from scratch in NumPy — no
`scikit-learn`, no bandit libraries — spanning stochastic, adversarial, and
contextual settings, benchmarked on synthetic environments (K=10, T=10⁴).

- **Stochastic**: Epsilon-Greedy, Explore-Then-Commit, UCB1, KL-UCB,
  Thompson Sampling
- **Adversarial / full-information**: Weighted Majority, Exp3
- **Contextual**: LinUCB
- **Best-arm identification**: Sequential Halving, LUCB, KL-LUCB, lil'UCB
- Thompson Sampling cuts cumulative regret by **84%** over UCB1; a
  best-arm identification suite hits **100% accuracy** across all four
  pure-exploration algorithms tested

**[→ week 3](./week%203)**

## Running

Each week's folder has its own `run_all.py` (or equivalent) and README with
exact setup steps — see the individual folders for dependencies and usage.

## Notes

- Raw fetched data and generated output/plots are excluded via
  `.gitignore` and regenerate on running the pipeline — nothing here
  depends on committed data.
- Code is written from scratch per the assignment constraints (no
  backtesting or bandit libraries for core logic); third-party libraries
  are used only for numerics, HTTP, and plotting.
