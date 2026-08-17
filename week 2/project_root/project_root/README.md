# Assignment 2 — Quantitative Strategy Simulator

Event-driven, discrete-time trading simulator for BTC options, written from
scratch. No backtrader, zipline, bt or similar.

## Structure

```
project_root/
├── Simulator.py            main simulation loop (4 engines)
├── Strategy.py             short ATM straddle
├── config.py               ALL user settings live here
├── config_bonus.py         multi-day variant for the bonus section
├── utils/
│   └── getStrikes.py       symbol parsing + strike selection
├── stats/
│   └── printStats.py       metrics + plots
├── data/
│   └── 20250519/
│       ├── MARK_BTCUSD.csv
│       ├── MARK_C-BTC-107200-220525.csv
│       └── ...
├── output/                 all deliverables land here
├── prepare_data.py         build data/ from Delta or from Assignment 1
├── make_synthetic_data.py  test harness (not a deliverable)
├── make_report.py          builds the 4-page PDF
└── run_all.py              simulate → analyse → report
```

Filenames use `MARK_` rather than `MARK:` because Windows forbids `:` in
filenames. `Simulator.py` reads either spelling, so both work.

## Quick start

```bash
# 1. Get data. Pick ONE:
python prepare_data.py --fetch --start 20250519 --end 20250525   # real Delta data
python make_synthetic_data.py                                     # offline test data

# 2. Run everything
python run_all.py                  # base assignment: enter once, day 1
python run_all.py config_bonus.py  # bonus: re-enter every day, multi-day result
```

Outputs in `output/`:

| File | What |
|---|---|
| `pnl_timeseries.csv` | timestamped P&L — **required deliverable** |
| `trades.csv` | every fill, with requested vs achieved price |
| `summary_stats.csv` | all metrics in one row |
| `cumulative_pnl.png` | cumulative P&L curve |
| `drawdown.png` | drawdown curve |
| `report.pdf` | the 4-page report |

## Getting real data in

Your Assignment 1 output stacks many symbols into one CSV per day. This
assignment wants one CSV per symbol per day. Convert with:

```bash
python prepare_data.py --convert "path/to/week 1"
```

That conversion gives you options but **no futures leg**, and the strategy
cannot trade without one. Add it with:

```bash
python prepare_data.py --fetch --futures-only --start 20250519 --end 20250525
```

Better: skip the conversion and use `--fetch` for everything. It pulls the
`MARK:` series, which is published continuously. Traded option candles are
full of gaps, and marking a live short position off a stale last trade
invents P&L that never existed.

## Configuration

Everything tunable is in `config.py`. Nothing else contains a hardcoded
date, symbol, threshold or path.

| Setting | Default | Note |
|---|---|---|
| `futuresSymbol` | `MARK:BTCUSD` | brief says `BTCUSDT`; Delta India lists `BTCUSD` |
| `timezoneName` | `Asia/Kolkata` | "1 PM" is ambiguous — 1 PM IST = 07:30 UTC |
| `slippage` | `0.0001` | buy at `p(1+e)`, sell at `p(1-e)` |
| `quantity` | `0.1` | sold on both legs |
| `strikeTolerance` | `0.02` | reject strikes >2% from spot |
| `futuresMoveExit` | `0.01` | delta stop |
| `pnlTakeProfit` / `pnlStopLoss` | `+500` / `-500` | measured per trade, from entry |
| `contractSize` | `1.0` | set `0.001` to model real Delta lot sizing |
| `tradeEveryDay` | `False` | `True` for the multi-day bonus |

## Verifying it works

`make_synthetic_data.py` builds a GBM underlying and prices every option off
it with Black-Scholes. Because the expected mark-to-market is knowable in
closed form, any disagreement is unambiguously a simulator bug — there is no
third explanation. Debugging against real option marks leaves you unable to
tell a coding error from a genuine quirk of the tape.

The book reconciles by hand. From the day-1 run:

```
sell 0.1 call @ 2291.64, put @ 2119.46   →  premium 441.11
buy  0.1 call @ 2368.63, put @ 1789.21   →  cost    415.78
gross = (2291.64 - 2368.63 + 2119.46 - 1789.21) × 0.1 =  25.33
slippage (4 fills × 1bp)                              =  -0.09
final P&L                                             =  25.24  ✓
```

All four exit paths have been exercised: take-profit, futures-move,
square-off, and end-of-simulation flatten.

## Two traps this codebase guards against

**Stale chains.** Delta lists each daily expiry only 3 days before it settles,
at 12:00 UTC. So the tape always carries expiries that have stopped quoting.
`currentPrice` keeps their last mark forever, and selling into one makes entry
and exit read the *same frozen number* -- P&L collapses to pure slippage while
the log looks perfectly healthy. `maxStalenessMinutes` blocks it: a symbol that
has not printed recently cannot be selected, and a held leg that goes quiet
forces an exit.

**Intra-timestamp ordering.** Rows sharing a timestamp are ordered by symbol,
so `C-BTC-...` lands before `P-BTC-...`. A strategy called row-by-row sees this
instant's calls and last instant's puts -- and on the bar a chain starts
printing, calls with no puts at all, producing spurious `put=None` entry skips.
The event loop therefore applies every price for a timestamp *before* calling
the strategy on any of them.

Because of the listing schedule, fetch with `--dte 2` (the default). The d+3
chain has no history before midday and cannot be traded at a 07:30 UTC entry.

## Known limitations

Stated plainly because they matter more than the headline number:

1. **Fills use the observed bar's price.** Mild look-ahead. Slippage stands
   in for it. Executing on the next bar would be more honest.
2. **No commission, margin, funding or settlement.** Live results would be
   worse.
3. **The 1% futures-move exit dominates.** It usually fires before either
   P&L band, so the ±500 levels rarely bind. The strategy is closer to a
   delta stop than a P&L-managed one.
4. **Sharpe on a week of data is noise.** Reported because the brief asks;
   it describes this window, it does not estimate an edge.
5. **The straddle is never delta-hedged**, so it is a directional bet
   wearing a volatility-trade costume.
