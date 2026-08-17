"""
stats/printStats.py -- post-simulation analytics.

Reads output/pnl_timeseries.csv and output/trades.csv, computes the metrics
the brief asks for, and writes two PNGs.

Two things worth stating plainly, because getting them wrong is the most
common way these reports mislead:

1. RETURNS NEED A DENOMINATOR. PnL is currency; Sharpe, VaR and Expected
   Shortfall are all defined on returns. A short straddle posts margin but
   has no natural "capital invested", so we divide PnL changes by an
   explicit notional (config.initialCapital). Every ratio below scales with
   that choice -- it is an assumption, not a measurement, and the report
   must say so.

2. SHARPE ON SEVEN DAYS IS NOISE. Annualising a handful of daily
   observations produces a confident-looking number with an enormous
   standard error. It is reported because the brief asks for it, and
   flagged whenever the sample is too thin to mean anything.

Crypto trades 24/7, so annualisation uses 365 days, not 252.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")           # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRADING_DAYS_PER_YEAR = 365


# ------------------------------------------------------------------ loading

def loadResults(outputDir="output", pnlName="pnl_timeseries.csv",
                tradesName="trades.csv"):
    pnlPath = os.path.join(outputDir, pnlName)
    if not os.path.exists(pnlPath):
        raise FileNotFoundError(f"{pnlPath} not found -- run Simulator.py first")

    pnl = pd.read_csv(pnlPath, parse_dates=["timestamp"])
    pnl = pnl.sort_values("timestamp").reset_index(drop=True)

    tradesPath = os.path.join(outputDir, tradesName)
    trades = (pd.read_csv(tradesPath, parse_dates=["timestamp"])
              if os.path.exists(tradesPath) else pd.DataFrame())
    return pnl, trades


# ------------------------------------------------------------------ metrics

def computeMetrics(pnl, capital=100_000.0):
    total = pnl["totalPnl"].to_numpy(dtype=float)
    stamps = pnl["timestamp"]

    # Per-bar PnL increments -- the raw P&L distribution.
    increments = np.diff(total, prepend=0.0)

    # Daily aggregation for the return series.
    daily = (pnl.set_index("timestamp")["totalPnl"]
                .resample("1D").last().ffill().dropna())
    dailyPnl = daily.diff().fillna(daily.iloc[0] if len(daily) else 0.0)
    dailyReturns = dailyPnl / capital

    # --- drawdown on cumulative PnL ---
    runningMax = np.maximum.accumulate(total)
    drawdown = total - runningMax
    maxDrawdown = float(drawdown.min()) if len(drawdown) else 0.0
    ddIdx = int(np.argmin(drawdown)) if len(drawdown) else 0
    peakIdx = int(np.argmax(total[:ddIdx + 1])) if ddIdx > 0 else 0

    # --- Sharpe ---
    mu, sigma = dailyReturns.mean(), dailyReturns.std(ddof=1)
    sharpe = float(mu / sigma * np.sqrt(TRADING_DAYS_PER_YEAR)) \
        if (len(dailyReturns) > 1 and sigma > 0) else float("nan")

    # --- VaR / ES at 95%, from the per-bar return distribution ---
    barReturns = increments / capital
    nonZero = barReturns[barReturns != 0]
    sample = nonZero if len(nonZero) >= 20 else barReturns

    if len(sample) > 1:
        var95 = float(np.percentile(sample, 5))
        tail = sample[sample <= var95]
        es95 = float(tail.mean()) if len(tail) else var95
    else:
        var95 = es95 = float("nan")

    return {
        "finalPnl": float(total[-1]) if len(total) else 0.0,
        "meanPnl": float(np.mean(total)),
        "medianPnl": float(np.median(total)),
        "stdPnl": float(np.std(total, ddof=1)) if len(total) > 1 else 0.0,
        "meanPnlChange": float(np.mean(increments)),
        "medianPnlChange": float(np.median(increments)),
        "stdPnlChange": float(np.std(increments, ddof=1)) if len(increments) > 1 else 0.0,
        "nDays": int(len(dailyReturns)),
        "meanDailyReturn": float(mu) if len(dailyReturns) else float("nan"),
        "stdDailyReturn": float(sigma) if len(dailyReturns) > 1 else float("nan"),
        "sharpe": sharpe,
        "maxDrawdown": maxDrawdown,
        "maxDrawdownPct": float(maxDrawdown / capital * 100),
        "drawdownStart": stamps.iloc[peakIdx] if len(stamps) else None,
        "drawdownTrough": stamps.iloc[ddIdx] if len(stamps) else None,
        "var95": var95,
        "var95Currency": var95 * capital,
        "es95": es95,
        "es95Currency": es95 * capital,
        "capital": capital,
        "startTime": stamps.iloc[0] if len(stamps) else None,
        "endTime": stamps.iloc[-1] if len(stamps) else None,
        "drawdownSeries": drawdown,
        "dailyReturns": dailyReturns,
    }


def analysePositions(outputDir):
    """
    Round-trip statistics. This is the section that only becomes meaningful
    once you have more than a handful of trades -- hit rate on 7 observations
    is noise, on 40+ it starts to say something.
    """
    path = os.path.join(outputDir, "positions.csv")
    if not os.path.exists(path):
        return None
    p = pd.read_csv(path, parse_dates=["entryTime", "exitTime"])
    if p.empty:
        return None

    wins, losses = p[p.pnl > 0], p[p.pnl <= 0]
    grossWin, grossLoss = wins.pnl.sum(), abs(losses.pnl.sum())

    return {
        "frame": p,
        "n": len(p),
        "hitRate": len(wins) / len(p),
        "meanPnl": p.pnl.mean(),
        "medianPnl": p.pnl.median(),
        "stdPnl": p.pnl.std(ddof=1) if len(p) > 1 else 0.0,
        "avgWin": wins.pnl.mean() if len(wins) else 0.0,
        "avgLoss": losses.pnl.mean() if len(losses) else 0.0,
        "best": p.pnl.max(),
        "worst": p.pnl.min(),
        "profitFactor": (grossWin / grossLoss) if grossLoss > 0 else float("inf"),
        "expectancy": p.pnl.mean(),
        "avgHoldMin": p.holdingMinutes.mean(),
        "totalPnl": p.pnl.sum(),
    }


def printPositionReport(pos):
    if pos is None:
        print("\n(no positions.csv -- round-trip statistics unavailable)\n")
        return
    p = pos["frame"]
    line = "=" * 66
    print(f"\n{line}\nROUND-TRIP STATISTICS\n{line}")
    print(f"round trips             {pos['n']:>14d}")
    print(f"hit rate                {pos['hitRate']:>13.1%}")
    print(f"expectancy per trade    {pos['expectancy']:>14,.2f}")
    print(f"mean / median P&L       {pos['meanPnl']:>14,.2f} / {pos['medianPnl']:,.2f}")
    print(f"std dev of trade P&L    {pos['stdPnl']:>14,.2f}")
    print(f"average win / loss      {pos['avgWin']:>14,.2f} / {pos['avgLoss']:,.2f}")
    print(f"best / worst trade      {pos['best']:>14,.2f} / {pos['worst']:,.2f}")
    print(f"profit factor           {pos['profitFactor']:>14.2f}")
    print(f"average holding time    {pos['avgHoldMin']:>14,.0f} min")

    # A t-stat on trade P&L is the honest test of "edge or luck".
    if pos["n"] > 1 and pos["stdPnl"] > 0:
        t = pos["meanPnl"] / (pos["stdPnl"] / np.sqrt(pos["n"]))
        print(f"t-stat of mean P&L      {t:>14.2f}   "
              f"({'significant' if abs(t) > 2 else 'NOT significant'} at ~95%)")

    print("\n-- by exit reason ----------------------------------------------")
    reason = p.copy()
    reason["bucket"] = reason.exitReason.str.split().str[0]
    g = reason.groupby("bucket").pnl.agg(["count", "mean", "sum"])
    print(g.to_string(float_format=lambda x: f"{x:,.2f}"))

    if "moneyness" in p.columns and p.moneyness.nunique() > 1:
        print("\n-- by strike distance from ATM ---------------------------------")
        m = p.copy()
        pct = m.moneyness * 100
        edges = [-99, -1.0, -0.4, 0.4, 1.0, 99]
        labels = ["< -1.0% (ITM put side)", "-1.0 to -0.4%", "ATM +/-0.4%",
                  "+0.4 to +1.0%", "> +1.0% (ITM call side)"]
        m["bucket"] = pd.cut(pct, bins=edges, labels=labels)
        g = m.groupby("bucket", observed=True).pnl.agg(["count", "mean", "sum"])
        print(g.to_string(float_format=lambda x: f"{x:,.2f}"))
        print("If the ATM bucket carries the result and the wings do not, the")
        print("ladder is a sampling device, not five independent edges.")
    print(line + "\n")


def plotPositions(pos, outputDir):
    if pos is None:
        return
    p = pos["frame"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].hist(p.pnl, bins=min(25, max(6, len(p) // 2)),
                 color="#1f4e79", alpha=0.8, edgecolor="white")
    axes[0].axvline(0, color="black", linewidth=0.9)
    axes[0].axvline(p.pnl.mean(), color="#b03a2e", linestyle="--",
                    linewidth=1.1, label=f"mean {p.pnl.mean():,.2f}")
    axes[0].set_title("Distribution of round-trip P&L")
    axes[0].set_xlabel("P&L per trade")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    if "moneyness" in p.columns:
        axes[1].scatter(p.moneyness * 100, p.pnl, s=26, alpha=0.7,
                        color="#1f4e79")
        axes[1].axhline(0, color="black", linewidth=0.9)
        axes[1].set_title("P&L vs strike distance from spot")
        axes[1].set_xlabel("(strike / futures - 1), %")
        axes[1].set_ylabel("P&L per trade")
        axes[1].grid(alpha=0.25)

    fig.tight_layout()
    path = os.path.join(outputDir, "trade_analysis.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] {path}")


def summariseTrades(trades):
    if trades.empty:
        return {}
    return {
        "nFills": len(trades),
        "nBuys": int((trades.side == "BUY").sum()),
        "nSells": int((trades.side == "SELL").sum()),
        "totalSlippage": float(trades.slippageCost.sum()),
        "grossTraded": float(trades.tradeValue.sum()),
        "symbols": trades.symbol.nunique(),
    }


# -------------------------------------------------------------------- print

def printReport(metrics, tradeStats):
    line = "=" * 66
    print(f"\n{line}\nSIMULATION STATISTICS\n{line}")
    print(f"period                  {metrics['startTime']}  ->  {metrics['endTime']}")
    print(f"notional capital        {metrics['capital']:,.2f}   (returns denominator)")

    print(f"\n-- P&L ---------------------------------------------------------")
    print(f"final P&L               {metrics['finalPnl']:>14,.2f}")
    print(f"mean P&L (level)        {metrics['meanPnl']:>14,.2f}")
    print(f"median P&L (level)      {metrics['medianPnl']:>14,.2f}")
    print(f"std dev P&L (level)     {metrics['stdPnl']:>14,.2f}")
    print(f"mean per-bar change     {metrics['meanPnlChange']:>14,.4f}")
    print(f"median per-bar change   {metrics['medianPnlChange']:>14,.4f}")
    print(f"std dev per-bar change  {metrics['stdPnlChange']:>14,.4f}")

    print(f"\n-- Returns & risk ----------------------------------------------")
    print(f"days observed           {metrics['nDays']:>14d}")
    print(f"mean daily return       {metrics['meanDailyReturn']:>14.6%}")
    print(f"std daily return        {metrics['stdDailyReturn']:>14.6%}")
    print(f"Sharpe (annualised 365) {metrics['sharpe']:>14.3f}")
    if metrics["nDays"] < 20:
        print("    ^ WARNING: too few days for this to be statistically "
              "meaningful. Treat as descriptive only.")
    print(f"max drawdown            {metrics['maxDrawdown']:>14,.2f}  "
          f"({metrics['maxDrawdownPct']:.4f}% of capital)")
    print(f"    peak                {metrics['drawdownStart']}")
    print(f"    trough              {metrics['drawdownTrough']}")
    print(f"VaR 95% (per bar)       {metrics['var95']:>14.6%}  "
          f"= {metrics['var95Currency']:,.2f}")
    print(f"Expected Shortfall 95%  {metrics['es95']:>14.6%}  "
          f"= {metrics['es95Currency']:,.2f}")

    if tradeStats:
        print(f"\n-- Execution ---------------------------------------------------")
        print(f"fills                   {tradeStats['nFills']:>14d}  "
              f"({tradeStats['nBuys']} buys / {tradeStats['nSells']} sells)")
        print(f"distinct symbols        {tradeStats['symbols']:>14d}")
        print(f"gross traded value      {tradeStats['grossTraded']:>14,.2f}")
        finalAbs = abs(metrics["finalPnl"])
        if finalAbs > 1e-6:
            share = f"({tradeStats['totalSlippage'] / finalAbs:.1%} of final P&L)"
        else:
            share = "(final P&L is ~0, ratio not meaningful)"
        print(f"slippage paid           {tradeStats['totalSlippage']:>14,.2f}  {share}")
        if tradeStats["nFills"] and finalAbs <= tradeStats["totalSlippage"] * 1.05:
            print("    ^ WARNING: P&L is within slippage of zero. Check whether "
                  "entry and exit filled at the SAME price -- that means a "
                  "stale series, not a flat market.")
    print(line + "\n")


# -------------------------------------------------------------------- plots

def makePlots(pnl, metrics, outputDir="output"):
    os.makedirs(outputDir, exist_ok=True)
    t = pnl["timestamp"]

    # --- cumulative P&L ---
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(t, pnl["totalPnl"], linewidth=1.2, color="#1f4e79", label="Total P&L")
    if "realisedPnl" in pnl.columns:
        ax.plot(t, pnl["realisedPnl"], linewidth=0.9, alpha=0.65,
                color="#8c8c8c", label="Realised")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Cumulative P&L")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("P&L")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    p1 = os.path.join(outputDir, "cumulative_pnl.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # --- drawdown ---
    fig, ax = plt.subplots(figsize=(11, 4))
    dd = metrics["drawdownSeries"]
    ax.fill_between(t, dd, 0, color="#b03a2e", alpha=0.35)
    ax.plot(t, dd, linewidth=1.0, color="#b03a2e")
    ax.axhline(metrics["maxDrawdown"], linestyle="--", linewidth=0.9,
               color="black",
               label=f"max drawdown {metrics['maxDrawdown']:,.2f}")
    ax.set_title("Drawdown (from running peak of cumulative P&L)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Drawdown")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    p2 = os.path.join(outputDir, "drawdown.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    print(f"[plot] {p1}\n[plot] {p2}")
    return p1, p2


# --------------------------------------------------------------------- main

def main(configFilePath=None):
    try:
        from Simulator import loadConfig
        cfg = loadConfig(configFilePath)
        outputDir = getattr(cfg, "outputDir", "output")
        capital = getattr(cfg, "initialCapital", 100_000.0)
    except Exception:
        outputDir, capital = "output", 100_000.0

    pnl, trades = loadResults(outputDir)
    metrics = computeMetrics(pnl, capital)
    tradeStats = summariseTrades(trades)

    printReport(metrics, tradeStats)

    positions = analysePositions(outputDir)
    printPositionReport(positions)

    makePlots(pnl, metrics, outputDir)
    plotPositions(positions, outputDir)

    summary = {k: v for k, v in metrics.items()
               if k not in ("drawdownSeries", "dailyReturns")}
    summary.update(tradeStats)
    pd.DataFrame([summary]).to_csv(
        os.path.join(outputDir, "summary_stats.csv"), index=False)
    print(f"[out ] {os.path.join(outputDir, 'summary_stats.csv')}")
    return metrics, tradeStats


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
