"""
stats/sensitivity.py -- how much of the result survives your assumptions?

A single backtest number is a point estimate conditional on a cost model you
made up. The honest question is not "what did it make" but "over what range
of plausible costs does it still make anything".

This re-runs the simulation across a grid of bid-ask assumptions and prints
the P&L surface, plus the breakeven spread -- the level at which the edge
disappears entirely. If breakeven sits below the spread you can actually
trade, you do not have a strategy; you have a fee rebate you cannot collect.

    python stats/sensitivity.py                 # spread sweep
    python stats/sensitivity.py --trades        # also sweep trades/day

Nothing here is graded. It is the analysis that makes the report credible.
"""

import argparse
import importlib.util
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def runWith(overrides, baseConfig="config.py"):
    """Run one simulation with config overrides; return its metrics."""
    src = open(baseConfig).read()
    lines = [src, "\n# --- sensitivity overrides ---"]
    for k, v in overrides.items():
        lines.append(f"{k} = {v!r}")
    lines.append("verbose = False")

    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    tmp.write("\n".join(lines))
    tmp.close()

    import io
    from contextlib import redirect_stdout
    from Simulator import Simulator

    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            sim = Simulator(tmp.name)
    except Exception as e:
        os.unlink(tmp.name)
        return {"error": str(e)}
    os.unlink(tmp.name)

    pnl = pd.DataFrame(sim.pnlHistory)
    total = pnl["totalPnl"].to_numpy(dtype=float) if not pnl.empty else np.array([0.0])
    dd = total - np.maximum.accumulate(total)
    trades = pd.DataFrame(sim.tradeLog)

    return {
        "finalPnl": float(total[-1]),
        "maxDrawdown": float(dd.min()),
        "fills": len(trades),
        "roundTrips": len(trades) // 4,
        "costs": float(trades.slippageCost.sum() + trades.get(
            "commission", pd.Series([0.0])).sum()) if not trades.empty else 0.0,
    }


def spreadSweep(baseConfig, grid):
    print("\n" + "=" * 74)
    print("EXECUTION COST SENSITIVITY")
    print("=" * 74)
    print(f"{'spread (% of premium)':>22} {'P&L':>12} {'costs':>10} "
          f"{'max DD':>10} {'trades':>8}")
    print("-" * 74)

    rows = []
    for pct in grid:
        overrides = {"useRealisticCosts": True, "spreadPctOfPremium": pct}
        r = runWith(overrides, baseConfig)
        if "error" in r:
            print(f"{pct:>21.2%}  ERROR {r['error'][:40]}")
            continue
        rows.append((pct, r["finalPnl"], r["costs"]))
        print(f"{pct:>21.2%} {r['finalPnl']:>12,.2f} {r['costs']:>10,.2f} "
              f"{r['maxDrawdown']:>10,.2f} {r['roundTrips']:>8d}")

    # Breakeven: linear interpolation on the first sign change.
    breakeven = None
    for (p0, v0, _), (p1, v1, _) in zip(rows, rows[1:]):
        if v0 > 0 >= v1:
            breakeven = p0 + (p1 - p0) * v0 / (v0 - v1)
            break

    print("-" * 74)
    if breakeven is not None:
        print(f"BREAKEVEN SPREAD: {breakeven:.2%} of premium")
        print("Compare against the live bid-ask on Delta for the strikes you")
        print("actually trade. If the real spread is wider than this, the")
        print("strategy loses money net of execution and the headline P&L is")
        print("an artefact of the cost model, not an edge.")
    elif rows and rows[-1][1] > 0:
        print("P&L stays positive across the whole grid -- widen it further.")
    else:
        print("P&L is negative even at the tightest spread tested.")
    print("=" * 74 + "\n")
    return rows


def tradeSweep(baseConfig, counts):
    print("\n" + "=" * 74)
    print("TRADE FREQUENCY SENSITIVITY  (sample size vs P&L stability)")
    print("=" * 74)
    print(f"{'max trades/day':>16} {'round trips':>13} {'P&L':>12} "
          f"{'P&L per trade':>15} {'max DD':>10}")
    print("-" * 74)
    for n in counts:
        r = runWith({"maxTradesPerDay": n, "tradeEveryDay": True}, baseConfig)
        if "error" in r:
            print(f"{n:>16d}  ERROR {r['error'][:40]}")
            continue
        per = r["finalPnl"] / r["roundTrips"] if r["roundTrips"] else float("nan")
        print(f"{n:>16d} {r['roundTrips']:>13d} {r['finalPnl']:>12,.2f} "
              f"{per:>15,.2f} {r['maxDrawdown']:>10,.2f}")
    print("-" * 74)
    print("If P&L per trade collapses as frequency rises, the extra trades are")
    print("lower quality -- you are diluting, not compounding.")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.py")
    ap.add_argument("--trades", action="store_true")
    args = ap.parse_args()

    spreadSweep(args.config, [0.000, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05])
    if args.trades:
        tradeSweep(args.config, [1, 2, 3, 4])
