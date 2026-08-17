"""
make_synthetic_data.py -- generate a fake but internally consistent data set.

This is a TEST HARNESS, not part of the deliverable. Its job is to let you
verify the simulator's accounting before you trust it on real Delta data.

Why bother: if you debug a simulator against real option marks you can never
tell whether a weird PnL is a bug in your book or a genuine quirk of the
tape. Here the underlying is a GBM path and every option is priced with
Black-Scholes off that same path, so the mark-to-market is knowable in
closed form. If the simulator disagrees with the closed form, the simulator
is wrong -- there is no third explanation.

Layout produced matches the brief exactly:
    data/20250519/MARK:BTCUSD.csv
    data/20250519/MARK:C-BTC-104000-220525.csv
    ...
"""

import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20250519)

START_DATE = datetime(2025, 5, 19, tzinfo=timezone.utc)
N_DAYS = 7
BAR_SECONDS = 300
S0 = 105_000.0
ANNUAL_VOL = 0.55
RISK_FREE = 0.05
DTE_OFFSET = 3
STRIKE_STEP = 200
STRIKES_EACH_SIDE = 12
EXPIRY_HOUR_UTC = 12
LISTING_HOUR_UTC = 12          # Delta dailies settle at 12:00 UTC
OUT_ROOT = "data"

SECONDS_PER_YEAR = 365 * 24 * 3600


def normCdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def blackScholes(spot, strike, tYears, vol, rate, optionType):
    """Standard BS. Falls back to intrinsic value at/after expiry."""
    if tYears <= 1e-9 or vol <= 0:
        return max(0.0, spot - strike) if optionType == "C" else max(0.0, strike - spot)
    sqrtT = math.sqrt(tYears)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * tYears) / (vol * sqrtT)
    d2 = d1 - vol * sqrtT
    disc = math.exp(-rate * tYears)
    if optionType == "C":
        return spot * normCdf(d1) - strike * disc * normCdf(d2)
    return strike * disc * normCdf(-d2) - spot * normCdf(-d1)


def simulatePath(nBars):
    """GBM at 5-minute resolution, plus a deliberate intraday shock."""
    dt = BAR_SECONDS / SECONDS_PER_YEAR
    shocks = RNG.normal(0, 1, nBars)
    logRet = (-0.5 * ANNUAL_VOL ** 2) * dt + ANNUAL_VOL * math.sqrt(dt) * shocks

    # Inject a sharp move on day 3 so the 1%-futures-move exit gets exercised.
    barsPerDay = int(24 * 3600 / BAR_SECONDS)
    shockBar = 2 * barsPerDay + 110
    if shockBar < nBars:
        logRet[shockBar:shockBar + 6] += 0.004

    return S0 * np.exp(np.cumsum(logRet))


def toOhlc(prices, times):
    """Wrap a price series into OHLCV bars with plausible intrabar range."""
    opens = np.concatenate([[prices[0]], prices[:-1]])
    noise = np.abs(RNG.normal(0, 0.0006, len(prices)))
    highs = np.maximum(opens, prices) * (1 + noise)
    lows = np.minimum(opens, prices) * (1 - noise)
    return pd.DataFrame({
        "time": [int(t.timestamp()) for t in times],
        "open": np.round(opens, 2),
        "high": np.round(highs, 2),
        "low": np.round(lows, 2),
        "close": np.round(prices, 2),
        "volume": RNG.integers(1, 500, len(prices)),
    })


def main():
    barsPerDay = int(24 * 3600 / BAR_SECONDS)
    totalBars = barsPerDay * N_DAYS

    allTimes = [START_DATE + timedelta(seconds=i * BAR_SECONDS)
                for i in range(totalBars)]
    path = simulatePath(totalBars)

    print(f"underlying: {path[0]:,.0f} -> {path[-1]:,.0f} "
          f"(min {path.min():,.0f} / max {path.max():,.0f})")

    for day in range(N_DAYS):
        dayStart = START_DATE + timedelta(days=day)
        folder = os.path.join(OUT_ROOT, dayStart.strftime("%Y%m%d"))
        os.makedirs(folder, exist_ok=True)

        lo, hi = day * barsPerDay, (day + 1) * barsPerDay
        times = allTimes[lo:hi]
        spots = path[lo:hi]

        # --- futures / perp leg ---
        toOhlc(spots, times).to_csv(
            os.path.join(folder, "MARK:BTCUSD.csv".replace(":", "_")), index=False)

        # --- option chain for the expiry DTE_OFFSET days out ---
        expiryDate = dayStart + timedelta(days=DTE_OFFSET)
        expiryInstant = expiryDate.replace(hour=EXPIRY_HOUR_UTC)
        expiryStr = expiryDate.strftime("%d%m%y")

        atm = round(spots[0] / STRIKE_STEP) * STRIKE_STEP
        strikes = [int(atm + k * STRIKE_STEP)
                   for k in range(-STRIKES_EACH_SIDE, STRIKES_EACH_SIDE + 1)]

        for strike in strikes:
            for optType in ("C", "P"):
                marks = []
                for t, s in zip(times, spots):
                    tYears = max((expiryInstant - t).total_seconds(), 0) / SECONDS_PER_YEAR
                    # Mild smile: wings carry more vol than the ATM.
                    moneyness = abs(math.log(strike / s))
                    vol = ANNUAL_VOL * (1 + 1.8 * moneyness)
                    marks.append(blackScholes(s, strike, tYears, vol, RISK_FREE, optType))

                marks = np.maximum(np.array(marks), 0.5)   # exchange price floor
                symbol = f"MARK:{optType}-BTC-{strike}-{expiryStr}"
                # Delta lists a daily expiry 3 days out at the 12:00 UTC
                # settlement boundary, so there is no history before then.
                listedFrom = dayStart.replace(hour=LISTING_HOUR_UTC)
                keep = [i for i, t in enumerate(times) if t >= listedFrom]
                if not keep:
                    continue
                toOhlc(marks[keep], [times[i] for i in keep]).to_csv(
                    os.path.join(folder, symbol.replace(":", "_") + ".csv"),
                    index=False)

        print(f"  {folder}: futures + {len(strikes) * 2} options, "
              f"expiry {expiryStr}, ATM {atm:,}")


if __name__ == "__main__":
    main()
