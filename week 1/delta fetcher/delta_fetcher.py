"""
Delta Exchange BTC options historical data fetcher.

fixes vs. the original week1.py:
  1. Single exchange host (Delta India) for both products and candles.
  2. Strike universe comes from /v2/products, not a hardcoded range() grid.
  3. Products call follows the `after` cursor -> full universe, not 2000 rows.
  4. 429-aware retry with backoff, honouring X-RATE-LIMIT-RESET.
  5. Session reuse + User-Agent header.
  6. Optional MARK: and OI: series so illiquid strikes aren't holes.
  7. Coverage validation report so completeness is provable.

Usage:
    python delta_fetcher.py                       # fetch + validate
    python delta_fetcher.py --validate-only       # re-check existing output
"""

import argparse
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

# ---------------------------------------------------------------- config

BASE = "https://api.india.delta.exchange"   # NOT api.delta.exchange (= Delta Global)
UNDERLYING = "BTC"
RESOLUTION = "5m"
RESOLUTION_SECONDS = 300

# Week to pull, and the day-window convention. 00:00->00:00 UTC so that a file
# named 2025-05-19 contains only 2025-05-19 data.
WEEK_START = datetime(2025, 5, 19, 0, 0, tzinfo=timezone.utc)
N_DAYS = 7
WINDOW_HOURS = 24

# Design choice, documented rather than implicit: for each trading day we take
# the chain expiring DTE_OFFSET days later. This yields a constant-maturity
# slice. Set FIXED_EXPIRY instead if you want one chain's full life.
DTE_OFFSET = 3
FIXED_EXPIRY = None          # e.g. datetime(2025, 5, 25, tzinfo=timezone.utc)

FETCH_MARK = True            # mark-price candles: continuous even when untraded
FETCH_OI = False             # open interest series; doubles request count

OUT_ROOT = "week1_data"
SLEEP_BETWEEN = 0.05         # polite pacing; quota is 10000 weight / 5 min
MAX_RETRIES = 5

SESSION = requests.Session()
SESSION.headers.update({
    "Accept": "application/json",
    # Docs: requests without a User-Agent can be blocked by the CDN.
    "User-Agent": "python-3.11-quant-datafetcher",
})


# ------------------------------------------------------------- http layer

def _get(path, params, weight_note=""):
    """GET with 429/5xx backoff. Returns parsed JSON or None."""
    url = f"{BASE}{path}"
    delay = 1.0
    for attempt in range(MAX_RETRIES):
        try:
            r = SESSION.get(url, params=params, timeout=(5, 30))
        except requests.RequestException as e:
            print(f"  network error ({e}); retry {attempt + 1}")
            time.sleep(delay)
            delay *= 2
            continue

        if r.status_code == 200:
            return r.json()

        if r.status_code == 429:
            # Header gives ms until the quota window resets.
            reset_ms = r.headers.get("X-RATE-LIMIT-RESET")
            wait = (int(reset_ms) / 1000.0 + 1) if reset_ms else delay
            print(f"  429 rate limited {weight_note}; sleeping {wait:.1f}s")
            time.sleep(wait)
            delay *= 2
            continue

        if 500 <= r.status_code < 600:
            print(f"  {r.status_code} server error; retry {attempt + 1}")
            time.sleep(delay)
            delay *= 2
            continue

        # 4xx other than 429 -> not retryable (bad symbol, bad params)
        print(f"  {r.status_code} for {params.get('symbol', path)}: {r.text[:200]}")
        return None

    print(f"  gave up after {MAX_RETRIES} attempts: {params}")
    return None


# --------------------------------------------------------- product universe

def fetch_option_universe(states="expired,live"):
    """
    Full BTC option product list, following the pagination cursor.

    The original strike_price.py stopped after one response and got exactly
    2000 rows -- a cap, not the universe. Each response carries meta.after;
    you keep passing it back until it comes back null.
    """
    products, after, page = [], None, 0
    while True:
        params = {
            "contract_types": "call_options,put_options",
            "underlying_asset_symbols": UNDERLYING,
            "states": states,
            "page_size": 500,
        }
        if after:
            params["after"] = after

        data = _get("/v2/products", params)
        if not data or not data.get("success"):
            raise RuntimeError(f"products call failed: {data}")

        batch = data.get("result", [])
        products.extend(batch)
        page += 1
        after = (data.get("meta") or {}).get("after")
        print(f"  products page {page}: +{len(batch)} (total {len(products)})")

        if not after or not batch:
            break
        time.sleep(SLEEP_BETWEEN)

    return products


def universe_to_frame(products):
    """Flatten the product objects into the fields we actually need."""
    rows = []
    for p in products:
        sym = p.get("symbol", "")
        parts = sym.split("-")
        if len(parts) != 4 or parts[1] != UNDERLYING:
            continue
        opt_type, _, strike, expiry_ddmmyy = parts
        try:
            expiry = datetime.strptime(expiry_ddmmyy, "%d%m%y").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        rows.append({
            "symbol": sym,
            "product_id": p.get("id"),
            "option_type": "call" if opt_type == "C" else "put",
            "strike_price": int(strike),
            "expiry": expiry,
            "expiry_ddmmyy": expiry_ddmmyy,
            # settlement_time is the authoritative expiry instant -- don't
            # assume a time of day, read it.
            "settlement_time": p.get("settlement_time"),
            "state": p.get("state"),
        })
    df = pd.DataFrame(rows).drop_duplicates("symbol")
    return df.sort_values(["expiry", "strike_price", "option_type"]).reset_index(drop=True)


# ------------------------------------------------------------ candle layer

def fetch_candles(symbol, start_unix, end_unix):
    data = _get("/v2/history/candles", {
        "resolution": RESOLUTION,
        "symbol": symbol,
        "start": start_unix,
        "end": end_unix,
    }, weight_note=f"({symbol})")
    if not data:
        return None
    return data.get("result", []) or []


def candles_to_frame(result, meta):
    df = pd.DataFrame(result)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.sort_values("time").drop_duplicates("time")
    for k, v in meta.items():
        df[k] = v
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ driver

def run_fetch():
    print("Building option universe...")
    universe = universe_to_frame(fetch_option_universe())
    print(f"  {len(universe)} BTC option contracts across "
          f"{universe.expiry.nunique()} expiries\n")

    os.makedirs(OUT_ROOT, exist_ok=True)
    universe.to_csv(os.path.join(OUT_ROOT, "universe.csv"), index=False)

    manifest = []
    all_frames = []

    for i in range(N_DAYS):
        day_start = WEEK_START + timedelta(days=i)
        day_end = day_start + timedelta(hours=WINDOW_HOURS)
        start_unix, end_unix = int(day_start.timestamp()), int(day_end.timestamp())
        date_str = day_start.strftime("%Y-%m-%d")

        target_expiry = FIXED_EXPIRY or (day_start + timedelta(days=DTE_OFFSET))
        chain = universe[universe.expiry.dt.date == target_expiry.date()]

        print(f"{date_str}  window {day_start:%H:%M}->{day_end:%Y-%m-%d %H:%M} UTC"
              f"  expiry {target_expiry:%d-%m-%Y}  {len(chain)} contracts")

        if chain.empty:
            print("  no contracts listed for that expiry -- skipping")
            continue

        day_frames = {"call": [], "put": []}

        for _, c in chain.iterrows():
            series = [("traded", c.symbol)]
            if FETCH_MARK:
                series.append(("mark", f"MARK:{c.symbol}"))
            if FETCH_OI:
                series.append(("oi", f"OI:{c.symbol}"))

            for kind, req_symbol in series:
                result = fetch_candles(req_symbol, start_unix, end_unix)
                time.sleep(SLEEP_BETWEEN)
                if not result:
                    # 200 + empty for a traded series just means no trades in
                    # this window. That is data, not an error -- record it.
                    manifest.append({"date": date_str, "symbol": c.symbol,
                                     "series": kind, "candles": 0})
                    continue

                df = candles_to_frame(result, {
                    "symbol": c.symbol,
                    "series": kind,
                    "strike_price": int(c.strike_price),
                    "option_type": c.option_type,
                    "expiry": c.expiry_ddmmyy,
                    "dte_days": (c.expiry.date() - day_start.date()).days,
                })
                if df.empty:
                    continue
                day_frames[c.option_type].append(df)
                all_frames.append(df)
                manifest.append({"date": date_str, "symbol": c.symbol,
                                 "series": kind, "candles": len(df)})

        # Same folder layout you already built, so this drops straight in.
        for opt_type, frames in day_frames.items():
            if not frames:
                continue
            sub = os.path.join(OUT_ROOT, date_str, f"{opt_type}_option")
            os.makedirs(sub, exist_ok=True)
            out = pd.concat(frames, ignore_index=True)   # concat once, not in-loop
            out = out.drop_duplicates(["symbol", "series", "time"])
            fname = f"{'calls' if opt_type == 'call' else 'puts'}_{date_str}.csv"
            out.to_csv(os.path.join(sub, fname), index=False)
            print(f"  wrote {fname}: {len(out)} rows, {out.symbol.nunique()} symbols")

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        combined = combined.drop_duplicates(["symbol", "series", "time"])
        combined.to_parquet(os.path.join(OUT_ROOT, "combined.parquet"), index=False)
        print(f"\ncombined.parquet: {len(combined)} rows")

    pd.DataFrame(manifest).to_csv(os.path.join(OUT_ROOT, "fetch_manifest.csv"), index=False)
    return manifest


# --------------------------------------------------------------- validation

def validate():
    """Prove the data is complete instead of assuming it."""
    path = os.path.join(OUT_ROOT, "combined.parquet")
    if not os.path.exists(path):
        print("no combined.parquet -- run the fetch first")
        return
    df = pd.read_parquet(path)
    expected = int(WINDOW_HOURS * 3600 / RESOLUTION_SECONDS)

    print(f"\n{'=' * 60}\nVALIDATION\n{'=' * 60}")
    print(f"rows                 {len(df)}")
    print(f"symbols              {df.symbol.nunique()}")
    print(f"time range           {df.time.min()}  ->  {df.time.max()}")
    print(f"duplicate keys       {df.duplicated(['symbol', 'series', 'time']).sum()}")
    print(f"nulls in OHLC        {df[['open', 'high', 'low', 'close']].isna().sum().sum()}")
    print(f"non-positive close   {(df['close'] <= 0).sum()}")
    print(f"high < low           {(df['high'] < df['low']).sum()}")

    df["date"] = df.time.dt.date
    for series in df.series.unique():
        sub = df[df.series == series]
        per = sub.groupby(["date", "symbol"]).size()
        print(f"\n[{series}] expected {expected} candles/symbol/day")
        print(f"  symbol-days observed  {len(per)}")
        print(f"  fully covered         {(per == expected).sum()} "
              f"({100 * (per == expected).mean():.1f}%)")
        print(f"  median coverage       {100 * per.median() / expected:.1f}%")

    print("\ncoverage by date:")
    print(df.groupby(["date", "series"]).symbol.nunique().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    if not args.validate_only:
        run_fetch()
    validate()