"""
prepare_data.py -- get real Delta data into the layout Simulator.py expects.

Assignment 1 produced one CSV per (day, option_type) containing many symbols:

    19-05-2025/call_option/calls_2025-05-19.csv     <- 40+ symbols stacked

Assignment 2 wants one CSV per symbol per day:

    data/20250519/MARK:BTCUSD.csv
    data/20250519/MARK:C-BTC-107200-220525.csv

Two modes:

  --convert   split your existing Assignment 1 CSVs into per-symbol files.
              Fast, offline, but only gives you TRADED candles -- and it
              cannot give you the futures leg, which the strategy needs.

  --fetch     pull MARK series straight from Delta for the futures leg and
              the option chain. Slower, needs network, but produces the
              continuous marks a straddle actually needs. This is the mode
              you want.

Why MARK and not traded candles: the strategy has to mark a short straddle
on every bar. Traded option candles are full of holes -- an OTM strike may
not print for an hour. Marking a live short position off a stale last-trade
is how a backtest manufactures P&L that never existed. Mark price is
published continuously, so use it.
"""

import argparse
import os
import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

BASE = "https://api.india.delta.exchange"
SESSION = requests.Session()
SESSION.headers.update({
    "Accept": "application/json",
    "User-Agent": "python-3.11-quant-simulator",
})

OUT_ROOT = "data"


def safeName(symbol):
    """Windows forbids ':' in filenames; Simulator.py reads either spelling."""
    return symbol.replace(":", "_") + ".csv"


# ------------------------------------------------------------------ convert

def convertAssignment1(sourceRoot, outRoot=OUT_ROOT):
    """
    Walk the Assignment 1 tree and split every stacked CSV by symbol.

    Accepts date folders named either 19-05-2025 or 2025-05-19.
    """
    if not os.path.isdir(sourceRoot):
        raise FileNotFoundError(f"{sourceRoot} not found")

    written = 0
    for dayFolder in sorted(os.listdir(sourceRoot)):
        dayPath = os.path.join(sourceRoot, dayFolder)
        if not os.path.isdir(dayPath):
            continue

        date = None
        for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%Y%m%d"):
            try:
                date = datetime.strptime(dayFolder, fmt).date()
                break
            except ValueError:
                continue
        if date is None:
            print(f"  skipping unrecognised folder name: {dayFolder}")
            continue

        outDir = os.path.join(outRoot, date.strftime("%Y%m%d"))
        os.makedirs(outDir, exist_ok=True)

        csvPaths = []
        for root, _, files in os.walk(dayPath):
            csvPaths += [os.path.join(root, f) for f in files if f.endswith(".csv")]

        for path in csvPaths:
            df = pd.read_csv(path)
            if df.empty or "symbol" not in df.columns:
                continue
            for symbol, group in df.groupby("symbol"):
                group = group.sort_values("time")
                # Tag as MARK: only if the source was a mark series; otherwise
                # keep the bare symbol so you can tell traded from mark later.
                outName = safeName(symbol)
                group.to_csv(os.path.join(outDir, outName), index=False)
                written += 1

        print(f"  {dayFolder} -> {outDir}: {len(csvPaths)} source file(s)")

    print(f"\nwrote {written} per-symbol files under {outRoot}/")
    print("NOTE: no futures leg was created. Run with --fetch --futures-only "
          "to add it, or the strategy will never find a price for "
          "config.futuresSymbol.")


# -------------------------------------------------------------------- fetch

def apiGet(path, params, maxRetries=5):
    delay = 1.0
    for _ in range(maxRetries):
        try:
            r = SESSION.get(f"{BASE}{path}", params=params, timeout=(5, 30))
        except requests.RequestException as e:
            print(f"    network error: {e}")
            time.sleep(delay); delay *= 2
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            reset = r.headers.get("X-RATE-LIMIT-RESET")
            wait = (int(reset) / 1000.0 + 1) if reset else delay
            print(f"    rate limited, sleeping {wait:.1f}s")
            time.sleep(wait); delay *= 2
            continue
        if 500 <= r.status_code < 600:
            time.sleep(delay); delay *= 2
            continue
        return None
    return None


def fetchCandles(symbol, startUnix, endUnix, resolution="5m"):
    data = apiGet("/v2/history/candles", {
        "resolution": resolution, "symbol": symbol,
        "start": startUnix, "end": endUnix,
    })
    return (data or {}).get("result", []) or []


def fetchOptionUniverse(underlying="BTC"):
    """Paginated product list -- follow meta.after until it comes back null."""
    products, after = [], None
    while True:
        params = {
            "contract_types": "call_options,put_options",
            "underlying_asset_symbols": underlying,
            "states": "expired,live",
            "page_size": 500,
        }
        if after:
            params["after"] = after
        data = apiGet("/v2/products", params)
        if not data or not data.get("success"):
            raise RuntimeError(f"products call failed: {data}")
        batch = data.get("result", [])
        products += [p["symbol"] for p in batch if p.get("symbol")]
        after = (data.get("meta") or {}).get("after")
        if not after or not batch:
            break
        time.sleep(0.05)
    return products


def parseExpiry(symbol):
    m = re.match(r"^[CP]-[A-Z]+-\d+-(\d{6})$", symbol)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%d%m%y").date()
    except ValueError:
        return None


def dayIsComplete(outDir, minFiles=6):
    """A date folder counts as done if it has a futures file plus some options."""
    if not os.path.isdir(outDir):
        return False
    files = os.listdir(outDir)
    hasFutures = any(f.startswith("MARK_BTC") and "-" not in f for f in files)
    return hasFutures and len(files) >= minFiles


def fetchToLayout(startDate, endDate, futuresSymbol="BTCUSD",
                  dteOffset=2, strikesEachSide=16, resolution="5m",
                  futuresOnly=False, outRoot=OUT_ROOT, resume=True):
    """
    Multi-month pulls are the point of this function, so it is built to be
    interrupted. Completed date folders are skipped on restart -- a six-month
    fetch is tens of thousands of requests and you will not get through it in
    one sitting without a dropped connection or a rate-limit stall.
    """
    universe = [] if futuresOnly else fetchOptionUniverse()
    if universe:
        print(f"universe: {len(universe)} BTC option contracts")

    totalDays = (endDate - startDate).days + 1
    startedAt = time.time()
    done = 0

    day = startDate
    while day <= endDate:
        probeDir = os.path.join(outRoot, day.strftime("%Y%m%d"))
        if resume and dayIsComplete(probeDir):
            print(f"{day}: already fetched, skipping")
            day += timedelta(days=1)
            done += 1
            continue
        dayStart = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        # end is inclusive on this endpoint, so a full day boundary hands back
        # the first bar of the NEXT day too -- which makes a 7-day pull report
        # 8 days. Step back one second.
        dayEnd = dayStart + timedelta(days=1) - timedelta(seconds=1)
        s, e = int(dayStart.timestamp()), int(dayEnd.timestamp())

        outDir = os.path.join(outRoot, day.strftime("%Y%m%d"))
        os.makedirs(outDir, exist_ok=True)
        print(f"\n{day}: -> {outDir}")

        # --- futures / perp mark ---
        futSym = f"MARK:{futuresSymbol}"
        rows = fetchCandles(futSym, s, e, resolution)
        if rows:
            pd.DataFrame(rows).sort_values("time").to_csv(
                os.path.join(outDir, safeName(futSym)), index=False)
            print(f"  {futSym}: {len(rows)} bars")
        else:
            print(f"  {futSym}: NO DATA -- check the symbol exists on this venue")
        time.sleep(0.05)

        if futuresOnly:
            day += timedelta(days=1)
            continue

        # --- option chain for the target expiry, centred on the day's spot ---
        targetExpiry = day + timedelta(days=dteOffset)
        chain = [sym for sym in universe if parseExpiry(sym) == targetExpiry]
        if not chain:
            print(f"  no contracts expiring {targetExpiry}")
            day += timedelta(days=1)
            continue

        spot = float(rows[0]["close"]) if rows else None
        if spot:
            def dist(sym):
                return abs(float(sym.split("-")[2]) - spot)
            strikes = sorted({float(sym.split("-")[2]) for sym in chain},
                             key=lambda k: abs(k - spot))[:strikesEachSide * 2 + 1]
            chain = [sym for sym in chain if float(sym.split("-")[2]) in strikes]

        got = 0
        for sym in sorted(chain):
            markSym = f"MARK:{sym}"
            rows = fetchCandles(markSym, s, e, resolution)
            time.sleep(0.05)
            if not rows:
                continue
            pd.DataFrame(rows).sort_values("time").to_csv(
                os.path.join(outDir, safeName(markSym)), index=False)
            got += 1
        print(f"  {got}/{len(chain)} option mark series written")

        done += 1
        elapsed = time.time() - startedAt
        if done and done < totalDays:
            eta = elapsed / done * (totalDays - done)
            print(f"  [{done}/{totalDays} days, ~{eta / 60:.0f} min remaining]")

        day += timedelta(days=1)


# --------------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", metavar="SOURCE_DIR",
                    help="split Assignment 1 stacked CSVs into per-symbol files")
    ap.add_argument("--fetch", action="store_true",
                    help="download MARK series from Delta Exchange")
    ap.add_argument("--start", default="20250519")
    ap.add_argument("--end", default="20250525")
    ap.add_argument("--futures-symbol", default="BTCUSD")
    ap.add_argument("--futures-only", action="store_true")
    ap.add_argument("--strikes", type=int, default=16,
                    help="strikes each side of spot. The strategy only trades "
                         "ATM, so 4-6 is plenty and cuts fetch time ~3x, "
                         "letting you cover 3x more history for the same "
                         "number of requests.")
    ap.add_argument("--no-resume", action="store_true",
                    help="refetch date folders that already look complete")
    # Delta lists a daily expiry 3 days before it settles, at 12:00 UTC. So on
    # day d, the d+3 chain has NO history before midday -- useless for a 07:30
    # UTC entry. The d+2 chain was listed at 12:00 UTC the previous day and
    # quotes continuously through day d, which is what you want.
    ap.add_argument("--dte", type=int, default=2)
    args = ap.parse_args()

    if args.convert:
        convertAssignment1(args.convert)
    elif args.fetch:
        fetchToLayout(
            datetime.strptime(args.start, "%Y%m%d").date(),
            datetime.strptime(args.end, "%Y%m%d").date(),
            futuresSymbol=args.futures_symbol,
            dteOffset=args.dte,
            strikesEachSide=args.strikes,
            futuresOnly=args.futures_only,
            resume=not args.no_resume,
        )
    else:
        ap.print_help()
