import requests
import pandas as pd
import time
from datetime import datetime, timedelta, timezone

BASE = "https://api.india.delta.exchange"   # FIX 1: was api.delta.exchange (Delta Global)

session = requests.Session()
session.headers.update({
    "Accept": "application/json",
    "User-Agent": "python-3.14",            # FIX: headers were never actually sent
})


def get_with_retry(url, params, max_retries=5):
    """FIX: handle 429 instead of silently skipping the symbol."""
    delay = 1.0
    for _ in range(max_retries):
        try:
            r = session.get(url, params=params, timeout=(5, 30))
        except requests.RequestException as e:
            print(f"  network error: {e}")
            time.sleep(delay); delay *= 2
            continue

        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            reset = r.headers.get("X-RATE-LIMIT-RESET")
            wait = (int(reset) / 1000.0 + 1) if reset else delay
            print(f"  rate limited, sleeping {wait:.1f}s")
            time.sleep(wait); delay *= 2
            continue
        if 500 <= r.status_code < 600:
            time.sleep(delay); delay *= 2
            continue
        return None    # 4xx other than 429: not retryable
    return None


def fetch_all_option_symbols():
    """
    FIX 2 + 3: get the real strike universe from /v2/products, following the
    pagination cursor. The old strike_price.py stopped after one response and
    got exactly 2000 rows -- that's a cap, not the universe. And the hardcoded
    range(90000, 117000, 200) misses real strikes: expiry 230525 has 10 of its
    45 strikes off the 200 grid (99500, 100500, ... 108500).
    """
    symbols, after = [], None
    while True:
        params = {
            "contract_types": "call_options,put_options",
            "underlying_asset_symbols": "BTC",
            "states": "expired,live",
            "page_size": 500,
        }
        if after:
            params["after"] = after

        data = get_with_retry(f"{BASE}/v2/products", params)
        if not data or not data.get("success"):
            raise RuntimeError(f"products call failed: {data}")

        batch = data.get("result", [])
        symbols.extend(p["symbol"] for p in batch if p.get("symbol"))
        after = (data.get("meta") or {}).get("after")
        print(f"  fetched {len(symbols)} symbols so far")
        if not after or not batch:
            break
        time.sleep(0.05)
    return symbols


def parse(symbol):
    """C-BTC-102200-310525 -> ('C', 102200, '310525'), or None."""
    parts = symbol.split("-")
    if len(parts) != 4 or parts[1] != "BTC" or parts[0] not in ("C", "P"):
        return None
    try:
        return parts[0], int(parts[2]), parts[3]
    except ValueError:
        return None


# ---------------------------------------------------------------------------

print("Building strike universe...")
all_symbols = [s for s in fetch_all_option_symbols() if parse(s)]
print(f"{len(all_symbols)} BTC option contracts\n")

url = f"{BASE}/v2/history/candles"

for i in range(1, 8):
    start_time = datetime(2025, 5, 18 + i, 9, 0, tzinfo=timezone.utc)
    end_time = start_time + timedelta(days=1)
    start_unix = int(start_time.timestamp())
    end_unix = int(end_time.timestamp())

    expiry_date = (start_time + timedelta(days=3)).strftime("%d%m%y")
    date_str = start_time.strftime("%Y-%m-%d")

    # FIX 2: only request contracts that actually exist for this expiry
    chain = [s for s in all_symbols if parse(s)[2] == expiry_date]
    print(f"{date_str}: expiry {expiry_date}, {len(chain)} contracts listed")

    calls, puts = [], []      # collect then concat once (concat-in-loop is O(n^2))

    for symbol in sorted(chain):
        option_type, strike_price, _ = parse(symbol)

        data = get_with_retry(url, {
            "resolution": "5m",
            "symbol": symbol,
            "start": start_unix,
            "end": end_unix,
        })
        time.sleep(0.05)

        if data is None:
            print(f"  request failed: {symbol}")
            continue

        result = data.get("result", []) or []
        if not result:
            print(f"  no trades in window: {symbol}")
            continue

        df = pd.DataFrame(result)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)   # FIX: was naive
        df = df.sort_values("time").drop_duplicates("time")
        df["symbol"] = symbol
        df["strike_price"] = strike_price
        df["expiry"] = expiry_date
        df["option_type"] = "call" if option_type == "C" else "put"

        (calls if option_type == "C" else puts).append(df)

    if calls:
        out = pd.concat(calls, ignore_index=True)
        out.to_csv(f"calls_{date_str}.csv", index=False)
        print(f"  saved calls_{date_str}.csv: {len(out)} rows, {out.symbol.nunique()} symbols")

    if puts:
        out = pd.concat(puts, ignore_index=True)
        out.to_csv(f"puts_{date_str}.csv", index=False)
        print(f"  saved puts_{date_str}.csv: {len(out)} rows, {out.symbol.nunique()} symbols")