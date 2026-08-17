import requests
import csv

# 1. Fetch the JSON from the API
headers = {
    'Accept': 'application/json'
}

r = requests.get(
    'https://api.india.delta.exchange/v2/history/candles',
    params={
        'resolution': '5m',
        'symbol': 'BTCUSD',
        'start': '1685618835',
        'end':   '1722511635'
    },
    headers=headers
)

data = r.json()

# 2. Make sure the request succeeded and extract the list of candle‐dicts
if not data.get("success", False):
    raise RuntimeError(f"API returned success=False: {data}")

candles = data.get("result", [])
if not isinstance(candles, list):
    raise RuntimeError(f"Unexpected format for 'result': {candles!r}")

# 3. Define the CSV filename and open it for writing
csv_filename = "candles.csv"
with open(csv_filename, mode="w", newline="") as csvfile:
    # 4. Use csv.DictWriter to write each dict as a row
    fieldnames = ["time", "open", "high", "low", "close", "volume"]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    
    # 5. Write header row
    writer.writeheader()
    
    # 6. Write each candle‐dict row
    for candle in candles:
        # If any key is missing, you could supply a default or skip that row.
        row = {
            "time":   candle.get("time", ""),
            "open":   candle.get("open", ""),
            "high":   candle.get("high", ""),
            "low":    candle.get("low", ""),
            "close":  candle.get("close", ""),
            "volume": candle.get("volume", "")
        }
        writer.writerow(row)

print(f"Saved JSON → {csv_filename}")
