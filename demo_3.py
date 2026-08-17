import requests
import datetime

# 1. Fetch all products (no auth needed). 
#    You can pass query params to limit to OPTION type if you want,
#    but you can also filter client-side.
r = requests.get(
    "https://api.india.delta.exchange/v2/products",
    params={
        # If you only want options, you can specify:
        "instrument_type": "OPTION"
        # (This is optional—if you omit it, you'll get EVERY instrument,
        # so you’d then need to filter manually by instrument_type == 'OPTION'.)
    },
    headers={"Accept": "application/json"}
)
products = r.json()["result"]

# 2. Convert the target expiry date (2025-01-03) to Unix seconds (UTC):
target_dt = datetime.datetime(2025, 1, 3, 0, 0, tzinfo=datetime.timezone.utc)
target_expiry_ts = int(target_dt.timestamp())
# NOTE: Delta’s product objects usually encode expiry as midnight UTC of that date.
#       If you inspect one option, you'll see "expiry_timestamp": 1735987200 for 2025-01-03.

# 3. Filter the list for:
#    a) instrument_type == "OPTION"
#    b) underlying == "BTCUSD" (or however they name that family)
#    c) option_type == "CALL"
#    d) expiry_timestamp == target_expiry_ts
matches = []
for p in products:
    # a) is it an option?
    if p["instrument_type"] != "OPTION":
        continue
    
    # b) does it belong to BTC? (Delta usually sets "underlying" or "instrument": "BTCUSD")
    #    Sometimes the field is p["instrument"], sometimes p["underlying"], or p["contract_name"].
    #    To be safe, check both if they exist.
    underlying = p.get("instrument") or p.get("underlying") or p.get("base_currency") or ""
    if "BTC" not in underlying.upper():
        continue
    
    # c) only calls
    if p.get("option_type", "").upper() != "CALL":
        continue
    
    # d) expiry matches exactly 2025-01-03 midnight UTC
    if p.get("expiry_timestamp") != target_expiry_ts:
        continue
    
    # If we reach here, p is a BTC CALL option expiring Jan 3, 2025.
    matches.append({
        "symbol":       p["symbol"],         # e.g. "C-BTC-66000-030125"
        "strike_price": p["strike_price"],   # e.g. 66000
        "expiry_ts":    p["expiry_timestamp"]
    })

# 4. Print out all found strikes & symbols
if not matches:
    print("No BTC CALL options expiring 2025-01-03 found in the product list.")
else:
    print("Found these BTC call options (expiry=2025-01-03):")
    for m in matches:
        # Show human-readable expiry, symbol, and strike
        dt = datetime.datetime.utcfromtimestamp(m["expiry_ts"])
        print(f"  • Symbol: {m['symbol']}, Strike: {m['strike_price']} (Expiry: {dt.date()})")
