"""
utils/getStrikes.py -- symbol parsing and strike selection.

Delta option symbols look like:      C-BTC-102200-230525
The assignment brief writes them as: MARK:C-BTC-70000-20240601

So we accept an optional MARK:/OI: prefix and either a DDMMYY or a YYYYMMDD
expiry. Everything here is pure string/number work -- no I/O, no state --
which makes it trivially unit-testable.
"""

from datetime import datetime

PREFIXES = ("MARK:", "OI:", "FUNDING:")


def stripPrefix(symbol):
    """'MARK:C-BTC-70000-20240601' -> 'C-BTC-70000-20240601'"""
    for p in PREFIXES:
        if symbol.startswith(p):
            return symbol[len(p):]
    return symbol


def getPrefix(symbol):
    for p in PREFIXES:
        if symbol.startswith(p):
            return p
    return ""


def parseSymbol(symbol):
    """
    Return a dict describing an option symbol, or None if it isn't one
    (e.g. a futures/perp symbol like BTCUSD).

    keys: prefix, core, optionType ('call'|'put'), underlying, strike, expiry
    """
    prefix = getPrefix(symbol)
    core = stripPrefix(symbol)
    parts = core.split("-")
    if len(parts) != 4:
        return None
    typeCode, underlying, strikeStr, expiryStr = parts
    if typeCode not in ("C", "P"):
        return None
    try:
        strike = float(strikeStr)
    except ValueError:
        return None

    expiry = None
    for fmt in ("%d%m%y", "%Y%m%d"):
        try:
            expiry = datetime.strptime(expiryStr, fmt).date()
            break
        except ValueError:
            continue

    return {
        "prefix": prefix,
        "core": core,
        "optionType": "call" if typeCode == "C" else "put",
        "underlying": underlying,
        "strike": strike,
        "expiryStr": expiryStr,
        "expiry": expiry,
    }


def isOption(symbol):
    return parseSymbol(symbol) is not None


def getStrikes(symbols, optionType=None, expiry=None):
    """Sorted unique strike list across the given symbols."""
    out = set()
    for s in symbols:
        info = parseSymbol(s)
        if info is None:
            continue
        if optionType and info["optionType"] != optionType:
            continue
        if expiry and info["expiryStr"] != expiry:
            continue
        out.add(info["strike"])
    return sorted(out)


def getClosestStrike(strikes, spot):
    """Nearest strike to spot. Returns None on an empty list."""
    if not strikes:
        return None
    return min(strikes, key=lambda k: abs(k - spot))


def getAtmOptions(symbols, spot, tolerance=0.02, expiry=None, optionTypes=("call", "put")):
    """
    Pick the ATM call and put.

    `symbols` should be the symbols that CURRENTLY HAVE A PRICE -- passing the
    full universe would happily select a strike we have no quote for, and the
    strategy would then sell at a stale or missing price.

    Returns {'call': symbol|None, 'put': symbol|None}. A leg is None when the
    nearest available strike sits further than `tolerance` from spot, which is
    a real condition worth surfacing rather than silently trading anyway.
    """
    chosen = {}
    for optType in optionTypes:
        candidates = []
        for s in symbols:
            info = parseSymbol(s)
            if info is None or info["optionType"] != optType:
                continue
            if expiry and info["expiryStr"] != expiry:
                continue
            candidates.append((abs(info["strike"] - spot), info["strike"], s))

        if not candidates:
            chosen[optType] = None
            continue

        candidates.sort()
        dist, strike, sym = candidates[0]
        chosen[optType] = sym if (dist / spot) <= tolerance else None

    return chosen


def getPairedStrikes(symbols, expiry=None):
    """
    Sorted strikes that have BOTH a call and a put in `symbols`.

    A straddle ladder must be built from paired strikes only. Delta chains are
    routinely asymmetric -- we found expiries with 41 calls against 44 puts --
    so filtering on calls alone would hand back rungs you cannot actually
    trade both legs of.
    """
    calls, puts = {}, {}
    for s in symbols:
        info = parseSymbol(s)
        if info is None:
            continue
        if expiry and info["expiryStr"] != expiry:
            continue
        (calls if info["optionType"] == "call" else puts)[info["strike"]] = s
    return sorted(set(calls) & set(puts)), calls, puts


def getExpiries(symbols):
    """All distinct expiry strings present, sorted by actual date."""
    out = {}
    for s in symbols:
        info = parseSymbol(s)
        if info and info["expiry"]:
            out[info["expiryStr"]] = info["expiry"]
    return [k for k, _ in sorted(out.items(), key=lambda kv: kv[1])]


def getNearestExpiry(symbols, asOfDate):
    """Earliest expiry on/after asOfDate, as the raw expiry string."""
    best = None
    for s in symbols:
        info = parseSymbol(s)
        if info is None or info["expiry"] is None:
            continue
        if info["expiry"] < asOfDate:
            continue
        if best is None or info["expiry"] < best[0]:
            best = (info["expiry"], info["expiryStr"])
    return best[1] if best else None


if __name__ == "__main__":
    # Smoke test both symbol conventions.
    tests = ["MARK:C-BTC-70000-20240601", "C-BTC-102200-230525",
             "P-BTC-101000-230525", "MARK:BTCUSD", "BTCUSD"]
    for t in tests:
        print(f"{t:32s} -> {parseSymbol(t)}")

    universe = ["C-BTC-100000-230525", "C-BTC-102000-230525", "C-BTC-104000-230525",
                "P-BTC-100000-230525", "P-BTC-102000-230525", "P-BTC-104000-230525"]
    print("\nstrikes:", getStrikes(universe))
    print("ATM @ 102450:", getAtmOptions(universe, 102450.0))
    print("ATM @ 150000:", getAtmOptions(universe, 150000.0), "(too far -> None)")
