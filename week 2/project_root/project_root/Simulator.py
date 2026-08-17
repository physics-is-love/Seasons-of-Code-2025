"""
Simulator.py -- discrete-time, event-driven trading simulator.

Four engines, in the order the brief specifies:

  readData()        load + merge + sort every symbol's bars into one tape
  startSimulation() walk the tape, publish each bar to the strategy
  onOrder()         fill orders with slippage, maintain the position book
  printPnl()        mark the book to market

Design notes worth defending in the report:

* The simulator owns ALL state that touches money. The strategy may read
  prices and place orders; it never mutates quantities or values. One writer
  for the book means the PnL can only be wrong in one place.

* Bars are replayed in (timestamp, symbol) order. Sorting on timestamp alone
  leaves ties between symbols resolved by whatever order pandas happened to
  concatenate them in -- the run would not be reproducible. The secondary
  key fixes that.

* Fills happen at the price of the bar being published. That is a mild
  look-ahead: in live trading you observe a bar's close and can only act
  after it. Slippage is the stand-in for that cost. Set executeOnNextBar
  in config to trade the following print instead -- more honest, slightly
  more code, and it is the first thing I would tighten before trusting
  these numbers with real size.
"""

import glob
import importlib.util
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

from Strategy import Strategy
from utils.getStrikes import parseSymbol


def loadConfig(configFilePath=None):
    """Import config as a module, either by path or from the working dir."""
    if configFilePath is None:
        import config
        return config
    spec = importlib.util.spec_from_file_location("simconfig", configFilePath)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


class Simulator:

    # ------------------------------------------------------------------ init
    def __init__(self, configFilePath=None, autoRun=True):
        self.cfg = loadConfig(configFilePath)

        self.startDate = datetime.strptime(self.cfg.simStartDate, "%Y%m%d").date()
        self.endDate = datetime.strptime(self.cfg.simEndDate, "%Y%m%d").date()
        self.symbols = list(getattr(self.cfg, "symbols", []) or [])

        self.df = pd.DataFrame()

        # --- the book. Only onOrder() writes to these. ---
        self.currentPrice = {}                  # symbol -> latest traded/mark price
        self.lastUpdate = {}                    # symbol -> when that price arrived
        self.currQuantity = defaultdict(float)  # symbol -> net qty (+long, -short)
        self.buyValue = defaultdict(float)      # symbol -> cumulative cash paid
        self.sellValue = defaultdict(float)     # symbol -> cumulative cash received

        self.slippage = getattr(self.cfg, "slippage", 0.0001)
        self.contractSize = getattr(self.cfg, "contractSize", 1.0)
        self.realistic = getattr(self.cfg, "useRealisticCosts", False)
        self.nextBar = getattr(self.cfg, "executeOnNextBar", False)
        self.pendingOrders = []
        self.totalCommission = 0.0

        self.currentTime = None
        self.pnlHistory = []   # [{time, realised, unrealised, total}, ...]
        self.tradeLog = []     # every fill

        self.strategy = Strategy(self)

        if autoRun:
            self.readData()
            self.startSimulation()

    # --------------------------------------------------------- 1. DATA LOADER
    def dateRange(self):
        d, out = self.startDate, []
        while d <= self.endDate:
            out.append(d)
            d += timedelta(days=1)
        return out

    def _resolvePath(self, folder, symbol):
        """
        Locate the CSV for a symbol.

        Windows forbids ':' in filenames, so a file written as
        MARK:BTCUSD.csv on Linux often lands as MARK_BTCUSD.csv on Windows.
        Try every spelling rather than making the user rename things.
        """
        for name in (f"{symbol}.csv",
                     f"{symbol.replace(':', '_')}.csv",
                     f"{symbol.replace(':', '')}.csv"):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return path
        return None

    def _symbolsInFolder(self, folder):
        out = []
        for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            stem = os.path.splitext(os.path.basename(path))[0]
            # Undo the Windows-safe rename so symbols stay canonical in memory.
            for pref in ("MARK_", "OI_", "FUNDING_"):
                if stem.startswith(pref):
                    stem = pref[:-1] + ":" + stem[len(pref):]
                    break
            out.append(stem)
        return out

    def _normaliseFrame(self, df):
        """Coerce the time column to tz-aware UTC and validate the price column."""
        tcol, pcol = self.cfg.timeColumn, self.cfg.priceColumn
        if tcol not in df.columns:
            raise KeyError(f"time column '{tcol}' not in {list(df.columns)}")
        if pcol not in df.columns:
            raise KeyError(f"price column '{pcol}' not in {list(df.columns)}")

        s = df[tcol]
        if pd.api.types.is_numeric_dtype(s):
            # Delta returns unix SECONDS. Guard against millisecond feeds.
            unit = "ms" if s.dropna().iloc[0] > 1e11 else "s"
            df["timestamp"] = pd.to_datetime(s, unit=unit, utc=True)
        else:
            df["timestamp"] = pd.to_datetime(s, utc=True)

        df = df.dropna(subset=["timestamp", pcol])
        return df[df[pcol] > 0]

    def readData(self):
        frames, missing = [], []

        for d in self.dateRange():
            folder = os.path.join(self.cfg.dataDir, d.strftime("%Y%m%d"))
            if not os.path.isdir(folder):
                missing.append(folder)
                continue

            wanted = self.symbols
            if not wanted or getattr(self.cfg, "autoDiscoverSymbols", False):
                wanted = self._symbolsInFolder(folder)

            for sym in wanted:
                path = self._resolvePath(folder, sym)
                if path is None:
                    missing.append(os.path.join(folder, sym + ".csv"))
                    continue
                raw = pd.read_csv(path)
                if raw.empty:
                    continue
                frame = self._normaliseFrame(raw)
                if frame.empty:
                    continue
                frame["Symbol"] = sym          # required by the brief
                frames.append(frame)

        if not frames:
            raise RuntimeError(
                f"No data loaded. Looked under '{self.cfg.dataDir}' for dates "
                f"{self.cfg.simStartDate}..{self.cfg.simEndDate}. "
                f"Missing: {missing[:5]}")

        self.df = pd.concat(frames, ignore_index=True)
        # mergesort = stable, so identical (time, symbol) keys keep file order.
        self.df = self.df.sort_values(["timestamp", "Symbol"],
                                      kind="mergesort").reset_index(drop=True)

        self.allSymbols = sorted(self.df.Symbol.unique())
        self.optionSymbols = [s for s in self.allSymbols if parseSymbol(s)]

        print(f"[data] {len(self.df):,} bars | {len(self.allSymbols)} symbols "
              f"({len(self.optionSymbols)} options) | "
              f"{self.df.timestamp.min()} -> {self.df.timestamp.max()}")
        if missing:
            print(f"[data] {len(missing)} file(s) not found, e.g. {missing[0]}")

    # --------------------------------------------------------- 2. EVENT ENGINE
    def startSimulation(self):
        if self.df.empty:
            raise RuntimeError("readData() produced nothing to simulate")

        # to_dict('records') so the strategy can do row['time'] as the brief
        # specifies, without paying pandas Series construction on every bar.
        records = self.df.to_dict("records")
        verbose = getattr(self.cfg, "verbose", False)

        # Bars are published in SNAPSHOTS: every row sharing a timestamp has its
        # price applied BEFORE the strategy is called on any of them.
        #
        # Publishing row-by-row instead looks harmless but is not. Within one
        # timestamp the tape is ordered by symbol, so 'C-BTC-...' rows land
        # before 'P-BTC-...' rows. A strategy called on the first row of a
        # timestamp sees the calls of that instant and the puts of the previous
        # one -- and on the very bar a chain starts printing, it sees calls with
        # no puts at all. That is exactly the 'put=None' entry-skip: not a gap
        # in the data, an artefact of the event loop.
        snapshots, current, stamp = [], [], None
        for row in records:
            if row["timestamp"] != stamp:
                if current:
                    snapshots.append((stamp, current))
                stamp, current = row["timestamp"], []
            current.append(row)
        if current:
            snapshots.append((stamp, current))

        i = 0
        for stamp, rows in snapshots:
            self.currentTime = stamp

            # phase 1 -- apply every price for this instant
            for row in rows:
                self.currentPrice[row["Symbol"]] = row[self.cfg.priceColumn]
                self.lastUpdate[row["Symbol"]] = stamp

            # phase 2a -- fill anything queued on the previous snapshot
            self.flushPendingOrders()

            # phase 2b -- now publish to the strategy, full snapshot visible
            for row in rows:
                self.strategy.onMarketData(row)

            realised, unrealised, total = self.computePnl()
            self.pnlHistory.append({
                "timestamp": stamp,
                "realisedPnl": realised,
                "unrealisedPnl": unrealised,
                "totalPnl": total,
            })
            i += 1
            if verbose and i % 100 == 0:
                self.printPnl()

        # Never end holding a position we cannot mark -- force a flat book.
        if hasattr(self.strategy, "onSimulationEnd"):
            self.strategy.onSimulationEnd()
            realised, unrealised, total = self.computePnl()
            self.pnlHistory.append({
                "timestamp": self.currentTime,
                "realisedPnl": realised,
                "unrealisedPnl": unrealised,
                "totalPnl": total,
            })

        print(f"[sim ] complete | {len(self.tradeLog)} fills")
        self.printPnl()
        self.saveResults()

    # ----------------------------------------------------- 3. EXECUTION ENGINE
    def halfSpread(self, symbol, price):
        """
        Half the quoted bid-ask, in price units. You cross this on every fill.

        Modelled proportionally to premium rather than to the underlying,
        because that is how option markets actually quote: a 5-dollar wing
        option can show a 1-dollar spread (20%) while a 2000-dollar ATM shows
        20 (1%). The wing multiplier widens it with |log(K/S)|.
        """
        if not self.realistic:
            return price * self.slippage

        pct = getattr(self.cfg, "spreadPctOfPremium", 0.02)
        info = parseSymbol(symbol)
        spot = self.currentPrice.get(self.cfg.futuresSymbol)
        if info and spot:
            moneyness = abs(math.log(info["strike"] / spot))
            pct *= 1.0 + getattr(self.cfg, "wingSpreadMultiplier", 2.0) * moneyness

        return max(price * pct / 2.0,
                   getattr(self.cfg, "minHalfSpreadAbs", 0.0))

    def commission(self, symbol, price, quantity):
        """Fee on underlying notional, capped as a share of premium."""
        if not self.realistic:
            return 0.0
        rate = getattr(self.cfg, "commissionOnNotional", 0.0)
        cap = getattr(self.cfg, "commissionPremiumCap", 1.0)
        spot = self.currentPrice.get(self.cfg.futuresSymbol)
        notionalFee = rate * spot * quantity * self.contractSize if spot else 0.0
        premiumCap = cap * price * quantity * self.contractSize
        return min(notionalFee, premiumCap) if notionalFee else premiumCap * 0.0

    def flushPendingOrders(self):
        """Fill queued orders at the fresh price for their symbol."""
        if not self.pendingOrders:
            return
        still = []
        for o in self.pendingOrders:
            px = self.currentPrice.get(o["symbol"])
            if px and self.lastUpdate.get(o["symbol"]) == self.currentTime:
                self._fill(o["symbol"], o["side"], o["quantity"], px)
            else:
                still.append(o)
        self.pendingOrders = still

    def onOrder(self, symbol, side, quantity, price):
        """
        Fill an order. Called by the strategy; never by the simulator itself.

        side: 'BUY' or 'SELL'. quantity is always positive.
        """
        side = side.upper()
        if side not in ("BUY", "SELL"):
            raise ValueError(f"side must be BUY or SELL, got {side!r}")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")
        if price is None or price <= 0:
            print(f"[exec] rejected {side} {symbol}: no valid price ({price})")
            return None

        if self.nextBar:
            # Queue it. Acting on the close you are currently observing is a
            # look-ahead; a live system can only trade the NEXT print.
            self.pendingOrders.append(
                {"symbol": symbol, "side": side, "quantity": quantity})
            return None

        return self._fill(symbol, side, quantity, price)

    def _fill(self, symbol, side, quantity, price):
        # You always cross the spread against yourself.
        half = self.halfSpread(symbol, price)
        tradePrice = price + half if side == "BUY" else max(price - half, 0.01)

        fee = self.commission(symbol, tradePrice, quantity)
        self.totalCommission += fee

        tradeValue = tradePrice * quantity * self.contractSize

        # Fees are cash out regardless of direction: add to buyValue on a buy,
        # subtract from sellValue on a sell, so P&L nets them automatically.
        if side == "BUY":
            self.currQuantity[symbol] += quantity
            self.buyValue[symbol] += tradeValue + fee
        else:
            self.currQuantity[symbol] -= quantity
            self.sellValue[symbol] += tradeValue - fee

        fill = {
            "timestamp": self.currentTime,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "requestedPrice": price,
            "tradePrice": tradePrice,
            "slippageCost": abs(tradePrice - price) * quantity * self.contractSize,
            "commission": fee,
            "tradeValue": tradeValue,
            "netQuantityAfter": self.currQuantity[symbol],
        }
        self.tradeLog.append(fill)

        # Tell the strategy the price it ACTUALLY got, not the one it asked for.
        self.strategy.onTradeConfirmation(symbol, side, quantity, tradePrice)
        return fill

    # ---------------------------------------------------------- 4. P&L ENGINE
    def computePnl(self):
        """
        Per symbol:  PnL = sellValue - buyValue + (netQuantity x currentPrice)

        Short 0.1 at 500, now marked 400:
            sell 50, buy 0, qty -0.1, mark -40  ->  +10. Correct.
        """
        realised = 0.0
        unrealised = 0.0
        for symbol in set(self.buyValue) | set(self.sellValue) | set(self.currQuantity):
            realised += self.sellValue[symbol] - self.buyValue[symbol]
            qty = self.currQuantity[symbol]
            if qty:
                mark = self.currentPrice.get(symbol)
                if mark is not None:
                    unrealised += qty * mark * self.contractSize
        return realised, unrealised, realised + unrealised

    def symbolPnl(self, symbol):
        """P&L attributable to one symbol, realised plus mark-to-market."""
        realised = self.sellValue[symbol] - self.buyValue[symbol]
        qty = self.currQuantity[symbol]
        mark = self.currentPrice.get(symbol)
        unrealised = qty * mark * self.contractSize if (qty and mark) else 0.0
        return realised + unrealised

    def printPnl(self):
        realised, unrealised, total = self.computePnl()
        stamp = self.currentTime.strftime("%Y-%m-%d %H:%M") if self.currentTime else "n/a"
        print(f"[pnl ] {stamp}  realised {realised:>12,.2f}  "
              f"unrealised {unrealised:>12,.2f}  total {total:>12,.2f}")
        return total

    def isStale(self, symbol, maxAgeSeconds):
        """
        True if `symbol` has not printed within maxAgeSeconds of the current bar.

        A simulator must never trade or mark off a price that stopped updating.
        Delta lists each daily expiry only 3 days before it settles, so at any
        given moment the tape carries chains that have already stopped printing
        -- selling into one of those means your entry and exit read the SAME
        frozen number and the P&L collapses to pure slippage.
        """
        last = self.lastUpdate.get(symbol)
        if last is None or self.currentTime is None:
            return True
        return (self.currentTime - last).total_seconds() > maxAgeSeconds

    def getOpenPositions(self):
        return {s: q for s, q in self.currQuantity.items() if abs(q) > 1e-12}

    # ------------------------------------------------------------------ output
    def saveResults(self):
        outDir = getattr(self.cfg, "outputDir", "output")
        os.makedirs(outDir, exist_ok=True)

        pnl = pd.DataFrame(self.pnlHistory)
        if not pnl.empty:
            # Many symbols share a timestamp; keep the last mark per instant.
            pnl = pnl.groupby("timestamp", as_index=False).last()
            pnl.to_csv(os.path.join(outDir, self.cfg.pnlCsvName), index=False)
            print(f"[out ] {os.path.join(outDir, self.cfg.pnlCsvName)} "
                  f"({len(pnl):,} rows)")

        cols = ["timestamp", "symbol", "side", "quantity", "requestedPrice",
                "tradePrice", "slippageCost", "commission", "tradeValue",
                "netQuantityAfter"]
        trades = pd.DataFrame(self.tradeLog, columns=cols)
        # Written unconditionally. Skipping the write on an empty run leaves the
        # previous run's blotter on disk, and printStats would report ITS fills
        # against THIS run's P&L.
        trades.to_csv(os.path.join(outDir, self.cfg.tradesCsvName), index=False)

        # One row per completed round trip -- this is the file that makes
        # trade-level statistics (win rate, expectancy, holding time) possible.
        closed = getattr(self.strategy, "closedPositions", [])
        if closed:
            pos = pd.DataFrame(closed)
            pos.to_csv(os.path.join(outDir, "positions.csv"), index=False)
            wins = (pos.pnl > 0).sum()
            print(f"[out ] {os.path.join(outDir, 'positions.csv')} "
                  f"({len(pos)} round trips, {wins} winners, "
                  f"{wins / len(pos):.0%} hit rate)")
        slip = trades.slippageCost.sum() if not trades.empty else 0.0
        print(f"[out ] {os.path.join(outDir, self.cfg.tradesCsvName)} "
              f"({len(trades)} fills, {slip:,.2f} paid in slippage)")
        if trades.empty:
            print("[warn] zero fills -- the strategy never found a tradable "
                  "straddle. Check entry time vs when your chain starts printing.")


if __name__ == "__main__":
    import sys
    cfgPath = sys.argv[1] if len(sys.argv) > 1 else None
    Simulator(cfgPath)
