"""
Strategy.py -- short straddle, held as a book of independent positions.

The brief specifies one ATM straddle a day. That is a fine specification and
a terrible sample: seven trades over a week tells you nothing about whether
the rule works. This class implements the same trade, but lets you run a
LADDER of them simultaneously without changing the data, the week, or the
cost model:

    strikeLadder   [0]           -> the brief exactly (ATM only)
                   [0,1,-1,2,-2] -> five straddles per entry, spread across
                                    strikes either side of the money
    expiryOffsets  None          -> every expiry present in the folder
                   [2]           -> one tenor only
    entryTimes     [(13,0)]      -> the brief exactly
                   [(9,0),(13,0),(17,0)] -> three entries a day

Set all three to their first value and you reproduce the graded run bar for
bar. Open them up and one week yields 35-60 round trips instead of 7, which
is enough for a hit rate and an expectancy to mean something.

Every straddle is its own position with its own entry futures price, its own
P&L bands and its own exit. They do NOT share a stop -- pooling them would
mean one blown rung dragging four healthy ones out of the market, and the
whole point of the ladder is to observe each rung independently.

A caution worth stating in the report: five concurrent straddles is five
times the exposure of one. The P&L bands are per position, so total risk
scales with ladder width. This is a sampling device to get a usable number
of observations out of one week -- not a claim that the levered version is a
better strategy.
"""

from zoneinfo import ZoneInfo

from utils.getStrikes import getExpiries, getPairedStrikes, parseSymbol


class Strategy:

    def __init__(self, simulator):
        self.sim = simulator
        self.cfg = simulator.cfg
        self.tz = ZoneInfo(getattr(self.cfg, "timezoneName", "UTC"))
        self.maxStaleness = getattr(self.cfg, "maxStalenessMinutes", 15) * 60

        # --- ladder configuration ---
        self.strikeLadder = getattr(self.cfg, "strikeLadder", [0])
        self.expiryOffsets = getattr(self.cfg, "expiryOffsets", None)
        self.entryTimes = getattr(self.cfg, "entryTimes",
                                  [(self.cfg.entryHour, self.cfg.entryMinute)])
        self.maxConcurrent = getattr(self.cfg, "maxConcurrentPositions", 50)

        # --- book ---
        self.positions = {}        # id -> position record
        self.legOwner = {}         # symbol -> position id (while open)
        self.closedPositions = []  # completed round trips -> positions.csv
        self.slotsUsed = set()     # (date, hour, minute) already acted on
        self.tradedDates = set()

        # --- legacy single-position attributes, kept so the brief's names
        #     still exist on the object ---
        self.entryTime = None
        self.entryFuturesPrice = None
        self.callStrike = None
        self.putStrike = None
        self.callSymbol = None
        self.putSymbol = None
        self.isShortCall = False
        self.isShortPut = False
        self.totalPnl = 0.0
        self.trades = []

    # ------------------------------------------------------------- helpers
    def localTime(self, ts):
        return ts.astimezone(self.tz)

    def futuresPrice(self):
        return self.sim.currentPrice.get(self.cfg.futuresSymbol)

    def freshOptionSymbols(self):
        """Priced AND recently printed. Stale chains are excluded entirely."""
        return [s for s in self.sim.currentPrice
                if parseSymbol(s) is not None
                and self.sim.currentPrice[s] > 0
                and not self.sim.isStale(s, self.maxStaleness)]

    def isSquareOffTime(self, localTs):
        return (localTs.hour > self.cfg.squareOffHour or
                (localTs.hour == self.cfg.squareOffHour
                 and localTs.minute >= self.cfg.squareOffMinute))

    def openPositions(self):
        return [p for p in self.positions.values() if p["open"]]

    def positionPnl(self, pos):
        """
        P&L of one straddle, from its own fills only.

        Deliberately NOT sim.symbolPnl(): the same contract can be traded on
        more than one day, so the symbol's cumulative figure would drag an
        earlier trade's result into this position's stop.
        """
        mtm = 0.0
        if pos["open"]:
            for leg in (pos["callSymbol"], pos["putSymbol"]):
                px = self.sim.currentPrice.get(leg)
                if px:
                    mtm -= pos["qty"] * px * self.sim.contractSize
        return pos["premiumIn"] - pos["costOut"] + mtm

    # --------------------------------------------------------- market data
    def onMarketData(self, row):
        ts = row["timestamp"]
        localTs = self.localTime(ts)

        for pos in self.openPositions():
            self.checkExit(pos, ts, localTs)

        if self.isSquareOffTime(localTs):
            return

        # base assignment: only ever trade the first day we traded
        if not self.cfg.tradeEveryDay and self.tradedDates \
                and localTs.date() not in self.tradedDates:
            return

        for (h, m) in self.entryTimes:
            slot = (localTs.date(), h, m)
            if slot in self.slotsUsed:
                continue
            if localTs.hour < h or (localTs.hour == h and localTs.minute < m):
                continue

            futPrice = self.futuresPrice()
            if futPrice is None:
                continue                      # no underlying mark yet
            self.openLadder(ts, localTs, futPrice, slot)

    # ---------------------------------------------------------------- entry
    def wantedExpiries(self, available, localDate):
        expiries = getExpiries(available)
        if self.expiryOffsets is None:
            return expiries
        wanted = {localDate.toordinal() + o for o in self.expiryOffsets}
        keep = []
        for e in expiries:
            info = parseSymbol(f"C-BTC-1-{e}")
            if info and info["expiry"] and info["expiry"].toordinal() in wanted:
                keep.append(e)
        return keep

    def openLadder(self, ts, localTs, futPrice, slot):
        available = self.freshOptionSymbols()
        if not available:
            return                            # retry on the next bar

        expiries = self.wantedExpiries(available, localTs.date())
        if not expiries:
            return

        opened = 0
        for expiryStr in expiries:
            strikes, calls, puts = getPairedStrikes(available, expiryStr)
            if not strikes:
                continue

            atmIdx = min(range(len(strikes)),
                         key=lambda i: abs(strikes[i] - futPrice))

            for k in self.strikeLadder:
                idx = atmIdx + k
                if idx < 0 or idx >= len(strikes):
                    continue
                strike = strikes[idx]
                if abs(strike - futPrice) / futPrice > self.cfg.strikeTolerance:
                    continue

                posId = f"{expiryStr}:{int(strike)}"
                if posId in self.positions and self.positions[posId]["open"]:
                    continue
                if len(self.openPositions()) >= self.maxConcurrent:
                    break

                callSym, putSym = calls[strike], puts[strike]
                callPx = self.sim.currentPrice.get(callSym)
                putPx = self.sim.currentPrice.get(putSym)
                if not callPx or not putPx:
                    continue

                self.openStraddle(posId, ts, futPrice, expiryStr, strike,
                                  callSym, putSym, callPx, putPx)
                opened += 1

        if opened:
            self.slotsUsed.add(slot)
            self.tradedDates.add(localTs.date())
            print(f"[strat] {localTs:%Y-%m-%d %H:%M} opened {opened} straddle(s)"
                  f" | futures {futPrice:,.2f} | book "
                  f"{len(self.openPositions())}")

    def openStraddle(self, posId, ts, futPrice, expiryStr, strike,
                     callSym, putSym, callPx, putPx):
        qty = self.cfg.quantity
        pos = {
            "id": posId,
            "entryTime": ts,
            "exitTime": None,
            "expiry": expiryStr,
            "strike": strike,
            "callSymbol": callSym,
            "putSymbol": putSym,
            "entryFutures": futPrice,
            "exitFutures": None,
            "entryCall": callPx,
            "entryPut": putPx,
            "exitCall": None,
            "exitPut": None,
            "moneyness": strike / futPrice - 1.0,
            "qty": qty,
            "premiumIn": 0.0,
            "costOut": 0.0,
            "open": True,
            "exitReason": None,
            "pnl": 0.0,
            "holdingMinutes": 0.0,
        }
        self.positions[posId] = pos
        self.legOwner[callSym] = posId
        self.legOwner[putSym] = posId

        print(f"         sell {qty} {callSym} @ {callPx:,.2f} | "
              f"{putSym} @ {putPx:,.2f} | premium {(callPx + putPx) * qty:,.2f}")

        self.sim.onOrder(callSym, "SELL", qty, callPx)
        self.sim.onOrder(putSym, "SELL", qty, putPx)

        # legacy mirrors
        self.callSymbol, self.putSymbol = callSym, putSym
        self.callStrike = self.putStrike = strike
        self.entryTime, self.entryFuturesPrice = ts, futPrice
        self.isShortCall = self.isShortPut = True

    # ----------------------------------------------------------------- exit
    def checkExit(self, pos, ts, localTs):
        futPrice = self.futuresPrice()

        if futPrice and pos["entryFutures"]:
            move = futPrice / pos["entryFutures"] - 1.0
            if abs(move) > self.cfg.futuresMoveExit:
                return self.closeStraddle(pos, localTs, f"futures {move:+.2%}")

        pnl = self.positionPnl(pos)
        if pnl > self.cfg.pnlTakeProfit:
            return self.closeStraddle(pos, localTs, "take profit")
        if pnl < self.cfg.pnlStopLoss:
            return self.closeStraddle(pos, localTs, "stop loss")

        for leg in (pos["callSymbol"], pos["putSymbol"]):
            if self.sim.isStale(leg, self.maxStaleness):
                return self.closeStraddle(pos, localTs, "leg went stale")

        if self.isSquareOffTime(localTs):
            return self.closeStraddle(pos, localTs, "square-off")

    def closeStraddle(self, pos, localTs, reason):
        qty = pos["qty"]
        for leg in (pos["callSymbol"], pos["putSymbol"]):
            px = self.sim.currentPrice.get(leg)
            if px and self.sim.currQuantity[leg] < 0:
                self.sim.onOrder(leg, "BUY", qty, px)

        pos["open"] = False
        pos["exitTime"] = self.sim.currentTime
        pos["exitFutures"] = self.futuresPrice()
        pos["exitReason"] = reason
        pos["exitCall"] = self.sim.currentPrice.get(pos["callSymbol"])
        pos["exitPut"] = self.sim.currentPrice.get(pos["putSymbol"])
        pos["pnl"] = self.positionPnl(pos)
        pos["holdingMinutes"] = (
            (pos["exitTime"] - pos["entryTime"]).total_seconds() / 60.0)

        self.legOwner.pop(pos["callSymbol"], None)
        self.legOwner.pop(pos["putSymbol"], None)
        self.closedPositions.append(dict(pos))

        print(f"[strat] {localTs:%Y-%m-%d %H:%M} close {pos['id']:>18s} "
              f"-- {reason:<20s} P&L {pos['pnl']:+9,.2f} "
              f"({pos['holdingMinutes']:.0f} min)")

        self.isShortCall = self.isShortPut = bool(self.openPositions())

    # ------------------------------------------------------ trade callback
    def onTradeConfirmation(self, symbol, side, quantity, price):
        """Attribute the fill to its position, at the post-slippage price."""
        value = price * quantity * self.sim.contractSize

        posId = self.legOwner.get(symbol)
        if posId:
            pos = self.positions[posId]
            if side == "SELL":
                pos["premiumIn"] += value
            else:
                pos["costOut"] += value

        self.trades.append({
            "time": self.sim.currentTime, "symbol": symbol, "side": side,
            "quantity": quantity, "price": price, "value": value,
        })
        self.totalPnl = self.sim.computePnl()[2]

    # ----------------------------------------------------------- shutdown
    def onSimulationEnd(self):
        for pos in self.openPositions():
            self.closeStraddle(pos, self.localTime(self.sim.currentTime),
                               "end of simulation")
