"""
config.py -- every user-tunable setting lives here.

Nothing in Simulator.py, Strategy.py or printStats.py should contain a
hardcoded date, symbol, threshold or file path. If you want to change what
the simulation does, change it here.
"""

# ----------------------------------------------------------------- data

# Inclusive date range. Folder names under dataDir must match this format.
simStartDate = "20250519"
simEndDate = "20250525"

dataDir = "data"

# The futures/perpetual leg. This is the instrument the strategy uses to
# decide "where is the underlying". On Delta India the BTC perp is BTCUSD;
# the assignment brief writes BTCUSDT. Set whichever your files use.
futuresSymbol = "MARK:BTCUSD"

# Explicit symbol list. Leave empty and set autoDiscoverSymbols = True to
# load every CSV found in each date folder instead.
symbols = []
autoDiscoverSymbols = True

# Column names inside each CSV.
timeColumn = "time"        # unix seconds OR an ISO-8601 string
priceColumn = "close"      # which field is "the price" for this bar

# --------------------------------------------------------- execution model

# The brief's model: a flat 1bp. Keep for the graded run.
slippage = 0.0001          # epsilon: buy at p*(1+e), sell at p*(1-e)

# --- realistic cost model (set useRealisticCosts = True to enable) ---------
# A flat 1bp is roughly 100x too kind for options. Delta ATM BTC options quote
# a bid-ask of order 1-3% OF PREMIUM, and far more on the wings. You cross half
# of it on entry and half on exit. This is the single largest gap between the
# graded model and a live P&L, and it is large enough to flip the sign of the
# result -- which is exactly why it is worth measuring.
useRealisticCosts = False

spreadPctOfPremium = 0.02      # full quoted spread as a fraction of premium
minHalfSpreadAbs = 0.5         # absolute floor, in quote currency (tick-ish)
wingSpreadMultiplier = 2.0     # spread widens this much per 1.0 of |log(K/S)|

# Delta charges options taker fees on the UNDERLYING notional, capped as a
# share of the premium. Check the current schedule and set these accordingly.
commissionOnNotional = 0.0003  # fraction of (spot x qty)
commissionPremiumCap = 0.10    # never more than this share of premium

# Fill at the NEXT print of that symbol rather than the bar being observed.
# Removes the look-ahead baked into acting on a close you just saw.
executeOnNextBar = False

# A symbol whose last print is older than this is treated as having no price
# at all: it cannot be selected for entry, and if a leg we already hold goes
# quiet for this long the position is closed. Guards against trading an
# expiry that has stopped quoting.
maxStalenessMinutes = 15

# Delta BTC options have a contract value of 0.001 BTC. Set to 1.0 to treat
# `quantity` as plain units (what the brief implies); set to 0.001 to model
# real Delta lot sizing.
contractSize = 1.0

# Notional capital base. Only used to turn PnL into returns for Sharpe/VaR --
# it does not gate position sizing.
initialCapital = 100000.0

# ------------------------------------------------------------- strategy

# Timestamps in Delta data are UTC. The brief says "1 PM"; for an Indian
# exchange that most naturally means 1 PM IST = 07:30 UTC.
timezoneName = "Asia/Kolkata"
entryHour = 13
entryMinute = 0

quantity = 0.1             # sold on BOTH legs -> short 0.1 straddle
strikeTolerance = 0.02     # strike must sit within 2% of the futures price

futuresMoveExit = 0.01     # exit if |futures / entryFutures - 1| > 1%
pnlTakeProfit = 500.0      # exit if cumulative PnL > +500
pnlStopLoss = -500.0       # exit if cumulative PnL < -500

# Base assignment: enter once, on day 1 only.
# Bonus (multi-day): set True to re-enter at 1 PM every day.
tradeEveryDay = True

# --- ladder: more observations from the SAME week ------------------------
# The brief is strikeLadder=[0], expiryOffsets=[2], entryTimes=[(13,0)] --
# one ATM straddle a day, 7 round trips over the week. Widening any of these
# multiplies the sample without touching the data, the dates or the cost model.
#
#   strikeLadder  offsets in RUNGS (not dollars) from the ATM strike, taken
#                 from the strikes actually listed. [0,1,-1,2,-2] trades five
#                 straddles per entry: ATM and two rungs either side.
#   expiryOffsets days-to-expiry to trade. None = every expiry in the folder.
#   entryTimes    local (hour, minute) slots to enter at.
#
# NOTE: five concurrent straddles is five times the exposure of one. The P&L
# bands are per position, so total risk scales with ladder width. Treat this
# as a sampling device, and say so in the report.
strikeLadder = [0, 1, -1, 2, -2]
# None = trade whatever expiries the folder contains. Safer than hardcoding a
# number, which silently trades nothing if your fetch used a different --dte.
expiryOffsets = None
entryTimes = [(9, 0), (13, 0), (17, 0)]
maxConcurrentPositions = 50

# --- more observations per day (beyond the brief) --------------------------
# The brief fires one straddle a day. After a 1% stop that leaves the book flat
# for hours. Allowing re-entry multiplies the sample without changing the
# strategy's logic -- state this as a deviation if you use it.
maxTradesPerDay = 1            # raise to 3-4 for a denser sample
reentryCooldownMinutes = 60    # wait this long after an exit before re-arming

# Square off any open position at this local time, and unconditionally at the
# end of the simulation. Prevents reporting mark-to-market PnL on a contract
# that has already expired.
squareOffHour = 23
squareOffMinute = 30

# ------------------------------------------------------------- output

outputDir = "output_dense"
pnlCsvName = "pnl_timeseries.csv"
tradesCsvName = "trades.csv"
verbose = False             # per-bar PnL prints; noisy, off for long runs
