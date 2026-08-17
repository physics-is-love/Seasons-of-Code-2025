# Strategy.py
# Implements a straddle-selling strategy with refined state tracking and expiry validation

from datetime import datetime, time as dt_time

class Strategy:
    def __init__(self, simulator):
        """
        Initialize strategy state and references.
        """
        self.simulator = simulator
        # Record simulation start date
        self.start_date = simulator.startDate.date()

        # Entry tracking
        self.entry_time = None
        self.entry_price = None  # futures price at entry

        # Symbols and leg state
        self.call_symbol = None
        self.put_symbol = None
        self.call_open = False
        self.put_open = False
        self.position_open = False

        # Fixed trade size
        self.quantity = 0.1

        # PnL tracking
        self.total_pnl = 0.0
        self.trades = []  # list of trade records

    def onMarketData(self, row):
        """
        Called on each market event. At 1 PM on Day 1, sell straddle.
        Monitor exit conditions and close positions.
        """
        # Use 'time' field per spec, fallback to 'timestamp'
        ts = row.get('time', row.get('timestamp'))
        if not isinstance(ts, datetime):
            ts = pd.to_datetime(ts)
        symbol = row['Symbol']
        price = row.get('close', row.get('last', None))
        if price is None:
            return

        # Entry: 1 PM exactly on Day 1
        if not self.position_open:
            if ts.date() == self.start_date and ts.time().hour == 13:
                # Only trigger on the futures contract (no '-' in symbol)
                if '-' not in symbol:
                    self.entry_time = ts
                    self.entry_price = price

                    # Strike and expiry selection
                    calls, puts = [], []
                    for sym in self.simulator.symbols:
                        parts = sym.split('-')
                        if len(parts) == 4:
                            opt_type, underlying, strike_str, exp_str = parts
                            # Validate same underlying and expiry matching start_date
                            try:
                                expiry = datetime.strptime(exp_str, "%d%m%y").date()
                            except ValueError:
                                continue
                            if underlying != symbol or expiry != self.start_date:
                                continue
                            strike = float(strike_str)
                            rel_diff = abs(strike - self.entry_price) / self.entry_price
                            if rel_diff <= 0.02:
                                if opt_type == 'C':
                                    calls.append((rel_diff, sym))
                                elif opt_type == 'P':
                                    puts.append((rel_diff, sym))
                    if calls and puts:
                        # Pick the ATM strikes
                        self.call_symbol = min(calls)[1]
                        self.put_symbol = min(puts)[1]
                        # Sell both legs
                        self.simulator.onOrder(self.call_symbol, 'sell', self.quantity,
                                               self.simulator.currentPrice[self.call_symbol])
                        self.simulator.onOrder(self.put_symbol, 'sell', self.quantity,
                                               self.simulator.currentPrice[self.put_symbol])
                        self.call_open = True
                        self.put_open = True
                        self.position_open = True
            return

        # Exit logic once position_open
        if '-' not in symbol:
            # Only evaluate on futures updates
            curr_price = price
            move_pct = abs(curr_price - self.entry_price) / self.entry_price
            # Compute cumulative PnL via simulator
            pnl = self.simulator.printPnl()
            # Check exit conditions
            if move_pct > 0.01 or pnl >= 500 or pnl <= -500:
                # Close call leg if open
                if self.call_open:
                    self.simulator.onOrder(self.call_symbol, 'buy', self.quantity,
                                           self.simulator.currentPrice[self.call_symbol])
                    self.call_open = False
                # Close put leg if open
                if self.put_open:
                    self.simulator.onOrder(self.put_symbol, 'buy', self.quantity,
                                           self.simulator.currentPrice[self.put_symbol])
                    self.put_open = False
                self.position_open = False

    def onTradeConfirmation(self, symbol, side, quantity, price):
        """
        Called on each simulated fill. Update PnL and log trade details.
        """
        # Compute cash effect: + for sells, - for buys
        pnl_effect = price * quantity * (1 if side.lower() == 'sell' else -1)
        self.total_pnl += pnl_effect

        # Log the trade with simulator timestamp for accuracy
        # Assuming simulator stores last timestamp in simulator.current_timestamp
        ts = getattr(self.simulator, 'current_timestamp', datetime.now())
        self.trades.append({
            'timestamp': ts,
            'symbol': symbol,
            'side': side,
            'quantity': quantity,
            'price': price,
            'pnl_effect': pnl_effect
        })
