# Simulator.py
# Main simulation loop for Part 1: Data Loader, Event Engine, Execution Engine, P&L Engine

import os
import pandas as pd
from datetime import datetime, timedelta

# Import configuration and Strategy class
import config
from Strategy import Strategy

class Simulator:
    def __init__(self, configFilePath=None):
        """
        Initialize the simulator using parameters from config.py, prepare
        data containers, and invoke data loading and simulation start.
        """
        # 1. Load simulation parameters
        #    config.startDate and config.endDate expected as 'YYYYMMDD' strings
        self.startDate = datetime.strptime(config.startDate, "%Y%m%d")
        self.endDate = datetime.strptime(config.endDate, "%Y%m%d")
        self.symbols = config.symbols  # list of contract symbols to simulate

        # 2. Initialize empty DataFrame for merged market data
        self.df = pd.DataFrame()
        # 3. Dictionaries to track state per symbol
        self.currentPrice = {sym: None for sym in self.symbols}
        self.currQuantity = {sym: 0.0 for sym in self.symbols}
        self.buyValue = {sym: 0.0 for sym in self.symbols}
        self.sellValue = {sym: 0.0 for sym in self.symbols}

        # 4. Slippage constant (epsilon)
        self.slippage = 0.0001

        # 5. Instantiate the strategy, providing simulator reference
        self.strategy = Strategy(self)

        # 6. Load historical data and start the simulation loop
        self.readData()
        self.startSimulation()

    def readData(self):
        """
        Data Loader (10 pts):
        - Iterate dates from startDate to endDate
        - For each symbol and date, load CSV from data/YYYYMMDD/{symbol}.csv
        - Add 'Symbol' column, parse timestamps, collect into list
        - Concatenate into self.df, sort by timestamp
        """
        data_frames = []
        current_date = self.startDate

        while current_date <= self.endDate:
            date_str = current_date.strftime("%Y%m%d")
            folder = os.path.join('data', date_str)

            for sym in self.symbols:
                filename = f"{sym}.csv"
                path = os.path.join(folder, filename)
                if os.path.exists(path):
                    df_day = pd.read_csv(path)
                    df_day['Symbol'] = sym
                    # Normalize timestamp column
                    if 'timestamp' in df_day.columns:
                        df_day['timestamp'] = pd.to_datetime(df_day['timestamp'])
                    elif 'time' in df_day.columns:
                        df_day['timestamp'] = pd.to_datetime(df_day['time'])
                    else:
                        raise KeyError(f"No timestamp column in {path}")
                    data_frames.append(df_day)
                # Missing files are skipped silently

            current_date += timedelta(days=1)

        # Merge and sort
        if data_frames:
            self.df = pd.concat(data_frames, ignore_index=True)
            self.df.sort_values(by='timestamp', inplace=True)
            self.df.reset_index(drop=True, inplace=True)
        else:
            print("Warning: No data loaded. Check data folder and config symbols.")

    def startSimulation(self):
        """
        Event Engine (10 pts):
        - Loop through each row of self.df
        - Extract symbol and price, update currentPrice
        - Invoke strategy.onMarketData(row)
        """
        if self.df.empty:
            print("No market data to simulate.")
            return

        for _, row in self.df.iterrows():
            sym = row['Symbol']
            # Use close price if available, else fallback to 'last'
            price = row.get('close', row.get('last', None))
            if price is None:
                continue

            # Update latest price
            self.currentPrice[sym] = price
            # Pass the event to the strategy
            self.strategy.onMarketData(row)

    def onOrder(self, symbol, side, quantity, price):
        """
        Execution Engine (10 pts):
        - Simulate slippage: buy @ price*(1+eps), sell @ price*(1-eps)
        - Update currQuantity, buyValue, sellValue
        - Notify strategy via onTradeConfirmation
        """
        if side.lower() == 'buy':
            exec_price = price * (1 + self.slippage)
            self.buyValue[symbol] += exec_price * quantity
            self.currQuantity[symbol] += quantity
        elif side.lower() == 'sell':
            exec_price = price * (1 - self.slippage)
            self.sellValue[symbol] += exec_price * quantity
            self.currQuantity[symbol] -= quantity
        else:
            raise ValueError(f"Invalid side: {side}")

        # Notify strategy of filled order
        self.strategy.onTradeConfirmation(symbol, side, quantity, exec_price)

    def printPnl(self):
        """
        P&L Engine (10 pts):
        - For each symbol: realized = sellValue - buyValue
                          unrealized = currQuantity * currentPrice
        - Sum across symbols, print and return total P&L
        """
        total = 0.0
        for sym in self.symbols:
            realized = self.sellValue[sym] - self.buyValue[sym]
            price = self.currentPrice.get(sym)
            unrealized = self.currQuantity[sym] * price if price is not None else 0.0
            total += (realized + unrealized)

        print(f"Current Total P&L: {total:.2f}")
        return total

if __name__ == "__main__":
    sim = Simulator()
    sim.printPnl()
