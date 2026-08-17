# Simulator.py

# TODO: Import required libraries (pandas, os, datetime, etc.)

# TODO: Import your Strategy class and config module


class Simulator:
    def __init__(self, configFilePath=None):
        # TODO: Initialize:
        # - startDate and endDate from config
        # - symbol list from config
        # - empty dataframe to hold merged price data
        # - dictionaries to track:
        #   - currentPrice per symbol
        #   - net quantity per symbol
        #   - total buy/sell value per symbol
        # - slippage constant (e.g., 0.0001)
        # - create Strategy object, passing this Simulator
        # Then call:
        # - self.readData()
        # - self.startSimulation()
        pass

    def readData(self):
        # TODO:
        # - Loop through each date from startDate to endDate
        # - For each symbol and date:
        #   - Load CSV file from appropriate folder
        #   - Add "Symbol" column to the DataFrame
        # - Concatenate all DataFrames
        # - Sort the final DataFrame by timestamp
        # - Store the result in self.df
        pass

    def startSimulation(self):
        # TODO:
        # - Loop through each row of self.df (sorted by time)
        # - Update self.currentPrice for that symbol
        # - Call strategy.onMarketData(row)
        # - Optionally print or record current PnL using self.printPnl()
        pass

    def onOrder(self, symbol, side, quantity, price):
        # TODO:
        # - Simulate slippage:
        #     - Buy: price * (1 + slippage)
        #     - Sell: price * (1 - slippage)
        # - Calculate trade value
        # - Update:
        #     - currQuantity[symbol]
        #     - buyValue or sellValue for the symbol
        # - Call strategy.onTradeConfirmation(...) with the trade details
        pass

    def printPnl(self):
        # TODO:
        # - For each traded symbol:
        #     - Compute realized PnL: sell - buy
        #     - Add unrealized PnL: current quantity * latest price
        # - Sum across all symbols
        # - Print or store the final PnL
        pass


# TODO (Optional): Add if __name__ == "__main__" block
# - Instantiate Simulator and run it
