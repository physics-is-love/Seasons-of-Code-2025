# printStats.py
# Part 3: Analyze Simulation Output and Visualize Results

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Filenames
PNL_CSV = 'pnl.csv'  # timestamped P&L: columns ['timestamp', 'pnl']
DAILY_PNL_CSV = 'daily_pnl.csv'
CUMULATIVE_PNL_PNG = 'cumulative_pnl.png'
DRAWDOWN_PNG = 'drawdown.png'


def main():
    # Load timestamped P&L
    df = pd.read_csv(PNL_CSV, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)

    # Resample to daily by taking last PnL of each day
    daily_pnl = df['pnl'].resample('D').last().ffill()
    daily_pnl.name = 'daily_pnl'
    daily_df = daily_pnl.reset_index()
    daily_df.to_csv(DAILY_PNL_CSV, index=False)

    # Compute daily PnL changes (first difference)
    daily_changes = daily_pnl.diff().dropna()

    # Compute daily returns as change divided by previous day's PnL
    daily_returns = daily_changes / daily_pnl.shift(1).dropna()

    # Performance Metrics on daily PnL changes
    mean_pnl = daily_changes.mean()
    median_pnl = daily_changes.median()
    std_pnl = daily_changes.std()

    # Annualized Sharpe ratio (assuming 252 trading days)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)

    # Cumulative PnL curve is daily_pnl directly
    cum_pnl = daily_pnl

    # Maximum drawdown
    running_max = cum_pnl.cummax()
    drawdown = cum_pnl - running_max
    max_drawdown = drawdown.min()

    # Value at Risk (95%) and Expected Shortfall from daily returns
    var_95 = daily_returns.quantile(0.05)
    es_95 = daily_returns[daily_returns <= var_95].mean()

    # Print metrics
    print("Performance Metrics:")
    print(f"Mean daily PnL change: {mean_pnl:.2f}")
    print(f"Median daily PnL change: {median_pnl:.2f}")
    print(f"Std of daily PnL change: {std_pnl:.2f}")
    print(f"Sharpe Ratio (annualized): {sharpe_ratio:.2f}")
    print(f"Maximum Drawdown: {max_drawdown:.2f}")
    print(f"VaR (95%): {var_95:.4f}")
    print(f"Expected Shortfall (95%): {es_95:.4f}")

    # Plot Cumulative PnL Curve
    plt.figure()
    cum_pnl.plot()
    plt.title('Cumulative P&L Curve')
    plt.xlabel('Date')
    plt.ylabel('Cumulative P&L')
    plt.tight_layout()
    plt.savefig(CUMULATIVE_PNL_PNG)
    plt.close()

    # Plot Drawdown Curve
    plt.figure()
    drawdown.plot()
    plt.title('Drawdown Curve')
    plt.xlabel('Date')
    plt.ylabel('Drawdown')
    plt.tight_layout()
    plt.savefig(DRAWDOWN_PNG)
    plt.close()

    print(f"Plots saved to {CUMULATIVE_PNL_PNG} and {DRAWDOWN_PNG}")


if __name__ == '__main__':
    main()
