Data goes here, one folder per date (YYYYMMDD), one CSV per symbol:

    data/20250519/MARK_BTCUSD.csv
    data/20250519/MARK_C-BTC-107200-220525.csv
    data/20250519/MARK_P-BTC-107200-220525.csv

Populate with either:
    python prepare_data.py --fetch --start 20250519 --end 20250525
    python make_synthetic_data.py
