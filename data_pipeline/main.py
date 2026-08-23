"""
Entry point for the raw data fetch.

Pulls daily OHLCV for the SENSEX trading universe plus the benchmark
index and writes one CSV per ticker into the raw data directory. Run
from the repo root:

    python -m data_pipeline.main

Prices are adjusted for splits and dividends (see YFinanceLoader). No
cleaning, alignment or feature engineering happens here - this stage
only lands raw per-ticker files, which the preprocessor then combines.
"""

import sys

from data_pipeline import config
from data_pipeline.modules.yfinance_loader import YFinanceLoader


def fetch_universe() -> dict:
    """
    Fetch daily bars for every configured ticker and save them to CSV.

    :return: (dict) mapping of ticker -> DataFrame for what was fetched
    """
    tickers = config.SENSEX_TICKERS + [config.BENCHMARK_TICKER]

    print(
        f"Fetching {len(tickers)} tickers "
        f"({len(config.SENSEX_TICKERS)} stocks + 1 benchmark)"
    )
    print(f"Range:  {config.START_DATE} -> {config.END_DATE} (end exclusive)")
    print(f"Output: {config.RAW_DATA_DIR}\n")

    loader = YFinanceLoader(
        tickers=tickers,
        start_date=config.START_DATE,
        end_date=config.END_DATE,
        output_dir=str(config.RAW_DATA_DIR),
    )

    data = loader.fetch_data(config.INTERVAL)
    loader.save_to_csv(data, config.INTERVAL)
    return data


def report(data: dict) -> list:
    """
    Summarise what was fetched and flag anything that looks unusable.

    :param data: (dict) mapping of ticker -> DataFrame
    :return: (list) tickers that failed to download or came back short
    """
    tickers = config.SENSEX_TICKERS + [config.BENCHMARK_TICKER]
    missing = [t for t in tickers if t not in data]

    row_counts = {t: len(df) for t, df in data.items()}
    # A healthy pull returns the same number of bars for every ticker on
    # a shared trading calendar, so a short series signals a listing gap
    # or a bad symbol rather than a normal market holiday.
    expected = max(row_counts.values()) if row_counts else 0
    short = [t for t, n in row_counts.items() if n < expected * 0.95]

    print(f"\nFetched {len(data)}/{len(tickers)} tickers")
    if row_counts:
        print(f"Rows per ticker: {min(row_counts.values())} - {expected}")

    if missing:
        print(f"MISSING (no data returned): {missing}")
    if short:
        print(f"SHORT (unexpectedly few rows): {short}")
    if not missing and not short:
        print("All tickers returned a full history.")

    return missing + short


def main() -> int:
    data = fetch_universe()
    problems = report(data)
    if problems:
        print("\nFetch completed with problems; see above.")
        return 1
    print("\nFetch completed cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
