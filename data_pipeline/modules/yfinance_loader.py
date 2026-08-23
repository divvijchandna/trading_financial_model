import os

import yfinance as yf


class YFinanceLoader:
    """
    Loads OHLCV data for given tickers via yfinance.
    """

    def __init__(
        self,
        tickers: list,
        start_date: str,
        end_date: str,
        output_dir: str = "data_pipeline/data/raw/yfinance",
    ):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.output_dir = output_dir

    """
    Fetching data for each ticker from yFinance
    """

    def fetch_data(self, interval: str) -> dict:
        data = {}
        for t in self.tickers:
            # auto_adjust is set explicitly rather than left to the
            # yfinance default, which flipped to True in 0.2.51. Pinning
            # it means prices stay adjusted for splits and dividends
            # regardless of the installed version; without it, a version
            # change would silently feed unadjusted prices (and phantom
            # split cliffs) into the model without raising an error.
            df = yf.Ticker(t).history(
                start=self.start_date,
                end=self.end_date,
                interval=interval,
                auto_adjust=True,
            )
            if df.empty:
                print(f"No data for {t}")
                continue

            # Moves date index into a column
            df = df.reset_index()

            # Renames columns for future standardisation
            df = df.rename(
                columns={
                    "Date": "timestamp",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                },
                errors="ignore",
            )

            # Ensures that missing columns exist and have a value of NaN
            desired_cols = [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ]
            df = df.reindex(columns=desired_cols)

            data[t] = df

        return data

    def save_to_csv(self, data_dict: dict, interval: str) -> None:
        """
        Saves each DataFrame to CSV file
        """
        os.makedirs(self.output_dir, exist_ok=True)
        for ticker, df in data_dict.items():
            safe = ticker.replace("^", "").replace("/", "_")
            fname = f"{safe}_{interval}.csv"
            path = os.path.join(self.output_dir, fname)
            # Written to 6 significant figures rather than full float64
            # repr. yfinance recomputes adjusted prices as raw price
            # times a cumulative adjustment factor, and that arithmetic
            # varies in the seventh significant figure between calls, so
            # writing the full repr makes two fetches of identical data
            # differ on thousands of lines. Six figures is far more
            # precision than a price carries and makes the output
            # byte-stable across runs.
            df.to_csv(path, index=False, float_format="%.6g")
            print(f"Saved {ticker} ({interval}) -> {path}")
