"""
Market data fetching and volatility calculation using yfinance.

Two modes are supported:
  - Daily bars  : works for any historical date (default for historical datasets)
  - Minute bars : only works for the last ~30 days via yfinance free tier
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import date, timedelta


class MarketDataCollector:

    # ── Daily data (historical-friendly) ─────────────────────────────────────

    @staticmethod
    def get_daily_price_data(ticker: str, target_date: date, window_days: int = 10) -> pd.DataFrame:
        """
        Fetch daily OHLCV bars for *ticker* around *target_date*.

        Fetches a small window so yfinance has context for the target day
        even when it falls near weekends or holidays.
        """
        start = target_date - timedelta(days=window_days)
        end   = target_date + timedelta(days=window_days)
        stock = yf.Ticker(ticker)
        data  = stock.history(start=start, end=end, interval='1d')
        return data

    @staticmethod
    def calculate_daily_volatility(daily_prices: pd.DataFrame, target_date: date) -> float:
        """
        Annualized realized volatility (%) for *target_date* using the
        Parkinson estimator on that day's High/Low range, which is more
        efficient than close-to-close when intraday data is unavailable.

        Parkinson: sigma = sqrt(1/(4*ln2) * ln(H/L)^2) * sqrt(252) * 100
        Falls back to annualized |close-to-close return| if H/L unavailable.
        """
        if daily_prices.empty:
            return np.nan

        # Strip timezone so date comparison works cleanly
        prices = daily_prices.copy()
        if prices.index.tz is not None:
            prices.index = prices.index.tz_localize(None)

        # Find the row for target_date
        target_dt = pd.Timestamp(target_date)
        row = prices[prices.index.normalize() == target_dt]

        if row.empty:
            return np.nan

        h = row['High'].iloc[0]
        l = row['Low'].iloc[0]

        if h > 0 and l > 0 and h >= l:
            parkinson = np.sqrt((1 / (4 * np.log(2))) * (np.log(h / l) ** 2))
            return float(parkinson * np.sqrt(252) * 100)

        # Fallback: annualized absolute close-to-close return
        closes = prices['Close'].sort_index()
        idx    = closes.index.get_loc(row.index[0])
        if idx == 0:
            return np.nan
        ret = abs(np.log(closes.iloc[idx] / closes.iloc[idx - 1]))
        return float(ret * np.sqrt(252) * 100)

    # ── Minute CSV (local file, any historical range) ────────────────────────

    @staticmethod
    def load_minute_csv(
        filepath: str,
        time_col:  str = 'timestamp',
        close_col: str = 'close',
        high_col:  str = 'high',
        low_col:   str = 'low',
        sep:       str = ',',
    ) -> pd.DataFrame:
        """
        Load a local 1-minute price CSV into a normalised DataFrame with columns:
          timestamp (DatetimeIndex), Close, High (optional), Low (optional).

        Call this once at startup and pass the result to
        calculate_minute_csv_volatility() for each window.
        """
        print(f"Loading minute price data from {filepath}...")
        df = pd.read_csv(filepath, sep=sep, low_memory=False)

        df = df.rename(columns={
            time_col:  'timestamp',
            close_col: 'Close',
        })
        if high_col in df.columns:
            df = df.rename(columns={high_col: 'High'})
        if low_col in df.columns:
            df = df.rename(columns={low_col: 'Low'})

        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp', 'Close'])
        df = df.set_index('timestamp').sort_index()

        print(f"  Loaded {len(df):,} rows  ({df.index.min()} to {df.index.max()})")
        return df

    @staticmethod
    def calculate_minute_csv_volatility(
        minute_df: pd.DataFrame,
        window_end,
        lookahead_hours: int = 1,
        utc_offset_hours: int = 0,
    ) -> float:
        """
        Compute annualized realized volatility from 5-minute close returns
        in the *lookahead_hours* window that starts at *window_end*.

        utc_offset_hours: add this many hours to convert local time -> CSV time.
          e.g. if window_end is naive ET and CSV is UTC, pass utc_offset_hours=5.
        """
        start = pd.Timestamp(window_end) + pd.Timedelta(hours=utc_offset_hours)
        end   = start + pd.Timedelta(hours=lookahead_hours)

        segment = minute_df.loc[start:end, 'Close'] if 'Close' in minute_df.columns else pd.Series(dtype=float)
        if segment.empty:
            return np.nan

        prices_5m = segment.resample('5min').last().dropna()
        returns   = np.log(prices_5m / prices_5m.shift(1)).dropna()

        if len(returns) < 2:
            return np.nan

        return float(returns.std() * np.sqrt(252 * 78) * 100)

    # ── Minute data via yfinance (recent data only) ───────────────────────────

    @staticmethod
    def get_price_data(ticker: str, start, end) -> pd.DataFrame:
        """
        Download 1-minute OHLCV bars for *ticker* over [start, end].
        Only works for the last ~30 days via the yfinance free tier.
        """
        stock = yf.Ticker(ticker)
        data  = stock.history(start=start, end=end, interval='1m')
        return data

    @staticmethod
    def calculate_returns(prices: pd.Series) -> pd.Series:
        """Compute log returns: ln(P_t / P_{t-1})."""
        return np.log(prices / prices.shift(1))

    @staticmethod
    def calculate_volatility(returns: pd.Series) -> float:
        """
        Annualized realized volatility (%) from intra-day log returns.

        Annualization factor assumes:
          - 252 trading days/year
          - 78 five-minute bars/day  (390 min / 5)
        """
        if returns.empty or returns.isna().all():
            return np.nan
        vol = returns.std()
        return float(vol * np.sqrt(252 * 78) * 100)
