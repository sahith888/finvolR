"""
VolatilityDataProcessor – orchestrates per-window processing across the full
experiment date range.

Volatility mode: daily Parkinson estimator (High/Low range), which works for
any historical date via yfinance.  Daily prices are fetched once per trading
day and reused across all 30-minute windows on that day.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from config import Config
from data import TweetDatasetLoader, TextPreprocessor
from analysis import KeywordAnalyzer, SentimentAnalyzer, SignalCalculator
from market import MarketDataCollector


class VolatilityDataProcessor:

    def __init__(self, config: Config, tweet_loader: TweetDatasetLoader):
        self.config             = config
        self.tweet_loader       = tweet_loader
        self.preprocessor       = TextPreprocessor()
        self.keyword_analyzer   = KeywordAnalyzer(config.KEYWORDS)
        self.sentiment_analyzer = SentimentAnalyzer()   # loads FinBERT once
        self.market_data        = MarketDataCollector()
        self._daily_price_cache: dict = {}              # date -> DataFrame

        # Load minute CSV once if that mode is selected
        self._minute_df = None
        if getattr(config, 'PRICE_DATA_MODE', 'daily') == 'minute_csv':
            self._minute_df = self.market_data.load_minute_csv(
                filepath=config.PRICE_CSV,
                time_col=config.PRICE_CSV_TIME_COL,
                close_col=config.PRICE_CSV_CLOSE_COL,
                high_col=config.PRICE_CSV_HIGH_COL,
                low_col=config.PRICE_CSV_LOW_COL,
                sep=getattr(config, 'PRICE_CSV_SEP', ','),
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_realized_vol(self, target_date) -> float:
        """
        Return the daily Parkinson volatility for *target_date*.
        Results are cached so each calendar date is only fetched once.
        """
        if target_date not in self._daily_price_cache:
            try:
                prices = self.market_data.get_daily_price_data(
                    self.config.TICKER, target_date
                )
                self._daily_price_cache[target_date] = prices
            except Exception as exc:
                print(f"  Market data fetch error ({target_date}): {exc}")
                self._daily_price_cache[target_date] = pd.DataFrame()

        prices = self._daily_price_cache[target_date]
        return self.market_data.calculate_daily_volatility(prices, target_date)

    # ──────────────────────────────────────────────────────────────────────────
    # Single window
    # ──────────────────────────────────────────────────────────────────────────

    def process_single_window(
        self, start_time: datetime, end_time: datetime
    ) -> dict | None:
        """
        Process one 30-minute window and return an observation dict, or None
        if the window should be skipped (too few tweets or data errors).
        """
        # 1. Retrieve tweets
        tweets = self.tweet_loader.get_tweets_for_window(
            start_time, end_time, financial_only=True
        )

        if len(tweets) < self.config.MIN_TWEETS:
            print(
                f"  {start_time:%Y-%m-%d %H:%M}: "
                f"only {len(tweets)} tweets (min {self.config.MIN_TWEETS}) - SKIPPED"
            )
            return None

        # 2. Preprocess
        cleaned  = [self.preprocessor.clean_text(t) for t in tweets]
        filtered = self.preprocessor.filter_short_tweets(cleaned)
        if not filtered:
            return None

        # 3. Keyword frequency
        kw_freq = self.keyword_analyzer.calculate_frequency(filtered)

        # 4. Sentiment
        avg_sentiment = self.sentiment_analyzer.calculate_average_sentiment(filtered)

        # 5. Composite signal
        signal   = SignalCalculator.calculate_composite_signal(kw_freq, avg_sentiment)
        category = SignalCalculator.classify_intensity(signal)

        # 6. Realized volatility
        if self._minute_df is not None:
            realized_vol = self.market_data.calculate_minute_csv_volatility(
                self._minute_df, end_time,
                utc_offset_hours=getattr(self.config, 'PRICE_CSV_UTC_OFFSET', 0),
            )
        else:
            realized_vol = self._get_realized_vol(start_time.date())

        # 7. Build observation record
        obs = {
            'date':                start_time.date(),
            'time_window':         f"{start_time:%H:%M}-{end_time:%H:%M}",
            'day_of_week':         start_time.strftime('%A'),
            'tweet_count':         len(filtered),
            'keyword_frequency':   kw_freq,
            'avg_sentiment':       avg_sentiment,
            'composite_signal':    signal,
            'signal_category':     category,
            'realized_volatility': realized_vol,
        }

        vol_str = f"{realized_vol:.2f}%" if not np.isnan(realized_vol) else "n/a"
        print(
            f"  {start_time:%Y-%m-%d %H:%M}: "
            f"{len(filtered)} tweets, signal={signal:.2f} ({category}), vol={vol_str}"
        )
        return obs

    # ──────────────────────────────────────────────────────────────────────────
    # Full date range
    # ──────────────────────────────────────────────────────────────────────────

    def process_date_range(
        self, start_date: datetime, end_date: datetime
    ) -> pd.DataFrame:
        """
        Iterate over every 30-minute trading window from *start_date* to
        *end_date* (weekends skipped) and collect observations.
        """
        observations = []
        current      = start_date

        while current <= end_date:
            if current.weekday() >= 5:   # Saturday / Sunday
                current += timedelta(days=1)
                continue

            print(f"\nProcessing {current.date()}...")

            open_dt  = datetime.combine(
                current.date(),
                datetime.strptime(self.config.MARKET_OPEN, '%H:%M').time(),
            )
            close_dt = datetime.combine(
                current.date(),
                datetime.strptime(self.config.MARKET_CLOSE, '%H:%M').time(),
            )

            window_start = open_dt
            while window_start < close_dt:
                window_end = window_start + timedelta(minutes=self.config.COLLECTION_INTERVAL)
                obs = self.process_single_window(window_start, window_end)
                if obs:
                    observations.append(obs)
                window_start = window_end

            current += timedelta(days=1)

        return pd.DataFrame(observations)
