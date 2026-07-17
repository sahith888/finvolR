"""
Global configuration for the Volatility Forecasting project.
Edit this file to change tickers, date ranges, thresholds, and keywords.
"""

from datetime import datetime


class Config:
    # ── Stock ────────────────────────────────────────────────────────────────
    TICKER = 'QQQ'          # NASDAQ-100 ETF

    # ── Market hours (Eastern Time) ──────────────────────────────────────────
    MARKET_OPEN  = '09:30'
    MARKET_CLOSE = '16:00'
    COLLECTION_INTERVAL = 30   # minutes per window

    # ── Tweet quality threshold ───────────────────────────────────────────────
    MIN_TWEETS = 5             # skip windows with fewer financial tweets

    # ── Train / test date ranges ──────────────────────────────────────────────
    # Train: 60 calendar days  (Apr 16 – Jun 14 2020)
    # Test : 20 calendar days immediately after  (Jun 15 – Jul 4 2020)
    TRAIN_START = datetime(2020, 4, 16)
    TRAIN_END   = datetime(2020, 6, 14)
    TEST_START  = datetime(2020, 6, 15)
    TEST_END    = datetime(2020, 7,  4)

    # Aliases used by tweet loader and processor (covers full train+test span)
    START_DATE  = TRAIN_START
    END_DATE    = TEST_END

    # ── Volatility keywords ───────────────────────────────────────────────────
    KEYWORDS = [
        'crash', 'panic', 'surge', 'plunge', 'rally', 'tank', 'soar',
        'tumble', 'spike', 'collapse', 'boom', 'bust', 'fear', 'euphoria',
        'correction', 'selloff', 'breakout', 'breakdown', 'volatility',
        'turbulence', 'uncertainty', 'risk', 'opportunity', 'earnings',
        'revenue', 'profit', 'loss', 'beat', 'miss', 'upgrade', 'downgrade',
        'bear', 'bull', 'recession', 'recovery', 'inflation', 'interest',
        'Fed', 'policy', 'tariff', 'merger', 'acquisition', 'bankruptcy',
        'lawsuit', 'investigation', 'hack', 'breach', 'scandal', 'fraud',
        'regulation',
    ]

    # ── Price data mode ───────────────────────────────────────────────────────
    # 'daily'      : fetch daily OHLC from yfinance (works for any historical date)
    # 'minute_csv' : load a local 1-minute CSV you supply (most accurate)
    PRICE_DATA_MODE = 'minute_csv'

    # Path to your 1-minute price CSV (only used when PRICE_DATA_MODE = 'minute_csv')
    PRICE_CSV             = 'datasets/1m_data.csv'
    PRICE_CSV_SEP         = '\t'           # tab-delimited
    PRICE_CSV_TIME_COL    = 'DateTime'
    PRICE_CSV_CLOSE_COL   = 'Close'
    PRICE_CSV_HIGH_COL    = 'High'
    PRICE_CSV_LOW_COL     = 'Low'
    PRICE_CSV_UTC_OFFSET  = 5              # CSV is UTC; tweet windows are ET (UTC-5)

    # ── Output paths ─────────────────────────────────────────────────────────
    OUTPUT_DIR           = 'outputs'
    MASTER_CSV           = 'outputs/volatility_master_data.csv'
    METRICS_CSV          = 'outputs/model_performance.csv'
    VISUALIZATION_PNG    = 'outputs/volatility_analysis_results.png'
