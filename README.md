# Volatility Forecasting — Social Media Signal

Forecast short-term market volatility (QQQ / NASDAQ-100) by combining
FinBERT sentiment analysis and keyword frequency from historical tweet datasets.

---

## Project structure

```
svp/
├── main.py                  ← entry point – run this
├── config.py                ← all settings (ticker, dates, keywords, paths)
├── requirements.txt
├── datasets/                ← drop your CSV tweet files here
├── outputs/                 ← generated CSVs and charts land here
│
├── data/
│   ├── loader.py            ← TweetDatasetLoader
│   └── preprocessor.py      ← TextPreprocessor
│
├── analysis/
│   ├── keyword.py           ← KeywordAnalyzer
│   ├── sentiment.py         ← SentimentAnalyzer (FinBERT)
│   ├── signal.py            ← SignalCalculator
│   └── statistical.py       ← StatisticalAnalysis + visualizations
│
├── market/
│   └── collector.py         ← MarketDataCollector (yfinance)
│
├── models/
│   ├── garch.py             ← GARCHModel (control baseline)
│   └── predictor.py         ← VolatilityPredictor (GradientBoosting)
│
└── pipeline/
    └── processor.py         ← VolatilityDataProcessor (orchestration)
```

---

## Quick start

### 1 – Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU note:** if you have a CUDA-capable GPU install the matching PyTorch build
> from https://pytorch.org/get-started/locally/ before running pip install.

### 2 – Add your tweet datasets

Place your CSV files inside `datasets/`.  Each file needs at minimum:
- a column with the **tweet text**
- a column with the **timestamp**

### 3 – Edit `main.py` — dataset_configs

Open `main.py` and update the `dataset_configs` list near the top:

```python
dataset_configs = [
    {
        'filepath':  'datasets/your_file.csv',
        'text_col':  'text',           # column name for tweet text
        'time_col':  'created_at',     # column name for timestamp
        # 'location_col': 'user_location',   # optional
    },
]
```

### 4 – Edit `config.py` — date range

```python
START_DATE = datetime(2023, 1, 3)
END_DATE   = datetime(2023, 4, 14)
```
Set these to match the date coverage of your datasets (~60 trading days recommended).

### 5 – Run

```bash
python main.py
```

---

## Output files

| File | Description |
|------|-------------|
| `outputs/volatility_master_data.csv` | One row per 30-min window with tweet metrics, signal, and realized volatility |
| `outputs/volatility_analysis_results.png` | 2×2 summary chart (box plot, scatter, time series, histogram) |
| `outputs/model_performance.csv` | MAE, RMSE, MAPE, Directional Accuracy of the enhanced model |

---

## Minimum data requirements

| Check | Threshold |
|-------|-----------|
| Tweets per window | 500 (adjustable via `Config.MIN_TWEETS`) |
| Complete observations for statistics | 100 |
| Complete observations for model training | 500 |

---

## Key design choices

- **FinBERT** (`ProsusAI/finbert`) is loaded once per run and runs on GPU if available.
- Realized volatility is computed from **1-minute yfinance bars** resampled to 5-minute log-returns, annualized with a 252-day / 78-bar/day factor.
- The **enhanced model** (GradientBoostingRegressor) uses composite signal + two lags of realized volatility as features.
- A **rolling-mean GARCH proxy** is included as a baseline; swap in `GARCHModel` from `models/garch.py` when you have a continuous return series.
