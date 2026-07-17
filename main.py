"""
Volatility Forecasting – main entry point.

Usage
-----
1. Drop your tweet CSV files into the datasets/ folder.
2. Edit the `dataset_configs` list below to match your file names / column names.
3. Optionally adjust START_DATE / END_DATE in config.py.
4. Run:  python main.py
"""

import os
import numpy as np
import pandas as pd

from config import Config
from data import TweetDatasetLoader
from pipeline import VolatilityDataProcessor
from models import VolatilityPredictor
from analysis import StatisticalAnalysis


# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURE YOUR DATASETS HERE
# ──────────────────────────────────────────────────────────────────────────────
#
# Add one dict per CSV file.  Supported keys:
#   filepath     – path to the CSV (relative to this file or absolute)
#   text_col     – column name for tweet text       (default: 'text')
#   time_col     – column name for timestamp        (default: 'created_at')
#   location_col – column name for location         (optional)
#
dataset_configs = [
    {
        'filepath':     'datasets/financial_tweets.csv',
        'text_col':     'Tweet',
        'time_col':     'Date',
        'all_financial': True,   # already a curated stock-tweet dataset
    },
    {
        'filepath': 'datasets/new_tweets.csv',
        'text_col': 'full_text',
        'time_col': 'created_at',
        'sep':      ';',
    },
]
# ──────────────────────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("VOLATILITY FORECASTING EXPERIMENT")
    print("Using Historical Tweet Datasets")
    print("=" * 60)

    config = Config()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load and combine tweet datasets ───────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: LOADING TWEET DATASETS")
    print("=" * 60)

    loader = TweetDatasetLoader()
    loader.combine_datasets(dataset_configs)
    loader.filter_by_date_range(config.START_DATE, config.END_DATE)

    # ── Step 2: Process all trading windows ───────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: PROCESSING 30-MINUTE WINDOWS")
    print("=" * 60)

    processor = VolatilityDataProcessor(config, loader)
    df = processor.process_date_range(config.START_DATE, config.END_DATE)

    print(f"\nProcessed {len(df)} observations")

    if df.empty:
        print("\nNo observations produced.  Check your dataset paths and date range.")
        return

    # ── Step 3: Derived columns ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: ADDING DERIVED COLUMNS")
    print("=" * 60)

    df['obs_id']       = range(1, len(df) + 1)
    df['baseline_vol'] = df['realized_volatility'].rolling(window=390, min_periods=1).median()
    df['vol_spike']    = (df['realized_volatility'] > df['baseline_vol'] * 1.15).map({True: 'Y', False: 'N'})
    df['lagged_vol_1'] = df['realized_volatility'].shift(1)
    df['lagged_vol_2'] = df['realized_volatility'].shift(2)

    predictor = VolatilityPredictor()

    # Build daily log-return series for proper GARCH(1,1) if minute CSV is loaded
    daily_returns = None
    if processor._minute_df is not None:
        import numpy as _np
        minute_df = processor._minute_df
        # Last close of each trading day at or before 20:59 UTC (= 15:59 ET)
        mkt_bars    = minute_df[minute_df.index.hour <= 20]
        daily_close = mkt_bars['Close'].resample('D').last().dropna()
        daily_returns = _np.log(daily_close / daily_close.shift(1)).dropna()
        daily_returns.index = pd.DatetimeIndex(daily_returns.index).normalize()
        print(f"  Daily returns extracted: {len(daily_returns)} trading days "
              f"({daily_returns.index.min().date()} to {daily_returns.index.max().date()})")

    df = predictor.add_garch_predictions(df, daily_returns=daily_returns)

    # ── Step 4: Save master dataset ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: SAVING MASTER DATASET")
    print("=" * 60)

    col_order = [
        'obs_id', 'date', 'time_window', 'day_of_week', 'tweet_count',
        'keyword_frequency', 'avg_sentiment', 'composite_signal', 'signal_category',
        'realized_volatility', 'garch_prediction', 'baseline_vol', 'vol_spike',
        'lagged_vol_1', 'lagged_vol_2',
    ]
    df = df[[c for c in col_order if c in df.columns]]
    df.to_csv(config.MASTER_CSV, index=False)
    print(f"Saved: {config.MASTER_CSV}")

    print(f"\nDataset summary:")
    print(f"  Observations      : {len(df)}")
    print(f"  Date range        : {df['date'].min()} to {df['date'].max()}")
    print(f"  Trading days      : {df['date'].nunique()}")
    print(f"  Complete (has vol) : {df['realized_volatility'].notna().sum()}")
    print("\nFirst 5 rows:")
    print(df.head().to_string())

    # ── Step 5: Model training & evaluation ───────────────────────────────────
    df_complete = df.dropna(subset=['realized_volatility'])

    if len(df_complete) >= 100:
        print("\n" + "=" * 60)
        print("STEP 5: MODEL TRAINING & EVALUATION")
        print("=" * 60)

        dates      = pd.to_datetime(df_complete['date'])
        train_df   = df_complete[dates <= pd.Timestamp(config.TRAIN_END)]
        test_df    = df_complete[dates >= pd.Timestamp(config.TEST_START)]

        print(f"Train: {len(train_df)} obs ({config.TRAIN_START.date()} – {config.TRAIN_END.date()})")
        print(f"Test : {len(test_df)} obs ({config.TEST_START.date()} – {config.TEST_END.date()})")

        # ── Enhanced (GB) model — social signal + lagged vol ──────────────────
        predictor.train(train_df)
        predictions = predictor.predict(test_df)

        # ── Lagged-only model — lagged vol only, no social signal ─────────────
        predictor_lag = VolatilityPredictor()
        predictor_lag.train(train_df, feature_cols=['lagged_vol_1', 'lagged_vol_2'])
        predictions_lag = predictor_lag.predict(test_df, feature_cols=['lagged_vol_1', 'lagged_vol_2'])

        if predictions and predictions_lag:
            # Attach GARCH to both predictions dicts
            predictions['garch']     = df_complete.loc[predictions['indices'],     'garch_prediction'].values
            predictions_lag['garch'] = df_complete.loc[predictions_lag['indices'], 'garch_prediction'].values

            print("\n--- Enhanced (GB) ---")
            metrics = predictor.evaluate(predictions, model_label='Enhanced (GB)')
            print("\n--- Lagged-Only (GB) ---")
            metrics_lag = predictor_lag.evaluate(predictions_lag, model_label='Lagged-Only (GB)')

            perf_rows = [
                {
                    'Model':                'Enhanced (GB)',
                    'MAE':                  metrics['MAE'],
                    'RMSE':                 metrics['RMSE'],
                    'MAPE':                 metrics['MAPE'],
                    'Directional_Accuracy': metrics['Directional_Accuracy'],
                },
                {
                    'Model':                'Lagged-Only (GB)',
                    'MAE':                  metrics_lag['MAE'],
                    'RMSE':                 metrics_lag['RMSE'],
                    'MAPE':                 metrics_lag['MAPE'],
                    'Directional_Accuracy': metrics_lag['Directional_Accuracy'],
                },
                {
                    'Model':                'GARCH',
                    'MAE':                  metrics['GARCH_MAE'],
                    'RMSE':                 metrics['GARCH_RMSE'],
                    'MAPE':                 metrics['GARCH_MAPE'],
                    'Directional_Accuracy': metrics['GARCH_Directional_Accuracy'],
                },
            ]
            pd.DataFrame(perf_rows).to_csv(config.METRICS_CSV, index=False)
            print(f"Saved: {config.METRICS_CSV}")

            # Write per-row predictions back to df then re-save master CSV
            df['enhanced_prediction'] = np.nan
            df['lagged_prediction']   = np.nan
            df['split']               = ''
            df.loc[train_df.index, 'split'] = 'train'
            df.loc[test_df.index,  'split'] = 'test'
            df.loc[predictions['indices'],     'enhanced_prediction'] = predictions['enhanced']
            df.loc[predictions_lag['indices'], 'lagged_prediction']   = predictions_lag['enhanced']

            col_order_final = [c for c in [
                'obs_id', 'date', 'time_window', 'day_of_week', 'tweet_count',
                'keyword_frequency', 'avg_sentiment', 'composite_signal', 'signal_category',
                'realized_volatility', 'garch_prediction', 'enhanced_prediction',
                'lagged_prediction', 'split', 'baseline_vol', 'vol_spike',
                'lagged_vol_1', 'lagged_vol_2',
            ] if c in df.columns]
            df[col_order_final].to_csv(config.MASTER_CSV, index=False)
            print(f"Master CSV updated with predictions: {config.MASTER_CSV}")

            StatisticalAnalysis.plot_model_comparison(
                df=df_complete,
                enhanced_preds=predictions['enhanced'],
                enhanced_idx=predictions['indices'],
                lagged_preds=predictions_lag['enhanced'],
                output_path='outputs/model_comparison.png',
            )
    else:
        print(f"\nOnly {len(df_complete)} observations - need >=100 for model training.")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  {config.MASTER_CSV}")
    print(f"  {config.VISUALIZATION_PNG}")
    if len(df_complete) >= 100:
        print(f"  {config.METRICS_CSV}")
        print(f"  outputs/model_comparison.png")

    print("\nSignal category distribution:")
    print(df['signal_category'].value_counts().to_string())
    print("\nVolatility spike distribution:")
    print(df['vol_spike'].value_counts().to_string())
    print("=" * 60)


if __name__ == '__main__':
    main()
