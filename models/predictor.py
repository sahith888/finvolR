"""
Enhanced volatility predictor – Gradient Boosting Regressor that uses
composite social-media signal + lagged realized volatility as features.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


class VolatilityPredictor:

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Feature engineering
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def prepare_features(df: pd.DataFrame, feature_cols: list | None = None):
        """
        Build feature matrix X and target vector y.

        Parameters
        ----------
        feature_cols : list of column names to use as features.
                       Defaults to ['composite_signal', 'lagged_vol_1', 'lagged_vol_2'].

        Returns (X, y, valid_index).
        """
        if feature_cols is None:
            feature_cols = ['composite_signal', 'lagged_vol_1', 'lagged_vol_2']

        work = df.copy()
        work['lagged_vol_1'] = work['realized_volatility'].shift(1)
        work['lagged_vol_2'] = work['realized_volatility'].shift(2)
        work = work.dropna(subset=feature_cols + ['realized_volatility'])

        X = work[feature_cols]
        y = work['realized_volatility']
        return X, y, work.index

    @staticmethod
    def add_garch_predictions(
        df: pd.DataFrame,
        daily_returns: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Append a 'garch_prediction' column.

        If *daily_returns* (a date-indexed pd.Series of log-returns) is
        supplied, uses walk-forward GARCH(1,1) fitted on up to 252 prior
        trading days.  Otherwise falls back to a 60-window rolling mean.
        """
        from models.garch import GARCHModel

        df = df.copy()

        if daily_returns is not None and len(daily_returns) >= 20:
            print("Fitting rolling GARCH(1,1) forecasts...")
            forecasts = GARCHModel.build_rolling_forecasts(daily_returns, df['date'])
            df['garch_prediction'] = df['date'].map(forecasts)
            n_filled = df['garch_prediction'].notna().sum()
            print(f"  GARCH forecasts generated for {n_filled}/{len(df)} observations.")
        else:
            print("Using rolling-mean GARCH proxy (no daily returns provided).")
            df['garch_prediction'] = (
                df['realized_volatility']
                .shift(1)
                .rolling(window=60, min_periods=1)
                .mean()
            )
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Training & inference
    # ──────────────────────────────────────────────────────────────────────────

    def train(self, train_df: pd.DataFrame, feature_cols: list | None = None) -> None:
        X_train, y_train, _ = self.prepare_features(train_df, feature_cols=feature_cols)

        if len(X_train) < 10:
            print("Not enough data to train the model.")
            return

        self.model.fit(X_train, y_train)
        print(f"Model trained on {len(X_train)} observations.")

    def predict(self, test_df: pd.DataFrame, feature_cols: list | None = None) -> dict | None:
        X_test, y_test, idx = self.prepare_features(test_df, feature_cols=feature_cols)

        if X_test.empty:
            print("No test observations after feature preparation.")
            return None

        return {
            'actual':   y_test.values,
            'enhanced': self.model.predict(X_test),
            'indices':  idx,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Evaluation
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def evaluate(predictions: dict, model_label: str = 'Enhanced (GB)') -> dict:
        actual   = predictions['actual']
        enhanced = predictions['enhanced']

        mae  = mean_absolute_error(actual, enhanced)
        rmse = np.sqrt(mean_squared_error(actual, enhanced))
        mape = float(np.mean(np.abs((actual - enhanced) / actual)) * 100)

        actual_dir   = np.diff(actual)   > 0
        enhanced_dir = np.diff(enhanced) > 0
        dir_acc_enh = float(np.mean(actual_dir == enhanced_dir) * 100)

        # GARCH metrics (if available in predictions)
        garch = predictions.get('garch')
        dir_acc_garch = np.nan
        mae_g = rmse_g = mape_g = np.nan
        if garch is not None:
            mask = ~np.isnan(garch)
            if mask.sum() > 1:
                mae_g  = mean_absolute_error(actual[mask], garch[mask])
                rmse_g = np.sqrt(mean_squared_error(actual[mask], garch[mask]))
                mape_g = float(np.mean(np.abs((actual[mask] - garch[mask]) / actual[mask])) * 100)
                g_dir  = np.diff(garch[mask]) > 0
                a_dir  = np.diff(actual[mask]) > 0
                dir_acc_garch = float(np.mean(a_dir == g_dir) * 100)

        print(f"\n=== Model Performance: {model_label} ===")
        print(f"                     {model_label:<16}  GARCH Proxy")
        print(f"MAE                : {mae:>10.4f}    {mae_g:>10.4f}")
        print(f"RMSE               : {rmse:>10.4f}    {rmse_g:>10.4f}")
        print(f"MAPE               : {mape:>9.2f}%   {mape_g:>9.2f}%")
        print(f"Directional acc    : {dir_acc_enh:>9.2f}%   {dir_acc_garch:>9.2f}%")

        return {
            'MAE':                        mae,
            'RMSE':                       rmse,
            'MAPE':                       mape,
            'Directional_Accuracy':       dir_acc_enh,
            'GARCH_MAE':                  mae_g,
            'GARCH_RMSE':                 rmse_g,
            'GARCH_MAPE':                 mape_g,
            'GARCH_Directional_Accuracy': dir_acc_garch,
        }
