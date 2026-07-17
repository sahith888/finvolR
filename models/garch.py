"""
GARCH(1,1) control model.

Used as a baseline volatility forecast that does NOT incorporate social-media
signals, so it can be compared against the enhanced ML model.
"""

import numpy as np
import pandas as pd
from arch import arch_model


class GARCHModel:

    def __init__(self):
        self._model  = None
        self._fitted = None

    def fit(self, returns: pd.Series) -> None:
        """Fit GARCH(1,1) on a series of log-returns."""
        returns_clean = returns.dropna() * 100   # scale to % for numerical stability

        if len(returns_clean) < 10:
            print("Warning: not enough observations to fit GARCH model.")
            return

        try:
            self._model  = arch_model(returns_clean, vol='Garch', p=1, q=1)
            self._fitted = self._model.fit(disp='off')
        except Exception as exc:
            print(f"Warning: GARCH fitting failed - {exc}")

    def forecast_volatility(self, horizon: int = 1) -> float:
        """
        Return the one-step-ahead forecast expressed as annualized volatility (%).
        Returns are assumed to have been scaled by 100 before fitting, so
        the variance is in (%/day)^2 and is annualized via sqrt(252).
        """
        if self._fitted is None:
            return np.nan
        try:
            fc = self._fitted.forecast(horizon=horizon)
            daily_std = float(np.sqrt(fc.variance.values[-1, 0]))
            return daily_std * np.sqrt(252)
        except Exception:
            return np.nan

    @staticmethod
    def build_rolling_forecasts(
        daily_returns: pd.Series,
        obs_dates,
        lookback: int = 252,
    ) -> dict:
        """
        Walk-forward rolling GARCH(1,1) forecasts.

        For each unique date in *obs_dates*, fits GARCH(1,1) on up to
        *lookback* daily log-returns strictly before that date and forecasts
        one-step-ahead annualized volatility (%).

        Returns a dict  {date: annualized_vol_pct}.
        Dates with fewer than 20 prior observations get np.nan.
        """
        forecasts = {}
        for target_date in sorted(set(obs_dates)):
            ts = pd.Timestamp(target_date)
            prior = daily_returns[daily_returns.index < ts].tail(lookback)
            if len(prior) < 20:
                forecasts[pd.Timestamp(target_date).date()] = np.nan
                continue
            try:
                scaled = prior.dropna() * 100
                model  = arch_model(scaled, vol='Garch', p=1, q=1, rescale=False)
                fitted = model.fit(disp='off')
                fc     = fitted.forecast(horizon=1)
                daily_std = float(np.sqrt(fc.variance.values[-1, 0]))
                forecasts[pd.Timestamp(target_date).date()] = daily_std * np.sqrt(252)
            except Exception as exc:
                print(f"  GARCH fit failed for {target_date}: {exc}")
                forecasts[pd.Timestamp(target_date).date()] = np.nan
        return forecasts
