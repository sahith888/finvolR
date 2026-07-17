"""
Statistical analysis and visualization utilities.
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error


class StatisticalAnalysis:

    @staticmethod
    def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
        """Print and return per-category descriptive statistics."""
        print("\n=== Summary Statistics by Signal Category ===")
        summary = (
            df.groupby('signal_category')['realized_volatility']
            .agg([
                ('N',      'count'),
                ('Mean',   'mean'),
                ('SD',     'std'),
                ('Median', 'median'),
                ('Min',    'min'),
                ('Max',    'max'),
            ])
            .round(4)
        )
        print(summary)
        return summary

    @staticmethod
    def hypothesis_test(df: pd.DataFrame) -> dict | None:
        """
        One-sided t-test and Mann-Whitney U:
        H1: High-intensity windows have higher volatility than Low-intensity windows.
        """
        high = df[df['signal_category'] == 'High']['realized_volatility'].dropna()
        low  = df[df['signal_category'] == 'Low']['realized_volatility'].dropna()

        if len(high) < 10 or len(low) < 10:
            print("Not enough data for hypothesis testing (need >=10 per group).")
            return None

        t_stat,  p_t  = stats.ttest_ind(high, low, alternative='greater')
        u_stat,  p_mw = stats.mannwhitneyu(high, low, alternative='greater')

        pooled_std = np.sqrt((high.std() ** 2 + low.std() ** 2) / 2)
        cohens_d   = (high.mean() - low.mean()) / pooled_std if pooled_std else np.nan

        print("\n=== Hypothesis Test Results ===")
        print(f"High (n={len(high)}): mean={high.mean():.4f}  sd={high.std():.4f}")
        print(f"Low  (n={len(low)}):  mean={low.mean():.4f}  sd={low.std():.4f}")
        print(f"\nT-test         : t={t_stat:.4f}, p={p_t:.4f}")
        print(f"Mann-Whitney U : U={u_stat:.4f}, p={p_mw:.4f}")
        print(f"Cohen's d      : {cohens_d:.4f}")

        if p_t < 0.05:
            print("\n[SIGNIFICANT] High-intensity signals associated with higher volatility")
        else:
            print("\n[NOT SIGNIFICANT] No significant difference found")

        return {'t_stat': t_stat, 'p_value': p_t, 'cohens_d': cohens_d}

    @staticmethod
    def correlation_analysis(df: pd.DataFrame) -> float | None:
        """Pearson correlation between composite_signal and realized_volatility."""
        clean = df.dropna(subset=['composite_signal', 'realized_volatility'])
        if len(clean) < 10:
            print("Not enough data for correlation analysis.")
            return None

        corr = clean['composite_signal'].corr(clean['realized_volatility'])
        print(f"\n=== Correlation Analysis ===")
        print(f"Pearson r (signal vs volatility): {corr:.4f}")
        return corr

    @staticmethod
    def visualize_results(df: pd.DataFrame, output_path: str = 'outputs/volatility_analysis_results.png'):
        """Save a 2×2 summary figure to *output_path*."""
        clean = df.dropna(subset=['realized_volatility'])
        if len(clean) < 10:
            print("Not enough data for visualization.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1 – Box plot by intensity category
        clean.boxplot(column='realized_volatility', by='signal_category', ax=axes[0, 0])
        axes[0, 0].set_title('Volatility by Signal Intensity')
        axes[0, 0].set_ylabel('Realized Volatility (%)')
        axes[0, 0].set_xlabel('Signal Category')
        plt.sca(axes[0, 0])
        plt.xticks(rotation=0)

        # 2 – Scatter + trend line
        axes[0, 1].scatter(clean['composite_signal'], clean['realized_volatility'], alpha=0.5)
        z = np.polyfit(clean['composite_signal'], clean['realized_volatility'], 1)
        x_line = clean['composite_signal'].sort_values()
        axes[0, 1].plot(x_line, np.poly1d(z)(x_line), 'r--', alpha=0.8)
        axes[0, 1].set_xlabel('Composite Signal')
        axes[0, 1].set_ylabel('Realized Volatility (%)')
        axes[0, 1].set_title('Signal vs Volatility')

        # 3 – Signal over time
        axes[1, 0].plot(range(len(clean)), clean['composite_signal'].values, alpha=0.7)
        axes[1, 0].set_ylabel('Signal Intensity')
        axes[1, 0].set_xlabel('Observation Index')
        axes[1, 0].set_title('Signal Over Time')

        # 4 – Volatility distribution
        axes[1, 1].hist(clean['realized_volatility'], bins=30, edgecolor='black')
        axes[1, 1].set_xlabel('Realized Volatility (%)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Volatility Distribution')

        plt.tight_layout()
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"\nVisualization saved: {output_path}")

    @staticmethod
    def plot_model_comparison(
        df: pd.DataFrame,
        enhanced_preds: np.ndarray,
        enhanced_idx,
        lagged_preds: np.ndarray | None = None,
        output_path: str = 'outputs/model_comparison.png',
    ):
        """
        Four-panel comparison chart (GridSpec 2x3):
          Top row   : True volatility vs Enhanced (GB) vs Lagged-Only vs GARCH — time series (spans all 3 cols)
          Bottom row : Scatter panels — Enhanced (left), Lagged-Only (middle), GARCH (right)
        Metrics (MAE, RMSE, Dir.Acc) annotated on each scatter panel.
        """
        import os

        sub      = df.loc[enhanced_idx].copy()
        actual   = sub['realized_volatility'].values
        garch    = sub['garch_prediction'].values
        enhanced = enhanced_preds
        obs_range = range(len(actual))

        garch_mask = ~np.isnan(garch)
        enh_mask   = ~np.isnan(actual)

        fig = plt.figure(figsize=(18, 12))
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

        # ── Top panel: time series (spans all 3 columns) ──────────────────────
        ax_ts = fig.add_subplot(gs[0, :])
        ax_ts.plot(obs_range, actual,   label='True Volatility', color='black',     linewidth=1.5)
        ax_ts.plot(obs_range, enhanced, label='Enhanced (GB)',   color='steelblue', linewidth=1.2, linestyle='--')
        if lagged_preds is not None:
            ax_ts.plot(obs_range, lagged_preds, label='Lagged-Only (GB)', color='seagreen', linewidth=1.2, linestyle='-.')
        if garch_mask.any():
            garch_plot = np.where(garch_mask, garch, np.nan)
            ax_ts.plot(obs_range, garch_plot, label='GARCH', color='tomato', linewidth=1.2, linestyle=':')
        ax_ts.set_xlabel('Observation')
        ax_ts.set_ylabel('Annualized Volatility (%)')
        ax_ts.set_title('Model Predictions vs True Realized Volatility')
        ax_ts.legend()
        ax_ts.grid(True, alpha=0.3)

        def _scatter_panel(ax, actual_vals, pred_vals, mask, title, color, box_color):
            """Helper to draw a scatter panel with metrics annotation."""
            m = mask & ~np.isnan(pred_vals)
            if not m.any():
                ax.text(0.5, 0.5, 'No predictions available',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(title)
                return
            ax.scatter(actual_vals[m], pred_vals[m], alpha=0.5, color=color, s=20)
            lo, hi = actual_vals[m].min(), actual_vals[m].max()
            ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.4, label='Perfect fit')
            mae  = mean_absolute_error(actual_vals[m], pred_vals[m])
            rmse = np.sqrt(mean_squared_error(actual_vals[m], pred_vals[m]))
            mape = float(np.mean(np.abs((actual_vals[m] - pred_vals[m]) / actual_vals[m])) * 100)
            dir_acc = float(np.mean((np.diff(actual_vals[m]) > 0) == (np.diff(pred_vals[m]) > 0)) * 100)
            ax.text(0.05, 0.83,
                    f'MAE={mae:.2f}  RMSE={rmse:.2f}\nMAPE={mape:.1f}%  Dir={dir_acc:.1f}%',
                    transform=ax.transAxes, fontsize=9,
                    bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.5))
            ax.set_xlabel('True Volatility (%)')
            ax.set_ylabel('Predicted (%)')
            ax.set_title(title)
            ax.legend(fontsize=8)

        # ── Bottom-left: Enhanced (GB) scatter ────────────────────────────────
        ax_enh = fig.add_subplot(gs[1, 0])
        _scatter_panel(ax_enh, actual, enhanced, enh_mask, 'Enhanced (GB)', 'steelblue', 'lightblue')

        # ── Bottom-middle: Lagged-Only scatter ────────────────────────────────
        ax_lag = fig.add_subplot(gs[1, 1])
        lag_vals = lagged_preds if lagged_preds is not None else np.full_like(actual, np.nan)
        _scatter_panel(ax_lag, actual, lag_vals, enh_mask, 'Lagged-Only (GB)', 'seagreen', 'honeydew')

        # ── Bottom-right: GARCH scatter ───────────────────────────────────────
        ax_g = fig.add_subplot(gs[1, 2])
        _scatter_panel(ax_g, actual, garch, garch_mask & enh_mask, 'GARCH', 'tomato', 'lightyellow')

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Model comparison chart saved: {output_path}")
