"""
Composite signal calculation and classification.

The composite signal combines normalized keyword frequency and sentiment
into a single 0–10 score, then classifies it as Low / Medium / High.
"""

import numpy as np


class SignalCalculator:

    @staticmethod
    def normalize_to_scale(
        value: float,
        min_val: float,
        max_val: float,
        scale_max: float = 5.0,
    ) -> float:
        """Linear min-max normalization into [0, scale_max]."""
        if max_val == min_val:
            return scale_max / 2
        normalized = ((value - min_val) / (max_val - min_val)) * scale_max
        return float(np.clip(normalized, 0, scale_max))

    @staticmethod
    def calculate_composite_signal(
        keyword_freq: float,
        sentiment: float,
        keyword_min: float = 0,
        keyword_max: float = 200,
        sentiment_min: float = -1,
        sentiment_max: float = 1,
    ) -> float:
        """
        Produce a composite score in [0, 10].

        - keyword component : normalized to [0, 5]
        - sentiment component: normalized to [0, 5]
        """
        kw_norm  = SignalCalculator.normalize_to_scale(keyword_freq, keyword_min, keyword_max, 5)
        sen_norm = SignalCalculator.normalize_to_scale(sentiment, sentiment_min, sentiment_max, 5)
        return kw_norm + sen_norm

    @staticmethod
    def classify_intensity(signal: float) -> str:
        """Map composite score to Low / Medium / High."""
        if signal < 3:
            return 'Low'
        elif signal < 6:
            return 'Medium'
        return 'High'
