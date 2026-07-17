"""
Text cleaning and filtering utilities for raw tweet text.
"""

import re
import pandas as pd


class TextPreprocessor:

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Strip URLs, mentions, hashtags, and non-alphabetic characters,
        then lower-case and collapse whitespace.
        """
        if pd.isna(text):
            return ""

        text = re.sub(r'http\S+|www\S+|https\S+', '', text)   # URLs
        text = re.sub(r'@\w+|#\w+', '', text)                  # mentions / hashtags
        text = re.sub(r'[^a-zA-Z\s]', '', text)                # non-alpha
        text = text.lower()
        text = ' '.join(text.split())                           # collapse whitespace
        return text

    @staticmethod
    def filter_short_tweets(tweets: list[str], min_words: int = 5) -> list[str]:
        """Drop tweets with fewer than *min_words* tokens."""
        return [t for t in tweets if len(t.split()) >= min_words]
