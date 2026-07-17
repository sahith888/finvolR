"""
Keyword frequency analysis over a collection of tweet texts.
"""


class KeywordAnalyzer:

    def __init__(self, keywords: list[str]):
        self.keywords = [k.lower() for k in keywords]

    def count_keywords(self, tweets: list[str]) -> int:
        """Return the total number of keyword occurrences across all tweets."""
        total = 0
        for tweet in tweets:
            tweet_lower = tweet.lower()
            for kw in self.keywords:
                total += tweet_lower.count(kw)
        return total

    def calculate_frequency(self, tweets: list[str]) -> float:
        """
        Return keyword occurrences per 1 000 tweets (normalized frequency).
        Returns 0 when the tweet list is empty.
        """
        if not tweets:
            return 0.0
        return (self.count_keywords(tweets) / len(tweets)) * 1_000
