"""
FinBERT-based sentiment analysis.

Scores range from -1 (negative) to +1 (positive).
The model is loaded once at instantiation time and cached for the session.
"""

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class SentimentAnalyzer:

    MODEL_NAME = "ProsusAI/finbert"

    def __init__(self):
        print(f"Loading FinBERT model ({self.MODEL_NAME})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        print(f"FinBERT loaded on {self.device}")

    def analyze_sentiment(
        self, texts: list[str], batch_size: int = 32
    ) -> list[float]:
        """
        Return a sentiment score in [-1, 1] for each text.

        FinBERT label order: [negative, neutral, positive]
        score = p(positive) - p(negative)
        """
        scores = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt',
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.nn.functional.softmax(logits, dim=-1)

            for p in probs:
                # p[0]=negative, p[1]=neutral, p[2]=positive
                score = p[2].item() - p[0].item()
                scores.append(score)

        return scores

    def calculate_average_sentiment(self, tweets: list[str]) -> float:
        """Return the mean sentiment score across all tweets (0 if empty)."""
        if not tweets:
            return 0.0
        return float(np.mean(self.analyze_sentiment(tweets)))
