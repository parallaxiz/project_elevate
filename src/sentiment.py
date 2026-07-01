"""
sentiment.py — VADER sentiment analysis on user-generated tags.

Computes an average sentiment score per movie from tag.csv, then
normalizes it into a multiplier (0.5-1.5) that can adjust hybrid scores.

Optimized for large tag datasets (465K+ rows) with batch processing.
"""

import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer


def _ensure_vader():
    """Download VADER lexicon if not already present."""
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


def compute_sentiment_scores(tags_df: pd.DataFrame):
    """
    Compute a sentiment multiplier per movieId from user tags.

    The raw VADER compound score (-1 to +1) is linearly mapped to a
    multiplier range of 0.5 (very negative) to 1.5 (very positive),
    with neutral = 1.0.

    Parameters
    ----------
    tags_df : pd.DataFrame
        Must contain 'movieId' and 'tag' columns.

    Returns
    -------
    dict[int, float]
        Mapping from movieId to sentiment multiplier.
    """
    _ensure_vader()
    sia = SentimentIntensityAnalyzer()

    # Drop rows with missing tags
    df = tags_df.dropna(subset=["tag"]).copy()
    df["tag"] = df["tag"].astype(str)

    total = len(df)
    print(f"[*] Running VADER sentiment on {total:,} tags...")

    # Batch scoring — process in chunks and report progress
    batch_size = 50_000
    compounds = np.empty(total, dtype=np.float64)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = df["tag"].iloc[start:end]
        compounds[start:end] = batch.apply(
            lambda t: sia.polarity_scores(t)["compound"]
        ).values
        if end < total:
            print(f"    ... processed {end:,}/{total:,} tags")

    df["compound"] = compounds

    # Average compound per movie
    avg = df.groupby("movieId")["compound"].mean()

    # Map -1..+1 -> 0.5..1.5
    multipliers = ((avg + 1) / 2 + 0.5).to_dict()

    print(f"[+] Sentiment scores computed for {len(multipliers):,} movies")
    return multipliers
