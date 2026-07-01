"""
hybrid.py — Hybrid recommendation engine.

Blends Content-Based and Collaborative Filtering scores with an
adjustable weight, optionally applying a sentiment multiplier.
"""

from src.content_model import ContentModel
from src.collab_model import CollabModel


def get_hybrid_recommendations(
    movie_title: str,
    content_model: ContentModel,
    collab_model: CollabModel,
    content_weight: float = 0.5,
    sentiment_scores: dict = None,
    movies_df=None,
    ratings_df=None,
    top_n: int = 5,
    candidates: int = 20,
):
    """
    Generate hybrid recommendations by blending content and collaborative scores.

    Parameters
    ----------
    movie_title : str
        The seed movie title.
    content_model : ContentModel
        Fitted content-based model.
    collab_model : CollabModel
        Fitted collaborative model.
    content_weight : float
        Weight for content score (0.0–1.0). Collab weight = 1 − content_weight.
    sentiment_scores : dict, optional
        movieId → multiplier mapping from sentiment.py.
    movies_df : pd.DataFrame, optional
        Movies DataFrame (needed to resolve movieId for sentiment lookup).
    top_n : int
        Number of final recommendations to return.
    candidates : int
        Number of candidates to fetch from each model.

    Returns
    -------
    list[dict]
        Each dict has keys: title, hybrid_score, content_score, collab_score,
        sentiment_multiplier, genres.
    """
    collab_weight = 1.0 - content_weight

    # Fetch candidate lists
    content_recs = content_model.recommend(movie_title, n=candidates)
    collab_recs = collab_model.recommend(movie_title, n=candidates)

    # Build score dictionaries
    content_dict = {title: score for title, score in content_recs}
    collab_dict = {title: score for title, score in collab_recs}

    # Union of all candidate titles
    all_candidates = set(content_dict.keys()) | set(collab_dict.keys())

    # Normalize scores to 0-1 range within each list
    def _normalize(d):
        if not d:
            return d
        max_val = max(d.values())
        min_val = min(d.values())
        rng = max_val - min_val
        if rng == 0:
            return {k: 1.0 for k in d}
        return {k: (v - min_val) / rng for k, v in d.items()}

    content_norm = _normalize(content_dict)
    collab_norm = _normalize(collab_dict)

    # Build title lookups for metadata
    title_to_id = {}
    title_to_genre = {}
    title_to_avg_rating = {}
    title_to_rating_count = {}
    if movies_df is not None:
        title_to_id = dict(zip(movies_df["title"], movies_df["movieId"]))
        title_to_genre = dict(zip(movies_df["title"], movies_df["genre_original"]))
    if ratings_df is not None:
        avg = ratings_df.groupby("title")["rating"].agg(["mean", "count"])
        title_to_avg_rating = avg["mean"].to_dict()
        title_to_rating_count = avg["count"].to_dict()

    # Blend scores
    results = []
    for title in all_candidates:
        c_score = content_norm.get(title, 0.0)
        cb_score = collab_norm.get(title, 0.0)

        hybrid = content_weight * c_score + collab_weight * cb_score

        # Apply sentiment multiplier
        sent_mult = 1.0
        if sentiment_scores and title in title_to_id:
            mid = title_to_id[title]
            sent_mult = sentiment_scores.get(mid, 1.0)
            hybrid *= sent_mult

        results.append({
            "title": title,
            "hybrid_score": round(hybrid, 4),
            "content_score": round(c_score, 4),
            "collab_score": round(cb_score, 4),
            "sentiment_multiplier": round(sent_mult, 3),
            "genres": title_to_genre.get(title, ""),
            "avg_rating": round(title_to_avg_rating.get(title, 0.0), 1),
            "rating_count": title_to_rating_count.get(title, 0),
        })

    # Sort by hybrid_score descending
    results.sort(key=lambda x: x["hybrid_score"], reverse=True)

    # Remove the seed movie if present
    results = [r for r in results if r["title"] != movie_title]

    return results[:top_n]
