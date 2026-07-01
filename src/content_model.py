"""
content_model.py — Content-Based Filtering using TF-IDF on genres.

Builds a cosine similarity matrix from genre strings and exposes
a method to retrieve the most similar movies to a given title.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentModel:
    """Content-based recommender using TF-IDF genre vectors + cosine similarity."""

    def __init__(self, movies_df: pd.DataFrame):
        """
        Parameters
        ----------
        movies_df : pd.DataFrame
            Must contain 'title' and 'genres' (space-separated) columns.
        """
        self.movies_df = movies_df.reset_index(drop=True)
        self.titles = self.movies_df["title"].tolist()
        self._title_to_idx = {t: i for i, t in enumerate(self.titles)}

        # Build TF-IDF matrix and cosine similarity
        tfidf = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(self.movies_df["genres"])
        self.sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    def recommend(self, movie_title: str, n: int = 20):
        """
        Return the top-n most similar movies by genre.

        Parameters
        ----------
        movie_title : str
            Exact title string (as it appears in the dataset).
        n : int
            Number of recommendations to return.

        Returns
        -------
        list[tuple[str, float]]
            List of (title, similarity_score) tuples, descending.
        """
        if movie_title not in self._title_to_idx:
            return []

        idx = self._title_to_idx[movie_title]
        sim_scores = list(enumerate(self.sim_matrix[idx]))

        # Sort by similarity descending, skip the movie itself
        sim_scores.sort(key=lambda x: x[1], reverse=True)
        sim_scores = [(self.titles[i], score) for i, score in sim_scores
                      if i != idx][:n]

        return sim_scores
