"""
collab_model.py — Collaborative Filtering using TruncatedSVD.

Reduces the user-item matrix to latent dimensions via SVD, then computes
Pearson correlation between item vectors for item-item similarity.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class CollabModel:
    """Collaborative filtering recommender using SVD + Pearson correlation."""

    def __init__(self, matrix: csr_matrix, movie_index: pd.Index,
                 n_components: int = 50):
        """
        Parameters
        ----------
        matrix : csr_matrix
            Sparse user-item matrix (users x movies).
        movie_index : pd.Index
            Movie titles corresponding to matrix columns.
        n_components : int
            Number of SVD latent dimensions.
        """
        self.movie_titles = list(movie_index)
        self._title_to_idx = {t: i for i, t in enumerate(self.movie_titles)}

        n_comp = min(n_components, matrix.shape[1] - 1)
        print(f"[*] Running TruncatedSVD ({n_comp} components) on {matrix.T.shape} matrix...")

        # --- Truncated SVD ---
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        # SVD on transposed matrix gives us item vectors in latent space
        # matrix.T shape: (movies x users) -> SVD gives (movies x n_components)
        item_factors = svd.fit_transform(matrix.T)
        print(f"[*] SVD explained variance: {svd.explained_variance_ratio_.sum():.2%}")

        # --- Pearson correlation between item vectors ---
        print("[*] Computing item-item correlation matrix...")
        self.corr_matrix = np.corrcoef(item_factors)

        # Replace NaN correlations (constant vectors) with 0
        self.corr_matrix = np.nan_to_num(self.corr_matrix, nan=0.0)
        print("[+] Collaborative model ready.")

    def recommend(self, movie_title: str, n: int = 20):
        """
        Return the top-n collaboratively similar movies.

        Parameters
        ----------
        movie_title : str
            Exact title string.
        n : int
            Number of recommendations.

        Returns
        -------
        list[tuple[str, float]]
            List of (title, correlation_score) tuples, descending.
        """
        if movie_title not in self._title_to_idx:
            return []

        idx = self._title_to_idx[movie_title]
        correlations = list(enumerate(self.corr_matrix[idx]))

        correlations.sort(key=lambda x: x[1], reverse=True)
        correlations = [(self.movie_titles[i], score)
                        for i, score in correlations
                        if i != idx][:n]

        return correlations
