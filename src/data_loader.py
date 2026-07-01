"""
data_loader.py — Load and preprocess the MovieLens dataset.

Handles loading the local dataset, cleaning genres, filtering sparse
users/movies, and building the user-item matrix.

Adapted for the large MovieLens dataset (~20M ratings, 27K movies, 138K users)
with file names: movie.csv, rating.csv, tag.csv, genome_scores.csv, etc.
"""

import os
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "ml-latest-small"
)
MIN_MOVIE_RATINGS = 50
MIN_USER_RATINGS = 50


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_data():
    """
    Load and preprocess the MovieLens dataset from local CSV files.

    The dataset is expected at ``data/ml-latest-small/`` with files:
    ``movie.csv``, ``rating.csv``, ``tag.csv``.

    Returns
    -------
    movies_df : pd.DataFrame
        Columns: movieId, title, genres (space-separated), genre_original
    ratings_df : pd.DataFrame
        Filtered ratings with columns: userId, movieId, rating, title
    tags_df : pd.DataFrame
        Raw tags with columns: userId, movieId, tag, timestamp
    """
    print("[*] Loading movie catalog...")
    movies_df = pd.read_csv(os.path.join(DATA_DIR, "movie.csv"))

    print("[*] Loading tags...")
    tags_df = pd.read_csv(os.path.join(DATA_DIR, "tag.csv"))

    # Keep original genres for display, clean copy for modeling
    movies_df["genre_original"] = movies_df["genres"]
    movies_df["genres"] = movies_df["genres"].str.replace("|", " ", regex=False)

    # ------------------------------------------------------------------
    # Load ratings in chunks to keep memory bounded.
    # First pass: compute per-movie and per-user counts for filtering.
    # ------------------------------------------------------------------
    print("[*] Scanning ratings for filtering (this may take a moment)...")
    movie_counts = pd.Series(dtype="int64")
    user_counts = pd.Series(dtype="int64")

    chunk_iter = pd.read_csv(
        os.path.join(DATA_DIR, "rating.csv"),
        usecols=["userId", "movieId", "rating"],
        chunksize=2_000_000,
    )
    for chunk in chunk_iter:
        mc = chunk.groupby("movieId")["rating"].count()
        movie_counts = movie_counts.add(mc, fill_value=0)
        uc = chunk.groupby("userId")["rating"].count()
        user_counts = user_counts.add(uc, fill_value=0)

    popular_movies = set(movie_counts[movie_counts >= MIN_MOVIE_RATINGS].index)
    active_users = set(user_counts[user_counts >= MIN_USER_RATINGS].index)

    print(
        f"[*] Filtering: {len(popular_movies):,} movies "
        f"(>={MIN_MOVIE_RATINGS} ratings), "
        f"{len(active_users):,} users (>={MIN_USER_RATINGS} ratings)"
    )

    # ------------------------------------------------------------------
    # Second pass: load only ratings that survive the filter.
    # ------------------------------------------------------------------
    print("[*] Loading filtered ratings...")
    filtered_chunks = []
    chunk_iter = pd.read_csv(
        os.path.join(DATA_DIR, "rating.csv"),
        usecols=["userId", "movieId", "rating"],
        chunksize=2_000_000,
    )
    for chunk in chunk_iter:
        mask = chunk["movieId"].isin(popular_movies) & chunk["userId"].isin(
            active_users
        )
        filtered_chunks.append(chunk[mask])

    ratings_df = pd.concat(filtered_chunks, ignore_index=True)
    del filtered_chunks  # free memory

    # Merge to get titles on ratings
    ratings_df = ratings_df.merge(movies_df[["movieId", "title"]], on="movieId")

    # Filter movies_df to keep only movies that survived
    surviving_ids = ratings_df["movieId"].unique()
    movies_df = movies_df[movies_df["movieId"].isin(surviving_ids)].copy()

    print(
        f"[+] Dataset ready: {len(movies_df):,} movies, "
        f"{len(ratings_df):,} ratings, "
        f"{ratings_df['userId'].nunique():,} users"
    )

    return movies_df, ratings_df, tags_df


def build_user_item_matrix(ratings_df):
    """
    Build a sparse user-item matrix from the filtered ratings.

    Uses COO → CSR construction for memory efficiency on large datasets.

    Returns
    -------
    matrix : csr_matrix
        Sparse matrix (users x movies).
    user_index : pd.Index
        Mapping from matrix row index to userId.
    movie_index : pd.Index
        Mapping from matrix column index to movie title.
    """
    print("[*] Building user-item matrix...")

    # Create integer indices for users and movies
    user_cat = pd.Categorical(ratings_df["userId"])
    movie_cat = pd.Categorical(ratings_df["title"])

    row = user_cat.codes
    col = movie_cat.codes
    data = ratings_df["rating"].values.astype(np.float32)

    matrix = coo_matrix(
        (data, (row, col)),
        shape=(len(user_cat.categories), len(movie_cat.categories)),
    ).tocsr()

    print(f"[+] Matrix shape: {matrix.shape}, nnz: {matrix.nnz:,}")

    return matrix, pd.Index(user_cat.categories), pd.Index(movie_cat.categories)
