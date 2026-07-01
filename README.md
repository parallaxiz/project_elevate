# 🎬 Hybrid Movie Recommendation System

A hybrid movie recommendation engine that blends **Content-Based Filtering** (TF-IDF on genres + cosine similarity) with **Collaborative Filtering** (TruncatedSVD + Pearson correlation), served through a polished **Streamlit** UI.

An optional **Sentiment Layer** (VADER on user tags) can further refine recommendations.

## Dataset

Uses a large MovieLens dataset (~20M ratings, 27K movies, 138K users) located in `data/ml-latest-small/`:

| File | Rows | Description |
|---|---|---|
| `movie.csv` | 27,278 | movieId, title, genres |
| `rating.csv` | 20,000,263 | userId, movieId, rating, timestamp |
| `tag.csv` | 465,564 | userId, movieId, tag, timestamp |
| `genome_scores.csv` | 11,709,768 | movieId, tagId, relevance |
| `genome_tags.csv` | 1,128 | tagId, tag |
| `link.csv` | 27,278 | movieId, imdbId, tmdbId |

## Features

- **Content-Based Filtering** — Finds movies with similar genres using TF-IDF vectorization
- **Collaborative Filtering** — Discovers patterns from user rating behavior via matrix factorization (SVD, 50 components)
- **Hybrid Blending** — Adjustable weight slider to mix both signals
- **Sentiment Analysis** — Optional VADER-based sentiment scoring on 465K+ user-generated tags
- **Premium Dark UI** — Glassmorphic cards, smooth animations, and a curated color palette
- **Memory Efficient** — Chunked CSV loading, sparse matrices, and aggressive filtering for the 20M-row dataset

## Quick Start

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data (for sentiment layer)
python -c "import nltk; nltk.download('vader_lexicon')"

# 4. Place your dataset in data/ml-latest-small/
#    (movie.csv, rating.csv, tag.csv, etc.)

# 5. Run the app (first load takes ~1 minute)
streamlit run app.py
```

## Architecture

```
project/
├── data/ml-latest-small/    # MovieLens CSVs
│   ├── movie.csv
│   ├── rating.csv
│   ├── tag.csv
│   ├── genome_scores.csv
│   ├── genome_tags.csv
│   └── link.csv
├── src/
│   ├── data_loader.py       # Chunked load & preprocess
│   ├── content_model.py     # TF-IDF + cosine similarity
│   ├── collab_model.py      # TruncatedSVD (50 dims) + correlation
│   ├── hybrid.py            # Blend scores & return top-N
│   └── sentiment.py         # VADER sentiment on tags
├── app.py                   # Streamlit entry point
├── requirements.txt
└── .streamlit/config.toml   # Dark theme config
```

## How the Hybrid Engine Works

1. **Data Loading** — Reads 20M ratings in 2M-row chunks, filters to movies with 50+ ratings and users with 50+ ratings.
2. **Content Score** — TF-IDF vectorizes genre strings, then computes cosine similarity between the seed movie and all others.
3. **Collaborative Score** — TruncatedSVD reduces the user-item rating matrix to 50 latent dimensions; Pearson correlation between item vectors yields collaborative similarity.
4. **Hybrid Score** — `hybrid = w * content + (1 - w) * collab`, where `w` is the user-adjustable weight.
5. **Sentiment Multiplier** *(optional)* — VADER compound scores on 465K user tags are normalized to a 0.5-1.5 multiplier applied to the hybrid score.

## License

This project uses the MovieLens dataset, which is provided under the [GroupLens Research](https://grouplens.org/) terms of use.
