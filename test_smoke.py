"""Quick smoke test for the recommendation engine with the new large dataset."""

from src.data_loader import load_data, build_user_item_matrix
from src.content_model import ContentModel
from src.collab_model import CollabModel
from src.hybrid import get_hybrid_recommendations
from src.sentiment import compute_sentiment_scores

# Step 1: Load data
movies_df, ratings_df, tags_df = load_data()
print(f"Movies: {len(movies_df):,}, Ratings: {len(ratings_df):,}")

# Step 2: User-item matrix
matrix, ui, mi = build_user_item_matrix(ratings_df)
print(f"User-item matrix: {matrix.shape}")

# Step 3: Content model
cm = ContentModel(movies_df)
# Use a movie that's likely in the large dataset
test_movie = "Toy Story (1995)"
content_recs = cm.recommend(test_movie, 3)
print(f"Content recs for '{test_movie}': {content_recs}")

# Step 4: Collab model
cb = CollabModel(matrix, mi)
collab_recs = cb.recommend(test_movie, 3)
print(f"Collab recs for '{test_movie}': {collab_recs}")

# Step 5: Sentiment
s = compute_sentiment_scores(tags_df)
print(f"Sentiment scores: {len(s):,} movies")

# Step 6: Hybrid
recs = get_hybrid_recommendations(
    test_movie, cm, cb, 0.5, s, movies_df, top_n=5
)
print(f"\nHybrid top-5 for '{test_movie}':")
for r in recs:
    title = r["title"]
    score = r["hybrid_score"]
    print(f"  {title} -> {score}")

print("\n[+] All tests passed!")
