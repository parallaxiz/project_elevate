"""
app.py — Streamlit UI for the Hybrid Movie Recommendation System.

Premium dark-themed interface with animated hero, glassmorphic cards,
star ratings, animated score gauges, and a curated color palette.
"""

import streamlit as st
import pandas as pd

from src.data_loader import load_data, build_user_item_matrix
from src.content_model import ContentModel
from src.collab_model import CollabModel
from src.hybrid import get_hybrid_recommendations
from src.sentiment import compute_sentiment_scores

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CineMatch — Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Premium dark glassmorphic design
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ---- Global ---- */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0B0B14 0%, #12121F 30%, #0F172A 100%);
    }

    /* ---- Hide Streamlit branding ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background-color: rgba(0, 0, 0, 0);
    }

    /* ---- Hero Section ---- */
    .hero-wrap {
        text-align: center;
        padding: 3rem 1rem 1rem 1rem;
        position: relative;
    }
    .hero-wrap::before {
        content: '';
        position: absolute;
        top: 0; left: 50%; transform: translateX(-50%);
        width: 600px; height: 600px;
        background: radial-gradient(circle, rgba(124,58,237,0.12) 0%, transparent 70%);
        pointer-events: none;
        z-index: 0;
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(124,58,237,0.1);
        border: 1px solid rgba(124,58,237,0.25);
        border-radius: 100px;
        padding: 0.35rem 1rem;
        font-size: 0.78rem;
        color: #C4B5FD;
        font-weight: 500;
        margin-bottom: 1.2rem;
        letter-spacing: 0.03em;
        position: relative; z-index: 1;
    }
    .hero-badge .dot {
        width: 6px; height: 6px;
        background: #7C3AED;
        border-radius: 50%;
        animation: pulse-dot 2s ease-in-out infinite;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 0.5; transform: scale(1); }
        50% { opacity: 1; transform: scale(1.4); }
    }
    .hero-title {
        font-size: 3.5rem;
        font-weight: 900;
        letter-spacing: -0.03em;
        line-height: 1.1;
        margin-bottom: 0.6rem;
        position: relative; z-index: 1;
        background: linear-gradient(135deg, #A78BFA 0%, #EC4899 40%, #F59E0B 100%);
        background-size: 200% 200%;
        animation: gradient-shift 6s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #64748B;
        font-weight: 300;
        max-width: 500px;
        margin: 0 auto;
        line-height: 1.6;
        position: relative; z-index: 1;
    }
    .hero-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, rgba(124,58,237,0.4) 30%, rgba(236,72,153,0.4) 70%, transparent 100%);
        margin: 2rem 0 2rem 0;
        border: none;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: rgba(11, 11, 20, 0.97);
        border-right: 1px solid rgba(255,255,255,0.04);
    }
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: #818CF8;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        margin-bottom: 0.5rem;
    }

    /* ---- Stat Cards (sidebar) ---- */
    .stats-row {
        display: flex;
        gap: 0.6rem;
        margin: 0.8rem 0;
    }
    .mini-stat {
        flex: 1;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 0.8rem 0.5rem;
        text-align: center;
        transition: border-color 0.3s;
    }
    .mini-stat:hover { border-color: rgba(124,58,237,0.25); }
    .mini-stat .num {
        font-size: 1.1rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818CF8, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .mini-stat .lbl {
        font-size: 0.65rem;
        color: #64748B;
        margin-top: 0.15rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    /* ---- Pill badges ---- */
    .pill-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.8rem; }
    .method-pill {
        display: inline-flex; align-items: center; gap: 0.3rem;
        padding: 0.3rem 0.85rem;
        border-radius: 100px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .pill-content { background: rgba(59,130,246,0.12); color: #93C5FD; border: 1px solid rgba(59,130,246,0.25); }
    .pill-collab { background: rgba(245,158,11,0.12); color: #FCD34D; border: 1px solid rgba(245,158,11,0.25); }
    .pill-sentiment { background: rgba(16,185,129,0.12); color: #6EE7B7; border: 1px solid rgba(16,185,129,0.25); }
    .pill-icon { font-size: 0.85rem; }

    /* ---- Seed movie chips ---- */
    .seed-chips { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.8rem 0 1.5rem 0; }
    .seed-chip {
        display: inline-flex; align-items: center; gap: 0.35rem;
        background: rgba(124,58,237,0.08);
        border: 1px solid rgba(124,58,237,0.2);
        border-radius: 100px;
        padding: 0.35rem 0.9rem;
        font-size: 0.8rem; color: #C4B5FD; font-weight: 500;
    }
    .seed-chip .chip-icon { font-size: 0.9rem; }

    /* ---- Results header ---- */
    .results-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-bottom: 0.3rem;
    }
    .results-sub {
        font-size: 0.85rem;
        color: #64748B;
        margin-bottom: 0.8rem;
    }

    /* ---- Empty state ---- */
    .empty-wrap {
        text-align: center;
        padding: 5rem 2rem;
        position: relative;
    }
    .empty-wrap::before {
        content: '';
        position: absolute;
        top: 50%; left: 50%; transform: translate(-50%, -50%);
        width: 300px; height: 300px;
        background: radial-gradient(circle, rgba(124,58,237,0.06) 0%, transparent 70%);
        pointer-events: none;
    }
    .empty-icon { font-size: 4rem; margin-bottom: 1rem; position: relative; z-index: 1; }
    .empty-title {
        font-size: 1.5rem; font-weight: 700; color: #CBD5E1;
        margin-bottom: 0.4rem; position: relative; z-index: 1;
    }
    .empty-desc {
        font-size: 0.95rem; color: #475569; max-width: 380px;
        margin: 0 auto; line-height: 1.6; position: relative; z-index: 1;
    }
    .empty-steps {
        display: flex; gap: 2rem; justify-content: center;
        margin-top: 2.5rem; position: relative; z-index: 1;
    }
    .step-item { text-align: center; }
    .step-num {
        width: 36px; height: 36px; border-radius: 50%;
        background: rgba(124,58,237,0.12); border: 1px solid rgba(124,58,237,0.3);
        display: inline-flex; align-items: center; justify-content: center;
        font-size: 0.85rem; font-weight: 700; color: #A78BFA; margin-bottom: 0.4rem;
    }
    .step-text { font-size: 0.75rem; color: #64748B; font-weight: 500; }

    /* ---- How it works ---- */
    .how-section {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 16px; padding: 2rem;
    }
    .how-section h3 { color: #A78BFA; font-weight: 700; margin-bottom: 1rem; font-size: 1.1rem; }
    .how-desc { color: #94A3B8; line-height: 1.7; }
    .how-method-block { margin: 1.5rem 0; }
    .how-method-text { color: #CBD5E1; margin-top: 0.5rem; line-height: 1.6; }
    .formula-box {
        background: rgba(124,58,237,0.08); border: 1px solid rgba(124,58,237,0.18);
        border-radius: 10px; padding: 1rem; margin-top: 0.5rem;
    }
    .formula-code { color: #C4B5FD; font-size: 0.85rem; font-family: 'Fira Code', monospace; }

    /* ---- Animations ---- */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(16px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .animate-in { animation: fadeInUp 0.45s ease forwards; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Recommendation card component (rendered via st.html — no iframe)
# ---------------------------------------------------------------------------
CARD_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    * { margin: 0; padding: 0; box-sizing: border-box; font-family: 'Inter', sans-serif; }
    body { background: transparent; }

    .card {
        background: linear-gradient(135deg, rgba(255,255,255,0.03) 0%, rgba(255,255,255,0.01) 100%);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 18px;
        padding: 1.5rem 1.6rem;
        transition: all 0.4s cubic-bezier(0.4,0,0.2,1);
        position: relative;
        overflow: hidden;
    }
    .card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, #7C3AED, #EC4899, #F59E0B);
        opacity: 0;
        transition: opacity 0.4s;
    }
    .card:hover {
        background: rgba(255,255,255,0.05);
        border-color: rgba(124,58,237,0.25);
        transform: translateY(-3px);
        box-shadow: 0 16px 48px rgba(124,58,237,0.12), 0 4px 12px rgba(0,0,0,0.3);
    }
    .card:hover::before { opacity: 1; }

    .card-top { display: flex; align-items: flex-start; gap: 1.2rem; }

    .rank-badge {
        min-width: 44px; height: 44px;
        background: linear-gradient(135deg, rgba(124,58,237,0.15) 0%, rgba(236,72,153,0.1) 100%);
        border: 1px solid rgba(124,58,237,0.25);
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.1rem; font-weight: 800;
        background-clip: padding-box;
        color: #C4B5FD;
    }

    .card-info { flex: 1; }

    .title-row { display: flex; align-items: baseline; gap: 0.8rem; flex-wrap: wrap; }
    .movie-title {
        font-size: 1.15rem; font-weight: 700; color: #F1F5F9;
        letter-spacing: -0.01em;
    }
    .year-badge {
        font-size: 0.72rem; font-weight: 600; color: #64748B;
        background: rgba(255,255,255,0.04);
        padding: 0.15rem 0.5rem; border-radius: 4px;
    }

    .meta-row {
        display: flex; align-items: center; gap: 1rem;
        margin: 0.5rem 0 0.6rem 0; flex-wrap: wrap;
    }
    .star-group { display: flex; align-items: center; gap: 0.25rem; }
    .stars { color: #F59E0B; font-size: 0.8rem; letter-spacing: 1px; }
    .rating-num { font-size: 0.8rem; font-weight: 700; color: #FBBF24; }
    .rating-count { font-size: 0.7rem; color: #64748B; }

    .genre-list { display: flex; flex-wrap: wrap; gap: 0.35rem; }
    .genre-pill {
        background: rgba(124,58,237,0.1);
        color: #A78BFA; font-size: 0.68rem; font-weight: 600;
        padding: 0.2rem 0.6rem; border-radius: 100px;
        border: 1px solid rgba(124,58,237,0.15);
        letter-spacing: 0.02em;
    }

    .scores-section {
        margin-top: 1rem;
        padding-top: 0.8rem;
        border-top: 1px solid rgba(255,255,255,0.04);
        display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.8rem;
    }
    .score-block { }
    .score-header {
        display: flex; align-items: center; justify-content: space-between;
        margin-bottom: 0.3rem;
    }
    .score-lbl { font-size: 0.68rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }
    .score-num { font-size: 0.78rem; color: #CBD5E1; font-weight: 700; font-variant-numeric: tabular-nums; }
    .bar-track {
        height: 4px; background: rgba(255,255,255,0.05);
        border-radius: 2px; overflow: hidden;
    }
    .bar-fill {
        height: 100%; border-radius: 2px;
        transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
    }
    .bar-hybrid { background: linear-gradient(90deg, #7C3AED, #EC4899); }
    .bar-content { background: linear-gradient(90deg, #3B82F6, #06B6D4); }
    .bar-collab { background: linear-gradient(90deg, #F59E0B, #EF4444); }

    .sentiment-badge {
        display: inline-flex; align-items: center; gap: 0.3rem;
        margin-top: 0.6rem;
        background: rgba(16,185,129,0.08);
        border: 1px solid rgba(16,185,129,0.2);
        border-radius: 100px;
        padding: 0.2rem 0.7rem;
        font-size: 0.7rem; color: #6EE7B7; font-weight: 600;
    }
</style>
"""


def _extract_year(title):
    """Extract year from title like 'Toy Story (1995)' -> '1995'."""
    import re
    m = re.search(r'\((\d{4})\)', title)
    return m.group(1) if m else ""


def _star_html(rating):
    """Generate star HTML for a rating 0-5."""
    full = int(rating)
    half = 1 if (rating - full) >= 0.3 else 0
    empty = 5 - full - half
    return ("&#9733;" * full) + ("&#9733;" * half) + ("&#9734;" * empty)


def render_card(rank, rec, show_sentiment=False):
    """Render a recommendation card with rich metadata."""
    genres_html = ""
    if rec["genres"]:
        for g in rec["genres"].split("|"):
            g = g.strip()
            if g and g != "(no genres listed)":
                genres_html += f'<span class="genre-pill">{g}</span>'

    h_pct = min(rec["hybrid_score"] * 100, 100)
    c_pct = min(rec["content_score"] * 100, 100)
    cb_pct = min(rec["collab_score"] * 100, 100)

    year = _extract_year(rec["title"])
    year_html = f'<span class="year-badge">{year}</span>' if year else ""

    avg_r = rec.get("avg_rating", 0)
    r_count = rec.get("rating_count", 0)
    stars = _star_html(avg_r)

    sentiment_html = ""
    if show_sentiment:
        mult = rec["sentiment_multiplier"]
        icon = "&#x2191;" if mult >= 1.0 else "&#x2193;"
        sentiment_html = f'''
        <div class="sentiment-badge">
            {icon} Sentiment &times;{mult:.3f}
        </div>
        '''

    card_html = f"""
    {CARD_CSS}
    <div class="card">
        <div class="card-top">
            <div class="rank-badge">#{rank}</div>
            <div class="card-info">
                <div class="title-row">
                    <span class="movie-title">{rec['title']}</span>
                    {year_html}
                </div>
                <div class="meta-row">
                    <div class="star-group">
                        <span class="stars">{stars}</span>
                        <span class="rating-num">{avg_r}</span>
                        <span class="rating-count">({r_count:,} ratings)</span>
                    </div>
                </div>
                <div class="genre-list">{genres_html}</div>
            </div>
        </div>

        <div class="scores-section">
            <div class="score-block">
                <div class="score-header">
                    <span class="score-lbl">Hybrid</span>
                    <span class="score-num">{rec['hybrid_score']:.3f}</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill bar-hybrid" style="width:{h_pct:.0f}%"></div>
                </div>
            </div>
            <div class="score-block">
                <div class="score-header">
                    <span class="score-lbl">Content</span>
                    <span class="score-num">{rec['content_score']:.3f}</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill bar-content" style="width:{c_pct:.0f}%"></div>
                </div>
            </div>
            <div class="score-block">
                <div class="score-header">
                    <span class="score-lbl">Collab</span>
                    <span class="score-num">{rec['collab_score']:.3f}</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill bar-collab" style="width:{cb_pct:.0f}%"></div>
                </div>
            </div>
        </div>
        {sentiment_html}
    </div>
    """

    st.html(card_html)


# ---------------------------------------------------------------------------
# Data & model loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading & filtering 20M ratings (first run takes ~1 min)...")
def cached_load_data():
    return load_data()


@st.cache_resource(show_spinner="Building content model (TF-IDF on genres)...")
def cached_content_model(movies_pickle):
    movies_df = pd.read_pickle(movies_pickle)
    return ContentModel(movies_df)


@st.cache_resource(show_spinner="Building collaborative model (SVD, may take a moment)...")
def cached_collab_model(matrix_shape, _matrix, _movie_index):
    return CollabModel(_matrix, _movie_index)


@st.cache_data(show_spinner="Analyzing sentiment on 465K+ tags...")
def cached_sentiment(tags_pickle):
    tags_df = pd.read_pickle(tags_pickle)
    return compute_sentiment_scores(tags_df)


# Load data
movies_df, ratings_df, tags_df = cached_load_data()
matrix, user_index, movie_index = build_user_item_matrix(ratings_df)

import io

movies_buf = io.BytesIO()
movies_df.to_pickle(movies_buf)
movies_buf.seek(0)
content_model = cached_content_model(movies_buf)

collab_model = cached_collab_model(matrix.shape, matrix, movie_index)

tags_buf = io.BytesIO()
tags_df.to_pickle(tags_buf)
tags_buf.seek(0)
sentiment_scores = cached_sentiment(tags_buf)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.2rem;">
            <span style="font-size:1.6rem;">&#127916;</span>
            <span style="font-size:1.15rem; font-weight:800; color:#E2E8F0; letter-spacing:-0.02em;">CineMatch</span>
        </div>
        <div style="font-size:0.72rem; color:#64748B; margin-bottom:1rem;">Hybrid Recommendation Engine</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("## Movie Selection")
    all_titles = sorted(movies_df["title"].tolist())
    selected_movies = st.multiselect(
        "Pick movies you enjoy",
        options=all_titles,
        default=[],
        max_selections=5,
        help="Select up to 5 seed movies. We'll find similar ones.",
        placeholder="Search for a movie...",
    )

    st.markdown("")
    st.markdown("## Algorithm Tuning")

    content_weight = st.slider(
        "Content / Collaborative Balance",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        help="100% = pure genre similarity, 0% = pure user-behavior patterns.",
    )
    content_weight_float = content_weight / 100.0

    # Visual balance bar
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; margin:-0.5rem 0 0.5rem 0;">
            <span style="font-size:0.7rem; color:#93C5FD; font-weight:600;">Content {content_weight}%</span>
            <span style="font-size:0.7rem; color:#FCD34D; font-weight:600;">Collab {100-content_weight}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_n = st.slider("Results to show", min_value=3, max_value=15, value=5, step=1)

    use_sentiment = st.checkbox(
        "Sentiment analysis",
        value=False,
        help="Adjusts scores using VADER sentiment on user-generated tags.",
    )

    st.markdown("---")

    # Dataset stats — compact row
    st.markdown("## Dataset Stats")
    n_movies = len(movies_df)
    n_ratings = len(ratings_df)
    n_users = ratings_df["userId"].nunique()
    st.markdown(
        f"""
        <div class="stats-row">
            <div class="mini-stat">
                <div class="num">{n_movies:,}</div>
                <div class="lbl">Movies</div>
            </div>
            <div class="mini-stat">
                <div class="num">{n_ratings // 1_000_000}M</div>
                <div class="lbl">Ratings</div>
            </div>
            <div class="mini-stat">
                <div class="num">{n_users // 1000}K</div>
                <div class="lbl">Users</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    recommend_clicked = st.button(
        "Get Recommendations",
        use_container_width=True,
        type="primary",
    )


# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

# Hero
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-badge"><span class="dot"></span> AI-Powered Hybrid Engine</div>
        <div class="hero-title">CineMatch</div>
        <p class="hero-sub">
            Discover your next favorite movie with our intelligent blend of
            content analysis &amp; collaborative filtering.
        </p>
    </div>
    <div class="hero-divider"></div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Recommendation display
# ---------------------------------------------------------------------------
if recommend_clicked and selected_movies:
    all_results = {}
    for seed in selected_movies:
        recs = get_hybrid_recommendations(
            movie_title=seed,
            content_model=content_model,
            collab_model=collab_model,
            content_weight=content_weight_float,
            sentiment_scores=sentiment_scores if use_sentiment else None,
            movies_df=movies_df,
            ratings_df=ratings_df,
            top_n=top_n * 2,
            candidates=30,
        )
        for r in recs:
            title = r["title"]
            if title in selected_movies:
                continue
            if title in all_results:
                existing = all_results[title]
                existing["hybrid_score"] = max(existing["hybrid_score"], r["hybrid_score"])
                existing["content_score"] = max(existing["content_score"], r["content_score"])
                existing["collab_score"] = max(existing["collab_score"], r["collab_score"])
            else:
                all_results[title] = r

    final_recs = sorted(all_results.values(), key=lambda x: x["hybrid_score"], reverse=True)[:top_n]

    if final_recs:
        # Results header
        st.markdown('<div class="results-header">Your Recommendations</div>', unsafe_allow_html=True)

        # Seed movie chips
        chips = "".join(
            f'<span class="seed-chip"><span class="chip-icon">&#127916;</span>{m}</span>'
            for m in selected_movies
        )
        st.markdown(f'<div class="results-sub">Based on your selections:</div><div class="seed-chips">{chips}</div>', unsafe_allow_html=True)

        # Method pills
        pills = (
            f'<span class="method-pill pill-content"><span class="pill-icon">&#128209;</span> Content {content_weight}%</span>'
            f'<span class="method-pill pill-collab"><span class="pill-icon">&#128101;</span> Collab {100-content_weight}%</span>'
        )
        if use_sentiment:
            pills += '<span class="method-pill pill-sentiment"><span class="pill-icon">&#128172;</span> Sentiment ON</span>'
        st.markdown(f'<div class="pill-row">{pills}</div>', unsafe_allow_html=True)

        st.markdown("")

        # Render cards
        for rank, rec in enumerate(final_recs, 1):
            render_card(rank, rec, show_sentiment=use_sentiment)

    else:
        st.warning("No recommendations found. Try selecting a different movie.")

elif recommend_clicked and not selected_movies:
    st.warning("Please select at least one movie from the sidebar.")

else:
    # Empty state
    st.markdown(
        """
        <div class="empty-wrap">
            <div class="empty-icon">&#127916;</div>
            <div class="empty-title">Ready to discover?</div>
            <p class="empty-desc">
                Select movies you enjoy from the sidebar, then hit
                <strong>Get Recommendations</strong> to see the magic.
            </p>
            <div class="empty-steps">
                <div class="step-item">
                    <div class="step-num">1</div>
                    <div class="step-text">Pick movies</div>
                </div>
                <div class="step-item">
                    <div class="step-num">2</div>
                    <div class="step-text">Tune weights</div>
                </div>
                <div class="step-item">
                    <div class="step-num">3</div>
                    <div class="step-text">Get results</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# How It Works
# ---------------------------------------------------------------------------
st.markdown("")

with st.expander("How CineMatch Works", expanded=False):
    st.markdown(
        """
        <div class="how-section">
            <h3>The Hybrid Approach</h3>
            <p class="how-desc">
                CineMatch blends two proven recommendation strategies into a single engine:
            </p>

            <div class="how-method-block">
                <span class="method-pill pill-content"><span class="pill-icon">&#128209;</span> Content-Based</span>
                <p class="how-method-text">
                    Uses <strong>TF-IDF vectorization</strong> on movie genres and computes <strong>cosine similarity</strong>
                    between all movie pairs. If you like "The Matrix" (Action Sci-Fi), it finds other Action/Sci-Fi films.
                </p>
            </div>

            <div class="how-method-block">
                <span class="method-pill pill-collab"><span class="pill-icon">&#128101;</span> Collaborative</span>
                <p class="how-method-text">
                    Applies <strong>Truncated SVD</strong> (matrix factorization) to the user-rating matrix, reducing it
                    to 50 latent dimensions. <strong>Pearson correlation</strong> between item vectors reveals
                    movies that similar users tend to rate alike.
                </p>
            </div>

            <div class="how-method-block">
                <span class="method-pill pill-sentiment"><span class="pill-icon">&#128172;</span> Sentiment</span>
                <p class="how-method-text">
                    <em>(Optional)</em> &mdash; Runs <strong>VADER</strong> sentiment analysis on user-generated tags.
                    Movies with positive sentiment get a boost (up to &times;1.5), while negatively-tagged movies
                    are penalized (down to &times;0.5).
                </p>
            </div>

            <h3>Blending Formula</h3>
            <div class="formula-box">
                <code class="formula-code">
                    hybrid = (w &times; content) + ((1 &minus; w) &times; collab) &times; sentiment
                </code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
