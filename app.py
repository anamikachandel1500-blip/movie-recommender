import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- PAGE ----------
st.set_page_config(
    page_title="CinéMate",
    page_icon="🎬",
    layout="wide"
)

# ---------- STYLE ----------
st.markdown("""
<style>
.stApp {
    background: #0b0b0f;
    color: white;
}
.title {
    text-align: center;
    font-size: 50px;
    font-weight: 800;
    margin-top: 30px;
}
.subtitle {
    text-align: center;
    color: #aaa;
    font-size: 17px;
    margin-bottom: 35px;
}
.card {
    background: #15151c;
    padding: 15px;
    border-radius: 15px;
    border: 1px solid #292933;
    margin-bottom: 15px;
}
.card:hover {
    border-color: #e50914;
}
.match {
    color: #ff4d5a;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
# ---------- HERO ----------
st.markdown("""
<div class="hero">
    <div class="hero-tag">🎬 AI MOVIE DISCOVERY</div>
    <h1>Find your next<br><span>obsession.</span></h1>
    <p>Discover movies you'll love, powered by machine learning.</p>
</div>
""", unsafe_allow_html=True)

# ---------- DATA ----------


@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/samgitmaster/CSC310/main/mymoviedb.csv"
    df = pd.read_csv(url, lineterminator="\n")

    df["Genre"] = df["Genre"].fillna("")
    df["Overview"] = df["Overview"].fillna("")
    df["Popularity"] = pd.to_numeric(df["Popularity"], errors="coerce")
    df["Vote_Average"] = pd.to_numeric(df["Vote_Average"], errors="coerce")

    df = df.dropna(subset=["Title", "Popularity"])

    movies = (
        df.sort_values("Popularity", ascending=False)
        .head(1000)
        .reset_index(drop=True)
    )

    movies["content"] = movies["Genre"] + " " + movies["Overview"]
    return movies

# ---------- MODEL ----------


@st.cache_resource
def create_model(movies):
    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(movies["content"])
    return cosine_similarity(matrix)


movies = load_data()
similarity = create_model(movies)

# ---------- SEARCH ----------
movie = st.text_input(
    "🔎 Search for a movie",
    placeholder="Try Avatar, Inception, Interstellar..."
)

if st.button("🎯 Recommend Movies", use_container_width=True):

    if not movie.strip():
        st.warning("Please enter a movie name.")

    else:
        matches = movies[
            movies["Title"].str.lower().str.contains(
                movie.lower(), regex=False
            )
        ]

        if matches.empty:
            st.error("❌ Movie not found.")

        else:
            index = matches.index[0]

            scores = sorted(
                enumerate(similarity[index]),
                key=lambda x: x[1],
                reverse=True
            )[1:6]

            st.markdown("---")
            st.subheader(
                f"🍿 Because you liked {movies.iloc[index]['Title']}"
            )

            cols = st.columns(5)

            for col, (i, score) in zip(cols, scores):
                m = movies.iloc[i]

                with col:
                    poster = m.get("Poster_Url", "")
                    rating = m.get("Vote_Average", 0)

                    st.markdown(
                        f"""
                        <div class="card">
                            <img src="{poster}"
                                 style="width:100%;border-radius:10px;">
                            <h4>{m['Title']}</h4>
                            <p>🎭 {m['Genre'][:40]}</p>
                            <p>⭐ {rating:.1f}</p>
                            <p class="match">
                                🧠 {score * 100:.0f}% Match
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

# ---------- ABOUT ----------
with st.expander("🧠 How does it work?"):
    st.write("""
    CinéMate is a content-based movie recommendation system.

    • TF-IDF converts movie descriptions into numerical vectors.
    • Cosine Similarity measures how similar movies are.
    • The system recommends the 5 most similar movies.

    Dataset: 1,000 popular movies.
    """)
