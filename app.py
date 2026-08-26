import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------------------
# PAGE SETTINGS
# ------------------------------------------------------------

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="centered"
)


# ------------------------------------------------------------
# CUSTOM STYLE
# ------------------------------------------------------------

st.markdown("""
<style>

.main {
    padding-top: 2rem;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: gray;
    margin-bottom: 30px;
}

.movie-card {
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #ddd;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------

st.markdown(
    '<div class="title">🎬 Movie Recommender</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Find movies similar to the ones you already love.'
    '</div>',
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

@st.cache_data
def load_data():

    url = (
        "https://raw.githubusercontent.com/"
        "samgitmaster/CSC310/main/mymoviedb.csv"
    )

    df = pd.read_csv(
        url,
        lineterminator="\n"
    )

    df["Genre"] = df["Genre"].fillna("")
    df["Overview"] = df["Overview"].fillna("")
    df["Popularity"] = pd.to_numeric(
        df["Popularity"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Title", "Popularity"]
    )

    movies = (
        df.sort_values(
            "Popularity",
            ascending=False
        )
        .head(1000)
        .reset_index(drop=True)
    )

    movies["content"] = (
        movies["Genre"] + " " + movies["Overview"]
    )

    return movies


# ------------------------------------------------------------
# CREATE MODEL
# ------------------------------------------------------------

@st.cache_resource
def create_model(movies):

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        movies["content"]
    )

    similarity = cosine_similarity(matrix)

    return similarity


movies = load_data()
similarity = create_model(movies)


# ------------------------------------------------------------
# SEARCH
# ------------------------------------------------------------

movie = st.text_input(
    "🔎 Search for a movie",
    placeholder="Example: Avatar"
)


# ------------------------------------------------------------
# RECOMMEND
# ------------------------------------------------------------

if st.button(
    "🎯 Recommend Movies",
    use_container_width=True
):

    if not movie.strip():

        st.warning(
            "Please enter a movie name."
        )

    else:

        matches = movies[
            movies["Title"]
            .str.lower()
            .str.contains(
                movie.lower(),
                regex=False
            )
        ]

        if matches.empty:

            st.error(
                "❌ Movie not found. "
                "Try another title."
            )

        else:

            index = matches.index[0]

            scores = sorted(
                enumerate(
                    similarity[index]
                ),
                key=lambda x: x[1],
                reverse=True
            )

            st.markdown("---")

            st.subheader(
                f"🍿 Because you liked "
                f"**{movies.iloc[index]['Title']}**"
            )

            st.write(
                "Here are five movies with similar "
                "content, genres, and themes:"
            )

            # Show top 5 recommendations
            for number, (i, score) in enumerate(
                scores[1:6],
                start=1
            ):

                title = movies.iloc[i]["Title"]
                genre = movies.iloc[i]["Genre"]

                st.markdown(
                    f"""
                    <div class="movie-card">

                    <h3>🎬 {number}. {title}</h3>

                    <p>
                    <b>Genre:</b> {genre}
                    </p>

                    <p>
                    <b>Similarity:</b>
                    {score * 100:.1f}%
                    </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


# ------------------------------------------------------------
# ABOUT PROJECT
# ------------------------------------------------------------

with st.expander("ℹ️ About this project"):

    st.write(
        """
        This is a content-based movie recommendation system.

        The system uses movie genres and plot descriptions
        to calculate how similar movies are to each other.

        **Machine Learning techniques used:**

        • TF-IDF Vectorization
        • Cosine Similarity

        The system analyzes the 1,000 most popular movies
        in the dataset and recommends the five most similar
        movies to the selected movie.
        """
    )
