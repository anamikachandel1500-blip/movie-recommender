import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
url = "https://raw.githubusercontent.com/samgitmaster/CSC310/main/mymoviedb.csv"
df = pd.read_csv(url, lineterminator="\n")

# Clean and select 1000 popular movies
df["Genre"] = df["Genre"].fillna("")
df["Overview"] = df["Overview"].fillna("")
df["Popularity"] = pd.to_numeric(df["Popularity"], errors="coerce")

movies = (
    df.dropna(subset=["Title", "Popularity"])
      .sort_values("Popularity", ascending=False)
      .head(1000)
      .reset_index(drop=True)
)

# Combine genre and plot
movies["content"] = movies["Genre"] + " " + movies["Overview"]

# TF-IDF and cosine similarity
tfidf = TfidfVectorizer(stop_words="english")
matrix = tfidf.fit_transform(movies["content"])
similarity = cosine_similarity(matrix)


def recommend(movie):
    matches = movies[
        movies["Title"].str.lower().str.contains(
            movie.lower(), regex=False
        )
    ]

    if matches.empty:
        return None

    index = matches.index[0]

    scores = sorted(
        enumerate(similarity[index]),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        (movies.iloc[i]["Title"], round(score, 3))
        for i, score in scores[1:6]
    ]


print("\n🎬 MOVIE RECOMMENDER")
print("Type 'quit' to exit.")

while True:
    movie = input("\nEnter a movie: ").strip()

    if movie.lower() in ["quit", "exit"]:
        print("Goodbye! 👋")
        break

    results = recommend(movie)

    if results is None:
        print("❌ Movie not found.")
    else:
        print("\n🍿 You might also like:")
        for number, (title, score) in enumerate(results, 1):
            print(f"{number}. {title} — {score}")
